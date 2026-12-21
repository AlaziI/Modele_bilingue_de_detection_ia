"""Phase 13 Détecteur français : même méthode que le détecteur anglais, entraînée sur le dataset de l'UAM.

Méthode (identique au détecteur anglais, voir src/detector) : tokenizer BPE appris sur les textes
d'entraînement, n-grammes de 3 à 5 tokens hachés + TF-IDF, quatre modèles (Naive Bayes, SGD, LightGBM,
CatBoost), combinés par stacking (régression logistique sur les logits), seuil choisi sur la validation.
Seuls les hyperparamètres sont adaptés à un corpus de quelques centaines de textes (vocabulaire BPE plus
petit, arbres moins nombreux et feuilles plus petites).

Évaluation, pensée pour un petit corpus :
1. validation croisée à 5 plis GROUPÉE PAR THÈSE (aucun travail partagé entre entraînement et test), pour
   une estimation stable de l'AUC, par générateur et par style de consigne ;
2. comparaison à la ligne de base superficielle (indices de forme seuls) sur les mêmes plis ;
3. ablation : mêmes plis sur des textes « normalisés » (chiffres et parenthèses neutralisés), pour mesurer
   ce que le détecteur doit aux raccourcis de forme ;
4. modèle final entraîné sur l'ensemble « train » de l'export, stacking et seuil sur « validation »,
   mesures finales sur « test » ; enregistré dans models/detecteur_fr.joblib (même format que l'anglais).

Par défaut, la mise en page est neutralisée (retours à la ligne, numérotation, puces), à l'entraînement comme
dans le détecteur enregistré : l'ablation de la phase 13 b montre qu'environ 3 points d'AUC venaient sinon des
sauts de paragraphe, un indice qu'un copier-coller suffit à effacer. --brut reproduit le modèle sur textes bruts.

Usage : .venv/bin/python scripts/phase13_detecteur_fr.py [--plis 5] [--sans-final] [--brut]
Sortie : reports/phase13_detecteur_fr.json, models/detecteur_fr.joblib
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "dataset_fr"))

try:
    from constructeur import audit, export, pipeline  # noqa: E402
    from constructeur.config import DOSSIER_CACHE, charger_config  # noqa: E402
except ModuleNotFoundError:
    sys.exit("Ce script travaille sur le corpus français : il lit le corpus de l'UAM produit par le constructeur de "
             "dataset (dossier dataset_fr/), qui ne fait pas partie de ce dépôt. Le détecteur français déjà entraîné "
             "est fourni dans models/detecteur_fr.joblib.")
from detector.config import Config  # noqa: E402
from detector.features import build_vectorizer, train_bpe_tokenizer  # noqa: E402
from detector.models import ESTIMATOR_NAMES, build_ensemble  # noqa: E402
from detector.predictor import Detecteur, mise_en_page_neutre  # noqa: E402
from detector.weights import best_f1_threshold, bootstrap_auc, fit_stacking, predict_stacking, tpr_at_fpr  # noqa: E402

SORTIE = RACINE / "reports" / "phase13_detecteur_fr.json"
# Accuser à tort un étudiant coûte plus cher que manquer un texte généré : le seuil déployé limite les faux positifs
FPR_MAX = 0.05
MODELE = RACINE / "models" / "detecteur_fr.joblib"


def config_fr(n_textes: int) -> Config:
    """Hyperparamètres du détecteur anglais, adaptés à un corpus de quelques centaines de textes."""
    base = Config()
    return replace(
        base,
        vocab_size=8000 if n_textes < 3000 else 16000,
        k_best=20_000, k_best_cat=10_000,
        lgb_params={**base.lgb_params, "n_estimators": 400, "learning_rate": 0.05, "min_data_in_leaf": 8,
                    "max_depth": 8, "max_bin": 255},
        cat_params={**base.cat_params, "iterations": 500, "learning_rate": 0.05},
    )


def donnees():
    cfg = charger_config()
    segments, _, valides, _ = pipeline.charger_cache(DOSSIER_CACHE)
    valides = {p: g for p, g in valides.items() if not pipeline.est_fictive(g)}
    df = export.construire(segments, valides, True)
    e = cfg["export"]
    df = export.attribuer_ensembles(df, (e["ratio_train"], e["ratio_validation"], e["ratio_test"]),
                                    cfg["generation"]["graine"], e.get("regrouper_par", "auto"))
    df["groupe"] = export.groupes(df, e.get("regrouper_par", "auto"))
    return df.reset_index(drop=True)


def ajuster(textes, y, cfg):
    """Tokenizer + vectoriseur + 4 modèles sur les textes d'entraînement."""
    tok = train_bpe_tokenizer(textes, cfg.vocab_size, cfg.lowercase)
    vec = build_vectorizer(tok, cfg.ngram_range, cfg.n_features)
    X = vec.fit_transform(textes)
    nnz_cols = int((X.getnnz(axis=0) > 0).sum())
    cfg = replace(cfg, k_best=min(cfg.k_best, nnz_cols), k_best_cat=min(cfg.k_best_cat, nnz_cols))
    ens = build_ensemble(cfg)
    ens.fit(X, y)
    return vec, ens


def probas(vec, ens, textes):
    X = vec.transform(textes)
    return np.column_stack([ens.named_estimators_[n].predict_proba(X)[:, 1] for n in ESTIMATOR_NAMES])


def un_pli(textes, y, groupes, idx_train, idx_test, cfg):
    """Modèles sur 80 % du pli d'entraînement, stacking sur les 20 % restants (groupés), puis test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    a, v = next(gss.split(idx_train, y[idx_train], groupes[idx_train]))
    ia, iv = idx_train[a], idx_train[v]
    vec, ens = ajuster([textes[i] for i in ia], y[ia], cfg)
    meta = fit_stacking(probas(vec, ens, [textes[i] for i in iv]), y[iv])
    P = probas(vec, ens, [textes[i] for i in idx_test])
    return predict_stacking(meta, P), P


def ligne_de_base(textes, y, groupes, plis):
    X = np.array([list(audit.indices(t).values()) for t in textes])
    oof = np.zeros(len(y))
    for tr, te in plis:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def validation_croisee(df, cfg, n_plis, normaliser=False):
    textes = [audit.normaliser(t) for t in df["text"]] if normaliser else list(df["text"])
    y, groupes = df["label"].values, df["groupe"].values
    plis = list(GroupKFold(n_plis).split(textes, y, groupes))
    oof, P_oof = np.zeros(len(y)), np.zeros((len(y), 4))
    for k, (tr, te) in enumerate(plis, 1):
        t0 = time.perf_counter()
        oof[te], P_oof[te] = un_pli(textes, y, groupes, tr, te, cfg)
        print(f"  pli {k}/{n_plis} : AUC {roc_auc_score(y[te], oof[te]):.3f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return oof, P_oof, plis


def resume(y, p, seuil=0.5):
    bas, haut = bootstrap_auc(y, p, n_boot=500)
    pred = p >= seuil
    return {"roc_auc": float(roc_auc_score(y, p)), "ic95": [float(bas), float(haut)],
            "f1": float(f1_score(y, pred)), "exactitude": float((pred == y).mean()),
            "detection_a_1pc_faux_positifs": tpr_at_fpr(y, p, 0.01)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plis", type=int, default=5)
    ap.add_argument("--sans-final", action="store_true", help="validation croisée seulement")
    ap.add_argument("--seuil", choices=["fpr", "f1"], default="fpr",
                    help=f"règle du seuil : au plus {FPR_MAX * 100:.0f} %% de faux positifs sur la validation (défaut), ou F1 maximal")
    ap.add_argument("--brut", action="store_true", help="garder la mise en page (retours à la ligne, numérotation)")
    args = ap.parse_args()

    df = donnees()
    normalisation = None if args.brut else "mise_en_page_neutre"
    if normalisation:
        df["text"] = df["text"].map(mise_en_page_neutre)
    cfg = config_fr(len(df))
    y = df["label"].values
    print(f"{len(df)} textes ({(y == 0).sum()} humains, {(y == 1).sum()} IA), {df['groupe'].nunique()} thèses/documents")
    rapport = {"textes": len(df), "paires": int((y == 1).sum()), "groupes": int(df["groupe"].nunique()),
               "normalisation": normalisation,
               "hyperparametres": {"vocab_size": cfg.vocab_size, "k_best": cfg.k_best, "k_best_cat": cfg.k_best_cat,
                                   "lgb_n_estimators": cfg.lgb_params["n_estimators"], "cat_iterations": cfg.cat_params["iterations"]}}

    print("Validation croisée groupée par thèse textes bruts")
    oof, P_oof, plis = validation_croisee(df, cfg, args.plis)
    rapport["validation_croisee"] = resume(y, oof)
    rapport["validation_croisee"]["par_modele"] = {n: float(roc_auc_score(y, P_oof[:, k])) for k, n in enumerate(ESTIMATOR_NAMES)}
    humains = np.where(y == 0)[0]
    for col, cle in (("generator_model", "par_generateur"), ("prompt_type", "par_style")):
        rapport["validation_croisee"][cle] = {}
        for v in sorted(df.loc[y == 1, col].unique()):
            idx = np.concatenate([humains, np.where((y == 1) & (df[col].values == v))[0]])
            rapport["validation_croisee"][cle][v] = float(roc_auc_score(y[idx], oof[idx]))
    base = ligne_de_base(list(df["text"]), y, df["groupe"].values, plis)
    rapport["ligne_de_base_superficielle"] = float(roc_auc_score(y, base))

    print("Ablation textes normalisés (chiffres et parenthèses neutralisés)")
    oof_n, _, plis_n = validation_croisee(df, cfg, args.plis, normaliser=True)
    rapport["ablation_normalise"] = {"detecteur": float(roc_auc_score(y, oof_n)),
                                     "ligne_de_base": float(roc_auc_score(y, ligne_de_base(
                                         [audit.normaliser(t) for t in df["text"]], y, df["groupe"].values, plis_n)))}

    if not args.sans_final:
        print("Modèle final : train → validation (stacking, seuil) → test")
        tr, va, te = (df.index[df["split"] == s].values for s in ("train", "validation", "test"))
        vec, ens = ajuster(list(df.loc[tr, "text"]), y[tr], cfg)
        Pv = probas(vec, ens, list(df.loc[va, "text"]))
        meta = fit_stacking(Pv, y[va])
        p_val = predict_stacking(meta, Pv)
        seuils = {"f1": best_f1_threshold(y[va], p_val),                       # F1 maximal sur la validation
                  "fpr": float(np.quantile(p_val[y[va] == 0], 1 - FPR_MAX))}   # au plus FPR_MAX d'humains accusés
        seuil = seuils[args.seuil]
        p_test = predict_stacking(meta, probas(vec, ens, list(df.loc[te, "text"])))

        def au_seuil(s):
            pred = p_test >= s
            return resume(y[te], p_test, s) | {"seuil": s, "fp": int((pred & (y[te] == 0)).sum()),
                                               "fn": int((~pred & (y[te] == 1)).sum()),
                                               "rappel_ia": float(pred[y[te] == 1].mean())}
        rapport["modele_final"] = {"n_train": len(tr), "n_validation": len(va), "n_test": len(te), "seuil": seuil,
                                   "regle_seuil": args.seuil, "test": au_seuil(seuil),
                                   "test_par_regle": {k: au_seuil(v) for k, v in seuils.items()}}
        fp, fn = rapport["modele_final"]["test"]["fp"], rapport["modele_final"]["test"]["fn"]
        det = Detecteur.depuis_pipeline(
            Pipeline([("vectorizer", vec), ("ensemble", ens)]), meta.coef_[0], meta.intercept_[0], seuil=seuil,
            normalisation=normalisation,
            infos={"langue": "fr", "test": {"n": len(te), "roc_auc": rapport["modele_final"]["test"]["roc_auc"],
                                            "f1": rapport["modele_final"]["test"]["f1"], "fp": fp, "fn": fn},
                   "validation_croisee_auc": rapport["validation_croisee"]["roc_auc"],
                   "corpus": f"UAM, {len(df)} textes"})
        joblib.dump(det, MODELE, compress=3)
        print(f"  → {MODELE.relative_to(RACINE)} (seuil {seuil:.2f})")

    SORTIE.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    vc = rapport["validation_croisee"]
    print(f"\nAUC (validation croisée par thèse) : {vc['roc_auc']:.3f} [IC95 {vc['ic95'][0]:.3f}–{vc['ic95'][1]:.3f}]"
          f" · ligne de base superficielle {rapport['ligne_de_base_superficielle']:.3f}")
    print(f"Textes normalisés : détecteur {rapport['ablation_normalise']['detecteur']:.3f}, "
          f"ligne de base {rapport['ablation_normalise']['ligne_de_base']:.3f}")
    print("Par modèle :", {k: round(v, 3) for k, v in vc["par_modele"].items()})
    print("Par générateur :", {k: round(v, 3) for k, v in vc["par_generateur"].items()})
    print("Par style :", {k: round(v, 3) for k, v in vc["par_style"].items()})
    if "modele_final" in rapport:
        for regle, t in rapport["modele_final"]["test_par_regle"].items():
            print(f"Test final, seuil « {regle} » {t['seuil']:.2f} : AUC {t['roc_auc']:.3f}, F1 {t['f1']:.3f}, "
                  f"exactitude {t['exactitude']:.1%}, {t['fp']} humains accusés, {t['fn']} textes IA manqués")


if __name__ == "__main__":
    main()
