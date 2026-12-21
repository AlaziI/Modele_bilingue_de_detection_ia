"""Phase 14 Un détecteur unique bilingue fait-il aussi bien que deux détecteurs spécialisés ?

Option retenue en production (phases 8 et 13) : deux détecteurs, l'un anglais, l'autre français, et un routage par
la langue reconnue. Alternative étudiée ici : un seul modèle entraîné sur les deux langues à la fois.

Protocole (comparaison à conditions égales) :
- mêmes hyperparamètres pour tous les modèles (ceux de la phase 13) ;
- français : les 5 mêmes plis que la phase 13, groupés par thèse (aucune thèse partagée) ;
- anglais : un échantillon équilibré de N_EN essais DAIGT tiré de la partie entraînement de la phase 8, et
  N_EN_TEST essais tirés de son jeu de test (jamais vus) ;
- trois modèles :
    A. français seul      (plis d'entraînement français)
    B. anglais seul       (échantillon anglais)
    C. bilingue           (plis d'entraînement français + échantillon anglais)
  évalués sur les plis de test français et sur le test anglais.

On mesure aussi l'effet de la proportion de français : C est refait avec moins d'anglais (C½ : N_EN / 2).

Usage : .venv/bin/python scripts/phase14_bilingue.py
Sortie : reports/phase14_bilingue.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "scripts"))
import phase13_detecteur_fr as p13  # noqa: E402  (même méthode, mêmes fonctions)
from detector.config import get_config  # noqa: E402
from detector.data import load_corpus, stratified_split  # noqa: E402
from detector.weights import bootstrap_auc, tpr_at_fpr  # noqa: E402

SORTIE = RACINE / "reports" / "phase14_bilingue.json"
N_EN, N_EN_TEST, PLIS, GRAINE = 3000, 2000, 5, 42


def echantillon_anglais():
    train, test = stratified_split(load_corpus(1.0), get_config("complet").test_size)
    tirer = lambda df, n: df.groupby("label", group_keys=False).sample(n // 2, random_state=GRAINE)  # noqa: E731
    en = tirer(train, N_EN).reset_index(drop=True)
    en_test = tirer(test, N_EN_TEST).reset_index(drop=True)
    return en, en_test


def entrainer(textes, y, groupes, cfg):
    """Pipeline de la phase 13 : modèles sur 80 % (groupés), stacking sur 20 %. Renvoie une fonction de prédiction."""
    idx = np.arange(len(y))
    vec, ens, meta = None, None, None
    from sklearn.model_selection import GroupShuffleSplit
    a, v = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=GRAINE).split(idx, y, groupes))
    vec, ens = p13.ajuster([textes[i] for i in a], y[a], cfg)
    meta = p13.fit_stacking(p13.probas(vec, ens, [textes[i] for i in v]), y[v])
    return lambda t: p13.predict_stacking(meta, p13.probas(vec, ens, list(t)))


def mesures(y, p):
    bas, haut = bootstrap_auc(y, p, n_boot=500)
    return {"roc_auc": float(roc_auc_score(y, p)), "ic95": [float(bas), float(haut)],
            "detection_a_1pc_faux_positifs": tpr_at_fpr(y, p, 0.01)}


def main():
    t0 = time.perf_counter()
    fr = p13.donnees()
    en, en_test = echantillon_anglais()
    cfg = p13.config_fr(len(fr) + len(en))
    y_fr, g_fr, t_fr = fr["label"].values, fr["groupe"].values, list(fr["text"])
    y_en, t_en = en["label"].values, list(en["text"])
    g_en = np.array([f"en_{i}" for i in en["id"]])
    y_ent, t_ent = en_test["label"].values, list(en_test["text"])
    print(f"Français : {len(fr)} textes · anglais : {len(en)} (entraînement), {len(en_test)} (test)", flush=True)

    # B. anglais seul : un seul modèle, évalué sur tout le français (inter-langue) et sur le test anglais
    pred_b = entrainer(t_en, y_en, g_en, cfg)
    oof = {"A": np.zeros(len(y_fr)), "B": pred_b(t_fr), "C": np.zeros(len(y_fr)), "C_demi": np.zeros(len(y_fr))}
    en_scores = {"B": [roc_auc_score(y_ent, pred_b(t_ent))], "C": [], "C_demi": []}
    print(f"  B anglais seul prêt ({time.perf_counter() - t0:.0f} s)", flush=True)

    moitie = en.groupby("label", group_keys=False).sample(N_EN // 4, random_state=GRAINE).index.values
    plis = []
    for k, (tr, te) in enumerate(GroupKFold(PLIS).split(t_fr, y_fr, g_fr), 1):
        plis.append(te)
        ft, fy, fg = [t_fr[i] for i in tr], y_fr[tr], g_fr[tr]
        pred_a = entrainer(ft, fy, fg, cfg)
        oof["A"][te] = pred_a([t_fr[i] for i in te])
        for cle, sel in (("C", np.arange(len(y_en))), ("C_demi", moitie)):
            pred_c = entrainer(ft + [t_en[i] for i in sel], np.concatenate([fy, y_en[sel]]),
                               np.concatenate([fg, g_en[sel]]), cfg)
            oof[cle][te] = pred_c([t_fr[i] for i in te])
            en_scores[cle].append(roc_auc_score(y_ent, pred_c(t_ent)))
        print(f"  pli {k}/{PLIS} : A {roc_auc_score(y_fr[te], oof['A'][te]):.3f} · "
              f"C {roc_auc_score(y_fr[te], oof['C'][te]):.3f} · C½ {roc_auc_score(y_fr[te], oof['C_demi'][te]):.3f} "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)

    noms = {"A": "français seul", "B": "anglais seul", "C": f"bilingue (+{N_EN} anglais)",
            "C_demi": f"bilingue (+{N_EN // 2} anglais)"}
    fidele = (fr["prompt_type"].values == "fidele") | (y_fr == 0)
    rapport = {"protocole": {"plis_francais": PLIS, "n_francais": len(fr), "n_anglais_entrainement": N_EN,
                             "n_anglais_test": N_EN_TEST, "hyperparametres": "phase 13 (config_fr)"},
               "modeles": {}}
    for cle, nom in noms.items():
        r = {"nom": nom, "francais": mesures(y_fr, oof[cle]),
             "francais_style_fidele": float(roc_auc_score(y_fr[fidele], oof[cle][fidele])),
             "anglais_test_auc": float(np.mean(en_scores[cle])) if en_scores.get(cle) else None}
        if cle in ("C", "C_demi"):
            r["anglais_test_auc_plis"] = [float(x) for x in en_scores[cle]]
        # AUC de chaque pli de test français (tous styles, et style « fidèle » contre les humains du pli)
        r["francais_plis"] = [float(roc_auc_score(y_fr[te], oof[cle][te])) for te in plis]
        r["fidele_plis"] = [float(roc_auc_score(y_fr[te][fidele[te]], oof[cle][te][fidele[te]])) for te in plis]
        rapport["modeles"][cle] = r
    gagnes = sum(a > c for a, c in zip(rapport["modeles"]["A"]["francais_plis"], rapport["modeles"]["C"]["francais_plis"]))
    rapport["test_des_signes"] = {"plis_gagnes_par_le_specialise": gagnes, "plis": PLIS,
                                  "p_unilateral": sum(math.comb(PLIS, k) for k in range(gagnes, PLIS + 1)) / 2 ** PLIS}
    rapport["duree_s"] = round(time.perf_counter() - t0)
    SORTIE.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nModèle                      AUC français [IC95]        « fidèle »  AUC anglais")
    for cle, r in rapport["modeles"].items():
        f = r["francais"]
        en_auc = f"{r['anglais_test_auc']:.3f}" if r["anglais_test_auc"] is not None else "n.d."
        print(f"{r['nom']:<27} {f['roc_auc']:.3f} [{f['ic95'][0]:.3f}–{f['ic95'][1]:.3f}]   "
              f"{r['francais_style_fidele']:.3f}      {en_auc}")


if __name__ == "__main__":
    main()
