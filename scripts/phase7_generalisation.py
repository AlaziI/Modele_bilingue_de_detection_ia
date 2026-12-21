"""Phase 7a Généralisation à des générateurs et à des sujets jamais vus.

Chaque expérience réentraîne tout le pipeline (BPE, TF-IDF, 4 modèles) sans les textes testés.
Pour tenir en temps raisonnable sur le PC : 50 % du corpus et le profil « rapide » pour LightGBM
et CatBoost (300 itérations). Une expérience « référence » (découpage aléatoire, mêmes réglages)
sert de point de comparaison.

Les résultats sont sauvegardés après chaque expérience ; relancer le script reprend où il s'était arrêté.

Usage : .venv/bin/python scripts/phase7_generalisation.py
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.config import DATA_PROCESSED, REPORTS_DIR, SEED, get_config  # noqa: E402
from detector.data import (load_corpus, stratified_split, unseen_prompt_split,  # noqa: E402
                           unseen_source_split)
from detector.experiments import FAMILLES, fit_predict  # noqa: E402
from detector.models import ESTIMATOR_NAMES  # noqa: E402
from detector.weights import logit_vote, predict_stacking, soft_vote  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

COLS = list(ESTIMATOR_NAMES)
OUT_DIR = DATA_PROCESSED / "phase7"
RESULTS = REPORTS_DIR / "phase7_generalisation.json"
T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def experiments(df):
    yield "Référence (aléatoire)", "reference", lambda: stratified_split(df, 0.2)
    for fam, sources in FAMILLES.items():
        yield f"Générateur non vu : {fam}", "generateur", lambda s=sources: unseen_source_split(df, s, 0.2)
    prompts = np.random.default_rng(SEED).permutation(sorted(df["prompt_name"].unique()))
    for i, group in enumerate(np.array_split(prompts, 3), 1):
        yield (f"Sujets non vus (groupe {i})", "sujet",
               lambda g=list(group): unseen_prompt_split(df, g))


def combinaisons(p6: dict | None) -> dict:
    """Règles de combinaison comparées : fonctions P (n × 4) -> P(IA)."""
    regles = {"vote_origine": lambda P: soft_vote(P, [0.07, 0.31, 0.31, 0.31]),
              "moyenne_logits": lambda P: logit_vote(P)}
    if p6 and "poids_optimises_auc" in p6:
        w = list(p6["poids_optimises_auc"].values())
        regles["vote_optimise_auc"] = lambda P: soft_vote(P, w)
        # Méta-modèle de la phase 6 réutilisé tel quel (appris sur les modèles « complet ») :
        # approximation, car les modèles « rapide » de cette phase sont calibrés différemment.
        meta = LogisticRegression()
        meta.classes_ = np.array([0, 1])
        meta.coef_ = np.array([list(p6["stacking_coef"].values())])
        meta.intercept_ = np.array([p6["stacking_intercept"]])
        regles["stacking_phase6"] = lambda P: predict_stacking(meta, P)
    return regles


def summarize(name, kind, P: pd.DataFrame, regles: dict) -> dict:
    y = P["label"].values
    row = {"experience": name, "type": kind, "n_train": None, "n_test": len(P),
           "n_test_ia": int(y.sum()), "n_test_humain": int((1 - y).sum())}
    row |= {f"auc_{c}": roc_auc_score(y, P[c]) for c in COLS}
    for label, regle in regles.items():
        p = regle(P[COLS].values)
        row[f"auc_{label}"] = roc_auc_score(y, p)
        row[f"rappel_ia_{label}"] = float((p[y == 1] >= 0.5).mean())
        row[f"fpr_humain_{label}"] = float((p[y == 0] >= 0.5).mean())
    return row


def main():
    cfg = replace(get_config("rapide"), sample_frac=0.5)
    df = load_corpus(cfg.sample_frac)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p6_path = REPORTS_DIR / "phase6_resultats.json"
    regles = combinaisons(json.loads(p6_path.read_text()) if p6_path.exists() else None)

    rows = []
    for i, (name, kind, split) in enumerate(experiments(df)):
        cache = OUT_DIR / f"exp{i:02d}.parquet"
        train_df, test_df = split()
        if cache.exists():   # déjà entraîné : on recalcule seulement les métriques
            P = pd.read_parquet(cache)
        else:
            log(f"{name} : {len(train_df)} entraînement / {len(test_df)} test")
            P = fit_predict(train_df, test_df, cfg)
            P.to_parquet(cache)
        row = summarize(name, kind, P, regles) | {"n_train": len(train_df)}
        rows = [r for r in rows if r["experience"] != name] + [row]
        RESULTS.write_text(json.dumps({"config": "rapide, 50 % du corpus", "combinaisons": list(regles),
                                       "resultats": rows}, indent=2, ensure_ascii=False))
        log("  " + ", ".join(f"{k}={v:.4f}" for k, v in row.items() if k.startswith(("auc_", "rappel"))))

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["type"]).round(4).to_string(index=False))
    plot(res)


def plot(res: pd.DataFrame):
    """Rappel sur les textes IA (seuil 0,5) et ROC-AUC par expérience, vote d'origine contre stacking."""
    import matplotlib.pyplot as plt
    from detector.config import FIGURES_DIR

    noms = res["experience"].str.replace("Générateur non vu : ", "").str.replace("Sujets non vus ", "Sujets ")
    x = np.arange(len(res))
    regles = [("vote_origine", "Vote d'origine"), ("moyenne_logits", "Moyenne des logits"),
              ("stacking_phase6", "Stacking")]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for j, (k, lab) in enumerate(regles):
        if f"auc_{k}" not in res:
            continue
        axes[0].bar(x + (j - 1) * 0.27, res[f"auc_{k}"], 0.27, label=lab)
        axes[1].bar(x + (j - 1) * 0.27, res[f"rappel_ia_{k}"], 0.27, label=lab)
    axes[0].set_ylim(0.96, 1.001), axes[0].set_ylabel("ROC-AUC"), axes[0].legend(ncol=3, fontsize=9)
    axes[1].set_ylim(0.4, 1.01), axes[1].set_ylabel("Rappel IA (seuil 0,5)")
    axes[1].set_xticks(x, noms, rotation=30, ha="right")
    for ax in axes:
        ax.axvline(0.5, color="grey", lw=0.8), ax.axvline(7.5, color="grey", lw=0.8), ax.grid(axis="y", alpha=.3)
    axes[0].set_title("Généralisation : générateurs et sujets absents de l'entraînement")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase7_generalisation.png", dpi=150)


if __name__ == "__main__":
    main()
