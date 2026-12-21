"""Phase 7b Effet de la longueur des textes et choix du seuil (modèle complet, jeu de test).

1. Performances par tranche de longueur (nombre de mots) des textes de test.
2. Textes tronqués : on ne garde que les N premiers mots de chaque texte de test
   (N = 25, 50, 100, 200) et on mesure la ROC-AUC → robustesse aux textes courts.
3. Courbes précision / rappel / F1 en fonction du seuil de décision.

Combinaisons comparées : vote d'origine, moyenne des logits, stacking (méta-modèle de la phase 6).
Prérequis : models/detecteur_complet.joblib et scripts/phase6_poids.py déjà exécuté.
Usage : .venv/bin/python scripts/phase7_seuil_longueur.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.config import DATA_PROCESSED, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, get_config  # noqa: E402
from detector.data import load_corpus, stratified_split  # noqa: E402
from detector.models import ESTIMATOR_NAMES  # noqa: E402
from detector.weights import logit_vote, predict_stacking, soft_vote  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

COLS = list(ESTIMATOR_NAMES)
T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def main():
    cfg = get_config("complet")
    _, test_df = stratified_split(load_corpus(1.0), cfg.test_size)
    pt = pd.read_parquet(DATA_PROCESSED / "probas_test_complet.parquet").set_index("id").loc[test_df["id"]]
    p6 = json.loads((REPORTS_DIR / "phase6_resultats.json").read_text())
    meta = LogisticRegression()
    meta.classes_, meta.coef_ = np.array([0, 1]), np.array([list(p6["stacking_coef"].values())])
    meta.intercept_ = np.array([p6["stacking_intercept"]])
    poids = {"origine": lambda P: soft_vote(P, [0.07, 0.31, 0.31, 0.31]),
             "logits": lambda P: logit_vote(P),
             "stacking": lambda P: predict_stacking(meta, P)}
    seuil_val = {r["configuration"]: r["seuil_val"] for r in p6["resultats"]}["Stacking (régression logistique)"]
    y = test_df["label"].values
    n_mots = test_df["text"].str.split().str.len().values
    out = {}

    # 1. Par tranche de longueur
    bins = [0, 200, 300, 400, 600, 10_000]
    tranche = pd.cut(n_mots, bins, labels=["<200", "200–299", "300–399", "400–599", "≥600"], right=False)
    rows = []
    for t in tranche.categories:
        m = np.asarray(tranche == t)
        r = {"tranche_mots": t, "n": int(m.sum()), "n_ia": int(y[m].sum()), "n_humain": int((1 - y[m]).sum())}
        for k, w in poids.items():
            p = w(pt[COLS].values[m])
            r[f"exactitude_{k}"] = float(((p >= 0.5) == y[m]).mean())
            r[f"auc_{k}"] = roc_auc_score(y[m], p) if 0 < y[m].sum() < m.sum() else None
        rows.append(r)
    out["par_longueur"] = rows
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # 2. Textes tronqués
    model = joblib.load(MODELS_DIR / "detecteur_complet.joblib")
    vec, ens = model.named_steps["vectorizer"], model.named_steps["ensemble"]
    log("Modèle complet chargé")
    rows = []
    for n in [25, 50, 100, 200, None]:
        texts = test_df["text"] if n is None else test_df["text"].str.split().str[:n].str.join(" ")
        X = vec.transform(texts)
        P = np.column_stack([ens.named_estimators_[c].predict_proba(X)[:, 1] for c in COLS])
        r = {"n_mots": "complet" if n is None else n}
        r |= {f"auc_{c}": roc_auc_score(y, P[:, i]) for i, c in enumerate(COLS)}
        for k, w in poids.items():
            p = w(P)
            r[f"auc_vote_{k}"] = roc_auc_score(y, p)
            r[f"rappel_ia_{k}"] = float((p[y == 1] >= 0.5).mean())
            r[f"fpr_humain_{k}"] = float((p[y == 0] >= 0.5).mean())
        rows.append(r)
        log(f"Tronqué à {r['n_mots']} mots : AUC stacking = {r['auc_vote_stacking']:.4f}")
    out["textes_tronques"] = rows
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # 3. Courbes en fonction du seuil (stacking)
    p = poids["stacking"](pt[COLS].values)
    grid = np.linspace(0.05, 0.95, 91)
    courbes = {m.__name__: [m(y, p >= t, zero_division=0) for t in grid]
               for m in (precision_score, recall_score, f1_score)}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (nom, v), lab in zip(courbes.items(), ["Précision", "Rappel", "F1"]):
        ax.plot(grid, v, label=lab)
    ax.axvline(0.5, color="grey", ls=":", label="Seuil 0,5")
    ax.axvline(seuil_val, color="k", ls="--", label=f"Seuil choisi sur validation ({seuil_val:.2f})")
    ax.set_xlabel("Seuil de décision sur P(IA)"), ax.set_ylim(0.85, 1.005), ax.legend(), ax.grid(alpha=.3)
    ax.set_title("Stacking métriques selon le seuil (test)")
    fig.tight_layout(), fig.savefig(FIGURES_DIR / "phase7_seuil.png", dpi=150)

    trunc = pd.DataFrame(out["textes_tronques"])
    xs = [str(v) for v in trunc["n_mots"]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c in COLS + ["vote_origine", "vote_logits", "vote_stacking"]:
        ax.plot(xs, trunc[f"auc_{c}"], marker="o", label=c, lw=2.5 if c.startswith("vote") else 1)
    ax.set_xlabel("Nombre de mots conservés"), ax.set_ylabel("ROC-AUC (test)"), ax.grid(alpha=.3), ax.legend()
    ax.set_title("Robustesse aux textes courts")
    fig.tight_layout(), fig.savefig(FIGURES_DIR / "phase7_textes_courts.png", dpi=150)

    (REPORTS_DIR / "phase7_seuil_longueur.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str))
    log("Écrit : reports/phase7_seuil_longueur.json et 2 figures")


if __name__ == "__main__":
    main()
