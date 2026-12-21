"""Phase 6 Réglage des poids du VotingClassifier.

Protocole (le test n'intervient jamais dans un choix) :
  1. même découpage que l'entraînement complet : entraînement (80 %) / test (20 %), graine 42 ;
  2. l'entraînement est redécoupé en sous-entraînement (80 %) / validation (20 %) ;
  3. les 4 modèles (hyperparamètres « complet ») sont entraînés sur le sous-entraînement,
     leurs probabilités sur la validation servent à choisir les poids, le méta-modèle de stacking
     et le seuil de décision ;
  4. ces choix sont appliqués aux probabilités des modèles de models/detecteur_complet.joblib
     (entraînés sur tout l'entraînement) sur le test.

Usage : .venv/bin/python scripts/phase6_poids.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.config import DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, get_config  # noqa: E402
from detector.data import load_corpus, stratified_split  # noqa: E402
from detector.features import build_vectorizer, train_bpe_tokenizer  # noqa: E402
from detector.models import ESTIMATOR_NAMES, build_ensemble  # noqa: E402
from detector.weights import (EPS, best_f1_threshold, bootstrap_auc, fit_stacking,  # noqa: E402
                              logit_vote, predict_stacking, search_weights, soft_vote,
                              tpr_at_fpr)

T0 = time.perf_counter()
COLS = list(ESTIMATOR_NAMES)


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def probas_test(test_df) -> pd.DataFrame:
    path = DATA_PROCESSED / "probas_test_complet.parquet"
    if path.exists():
        return pd.read_parquet(path)
    model = joblib.load(MODELS_DIR / "detecteur_complet.joblib")
    X = model.named_steps["vectorizer"].transform(test_df["text"])
    out = test_df[["id", "label", "source", "prompt_name"]].copy()
    for name, est in model.named_steps["ensemble"].named_estimators_.items():
        out[name] = est.predict_proba(X)[:, 1]
    out.to_parquet(path)
    return out


def probas_val(train_df, cfg) -> pd.DataFrame:
    path = DATA_PROCESSED / "probas_val.parquet"
    if path.exists():
        return pd.read_parquet(path)
    sub, val = stratified_split(train_df, 0.2)
    vec = build_vectorizer(train_bpe_tokenizer(sub["text"], cfg.vocab_size, cfg.lowercase),
                           cfg.ngram_range, cfg.n_features)
    X_sub, X_val = vec.fit_transform(sub["text"]), vec.transform(val["text"])
    log(f"Validation : {len(sub)} sous-entraînement / {len(val)} validation, TF-IDF prêt")
    out = val[["id", "label", "source", "prompt_name"]].copy()
    for name, est in build_ensemble(cfg).estimators:
        out[name] = clone(est).fit(X_sub, sub["label"].values).predict_proba(X_val)[:, 1]
        log(f"  {name} entraîné")
    out.to_parquet(path)
    return out


def evaluate(name, y, p, thr):
    tn, fp, fn, tp = confusion_matrix(y, (p >= thr).astype(int), labels=[0, 1]).ravel()
    lo, hi = bootstrap_auc(y, p)
    return {
        "configuration": name,
        "roc_auc": roc_auc_score(y, p), "ic95_bas": lo, "ic95_haut": hi,
        "log_loss": log_loss(y, np.clip(p, EPS, 1 - EPS)),
        "f1_seuil_0.5": f1_score(y, p >= 0.5),
        "seuil_val": thr, "f1_seuil_val": f1_score(y, p >= thr),
        "fp": int(fp), "fn": int(fn),
        "tpr_a_fpr_0.5%": tpr_at_fpr(y, p, 0.005),
    }


def main():
    cfg = get_config("complet")
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train_df, test_df = stratified_split(load_corpus(1.0), cfg.test_size)

    pt = probas_test(test_df)
    log("Probabilités du modèle complet sur le test : OK")
    pv = probas_val(train_df, cfg)
    log("Probabilités sur la validation : OK")

    Pv, yv, Pt, yt = pv[COLS].values, pv["label"].values, pt[COLS].values, pt["label"].values

    w_ll, _ = search_weights(Pv, yv, step=0.05, critere="log_loss")
    w_auc, _ = search_weights(Pv, yv, step=0.05, critere="auc")
    meta = fit_stacking(Pv, yv)
    log(f"Poids optimisés, log loss : {dict(zip(COLS, w_ll.round(2)))} ; AUC : {dict(zip(COLS, w_auc.round(2)))}")

    configs = {f"{n} seul": np.eye(4)[i] for i, n in enumerate(COLS)}
    configs |= {"Vote poids d'origine": np.array([0.07, 0.31, 0.31, 0.31]),
                "Vote poids égaux": np.full(4, 0.25),
                "Vote poids optimisés (log loss)": w_ll,
                "Vote poids optimisés (AUC)": w_auc}
    rows = []
    for name, w in configs.items():
        thr = best_f1_threshold(yv, soft_vote(Pv, w))
        rows.append({**evaluate(name, yt, soft_vote(Pt, w), thr), "poids": w.round(2).tolist()})
    thr = best_f1_threshold(yv, logit_vote(Pv))
    rows.append({**evaluate("Moyenne des logits (poids égaux)", yt, logit_vote(Pt), thr), "poids": [0.25] * 4})
    thr = best_f1_threshold(yv, predict_stacking(meta, Pv))
    rows.append({**evaluate("Stacking (régression logistique)", yt, predict_stacking(meta, Pt), thr),
                 "poids": meta.coef_[0].round(3).tolist()})

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(res.drop(columns="poids").round(5).to_string(index=False))
    (REPORTS_DIR / "phase6_resultats.json").write_text(json.dumps({
        "poids_optimises_log_loss": dict(zip(COLS, w_ll.tolist())),
        "poids_optimises_auc": dict(zip(COLS, w_auc.tolist())),
        "stacking_coef": dict(zip(COLS, meta.coef_[0].tolist())), "stacking_intercept": float(meta.intercept_[0]),
        "n_validation": len(pv), "n_test": len(pt),
        "resultats": rows,
    }, indent=2, ensure_ascii=False))
    log("Écrit : reports/phase6_resultats.json")


if __name__ == "__main__":
    main()
