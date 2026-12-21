"""Pipeline d'entraînement complet, réutilisé par le script CLI et par le notebook."""
import json
import time

import joblib
from sklearn.pipeline import Pipeline

from .config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, Config
from .data import load_corpus, stratified_split
from .evaluate import (compute_metrics, per_estimator_auc, per_source_report,
                       plot_roc_and_confusion)
from .features import build_vectorizer, train_bpe_tokenizer
from .models import build_ensemble


def _step(msg, t0):
    print(f"[{time.perf_counter() - t0:7.1f} s] {msg}", flush=True)


def run(cfg: Config, nom: str = "rapide", save: bool = True) -> dict:
    t0 = time.perf_counter()
    df = load_corpus(cfg.sample_frac)
    train_df, test_df = stratified_split(df, cfg.test_size)
    _step(f"Données : {len(train_df)} entraînement / {len(test_df)} test", t0)

    tokenizer = train_bpe_tokenizer(train_df["text"], cfg.vocab_size, cfg.lowercase)
    _step(f"Tokenizer BPE appris ({tokenizer.get_vocab_size()} tokens)", t0)

    vectorizer = build_vectorizer(tokenizer, cfg.ngram_range, cfg.n_features)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_test = vectorizer.transform(test_df["text"])
    y_train, y_test = train_df["label"].values, test_df["label"].values
    _step(f"TF-IDF : {X_train.shape[1]} colonnes, {X_train.nnz:,} valeurs non nulles", t0)

    ensemble = build_ensemble(cfg)
    ensemble.fit(X_train, y_train)
    _step("Ensemble entraîné", t0)

    proba = ensemble.predict_proba(X_test)[:, 1]
    results = {
        "profil": nom,
        "n_train": len(train_df), "n_test": len(test_df),
        "ensemble": compute_metrics(y_test, proba),
        "par_modele_auc": per_estimator_auc(ensemble, X_test, y_test),
        "duree_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(per_source_report(test_df, proba).to_string())

    if save:
        MODELS_DIR.mkdir(exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        model = Pipeline([("vectorizer", vectorizer), ("ensemble", ensemble)])
        joblib.dump(model, MODELS_DIR / f"detecteur_{nom}.joblib")
        (REPORTS_DIR / f"metriques_{nom}.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False))
        plot_roc_and_confusion(y_test, proba, title=f"Profil {nom}").savefig(
            FIGURES_DIR / f"roc_confusion_{nom}.png", dpi=150)
        _step(f"Sauvegardé : models/detecteur_{nom}.joblib", t0)
    return results
