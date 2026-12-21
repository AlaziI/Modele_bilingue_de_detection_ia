"""Métriques et figures d'évaluation."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """ROC-AUC (indépendante du seuil) + métriques au seuil donné. Classe positive = IA."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": threshold,
    }


def per_estimator_auc(ensemble, X, y_true) -> dict:
    """ROC-AUC de chaque modèle de l'ensemble pris isolément."""
    return {name: float(roc_auc_score(y_true, est.predict_proba(X)[:, 1]))
            for name, est in ensemble.named_estimators_.items()}


def per_source_report(test_df: pd.DataFrame, proba, threshold: float = 0.5) -> pd.DataFrame:
    """Taux de bonne classification par source (générateur ou corpus humain)."""
    df = test_df[["source", "label"]].copy()
    df["correct"] = ((np.asarray(proba) >= threshold).astype(int) == df["label"])
    return (df.groupby("source")
              .agg(label=("label", "first"), n=("correct", "size"), taux_correct=("correct", "mean"))
              .sort_values("taux_correct"))


def plot_roc_and_confusion(y_true, proba, threshold: float = 0.5, title: str = ""):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y_true, proba, ax=axes[0], name="Ensemble")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_title("Courbe ROC")
    ConfusionMatrixDisplay.from_predictions(
        y_true, (np.asarray(proba) >= threshold).astype(int),
        display_labels=["Humain", "IA"], ax=axes[1], colorbar=False)
    axes[1].set_title(f"Matrice de confusion (seuil {threshold})")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
