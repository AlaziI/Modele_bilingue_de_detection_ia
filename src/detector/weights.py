"""Combinaison des probabilités des 4 modèles : vote pondéré, recherche des poids, stacking.

Notation : P est une matrice (n_textes × 4) des probabilités P_k(IA | x) de chaque modèle,
dans l'ordre ESTIMATOR_NAMES (mnb, sgd, lgb, cat).
"""
import itertools

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score

EPS = 1e-6


def soft_vote(P: np.ndarray, weights) -> np.ndarray:
    """Vote souple : moyenne pondérée des probabilités (identique à VotingClassifier)."""
    w = np.asarray(weights, dtype=float)
    return P @ (w / w.sum())


def simplex_grid(n_models: int = 4, step: float = 0.05):
    """Tous les vecteurs de poids positifs de somme 1 avec un pas `step`."""
    n = round(1 / step)
    for c in itertools.product(range(n + 1), repeat=n_models - 1):
        if sum(c) <= n:
            yield np.array([*c, n - sum(c)]) / n


def logit_vote(P: np.ndarray, weights=None) -> np.ndarray:
    """Vote sur les logits : moyenne pondérée de log(p / (1 - p)), ramenée en probabilité.

    Contrairement au vote souple, une probabilité extrême (0,0001 ou 0,9999) d'un modèle mal
    calibré ne « bloque » pas la moyenne : chaque modèle s'exprime sur une échelle additive.
    """
    w = np.full(P.shape[1], 1.0) if weights is None else np.asarray(weights, dtype=float)
    z = _logit(P) @ (w / w.sum())
    return 1 / (1 + np.exp(-z))


def search_weights(P: np.ndarray, y, step: float = 0.05, critere: str = "auc") -> tuple[np.ndarray, float]:
    """Poids du vote souple optimisés sur un jeu de validation.

    critere="auc"      : maximise la ROC-AUC (qualité du classement), départage par la log loss ;
    critere="log_loss" : minimise la log loss (qualité des probabilités). Avec des modèles aussi
                         différemment calibrés, ce critère favorise le modèle le mieux calibré
                         (LightGBM) au détriment du classement : voir reports/phase6_ponderation.md.
    """
    def score(w):
        p = soft_vote(P, w)
        ll = log_loss(y, np.clip(p, EPS, 1 - EPS))
        return (-ll,) if critere == "log_loss" else (round(roc_auc_score(y, p), 6), -ll)

    best_w = max(simplex_grid(P.shape[1], step), key=score)
    return best_w, score(best_w)[0]


def fit_stacking(P: np.ndarray, y) -> LogisticRegression:
    """Méta-modèle (stacking) : régression logistique sur les logits des 4 modèles."""
    return LogisticRegression(C=1.0, max_iter=1000).fit(_logit(P), y)


def predict_stacking(meta: LogisticRegression, P: np.ndarray) -> np.ndarray:
    return meta.predict_proba(_logit(P))[:, 1]


def _logit(P):
    P = np.clip(P, EPS, 1 - EPS)
    return np.log(P / (1 - P))


def best_f1_threshold(y, proba) -> float:
    """Seuil de décision maximisant le F1 (à choisir sur la validation, jamais sur le test)."""
    grid = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y, proba >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def tpr_at_fpr(y, proba, max_fpr: float = 0.005) -> float:
    """Taux de détection des textes IA quand on n'accepte que `max_fpr` de faux positifs."""
    y, proba = np.asarray(y), np.asarray(proba)
    t = np.quantile(proba[y == 0], 1 - max_fpr)
    return float((proba[y == 1] > t).mean())


def bootstrap_auc(y, proba, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Intervalle de confiance à 95 % de la ROC-AUC par rééchantillonnage du test."""
    rng = np.random.default_rng(seed)
    y, proba = np.asarray(y), np.asarray(proba)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            aucs.append(roc_auc_score(y[idx], proba[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))
