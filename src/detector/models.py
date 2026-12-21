"""Construction de l'ensemble MNB + SGD + LightGBM + CatBoost (vote souple)."""
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .config import SEED, Config

ESTIMATOR_NAMES = ("mnb", "sgd", "lgb", "cat")


def build_ensemble(cfg: Config) -> VotingClassifier:
    """Les 4 modèles de l'original. LightGBM (`k_best`) et CatBoost (`k_best_cat`) reçoivent
    les n-grammes les plus discriminants (test du chi²) au lieu des 2 millions de colonnes
    hachées : les arbres boostés sont très lents et gourmands en RAM sur un espace aussi grand."""
    mnb = MultinomialNB(alpha=cfg.mnb_alpha)
    sgd = SGDClassifier(max_iter=cfg.sgd_max_iter, tol=cfg.sgd_tol,
                        loss="modified_huber", random_state=SEED)
    lgb = Pipeline([
        ("chi2", SelectKBest(chi2, k=cfg.k_best)),
        ("clf", LGBMClassifier(**cfg.lgb_params, random_state=SEED)),
    ])
    cat = Pipeline([
        ("chi2", SelectKBest(chi2, k=cfg.k_best_cat)),
        ("clf", CatBoostClassifier(**cfg.cat_params, random_seed=SEED)),
    ])
    # n_jobs=1 : en parallèle, chaque processus recopierait la matrice TF-IDF (RAM limitée).
    # LightGBM et CatBoost utilisent déjà tous les cœurs en interne.
    return VotingClassifier(
        estimators=list(zip(ESTIMATOR_NAMES, (mnb, sgd, lgb, cat))),
        weights=list(cfg.weights), voting="soft", n_jobs=1,
    )

