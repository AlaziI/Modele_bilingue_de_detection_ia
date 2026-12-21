"""Chemins du projet et hyperparamètres.

Les valeurs du profil « complet » reprennent exactement celles du notebook
Kaggle d'origine (notebooks/00_original_kaggle.ipynb). Le profil « rapide »
réduit le nombre d'itérations et la taille des données pour tester le pipeline
en quelques minutes sur un PC portable (4 cœurs, 7 Go de RAM).
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42


@dataclass
class Config:
    # --- Données ---
    sample_frac: float = 1.0          # fraction du corpus utilisée (1.0 = tout)
    test_size: float = 0.2            # part réservée au test (stratifiée)

    # --- Tokenizer BPE (identique à l'original) ---
    lowercase: bool = False
    vocab_size: int = 30522

    # --- Vectorisation ---
    ngram_range: tuple = (3, 5)
    n_features: int = 2**21           # taille de l'espace de hachage
    k_best: int = 50_000              # n-grammes retenus (chi2) pour LightGBM
    k_best_cat: int = 20_000          # n-grammes retenus (chi2) pour CatBoost (limite de RAM)

    # --- Modèles (hyperparamètres de l'original) ---
    mnb_alpha: float = 0.02
    sgd_max_iter: int = 8000
    sgd_tol: float = 1e-4
    lgb_params: dict = field(default_factory=lambda: {
        "n_estimators": 2500,          # « n_iter » dans l'original (alias LightGBM)
        "objective": "cross_entropy",
        "learning_rate": 0.00581909898961407,
        "colsample_bytree": 0.78,
        "colsample_bynode": 0.8,
        "lambda_l1": 4.562963348932286,
        "lambda_l2": 2.97485,
        "min_data_in_leaf": 115,
        "max_depth": 23,
        "max_bin": 898,
        "verbose": -1,
    })
    cat_params: dict = field(default_factory=lambda: {
        "iterations": 2000,
        "l2_leaf_reg": 6.6591278779517808,
        "learning_rate": 0.005599066836106983,
        "subsample": 0.4,
        "loss_function": "CrossEntropy",
        "allow_const_label": True,
        # Ajout : 32 seuils de discrétisation au lieu de 254 (défaut). Avec 254, CatBoost dépasse
        # 3,5 Go sur le corpus complet ; avec 32, le pic tombe à 1,2 Go (mesuré, phase 2).
        "border_count": 32,
        "verbose": 0,
    })
    weights: tuple = (0.07, 0.31, 0.31, 0.31)   # MNB, SGD, LGBM, CatBoost


def get_config(profil: str = "rapide") -> Config:
    """Renvoie la configuration d'un profil : « rapide » ou « complet »."""
    cfg = Config()
    if profil == "complet":
        return cfg
    if profil == "rapide":
        return replace(
            cfg,
            sample_frac=0.3,
            k_best=20_000,
            k_best_cat=20_000,
            lgb_params={**cfg.lgb_params, "n_estimators": 300, "learning_rate": 0.05},
            cat_params={**cfg.cat_params, "iterations": 300, "learning_rate": 0.05},
        )
    raise ValueError(f"Profil inconnu : {profil!r} (attendu : 'rapide' ou 'complet')")
