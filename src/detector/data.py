"""Chargement du corpus DAIGT v2 et découpages entraînement / test."""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_RAW, SEED


def load_corpus(sample_frac: float = 1.0, seed: int = SEED) -> pd.DataFrame:
    """Charge train_v2_drcat_02.csv (ou sa version compressée .csv.gz fournie dans le dépôt),
    supprime les doublons et ajoute un identifiant.

    Colonnes : id, text, label (0 = humain, 1 = IA), prompt_name, source, RDizzl3_seven.
    """
    chemin = DATA_RAW / "train_v2_drcat_02.csv"
    if not chemin.exists():
        chemin = chemin.with_suffix(".csv.gz")   # pandas décompresse automatiquement
    df = pd.read_csv(chemin)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df.insert(0, "id", df.index)
    if sample_frac < 1.0:
        df = (df.groupby("label", group_keys=False)
                .sample(frac=sample_frac, random_state=seed)
                .reset_index(drop=True))
    return df


def stratified_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Découpage aléatoire qui conserve la proportion humain / IA dans chaque partie."""
    return train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)


def unseen_prompt_split(df: pd.DataFrame, prompts: list[str]):
    """Généralisation à des sujets jamais vus : les essais des `prompts` donnés forment le test."""
    mask = df["prompt_name"].isin(prompts)
    return df[~mask], df[mask]


def unseen_source_split(df: pd.DataFrame, sources: list[str], test_size: float = 0.2,
                        seed: int = SEED):
    """Généralisation à des générateurs jamais vus.

    Les textes IA des `sources` données sont exclus de l'entraînement et placés en test.
    Comme ces sources ne contiennent que des textes IA, on y ajoute une part des textes
    humains (tenue à l'écart de l'entraînement) pour que la ROC-AUC reste calculable.
    """
    held_ai = df[df["source"].isin(sources)]
    rest = df[~df["source"].isin(sources)]
    humans = rest[rest["label"] == 0]
    human_test = humans.sample(frac=test_size, random_state=seed)
    train = rest.drop(index=human_test.index)
    test = pd.concat([held_ai, human_test])
    return train, test
