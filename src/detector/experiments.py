"""Outils communs aux expériences : entraîner les 4 modèles et renvoyer leurs probabilités."""
import pandas as pd
from sklearn.base import clone

from .config import Config
from .features import build_vectorizer, train_bpe_tokenizer
from .models import build_ensemble

# Familles de générateurs, regroupées d'après les noms de sources du corpus DAIGT v2.
# « radek_500 » n'indique pas son modèle d'origine : il n'est rattaché à aucune famille
# et reste toujours dans l'entraînement.
FAMILLES = {
    "Mistral": ["mistral7binstruct_v1", "mistral7binstruct_v2", "mistralai/Mistral-7B-Instruct-v0.1"],
    "Llama": ["llama2_chat", "NousResearch/Llama-2-7b-chat-hf", "llama_70b_v1"],
    "Claude": ["darragh_claude_v6", "darragh_claude_v7"],
    "PaLM": ["kingki19_palm", "palm-text-bison1"],
    "GPT": ["chat_gpt_moth", "radekgpt4"],
    "Falcon": ["falcon_180b_v1"],
    "Cohere": ["cohere-command"],
}


def fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Pipeline complet (BPE + TF-IDF + 4 modèles) appris sur `train_df`.
    Renvoie, pour chaque texte de `test_df`, la probabilité IA donnée par chaque modèle."""
    tokenizer = train_bpe_tokenizer(train_df["text"], cfg.vocab_size, cfg.lowercase)
    vec = build_vectorizer(tokenizer, cfg.ngram_range, cfg.n_features)
    X_train, X_test = vec.fit_transform(train_df["text"]), vec.transform(test_df["text"])
    out = test_df[["id", "label", "source", "prompt_name"]].copy()
    for name, est in build_ensemble(cfg).estimators:
        out[name] = clone(est).fit(X_train, train_df["label"].values).predict_proba(X_test)[:, 1]
    return out
