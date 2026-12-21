"""Tokenisation BPE et vectorisation TF-IDF sur n-grammes de tokens.

Différences avec le notebook Kaggle d'origine (voir reports/phase2_environnement.md) :
- le tokenizer BPE est appris sur le corpus d'ENTRAÎNEMENT (et non sur le test) ;
- le vocabulaire n-grammes est remplacé par un hachage (HashingVectorizer), ce qui
  borne la mémoire et permet de vectoriser n'importe quel nouveau texte (API) ;
- la tokenisation est faite à la volée dans l'analyseur, sans stocker les listes
  de tokens de tout le corpus en mémoire.
"""
import numpy as np
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline

SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]


def train_bpe_tokenizer(texts, vocab_size: int = 30522, lowercase: bool = False,
                        batch_size: int = 1000) -> Tokenizer:
    """Apprend un tokenizer Byte-Pair Encoding (niveau octet) sur une liste de textes."""
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    norms = [normalizers.NFC()] + ([normalizers.Lowercase()] if lowercase else [])
    tokenizer.normalizer = normalizers.Sequence(norms)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS)

    texts = list(texts)

    def batches():
        for i in range(0, len(texts), batch_size):
            yield texts[i:i + batch_size]

    tokenizer.train_from_iterator(batches(), trainer=trainer, length=len(texts))
    return tokenizer


class BPENgramAnalyzer:
    """Transforme un texte brut en n-grammes de tokens BPE (chaînes « tok1 tok2 tok3 »).

    Objet picklable : il est sauvegardé avec le modèle et réutilisé tel quel par l'API.
    """

    def __init__(self, tokenizer: Tokenizer, ngram_range=(3, 5)):
        self.tokenizer = tokenizer
        self.ngram_range = tuple(ngram_range)

    def tokens(self, text: str) -> list[str]:
        return self.tokenizer.encode(text).tokens

    def __call__(self, text: str) -> list[str]:
        toks = self.tokens(text)
        lo, hi = self.ngram_range
        return [" ".join(toks[i:i + n])
                for n in range(lo, hi + 1)
                for i in range(len(toks) - n + 1)]


def build_vectorizer(tokenizer: Tokenizer, ngram_range=(3, 5), n_features: int = 2**21) -> Pipeline:
    """Hachage des n-grammes (comptages bruts) puis pondération TF-IDF sous-linéaire."""
    return Pipeline([
        ("hash", HashingVectorizer(
            analyzer=BPENgramAnalyzer(tokenizer, ngram_range),
            n_features=n_features,
            alternate_sign=False,   # valeurs positives : requis par MultinomialNB
            norm=None,              # la normalisation L2 est faite par TfidfTransformer
            dtype=np.float32,       # moitié moins de RAM que float64
        )),
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
    ])
