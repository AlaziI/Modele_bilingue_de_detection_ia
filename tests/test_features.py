import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.features import BPENgramAnalyzer, build_vectorizer, train_bpe_tokenizer  # noqa: E402

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Students should be allowed to choose their summer projects.",
    "Limiting car usage reduces pollution and improves public health.",
] * 10


def test_ngrams_ont_entre_3_et_5_tokens():
    tok = train_bpe_tokenizer(TEXTS, vocab_size=300)
    analyzer = BPENgramAnalyzer(tok, (3, 5))
    n_tokens = len(analyzer.tokens(TEXTS[0]))
    ngrams = analyzer(TEXTS[0])
    assert len(ngrams) == sum(n_tokens - n + 1 for n in (3, 4, 5))
    assert all(3 <= len(g.split(" ")) <= 5 for g in ngrams)


def test_vectorizer_picklable_et_deterministe():
    tok = train_bpe_tokenizer(TEXTS, vocab_size=300)
    vec = build_vectorizer(tok, (3, 5), n_features=2**12).fit(TEXTS)
    clone = pickle.loads(pickle.dumps(vec))
    a, b = vec.transform(TEXTS[:2]), clone.transform(TEXTS[:2])
    assert (a != b).nnz == 0
    assert a.min() >= 0   # requis par MultinomialNB
