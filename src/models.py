"""Model definitions shared by the notebooks, the training script and the app.

All models are TF-IDF features + a linear SVM. A first trial with logistic
regression gave similar or lower dev scores and was 10-20x slower to train on
our 2-CPU machine, so we kept LinearSVC. For the app, the final SVM is wrapped
in ``CalibratedClassifierCV`` to turn its scores into probabilities.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

WORD_PATTERN = r"(?u)\b\w+\b"  # keep 1-letter words, frequent in Yoruba/Igbo


def word_vectorizer(max_features: int = 300_000) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           max_features=max_features, token_pattern=WORD_PATTERN)


def char_vectorizer(n_features: int = 2**19) -> Pipeline:
    """Character n-grams 2-5 inside word boundaries: robust to rich
    morphology, spelling variation and missing diacritics, and needs no
    tokenizer for the Ge'ez script (Amharic, Tigrinya).

    The n-grams are *hashed* into 2^19 columns instead of being stored in a
    vocabulary: the corpus has millions of distinct character n-grams and a
    vocabulary-based TfidfVectorizer ran out of memory (4 GB) on our machine.
    Hash collisions are rare at this size and have little effect on accuracy.
    """
    return Pipeline([
        ("hash", HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=n_features,
                                   alternate_sign=False, norm=None)),
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
    ])


def word_char_vectorizer() -> FeatureUnion:
    return FeatureUnion([("word", word_vectorizer(200_000)), ("char", char_vectorizer())])


VECTORIZERS = {
    "word_tfidf": word_vectorizer,
    "char_tfidf": char_vectorizer,
    "word+char_tfidf": word_char_vectorizer,
}


def build(features: str = "word+char_tfidf", C: float = 1.0, calibrated: bool = False) -> Pipeline:
    clf = LinearSVC(C=C)
    if calibrated:
        clf = CalibratedClassifierCV(clf, cv=3)
    return Pipeline([("tfidf", VECTORIZERS[features]()), ("clf", clf)])


def masked_argmax(scores: np.ndarray, classes, langs, labels_per_lang) -> np.ndarray:
    """Pick the best class among the categories that exist in each article's
    language (e.g. Amharic has no 'religion' class in MasakhaNEWS)."""
    classes = list(classes)
    out = []
    for s, lang in zip(scores, langs):
        allowed = np.array([c in labels_per_lang[lang] for c in classes])
        out.append(classes[int(np.argmax(np.where(allowed, s, -np.inf)))])
    return np.array(out)
