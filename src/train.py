"""Train the models used by the app and save them in ``models/``.

    python -m src.train

* topic classifier: word + character TF-IDF + linear SVM (best model of
  notebook 02), calibrated to give probabilities, trained on train + dev;
* language identifier: character TF-IDF + linear SVM on the 16 languages,
  used when the user does not choose the language;
* search index: word TF-IDF of every article, for "similar articles".

Takes about 5 minutes on a laptop. The test set is used only by the search
index (as an archive to search in), never to train the classifiers.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import labels_per_language, load
from .models import build
from .preprocess import make_input

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
GRID_FILE = ROOT / "results" / "tfidf_dev_grid.csv"


def best_c(features: str = "word+char_tfidf") -> float:
    """C selected on the dev set in notebook 02 (falls back to 1.0)."""
    if GRID_FILE.exists():
        grid = pd.read_csv(GRID_FILE, index_col=0)
        return float(grid[features].idxmax())
    return 1.0


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    df = load()
    df["x"] = [make_input(h, t) for h, t in zip(df.headline, df.text)]
    fit = df[df.split.isin(["train", "dev"])]

    t0 = time.time()
    C = best_c()
    topic = build("word+char_tfidf", C=C, calibrated=True).fit(fit.x, fit.category)
    print(f"topic classifier (C={C}) trained in {time.time() - t0:.0f}s")

    t0 = time.time()
    langid = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2,
                                  sublinear_tf=True, max_features=100_000)),
        ("clf", CalibratedClassifierCV(LinearSVC(C=1.0), cv=3)),
    ]).fit(fit.x, fit.lang)
    print(f"language identifier trained in {time.time() - t0:.0f}s")

    t0 = time.time()
    search_text = [make_input(h, t, max_words=120) for h, t in zip(df.headline, df.text)]
    search_vec = TfidfVectorizer(analyzer="word", min_df=2, sublinear_tf=True, max_features=150_000,
                                 token_pattern=r"(?u)\b\w+\b", dtype="float32")
    search_matrix = search_vec.fit_transform(search_text)
    archive = df[["lang", "split", "category", "headline", "url"]].reset_index(drop=True)
    archive["snippet"] = df.text.str.slice(0, 1500).values  # used for the app examples
    print(f"search index built in {time.time() - t0:.0f}s")

    joblib.dump({"topic": topic, "langid": langid, "labels_per_lang": labels_per_language()},
                MODEL_DIR / "classifiers.joblib", compress=3)
    joblib.dump({"vectorizer": search_vec, "matrix": search_matrix, "archive": archive},
                MODEL_DIR / "search_index.joblib", compress=3)
    for f in MODEL_DIR.glob("*.joblib"):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
