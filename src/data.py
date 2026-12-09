"""Download and load the MasakhaNEWS dataset.

MasakhaNEWS (Adelani et al., 2023) is a news topic classification benchmark
covering 16 languages spoken in Africa. The same data is published on the
Hugging Face Hub (``masakhane/masakhanews``) and in the official GitHub
repository (``masakhane-io/masakhane-news``). We download the TSV files from
GitHub at a pinned commit so that every run uses exactly the same data.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

# Pinned commit of https://github.com/masakhane-io/masakhane-news
COMMIT = "819be052e79e0a600e0ed4a7356594681cb5c4f3"
BASE_URL = f"https://raw.githubusercontent.com/masakhane-io/masakhane-news/{COMMIT}/data"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

LANGUAGES = {
    "amh": "Amharic",
    "eng": "English (Nigerian/African outlets)",
    "fra": "French (African outlets)",
    "hau": "Hausa",
    "ibo": "Igbo",
    "lin": "Lingala",
    "lug": "Luganda",
    "orm": "Afaan Oromoo",
    "pcm": "Nigerian Pidgin",
    "run": "Kirundi",
    "sna": "chiShona",
    "som": "Somali",
    "swa": "Kiswahili",
    "tir": "Tigrinya",
    "xho": "isiXhosa",
    "yor": "Yoruba",
}
SPLITS = ("train", "dev", "test")
CATEGORIES = ["business", "entertainment", "health", "politics", "religion", "sports", "technology"]


def download(force: bool = False) -> Path:
    """Download all TSV files into ``data/raw/<lang>/<split>.tsv``."""
    for lang in LANGUAGES:
        lang_dir = RAW_DIR / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        for name in [f"{s}.tsv" for s in SPLITS] + ["labels.txt"]:
            target = lang_dir / name
            if target.exists() and not force:
                continue
            url = f"{BASE_URL}/{lang}/{name}"
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, target)
    return RAW_DIR


def load(languages: list[str] | None = None, splits: tuple[str, ...] = SPLITS) -> pd.DataFrame:
    """Return one DataFrame with columns
    ``lang, split, category, headline, text, url``.

    The data is downloaded on first use.
    """
    languages = languages or list(LANGUAGES)
    if not all((RAW_DIR / l / "test.tsv").exists() for l in languages):
        download()
    frames = []
    for lang in languages:
        for split in splits:
            df = pd.read_csv(RAW_DIR / lang / f"{split}.tsv", sep="\t")
            df.insert(0, "split", split)
            df.insert(0, "lang", lang)
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["headline"] = df["headline"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    return df


def labels_per_language() -> dict[str, list[str]]:
    """Categories that exist in each language (not every language has all 7)."""
    if not (RAW_DIR / "yor" / "labels.txt").exists():
        download()
    return {l: (RAW_DIR / l / "labels.txt").read_text().split() for l in LANGUAGES}


if __name__ == "__main__":
    download()
    data = load()
    print(data.groupby(["lang", "split"]).size().unstack())
