"""Text preprocessing adapted to MasakhaNEWS.

Design choices (see notebooks/01_exploration.ipynb for the evidence):

* Unicode NFC normalisation, *not* accent stripping: tone marks and
  under-dots carry meaning in Yoruba and Igbo (e.g. "ọjà"), and Amharic /
  Tigrinya use the Ge'ez script, so ASCII folding would destroy information.
* Lower-casing (Ge'ez has no case, so this only affects Latin scripts).
* URLs, e-mail addresses and photo/video credit lines are removed: they are
  outlet boilerplate, not topic signal, and URLs sometimes contain the label
  itself (e.g. ``/news/business-63285246``).
* No stop-word list and no stemming: no reliable resources exist for most of
  these languages. TF-IDF down-weights frequent words anyway, and character
  n-grams act as a language-independent substitute for stemming in these
  morphologically rich languages (Swahili, isiXhosa, Kirundi...).
"""

from __future__ import annotations

import re
import unicodedata

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
# Hausa BBC credit lines ("Ɗaukar bidiyo/Tacewa: ...", "gabatarwa: ...")
_CREDITS = re.compile(r"(ɗaukar bidiyo|tacewa|gabatarwa)\s*[:/][^.\n]*", re.IGNORECASE)
_SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    """Normalise one string."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _CREDITS.sub(" ", text)
    text = text.lower()
    return _SPACES.sub(" ", text).strip()


MAX_WORDS = 300


def make_input(headline: str, text: str, max_words: int = MAX_WORDS) -> str:
    """Model input: headline followed by the body, cut to ``max_words``.

    The headline is short but very informative, so it is placed first and
    kept even when the body is empty. Articles go up to 7,800 words but the
    topic of a news article is stated in its first paragraphs. Truncating at
    300 words (close to the median length) keeps training time and memory
    low on a laptop. Notebook 02 measures the cost: about 1 point of dev
    macro-F1 with the word model.
    """
    words = clean(f"{headline or ''} . {text or ''}").strip(" .").split()
    return " ".join(words[:max_words])
