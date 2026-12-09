"""African News Classifier – Gradio app.

    python app.py            # then open http://127.0.0.1:7860

Paste a news article (or just a headline) in one of the 16 MasakhaNEWS
languages. The app detects the language, predicts the topic with
probabilities, highlights the words that drove the decision and lists similar
articles from the MasakhaNEWS archive.

The models are created by ``python -m src.train``; if they are missing, the
app trains them on first launch (about 5 minutes).
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel

from src.data import LANGUAGES
from src.preprocess import make_input

MODEL_DIR = Path(__file__).resolve().parent / "models"
SHORT_INPUT_WORDS = 30      # below this, accuracy drops (see notebook 02)
MIN_LANG_CONFIDENCE = 0.90  # language-ID is 100 % accurate on full test articles, 94 % on headlines
MIN_VOCAB_COVERAGE = 0.50   # share of input words seen in training
AUTO = "Auto-detect"


def load_models():
    if not (MODEL_DIR / "classifiers.joblib").exists() or not (MODEL_DIR / "search_index.joblib").exists():
        print("Models not found: training them now (about 5 minutes)...")
        from src.train import main as train
        train()
    return joblib.load(MODEL_DIR / "classifiers.joblib"), joblib.load(MODEL_DIR / "search_index.joblib")


CLASSIFIERS, SEARCH = load_models()
TOPIC = CLASSIFIERS["topic"]
LANGID = CLASSIFIERS["langid"]
LABELS = CLASSIFIERS["labels_per_lang"]
CLASSES = list(TOPIC.classes_)

# Linear weights of the word features, averaged over the calibration folds: used for explanations.
_word_vec = TOPIC.named_steps["tfidf"].transformer_list[0][1]
_WORD_NAMES = np.array(_word_vec.get_feature_names_out())
_COEF = np.mean([c.estimator.coef_ for c in TOPIC.named_steps["clf"].calibrated_classifiers_], axis=0)
_WORD_COEF = _COEF[:, : len(_WORD_NAMES)]

LANG_CHOICES = [AUTO] + [f"{code} – {name}" for code, name in LANGUAGES.items()]


def explain(text: str, cls: str, k: int = 10) -> list[tuple[str, float]]:
    """Words of the input that push the most towards class ``cls``
    (TF-IDF value x weight of the linear model)."""
    x = _word_vec.transform([text])
    idx = x.indices
    contrib = x.data * _WORD_COEF[CLASSES.index(cls), idx]
    order = np.argsort(contrib)[::-1][:k]
    return [(_WORD_NAMES[idx[i]], float(contrib[i])) for i in order if contrib[i] > 0]


def coverage(text: str) -> float:
    """Share of the input words that exist in the training vocabulary."""
    tokens = re.findall(r"(?u)\b\w+\b", text)
    return float(np.mean([t in _word_vec.vocabulary_ for t in tokens])) if tokens else 0.0


def highlight(raw: str, words: list[str]) -> str:
    """Return the input as HTML with the explaining words highlighted."""
    shown = html.escape(raw[:1500]) + ("…" if len(raw) > 1500 else "")
    for w in sorted({w for p in words for w in p.split()}, key=len, reverse=True):
        if len(w) < 2:
            continue
        shown = re.sub(rf"(?<!\w)({re.escape(html.escape(w))})(?!\w)", r"<mark>\1</mark>", shown,
                       flags=re.IGNORECASE)
    return f"<div style='line-height:1.6'>{shown}</div>"


def similar(text: str, lang: str | None, k: int = 5) -> pd.DataFrame:
    q = SEARCH["vectorizer"].transform([text])
    sims = linear_kernel(q, SEARCH["matrix"]).ravel()
    arch = SEARCH["archive"]
    if lang:
        sims = np.where(arch.lang.values == lang, sims, -1)
    top = np.argsort(sims)[::-1][:k]
    out = arch.iloc[top][["lang", "category", "headline", "url"]].copy()
    out.insert(0, "similarity", sims[top].round(3))
    return out[out.similarity > 0]


def classify(headline: str, body: str, lang_choice: str, same_lang_only: bool):
    raw = f"{headline or ''}\n{body or ''}".strip()
    text = make_input(headline, body)
    empty_table = pd.DataFrame(columns=["similarity", "lang", "category", "headline", "url"])

    # --- unexpected inputs -------------------------------------------------------------
    if not text or not re.search(r"[^\W\d_]", text):
        return {}, "⚠️ Please paste a headline and/or the text of a news article (letters, not only numbers or links).", "", empty_table
    messages = []
    n_words = len(text.split())
    if n_words < SHORT_INPUT_WORDS:
        messages.append(f"⚠️ Short input ({n_words} words): predictions are less reliable "
                        f"below {SHORT_INPUT_WORDS} words. Add the first paragraph if you can.")

    # --- language ----------------------------------------------------------------------
    if lang_choice and lang_choice != AUTO:
        lang = lang_choice.split(" – ")[0]
        messages.append(f"Language chosen by the user: **{LANGUAGES[lang]}**.")
    else:
        p = LANGID.predict_proba([text])[0]
        lang = LANGID.classes_[int(np.argmax(p))]
        conf = float(p.max())
        messages.append(f"Detected language: **{LANGUAGES[lang]}** ({conf:.0%}).")
        if conf < MIN_LANG_CONFIDENCE and coverage(text) < MIN_VOCAB_COVERAGE:
            messages.append("⚠️ **This text does not look like any of the 16 supported languages** "
                            f"(only {coverage(text):.0%} of its words were seen in training). "
                            "The prediction below is unreliable.")
        elif conf < MIN_LANG_CONFIDENCE:
            messages.append("⚠️ The language is uncertain (short text or mixed languages). "
                            "Choose the language manually if you know it.")

    # --- topic -------------------------------------------------------------------------
    proba = TOPIC.predict_proba([text])[0]
    allowed = np.array([c in LABELS[lang] for c in CLASSES])
    proba = np.where(allowed, proba, 0.0)
    proba = proba / proba.sum()
    scores = {c: float(p) for c, p in zip(CLASSES, proba) if p > 0}
    best = max(scores, key=scores.get)
    if scores[best] < 0.5:
        messages.append("ℹ️ The model hesitates between several topics: the article may cover more than one.")
    missing = sorted(set(CLASSES) - set(LABELS[lang]))
    if missing:
        messages.append(f"<small>Topics not available for {LANGUAGES[lang]} in the training data: "
                        f"{', '.join(missing)}.</small>")

    words = explain(text, best)
    expl = ", ".join(f"`{w}`" for w, _ in words) if words else "no single word stands out"
    messages.append(f"**Words that point to _{best}_:** {expl}")

    table = similar(text, lang if same_lang_only else None)
    return scores, "\n\n".join(messages), highlight(raw, [w for w, _ in words]), table


def examples() -> list[list]:
    """Test articles in different languages and topics. The Pidgin example is a known error
    (true: business, predicted: politics) kept on purpose to discuss the limits."""
    arch = SEARCH["archive"]
    picks = []
    for lang, i in [("hau", 280), ("swa", 343), ("yor", 0), ("amh", 81), ("xho", 197),
                    ("fra", 405), ("eng", 5), ("pcm", 2)]:
        row = arch[(arch.lang == lang) & (arch.split == "test")].iloc[i]
        picks.append([row.headline, row.snippet, AUTO, True])
    return picks


with gr.Blocks(title="African News Classifier") as demo:
    gr.Markdown(
        "# 🌍 African News Classifier\n"
        "Topic classification of news in **16 languages**: Amharic, English, French, Hausa, Igbo, Lingala, "
        "Luganda, Oromo, Nigerian Pidgin, Kirundi, Shona, Somali, Swahili, Tigrinya, isiXhosa, Yoruba. "
        "Trained on [MasakhaNEWS](https://github.com/masakhane-io/masakhane-news) "
        "(word + character TF-IDF, linear SVM)."
    )
    with gr.Row():
        with gr.Column(scale=3):
            headline = gr.Textbox(label="Headline", lines=1)
            body = gr.Textbox(label="Article text (optional but recommended)", lines=8)
            with gr.Row():
                lang = gr.Dropdown(LANG_CHOICES, value=AUTO, label="Language")
                same_lang = gr.Checkbox(value=True, label="Similar articles in the same language only")
            btn = gr.Button("Classify", variant="primary")
        with gr.Column(scale=2):
            label = gr.Label(label="Predicted topic", num_top_classes=4)
            info = gr.Markdown()
    gr.Markdown("### Input with the explaining words highlighted")
    shown = gr.HTML()
    gr.Markdown("### Similar articles in the MasakhaNEWS archive")
    table = gr.Dataframe(wrap=True)
    gr.Examples(examples(), inputs=[headline, body, lang, same_lang])

    inputs = [headline, body, lang, same_lang]
    outputs = [label, info, shown, table]
    btn.click(classify, inputs, outputs)
    headline.submit(classify, inputs, outputs)

if __name__ == "__main__":
    demo.launch()
