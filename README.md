# African News Classifier 🌍
[Try the live Gradio demo on Hugging Face](https://huggingface.co/spaces/joellykaky/african-news-classifier)
NLP capstone project, topic 6. The project classifies news articles written in **16 languages spoken in
Africa** into 7 topics. A web app lets anyone paste an article and get its topic, the words behind the
decision and similar articles.

![Test macro-F1 per language](results/figures/test_f1_per_language.png)

## 1. Problem and users

Thousands of news articles are published every day in Hausa, Swahili, Yoruba, Amharic, Somali...,
but most NLP tools only work in English or French.

**Who it is for:**
- **media monitoring teams, NGOs and researchers** who follow news in several African languages they
  cannot all read (for example, to find every health article about an epidemic, in every language);
- **local news websites** that want to tag their archive by topic automatically.

**Task:** given a headline and (optionally) the text of an article, predict one of
`business, entertainment, health, politics, religion, sports, technology`.

## 2. Data

[**MasakhaNEWS**](https://github.com/masakhane-io/masakhane-news) (Adelani et al., 2023, *MasakhaNEWS: News
Topic Classification for African languages*), a public dataset made by the Masakhane community. It is
also on the Hugging Face Hub as [`masakhane/masakhanews`](https://huggingface.co/datasets/masakhane/masakhanews).
`src/data.py` downloads the same TSV files from the official GitHub repository at a pinned commit, so
every run uses exactly the same data.

| | |
|---|---|
| Languages | Amharic, English, French, Hausa, Igbo, Lingala, Luganda, Oromo, Nigerian Pidgin, Kirundi, Shona, Somali, Swahili, Tigrinya, isiXhosa, Yoruba |
| Size | 31,088 articles: 21,734 train / 3,112 dev / 6,242 test (official splits) |
| Per language | 608 (Lingala) to 3,309 (English) training articles: a **low-resource** setting |
| Classes | 4 to 7 per language: not every language has every category |
| Scripts | Latin (with tone marks in Yoruba/Igbo) and Ge'ez (Amharic, Tigrinya) |

**What the exploration found** (`notebooks/01_exploration.ipynb`):
- **Imbalance**: e.g. Swahili has 500 health articles but 98 entertainment. Religion and technology are rare
  → we use **macro-F1**, computed per language and averaged over the 16 languages.
- **Missing classes** (Amharic has no religion, entertainment or technology articles) → predictions are
  restricted to the categories that exist in the article's language.
- **Quality**: 65 articles have fewer than 10 words, there is boilerplate (video credits, "reload the page"),
  and **73 test articles (1 %) are exact copies of training articles** (mostly Amharic and Igbo). About 8 % of
  these copies have a different label, so there is some label noise.
- **Biases**: 12 of the 16 languages come almost only from **BBC** language services (Lingala and Shona from
  VOA, Luganda from Gambuuze). Most articles date from 2019-2023, so *health* is largely COVID-19 coverage.
  11.6 % of URLs contain the label (e.g. `/sport-52284120`), so we never use URLs.

![Label distribution](results/figures/label_distribution.png)

## 3. Pipeline

```
headline + text ──► cleaning ──► TF-IDF features ──► linear SVM ──► topic (restricted to the language's classes)
                    (NFC, lower,    word 1-2 grams                    + probabilities (calibration)
                    no URLs,      + char 2-5 grams                    + explaining words
                    300 words)                                        + similar articles (word TF-IDF search)
```

**Choices and reasons**
- **Preprocessing** (`src/preprocess.py`): Unicode NFC normalisation, **no accent stripping** (Yoruba/Igbo
  tone marks carry meaning), lower-casing, removal of URLs, e-mails and Hausa video credits. No stop-word
  lists and no stemming: they do not exist for most of these languages, and character n-grams play the
  role of stemming. Inputs are cut to the headline + the first 300 words (training time and memory).
- **Representation**: word n-grams vs **character n-grams** (robust to rich morphology, spelling and
  diacritic variation, no tokenizer needed for Ge'ez). Character n-grams are hashed (2^19 columns), because
  a full vocabulary of millions of n-grams did not fit in memory.
- **Model**: linear SVM (`LinearSVC`). Logistic regression gave similar dev scores but was 10-20x slower;
  for the app, the SVM is calibrated (`CalibratedClassifierCV`) to output probabilities.
- **One multilingual model** trained on all 16 languages, compared with one model per language.
- **Language identification** (character TF-IDF + SVM, 100 % accuracy on full test articles, 94 % on
  headlines only) so the user does not have to choose the language.
- Hyper-parameter `C` chosen on the **dev set**; the test set is used once per model.

## 4. Results

Test set, macro-F1 averaged over the 16 languages (`notebooks/02_evaluation.ipynb`):

| Model | avg macro-F1 | avg accuracy | worst language |
|---|---|---|---|
| Majority class | 0.089 | 0.304 | |
| Word TF-IDF + SVM | 0.846 | 0.878 | Somali 0.637 |
| Character TF-IDF + SVM | 0.848 | 0.878 | Somali 0.707 |
| **Word + character TF-IDF + SVM** (app model) | **0.850** | **0.881** | Somali 0.676 |
| Character TF-IDF, one model per language | 0.844 | 0.880 | Somali 0.668 |
| Character TF-IDF, headline only | 0.780 | 0.818 | Somali 0.659 |
| LaBSE embeddings + logistic regression | *run notebook 03* | | |
| multilingual-E5 embeddings + logistic regression | *run notebook 03* | | |

Per-language scores: [`results/tfidf_test_macro_f1_per_language.csv`](results/tfidf_test_macro_f1_per_language.csv).

**Main findings**
1. All models are far above the baseline, but **the three TF-IDF representations are very close on
   average** (differences of 0.4 points, about the noise level of the test set).
2. **The best representation depends on the language**: character n-grams gain +7 points in Somali, +5 in
   Oromo, +4 in Tigrinya (agglutinative morphology, Ge'ez script); word n-grams are better in Lingala, Igbo
   and Swahili.
3. **One multilingual model ≈ one model per language** (0.850 vs 0.844). The single model shares names and
   loanwords across languages and is simpler to deploy; per-language models are better for Hausa and Amharic.
4. **Headlines alone lose 7 points**, and cutting texts at 300 words costs about 1 point on dev.

**Error analysis**
- Most errors are between **overlapping topics**: business ↔ politics (interest rates, budgets), health ↔
  politics (COVID-19 measures). Many of them are debatable even for a human.
- **Technology is the hardest class** (F1 0.75): rare and close to business. Sports is the easiest (0.97).
- **Short texts**: 68 % accuracy under 30 words vs about 89 % above 100 words.
- The most important words are multilingual and sensible (*biashara*, *ahịa*, ዶላር for business; *kanisa*,
  *ijọ*, *musulunci* for religion), but some reveal **time and source bias** (*sunak*, *biden*, *nhs*, *inec*).

![Confusion matrix](results/figures/confusion_matrix.png)

**Limits**
- Trained mostly on BBC articles from 2019-2023: expect lower accuracy on other outlets, social media and
  recent events.
- One label per article, while many articles cover two topics.
- The app can only predict categories that exist in the training data of the detected language.
- Languages outside the 16 are not supported (the app detects this and warns the user).

## 5. The application

Gradio app (`app.py`):
- paste a **headline and/or text** in any of the 16 languages;
- **automatic language detection** (or manual choice);
- **topic with probabilities**, restricted to the categories of that language;
- **explanation**: the words that pushed towards the predicted topic, highlighted in the text;
- **similar articles** from the MasakhaNEWS archive (same language or all languages);
- **unexpected input handled**: empty text, numbers or links only, very short text (warning), unsupported
  language (warning based on language-ID confidence and vocabulary coverage), topics that hesitate.

### How to run

```bash
git clone https://github.com/SuzyJoelly/nlp-capstone-masakha.git
cd nlp-capstone-masakha
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train      # downloads the data and trains the models (~6 min, ~4 GB RAM)
python app.py            # open http://127.0.0.1:7860
```

If `models/` is missing, `app.py` trains the models itself on first launch. Data (`data/raw/`) and models
(`models/`, ~130 MB) are not committed: they are re-created by the code.

To publish on **Hugging Face Spaces**: create a Gradio Space, push `app.py`, `src/`, `results/` and
`requirements.txt`. The models are trained at the first start of the Space.

### Reproduce the analysis

```bash
jupyter notebook notebooks/
```
- `01_exploration.ipynb`: size, labels, lengths, quality, biases;
- `02_evaluation.ipynb`: model comparison, per-language results, error analysis (~15 min on CPU);
- `03_embeddings_colab.ipynb`: LaBSE and multilingual-E5 vs TF-IDF, cross-lingual search
  (open in Google Colab with a GPU, ~15 min).

## 6. Repository structure

```
├── app.py                         Gradio application
├── src/
│   ├── data.py                    download and load MasakhaNEWS
│   ├── preprocess.py              text cleaning
│   ├── models.py                  TF-IDF + SVM models, language-aware prediction
│   └── train.py                   trains and saves the models of the app
├── notebooks/                     exploration, evaluation, embeddings (Colab)
├── results/                       metrics (CSV) and figures
└── requirements.txt
```

## 7. Team: who did what

| Member | Contribution |
|---|---|
| *KAKY SUZY Joelly* | *Set up the public GitHub repository, deployed the Gradio app on Hugging Face, and tested the live demo* |
| *Louis Xharles Nguetta* | *Explored the MasakhaNEWS dataset, compared model performance across languages, and reviewed classification errors* |
| *Name 3* | *e.g. Gradio app, presentation* |

AI assistants were used during the project, as allowed by the course rules. Every member can explain and
modify every part of the code.

## References

- D. I. Adelani et al. (2023). *MasakhaNEWS: News Topic Classification for African languages.* IJCNLP-AACL 2023.
- Data: https://github.com/masakhane-io/masakhane-news (license: see the dataset repository).
