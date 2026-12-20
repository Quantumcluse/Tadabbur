# Tadabbur

Finds Qur'anic verses that speak to how someone feels, described in their own words.

Tadabbur matches a free-text prompt to English verse translations using sentence embeddings and FAISS similarity search. One variant adds sentiment filtering and asks Gemini for a short reflection on the verse it finds.

## Use it

```bash
pip install -r requirements.txt
streamlit run app.py                                  # web page
python -m tadabbur search "I feel overwhelmed"        # command line
python -m tadabbur feel anxious
```

The first run downloads the embedding model and embeds all verses, which takes a few minutes on a CPU. The result is cached in `.cache/`.

A reflection by Gemini is optional: set the environment variable `GEMINI_API_KEY`, then use `--reflect` or the button on the page. This sends your text and the verse to Google. The Gemini call is tested only with a stand-in, not with the real service.

The verses are found by a computer and shown without their context. For their meaning, ask a scholar or read a tafsir.

## Test

```bash
pip install pytest
python -m pytest
python -m evaluation.evaluate    # compares semantic with keyword search on labelled queries
```

Share of 32 queries for which an expected verse is among the first results:

| Search | Top 1 | Top 5 | Top 10 |
|---|---|---|---|
| Keywords (TF-IDF) | 16% | 25% | 28% |
| Meaning (this project) | 34% | 56% | 62% |

This is a small set, and the queries were written with the verses at hand. Expect misses: for more than a third of the queries no expected verse is in the first ten.

## Original notebooks

| Folder | What it does | Built with |
|---|---|---|
| `semantic_engine/` | Semantic search: embeds the 6,236 verse records with `all-MiniLM-L6-v2` and returns the closest verses to any query. | Sentence Transformers, FAISS |
| `therapy_module/` | Emotion-prompted retrieval: you pick an emotion and it returns verses that match it. | Sentence Transformers |
| `spiritual_agent/` | Spiritual helper: averages GloVe vectors for retrieval, filters candidates with VADER sentiment, and prompts Gemini for a reflection. | GloVe, FAISS, NLTK VADER, Gemini |

Each folder has a notebook (`.ipynb`) and the same code exported as a script (`.py`).

### Notebook setup

Install `jupyter` and `google-generativeai` as well.

- **Dataset**: `dataset/Quran_dataset.xlsx`. The scripts were written in Google Colab and load it from Colab paths such as `/content/Qur'an Dataset.xlsx`; change the path near the top of each script to `dataset/Quran_dataset.xlsx` to run locally.
- **GloVe** (spiritual helper only): download `glove.6B.100d.txt` from the [Stanford GloVe page](https://nlp.stanford.edu/projects/glove/) and put it next to the script.
- **Gemini API key** (spiritual helper only): create a `.env` file containing `GEMINI_API_KEY=your-key`.
- **VADER**: run `python -c "import nltk; nltk.download('vader_lexicon')"` once.

### Running the notebooks

The easiest way is to open the notebooks in Google Colab or Jupyter and run the cells in order:

```bash
jupyter notebook semantic_engine/Semantic_Search.ipynb
```

The `.py` exports still contain Colab-only lines (`!pip install …`, `google.colab` imports). Remove those before running them with plain Python.

## Status

The package in `tadabbur/` combines semantic search, emotion search and the reflection. The GloVe and VADER variant exists only in the notebook.
