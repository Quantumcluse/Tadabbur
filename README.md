# Tadabbur

Finds Qur'anic verses that speak to how someone feels, described in their own words.

Tadabbur matches a free-text prompt to English verse translations using sentence embeddings and FAISS similarity search. One variant adds sentiment filtering and asks Gemini for a short reflection on the verse it finds.

## Modules

| Folder | What it does | Built with |
|---|---|---|
| `semantic_engine/` | Semantic search: embeds the 6,436 verse records with `all-MiniLM-L6-v2` and returns the closest verses to any query. | Sentence Transformers, FAISS |
| `therapy_module/` | Emotion-prompted retrieval: you pick an emotion and it returns verses that match it. | Sentence Transformers |
| `spiritual_agent/` | Spiritual helper: averages GloVe vectors for retrieval, filters candidates with VADER sentiment, and prompts Gemini for a reflection. | GloVe, FAISS, NLTK VADER, Gemini |

Each folder has a notebook (`.ipynb`) and the same code exported as a script (`.py`).

## Setup

```bash
pip install -r requirements.txt
```

- **Dataset**: `dataset/Quran_dataset.xlsx`. The scripts were written in Google Colab and load it from Colab paths such as `/content/Qur'an Dataset.xlsx`; change the path near the top of each script to `dataset/Quran_dataset.xlsx` to run locally.
- **GloVe** (spiritual helper only): download `glove.6B.100d.txt` from the [Stanford GloVe page](https://nlp.stanford.edu/projects/glove/) and put it next to the script.
- **Gemini API key** (spiritual helper only): create a `.env` file containing `GEMINI_API_KEY=your-key`.
- **VADER**: run `python -c "import nltk; nltk.download('vader_lexicon')"` once.

## Running

The easiest way is to open the notebooks in Google Colab or Jupyter and run the cells in order:

```bash
jupyter notebook semantic_engine/Semantic_Search.ipynb
```

The `.py` exports still contain Colab-only lines (`!pip install …`, `google.colab` imports). Remove those before running them with plain Python.

## Status

Three notebook prototypes. Ideas for next steps: a single command-line or web interface over the three modules, and a small labelled set of prompts to measure retrieval quality.
