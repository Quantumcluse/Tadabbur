"""Measures how often the expected verse is among the first results.

Compares the semantic search with a plain keyword search (TF-IDF).
Run from the repository folder: python -m evaluation.evaluate
"""

import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from tadabbur.search import VerseSearch, load_encoder
from tadabbur.verses import load_verses

QUERIES = Path(__file__).with_name("queries.csv")
DEPTH = 10


def load_queries():
    with QUERIES.open(encoding="utf-8", newline="") as file:
        return [(row["query"], set(row["expected"].split())) for row in csv.DictReader(file)]


def first_rank(results, expected):
    """Position of the first expected verse, starting at 1, or None."""
    return next((i for i, verse in enumerate(results, 1) if verse in expected), None)


def summarize(ranks):
    found = [rank for rank in ranks if rank]
    return {
        "top 1": sum(rank == 1 for rank in found) / len(ranks),
        "top 5": sum(rank <= 5 for rank in found) / len(ranks),
        "top 10": len(found) / len(ranks),
        "MRR": sum(1 / rank for rank in found) / len(ranks),
    }


def main():
    verses, queries = load_verses(), load_queries()
    keys = [f"{s}:{a}" for s, a in zip(verses["Surah"], verses["Ayat"])]
    unknown = set().union(*(expected for _, expected in queries)) - set(keys)
    if unknown:
        raise SystemExit(f"Not in the dataset: {sorted(unknown)}")

    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = vectorizer.fit_transform(verses["Verse"])

    def keyword(query):
        scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
        return [keys[i] for i in scores.argsort(kind="stable")[::-1][:DEPTH] if scores[i] > 0]

    engine = VerseSearch(verses, load_encoder())

    def semantic(query):
        return [f"{m.surah}:{m.ayah}" for m in engine.search(query, DEPTH)]

    ranks = {name: [first_rank(find(q), e) for q, e in queries] for name, find in
             (("keyword", keyword), ("semantic", semantic))}
    print(f"{'rank of the expected verse':<52}keyword  semantic")
    for (query, _), a, b in zip(queries, *ranks.values()):
        print(f"{query:<52}{a or '-':>7}  {b or '-':>8}")
    print()
    for name, values in ranks.items():
        print(name, "  ".join(f"{k} {v:.2f}" for k, v in summarize(values).items()), f"({len(values)} queries)")


if __name__ == "__main__":
    main()
