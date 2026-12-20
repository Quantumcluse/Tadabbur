import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from evaluation.evaluate import first_rank, load_queries, summarize
from tadabbur import __main__ as cli
from tadabbur.emotions import EMOTIONS, verse_for
from tadabbur.reflection import reflect
from tadabbur.search import VerseSearch
from tadabbur.verses import load_verses

WORDS = ["hope", "bees", "water", "patience"]


class FakeEncoder:
    """Counts a few words, so tests need no model download."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return [[0.01 + text.lower().count(word) for word in WORDS] for text in texts]


@pytest.fixture
def verses():
    texts = ["Do not lose hope", "The bees make honey", "Life from water", "Seek help in patience"]
    return pd.DataFrame({"Name": "Test", "Surah": 1, "Ayat": range(1, 5), "Verse": texts})


@pytest.fixture
def search(verses):
    return VerseSearch(verses, FakeEncoder(), cache=None)


def test_dataset_is_the_whole_quran():
    verses = load_verses()
    assert len(verses) == 6236
    assert verses["Surah"].nunique() == 114
    assert not verses.duplicated(["Surah", "Ayat"]).any()
    assert verses["Verse"].str.len().min() > 0


def test_dataset_without_verse_column_is_rejected(tmp_path):
    path = tmp_path / "wrong.xlsx"
    pd.DataFrame({"Name": ["a"], "Surah": [1], "Ayat": [1]}).to_excel(path, index=False)
    with pytest.raises(ValueError, match="Verse"):
        load_verses(path)


def test_best_match_comes_first(search):
    matches = search.search("tell me about bees", 3)
    assert matches[0].reference == "Surah Test (1:2)"
    assert [m.score for m in matches] == sorted((m.score for m in matches), reverse=True)
    assert len(matches) == 3


def test_limits_and_empty_queries(search):
    assert len(search.search("water", 100)) == 4
    assert len(search.search("water", 0)) == 1
    with pytest.raises(ValueError):
        search.search("  ")


def test_vectors_are_cached_until_the_verses_change(verses, tmp_path):
    VerseSearch(verses, FakeEncoder(), tmp_path)
    second = FakeEncoder()
    VerseSearch(verses, second, tmp_path)
    assert second.calls == 0
    changed = verses.assign(Verse=verses["Verse"] + ".")
    VerseSearch(changed, second, tmp_path)
    assert second.calls == 1


def test_emotions(search):
    for emotion in EMOTIONS:
        assert verse_for(emotion, search, rng=random.Random(1)).text
    with pytest.raises(ValueError, match="Unknown emotion"):
        verse_for("hungry", search)


def fake_client(text):
    sent = {}

    def generate_content(model, contents):
        sent.update(model=model, contents=contents)
        return SimpleNamespace(text=text)

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), sent


def test_reflection_sends_the_feeling_and_the_verse(search):
    client, sent = fake_client(" Be patient. ")
    verse = search.search("patience")[0]
    assert reflect("I am tired", verse, client) == "Be patient."
    assert "I am tired" in sent["contents"] and verse.text in sent["contents"]


def test_reflection_problems_are_reported(search, monkeypatch):
    verse = search.search("patience")[0]
    with pytest.raises(RuntimeError, match="no text"):
        reflect("x", verse, fake_client(None)[0])
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        reflect("x", verse)


def test_command_line(monkeypatch, capsys, verses):
    monkeypatch.setattr(cli, "load_verses", lambda: verses)
    monkeypatch.setattr(cli, "load_encoder", FakeEncoder)
    monkeypatch.setattr(cli, "VerseSearch", lambda v, e: VerseSearch(v, e, cache=None))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert cli.main(["search", "water", "-n", "1"]) == 0
    assert "Life from water" in capsys.readouterr().out
    assert cli.main(["feel", "anxious"]) == 0
    assert cli.main(["search", "water", "--reflect"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_evaluation_numbers():
    assert first_rank(["1:1", "2:2"], {"2:2"}) == 2
    assert first_rank(["1:1"], {"2:2"}) is None
    assert summarize([1, 2, None, 8]) == {
        "top 1": 0.25, "top 5": 0.5, "top 10": 0.75, "MRR": pytest.approx((1 + 1 / 2 + 1 / 8) / 4)
    }


def test_evaluation_queries_name_real_verses():
    verses = load_verses()
    known = {f"{s}:{a}" for s, a in zip(verses["Surah"], verses["Ayat"])}
    queries = load_queries()
    assert len({query for query, _ in queries}) == len(queries)
    assert all(expected and expected <= known for _, expected in queries)
    assert np.mean([len(expected) for _, expected in queries]) < 4
