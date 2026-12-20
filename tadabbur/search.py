"""Semantic search over the verses."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Protocol

import faiss
import numpy as np
import pandas as pd

MODEL_NAME = "all-MiniLM-L6-v2"
CACHE = Path(__file__).resolve().parent.parent / ".cache"


class Encoder(Protocol):
    def encode(self, texts: List[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class Match:
    name: str
    surah: int
    ayah: int
    text: str
    score: float

    @property
    def reference(self) -> str:
        return f"Surah {self.name} ({self.surah}:{self.ayah})"


def load_encoder() -> Encoder:
    """Loads the sentence embedding model. It is downloaded on first use, about 90 MB."""
    from sentence_transformers import SentenceTransformer  # Imported here because it loads slowly.

    return SentenceTransformer(MODEL_NAME)


class VerseSearch:
    """Compares the meaning of a text with every verse, using cosine similarity."""

    def __init__(self, verses: pd.DataFrame, encoder: Encoder, cache: Path | None = CACHE):
        self.verses = verses
        self.encoder = encoder
        vectors = self._verse_vectors(cache)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _encode(self, texts: List[str]) -> np.ndarray:
        vectors = np.array(self.encoder.encode(texts), dtype=np.float32)
        faiss.normalize_L2(vectors)
        return vectors

    def _verse_vectors(self, cache: Path | None) -> np.ndarray:
        texts = self.verses["Verse"].tolist()
        if cache is None:
            return self._encode(texts)
        # The name changes with the model or the dataset, so an old file is never reused.
        key = hashlib.sha256("\n".join([MODEL_NAME, *texts]).encode("utf-8")).hexdigest()[:16]
        path = cache / f"verses-{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self._encode(texts)
        cache.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def search(self, query: str, limit: int = 5) -> List[Match]:
        """Returns the verses closest in meaning to the query, best first."""
        if not query.strip():
            raise ValueError("The query is empty")
        limit = min(max(limit, 1), len(self.verses))
        scores, rows = self.index.search(self._encode([query]), limit)
        matches = []
        for score, row in zip(scores[0], rows[0]):
            verse = self.verses.iloc[int(row)]
            matches.append(
                Match(verse["Name"], int(verse["Surah"]), int(verse["Ayat"]), verse["Verse"], float(score))
            )
        return matches
