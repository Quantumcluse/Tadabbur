"""The verse dataset."""

from pathlib import Path

import pandas as pd

DATASET = Path(__file__).resolve().parent.parent / "dataset" / "Quran_dataset.xlsx"
COLUMNS = ["Name", "Surah", "Ayat", "Verse"]


def load_verses(path: Path = DATASET) -> pd.DataFrame:
    """Loads the verses. Each row has the surah's name and number, the ayah number and the text."""
    verses = pd.read_excel(path)
    missing = set(COLUMNS) - set(verses.columns)
    if missing:
        raise ValueError(f"{path} has no column {', '.join(sorted(missing))}")
    verses = verses[COLUMNS].dropna(subset=["Verse"]).reset_index(drop=True)
    verses["Verse"] = verses["Verse"].str.strip()
    return verses
