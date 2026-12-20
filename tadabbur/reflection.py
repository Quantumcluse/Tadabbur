"""Optional short reflection on a verse, written by Gemini."""

import os
from typing import Any, Optional

from tadabbur.search import Match

DEFAULT_MODEL = "gemini-flash-latest"


def build_prompt(feeling: str, verse: Match) -> str:
    return (
        "Someone describes how they feel, and a search has found a verse of the Qur'an for them.\n\n"
        f"They wrote: {feeling}\n"
        f"Verse: {verse.text} ({verse.reference})\n\n"
        "Write three to five gentle sentences in plain English that connect the verse to what they "
        "wrote. Use only this verse: do not quote other verses or hadith, give rulings, or claim "
        "to know what God intends for this person."
    )


def reflect(feeling: str, verse: Match, client: Optional[Any] = None) -> str:
    """Asks Gemini for a reflection. Needs the GEMINI_API_KEY environment variable."""
    if client is None:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY to get a reflection")
        from google import genai

        client = genai.Client(api_key=key)
    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    response = client.models.generate_content(model=model, contents=build_prompt(feeling, verse))
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini returned no text")
    return text
