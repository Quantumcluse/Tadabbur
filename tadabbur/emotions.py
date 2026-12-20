"""Verses for an emotion."""

import random
from typing import Optional

from tadabbur.search import Match, VerseSearch

# What is searched for each emotion, from the therapy notebook.
EMOTIONS = {
    "hopeless": "feeling of hopelessness and needing hope from Allah",
    "anxious": "anxiety and fear, seeking calm and peace from Allah",
    "depressed": "depression and sadness, needing emotional healing from Allah",
    "fear": "fearful heart, looking for Allah's protection and strength",
    "lonely": "feeling alone, seeking the companionship of Allah",
    "angry": "anger and frustration, needing patience and control",
    "grateful": "deep gratitude and thankfulness to Allah",
    "lost": "feeling lost and directionless, seeking guidance from Allah",
    "guilty": "guilt and remorse, asking for repentance and mercy",
    "hopeful": "hope for better days, and trust in Allah's plan",
}


def verse_for(
    emotion: str, search: VerseSearch, choices: int = 15, rng: Optional[random.Random] = None
) -> Match:
    """Picks one of the closest verses at random, so asking again can give another one."""
    if emotion not in EMOTIONS:
        raise ValueError(f"Unknown emotion: {emotion}. Choose from {', '.join(EMOTIONS)}")
    return (rng or random).choice(search.search(EMOTIONS[emotion], choices))
