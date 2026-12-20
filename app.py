"""Web page: streamlit run app.py"""

import os

import streamlit as st

from tadabbur.emotions import EMOTIONS, verse_for
from tadabbur.reflection import reflect
from tadabbur.search import VerseSearch, load_encoder
from tadabbur.verses import load_verses


@st.cache_resource(show_spinner="Preparing the verses. The first start takes a few minutes.")
def get_search() -> VerseSearch:
    return VerseSearch(load_verses(), load_encoder())


def show(match) -> None:
    with st.container(border=True):
        st.write(match.text)
        st.caption(f"{match.reference}, similarity {match.score:.2f}")


def show_reflection(feeling, match) -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        return
    if st.button("Write a reflection", help="Sends your text and the verse to Google Gemini"):
        try:
            st.info(reflect(feeling, match))
            st.caption("Written by Gemini. It can be wrong and is not religious advice.")
        except Exception:
            st.error("Gemini did not answer. Check the API key and try again.")


st.set_page_config(page_title="Tadabbur", page_icon="📖")
st.title("Tadabbur")
st.write("Describe how you feel, or pick an emotion, and find verses of the Qur'an close in meaning.")
words, emotion = st.tabs(["In your own words", "Pick an emotion"])

with words:
    text = st.text_input("How do you feel, or what are you looking for?")
    if text.strip():
        matches = get_search().search(text, 5)
        for match in matches:
            show(match)
        show_reflection(text, matches[0])

with emotion:
    choice = st.selectbox("Emotion", list(EMOTIONS))
    if st.button("Show a verse"):
        show(verse_for(choice, get_search()))

st.divider()
st.caption(
    "Verses are English translations found by a computer, without their context. "
    "For their meaning, please ask a scholar or read a tafsir."
)
