"""Text cleaning and NLP preprocessing for British Airways reviews."""

from __future__ import annotations

import re
import string
from typing import Iterable

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

_NLTK_RESOURCES = ("punkt", "punkt_tab", "stopwords")


def ensure_nltk_data() -> None:
    for resource in _NLTK_RESOURCES:
        try:
            if resource == "punkt":
                nltk.data.find("tokenizers/punkt")
            elif resource == "punkt_tab":
                nltk.data.find("tokenizers/punkt_tab")
            else:
                nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    ensure_nltk_data()
    return word_tokenize(text)


def remove_stopwords(tokens: Iterable[str], language: str = "english") -> list[str]:
    ensure_nltk_data()
    stops = set(stopwords.words(language))
    return [t for t in tokens if t not in stops and t not in string.punctuation]


def preprocess_review(text: str, language: str = "english") -> str:
    cleaned = clean_text(text)
    tokens = remove_stopwords(tokenize(cleaned), language=language)
    return " ".join(tokens)


def load_reviews(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    except TypeError:
        df = pd.read_csv(path, encoding="utf-8")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df


def build_processed_dataset(
    df: pd.DataFrame,
    title_col: str = "title",
    review_col: str = "reviews",
    min_length: int = 20,
    language: str = "english",
) -> pd.DataFrame:
    work = df.copy()
    work[title_col] = work[title_col].fillna("").astype(str)
    work[review_col] = work[review_col].fillna("").astype(str)
    work["combined_text"] = (work[title_col] + " " + work[review_col]).str.strip()
    work = work[work["combined_text"].str.len() >= min_length].reset_index(drop=True)
    work["clean_text"] = work["combined_text"].apply(
        lambda t: preprocess_review(t, language=language)
    )
    work["word_count"] = work["clean_text"].apply(lambda t: len(t.split()))
    work = work[work["word_count"] >= 5].reset_index(drop=True)
    return work
