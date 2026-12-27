"""DistilBERT-based sentiment scoring (optional transformer model)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


@lru_cache(maxsize=1)
def _get_pipeline():
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=_MODEL_NAME, truncation=True, max_length=512)


def analyze_distilbert(text: str) -> dict[str, Any]:
    """Return DistilBERT sentiment label and confidence score."""
    snippet = text[:2000]
    try:
        result = _get_pipeline()(snippet)[0]
        label = result["label"].lower()
        score = float(result["score"])
        polarity = score if label == "positive" else -score
        return {
            "distilbert_label": label,
            "distilbert_score": round(score, 4),
            "distilbert_polarity": round(polarity, 4),
        }
    except Exception as exc:
        return {
            "distilbert_label": None,
            "distilbert_score": None,
            "distilbert_polarity": None,
            "distilbert_error": str(exc),
        }


def enrich_dataframe_with_distilbert(df, text_col: str = "combined_text"):
    import pandas as pd

    rows = [analyze_distilbert(t) for t in df[text_col]]
    extra = pd.DataFrame(rows)
    return pd.concat([df.reset_index(drop=True), extra], axis=1)
