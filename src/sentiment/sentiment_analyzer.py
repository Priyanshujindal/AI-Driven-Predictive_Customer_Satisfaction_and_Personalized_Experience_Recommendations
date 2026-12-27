"""Sentiment analysis using VADER, TextBlob, and optional AWS Comprehend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    import boto3
except ImportError:
    boto3 = None


@dataclass
class SentimentResult:
    vader_compound: float
    vader_pos: float
    vader_neg: float
    vader_neu: float
    textblob_polarity: float
    textblob_subjectivity: float
    comprehend_sentiment: str | None = None
    comprehend_scores: dict[str, float] | None = None
    distilbert_label: str | None = None
    distilbert_score: float | None = None
    distilbert_polarity: float | None = None
    label: str = "neutral"

    def to_dict(self) -> dict[str, Any]:
        return {
            "vader_compound": self.vader_compound,
            "vader_pos": self.vader_pos,
            "vader_neg": self.vader_neg,
            "vader_neu": self.vader_neu,
            "textblob_polarity": self.textblob_polarity,
            "textblob_subjectivity": self.textblob_subjectivity,
            "comprehend_sentiment": self.comprehend_sentiment,
            "comprehend_scores": self.comprehend_scores,
            "distilbert_label": self.distilbert_label,
            "distilbert_score": self.distilbert_score,
            "distilbert_polarity": self.distilbert_polarity,
            "label": self.label,
        }


class SentimentAnalyzer:
    def __init__(
        self,
        use_comprehend: bool = False,
        use_distilbert: bool = False,
        region: str = "us-east-1",
    ):
        self._vader = SentimentIntensityAnalyzer()
        self.use_comprehend = use_comprehend and boto3 is not None
        self.use_distilbert = use_distilbert
        self.region = region
        self._comprehend = (
            boto3.client("comprehend", region_name=region) if self.use_comprehend else None
        )

    def _vader_scores(self, text: str) -> dict[str, float]:
        return self._vader.polarity_scores(text)

    def _textblob_scores(self, text: str) -> tuple[float, float]:
        blob = TextBlob(text)
        return blob.sentiment.polarity, blob.sentiment.subjectivity

    def _comprehend_analyze(self, text: str) -> tuple[str | None, dict[str, float] | None]:
        if not self._comprehend:
            return None, None
        snippet = text[:4800]
        try:
            resp = self._comprehend.detect_sentiment(Text=snippet, LanguageCode="en")
            scores = resp.get("SentimentScore", {})
            return resp.get("Sentiment"), {k: float(v) for k, v in scores.items()}
        except Exception:
            return None, None

    @staticmethod
    def label_from_compound(compound: float) -> str:
        if compound >= 0.05:
            return "positive"
        if compound <= -0.05:
            return "negative"
        return "neutral"

    def analyze(self, text: str) -> SentimentResult:
        vader = self._vader_scores(text)
        polarity, subjectivity = self._textblob_scores(text)
        comprehend_label, comprehend_scores = self._comprehend_analyze(text)
        distilbert = self._distilbert_scores(text) if self.use_distilbert else {}
        label = comprehend_label.lower() if comprehend_label else self.label_from_compound(
            vader["compound"]
        )
        if distilbert.get("distilbert_label"):
            label = distilbert["distilbert_label"]
        return SentimentResult(
            vader_compound=vader["compound"],
            vader_pos=vader["pos"],
            vader_neg=vader["neg"],
            vader_neu=vader["neu"],
            textblob_polarity=polarity,
            textblob_subjectivity=subjectivity,
            comprehend_sentiment=comprehend_label,
            comprehend_scores=comprehend_scores,
            distilbert_label=distilbert.get("distilbert_label"),
            distilbert_score=distilbert.get("distilbert_score"),
            distilbert_polarity=distilbert.get("distilbert_polarity"),
            label=label,
        )

    def _distilbert_scores(self, text: str) -> dict[str, Any]:
        from src.sentiment.distilbert_analyzer import analyze_distilbert

        return analyze_distilbert(text)

    def enrich_dataframe(self, df: pd.DataFrame, text_col: str = "combined_text") -> pd.DataFrame:
        results = [self.analyze(t).to_dict() for t in df[text_col]]
        sentiment_df = pd.DataFrame(results)
        enriched = pd.concat([df.reset_index(drop=True), sentiment_df], axis=1)
        enriched["csat_score"] = enriched.apply(self._derive_csat, axis=1)
        return enriched

    @staticmethod
    def _derive_csat(row: pd.Series) -> float:
        """Map sentiment signals to a 1–5 CSAT proxy when explicit ratings are absent."""
        compound = row["vader_compound"]
        polarity = row["textblob_polarity"]
        blended = 0.5 * compound + 0.3 * polarity
        if row.get("distilbert_polarity") is not None and pd.notna(row.get("distilbert_polarity")):
            blended += 0.2 * float(row["distilbert_polarity"])
        else:
            blended += 0.2 * compound
        csat = 3.0 + blended * 2.0
        if row.get("comprehend_scores"):
            pos = row["comprehend_scores"].get("Positive", 0.0)
            neg = row["comprehend_scores"].get("Negative", 0.0)
            csat = 3.0 + (pos - neg) * 2.0
        return round(max(1.0, min(5.0, csat)), 2)


def analyze_text(
    text: str,
    use_comprehend: bool | None = None,
    region: str = "us-east-1",
) -> dict[str, Any]:
    if use_comprehend is None:
        use_comprehend = os.getenv("USE_COMPREHEND", "false").lower() == "true"
    analyzer = SentimentAnalyzer(use_comprehend=use_comprehend, region=region)
    return analyzer.analyze(text).to_dict()
