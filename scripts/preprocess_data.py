#!/usr/bin/env python3
"""Preprocess reviews and extract sentiment features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.nlp_pipeline import build_processed_dataset, load_reviews
from src.sentiment.sentiment_analyzer import SentimentAnalyzer


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--use-comprehend", action="store_true")
    parser.add_argument("--distilbert", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = cfg["data"]["raw_file"]
    processed_path = cfg["data"]["processed_file"]
    use_distilbert = args.distilbert or cfg["nlp"].get("use_distilbert", False)

    print(f"Loading reviews from {raw_path}")
    df = load_reviews(raw_path)
    processed = build_processed_dataset(
        df,
        review_col=cfg["data"]["review_column"],
        min_length=cfg["nlp"]["min_review_length"],
        language=cfg["nlp"]["stopwords_language"],
    )
    print(f"Cleaned reviews: {len(processed)}")

    analyzer = SentimentAnalyzer(
        use_comprehend=args.use_comprehend,
        region=cfg["aws"]["region"],
        use_distilbert=use_distilbert,
    )
    enriched = analyzer.enrich_dataframe(processed, text_col="combined_text")

    out = Path(processed_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(out, index=False)
    print(f"Saved enriched dataset to {out}")
    print(enriched[["label", "csat_score"]].describe())


if __name__ == "__main__":
    main()
