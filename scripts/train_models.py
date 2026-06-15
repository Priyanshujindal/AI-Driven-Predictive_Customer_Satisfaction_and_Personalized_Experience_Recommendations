#!/usr/bin/env python3
"""Train CSAT predictor, LDA, and BERTopic models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modeling.bertopic_modeling import train_bertopic_model
from src.modeling.topic_modeling import train_csat_model, train_lda_topics


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--skip-bertopic", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)

    df = pd.read_csv(cfg["data"]["processed_file"])
    print(f"Training on {len(df)} reviews")

    csat_result = train_csat_model(
        df,
        model_path=cfg["modeling"]["csat_model_path"],
        vectorizer_path=cfg["modeling"]["vectorizer_path"],
        test_size=cfg["modeling"]["test_size"],
        random_state=cfg["modeling"]["random_state"],
    )
    print("CSAT model metrics:", csat_result["metrics"])

    lda_result = train_lda_topics(
        df,
        n_topics=cfg["modeling"]["lda_topics"],
        model_path=cfg["modeling"]["topic_model_path"],
        random_state=cfg["modeling"]["random_state"],
    )
    print("LDA topics discovered:")
    for t in lda_result["topics"]:
        print(f"  Topic {t['topic_id']}: {', '.join(t['keywords'][:6])}")

    bertopic_result = None
    if not args.skip_bertopic:
        print("Training BERTopic model (this may take a few minutes)...")
        bertopic_result = train_bertopic_model(
            df,
            model_path=cfg["modeling"]["bertopic_model_path"],
            min_topic_size=cfg["modeling"]["bertopic_min_topic_size"],
        )
        print(f"BERTopic themes: {bertopic_result['topic_count']}")

    report = {
        "csat_metrics": csat_result["metrics"],
        "lda_topic_summary": lda_result["topic_summary"],
        "lda_topic_labels": lda_result["topic_labels"],
        "topic_summary": lda_result["topic_summary"],
        "topic_labels": lda_result["topic_labels"],
    }
    if bertopic_result:
        report["bertopic_topic_summary"] = bertopic_result["topic_summary"]
        report["bertopic_topic_labels"] = bertopic_result["topic_labels"]

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    with open(artifacts_dir / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved training report to artifacts/training_report.json")


if __name__ == "__main__":
    main()
