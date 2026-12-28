"""BERTopic-based topic discovery for negative reviews."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def train_bertopic_model(
    df: pd.DataFrame,
    text_col: str = "clean_text",
    model_path: str = "models/bertopic_model.joblib",
    min_topic_size: int = 15,
) -> dict[str, Any]:
    from bertopic import BERTopic

    texts = df[text_col].fillna("").tolist()
    topic_model = BERTopic(min_topic_size=min_topic_size, verbose=False)
    topics, _ = topic_model.fit_transform(texts)

    topic_info = topic_model.get_topic_info()
    labels: dict[int, str] = {}
    summaries: list[dict[str, Any]] = []

    for _, row in topic_info.iterrows():
        tid = int(row["Topic"])
        if tid == -1:
            continue
        words = topic_model.get_topic(tid) or []
        keywords = [w for w, _ in words[:8]]
        label = " ".join(keywords[:3]).title() if keywords else f"Topic {tid}"
        labels[tid] = label

    work = df.copy()
    work["bertopic_id"] = topics
    negatives = work[work["label"] == "negative"] if "label" in work.columns else work

    for tid, label in labels.items():
        subset = negatives[negatives["bertopic_id"] == tid]
        if len(subset) == 0:
            continue
        summaries.append(
            {
                "topic_id": tid,
                "theme": label,
                "negative_review_count": int(len(subset)),
                "avg_csat": float(subset["csat_score"].mean()) if "csat_score" in subset else None,
                "sample_review": subset["combined_text"].iloc[0][:300]
                if "combined_text" in subset
                else subset[text_col].iloc[0][:300],
            }
        )

    summaries.sort(key=lambda x: x["negative_review_count"], reverse=True)
    artifact = {"model": topic_model, "labels": labels}
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    return {
        "model_path": model_path,
        "topic_labels": labels,
        "topic_summary": summaries,
        "topic_count": len(labels),
    }


def get_bertopic_for_text(
    text: str,
    model_path: str,
    artifact: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from src.preprocessing.nlp_pipeline import preprocess_review

    artifact = artifact if artifact is not None else joblib.load(model_path)
    model = artifact["model"]
    labels = artifact["labels"]
    clean = preprocess_review(text)
    topics, probs = model.transform([clean])
    topic_id = int(topics[0])
    confidence = float(probs[0].max()) if hasattr(probs[0], "max") else 1.0
    return {
        "topic_id": topic_id,
        "theme": labels.get(topic_id, "Outlier / Mixed"),
        "confidence": confidence,
        "method": "bertopic",
    }
