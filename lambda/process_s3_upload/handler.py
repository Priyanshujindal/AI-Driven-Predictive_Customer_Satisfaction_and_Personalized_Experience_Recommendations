"""Event-driven Lambda: process new review files uploaded to S3."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import shared.utils  # noqa: F401 — adds project root to sys.path

from shared.storage import persist_analysis
from src.modeling.topic_modeling import get_topic_for_text, predict_csat
from src.recommendations.recommendation_engine import generate_recommendations
from src.sentiment.sentiment_analyzer import analyze_text


def _read_reviews(bucket: str, key: str) -> list[str]:
    import boto3

    obj = boto3.client("s3").get_object(Bucket=bucket, Key=key)
    body = obj["Body"].read().decode("utf-8", errors="replace")
    if key.endswith(".json"):
        data = json.loads(body)
        if isinstance(data, list):
            return [str(x.get("text", x)) for x in data]
        return [str(data.get("text", body))]
    if key.endswith(".jsonl"):
        return [json.loads(line)["text"] for line in body.splitlines() if line.strip()]

    reader = csv.DictReader(io.StringIO(body))
    texts = []
    for row in reader:
        review = row.get("reviews") or row.get("review") or row.get("text") or ""
        title = row.get("title", "")
        texts.append(f"{title} {review}".strip())
    return [t for t in texts if len(t) >= 10]


def handler(event, context):
    records = event.get("Records", [])
    processed = 0
    for record in records:
        bucket = record["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])
        if not key.startswith("uploads/"):
            continue
        for text in _read_reviews(bucket, key):
            sentiment = analyze_text(
                text,
                use_comprehend=os.environ.get("USE_COMPREHEND", "true").lower() == "true",
            )
            model_path = os.path.join(os.environ.get("MODEL_DIR", "/var/task/models"), "csat_predictor.joblib")
            topic_path = os.path.join(os.environ.get("MODEL_DIR", "/var/task/models"), "lda_topic_model.joblib")
            csat = predict_csat(text, sentiment, model_path) if os.path.exists(model_path) else None
            topic = get_topic_for_text(text, topic_path) if os.path.exists(topic_path) else {"theme": "General"}
            recs = generate_recommendations(
                text, topic["theme"], sentiment["label"], csat or 3.0,
                use_bedrock=os.environ.get("USE_BEDROCK", "false").lower() == "true",
            )
            payload = {"predicted_csat": csat, "sentiment": sentiment, "topic": topic, "recommendations": recs}
            persist_analysis("s3_batch", text, payload)
            processed += 1
    return {"statusCode": 200, "processed": processed}
