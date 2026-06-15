"""Lambda: generate personalized experience recommendations."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from shared.storage import persist_analysis
from shared.utils import (
    BERTOPIC_MODEL,
    CSAT_MODEL,
    TOPIC_MODEL,
    api_response,
    parse_body,
    use_bedrock,
    use_comprehend,
)
from src.modeling.bertopic_modeling import get_bertopic_for_text
from src.modeling.topic_modeling import get_topic_for_text, predict_csat
from src.recommendations.recommendation_engine import generate_recommendations
from src.sentiment.sentiment_analyzer import analyze_text


def _resolve_topic(text: str) -> dict:
    if os.path.exists(BERTOPIC_MODEL):
        return get_bertopic_for_text(text, BERTOPIC_MODEL)
    if os.path.exists(TOPIC_MODEL):
        topic = get_topic_for_text(text, TOPIC_MODEL)
        topic["method"] = "lda"
        return topic
    return {"theme": "General Service Quality", "topic_id": -1, "method": "none"}


def handler(event, context):
    if event.get("httpMethod") == "OPTIONS":
        return api_response(200, {"ok": True})

    try:
        body = parse_body(event)
        text = body.get("text", "")
        if not text or len(text.strip()) < 10:
            return api_response(400, {"error": "Provide review text (min 10 characters)."})

        sentiment = analyze_text(text, use_comprehend=use_comprehend())
        csat = (
            predict_csat(text, sentiment, CSAT_MODEL)
            if os.path.exists(CSAT_MODEL)
            else max(1.0, min(5.0, round(3.0 + sentiment["vader_compound"] * 2.0, 2)))
        )
        topic = _resolve_topic(text)
        recommendations = generate_recommendations(
            review_text=text,
            theme=topic["theme"],
            sentiment_label=sentiment["label"],
            csat_score=csat,
            use_bedrock=use_bedrock(),
        )

        payload = {
            "predicted_csat": csat,
            "sentiment": sentiment,
            "topic": topic,
            "recommendations": recommendations,
        }
        review_id = persist_analysis("recommendations", text, payload)
        if review_id:
            payload["review_id"] = review_id
        return api_response(200, payload)
    except Exception as exc:
        return api_response(500, {"error": str(exc)})
