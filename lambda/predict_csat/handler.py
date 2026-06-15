"""Lambda: predict CSAT score from review text."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from shared.storage import persist_analysis
from shared.utils import CSAT_MODEL, api_response, parse_body, use_comprehend
from src.modeling.topic_modeling import predict_csat
from src.sentiment.sentiment_analyzer import analyze_text


def handler(event, context):
    if event.get("httpMethod") == "OPTIONS":
        return api_response(200, {"ok": True})

    try:
        body = parse_body(event)
        text = body.get("text", "")
        if not text or len(text.strip()) < 10:
            return api_response(400, {"error": "Provide review text (min 10 characters)."})

        sentiment = analyze_text(text, use_comprehend=use_comprehend())
        if not os.path.exists(CSAT_MODEL):
            csat = round(3.0 + sentiment["vader_compound"] * 2.0, 2)
            csat = max(1.0, min(5.0, csat))
            payload = {
                "predicted_csat": csat,
                "sentiment": sentiment,
                "note": "Fallback heuristic; deploy trained model for full prediction.",
            }
        else:
            csat = predict_csat(text, sentiment, CSAT_MODEL)
            payload = {"predicted_csat": csat, "sentiment": sentiment}

        review_id = persist_analysis("predict-csat", text, payload)
        if review_id:
            payload["review_id"] = review_id
        return api_response(200, payload)
    except Exception as exc:
        return api_response(500, {"error": str(exc)})
