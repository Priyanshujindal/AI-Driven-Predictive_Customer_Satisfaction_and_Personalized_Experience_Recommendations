"""Lambda: analyze sentiment of customer review text."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from shared.storage import persist_analysis
from shared.utils import api_response, parse_body, use_comprehend
from src.sentiment.sentiment_analyzer import analyze_text


def handler(event, context):
    if event.get("httpMethod") == "OPTIONS":
        return api_response(200, {"ok": True})

    try:
        body = parse_body(event)
        text = body.get("text") or (event.get("queryStringParameters") or {}).get("text", "")
        if not text or len(text.strip()) < 10:
            return api_response(400, {"error": "Provide review text (min 10 characters)."})

        result = analyze_text(text, use_comprehend=use_comprehend())
        payload = {"text_length": len(text), "sentiment": result}
        review_id = persist_analysis("sentiment", text, payload)
        if review_id:
            payload["review_id"] = review_id
        return api_response(200, payload)
    except Exception as exc:
        return api_response(500, {"error": str(exc)})
