"""Shared helpers for Lambda handlers."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_DIR = os.environ.get("MODEL_DIR", str(ROOT / "models"))
CSAT_MODEL = os.path.join(MODEL_DIR, "csat_predictor.joblib")
TOPIC_MODEL = os.path.join(MODEL_DIR, "lda_topic_model.joblib")
BERTOPIC_MODEL = os.path.join(MODEL_DIR, "bertopic_model.joblib")


def use_comprehend() -> bool:
    return os.environ.get("USE_COMPREHEND", "true").lower() == "true"


def use_bedrock() -> bool:
    return os.environ.get("USE_BEDROCK", "false").lower() == "true"


def api_response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type,Authorization",
            "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
        },
        "body": json.dumps(body, default=str),
    }


def parse_body(event: dict) -> dict:
    body = event.get("body")
    if not body:
        return {}
    if isinstance(body, str):
        return json.loads(body)
    return body
