"""Persist analysis results to DynamoDB and S3."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any


def _sanitize(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    return value


def persist_analysis(endpoint: str, text: str, payload: dict[str, Any]) -> str | None:
    review_id = str(uuid.uuid4())
    table = os.environ.get("REVIEWS_TABLE", "")
    bucket = os.environ.get("DATA_BUCKET", "")
    region = os.environ.get("AWS_REGION", "us-east-1")

    record = {
        "review_id": review_id,
        "endpoint": endpoint,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "text_preview": text[:500],
        "sentiment_label": payload.get("sentiment", {}).get("label")
        if isinstance(payload.get("sentiment"), dict)
        else payload.get("label"),
        "predicted_csat": payload.get("predicted_csat"),
        "theme": (payload.get("topic") or {}).get("theme"),
        "analysis_json": json.dumps(_sanitize(payload)),
    }

    if table:
        try:
            from src.aws.aws_helpers import put_review_record

            put_review_record(table, record, region=region)
        except Exception:
            pass

    if bucket:
        try:
            from src.aws.aws_helpers import upload_json_to_s3

            upload_json_to_s3(
                bucket,
                f"analyses/{endpoint}/{review_id}.json",
                {**record, "full_analysis": _sanitize(payload)},
                region=region,
            )
        except Exception:
            pass

    return review_id if (table or bucket) else None
