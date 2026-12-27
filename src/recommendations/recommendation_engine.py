"""Personalized recommendations using topic insights and Amazon Bedrock."""

from __future__ import annotations

import json
import os
from typing import Any

try:
    import boto3
except ImportError:
    boto3 = None


THEME_RECOMMENDATIONS: dict[str, dict[str, Any]] = {
    "Flight Delays & Scheduling": {
        "actions": [
            "Send proactive delay notifications via SMS and app push alerts.",
            "Offer meal vouchers or lounge access for delays exceeding 60 minutes.",
            "Review crew hotel-to-airport logistics to reduce pilot-related delays.",
        ],
        "compensation": "Voucher for future travel or Avios points based on delay duration.",
    },
    "Baggage Handling": {
        "actions": [
            "Expedite baggage tracking with real-time RFID updates.",
            "Deploy additional ground staff during peak arrival windows.",
            "Offer immediate replacement essentials for lost baggage cases.",
        ],
        "compensation": "Interim expense reimbursement up to policy limits.",
    },
    "Cabin Crew & Service": {
        "actions": [
            "Provide empathy and de-escalation refresher training.",
            "Recognize outstanding crew through passenger feedback loops.",
            "Enable crew to issue on-the-spot service recovery gestures.",
        ],
        "compensation": "Personalized apology letter from customer relations.",
    },
    "Seat Comfort & Legroom": {
        "actions": [
            "Highlight premium economy upgrades at check-in for long-haul routes.",
            "Audit aircraft configurations on high-complaint routes.",
            "Improve seat maintenance and cleanliness checks.",
        ],
        "compensation": "Seat upgrade voucher on next booking.",
    },
    "In-Flight Catering": {
        "actions": [
            "Expand dietary options and improve meal quality on long-haul flights.",
            "Ensure consistent beverage service throughout the flight.",
            "Pilot new catering menus on routes with frequent complaints.",
        ],
        "compensation": "Complimentary meal upgrade on return journey.",
    },
    "IFE & Connectivity": {
        "actions": [
            "Upgrade IFE hardware on aging aircraft fleets.",
            "Repair non-functional charging ports before departure.",
            "Expand Wi-Fi coverage and content library.",
        ],
        "compensation": "Complimentary Wi-Fi code for affected passengers.",
    },
    "Airport & Boarding": {
        "actions": [
            "Fix online check-in integration issues between BA systems.",
            "Staff additional agents at busy gates during peak hours.",
            "Improve lounge access communication for eligible passengers.",
        ],
        "compensation": "Priority boarding on next flight.",
    },
    "Operations & Safety": {
        "actions": [
            "Communicate technical delays transparently with estimated resolution times.",
            "Reinforce safety-first culture while minimizing passenger uncertainty.",
            "Coordinate faster engineer response at hub airports.",
        ],
        "compensation": "Transparent updates plus refreshment tokens during extended waits.",
    },
}


def rule_based_recommendations(
    theme: str,
    sentiment_label: str,
    csat_score: float | None = None,
) -> dict[str, Any]:
    base = THEME_RECOMMENDATIONS.get(
        theme,
        {
            "actions": ["Review feedback with the route operations team."],
            "compensation": "Follow standard service recovery guidelines.",
        },
    )
    priority = "high" if sentiment_label == "negative" or (csat_score and csat_score < 2.5) else "medium"
    return {
        "theme": theme,
        "priority": priority,
        "recommended_actions": base["actions"],
        "compensation_suggestion": base["compensation"],
        "source": "rule_engine",
    }


def bedrock_recommendations(
    review_text: str,
    theme: str,
    sentiment_label: str,
    csat_score: float,
    region: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any] | None:
    if boto3 is None:
        return None
    region = region or os.getenv("AWS_REGION", "us-east-1")
    model_id = model_id or os.getenv(
        "BEDROCK_MODEL_ID", "anthropic.claude-3-haiku-20240307-v1:0"
    )
    client = boto3.client("bedrock-runtime", region_name=region)
    prompt = f"""You are a British Airways customer experience strategist.
A passenger left a {sentiment_label} review (predicted CSAT: {csat_score}/5).
Primary issue theme: {theme}

Review:
\"\"\"{review_text[:2000]}\"\"\"

Respond in JSON with keys:
- summary (1 sentence)
- recommended_actions (list of 3 specific actions)
- compensation_suggestion (1 sentence)
- talking_points (list of 2 agent script lines)
"""
    body = json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 600,
            "messages": [{"role": "user", "content": prompt}],
        }
    )
    try:
        response = client.invoke_model(modelId=model_id, body=body)
        payload = json.loads(response["body"].read())
        text = payload["content"][0]["text"]
        start = text.find("{")
        end = text.rfind("}") + 1
        parsed = json.loads(text[start:end]) if start >= 0 else {"summary": text}
        parsed["source"] = "bedrock"
        parsed["theme"] = theme
        return parsed
    except Exception:
        return None


def generate_recommendations(
    review_text: str,
    theme: str,
    sentiment_label: str,
    csat_score: float,
    use_bedrock: bool | None = None,
) -> dict[str, Any]:
    if use_bedrock is None:
        use_bedrock = os.getenv("USE_BEDROCK", "false").lower() == "true"
    if use_bedrock:
        gen = bedrock_recommendations(review_text, theme, sentiment_label, csat_score)
        if gen:
            return gen
    return rule_based_recommendations(theme, sentiment_label, csat_score)
