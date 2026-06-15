"""Local FastAPI server mirroring Lambda endpoints for development."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_handler(relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.handler


sentiment_handler = _load_handler("lambda/analyze_sentiment/handler.py")
csat_handler = _load_handler("lambda/predict_csat/handler.py")
recommendations_handler = _load_handler("lambda/get_recommendations/handler.py")

app = FastAPI(
    title="BA Customer Satisfaction API",
    description="Predictive CSAT, sentiment analysis, and personalized recommendations",
    version="1.0.0",
)


class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Customer review text")


def _invoke(handler, text: str) -> dict:
    event = {"body": json.dumps({"text": text}), "httpMethod": "POST"}
    resp = handler(event, None)
    return json.loads(resp["body"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/sentiment")
def sentiment(req: ReviewRequest):
    return _invoke(sentiment_handler, req.text)


@app.post("/predict-csat")
def predict_csat_endpoint(req: ReviewRequest):
    return _invoke(csat_handler, req.text)


@app.post("/recommendations")
def recommendations(req: ReviewRequest):
    return _invoke(recommendations_handler, req.text)
