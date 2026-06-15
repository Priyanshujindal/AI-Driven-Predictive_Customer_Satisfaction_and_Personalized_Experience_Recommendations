#!/usr/bin/env python3
"""Prepare project for AWS SAM deployment."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REQUIRED = [
    "csat_predictor.joblib",
    "lda_topic_model.joblib",
    "tfidf_vectorizer.joblib",
]


def ensure_models() -> None:
    missing = [m for m in REQUIRED if not (MODELS / m).exists()]
    if missing:
        print("Training models before deploy...")
        subprocess.check_call([sys.executable, "scripts/preprocess_data.py"], cwd=ROOT)
        subprocess.check_call(
            [sys.executable, "scripts/train_models.py", "--skip-bertopic"],
            cwd=ROOT,
        )


def copy_requirements_for_lambda() -> None:
    src = ROOT / "requirements-lambda.txt"
    dst = ROOT / "requirements.txt.bak"
    req = ROOT / "requirements.txt"
    if req.exists():
        shutil.copy(req, dst)
    shutil.copy(src, req)
    print("Using requirements-lambda.txt for SAM build")


def restore_requirements() -> None:
    bak = ROOT / "requirements.txt.bak"
    if bak.exists():
        shutil.move(bak, ROOT / "requirements.txt")
        print("Restored original requirements.txt")


def main() -> None:
    ensure_models()
    print("Models ready:")
    for m in MODELS.glob("*.joblib"):
        print(f"  {m.name} ({m.stat().st_size // 1024} KB)")
    print("\nDeploy with:")
    print("  cd infrastructure")
    print("  sam build")
    print("  sam deploy --guided")


if __name__ == "__main__":
    main()
