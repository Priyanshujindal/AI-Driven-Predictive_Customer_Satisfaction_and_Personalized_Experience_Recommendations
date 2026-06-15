#!/usr/bin/env python3
"""Upload datasets and models to S3 after deployment."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aws.aws_helpers import sync_artifacts_to_s3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    region = cfg["aws"]["region"]
    uploads = sync_artifacts_to_s3(args.bucket, region)
    print("Uploaded:")
    for uri in uploads:
        print(f"  {uri}")


if __name__ == "__main__":
    main()
