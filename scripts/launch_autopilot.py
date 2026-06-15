#!/usr/bin/env python3
"""Launch SageMaker Autopilot job for CSAT regression (requires AWS credentials)."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aws.aws_helpers import launch_sagemaker_autopilot_job, upload_to_s3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--bucket", required=True, help="S3 bucket for training data")
    parser.add_argument("--role-arn", default=os.getenv("SAGEMAKER_ROLE_ARN"))
    args = parser.parse_args()

    if not args.role_arn:
        raise SystemExit("Set --role-arn or SAGEMAKER_ROLE_ARN environment variable")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_path = cfg["data"]["processed_file"]
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    input_key = f"autopilot/input/ba_reviews_{timestamp}.csv"
    output_prefix = f"s3://{args.bucket}/autopilot/output/{timestamp}/"

    input_uri = upload_to_s3(data_path, args.bucket, input_key, cfg["aws"]["region"])
    job_name = f"ba-csat-autopilot-{timestamp}"[:32]

    launch_sagemaker_autopilot_job(
        job_name=job_name,
        input_s3_uri=input_uri,
        output_s3_uri=output_prefix,
        target_attribute="csat_score",
        role_arn=args.role_arn,
        region=cfg["aws"]["region"],
    )
    print(f"Autopilot job submitted: {job_name}")
    print(f"Input: {input_uri}")
    print(f"Output: {output_prefix}")


if __name__ == "__main__":
    main()
