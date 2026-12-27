"""AWS service helpers for S3, DynamoDB, SageMaker, and Comprehend."""

from __future__ import annotations

import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

try:
    import boto3
except ImportError:
    boto3 = None


def get_boto3_client(service: str, region: str | None = None):
    if boto3 is None:
        raise RuntimeError("boto3 is required for AWS operations")
    region = region or os.getenv("AWS_REGION", "us-east-1")
    return boto3.client(service, region_name=region)


def get_boto3_resource(service: str, region: str | None = None):
    if boto3 is None:
        raise RuntimeError("boto3 is required for AWS operations")
    region = region or os.getenv("AWS_REGION", "us-east-1")
    return boto3.resource(service, region_name=region)


def upload_to_s3(local_path: str, bucket: str, key: str, region: str | None = None) -> str:
    client = get_boto3_client("s3", region)
    client.upload_file(local_path, bucket, key)
    return f"s3://{bucket}/{key}"


def upload_json_to_s3(
    bucket: str, key: str, payload: dict[str, Any], region: str | None = None
) -> str:
    client = get_boto3_client("s3", region)
    client.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(payload, default=str),
        ContentType="application/json",
    )
    return f"s3://{bucket}/{key}"


def download_from_s3(bucket: str, key: str, local_path: str, region: str | None = None) -> str:
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    client = get_boto3_client("s3", region)
    client.download_file(bucket, key, local_path)
    return local_path


def put_review_record(table_name: str, item: dict[str, Any], region: str | None = None) -> None:
    table = get_boto3_resource("dynamodb", region).Table(table_name)
    table.put_item(Item=_to_dynamo_item(item))


def scan_review_records(table_name: str, limit: int = 100, region: str | None = None) -> list[dict]:
    table = get_boto3_resource("dynamodb", region).Table(table_name)
    resp = table.scan(Limit=limit)
    return [_from_dynamo_item(i) for i in resp.get("Items", [])]


def _to_dynamo_item(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float, Decimal)):
        return Decimal(str(obj))
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        return [_to_dynamo_item(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dynamo_item(v) for k, v in obj.items() if v is not None}
    return str(obj)


def _from_dynamo_item(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj) if obj % 1 else int(obj)
    if isinstance(obj, list):
        return [_from_dynamo_item(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _from_dynamo_item(v) for k, v in obj.items()}
    return obj


def launch_sagemaker_autopilot_job(
    job_name: str,
    input_s3_uri: str,
    output_s3_uri: str,
    target_attribute: str = "csat_score",
    role_arn: str | None = None,
    region: str | None = None,
) -> str:
    """Submit a SageMaker Autopilot job for CSAT prediction (requires AWS setup)."""
    role_arn = role_arn or os.getenv("SAGEMAKER_ROLE_ARN")
    if not role_arn:
        raise ValueError("SAGEMAKER_ROLE_ARN must be set for Autopilot jobs")
    client = get_boto3_client("sagemaker", region)
    client.create_auto_ml_job(
        AutoMLJobName=job_name,
        InputDataConfig=[
            {
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": input_s3_uri,
                    }
                },
                "TargetAttributeName": target_attribute,
            }
        ],
        OutputDataConfig={"S3OutputPath": output_s3_uri},
        ProblemType="Regression",
        RoleArn=role_arn,
        AutoMLJobObjective={"MetricName": "RMSE"},
    )
    return job_name


def sync_artifacts_to_s3(bucket: str, region: str | None = None) -> list[str]:
    """Upload datasets, models, and reports to S3."""
    uploads = []
    paths = [
        ("data/processed/ba_reviews_enriched.csv", "data/processed/ba_reviews_enriched.csv"),
        ("models/csat_predictor.joblib", "models/csat_predictor.joblib"),
        ("models/lda_topic_model.joblib", "models/lda_topic_model.joblib"),
        ("models/tfidf_vectorizer.joblib", "models/tfidf_vectorizer.joblib"),
        ("artifacts/training_report.json", "artifacts/training_report.json"),
    ]
    for local, key in paths:
        if Path(local).exists():
            uploads.append(upload_to_s3(local, bucket, key, region))
    return uploads
