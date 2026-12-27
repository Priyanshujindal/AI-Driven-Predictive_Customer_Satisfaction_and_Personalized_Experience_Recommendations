# AWS Deployment Guide

## Prerequisites
- AWS CLI configured (`aws configure`)
- AWS SAM CLI installed
- Python 3.11+ with project dependencies installed
- IAM permissions for CloudFormation, Lambda, S3, DynamoDB, VPC, Comprehend, Bedrock, SageMaker

## Step 1: Train models locally
```bash
python scripts/run_pipeline.py
python scripts/train_models.py   # includes BERTopic (optional: --skip-bertopic)
```

## Step 2: Package for deployment
```bash
python scripts/package_for_deploy.py
```

## Step 3: Deploy SAM stack
```bash
cd infrastructure
sam build
sam deploy --guided
```

Note the outputs:
- `ApiUrl` — your API Gateway base URL
- `DataBucket` — S3 bucket name
- `ReviewsTableName` — DynamoDB table
- `VpcId` — VPC for event-driven processor

## Step 4: Upload artifacts to S3
```bash
python scripts/upload_to_s3.py --bucket <DataBucket-from-output>
```

## Step 5: Enable Bedrock model access
In AWS Console → Amazon Bedrock → Model access → enable **Claude 3 Haiku**.

## Step 6: Test APIs
```bash
API=https://xxxx.execute-api.us-east-1.amazonaws.com/Prod

curl -X POST $API/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "Great crew but flight was delayed 3 hours."}'

curl -X POST $API/predict-csat \
  -H "Content-Type: application/json" \
  -d '{"text": "Lost my baggage and nobody helped at arrivals."}'

curl -X POST $API/recommendations \
  -H "Content-Type: application/json" \
  -d '{"text": "Terrible legroom and outdated entertainment system."}'
```

## Step 7: Event-driven batch processing
Upload a CSV to the S3 `uploads/` prefix:
```bash
aws s3 cp data/raw/british_airways_reviews.csv s3://<bucket>/uploads/reviews.csv
```
The S3 processor Lambda analyzes each review and stores results in DynamoDB.

## Step 8: SageMaker Autopilot (optional)
```bash
export SAGEMAKER_ROLE_ARN=arn:aws:iam::<account>:role/SageMakerExecutionRole
python scripts/launch_autopilot.py --bucket <bucket> --role-arn $SAGEMAKER_ROLE_ARN
```

## Environment variables (Lambda — set in template)
| Variable | Default | Purpose |
|----------|---------|---------|
| USE_COMPREHEND | true | Amazon Comprehend sentiment |
| USE_BEDROCK | true | Bedrock recommendations |
| REVIEWS_TABLE | auto | DynamoDB persistence |
| DATA_BUCKET | auto | S3 artifact storage |

## Troubleshooting
- **Lambda timeout:** Increase MemorySize/Timeout in `template.yaml`
- **Bedrock access denied:** Enable model access in Bedrock console
- **S3 trigger not firing:** Verify `S3ProcessorPermission` and `uploads/` prefix
- **Large deployment package:** Use `--skip-bertopic` for Lambda; BERTopic is for local/dashboard only
