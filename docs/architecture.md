# Architecture

## System Overview

```mermaid
flowchart TB
    subgraph DataLayer [Data Layer]
        GD[Google Drive Dataset]
        S3[(Amazon S3)]
        DDB[(DynamoDB)]
    end

    subgraph VPC [VPC - Event Processing]
        S3L[S3 Processor Lambda]
        VPCE[DynamoDB / S3 VPC Endpoints]
    end

    subgraph Processing [ML Pipeline]
        PRE[NLP Preprocessing]
        SENT[VADER + TextBlob + DistilBERT + Comprehend]
        CSAT[CSAT Predictor]
        LDA[LDA + BERTopic]
    end

    subgraph GenAI [Generative AI]
        BR[Amazon Bedrock Claude]
    end

    subgraph Serverless [Serverless API]
        APIGW[API Gateway]
        L1[Lambda: Sentiment]
        L2[Lambda: Predict CSAT]
        L3[Lambda: Recommendations]
    end

    subgraph UI [Visualization]
        ST[Streamlit Dashboard]
        NB[Jupyter Notebook]
    end

    GD --> PRE
    PRE --> SENT
    SENT --> CSAT
    SENT --> LDA
    PRE --> S3
    CSAT --> S3
    LDA --> S3

    S3 -->|uploads/ trigger| S3L
    S3L --> VPCE
    S3L --> DDB

    APIGW --> L1
    APIGW --> L2
    APIGW --> L3
    L1 --> SENT
    L2 --> CSAT
    L3 --> LDA
    L3 --> BR
    L1 & L2 & L3 --> DDB
    L1 & L2 & L3 --> S3

    ST --> APIGW
    NB --> PRE
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/sentiment` | Multi-model sentiment analysis + Comprehend |
| POST | `/predict-csat` | ML CSAT prediction (1–5) |
| POST | `/recommendations` | BERTopic/LDA theme + Bedrock actions |

## Event-Driven Workflow

1. User uploads `reviews.csv` to `s3://<bucket>/uploads/`
2. S3 event triggers **S3 Processor Lambda** (runs in VPC)
3. Lambda analyzes each review → writes to DynamoDB + S3

## Data Flow

1. **Ingest**: Download BA reviews from Google Drive
2. **Preprocess**: Clean, tokenize, remove stopwords
3. **Enrich**: VADER, TextBlob, optional DistilBERT/Comprehend → CSAT labels
4. **Train**: CSAT model + LDA + BERTopic
5. **Deploy**: SAM stack with Lambda, API Gateway, VPC, S3, DynamoDB
6. **Serve**: APIs + dashboard for real-time analysis

## Security

- S3 public access blocked
- IAM least-privilege per Lambda
- VPC security groups for event processor
- Secrets via environment variables / AWS Parameter Store

## Scalability

- Lambda auto-scaling per request
- DynamoDB on-demand billing
- S3 for durable storage
- SageMaker Autopilot for retraining at scale
