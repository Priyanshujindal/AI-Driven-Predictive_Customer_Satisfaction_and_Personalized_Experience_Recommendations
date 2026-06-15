# Project Proposal

## Problem Statement

British Airways operates in a highly competitive airline market where customer sentiment directly impacts brand loyalty and revenue. Thousands of passenger reviews highlight recurring pain points—flight delays, baggage issues, crew service, and in-flight experience—but manually analyzing this feedback at scale is slow and inconsistent.

## Solution Overview

This project delivers an **AI-driven predictive customer satisfaction platform** that:

1. Ingests and preprocesses 1,300 British Airways customer reviews using NLP
2. Extracts sentiment using **VADER**, **TextBlob**, **DistilBERT**, and **Amazon Comprehend**
3. Predicts **CSAT** scores using gradient boosting with **SageMaker Autopilot** cloud path
4. Discovers service themes via **LDA** and **BERTopic** on negative reviews
5. Generates **personalized recommendations** via rule engine and **Amazon Bedrock**
6. Exposes capabilities through **Lambda + API Gateway** with **DynamoDB** and **S3** persistence
7. Processes batch uploads via **event-driven S3 → Lambda** workflow in a **VPC**
8. Visualizes trends in a **Streamlit** dashboard

## AWS Services Used

| Service | Purpose |
|---------|---------|
| **VPC** | Private subnets, security groups, gateway endpoints |
| **S3** | Datasets, model artifacts, analysis results, upload triggers |
| **DynamoDB** | Persist API analysis records with GSI on timestamp |
| **Lambda** | Sentiment, CSAT, recommendations, S3 batch processor |
| **API Gateway** | REST API endpoints |
| **Comprehend** | Managed NLP sentiment detection |
| **SageMaker Autopilot** | Cloud AutoML for CSAT regression |
| **Bedrock** | Generative AI recommendations (Claude) |

## Architecture Diagram

See [architecture.md](architecture.md).

## Weekly Deliverables

| Week | Deliverable | Status |
|------|-------------|--------|
| Week 3 | Proposal, architecture, AWS services | Complete |
| Week 4 | Lambda APIs, DynamoDB, GitHub repo | Complete |
| Week 5 | AI/ML integration (Comprehend, SageMaker, DistilBERT) | Complete |
| Final | Bedrock GenAI, deploy guide, slides, demo script | Complete |
