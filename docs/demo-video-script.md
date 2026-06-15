# Demo Video Script (3–5 minutes)

## Introduction (0:00 – 0:30)
"Hello, I'm presenting my Build AI with AWS course project: an AI-driven customer satisfaction platform for British Airways. The system analyzes passenger reviews, predicts satisfaction scores, discovers service issues, and generates personalized recommendations using AWS AI services."

## Problem & Dataset (0:30 – 1:00)
"We use 1,300 real British Airways customer reviews. Each review is cleaned and processed with NLP — tokenization, stopword removal, and multi-model sentiment analysis using VADER, TextBlob, DistilBERT, and Amazon Comprehend."

## ML Pipeline Demo (1:00 – 2:00)
*Show terminal:*
```bash
python scripts/run_pipeline.py
streamlit run dashboard/app.py
```
"Walk through the dashboard Overview tab — CSAT distribution, sentiment breakdown, and scatter plot. Open Analyze Review tab, paste a negative review about delays and baggage, enable Bedrock, click Analyze. Show predicted CSAT, sentiment label, issue theme, and AI-generated recommendations."

## Topic Insights (2:00 – 2:30)
"On the Topic Insights tab, LDA and BERTopic reveal recurring themes: flight delays, baggage handling, crew service, catering, and in-flight entertainment. These drive targeted operational improvements."

## AWS Architecture (2:30 – 3:30)
*Show architecture diagram in docs/architecture.md*
"The solution uses AWS Lambda and API Gateway for serverless APIs. Results persist to DynamoDB and S3. An event-driven S3 processor Lambda in a VPC automatically analyzes uploaded review files. SageMaker Autopilot can retrain the CSAT model at scale."

## API Demo (3:30 – 4:15)
*Show Postman or curl:*
```bash
curl -X POST https://<api-url>/Prod/recommendations \
  -H "Content-Type: application/json" \
  -d '{"text": "Flight delayed 5 hours, lost luggage, terrible food."}'
```
"Show JSON response with CSAT, sentiment, topic, and Bedrock recommendations."

## Conclusion (4:15 – 5:00)
"This project demonstrates cloud-based ML, NLP sentiment analysis, Generative AI with Bedrock, and serverless deployment — a practical AI application for the airline industry. Source code and documentation are on GitHub. Thank you."
