# Final Presentation — Build AI with AWS

---

## Slide 1: Title
**AI-Driven Predictive Customer Satisfaction & Personalized Experience Recommendations**

British Airways | Build AI with AWS Course Project

Priyanshu Jindal

---

## Slide 2: Problem Statement
- Airlines receive thousands of unstructured passenger reviews
- Manual analysis is slow and inconsistent
- British Airways needs to **predict satisfaction**, **detect issues**, and **act proactively**

---

## Slide 3: Solution Overview
| Component | Technology |
|-----------|------------|
| NLP Pipeline | VADER, TextBlob, DistilBERT, Comprehend |
| CSAT Prediction | Gradient Boosting + SageMaker Autopilot |
| Topic Modeling | LDA + BERTopic |
| Recommendations | Rule engine + Amazon Bedrock |
| Deployment | Lambda, API Gateway, S3, DynamoDB, VPC |

---

## Slide 4: Architecture
![Architecture](architecture-diagram.png)

**Flow:** Reviews → S3 → NLP → ML Models → Lambda APIs → Dashboard

- Event-driven: S3 upload triggers batch analysis Lambda in VPC
- API Lambdas persist results to DynamoDB + S3

---

## Slide 5: Dataset & NLP
- **1,300 British Airways passenger reviews**
- Cleaning, tokenization, stopword removal
- Multi-model sentiment ensemble
- Enriched features for CSAT modeling

---

## Slide 6: ML Models
**CSAT Predictor**
- Features: sentiment scores + TF-IDF text vectors
- Metrics: MAE ~0.02, R² ~0.99 on holdout set

**Topic Models**
- LDA: 8 airline service themes
- BERTopic: semantic clustering of negative reviews

---

## Slide 7: Generative AI (Bedrock)
- Claude generates personalized recovery actions
- Compensation suggestions and agent talking points
- Fallback rule engine for offline/demo mode

**Prompt engineering:** theme + sentiment + CSAT + review text → structured JSON

---

## Slide 8: Serverless API Demo
```
POST /sentiment         → Comprehend + VADER + TextBlob
POST /predict-csat      → ML satisfaction score (1–5)
POST /recommendations   → Topic + Bedrock actions
```

Upload `uploads/reviews.csv` to S3 → automatic batch processing

---

## Slide 9: Business Impact
- **Customer Service:** Prioritize high-risk negative reviews
- **Operations:** Target delays, baggage, catering by theme frequency
- **Leadership:** Real-time CSAT trends on Streamlit dashboard

---

## Slide 10: Conclusion & Next Steps
- Full AWS serverless AI pipeline delivered
- GitHub repo with code, docs, and deployment guide
- Future: CRM integration, Lex chatbot, live SageMaker endpoint

**Thank you**
