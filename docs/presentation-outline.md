# Final Presentation Outline (8–10 slides)

## Slide 1: Title
- AI-Driven Predictive Customer Satisfaction for British Airways
- Build AI with AWS — Course Project

## Slide 2: Problem Statement
- Competitive airline industry; sentiment drives loyalty
- Manual review analysis doesn't scale
- Need proactive CSAT prediction and targeted service recovery

## Slide 3: Solution Overview
- NLP sentiment pipeline on 1,300 BA reviews
- ML CSAT prediction + LDA topic discovery
- Personalized recommendations via Bedrock GenAI
- Serverless APIs + Streamlit dashboard

## Slide 4: Architecture
- Include diagram from `docs/architecture.md`
- S3, DynamoDB, Lambda, API Gateway, Comprehend, SageMaker, Bedrock

## Slide 5: Data & NLP Pipeline
- Dataset: British Airways customer reviews
- Preprocessing: tokenization, stopwords, cleaning
- Sentiment: VADER, TextBlob, Amazon Comprehend

## Slide 6: ML Models
- CSAT predictor (gradient boosting on NLP features)
- SageMaker Autopilot path for cloud AutoML
- LDA topics: delays, baggage, crew, catering, IFE

## Slide 7: Generative AI Recommendations
- Amazon Bedrock (Claude) for personalized actions
- Rule-based fallback for offline/demo mode
- Compensation and talking-point suggestions

## Slide 8: Serverless API Demo
- POST `/sentiment`, `/predict-csat`, `/recommendations`
- Live demo with negative review example

## Slide 9: Dashboard & Business Impact
- Streamlit: sentiment trends, CSAT distribution, topic insights
- Enables data-driven decisions for customer service teams

## Slide 10: Conclusion & Next Steps
- Retrain with SageMaker Autopilot on new data
- Enable Comprehend + Bedrock in production
- Integrate with CRM / case management systems
