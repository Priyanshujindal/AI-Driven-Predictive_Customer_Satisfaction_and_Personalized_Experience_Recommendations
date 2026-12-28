"""Streamlit dashboard for BA customer satisfaction insights."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modeling.bertopic_modeling import get_bertopic_for_text
from src.modeling.topic_modeling import get_topic_for_text, predict_csat
from src.recommendations.recommendation_engine import generate_recommendations
from src.sentiment.sentiment_analyzer import analyze_text

st.set_page_config(page_title="SkySense — Customer Satisfaction Dashboard", page_icon="✈️", layout="wide")

PROCESSED_PATH = ROOT / "data/processed/ba_reviews_enriched.csv"
REPORT_PATH = ROOT / "artifacts/training_report.json"
CSAT_MODEL = ROOT / "models/csat_predictor.joblib"
TOPIC_MODEL = ROOT / "models/lda_topic_model.joblib"
BERTOPIC_MODEL = ROOT / "models/bertopic_model.joblib"


@st.cache_data
def load_data() -> pd.DataFrame:
    if PROCESSED_PATH.exists():
        return pd.read_csv(PROCESSED_PATH)
    return pd.DataFrame()


@st.cache_data
def load_sample_overview_data() -> pd.DataFrame:
    """Return representative sample review metrics when the full dataset is not yet generated."""
    samples = [
        ("Flight delayed 4 hours at Heathrow. Lost baggage and unhelpful ground staff.", 1.5),
        ("Seat was cramped and in-flight entertainment stopped working mid-flight.", 2.0),
        ("Check-in was smooth, cabin crew polite, food was average.", 3.2),
        ("Boarding was on time and luggage arrived quickly. Decent economy flight.", 3.8),
        ("Great crew service in Club World, comfortable lie-flat seat and smooth landing.", 4.7),
        ("Outstanding lounge experience at Terminal 5 and attentive cabin crew.", 4.9),
        ("Cancelled connection with minimal communication and long customer service queue.", 1.2),
        ("Clean cabin and friendly staff, though legroom felt slightly tight.", 3.5),
    ]
    rows = []
    for text, csat in samples:
        s = analyze_text(text, use_comprehend=False)
        rows.append(
            {
                "combined_text": text,
                "csat_score": csat,
                "label": s["label"],
                "vader_compound": s["vader_compound"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data
def load_report() -> dict:
    if REPORT_PATH.exists():
        with open(REPORT_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_resource
def load_csat_artifact():
    if CSAT_MODEL.exists():
        return joblib.load(CSAT_MODEL)
    return None


@st.cache_resource
def load_topic_artifact():
    if BERTOPIC_MODEL.exists():
        return ("bertopic", joblib.load(BERTOPIC_MODEL))
    if TOPIC_MODEL.exists():
        return ("lda", joblib.load(TOPIC_MODEL))
    return ("none", None)


def resolve_topic(text: str) -> dict:
    method, artifact = load_topic_artifact()
    if method == "bertopic" and artifact is not None:
        return get_bertopic_for_text(text, str(BERTOPIC_MODEL), artifact=artifact)
    if method == "lda" and artifact is not None:
        t = get_topic_for_text(text, str(TOPIC_MODEL), artifact=artifact)
        t["method"] = "lda"
        return t
    return {"theme": "General Service Quality", "topic_id": -1, "method": "none"}


def main() -> None:
    st.title("✈️ SkySense — Customer Satisfaction Intelligence")
    st.caption("NLP sentiment · CSAT prediction · LDA/BERTopic · Bedrock recommendations")

    df = load_data()
    report = load_report()

    active_tab = st.radio(
        "Navigation",
        ["Overview", "Analyze Review", "Topic Insights"],
        horizontal=True,
        label_visibility="collapsed",
        key="active_tab",
    )

    if active_tab == "Overview":
        st.markdown(
            "End-to-end customer satisfaction intelligence for **British Airways** — combining "
            "NLP sentiment scoring (VADER, TextBlob, DistilBERT, Comprehend), CSAT prediction, "
            "negative-review topic discovery (LDA & BERTopic), and personalized service recovery recommendations."
        )
        overview_df = df if not df.empty else load_sample_overview_data()
        if df.empty:
            st.caption("Showing built-in sample review overview.")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Reviews", len(overview_df))
        c2.metric("Avg CSAT", f"{overview_df['csat_score'].mean():.2f}")
        c3.metric("Negative %", f"{(overview_df['label'] == 'negative').mean() * 100:.1f}%")
        c4.metric("Positive %", f"{(overview_df['label'] == 'positive').mean() * 100:.1f}%")
        c5.metric("Neutral %", f"{(overview_df['label'] == 'neutral').mean() * 100:.1f}%")

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(
                px.histogram(overview_df, x="csat_score", nbins=20, title="CSAT Distribution"),
                use_container_width=True,
            )
        with col_b:
            sc = overview_df["label"].value_counts().reset_index()
            sc.columns = ["sentiment", "count"]
            st.plotly_chart(px.pie(sc, names="sentiment", values="count", title="Sentiment Breakdown"), use_container_width=True)

        st.plotly_chart(
            px.scatter(
                overview_df,
                x="vader_compound",
                y="csat_score",
                color="label",
                opacity=0.7,
                title="Sentiment Score vs. CSAT",
            ),
            use_container_width=True,
        )

    elif active_tab == "Analyze Review":
        st.subheader("Real-Time Review Analysis")
        default = (
            df["combined_text"].iloc[0]
            if not df.empty
            else "Flight delayed 4 hours. Lost baggage. Crew was unhelpful at Heathrow."
        )
        review_text = st.text_area("Customer review", value=default, height=150)
        c1, c2, c3 = st.columns(3)
        use_comprehend = c1.checkbox("Amazon Comprehend", value=os.getenv("USE_COMPREHEND", "false") == "true")
        use_bedrock = c2.checkbox("Amazon Bedrock", value=os.getenv("USE_BEDROCK", "false") == "true")
        use_distilbert = c3.checkbox("DistilBERT", value=False)

        if st.button("Analyze", type="primary"):
            if not review_text.strip():
                st.warning("Please enter a customer review to analyze.")
            else:
                try:
                    with st.spinner("Analyzing review (first run loads NLP/topic models)..."):
                        sentiment = analyze_text(review_text, use_comprehend=use_comprehend)
                        if use_distilbert:
                            from src.sentiment.distilbert_analyzer import analyze_distilbert

                            sentiment.update(analyze_distilbert(review_text))
                        csat_artifact = load_csat_artifact()
                        csat = (
                            predict_csat(review_text, sentiment, str(CSAT_MODEL), artifact=csat_artifact)
                            if csat_artifact is not None
                            else max(1.0, min(5.0, round(3.0 + sentiment["vader_compound"] * 2.0, 2)))
                        )
                        topic = resolve_topic(review_text)
                        recs = generate_recommendations(
                            review_text, topic["theme"], sentiment["label"], csat, use_bedrock=use_bedrock
                        )
                    st.session_state["last_analysis"] = {
                        "csat": csat,
                        "sentiment": sentiment,
                        "topic": topic,
                        "recommendations": recs,
                    }
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

        if "last_analysis" in st.session_state:
            res = st.session_state["last_analysis"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("CSAT", f"{res['csat']}/5")
            m2.metric("Sentiment", res["sentiment"]["label"].title())
            m3.metric("Theme", res["topic"]["theme"])
            m4.metric("Model", res["topic"].get("method", "lda").upper())
            st.json(
                {
                    "sentiment": res["sentiment"],
                    "topic": res["topic"],
                    "recommendations": res["recommendations"],
                }
            )

    elif active_tab == "Topic Insights":
        st.subheader("Negative Review Themes")
        lda_summary = report.get("lda_topic_summary", report.get("topic_summary", []))
        bertopic_summary = report.get("bertopic_topic_summary", [])

        if lda_summary:
            st.markdown("**LDA Topics**")
            lda_df = pd.DataFrame(lda_summary)
            st.plotly_chart(
                px.bar(lda_df, x="theme", y="negative_review_count", title="LDA — Negative Reviews by Theme"),
                use_container_width=True,
            )
            st.dataframe(lda_df, use_container_width=True)

        if bertopic_summary:
            st.markdown("**BERTopic Themes**")
            bt_df = pd.DataFrame(bertopic_summary)
            st.plotly_chart(
                px.bar(bt_df, x="theme", y="negative_review_count", title="BERTopic — Negative Reviews by Theme"),
                use_container_width=True,
            )
            st.dataframe(bt_df, use_container_width=True)

        if not lda_summary and not bertopic_summary:
            st.info("Run `python scripts/train_models.py` to generate topic insights.")


if __name__ == "__main__":
    main()
