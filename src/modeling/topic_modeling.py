"""CSAT prediction model and LDA topic modeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from gensim import corpora
from gensim.models import LdaModel
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "vader_compound",
    "vader_pos",
    "vader_neg",
    "vader_neu",
    "textblob_polarity",
    "textblob_subjectivity",
    "word_count",
]


def _topic_keywords(model: LatentDirichletAllocation, vectorizer: CountVectorizer, n: int = 8):
    terms = vectorizer.get_feature_names_out()
    topics = []
    for idx, weights in enumerate(model.components_):
        top_indices = weights.argsort()[-n:][::-1]
        keywords = [terms[i] for i in top_indices]
        topics.append({"topic_id": idx, "keywords": keywords})
    return topics


def train_csat_model(
    df: pd.DataFrame,
    text_col: str = "clean_text",
    target_col: str = "csat_score",
    model_path: str = "models/csat_predictor.joblib",
    vectorizer_path: str = "models/tfidf_vectorizer.joblib",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    X_num = df[FEATURE_COLUMNS].fillna(0.0)
    tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=2)
    X_text = tfidf.fit_transform(df[text_col].fillna(""))
    X = np.hstack([X_num.values, X_text.toarray()])
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = GradientBoostingRegressor(random_state=random_state)
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    metrics = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "r2": float(r2_score(y_test, preds)),
    }

    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_columns": FEATURE_COLUMNS,
        "tfidf": tfidf,
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    joblib.dump(tfidf, vectorizer_path)
    return {"metrics": metrics, "model_path": model_path}


def predict_csat(
    text: str,
    sentiment: dict[str, float],
    model_path: str,
    artifact: dict[str, Any] | None = None,
) -> float:
    artifact = artifact if artifact is not None else joblib.load(model_path)
    model = artifact["model"]
    scaler = artifact["scaler"]
    tfidf = artifact["tfidf"]
    from src.preprocessing.nlp_pipeline import preprocess_review

    clean = preprocess_review(text)
    num = np.array(
        [
            [
                sentiment.get("vader_compound", 0),
                sentiment.get("vader_pos", 0),
                sentiment.get("vader_neg", 0),
                sentiment.get("vader_neu", 0),
                sentiment.get("textblob_polarity", 0),
                sentiment.get("textblob_subjectivity", 0),
                len(clean.split()),
            ]
        ]
    )
    text_vec = tfidf.transform([clean]).toarray()
    X = np.hstack([num, text_vec])
    X_scaled = scaler.transform(X)
    score = float(model.predict(X_scaled)[0])
    return round(max(1.0, min(5.0, score)), 2)


def train_lda_topics(
    df: pd.DataFrame,
    text_col: str = "clean_text",
    n_topics: int = 8,
    model_path: str = "models/lda_topic_model.joblib",
    random_state: int = 42,
) -> dict[str, Any]:
    texts = df[text_col].fillna("").tolist()
    count_vec = CountVectorizer(max_features=1000, min_df=2, max_df=0.9)
    dtm = count_vec.fit_transform(texts)

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=random_state,
        learning_method="batch",
        max_iter=20,
    )
    lda.fit(dtm)
    topics = _topic_keywords(lda, count_vec)

    # Assign dominant topic per review
    topic_dist = lda.transform(dtm)
    dominant = topic_dist.argmax(axis=1)

    artifact = {
        "lda": lda,
        "vectorizer": count_vec,
        "topics": topics,
        "topic_labels": _label_topics(topics),
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    topic_summary = summarize_negative_topics(df, dominant, artifact["topic_labels"])
    return {
        "model_path": model_path,
        "topics": topics,
        "topic_labels": artifact["topic_labels"],
        "topic_summary": topic_summary,
        "dominant_topics": dominant.tolist(),
    }


def _label_topics(topics: list[dict]) -> dict[int, str]:
    """Map LDA keywords to human-readable airline service themes."""
    keyword_map = {
        ("delay", "late", "waiting", "hours", "schedule"): "Flight Delays & Scheduling",
        ("baggage", "luggage", "lost", "damaged", "bags"): "Baggage Handling",
        ("crew", "staff", "service", "rude", "helpful"): "Cabin Crew & Service",
        ("seat", "legroom", "comfort", "space", "cramped"): "Seat Comfort & Legroom",
        ("food", "meal", "drink", "water", "cookie"): "In-Flight Catering",
        ("entertainment", "screen", "movie", "wifi", "charging"): "IFE & Connectivity",
        ("check", "boarding", "gate", "airport", "lounge"): "Airport & Boarding",
        ("pilot", "captain", "technical", "engineer", "safety"): "Operations & Safety",
    }
    labels: dict[int, str] = {}
    for topic in topics:
        words = set(topic["keywords"])
        best_label = f"Topic {topic['topic_id']}"
        best_overlap = 0
        for keys, label in keyword_map.items():
            overlap = len(words & set(keys))
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = label
        labels[topic["topic_id"]] = best_label
    return labels


def summarize_negative_topics(
    df: pd.DataFrame,
    dominant_topics: np.ndarray,
    topic_labels: dict[int, str],
) -> list[dict[str, Any]]:
    work = df.copy()
    work["dominant_topic"] = dominant_topics
    negatives = work[work["label"] == "negative"] if "label" in work.columns else work
    summary = []
    for topic_id, label in topic_labels.items():
        subset = negatives[negatives["dominant_topic"] == topic_id]
        if len(subset) == 0:
            continue
        avg_csat = float(subset["csat_score"].mean()) if "csat_score" in subset else None
        summary.append(
            {
                "topic_id": topic_id,
                "theme": label,
                "negative_review_count": int(len(subset)),
                "avg_csat": avg_csat,
                "sample_review": subset["combined_text"].iloc[0][:300],
            }
        )
    summary.sort(key=lambda x: x["negative_review_count"], reverse=True)
    return summary


def get_topic_for_text(
    text: str,
    model_path: str,
    artifact: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from src.preprocessing.nlp_pipeline import preprocess_review

    artifact = artifact if artifact is not None else joblib.load(model_path)
    lda = artifact["lda"]
    vectorizer = artifact["vectorizer"]
    labels = artifact["topic_labels"]
    clean = preprocess_review(text)
    dtm = vectorizer.transform([clean])
    dist = lda.transform(dtm)[0]
    topic_id = int(dist.argmax())
    return {
        "topic_id": topic_id,
        "theme": labels.get(topic_id, f"Topic {topic_id}"),
        "confidence": float(dist[topic_id]),
        "distribution": dist.tolist(),
    }
