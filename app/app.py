"""
InsightText - Sentiment Intelligence Engine
Streamlit web app for real-time text sentiment prediction.

Run locally:
    streamlit run app/app.py
"""

import re
import json
import os
import joblib
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "sentiment_pipeline.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")
STOPWORDS_PATH = os.path.join(BASE_DIR, "model", "stopwords.json")

st.set_page_config(page_title="InsightText", page_icon="💬", layout="centered")


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(MODEL_PATH)
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    with open(STOPWORDS_PATH) as f:
        stopwords = set(json.load(f))
    return pipeline, metrics, stopwords


pipeline, metrics, STOPWORDS = load_artifacts()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


st.title("💬 InsightText")
st.caption("Sentiment Intelligence Engine — classify the sentiment of any review or text snippet.")

with st.sidebar:
    st.header("Model Info")
    best = metrics["best_model"]
    st.write(f"**Active model:** {best}")
    for r in metrics["results"]:
        if r["model"] == best:
            st.metric("Accuracy", r["accuracy"])
            st.metric("F1 Score", r["f1_score"])
    st.markdown("---")
    st.caption("Trained on 8,000 balanced IMDB movie reviews using TF-IDF + Logistic Regression.")
    st.markdown("**Pipeline:** HTML/punctuation cleanup → stopword removal → TF-IDF (unigrams + bigrams) → classifier")

st.subheader("Enter text to analyze")

example = st.selectbox(
    "Or try an example:",
    [
        "-- Type your own below --",
        "This movie was absolutely wonderful, the acting was superb and I was hooked from start to finish.",
        "Terrible film. Boring plot, wooden acting, and a complete waste of two hours.",
        "It was okay, not great but not terrible either. Some parts dragged.",
    ],
)

default_text = "" if example == "-- Type your own below --" else example
user_text = st.text_area("Review / text:", value=default_text, height=150,
                          placeholder="Type or paste a review here...")

if st.button("Analyze Sentiment", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("Text became empty after cleaning — try a longer sentence.")
        else:
            prediction = pipeline.predict([cleaned])[0]
            proba = pipeline.predict_proba([cleaned])[0]
            classes = pipeline.classes_
            confidence = max(proba)

            st.markdown("---")
            if prediction == "positive":
                st.success(f"😊 Positive Sentiment — Confidence: {confidence:.1%}")
            else:
                st.error(f"😞 Negative Sentiment — Confidence: {confidence:.1%}")

            st.progress(float(confidence))

            with st.expander("See cleaned text used by the model"):
                st.code(cleaned)

            with st.expander("See class probabilities"):
                for cls, p in zip(classes, proba):
                    st.write(f"**{cls}**: {p:.1%}")
