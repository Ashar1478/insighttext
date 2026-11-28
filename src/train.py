"""
InsightText - Sentiment Intelligence Engine
Training script: cleans raw movie review text, vectorizes it with TF-IDF,
compares classifiers, and saves the best pipeline for deployment.

Note: Text cleaning uses a self-contained stopword list and regex-based
tokenization (no external NLTK corpus downloads required), so this script
runs reliably in any offline / restricted-network environment.
"""

import re
import json
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "IMDB_Dataset.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# Compact, self-contained English stopword list (avoids needing nltk.download)
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can't cannot could couldn't did didn't do does
doesn't doing don't down during each few for from further had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's
whom why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())


def clean_text(text: str) -> str:
    """Lowercase, strip HTML tags, remove punctuation/numbers, drop stopwords."""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags e.g. <br />
    text = re.sub(r"[^a-z\s]", " ", text)        # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


def evaluate(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, pos_label="positive"), 4),
        "recall": round(recall_score(y_test, y_pred, pos_label="positive"), 4),
        "f1_score": round(f1_score(y_test, y_pred, pos_label="positive"), 4),
    }
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        if k != "model":
            print(f"{k:>10}: {v}")
    print(confusion_matrix(y_test, y_pred, labels=["negative", "positive"]))
    return metrics


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print(df["sentiment"].value_counts())

    print("\nCleaning text (removing HTML tags, punctuation, stopwords)...")
    df["clean_review"] = df["review"].apply(clean_text)

    X = df["clean_review"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }

    results = []
    fitted_pipelines = {}

    for name, model in models.items():
        pipeline = Pipeline(steps=[
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2)),
            ("classifier", model),
        ])
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        results.append(evaluate(name, pipeline, X_test, y_test))

    best = max(results, key=lambda r: r["f1_score"])
    best_name = best["model"]
    best_pipeline = fitted_pipelines[best_name]
    print(f"\n>>> Best model selected: {best_name} (F1 = {best['f1_score']})")

    joblib.dump(best_pipeline, os.path.join(MODEL_DIR, "sentiment_pipeline.pkl"))

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    print("\nSaved: model/sentiment_pipeline.pkl, model/metrics.json")

    y_pred = best_pipeline.predict(X_test)
    print("\nClassification Report (Best Model):")
    print(classification_report(y_test, y_pred))

    # Save the clean_text function's stopword list alongside model so app.py can reuse identical logic
    with open(os.path.join(MODEL_DIR, "stopwords.json"), "w") as f:
        json.dump(sorted(list(STOPWORDS)), f)


if __name__ == "__main__":
    main()
