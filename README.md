# 💬 InsightText — Sentiment Intelligence Engine

An end-to-end NLP project that classifies the sentiment (positive/negative) of movie reviews using text preprocessing, TF-IDF vectorization, and classical ML classifiers — deployed as an interactive Streamlit app.

## Problem Statement

Businesses receive large volumes of unstructured text feedback (reviews, comments, support tickets) and need to quickly gauge sentiment at scale instead of reading every entry manually. InsightText automates this by classifying free-text input as positive or negative in real time.

## Dataset

- **Source:** IMDB Movie Reviews dataset (50,000 reviews, balanced positive/negative)
- **Used subset:** 8,000 reviews (4,000 positive / 4,000 negative) — balanced sample for fast, reliable training
- **Columns:** `review` (raw text), `sentiment` (positive/negative label)

## Project Structure

```
insighttext/
├── data/
│   └── IMDB_Dataset.csv
├── src/
│   └── train.py                  # Full training pipeline
├── model/
│   ├── sentiment_pipeline.pkl     # Saved sklearn Pipeline (TF-IDF + classifier)
│   ├── metrics.json               # Evaluation results for all models tried
│   └── stopwords.json             # Stopword list (shared between train & app)
├── app/
│   └── app.py                    # Streamlit deployment app
├── requirements.txt
└── README.md
```

## Approach / Workflow

1. **Text Cleaning** — lowercased text, stripped HTML tags (e.g. `<br />` common in scraped reviews), removed punctuation/numbers, filtered out a self-contained stopword list and short tokens (≤2 chars). Built without external corpus downloads (no `nltk.download`) so it runs reliably in any environment, including offline/restricted-network setups.
2. **Feature Extraction** — `TfidfVectorizer` with unigrams + bigrams, capped at 8,000 features, `min_df=2` to drop rare noise terms.
3. **Model Comparison:**

   | Model | Accuracy | Precision | Recall | F1 Score |
   |---|---|---|---|---|
   | Naive Bayes | 0.856 | 0.853 | 0.860 | 0.856 |
   | **Logistic Regression (selected)** | **0.884** | 0.869 | 0.904 | **0.886** |

   Logistic Regression outperformed Naive Bayes on every metric and was selected as the production model.
4. **Deployment** — the fitted TF-IDF + Logistic Regression pipeline is saved with `joblib` and served via Streamlit, where a user pastes any text and instantly sees the predicted sentiment with confidence score and class probabilities.

## How to Run Locally

```bash
# 1. Clone the repo and move into the project folder
git clone <your-repo-url>
cd insighttext

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model from scratch
python src/train.py

# 4. Launch the app
streamlit run app/app.py
```

The app opens at `http://localhost:8501`.

## Key Talking Points (for interviews)

- **Why TF-IDF over simple word counts?** TF-IDF down-weights very common words across all documents and up-weights words that are distinctive to a specific review, giving the classifier more discriminative features.
- **Why include bigrams?** Unigrams alone lose context — e.g. "not good" vs "good" — bigrams help capture short negation/intensifier phrases that flip sentiment.
- **Why avoid `nltk.download`?** Corpus downloads require external network calls at runtime, which can silently fail in restricted/offline environments (like CI pipelines or some deployment platforms). A self-contained stopword list makes the pipeline fully reproducible.
- **Future scope:** mention that a transformer-based model (e.g., a fine-tuned BERT) would likely push accuracy past 90%+, showing awareness of state-of-the-art without overclaiming what was actually built.

## Future Improvements

- Fine-tune a DistilBERT/BERT model for higher accuracy
- Add multi-class sentiment (positive/neutral/negative) instead of binary
- Add a batch-upload mode (CSV of reviews → bulk sentiment report)
- Track model performance drift on new incoming text over time
