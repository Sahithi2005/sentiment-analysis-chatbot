"""Text cleaning + TF-IDF + Logistic Regression sentiment classifier (positive / neutral / negative)."""
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
SEED_CSV = ROOT / "data" / "seed_sentiment.csv"
MODEL_PATH = ROOT / "outputs" / "sentiment_model.joblib"
LABELS = ["negative", "neutral", "positive"]
NEGATIONS = {"not", "no", "never", "n't", "cannot", "cant", "dont", "wont", "isnt", "wasnt"}


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/@mentions/punctuation, and glue negations to the next word ('not good' -> 'not_good')."""
    t = text.lower()
    t = re.sub(r"https?://\S+|@\w+", " ", t)
    t = t.replace("n't", " not").replace("won't", "will not")
    t = re.sub(r"[^a-z\s]", " ", t)
    toks, out, i = t.split(), [], 0
    while i < len(toks):
        if toks[i] in NEGATIONS and i + 1 < len(toks):
            out.append(f"not_{toks[i + 1]}"); i += 2
        else:
            out.append(toks[i]); i += 1
    return " ".join(out)


def load_dataset(path=SEED_CSV, text_col="text", label_col="label") -> pd.DataFrame:
    """Works with the seed CSV or e.g. Kaggle 'Twitter US Airline Sentiment' (Tweets.csv):
    pass text_col='text', label_col='airline_sentiment'."""
    df = pd.read_csv(path)[[text_col, label_col]].dropna()
    df.columns = ["text", "label"]
    df["label"] = df["label"].str.lower().str.strip()
    return df[df.label.isin(LABELS)]


def build() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=3.0, class_weight="balanced")),
    ])


def train(df, model_path=MODEL_PATH, seed=42):
    X_tr, X_te, y_tr, y_te = train_test_split(df.text, df.label, test_size=0.25, stratify=df.label, random_state=seed)
    model = build().fit(X_tr, y_tr)
    report = classification_report(y_te, model.predict(X_te), output_dict=True, zero_division=0)
    model.fit(df.text, df.label)  # refit on everything for the shipped model
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model, report


def predict(model, text: str):
    proba = model.predict_proba([text])[0]
    i = proba.argmax()
    return model.classes_[i], float(proba[i])
