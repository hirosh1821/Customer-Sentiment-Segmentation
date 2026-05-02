import argparse
import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def rating_to_segment(rating: float) -> str:
    if rating >= 4:
        return "Advocate"
    if rating <= 2:
        return "Detractor"
    return "Passive"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--model-out", type=Path, default=Path("models/sentiment_segmenter.joblib"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    required = {"review_text", "rating"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.dropna(subset=["review_text", "rating"]).copy()
    df["text_clean"] = df["review_text"].map(clean_text)
    df["segment"] = df["rating"].astype(float).map(rating_to_segment)

    test_rows = max(1, int(round(len(df) * 0.2)))
    can_stratify = df["segment"].value_counts().min() > 1 and test_rows >= df["segment"].nunique()
    x_train, x_test, y_train, y_test = train_test_split(
        df["text_clean"],
        df["segment"],
        test_size=0.2,
        random_state=42,
        stratify=df["segment"] if can_stratify else None,
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=None)),
    ])
    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    metrics = {
        "rows": int(len(df)),
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "classification_report": classification_report(y_test, preds, output_dict=True),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(model, args.model_out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
