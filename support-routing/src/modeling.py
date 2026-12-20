from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


def _train_text_classifier(frame, target, extra_fields, output_path):
    data = frame[frame[target].notna() & (frame["text"].str.len() > 0)].copy()
    combined = data["text"].astype(str)
    for field in extra_fields:
        if field in data:
            combined = combined + " [" + field.upper() + "] " + data[field].fillna("Unknown").astype(str)
    X_train, X_test, y_train, y_test = train_test_split(combined, data[target], test_size=0.2, random_state=42, stratify=data[target])
    model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, stop_words="english", sublinear_tf=True)), ("classifier", LogisticRegression(max_iter=1600, class_weight="balanced"))])
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    metrics = {"rows": int(len(data)), "accuracy": float(accuracy_score(y_test, prediction)), "macro_f1": float(f1_score(y_test, prediction, average="macro")), "report": classification_report(y_test, prediction, output_dict=True, zero_division=0)}
    joblib.dump({"model": model, "extra_fields": extra_fields}, output_path)
    return metrics


def train_models(df: pd.DataFrame, out_dir="results"):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    category_metrics = _train_text_classifier(df, "ticket_type", ["ticket_channel", "product_purchased"], out / "category_classifier.joblib")
    priority_metrics = _train_text_classifier(df, "ticket_priority", ["ticket_type", "ticket_channel", "product_purchased"], out / "priority_classifier.joblib")
    time_values = pd.to_numeric(df["time_to_resolution"], errors="coerce")
    metrics = {"category_classifier": category_metrics, "priority_classifier": priority_metrics, "time_to_resolution_observed_rows": int(time_values.notna().sum()), "time_to_resolution_missing_share": float(time_values.isna().mean()), "note": "The selected source version has no observed time-to-resolution values; regression is therefore not trained."}
    (out / "ml_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = df["ticket_type"].value_counts().sort_values(ascending=False)
    ax = counts.plot(kind="bar", figsize=(9, 5), rot=25)
    ax.set_title("Tickets by category"); ax.set_xlabel("Category"); ax.set_ylabel("Tickets")
    plt.tight_layout(); plt.savefig(out / "tickets_by_category.png", dpi=160); plt.close()
    return metrics
