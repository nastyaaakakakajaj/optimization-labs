from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, mean_absolute_error, r2_score


def train_models(df: pd.DataFrame, out_dir="results"):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    labeled = df[df["ticket_type"].notna() & (df["text"].str.len() > 0)].copy()
    X_train, X_test, y_train, y_test = train_test_split(labeled["text"], labeled["ticket_type"], test_size=0.2, random_state=42, stratify=labeled["ticket_type"])
    clf = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, stop_words="english", sublinear_tf=True)), ("model", LogisticRegression(max_iter=1200, class_weight="balanced"))])
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    metrics = {"category_accuracy": float(accuracy_score(y_test, pred)), "category_macro_f1": float(f1_score(y_test, pred, average="macro")), "category_report": classification_report(y_test, pred, output_dict=True, zero_division=0)}
    joblib.dump(clf, out / "category_classifier.joblib")
    reg_df = df[df["time_to_resolution"].notna() & (df["time_to_resolution"] >= 0)].copy()
    reg_metrics = {"resolution_rows": int(len(reg_df))}
    if len(reg_df) >= 30:
        features = [c for c in ["ticket_type", "ticket_priority", "ticket_channel"] if c in reg_df]
        X = reg_df[features].fillna("Unknown")
        y = np.log1p(reg_df["time_to_resolution"].astype(float))
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        reg = make_pipeline(OneHotEncoder(handle_unknown="ignore"), Ridge(alpha=2.0))
        reg.fit(Xtr, ytr)
        prediction = np.maximum(0, np.expm1(reg.predict(Xte)))
        actual = np.expm1(yte)
        reg_metrics.update({"resolution_mae_minutes": float(mean_absolute_error(actual, prediction)), "resolution_r2_log_scale": float(r2_score(yte, reg.predict(Xte)))})
        joblib.dump({"features": features, "model": reg}, out / "resolution_regressor.joblib")
    else:
        reg_metrics["note"] = "Not enough observed resolution times for a reliable regression model."
    metrics.update(reg_metrics)
    (out / "ml_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = df["ticket_type"].value_counts().sort_values(ascending=False)
    ax = counts.plot(kind="bar", figsize=(9, 5), rot=25)
    ax.set_title("Tickets by category"); ax.set_xlabel("Category"); ax.set_ylabel("Tickets")
    plt.tight_layout(); plt.savefig(out / "tickets_by_category.png", dpi=160); plt.close()
    return clf, metrics
