"""
ml_models/thunderstorm_model.py
Modules 5 & 6 – Thunderstorm Prediction Model Training & Inference.

Algorithms compared:
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier

Data leakage prevention:
  - Chronological 80/20 train/test split (earlier timestamps train, later timestamps test).
  - Median imputation & feature scaling are fitted ONLY inside sklearn Pipelines on training data.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import Config
from ml_models.evaluation import compute_classification_metrics, save_evaluation_plots
from ml_models.feature_extraction import THUNDERSTORM_FEATURES, extract_features
from ml_models.preprocessing import load_and_integrate_datasets

MODEL_PATH = Config.SAVED_MODELS_DIR / "thunderstorm_best_model.joblib"
METRICS_PATH = Config.SAVED_MODELS_DIR / "thunderstorm_metrics.json"
CHARTS_DIR = Config.STATIC_DIR / "images"


def _build_candidate_models(seed: int = 42) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(max_depth=6, min_samples_leaf=15, random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=160, max_depth=10, min_samples_leaf=8, random_state=seed, n_jobs=-1
            )),
        ]),
    }


def train_thunderstorm_models(force_regen_data: bool = False) -> dict:
    """Train, compare, evaluate, and save the best Thunderstorm prediction pipeline."""
    integrated_df, prep_report = load_and_integrate_datasets(force_regenerate=force_regen_data)
    feat_df = extract_features(integrated_df)

    # Chronological 80/20 split (no shuffling -> prevents temporal leakage)
    split_idx = int(len(feat_df) * 0.8)
    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:]

    X_train = train_df[THUNDERSTORM_FEATURES]
    y_train = train_df["thunderstorm_occurred"].astype(int)
    X_test = test_df[THUNDERSTORM_FEATURES]
    y_test = test_df["thunderstorm_occurred"].astype(int)

    candidates = _build_candidate_models()
    comparison = {}
    trained_pipelines = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        comparison[name] = compute_classification_metrics(y_test, y_pred, y_prob)
        trained_pipelines[name] = pipe

    # Select best model by F1-Score (balanced precision & recall for storm events)
    best_name = max(comparison.keys(), key=lambda k: (comparison[k]["f1_score"], comparison[k]["roc_auc"]))
    best_pipe = trained_pipelines[best_name]

    Config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)

    # Save visual comparison & confusion matrix plots
    save_evaluation_plots("Thunderstorm", comparison, best_name, CHARTS_DIR)

    # Feature importance if supported by best model
    feature_importance = []
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        pairs = sorted(zip(THUNDERSTORM_FEATURES, clf.feature_importances_), key=lambda x: x[1], reverse=True)
        feature_importance = [{"feature": f, "importance": round(float(v), 4)} for f, v in pairs[:10]]
    elif hasattr(clf, "coef_"):
        pairs = sorted(zip(THUNDERSTORM_FEATURES, abs(clf.coef_[0])), key=lambda x: x[1], reverse=True)
        feature_importance = [{"feature": f, "importance": round(float(v), 4)} for f, v in pairs[:10]]

    summary = {
        "target": "thunderstorm_occurred",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset_note": "Trained on clearly labelled synthetic historical multi-source sample dataset (not real IMD archive).",
        "split_strategy": "Chronological 80% Train / 20% Test (no shuffling)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "best_model": best_name,
        "models": comparison,
        "feature_importance": feature_importance,
        "preprocessing_report": prep_report,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_thunderstorm_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def _classify_thunderstorm_prob(prob_pct: float) -> tuple[str, str, str]:
    """Map probability (0–100%) to (status, risk_level, advisory)."""
    if prob_pct >= 75:
        return (
            "High Risk",
            "High",
            "Severe convective storm conditions likely. Avoid open areas, secure loose items, and monitor official IMD warnings.",
        )
    if prob_pct >= 50:
        return (
            "Likely",
            "Medium-High",
            "Strong thunderstorm potential in the next 0–2 hours. Postpone unnecessary outdoor activities.",
        )
    if prob_pct >= 28:
        return (
            "Possible",
            "Medium",
            "Developing clouds and atmospheric instability detected. Keep checking radar and alerts.",
        )
    return (
        "Unlikely",
        "Low",
        "Atmosphere appears relatively stable. Low immediate thunderstorm risk.",
    )


def predict_thunderstorm(obs: dict, forecast_window: str = "0–2 Hours") -> dict:
    """Run thunderstorm prediction on a single combined atmospheric observation dict."""
    if not MODEL_PATH.exists():
        train_thunderstorm_models()

    pipeline = joblib.load(MODEL_PATH)
    metrics = load_thunderstorm_metrics() or {}
    best_name = metrics.get("best_model", "Random Forest")

    row_df = pd.DataFrame([obs])
    feat_df = extract_features(row_df)
    X = feat_df[THUNDERSTORM_FEATURES]

    prob = float(pipeline.predict_proba(X)[0, 1]) * 100.0
    prob = round(max(0.0, min(100.0, prob)), 1)
    status, risk, advisory = _classify_thunderstorm_prob(prob)

    return {
        "probability": prob,
        "status": status,
        "risk_level": risk,
        "advisory": advisory,
        "forecast_window": forecast_window,
        "model_used": best_name,
        "model_note": "Estimate generated by ML model trained on sample historical dataset.",
    }


if __name__ == "__main__":
    res = train_thunderstorm_models()
    print(f"Best Thunderstorm Model: {res['best_model']}")
    for name, m in res["models"].items():
        print(f"  {name:22s} | Acc: {m['accuracy']:.3f} | Prec: {m['precision']:.3f} | Rec: {m['recall']:.3f} | F1: {m['f1_score']:.3f} | AUC: {m['roc_auc']:.3f}")

