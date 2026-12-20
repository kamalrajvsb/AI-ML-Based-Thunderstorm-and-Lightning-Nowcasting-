"""
ml_models/lightning_model.py
Modules 5 & 7 – Separate Lightning Risk Prediction Model.

Algorithms compared:
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier

Uses chronological 80/20 split and sklearn Pipelines to avoid data leakage.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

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
from ml_models.feature_extraction import LIGHTNING_FEATURES, extract_features
from ml_models.preprocessing import load_and_integrate_datasets

MODEL_PATH = Config.SAVED_MODELS_DIR / "lightning_best_model.joblib"
METRICS_PATH = Config.SAVED_MODELS_DIR / "lightning_metrics.json"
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


def train_lightning_models(force_regen_data: bool = False) -> dict:
    """Train, compare, evaluate, and save the best Lightning risk model."""
    integrated_df, prep_report = load_and_integrate_datasets(force_regenerate=force_regen_data)
    feat_df = extract_features(integrated_df)

    # Chronological 80/20 split (prevents temporal data leakage)
    split_idx = int(len(feat_df) * 0.8)
    train_df = feat_df.iloc[:split_idx]
    test_df = feat_df.iloc[split_idx:]

    X_train = train_df[LIGHTNING_FEATURES]
    y_train = train_df["lightning_occurred"].astype(int)
    X_test = test_df[LIGHTNING_FEATURES]
    y_test = test_df["lightning_occurred"].astype(int)

    candidates = _build_candidate_models()
    comparison = {}
    trained_pipelines = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        comparison[name] = compute_classification_metrics(y_test, y_pred, y_prob)
        trained_pipelines[name] = pipe

    best_name = max(comparison.keys(), key=lambda k: (comparison[k]["f1_score"], comparison[k]["roc_auc"]))
    best_pipe = trained_pipelines[best_name]

    Config.SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)

    save_evaluation_plots("Lightning", comparison, best_name, CHARTS_DIR)

    feature_importance = []
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        pairs = sorted(zip(LIGHTNING_FEATURES, clf.feature_importances_), key=lambda x: x[1], reverse=True)
        feature_importance = [{"feature": f, "importance": round(float(v), 4)} for f, v in pairs[:10]]
    elif hasattr(clf, "coef_"):
        pairs = sorted(zip(LIGHTNING_FEATURES, abs(clf.coef_[0])), key=lambda x: x[1], reverse=True)
        feature_importance = [{"feature": f, "importance": round(float(v), 4)} for f, v in pairs[:10]]

    summary = {
        "target": "lightning_occurred",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset_note": "Trained on clearly labelled synthetic historical multi-source sample dataset.",
        "split_strategy": "Chronological 80% Train / 20% Test (no shuffling)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "best_model": best_name,
        "models": comparison,
        "feature_importance": feature_importance,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_lightning_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def _classify_lightning_prob(prob_pct: float) -> tuple[str, str, str]:
    """Map lightning risk score (0–100%) to (status, risk_level, safety_guidance)."""
    if prob_pct >= 65:
        return (
            "Severe Lightning Risk",
            "High",
            "Move indoors immediately. Stay away from tall trees, metal poles, water bodies, and wired electronics.",
        )
    if prob_pct >= 35:
        return (
            "Elevated Risk",
            "Medium",
            "Lightning activity possible nearby. Follow the 30/30 rule: seek shelter if thunder follows lightning within 30 seconds.",
        )
    return (
        "Low Risk",
        "Low",
        "Minimal lightning threat currently predicted. Continue routine weather monitoring.",
    )


def predict_lightning(obs: dict, forecast_window: str = "0–2 Hours") -> dict:
    """Run lightning-risk prediction on a single combined atmospheric observation dict."""
    if not MODEL_PATH.exists():
        train_lightning_models()

    pipeline = joblib.load(MODEL_PATH)
    metrics = load_lightning_metrics() or {}
    best_name = metrics.get("best_model", "Random Forest")

    row_df = pd.DataFrame([obs])
    feat_df = extract_features(row_df)
    X = feat_df[LIGHTNING_FEATURES]

    prob = float(pipeline.predict_proba(X)[0, 1]) * 100.0
    prob = round(max(0.0, min(100.0, prob)), 1)
    status, risk, advisory = _classify_lightning_prob(prob)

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
    res = train_lightning_models()
    print(f"Best Lightning Model: {res['best_model']}")
    for name, m in res["models"].items():
        print(f"  {name:22s} | Acc: {m['accuracy']:.3f} | Prec: {m['precision']:.3f} | Rec: {m['recall']:.3f} | F1: {m['f1_score']:.3f} | AUC: {m['roc_auc']:.3f}")

