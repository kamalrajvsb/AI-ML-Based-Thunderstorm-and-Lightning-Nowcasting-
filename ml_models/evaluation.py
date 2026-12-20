"""
ml_models/evaluation.py
Module 5 Helper – Model Evaluation Metrics & Visual Charts.

Computes:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix (TN, FP, FN, TP)

Also saves clean Matplotlib dark-purple charts for project documentation & slides.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so Flask/CLI never need a GUI
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def compute_classification_metrics(y_true, y_pred, y_prob) -> dict:
    """Return a clean JSON-serializable dictionary of classification metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    try:
        auc = round(float(roc_auc_score(y_true, y_prob)), 4)
    except Exception:
        auc = 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": auc,
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def save_evaluation_plots(model_name: str, comparison: dict, best_model_key: str, output_dir: Path) -> None:
    """Save model comparison bar chart & confusion matrix PNG matching project theme."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bg = "#0B0B24"
    panel = "#151538"
    fg = "#FFFFFF"

    # 1. Model comparison chart
    labels = list(comparison.keys())
    accs = [comparison[k]["accuracy"] for k in labels]
    f1s = [comparison[k]["f1_score"] for k in labels]
    recs = [comparison[k]["recall"] for k in labels]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=bg)
    ax.set_facecolor(panel)
    ax.bar(x - width, accs, width, label="Accuracy", color="#20BFFF")
    ax.bar(x, recs, width, label="Recall", color="#A855F7")
    ax.bar(x + width, f1s, width, label="F1-Score", color="#22C55E")

    ax.set_title(f"{model_name} – Model Comparison (Chronological Test Split)", color=fg, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=fg)
    ax.set_ylim(0, 1.05)
    ax.tick_params(colors=fg)
    ax.grid(axis="y", color="#2E2E68", linestyle="--", alpha=0.5)
    for spine in ax.spines.values():
        spine.set_color("#353573")
    ax.legend(facecolor=panel, edgecolor="#353573", labelcolor=fg)
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name.lower()}_comparison.png", dpi=130, facecolor=bg)
    plt.close(fig)

    # 2. Confusion matrix heatmap for best model
    best_cm = np.array(comparison[best_model_key]["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(4.8, 4.0), facecolor=bg)
    ax.set_facecolor(panel)
    ax.imshow(best_cm, cmap="Purples")
    ax.set_title(f"{model_name} Confusion Matrix\n({best_model_key})", color=fg, pad=10)
    ax.set_xlabel("Predicted Label", color=fg)
    ax.set_ylabel("Actual Label", color=fg)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No", "Yes"], color=fg)
    ax.set_yticklabels(["No", "Yes"], color=fg)

    thresh = best_cm.max() / 2.0 if best_cm.max() > 0 else 1.0
    for i in range(2):
        for j in range(2):
            val = best_cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center",
                    color="#0B0B24" if val > thresh else fg, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name.lower()}_confusion_matrix.png", dpi=130, facecolor=bg)
    plt.close(fig)

