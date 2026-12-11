import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def evaluate_binary(labels, predictions, scores):
    cm = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fraud_count = int(np.asarray(labels).sum())
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    pr_auc = average_precision_score(labels, scores)
    precision_curve, recall_curve, thresholds = precision_recall_curve(labels, scores)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "average_precision_pr_auc": float(pr_auc),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "known_fraud_cases": fraud_count,
        "known_fraud_cases_detected": int(tp),
        "missed_fraud_cases": int(fn),
        "total_flagged_transactions": int(np.asarray(predictions).sum()),
        "percentage_flagged": float(100 * np.asarray(predictions).mean()),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "confusion_matrix": cm.tolist(),
        "pr_curve_precision": precision_curve.tolist(),
        "pr_curve_recall": recall_curve.tolist(),
        "pr_curve_thresholds": thresholds.tolist(),
    }


def save_evaluation(payload: dict, json_path: str | Path, csv_path: str | Path):
    import pandas as pd
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    flat = {k: v for k, v in payload.items() if not isinstance(v, (list, dict))}
    pd.DataFrame([flat]).to_csv(csv_path, index=False)
