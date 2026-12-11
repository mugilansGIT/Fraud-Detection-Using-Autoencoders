import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.autoencoder import Autoencoder
from src.compare_models import fit_compare_models, compare_scores
from src.evaluate import evaluate_binary


PROJECT = Path(__file__).resolve().parents[1]


def calibration_threshold(scores):
    return float(np.percentile(scores, 99.5))


def main():
    train = pd.read_parquet(PROJECT / "data" / "processed" / "train.parquet")
    cal = pd.read_parquet(PROJECT / "data" / "processed" / "calibration.parquet")
    test = pd.read_parquet(PROJECT / "data" / "processed" / "test.parquet")

    raw = pd.read_csv(PROJECT / "data" / "raw" / "creditcard.csv")
    test_index = pd.read_csv(PROJECT / "reports" / "test_predictions.csv")["index"].values
    test_labels = raw.iloc[test_index]["Class"].values

    feature_count = cal.shape[1]
    autoencoder = Autoencoder(feature_count)
    autoencoder.load_state_dict(torch.load(
        PROJECT / "models" / "autoencoder.pth",
        map_location="cpu",
        weights_only=True,
    ))
    autoencoder.eval()
    with torch.no_grad():
        cal_tensor = torch.tensor(cal.values.astype(np.float32))
        test_tensor = torch.tensor(test.values.astype(np.float32))
        cal_auto_errors = np.square(cal.values.astype(np.float32) - autoencoder(cal_tensor).numpy()).mean(axis=1)
        test_auto_errors = np.square(test.values.astype(np.float32) - autoencoder(test_tensor).numpy()).mean(axis=1)

    baseline_train = train.sample(n=min(40000, len(train)), random_state=42)
    iso, svm = fit_compare_models(baseline_train)
    cal_iso = -iso.score_samples(cal)
    cal_svm = -svm.score_samples(cal)
    test_iso = -iso.score_samples(test)
    test_svm = -svm.score_samples(test)

    model_scores = [
        ("Autoencoder", cal_auto_errors, test_auto_errors),
        ("Isolation Forest", cal_iso, test_iso),
        ("One-Class SVM", cal_svm, test_svm),
    ]
    rows = []
    for name, cal_scores, test_scores in model_scores:
        threshold = calibration_threshold(cal_scores)
        predictions = (test_scores >= threshold).astype(int)
        metrics = evaluate_binary(test_labels, predictions, test_scores)
        rows.append({
            "name": name,
            "alert_budget_percent": 0.5,
            "threshold_basis": "99.5th percentile of unlabeled calibration scores",
            "threshold": threshold,
            **metrics,
        })

    output = PROJECT / "reports" / "matched_budget_comparison.json"
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(PROJECT / "reports" / "matched_budget_comparison.csv", index=False)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
