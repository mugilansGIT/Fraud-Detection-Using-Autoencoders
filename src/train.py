import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.data_preprocessing import load_dataset, split_label_blind, fit_scaler, scale_features
from src.autoencoder import train_autoencoder, reconstruction_errors, save_model
from src.threshold import calibration_threshold, save_threshold
from src.compare_models import fit_compare_models, compare_scores
from src.evaluate import evaluate_binary, save_evaluation


def make_eda(frame, figures):
    sns.set_theme(style="whitegrid")
    counts = frame["Class"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Normal", "Fraud"], [counts.get(0, 0), counts.get(1, 0)], color=["#4F78A8", "#E45756"])
    ax.set_title("Transaction Class Distribution")
    ax.set_yscale("log")
    ax.set_ylabel("Count (log scale)")
    fig.tight_layout()
    fig.savefig(figures / "class_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(frame["Amount"], bins=100, color="#3B82F6")
    ax.set_yscale("log")
    ax.set_title("Transaction Amount Distribution")
    fig.tight_layout()
    fig.savefig(figures / "amount_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    normal_amount = frame.loc[frame["Class"] == 0, "Amount"]
    fraud_amount = frame.loc[frame["Class"] == 1, "Amount"]
    ax.boxplot([normal_amount, fraud_amount], tick_labels=["Normal", "Fraud"], showfliers=False)
    ax.set_title("Transaction Amount by Class")
    fig.tight_layout()
    fig.savefig(figures / "amount_by_class.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 10))
    cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time", "Class"]
    correlation = frame[cols].corr()
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(cols)), cols, rotation=90)
    ax.set_yticks(range(len(cols)), cols)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(figures / "correlation_heatmap.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(7, 4, figsize=(16, 16))
    distribution_sample = frame.sample(n=min(30000, len(frame)), random_state=42)
    for i, col in enumerate([f"V{i}" for i in range(1, 29)]):
        ax = axes.flat[i]
        normal = distribution_sample.loc[distribution_sample["Class"] == 0, col]
        fraud = distribution_sample.loc[distribution_sample["Class"] == 1, col]
        ax.hist(normal, bins=35, alpha=0.55, density=True, color="#4F78A8")
        ax.hist(fraud, bins=35, alpha=0.55, density=True, color="#E45756")
        ax.set_title(col)
    fig.tight_layout()
    fig.savefig(figures / "feature_distributions.png", dpi=160)
    plt.close(fig)


def make_plots(project, history, cal_errors, test_errors, test_labels, ae_result, comparisons, thresholds):
    figures = project / "reports" / "figures"
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([x["epoch"] for x in history], [x["train_mse"] for x in history], marker="o")
    ax.set_title("Autoencoder Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    fig.tight_layout()
    fig.savefig(figures / "training_loss.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(test_errors[test_labels == 0], bins=100, alpha=0.65, label="Normal", density=True)
    ax.hist(test_errors[test_labels == 1], bins=100, alpha=0.65, label="Fraud", density=True)
    ax.axvline(ae_result["threshold"], color="red", linestyle="--", label="Selected threshold")
    ax.set_title("Reconstruction Error Distribution")
    ax.set_xlabel("Mean squared reconstruction error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "reconstruction_error_distribution.png", dpi=160)
    plt.close(fig)

    cm = np.array(ae_result["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"], ax=ax)
    ax.set_title("Autoencoder Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ae_result["pr_curve_recall"], ae_result["pr_curve_precision"], lw=2)
    ax.set_title("Autoencoder Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    fig.tight_layout()
    fig.savefig(figures / "precision_recall_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    names = [row["name"] for row in comparisons]
    f1 = [row["f1"] for row in comparisons]
    bars = ax.bar(names, f1, color=["#2563EB", "#10B981", "#F59E0B"])
    ax.set_title("Model Comparison: F1-Score")
    ax.set_ylabel("F1-score")
    ax.bar_label(bars, fmt="%.4f")
    fig.tight_layout()
    fig.savefig(figures / "model_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [f"{row['percentile']}th percentile" for row in thresholds]
    ax.plot([row["threshold"] for row in thresholds], [row["f1"] for row in thresholds], marker="o")
    ax.set_title("Threshold Comparison")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1-score")
    ax.grid(True, alpha=0.3)
    for x, y, label in zip([row["threshold"] for row in thresholds], [row["f1"] for row in thresholds], labels):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5))
    fig.tight_layout()
    fig.savefig(figures / "threshold_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\Users\mugilan\Downloads\archive\creditcard.csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--calibration-percentile", type=float, default=99.5)
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]
    for directory in ["data/raw", "data/processed", "models", "reports/figures", "notebooks", "tests"]:
        (project / directory).mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.data, project / "data" / "raw" / "creditcard.csv")

    frame = load_dataset(args.data)
    print("Dataset loaded", flush=True)
    make_eda(frame, project / "reports" / "figures")
    print("EDA complete", flush=True)
    x_train, y_train, x_cal, y_cal, x_test, y_test = split_label_blind(frame)
    print("Splits complete", flush=True)

    feature_columns = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    scaler = fit_scaler(x_train, feature_columns, project / "models" / "scaler.pkl")
    x_train_s = scale_features(x_train, feature_columns, scaler)
    x_cal_s = scale_features(x_cal, feature_columns, scaler)
    x_test_s = scale_features(x_test, feature_columns, scaler)
    x_train_s.to_parquet(project / "data" / "processed" / "train.parquet")
    x_cal_s.to_parquet(project / "data" / "processed" / "calibration.parquet")
    x_test_s.to_parquet(project / "data" / "processed" / "test.parquet")

    print("Training started", flush=True)
    model, history, device = train_autoencoder(x_train_s, epochs=args.epochs)
    print("Training complete", flush=True)
    save_model(model, project / "models" / "autoencoder.pth")
    print("Model saved", flush=True)
    cal_errors, _, _ = reconstruction_errors(model, x_cal_s, device)
    print("Calibration errors complete", flush=True)
    test_errors, _, _ = reconstruction_errors(model, x_test_s, device)

    threshold = calibration_threshold(cal_errors, args.calibration_percentile)
    threshold_payload = save_threshold(
        project / "models" / "threshold.json",
        threshold,
        "calibration percentile without labels",
        args.calibration_percentile,
    )
    ae_predictions = (test_errors >= threshold).astype(int)
    ae_result = evaluate_binary(y_test.values, ae_predictions, test_errors)
    ae_result["threshold"] = threshold
    ae_result["method"] = "PyTorch Autoencoder"
    ae_result["device"] = str(device)
    ae_result["epochs"] = args.epochs
    ae_result["training_rows"] = len(x_train_s)
    ae_result["calibration_rows"] = len(x_cal_s)
    ae_result["test_rows"] = len(x_test_s)
    ae_result["calibration_percentile"] = args.calibration_percentile
    save_evaluation(ae_result, project / "reports" / "evaluation_report.json", project / "reports" / "evaluation_report.csv")

    baseline_train = x_train_s.sample(n=min(40000, len(x_train_s)), random_state=42)
    models = fit_compare_models(baseline_train)
    iso_scores, iso_predictions, svm_scores, svm_predictions = compare_scores(models, x_test_s)
    iso_result = evaluate_binary(y_test.values, iso_predictions, iso_scores)
    iso_result["method"] = "Isolation Forest"
    svm_result = evaluate_binary(y_test.values, svm_predictions, svm_scores)
    svm_result["method"] = "One-Class SVM"
    comparison = [
        {"name": "Autoencoder", **ae_result},
        {"name": "Isolation Forest", **iso_result},
        {"name": "One-Class SVM", **svm_result},
    ]
    (project / "reports" / "model_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    pd.DataFrame(comparison).to_csv(project / "reports" / "model_comparison.csv", index=False)

    threshold_rows = []
    for percentile in [99.0, 99.5, 99.9]:
        candidate = calibration_threshold(cal_errors, percentile)
        candidate_predictions = (test_errors >= candidate).astype(int)
        candidate_result = evaluate_binary(y_test.values, candidate_predictions, test_errors)
        threshold_rows.append({
            "percentile": percentile,
            "threshold": candidate,
            "precision": candidate_result["precision"],
            "recall": candidate_result["recall"],
            "f1": candidate_result["f1"],
            "total_flagged_transactions": candidate_result["total_flagged_transactions"],
        })
    (project / "reports" / "threshold_comparison.json").write_text(json.dumps(threshold_rows, indent=2), encoding="utf-8")
    pd.DataFrame(threshold_rows).to_csv(project / "reports" / "threshold_comparison.csv", index=False)

    pd.DataFrame(history).to_csv(project / "reports" / "training_history.csv", index=False)
    pd.DataFrame({"index": x_test.index, "reconstruction_error": test_errors, "actual": y_test.values, "predicted": ae_predictions}).to_csv(
        project / "reports" / "test_predictions.csv", index=False
    )
    make_plots(project, history, cal_errors, test_errors, y_test.values, ae_result, comparison, threshold_rows)
    print(json.dumps({"autoencoder": ae_result, "isolation_forest": iso_result, "one_class_svm": svm_result, "threshold_comparison": threshold_rows}, indent=2))


if __name__ == "__main__":
    main()
