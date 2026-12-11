import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import torch

from src.data_preprocessing import load_dataset, split_label_blind, fit_scaler, scale_features
from src.autoencoder import train_autoencoder, reconstruction_errors, save_model
from src.threshold import calibration_threshold, save_threshold
from src.compare_models import fit_compare_models, compare_scores
from src.evaluate import evaluate_binary, save_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\Users\mugilan\Downloads\archive\creditcard.csv")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    for directory in ["data/raw", "data/processed", "models", "reports"]:
        (project / directory).mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.data, project / "data" / "raw" / "creditcard.csv")

    frame = load_dataset(args.data)
    x_train, y_train, x_cal, y_cal, x_test, y_test = split_label_blind(frame)
    features = [f"V{i}" for i in range(1,29)] + ["Time", "Amount"]
    scaler = fit_scaler(x_train, features, project/"models"/"scaler.pkl")
    train_s = scale_features(x_train, features, scaler)
    cal_s = scale_features(x_cal, features, scaler)
    test_s = scale_features(x_test, features, scaler)
    train_s.to_parquet(project/"data"/"processed"/"train.parquet")
    cal_s.to_parquet(project/"data"/"processed"/"calibration.parquet")
    test_s.to_parquet(project/"data"/"processed"/"test.parquet")

    model, history, device = train_autoencoder(train_s, epochs=args.epochs)
    save_model(model, project/"models"/"autoencoder.pth")
    cal_errors, _, _ = reconstruction_errors(model, cal_s, device)
    test_errors, _, _ = reconstruction_errors(model, test_s, device)
    threshold = calibration_threshold(cal_errors, 99.5)
    save_threshold(project/"models"/"threshold.json", threshold, "calibration percentile without labels", 99.5)
    predictions = (test_errors >= threshold).astype(int)
    ae = evaluate_binary(y_test.values, predictions, test_errors)
    ae.update({"threshold": threshold, "method":"PyTorch Autoencoder", "device":str(device),
               "epochs":args.epochs, "training_rows":len(train_s), "calibration_rows":len(cal_s),
               "test_rows":len(test_s), "calibration_percentile":99.5})
    save_evaluation(ae, project/"reports"/"evaluation_report.json", project/"reports"/"evaluation_report.csv")

    baseline_train = train_s.sample(n=min(40000,len(train_s)), random_state=42)
    iso, svm = fit_compare_models(baseline_train)
    iso_scores, iso_predictions, svm_scores, svm_predictions = compare_scores((iso,svm), test_s)
    iso_report = evaluate_binary(y_test.values, iso_predictions, iso_scores)
    iso_report["method"] = "Isolation Forest"
    svm_report = evaluate_binary(y_test.values, svm_predictions, svm_scores)
    svm_report["method"] = "One-Class SVM"
    comparison = [{"name":"Autoencoder",**ae},{"name":"Isolation Forest",**iso_report},{"name":"One-Class SVM",**svm_report}]
    (project/"reports"/"model_comparison.json").write_text(json.dumps(comparison,indent=2),encoding="utf-8")
    pd.DataFrame(comparison).to_csv(project/"reports"/"model_comparison.csv",index=False)

    threshold_rows = []
    for percentile in [99.0,99.5,99.9]:
        candidate = calibration_threshold(cal_errors, percentile)
        candidate_predictions = (test_errors >= candidate).astype(int)
        result = evaluate_binary(y_test.values,candidate_predictions,test_errors)
        threshold_rows.append({"percentile":percentile,"threshold":candidate,"precision":result["precision"],
                               "recall":result["recall"],"f1":result["f1"],
                               "total_flagged_transactions":result["total_flagged_transactions"]})
    (project/"reports"/"threshold_comparison.json").write_text(json.dumps(threshold_rows,indent=2),encoding="utf-8")
    pd.DataFrame(threshold_rows).to_csv(project/"reports"/"threshold_comparison.csv",index=False)
    pd.DataFrame(history).to_csv(project/"reports"/"training_history.csv",index=False)
    pd.DataFrame({"index":x_test.index,"reconstruction_error":test_errors,
                  "actual":y_test.values,"predicted":predictions}).to_csv(project/"reports"/"test_predictions.csv",index=False)
    print(json.dumps({"autoencoder":ae,"isolation_forest":iso_report,"one_class_svm":svm_report,
                      "threshold_comparison":threshold_rows},indent=2))


if __name__ == "__main__":
    main()
