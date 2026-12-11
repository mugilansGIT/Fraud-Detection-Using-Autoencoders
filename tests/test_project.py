import json
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
import pytest
from streamlit.testing.v1 import AppTest

from src.data_preprocessing import load_dataset, split_label_blind
from src.autoencoder import Autoencoder, reconstruction_errors
from src.predict import load_artifacts, predict_csv_in_chunks, predict_frame

PROJECT = Path(__file__).resolve().parents[1]


def test_dataset_schema():
    frame = load_dataset(PROJECT / "data" / "raw" / "creditcard.csv")
    assert frame.shape[1] == 31
    assert set(frame["Class"].unique()) == {0, 1}
    assert frame.isna().sum().sum() == 0


def test_label_blind_splits_have_no_overlap():
    frame = load_dataset(PROJECT / "data" / "raw" / "creditcard.csv")
    x_train, y_train, x_cal, y_cal, x_test, y_test = split_label_blind(frame)
    assert len(set(x_train.index) & set(x_cal.index)) == 0
    assert len(set(x_train.index) & set(x_test.index)) == 0
    assert len(set(x_cal.index) & set(x_test.index)) == 0
    assert "Class" not in x_train.columns


def test_saved_artifacts_and_predictions():
    model, scaler, feature_columns, threshold = load_artifacts(PROJECT)
    frame = pd.read_csv(PROJECT / "data" / "raw" / "creditcard.csv").head(20)
    scores, predictions, errors, top_features, top_values = predict_frame(
        frame, model, scaler, feature_columns, threshold
    )
    assert len(scores) == 20
    assert errors.shape == (20, len(feature_columns))
    assert set(predictions).issubset({0, 1})
    assert np.isfinite(scores).all()


def test_chunked_csv_predictions_and_row_limit():
    model, scaler, feature_columns, threshold = load_artifacts(PROJECT)
    sample = pd.read_csv(PROJECT / "data" / "raw" / "creditcard.csv").head(7)
    sample = sample[feature_columns]
    csv_text = sample.to_csv(index=False)

    results = predict_csv_in_chunks(
        StringIO(csv_text),
        model,
        scaler,
        feature_columns,
        threshold,
        max_rows=7,
        chunk_size=3,
    )
    assert len(results) == 7
    assert results["Transaction ID"].tolist() == list(range(1, 8))
    assert results["Top contributing features"].str.len().gt(0).all()

    with pytest.raises(ValueError, match="6-row limit"):
        predict_csv_in_chunks(
            StringIO(csv_text),
            model,
            scaler,
            feature_columns,
            threshold,
            max_rows=6,
            chunk_size=3,
        )


def test_evaluation_artifacts():
    report = json.loads((PROJECT / "reports" / "evaluation_report.json").read_text())
    assert report["known_fraud_cases"] >= 0
    assert report["true_positives"] + report["false_negatives"] == report["known_fraud_cases"]
    assert report["total_flagged_transactions"] == report["true_positives"] + report["false_positives"]


def test_dashboard_renders_without_exceptions():
    app = AppTest.from_file(str(PROJECT / "app" / "dashboard.py")).run(timeout=60)
    assert not app.exception
    assert any(element.value == "Fraud operations" for element in app.title)
