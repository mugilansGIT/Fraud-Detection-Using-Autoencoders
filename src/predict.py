import json
from pathlib import Path
from typing import Callable, IO
import numpy as np
import pandas as pd
import torch
import joblib
from src.autoencoder import Autoencoder


def load_artifacts(project_dir: str | Path):
    project_dir = Path(project_dir)
    feature_columns = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    scaler = joblib.load(project_dir / "models" / "scaler.pkl")
    payload = json.loads((project_dir / "models" / "threshold.json").read_text())
    model = Autoencoder(len(feature_columns))
    model.load_state_dict(torch.load(project_dir / "models" / "autoencoder.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model, scaler, feature_columns, float(payload["threshold"])


def predict_frame(frame: pd.DataFrame, model, scaler, feature_columns, threshold):
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate columns are not allowed")
    missing = [c for c in feature_columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    numeric = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Feature columns contain missing or non-numeric values")
    if not np.isfinite(numeric.values).all():
        raise ValueError("Feature columns contain infinite values")
    scaled = scaler.transform(numeric)
    tensor = torch.tensor(scaled.astype(np.float32), dtype=torch.float32)
    with torch.no_grad():
        reconstructed = model(tensor).numpy()
    errors = np.square(scaled - reconstructed)
    scores = errors.mean(axis=1)
    predictions = (scores >= threshold).astype(int)
    top_features = [
        [feature_columns[i] for i in np.argsort(row)[::-1][:5]]
        for row in errors
    ]
    top_values = [
        [float(row[i]) for i in np.argsort(row)[::-1][:5]]
        for row in errors
    ]
    return scores, predictions, errors, top_features, top_values


def predict_csv_in_chunks(
    csv_file: IO[bytes] | IO[str],
    model,
    scaler,
    feature_columns: list[str],
    threshold: float,
    max_rows: int = 300_000,
    chunk_size: int = 10_000,
    on_progress: Callable[[int], None] | None = None,
) -> pd.DataFrame:
    if max_rows < 1 or chunk_size < 1:
        raise ValueError("max_rows and chunk_size must be positive")

    result_chunks = []
    rows_processed = 0
    try:
        chunks = pd.read_csv(csv_file, chunksize=chunk_size)
        for frame in chunks:
            next_total = rows_processed + len(frame)
            if next_total > max_rows:
                raise ValueError(f"Upload exceeds the {max_rows:,}-row limit")

            scores, predictions, _, top_features, top_values = predict_frame(
                frame, model, scaler, feature_columns, threshold
            )
            result_chunks.append(pd.DataFrame({
                "Transaction ID": np.arange(rows_processed + 1, next_total + 1),
                "Reconstruction error": scores,
                "Threshold": threshold,
                "Prediction": predictions,
                "Status": np.where(predictions == 1, "Flagged", "Normal"),
                "Top contributing features": [
                    "; ".join(
                        f"{name}: {value:.4g}"
                        for name, value in zip(names, values)
                    )
                    for names, values in zip(top_features, top_values)
                ],
            }))
            rows_processed = next_total
            if on_progress is not None:
                on_progress(rows_processed)
    except pd.errors.EmptyDataError as error:
        raise ValueError("The uploaded CSV is empty") from error

    if rows_processed == 0:
        raise ValueError("The uploaded CSV contains no transaction rows")
    return pd.concat(result_chunks, ignore_index=True)
