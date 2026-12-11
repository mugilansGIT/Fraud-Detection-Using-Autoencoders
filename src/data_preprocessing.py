from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "Class"


def load_dataset(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = [TARGET, "Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame[required].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if not set(frame[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 and 1")
    return frame


def split_label_blind(frame: pd.DataFrame, seed: int = 42):
    features = frame.drop(columns=[TARGET])
    labels = frame[TARGET].astype(int)
    x_train, x_remainder, y_train, y_remainder = train_test_split(
        features, labels, test_size=0.40, random_state=seed, shuffle=True
    )
    x_cal, x_test, y_cal, y_test = train_test_split(
        x_remainder, y_remainder, test_size=0.50, random_state=seed, shuffle=True
    )
    return x_train, y_train, x_cal, y_cal, x_test, y_test


def fit_scaler(x_train: pd.DataFrame, feature_columns: list[str], output_path: str | Path):
    scaler = StandardScaler()
    scaler.fit(x_train[feature_columns])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, output_path)
    return scaler


def scale_features(frame: pd.DataFrame, feature_columns: list[str], scaler):
    scaled = scaler.transform(frame[feature_columns])
    return pd.DataFrame(scaled, index=frame.index, columns=feature_columns)
