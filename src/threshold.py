import json
from pathlib import Path
import numpy as np


def calibration_threshold(calibration_errors, percentile=99.5):
    value = float(np.percentile(calibration_errors, percentile))
    return value


def save_threshold(path: str | Path, threshold: float, method: str, percentile: float):
    payload = {
        "threshold": threshold,
        "method": method,
        "percentile": percentile,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
