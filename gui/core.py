"""Read-only project data for the Tkinter HAR desktop app.

Only validation metrics are displayed in model comparisons. Official test-set
files must not influence architecture selection.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from training.data import CONFIG, ROOT, load_split

LABELS = tuple(CONFIG["labels"])
CHANNELS = tuple(CONFIG["channels"])
MODEL_ORDER = ("cnn", "lstm", "cnn_lstm", "improved")
MODEL_META = {
    "cnn": ("CNN Baseline", "Temporal convolutions"),
    "lstm": ("LSTM Baseline", "Stacked recurrent layers"),
    "cnn_lstm": ("CNN-LSTM", "Convolutional + recurrent"),
    "improved": ("Improved CNN-BiLSTM", "Bidirectional hybrid"),
}
DOCUMENTED_TOTAL = 10_299
DOCUMENTED_TEST_COUNT = 2_947


def read_json(path: Path) -> dict:
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def validation_metrics() -> dict[str, dict]:
    results = {}
    for model_id in MODEL_ORDER:
        data = read_json(ROOT / "results" / model_id / "metrics_val.json")
        if data.get("split") != "val" or not all(
            name in data for name in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "confusion_matrix")
        ):
            continue
        try:
            arr = np.asarray(data["confusion_matrix"], dtype=int)
            scores = [float(data[key]) for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro")]
            if arr.shape != (6, 6) or not all(np.isfinite(scores)) or not all(0 <= n <= 1 for n in scores):
                continue
        except (ValueError, TypeError):
            continue
        results[model_id] = data
    return results


def model_parameters(model_id: str) -> int | None:
    obj = read_json(ROOT / "results" / model_id / "config.json")
    for key in ("total_params", "trainable_parameters"):
        try:
            if key in obj:
                return int(obj[key])
        except (TypeError, ValueError):
            pass
    return None


def model_history(model_id: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(ROOT / "results" / model_id / "history.csv")
        if {"loss", "val_loss", "accuracy", "val_accuracy"}.issubset(df.columns) and len(df):
            return df
    except (OSError, ValueError, pd.errors.EmptyDataError):
        pass
    return None


@lru_cache(maxsize=2)
def dataset(split: str):
    if split not in ("train", "val"):
        raise ValueError("Only training and validation are used by the desktop UI")
    return load_split(split)


def class_counts(labels: np.ndarray) -> np.ndarray:
    return np.bincount(labels.astype(int), minlength=6)


def format_pct(num: float) -> str:
    return f"{100 * float(num):.2f}%"
