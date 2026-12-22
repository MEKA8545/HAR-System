"""Reusable inference interface for saved HAR models.

Inputs are PREPROCESSED windows in the common training format: (N,128,9)
float32, same channel order and train-fitted Z-score normalization.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from training.data import CONFIG, INPUT_SHAPE, NUM_CLASSES, ROOT

MODEL_IDS = ("cnn", "lstm", "cnn_lstm", "improved")
LABELS = tuple(CONFIG["labels"])


def available_models(model_dir: Path | None = None) -> dict[str, Path]:
    directory = Path(model_dir) if model_dir is not None else ROOT / "saved_models"
    return {
        model_id: directory / f"{model_id}.keras"
        for model_id in MODEL_IDS
        if (directory / f"{model_id}.keras").is_file()
    }


def validate_windows(windows: np.ndarray) -> np.ndarray:
    arr = np.asarray(windows)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 3 or tuple(arr.shape[1:]) != INPUT_SHAPE:
        raise ValueError(f"Expected one window {INPUT_SHAPE} or batch (N,{INPUT_SHAPE[0]},{INPUT_SHAPE[1]}), got {arr.shape}")
    if arr.shape[0] == 0 or not np.issubdtype(arr.dtype, np.number):
        raise ValueError("Expected non-empty numeric sensor array")
    arr = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("Sensor input contains NaN or infinity")
    return arr


@lru_cache(maxsize=8)
def _load_cached(path: str):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


def predict(model_id: str, windows: np.ndarray, model_dir: Path | None = None) -> dict:
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unknown model ID: {model_id}")
    paths = available_models(model_dir)
    if model_id not in paths:
        raise FileNotFoundError(f"Trained checkpoint not found: {model_id}.keras")
    batch = validate_windows(windows)
    probabilities = np.asarray(_load_cached(str(paths[model_id].resolve())).predict(batch, verbose=0))
    if probabilities.shape != (len(batch), NUM_CLASSES):
        raise ValueError(f"Model returned unexpected shape {probabilities.shape}")
    if not np.isfinite(probabilities).all() or np.any(probabilities < -1e-6) or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Model returned invalid probability vectors")
    indices = probabilities.argmax(axis=1)
    return {
        "probabilities": probabilities,
        "class_ids": indices,
        "labels": [LABELS[int(i)] for i in indices],
        "confidence": probabilities.max(axis=1),
    }
