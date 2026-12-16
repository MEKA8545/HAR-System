"""Shared loader and synthetic inputs; not the real preprocessing pipeline."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/project.json").read_text(encoding="utf-8"))
INPUT_SHAPE = tuple(CONFIG["input_shape"])
NUM_CLASSES = CONFIG["num_classes"]

def validate_batch(x, y):
    if x.ndim != 3 or x.shape[1:] != INPUT_SHAPE or x.dtype != np.float32:
        raise ValueError(f"Expected float32 (N, {INPUT_SHAPE[0]}, {INPUT_SHAPE[1]}), got {x.shape}, {x.dtype}")
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Empty or non-finite input")
    if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= NUM_CLASSES)):
        raise ValueError("Labels must be aligned integer IDs 0..5")

def dummy_data(n=100, seed=42):
    """Shape testing only; random labels and signals are not meaningful."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, *INPUT_SHAPE)).astype(np.float32)
    y = rng.integers(0, NUM_CLASSES, size=n, dtype=np.int64)
    return x, y

def load_split(split, directory=ROOT / "data/processed"):
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    directory = Path(directory)
    x = np.load(directory / f"X_{split}.npy", allow_pickle=False)
    y = np.load(directory / f"y_{split}.npy", allow_pickle=False)
    validate_batch(x, y)
    return x, y
