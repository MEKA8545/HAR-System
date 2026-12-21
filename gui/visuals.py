"""Read-only presentation helpers for the HAR dashboard.

The dashboard deliberately reads VALIDATION artifacts only. Results saved on the
official test split are not used to rank or tune models in this interface.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from training.data import CONFIG, ROOT

MODEL_META = {
    "cnn": {
        "name": "CNN Baseline", "short": "CNN", "type": "Convolutional Neural Network",
        "summary": "Local temporal patterns learned with Conv1D layers.",
        "color": "#58a7ff",
    },
    "lstm": {
        "name": "LSTM Baseline", "short": "LSTM", "type": "Recurrent Neural Network",
        "summary": "Two stacked LSTM layers model motion patterns through time.",
        "color": "#4bc0ff",
    },
    "cnn_lstm": {
        "name": "CNN-LSTM Hybrid", "short": "CNN-LSTM", "type": "Hybrid Temporal Network",
        "summary": "Convolutional feature extraction followed by temporal LSTM modeling.",
        "color": "#18dbc9",
    },
    "improved": {
        "name": "Improved CNN-BiLSTM", "short": "CNN-BiLSTM", "type": "Bidirectional Hybrid",
        "summary": "Convolutions, normalization and bidirectional recurrent learning.",
        "color": "#b887ff",
    },
}
MODEL_ORDER = list(MODEL_META)
PALETTE = ["#18e7d8", "#7f8eff", "#b98cff", "#f4bd60", "#5ca9ff", "#ff7bc2"]
LABELS = list(CONFIG["labels"])
CHANNELS = list(CONFIG["channels"])


def read_json(path: Path) -> dict | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def validation_metrics() -> dict[str, dict]:
    """Reject stale test metrics and incomplete entries."""
    rows = {}
    for model_id in MODEL_ORDER:
        path = ROOT / "results" / model_id / "metrics_val.json"
        metric = read_json(path)
        if not metric or metric.get("split") != "val":
            continue
        required = ("accuracy", "f1_macro", "precision_macro", "recall_macro", "confusion_matrix")
        if not all(key in metric for key in required):
            continue
        try:
            nums = [float(metric[k]) for k in required[:4]]
            matrix = np.asarray(metric["confusion_matrix"], dtype=int)
            if matrix.shape != (6, 6) or not all(np.isfinite(nums)):
                continue
            if not all(0 <= n <= 1 for n in nums):
                continue
        except (TypeError, ValueError):
            continue
        rows[model_id] = metric
    return rows


def model_config(model_id: str) -> dict:
    return read_json(ROOT / "results" / model_id / "config.json") or {}


def model_history(model_id: str) -> pd.DataFrame | None:
    path = ROOT / "results" / model_id / "history.csv"
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None
    expected = {"loss", "val_loss", "accuracy", "val_accuracy"}
    return frame if expected.issubset(frame.columns) and len(frame) else None


def parameter_count(model_id: str) -> int | None:
    cfg = model_config(model_id)
    value = cfg.get("total_params", cfg.get("trainable_parameters"))
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _axis(fig_size=(9, 3.4)):
    fig, ax = plt.subplots(figsize=fig_size, facecolor="#101a31")
    ax.set_facecolor("#101a31")
    for side in ax.spines.values():
        side.set_color("#2c4267")
    ax.tick_params(colors="#9cb0d1", labelsize=9)
    ax.grid(alpha=.15, color="#9db4d1", linewidth=.8)
    ax.set_axisbelow(True)
    return fig, ax


def sensor_figure(window: np.ndarray, group: str):
    groups = {"Total acceleration": (0, 1, 2), "Body acceleration": (3, 4, 5), "Body gyroscope": (6, 7, 8)}
    if group not in groups:
        raise ValueError(f"Unknown channel group {group}")
    fig, ax = _axis((10, 3.35))
    t = np.arange(len(window)) / float(CONFIG["sampling_rate_hz"])
    for i, color in zip(groups[group], ("#19e2d0", "#9c83ff", "#f5bc61")):
        ax.plot(t, window[:, i], label=CHANNELS[i], color=color, linewidth=1.7, alpha=.95)
    ax.set_xlabel("Time (seconds)", color="#a9c0df", fontsize=10)
    ax.set_ylabel("Standardized signal (z-score)", color="#a9c0df", fontsize=10)
    legend = ax.legend(loc="upper right", ncol=3, fontsize=8, facecolor="#162541", edgecolor="#385074")
    for text in legend.get_texts():
        text.set_color("#e9f5ff")
    fig.tight_layout()
    return fig


def comparison_figure(metrics_by_model: dict[str, dict]):
    selected = [k for k in MODEL_ORDER if k in metrics_by_model]
    fig, ax = _axis((10, 3.65))
    if not selected:
        return fig
    ypos = np.arange(len(selected))
    height = .3
    accuracy = [100 * metrics_by_model[k]["accuracy"] for k in selected]
    f1 = [100 * metrics_by_model[k]["f1_macro"] for k in selected]
    ax.barh(ypos - height/2, accuracy, height, color="#18daca", label="Validation accuracy")
    ax.barh(ypos + height/2, f1, height, color="#a67afd", label="Validation macro F1")
    for i, (a, b) in enumerate(zip(accuracy, f1)):
        ax.text(min(a+0.3, 99.1), i-height/2, f"{a:.2f}%", va="center", color="#c2fff9", fontsize=8)
        ax.text(min(b+0.3, 99.1), i+height/2, f"{b:.2f}%", va="center", color="#dfceff", fontsize=8)
    ax.set_yticks(ypos, [MODEL_META[k]["short"] for k in selected], color="#dbe8f8")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    legend = ax.legend(loc="lower right", ncol=2, facecolor="#162541", edgecolor="#385074", fontsize=8)
    for t in legend.get_texts():
        t.set_color("#eaf1ff")
    fig.tight_layout()
    return fig


def distribution_figure(labels: np.ndarray):
    counts = np.bincount(labels.astype(int), minlength=len(LABELS))
    fig, ax = _axis((9, 3.55))
    y = np.arange(len(LABELS))
    ax.barh(y, counts, color=PALETTE, height=.57, alpha=.95)
    ax.set_yticks(y, LABELS, color="#e0ecfa")
    ax.invert_yaxis()
    for i, count in enumerate(counts):
        ax.text(count + max(counts)*.015, i, f"{int(count):,}", va="center", color="#d9e8fb", fontsize=9)
    ax.set_xlim(0, max(counts)*1.21 if len(counts) else 1)
    ax.set_xlabel("Number of windows", color="#acbeda", fontsize=9)
    fig.tight_layout()
    return fig


def confusion_figure(metrics: dict):
    matrix = np.asarray(metrics["confusion_matrix"], dtype=int)
    fig, ax = _axis((7, 5.2))
    image = ax.imshow(matrix, cmap="BuPu", interpolation="nearest")
    ax.set_xticks(np.arange(len(LABELS)), LABELS, rotation=40, ha="right", color="#d9e5f6", fontsize=8)
    ax.set_yticks(np.arange(len(LABELS)), LABELS, color="#d9e5f6", fontsize=8)
    ax.set_xlabel("Predicted activity", color="#afc1dd")
    ax.set_ylabel("True activity", color="#afc1dd")
    threshold = matrix.max()/2 if matrix.size else 0
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(matrix[i,j]), ha="center", va="center", color="#fff" if matrix[i,j]>threshold else "#d8f3ff", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=.035, pad=.02).ax.tick_params(colors="#a8bfe0")
    fig.tight_layout()
    return fig


def history_figure(frame: pd.DataFrame, metric: str):
    if metric not in ("accuracy", "loss"):
        raise ValueError("metric must be accuracy or loss")
    fig, ax = _axis((10, 3.3))
    x = frame["epoch"].to_numpy() if "epoch" in frame else np.arange(1, len(frame)+1)
    ax.plot(x, frame[metric], color="#1ce1d1", linewidth=2.2, marker="o", markersize=3, label="Training")
    ax.plot(x, frame[f"val_{metric}"], color="#aa82ff", linewidth=2.2, marker="o", markersize=3, label="Validation")
    ax.set_xlabel("Epoch", color="#adbedb")
    ax.set_ylabel(metric.capitalize(), color="#adbedb")
    legend = ax.legend(facecolor="#172444", edgecolor="#345079", fontsize=9)
    for text in legend.get_texts():
        text.set_color("#e6f0ff")
    fig.tight_layout()
    return fig


def class_f1_table(metrics: dict) -> pd.DataFrame:
    per_class = metrics.get("per_class", {})
    records = []
    for name in LABELS:
        entry = per_class.get(name, {})
        records.append({
            "Activity": name, "Precision": float(entry.get("precision", 0)),
            "Recall": float(entry.get("recall", 0)),
            "F1": float(entry.get("f1-score", entry.get("f1", 0))),
            "Support": int(entry.get("support", 0)),
        })
    return pd.DataFrame(records)


def top_confusions(metrics: dict, limit: int=3) -> list[tuple[int,str,str]]:
    cm = np.asarray(metrics["confusion_matrix"], dtype=int)
    pairs = [(int(cm[i,j]),LABELS[i],LABELS[j]) for i in range(6) for j in range(6) if i != j and cm[i,j] > 0]
    return sorted(pairs,reverse=True)[:limit]
