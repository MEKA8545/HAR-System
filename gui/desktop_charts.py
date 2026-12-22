"""Quiet, presentation-ready Matplotlib figures embedded in Tkinter."""
from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from gui.core import CHANNELS, LABELS, MODEL_META, MODEL_ORDER, class_counts

INK = "#213247"
MUTED = "#748397"
TEAL = "#008f87"
BLUE = "#5285b5"
PURPLE = "#9181b4"
GOLD = "#d1a160"
PAPER = "#ffffff"
GRID = "#e7edf3"


def canvas_fig(width=7.6, height=3.2):
    fig = Figure(figsize=(width, height), dpi=100, facecolor=PAPER)
    ax = fig.add_subplot(111)
    ax.set_facecolor(PAPER)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(labelcolor=MUTED, colors=GRID, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    return fig, ax


def signals(window: np.ndarray, mode="Body acceleration"):
    groups = {
        "Body acceleration": range(3, 6),
        "Body gyroscope": range(6, 9),
        "Total acceleration": range(0, 3),
    }
    if mode not in groups:
        raise ValueError("Unknown sensor group")
    fig, ax = canvas_fig(4.55, 3.05)
    t = np.arange(window.shape[0]) / 50
    for idx, col in zip(groups[mode], (TEAL, BLUE, PURPLE)):
        ax.plot(t, window[:, idx], label=CHANNELS[idx], color=col, linewidth=1.75)
    ax.set_xlabel("Time (seconds)", color=MUTED, fontsize=9)
    ax.set_ylabel("Normalized sensor value", color=MUTED, fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=3)
    fig.tight_layout(pad=1.4)
    return fig


def probabilities(probs: np.ndarray):
    values = np.asarray(probs, dtype=float)
    fig, ax = canvas_fig(3.35, 3.05)
    ax.grid(False)
    y = np.arange(6)
    bars = ax.barh(y, 100 * values, height=.57, color=[TEAL if i == int(np.argmax(values)) else "#a9c7d8" for i in range(6)])
    ax.set_yticks(y, LABELS, fontsize=8.5, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xticks([])
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1%}", va="center", ha="left", fontsize=8.5, color=INK)
    fig.tight_layout(pad=1.3)
    return fig


def model_comparison(metrics: dict[str, dict]):
    """Compact dot plot, with a clearly disclosed zoomed axis."""
    fig, ax = canvas_fig(5.1, 2.8)
    keys = [model_id for model_id in MODEL_ORDER if model_id in metrics]
    if not keys:
        ax.text(.5, .5, "No local validation metrics yet", transform=ax.transAxes,
                ha="center", va="center", color=MUTED)
        return fig
    y = np.arange(len(keys))
    acc = [100 * metrics[key]["accuracy"] for key in keys]
    f1 = [100 * metrics[key]["f1_macro"] for key in keys]
    left = max(0, min(90, min(acc + f1) - 4))
    ax.grid(axis="x", color=GRID, linewidth=.8)
    for i, (a, b) in enumerate(zip(acc, f1)):
        ax.plot([a, b], [i, i], color="#9abdb8", linewidth=2.5, zorder=2)
        ax.scatter(a, i - .10, s=55, color=BLUE, edgecolor=PAPER,
                   linewidth=1.2, zorder=3, label="Accuracy" if i == 0 else None)
        ax.scatter(b, i + .10, s=55, color=TEAL, edgecolor=PAPER,
                   linewidth=1.2, zorder=3, label="Macro F1" if i == 0 else None)
        ax.text(101.2, i, f"{a:.1f} / {b:.1f}", va="center",
                fontsize=8, color=INK)
    ax.set_yticks(y, [MODEL_META[key][0] for key in keys], color=INK, fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(left, 111)
    ax.set_xticks(np.linspace(left, 100, 5))
    ax.set_xlabel(f"Validation score (%) · zoomed axis from {left:.0f}%", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    fig.tight_layout(pad=1.3)
    return fig

def distribution(y_values: np.ndarray):
    fig, ax = canvas_fig(7.1, 3.4)
    counts = class_counts(y_values)
    y = np.arange(6)
    bars = ax.barh(y, counts, height=.58,
                   color=[TEAL, "#58b4aa", "#8accbf", BLUE, "#8f9fc4", PURPLE])
    ax.set_yticks(y, LABELS, color=INK, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts) * 1.16 if max(counts) else 1)
    ax.set_xlabel("Number of training + validation windows", color=MUTED, fontsize=9)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width()+max(counts)*.015, bar.get_y()+bar.get_height()/2,
                f"{count:,}", va="center", color=INK, fontsize=8.5)
    fig.tight_layout(pad=1.2)
    return fig


def confusion(matrix):
    arr = np.asarray(matrix, dtype=int)
    if arr.shape != (6, 6):
        raise ValueError("Confusion matrix must be 6x6")
    fig, ax = canvas_fig(4.25, 3.75)
    ax.grid(False)
    ax.imshow(arr, cmap="GnBu")
    ax.set_xticks(range(6), LABELS, rotation=35, ha="right", fontsize=7.5, color=INK)
    ax.set_yticks(range(6), LABELS, fontsize=7.5, color=INK)
    ax.set_xlabel("Predicted", fontsize=9, color=MUTED)
    ax.set_ylabel("Actual", fontsize=9, color=MUTED)
    threshold = arr.max() / 2 if arr.size else 0
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center",
                    color="#ffffff" if arr[i,j] > threshold else INK, fontsize=8)
    fig.tight_layout(pad=1.2)
    return fig


def learning_curves(df):
    fig, ax = canvas_fig(4.25, 3.2)
    x = df["epoch"].to_numpy() if "epoch" in df else np.arange(1, len(df) + 1)
    ax.plot(x, df["accuracy"], label="Training", color=BLUE, linewidth=2)
    ax.plot(x, df["val_accuracy"], label="Validation", color=TEAL, linewidth=2)
    ax.set_xlabel("Epoch", color=MUTED, fontsize=9)
    ax.set_ylabel("Accuracy", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(pad=1.3)
    return fig
