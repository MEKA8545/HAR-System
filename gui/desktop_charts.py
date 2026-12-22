"""High-contrast, clean Matplotlib charts for HAR Studio's native Tkinter UI.

Each plot is intentionally compact for a 1366x768 laptop display.
Charts use genuine saved metrics or sensor arrays; never sample invented results.
"""
from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.colors import LinearSegmentedColormap

from gui.core import CHANNELS, LABELS, MODEL_META, MODEL_ORDER, class_counts

INK = "#172c3b"
MUTED = "#465a6b"
TEAL = "#087f79"
TEAL_LIGHT = "#b3ded8"
BLUE = "#3f729e"
PURPLE = "#795b9f"
AMBER = "#b8803d"
PAPER = "#ffffff"
GRID = "#dfe7ec"
PALETTE = (TEAL, BLUE, PURPLE, AMBER, "#4a9cae", "#a56e85")


def canvas_fig(width=5, height=3.0, *, grid_axis="y"):
    fig = Figure(figsize=(width, height), dpi=100, facecolor=PAPER)
    ax = fig.add_subplot(111)
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cfdae3")
    ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=0, pad=7)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=.8)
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
    data = np.asarray(window)
    if data.shape != (128, 9):
        raise ValueError("Signal preview requires one (128, 9) window")
    fig, ax = canvas_fig(4.55, 2.65)
    t = np.arange(data.shape[0]) / 50.0
    for idx, color in zip(groups[mode], (TEAL, BLUE, PURPLE)):
        ax.plot(t, data[:, idx], label=CHANNELS[idx].rsplit("_", 1)[-1].upper() + " axis",
                color=color, linewidth=1.85, alpha=.96)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time (seconds)", fontsize=9, color=MUTED, labelpad=8)
    ax.set_ylabel("Normalized value", fontsize=9, color=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.16),
              frameon=False, labelcolor=INK, fontsize=8.5)
    fig.tight_layout(pad=1.35)
    return fig


def probabilities(probs: np.ndarray):
    data = np.asarray(probs, dtype=float).reshape(-1)
    if data.shape != (6,) or not np.isfinite(data).all():
        raise ValueError("Expected 6 finite probabilities")
    fig, ax = canvas_fig(3.65, 2.75, grid_axis=None)
    yy = np.arange(6)
    best = int(np.argmax(data))
    widths = 100 * data
    ax.barh(yy, [100] * 6, color="#edf2f5", height=.54, zorder=1)
    ax.barh(yy, widths, color=[TEAL if i == best else "#99b4ca" for i in range(6)],
            height=.54, zorder=2)
    ax.set_yticks(yy, LABELS, color=INK, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([])
    for i, value in enumerate(data):
        ax.text(101.5, i, f"{value:.1%}", va="center", ha="left",
                fontsize=9, fontweight="bold" if i == best else "normal",
                color=TEAL if i == best else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=1.25)
    return fig


def model_comparison(metrics: dict[str, dict]):
    """Dumbbell comparison of accuracy and Macro F1, zoom disclosed on x-axis."""
    fig, ax = canvas_fig(5.55, 2.65, grid_axis="x")
    ids = [k for k in MODEL_ORDER if k in metrics]
    if not ids:
        ax.text(.5, .5, "No validation metrics available", transform=ax.transAxes,
                va="center", ha="center", fontsize=11, color=MUTED)
        return fig
    accuracy = [100 * float(metrics[k]["accuracy"]) for k in ids]
    f1 = [100 * float(metrics[k]["f1_macro"]) for k in ids]
    low = max(0, np.floor(min(accuracy + f1) / 5) * 5 - 2)
    yy = np.arange(len(ids))
    for i, (a, b) in enumerate(zip(accuracy, f1)):
        ax.plot((a, b), (i, i), color="#b2cdd5", linewidth=4,
                solid_capstyle="round", zorder=1)
        ax.scatter(a, i, s=70, facecolors=BLUE, edgecolors=PAPER,
                   linewidth=1.3, zorder=3, label="Accuracy" if i == 0 else None)
        ax.scatter(b, i, s=70, facecolors=TEAL, edgecolors=PAPER,
                   linewidth=1.3, zorder=4, label="Macro F1" if i == 0 else None)
        ax.text(100.8, i, f"{a:.2f}%  /  {b:.2f}%",
                va="center", ha="left", color=INK, fontsize=8.2, fontweight="bold")
    ax.set_yticks(yy, [MODEL_META[k][0] for k in ids], color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(low, 111.5)
    ax.set_xticks(np.linspace(low, 100, 4))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel(f"Validation score · zoomed from {low:.0f}%", fontsize=8.5, color=MUTED)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    fig.tight_layout(pad=1.25)
    return fig


def distribution(y_values: np.ndarray):
    """Compact horizontal bars with clean labels and counts."""
    counts = class_counts(np.asarray(y_values))
    fig, ax = canvas_fig(5.8, 3.0, grid_axis="x")
    yy = np.arange(len(LABELS))
    colors = [TEAL, "#339e9a", "#6fb5b0", BLUE, PURPLE, "#a189b4"]
    bars = ax.barh(yy, counts, height=.58, color=colors)
    ax.set_yticks(yy, LABELS, color=INK, fontsize=9)
    ax.invert_yaxis()
    max_count = int(max(counts)) if len(counts) else 0
    ax.set_xlim(0, max_count * 1.2 if max_count else 1)
    for bar, val in zip(bars, counts):
        ax.text(bar.get_width() + max_count * .02,
                bar.get_y() + bar.get_height()/2, f"{int(val):,}",
                va="center", ha="left", fontsize=9, fontweight="bold", color=INK)
    ax.set_xlabel("Training + validation windows", color=MUTED, fontsize=8.5)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    fig.tight_layout(pad=1.2)
    return fig


def confusion(matrix):
    arr = np.asarray(matrix, dtype=int)
    if arr.shape != (6, 6):
        raise ValueError("Confusion matrix must be 6x6")
    fig, ax = canvas_fig(4.8, 4.0, grid_axis=None)
    cmap = LinearSegmentedColormap.from_list(
        "clean_teal", ["#f0f7f8", "#a6d7d4", "#0d6f74"])
    ax.imshow(arr, cmap=cmap, interpolation="nearest")
    ax.set_xticks(range(6), LABELS, rotation=38, ha="right", color=INK, fontsize=8)
    ax.set_yticks(range(6), LABELS, color=INK, fontsize=8)
    ax.set_xlabel("Predicted activity", fontsize=9, color=MUTED)
    ax.set_ylabel("Actual activity", fontsize=9, color=MUTED)
    threshold = arr.max() * .45 if arr.size else 0
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center",
                    color="#ffffff" if arr[i, j] > threshold else INK,
                    fontsize=8.3, fontweight="bold" if i == j else "normal")
    ax.tick_params(axis="both", length=0)
    fig.tight_layout(pad=1.2)
    return fig


def learning_curves(df):
    fig, ax = canvas_fig(4.85, 3.1, grid_axis="y")
    x = np.asarray(df["epoch"] if "epoch" in df else np.arange(1, len(df) + 1))
    tr = np.asarray(df["accuracy"], dtype=float)
    val = np.asarray(df["val_accuracy"], dtype=float)
    ax.plot(x, tr, color=BLUE, linewidth=2.0, marker="o",
            markersize=3.2, label="Train")
    ax.plot(x, val, color=TEAL, linewidth=2.2, marker="o",
            markersize=3.2, label="Validation")
    best_idx = int(np.argmax(val))
    ax.scatter(x[best_idx], val[best_idx], s=100, facecolor=TEAL,
               edgecolor=PAPER, linewidth=1.5, zorder=5)
    ax.set_ylim(max(0, min(np.nanmin(tr), np.nanmin(val)) - .09), 1.06)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Epoch", fontsize=9, color=MUTED)
    ax.set_ylabel("Accuracy", fontsize=9, color=MUTED)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
    fig.tight_layout(pad=1.2)
    return fig
