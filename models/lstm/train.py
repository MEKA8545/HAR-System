"""Training, evaluation, and artifact generation for the LSTM baseline.

Run from repository root:
    python -m models.lstm.train              # real training and validation only
    python -m models.lstm.train --dummy      # dummy forward-pass + smoke training only
    python -m models.lstm.train --eval-test  # final test, only after model is frozen
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from models.lstm.model import build_model

# ---------------------------------------------------------------------------
# Constants / protocol defaults
# ---------------------------------------------------------------------------
SEED = 42
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 5
INPUT_SHAPE = (128, 9)
NUM_CLASSES = 6

CLASS_NAMES = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results/lstm")
SAVED_MODELS_DIR = Path("saved_models")


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def verify_dummy_forward_pass() -> tuple[int, int]:
    """Checklist requirement: verify dummy forward-pass shape (N, 6) before real data."""
    model = build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES)
    dummy_x = tf.random.normal((4, INPUT_SHAPE[0], INPUT_SHAPE[1]), dtype=tf.float32)
    dummy_out = model(dummy_x, training=False)
    assert tuple(dummy_out.shape) == (4, NUM_CLASSES), (
        f"Expected dummy output shape (4, {NUM_CLASSES}), got {tuple(dummy_out.shape)}"
    )
    print(f"[dummy-check] Forward pass shape verified: {tuple(dummy_out.shape)}")
    model.summary()
    return int(dummy_out.shape[0]), int(dummy_out.shape[1])


def run_dummy_smoke_test() -> None:
    """Short smoke test on synthetic data (no real dataset needed)."""
    verify_dummy_forward_pass()
    model = build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    x_smoke = np.random.randn(16, INPUT_SHAPE[0], INPUT_SHAPE[1]).astype(np.float32)
    y_smoke = np.random.randint(0, NUM_CLASSES, size=(16,)).astype(np.int64)
    hist = model.fit(
        x_smoke,
        y_smoke,
        validation_split=0.25,
        epochs=1,
        batch_size=8,
        verbose=1,
    )
    print(
        f"[dummy-smoke] Completed 1 epoch. loss={hist.history['loss'][0]:.4f}, "
        f"val_loss={hist.history['val_loss'][0]:.4f}"
    )


def load_processed_data() -> tuple[np.ndarray, ...]:
    required = [
        "X_train.npy",
        "y_train.npy",
        "X_val.npy",
        "y_val.npy",
        "X_test.npy",
        "y_test.npy",
    ]
    missing = [f for f in required if not (PROCESSED_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed arrays under {PROCESSED_DIR}: {missing}. "
            "Wait for Task 1 preprocessing or place shared arrays locally."
        )
    X_train = np.load(PROCESSED_DIR / "X_train.npy").astype(np.float32)
    y_train = np.load(PROCESSED_DIR / "y_train.npy").astype(np.int64)
    X_val = np.load(PROCESSED_DIR / "X_val.npy").astype(np.float32)
    y_val = np.load(PROCESSED_DIR / "y_val.npy").astype(np.int64)
    X_test = np.load(PROCESSED_DIR / "X_test.npy").astype(np.float32)
    y_test = np.load(PROCESSED_DIR / "y_test.npy").astype(np.int64)

    for name, arr in [
        ("X_train", X_train),
        ("X_val", X_val),
        ("X_test", X_test),
    ]:
        assert np.isfinite(arr).all(), f"Non-finite values found in {name}"
    return X_train, y_train, X_val, y_val, X_test, y_test


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Compute shared macro and per-class metrics + 6x6 confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    per_class_prec, per_class_rec, per_class_f1, support = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
        )
    )
    per_class = {
        CLASS_NAMES[i]: {
            "precision": float(per_class_prec[i]),
            "recall": float(per_class_rec[i]),
            "f1": float(per_class_f1[i]),
            "support": int(support[i]),
        }
        for i in range(NUM_CLASSES)
    }
    return {
        "accuracy": acc,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "n_samples": int(len(y_true)),
    }


def save_training_curves(history_dict: dict, out_dir: Path) -> None:
    epochs = range(1, len(history_dict["loss"]) + 1)

    # Loss curve
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history_dict["loss"], label="train_loss")
    plt.plot(epochs, history_dict["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("LSTM Baseline — Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss.png", dpi=150)
    plt.close()

    # Accuracy curve
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history_dict["accuracy"], label="train_accuracy")
    plt.plot(epochs, history_dict["val_accuracy"], label="val_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("LSTM Baseline — Accuracy Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy.png", dpi=150)
    plt.close()


def save_confusion_matrix_plot(cm: list[list[int]], out_dir: Path) -> None:
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="True label",
        xlabel="Predicted label",
        title="LSTM Baseline — Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    thresh = cm_arr.max() / 2.0 if cm_arr.max() > 0 else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(
                j,
                i,
                format(cm_arr[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def save_architecture_diagram(model: tf.keras.Model, out_dir: Path) -> str:
    """Attempt architecture.png via plot_model; always write architecture.md fallback."""
    png_path = out_dir / "architecture.png"
    md_path = out_dir / "architecture.md"

    try:
        tf.keras.utils.plot_model(
            model,
            to_file=str(png_path),
            show_shapes=True,
            show_layer_names=True,
            rankdir="TB",
            dpi=120,
        )
    except Exception as exc:  # graphviz may not be installed in all environments
        print(f"[warn] Could not render architecture.png ({exc}); writing architecture.md only.")

    lines = ["# LSTM Baseline Architecture\n", "```text\n"]
    model.summary(print_fn=lambda line: lines.append(line + "\n"))
    lines.append("```\n")
    md_path.write_text("".join(lines), encoding="utf-8")
    return str(png_path if png_path.exists() else md_path)


def generate_error_analysis(
    metrics: dict,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_dir: Path,
) -> None:
    """Write error_analysis.md from actual test confusion matrix."""
    cm = np.array(metrics["confusion_matrix"])
    pairs: list[tuple[int, int, int]] = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], i, j))
    pairs.sort(reverse=True)

    lines = [
        "# LSTM Baseline — Error Analysis\n",
        "Generated from the frozen common test set.\n",
        "## Confusion Matrix (True rows / Predicted columns)\n",
        "| True \\ Pred | " + " | ".join(CLASS_NAMES) + " |",
        "|---|" + "---|" * NUM_CLASSES,
    ]
    for i, name in enumerate(CLASS_NAMES):
        row = " | ".join(str(int(v)) for v in cm[i])
        lines.append(f"| **{name}** | {row} |")

    lines.append("\n## Most Frequent Confusions (True → Predicted)\n")
    if not pairs:
        lines.append("No misclassifications on the test set.\n")
    else:
        lines.append("| Count | True Class | Predicted Class |")
        lines.append("|---:|---|---|")
        for count, i, j in pairs[:10]:
            lines.append(f"| {count} | {CLASS_NAMES[i]} | {CLASS_NAMES[j]} |")

    lines.append("\n## Per-Class Metrics\n")
    lines.append("| Class | Precision | Recall | F1 | Support |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, vals in metrics["per_class"].items():
        lines.append(
            f"| {name} | {vals['precision']:.4f} | {vals['recall']:.4f} "
            f"| {vals['f1']:.4f} | {vals['support']} |"
        )

    static_misclass = int(cm.sum() - np.trace(cm))
    lines.append(
        f"\nTotal test samples: {metrics['n_samples']}; misclassified: {static_misclass}.\n"
    )
    lines.append(
        "### Interpretation Notes\n"
        "- Stationary activities (Sitting, Standing, Laying) share low body acceleration; "
        "Sitting vs Standing is a common confusion source when posture angle differences are subtle.\n"
        "- Walking Upstairs vs Walking Downstairs can also overlap due to periodic vertical acceleration.\n"
        "- Check the table above for the exact dominant pairs in this run before comparing with CNN/CNN-LSTM owners.\n"
    )
    (out_dir / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate(eval_test: bool = False) -> None:
    # Checklist: dummy forward-pass verified before real data
    verify_dummy_forward_pass()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()

    model = build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    checkpoint_path = SAVED_MODELS_DIR / "lstm.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=2,
    )
    runtime_sec = time.time() - start_time

    # Save history.csv
    hist = history.history
    hist_csv = RESULTS_DIR / "history.csv"
    fieldnames = ["epoch", "loss", "val_loss", "accuracy", "val_accuracy"]
    with hist_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(len(hist["loss"])):
            writer.writerow(
                {
                    "epoch": i + 1,
                    "loss": f"{hist['loss'][i]:.6f}",
                    "val_loss": f"{hist['val_loss'][i]:.6f}",
                    "accuracy": f"{hist['accuracy'][i]:.6f}",
                    "val_accuracy": f"{hist['val_accuracy'][i]:.6f}",
                }
            )

    save_training_curves(hist, RESULTS_DIR)
    arch_path = save_architecture_diagram(model, RESULTS_DIR)

    # Best validation loss / accuracy from early stopping
    best_epoch = int(np.argmin(hist["val_loss"]) + 1)
    best_val_loss = float(np.min(hist["val_loss"]))
    best_val_acc = float(hist["val_accuracy"][best_epoch - 1])

    config = {
        "model_id": "lstm",
        "architecture": {
            "input_shape": list(INPUT_SHAPE),
            "num_classes": NUM_CLASSES,
            "lstm_layers": [
                {"units": 64, "return_sequences": True, "dropout": 0.2},
                {"units": 32, "return_sequences": False, "dropout": 0.2},
            ],
            "dense_head": {"units": 32, "activation": "relu", "dropout": 0.3},
            "output": {"units": NUM_CLASSES, "activation": "softmax"},
            "regularization": "L2(1e-4) on LSTM and Dense kernels/recurrent weights + dropout",
            "bidirectional": False,
            "conv_layers": False,
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "loss": "sparse_categorical_crossentropy",
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping": {
                "monitor": "val_loss",
                "patience": EARLY_STOP_PATIENCE,
                "restore_best_weights": True,
            },
        },
        "seed": SEED,
        "data_contract": "shared data contract v1 (data/processed/)",
        "device": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "platform": platform.platform(),
            "gpus": [g.name for g in tf.config.list_physical_devices("GPU")],
        },
        "runtime_seconds": round(runtime_sec, 2),
        "trainable_parameters": int(model.count_params()),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_acc,
        "validation_selection_rationale": (
            "Checkpoint and hyperparameters selected by lowest validation loss "
            "(tie-break: validation macro F1 in final comparison). Test set untouched during selection."
        ),
        "architecture_diagram": arch_path,
    }
    (RESULTS_DIR / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    # Record validation metrics for the common comparison protocol.
    from evaluation.metrics import evaluate, save_metrics
    val_prob = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    val_metrics = evaluate(y_val, val_prob, split="val")
    save_metrics(val_metrics, RESULTS_DIR / "metrics_val.json")
    print(f"[val] accuracy={val_metrics['accuracy']:.4f}, macro_F1={val_metrics['f1_macro']:.4f}")

    if not eval_test:
        print("[info] Test set untouched. Use --eval-test only after configurations are frozen.")
        return

    # Final test evaluation using restored best validation weights
    y_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(y_prob, axis=1).astype(np.int64)

    metrics = evaluate(y_test, y_prob, split="test")

    save_metrics(metrics, RESULTS_DIR / "metrics.json")
    save_metrics(metrics, RESULTS_DIR / "metrics_test.json")
    save_confusion_matrix_plot(metrics["confusion_matrix"], RESULTS_DIR)
    generate_error_analysis(metrics, y_test, y_pred, RESULTS_DIR)

    print(
        f"[done] Test accuracy={metrics['accuracy']:.4f}, "
        f"macro_F1={metrics['f1_macro']:.4f}, "
        f"n_samples={metrics['n_samples']}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LSTM baseline training/evaluation")
    p.add_argument(
        "--dummy",
        action="store_true",
        help="Run dummy forward-pass and short synthetic smoke test only",
    )
    p.add_argument(
        "--eval-test",
        action="store_true",
        help="Run final test after model settings have been frozen",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dummy:
        run_dummy_smoke_test()
    else:
        train_and_evaluate(eval_test=args.eval_test)