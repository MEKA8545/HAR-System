import argparse
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from evaluation.metrics import evaluate, save_metrics
from models.improved.model import build_model
from training.data import CONFIG, INPUT_SHAPE, NUM_CLASSES, dummy_data, load_split

RESULTS_DIR = Path("results/improved")
SAVED_MODELS_DIR = Path("saved_models")
CLASS_NAMES = CONFIG["labels"]
SEED = CONFIG.get("seed", 42)


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def get_datasets(use_dummy: bool):
    if use_dummy:
        print("[INFO] Running with synthetic dummy data from training.data.dummy_data.")
        X_train, y_train = dummy_data(n=80, seed=SEED)
        X_val, y_val = dummy_data(n=30, seed=SEED + 1)
        X_test, y_test = dummy_data(n=30, seed=SEED + 2)
        return X_train, y_train, X_val, y_val, X_test, y_test

    return (
        *load_split("train"),
        *load_split("val"),
        *load_split("test"),
    )


def plot_curves(history_df: pd.DataFrame, out_dir: Path):
    # Accuracy curve
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["accuracy"], label="Train Accuracy")
    plt.plot(history_df["val_accuracy"], label="Val Accuracy")
    plt.title("Improved CNN-BiLSTM - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy.png", dpi=150)
    plt.close()

    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["loss"], label="Train Loss")
    plt.plot(history_df["val_loss"], label="Val Loss")
    plt.title("Improved CNN-BiLSTM - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss.png", dpi=150)
    plt.close()


def plot_confusion_matrix(cm, class_names, out_path: Path):
    cm_arr = np.asarray(cm)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Improved CNN-BiLSTM - Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=35, ha="right")
    plt.yticks(ticks, class_names)

    thresh = cm_arr.max() / 2.0 if cm_arr.max() > 0 else 0.5
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            plt.text(
                j, i, str(cm_arr[i, j]),
                ha="center", va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_trial(cfg, X_train, y_train, X_val, y_val, epochs, batch_size):
    tf.keras.utils.set_random_seed(SEED)
    model = build_model(
        input_shape=INPUT_SHAPE,
        num_classes=NUM_CLASSES,
        conv_filters=tuple(cfg["conv_filters"]),
        kernel_size=cfg["kernel_size"],
        lstm_units=cfg["lstm_units"],
        dropout_rate=cfg["dropout_rate"],
        l2_reg=cfg["l2_reg"],
        use_bidirectional=cfg["use_bidirectional"],
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
    ]

    t0 = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    train_time = round(time.time() - t0, 2)

    val_probs = model.predict(X_val, verbose=0)
    val_metrics = evaluate(y_val, val_probs, split="val")
    best_val_loss = float(np.min(history.history["val_loss"]))

    return model, history, train_time, val_metrics, best_val_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dummy", action="store_true", help="Test pipeline with dummy data")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_test", action="store_true", help="Evaluate final model on test split")
    args = parser.parse_args()

    ensure_dirs()
    if args.eval_test:
        # Final evaluation loads the frozen saved model; never re-trains or tunes on test.
        model_path = SAVED_MODELS_DIR / "improved.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing frozen model: {model_path}")
        final_model = tf.keras.models.load_model(model_path)
        X_test, y_test = load_split("test")
        scores = evaluate(y_test, final_model.predict(X_test, verbose=0), split="test")
        save_metrics(scores, RESULTS_DIR / "metrics_test.json")
        save_metrics(scores, RESULTS_DIR / "metrics.json")
        plot_confusion_matrix(scores["confusion_matrix"], CLASS_NAMES, RESULTS_DIR / "confusion_matrix_test.png")
        print(f"[TEST] accuracy={scores['accuracy']:.4f}, macro_f1={scores['f1_macro']:.4f}")
        return

    X_train, y_train, X_val, y_val, X_test, y_test = get_datasets(args.dummy)

    # Verify forward-pass shape
    test_model = build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES)
    dummy_out = test_model(np.zeros((4, *INPUT_SHAPE), dtype=np.float32))
    assert dummy_out.shape == (4, NUM_CLASSES), f"Expected (4, {NUM_CLASSES}), got {dummy_out.shape}"
    print(f"[CHECK] Forward pass OK: (4, {INPUT_SHAPE[0]}, {INPUT_SHAPE[1]}) -> {tuple(dummy_out.shape)}")

    epochs = 2 if args.dummy else args.epochs

    candidates = [
        {
            "trial": "bilstm_k3_u64_d04",
            "conv_filters": [64, 128],
            "kernel_size": 3,
            "lstm_units": 64,
            "dropout_rate": 0.4,
            "l2_reg": 1e-4,
            "learning_rate": 0.001,
            "use_bidirectional": True,
        },
        {
            "trial": "bilstm_k5_u64_d04",
            "conv_filters": [64, 128],
            "kernel_size": 5,
            "lstm_units": 64,
            "dropout_rate": 0.4,
            "l2_reg": 1e-4,
            "learning_rate": 0.001,
            "use_bidirectional": True,
        },
        {
            "trial": "bilstm_k3_u96_d05",
            "conv_filters": [64, 128],
            "kernel_size": 3,
            "lstm_units": 96,
            "dropout_rate": 0.5,
            "l2_reg": 1e-4,
            "learning_rate": 0.001,
            "use_bidirectional": True,
        },
    ]
    if args.dummy:
        candidates = candidates[:1]

    tuning_rows = []
    best = None

    for cfg in candidates:
        print(f"\n=== Trial: {cfg['trial']} ===")
        model, history, train_time, val_metrics, best_val_loss = run_trial(
            cfg, X_train, y_train, X_val, y_val, epochs=epochs, batch_size=args.batch_size
        )
        row = {
            **cfg,
            "params": int(model.count_params()),
            "train_time_sec": train_time,
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_loss": round(best_val_loss, 4),
            "val_f1_macro": round(val_metrics["f1_macro"], 4),
        }
        tuning_rows.append(row)

        # Select by validation f1_macro (tie-break: lower val_loss)
        key = (val_metrics["f1_macro"], -best_val_loss)
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "cfg": cfg,
                "model": model,
                "history": history,
                "train_time": train_time,
                "val_metrics": val_metrics,
                "best_val_loss": best_val_loss,
            }

    if args.dummy:
        print("[PASS] Improved model dummy forward/backward test completed.")
        print("[INFO] Synthetic data results are not saved; real results are preserved.")
        return

    pd.DataFrame(tuning_rows).to_csv(RESULTS_DIR / "tuning.csv", index=False)

    # Save best model & training history
    best_model = best["model"]
    best_model.save(SAVED_MODELS_DIR / "improved.keras")

    hist_df = pd.DataFrame(best["history"].history)
    hist_df.insert(0, "epoch", np.arange(1, len(hist_df) + 1))
    hist_df.to_csv(RESULTS_DIR / "history.csv", index=False)
    plot_curves(hist_df, RESULTS_DIR)

    # Save config.json
    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    config_out = {
        **best["cfg"],
        "seed": SEED,
        "batch_size": args.batch_size,
        "max_epochs": epochs,
        "device": device,
        "train_time_sec": best["train_time"],
        "trainable_params": int(np.sum([np.prod(v.shape) for v in best_model.trainable_weights])),
        "total_params": int(best_model.count_params()),
        "selection_metric": "val_f1_macro (tie-break lower val_loss)",
    }
    (RESULTS_DIR / "config.json").write_text(json.dumps(config_out, indent=2), encoding="utf-8")

    # Validation-only during tuning. Keep any previously recorded final test metrics untouched.
    val_metrics = evaluate(y_val, best_model.predict(X_val, verbose=0), split="val")
    save_metrics(val_metrics, RESULTS_DIR / "metrics_val.json")
    plot_confusion_matrix(
        val_metrics["confusion_matrix"], CLASS_NAMES, RESULTS_DIR / "confusion_matrix_val.png"
    )

    print(f"\n[DONE] Best trial: {best['cfg']['trial']} | Device: {device}")
    print(f"[DONE] Saved model -> {SAVED_MODELS_DIR / 'improved.keras'}")
    print(f"[DONE] Saved validation metrics -> {RESULTS_DIR / 'metrics_val.json'}")


if __name__ == "__main__":
    main()