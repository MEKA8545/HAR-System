import argparse
import csv
import json
import platform
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

from evaluation.metrics import evaluate, save_metrics
from models.cnn_lstm.model import build_model
from training.data import CONFIG, ROOT, dummy_data, load_split

RESULTS = ROOT / "results/cnn_lstm"
WEIGHTS = ROOT / "saved_models/cnn_lstm.keras"
SETTINGS = CONFIG["training"]


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(SETTINGS["learning_rate"]),
        loss=SETTINGS["loss"],
        metrics=["accuracy"],
    )
    return model


def run_dummy():
    x, y = dummy_data(64)
    model = compile_model(build_model())
    model.summary()
    output = model.predict(x, verbose=0)
    assert output.shape == (len(x), CONFIG["num_classes"])
    assert np.allclose(output.sum(axis=1), 1, atol=1e-4)
    model.fit(x, y, epochs=1, batch_size=SETTINGS["batch_size"], verbose=0)
    print("PASS: forward and backward pass on synthetic data", output.shape)


def save_history(history):
    keys = ["loss", "val_loss", "accuracy", "val_accuracy"]
    with open(RESULTS / "history.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", *keys])
        for epoch in range(len(history["loss"])):
            writer.writerow([epoch + 1, *(history[key][epoch] for key in keys)])


def plot_curves(history):
    for metric in ("accuracy", "loss"):
        plt.figure(figsize=(7, 4))
        epochs = range(1, len(history[metric]) + 1)
        plt.plot(epochs, history[metric], label="train")
        plt.plot(epochs, history[f"val_{metric}"], label="validation")
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS / f"{metric}.png", dpi=150)
        plt.close()


def plot_confusion_matrix(matrix, split):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CONFIG["labels"],
        yticklabels=CONFIG["labels"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(RESULTS / f"confusion_matrix_{split}.png", dpi=150)
    plt.close()


def write_error_analysis(metrics, split):
    labels = CONFIG["labels"]
    matrix = metrics["confusion_matrix"]
    errors = sorted(
        (
            (matrix[i][j], labels[i], labels[j])
            for i in range(len(labels))
            for j in range(len(labels))
            if i != j and matrix[i][j] > 0
        ),
        reverse=True,
    )
    lines = [
        "# CNN-LSTM error analysis",
        "",
        f"Split: {metrics['split']}, samples: {metrics['n_samples']}",
        "",
        "| True | Predicted | Count |",
        "| --- | --- | --- |",
        *(f"| {true} | {predicted} | {count} |" for count, true, predicted in errors[:5]),
    ]
    (RESULTS / f"error_analysis_{split}.md").write_text("\n".join(lines) + "\n")


def report(model, split):
    x, y = load_split(split)
    metrics = evaluate(y, model.predict(x, verbose=0), split=split)
    save_metrics(metrics, RESULTS / f"metrics_{split}.json")
    if split == "test":
        save_metrics(metrics, RESULTS / "metrics.json")
    plot_confusion_matrix(metrics["confusion_matrix"], split)
    write_error_analysis(metrics, split)
    print(f"{split}: accuracy={metrics['accuracy']:.4f} macro_f1={metrics['f1_macro']:.4f}")
    return metrics


def train():
    tf.keras.utils.set_random_seed(CONFIG["seed"])
    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")
    RESULTS.mkdir(parents=True, exist_ok=True)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)

    model = compile_model(build_model())
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=SETTINGS["monitor"],
            patience=SETTINGS["early_stopping_patience"],
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            WEIGHTS, monitor=SETTINGS["monitor"], save_best_only=True
        ),
    ]
    start = time.time()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=SETTINGS["max_epochs"],
        batch_size=SETTINGS["batch_size"],
        callbacks=callbacks,
        verbose=2,
    ).history
    runtime = time.time() - start

    save_history(history)
    plot_curves(history)
    metrics = report(model, "val")

    split_file = ROOT / "data/processed/preprocessing_config.json"
    config = {
        "model": "cnn_lstm",
        "training": SETTINGS,
        "seed": CONFIG["seed"],
        "split": json.loads(split_file.read_text()) if split_file.exists() else None,
        "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
        "platform": platform.platform(),
        "tensorflow": tf.__version__,
        "runtime_seconds": round(runtime, 1),
        "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "trainable_parameters": int(model.count_params()),
        "val_macro_f1": metrics["f1_macro"],
        "selection_rationale": "Weights with the lowest validation loss are kept",
    }
    (RESULTS / "config.json").write_text(json.dumps(config, indent=2))


def main():
    parser = argparse.ArgumentParser(description="CNN-LSTM train/validation or final test")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dummy", action="store_true")
    group.add_argument("--test", action="store_true", help="Evaluate saved model on final test after freeze")
    args = parser.parse_args()

    if args.dummy:
        run_dummy()
    elif args.test:
        RESULTS.mkdir(parents=True, exist_ok=True)
        report(tf.keras.models.load_model(WEIGHTS), "test")
    else:
        train()


if __name__ == "__main__":
    main()
