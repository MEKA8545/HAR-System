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
from models.cnn.model import build_model
from training.data import CONFIG, ROOT, dummy_data, load_split

RESULTS = ROOT / "results/cnn"
WEIGHTS = ROOT / "saved_models/cnn.keras"
SETTINGS = CONFIG["training"]


def compile_model(model):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=SETTINGS["learning_rate"]
        ),
        loss=SETTINGS["loss"],
        metrics=["accuracy"],
    )
    return model


class BestMacroF1Checkpoint(tf.keras.callbacks.Callback):
    """Save the model with best validation macro F1.
    Use validation loss as a tie-breaker.
    """

    def __init__(self, x_val, y_val, filepath):
        super().__init__()
        self.x_val = x_val
        self.y_val = y_val
        self.filepath = filepath
        self.best_f1 = -1.0
        self.best_loss = float("inf")
        self.best_epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        probabilities = self.model.predict(
            self.x_val, verbose=0
        )
        metrics = evaluate(
            self.y_val, probabilities, split="val"
        )

        current_f1 = metrics["f1_macro"]
        current_loss = logs.get("val_loss", float("inf"))

        logs["val_macro_f1"] = current_f1

        improved = (
            current_f1 > self.best_f1
            or (
                np.isclose(current_f1, self.best_f1)
                and current_loss < self.best_loss
            )
        )

        print(
            f" - val_macro_f1: {current_f1:.4f}"
        )

        if improved:
            self.best_f1 = current_f1
            self.best_loss = current_loss
            self.best_epoch = epoch + 1

            self.model.save(self.filepath)

            print(
                f"Saved best CNN model at epoch {epoch + 1}"
            )


def run_dummy():
    x, y = dummy_data(64)

    model = compile_model(build_model())
    model.summary()

    output = model.predict(x, verbose=0)

    assert output.shape == (len(x), CONFIG["num_classes"])
    assert np.allclose(output.sum(axis=1), 1, atol=1e-4)

    model.fit(
        x,
        y,
        epochs=1,
        batch_size=SETTINGS["batch_size"],
        verbose=0,
    )

    print("PASS: CNN forward and backward test")


def save_history(history):
    keys = [
        "loss",
        "val_loss",
        "accuracy",
        "val_accuracy",
    ]

    with open(
        RESULTS / "history.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", *keys])

        for epoch in range(len(history["loss"])):
            writer.writerow([
                epoch + 1,
                *(history[key][epoch] for key in keys),
            ])


def plot_curves(history):
    for metric in ("accuracy", "loss"):
        plt.figure(figsize=(7, 4))

        epochs = range(1, len(history[metric]) + 1)

        plt.plot(
            epochs,
            history[metric],
            label="Training",
        )
        plt.plot(
            epochs,
            history[f"val_{metric}"],
            label="Validation",
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.title(f"CNN {metric.capitalize()}")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            RESULTS / f"{metric}.png",
            dpi=150,
        )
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
    plt.title(f"CNN Confusion Matrix - {split}")
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"confusion_matrix_{split}.png",
        dpi=150,
    )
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
        "# CNN Error Analysis",
        "",
        f"Split: {metrics['split']}",
        f"Samples: {metrics['n_samples']}",
        "",
        "| True Activity | Predicted Activity | Count |",
        "|---|---|---:|",
        *(
            f"| {true} | {predicted} | {count} |"
            for count, true, predicted in errors[:5]
        ),
    ]

    (
        RESULTS / f"error_analysis_{split}.md"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def report(model, split):
    x, y = load_split(split)

    probabilities = model.predict(x, verbose=0)

    metrics = evaluate(
        y,
        probabilities,
        split=split,
    )

    save_metrics(
        metrics,
        RESULTS / f"metrics_{split}.json",
    )

    if split == "test":
        save_metrics(
            metrics,
            RESULTS / "metrics.json",
        )

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        split,
    )

    write_error_analysis(metrics, split)

    print(
        f"{split}: "
        f"accuracy={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['f1_macro']:.4f}"
    )

    return metrics


def train():
    tf.keras.utils.set_random_seed(CONFIG["seed"])

    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")

    RESULTS.mkdir(parents=True, exist_ok=True)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)

    model = compile_model(build_model())

    model.summary()

    checkpoint = BestMacroF1Checkpoint(
        x_val,
        y_val,
        WEIGHTS,
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor=SETTINGS["monitor"],
        patience=SETTINGS["early_stopping_patience"],
        restore_best_weights=False,
    )

    start = time.time()

    training_history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=SETTINGS["max_epochs"],
        batch_size=SETTINGS["batch_size"],
        callbacks=[
            checkpoint,
            early_stopping,
        ],
        verbose=2,
    )

    runtime = time.time() - start
    history = training_history.history

    if checkpoint.best_epoch == 0:
        raise RuntimeError("CNN training did not save a model.")

    save_history(history)
    plot_curves(history)

    # Load the model selected using validation macro F1.
    best_model = tf.keras.models.load_model(WEIGHTS)

    val_metrics = report(best_model, "val")

    split_file = (
        ROOT / "data/processed/preprocessing_config.json"
    )

    config = {
        "model": "cnn",
        "training": SETTINGS,
        "seed": CONFIG["seed"],
        "split": (
            json.loads(split_file.read_text(encoding="utf-8"))
            if split_file.exists()
            else None
        ),
        "device": (
            "GPU"
            if tf.config.list_physical_devices("GPU")
            else "CPU"
        ),
        "platform": platform.platform(),
        "tensorflow": tf.__version__,
        "runtime_seconds": round(runtime, 1),
        "epochs_run": len(history["loss"]),
        "best_epoch": checkpoint.best_epoch,
        "best_val_macro_f1": checkpoint.best_f1,
        "best_val_loss": checkpoint.best_loss,
        "trainable_parameters": int(sum(tf.keras.backend.count_params(w) for w in best_model.trainable_weights)),
        "val_macro_f1": val_metrics["f1_macro"],
        "selection_rationale": (
            "Highest validation macro F1; "
            "lower validation loss breaks ties."
        ),
    }

    (
        RESULTS / "config.json"
    ).write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nCNN TRAINING COMPLETED")
    print(f"Best epoch: {checkpoint.best_epoch}")
    print(f"Best validation macro F1: {checkpoint.best_f1:.4f}")
    print(f"Model saved at: {WEIGHTS}")


def main():
    parser = argparse.ArgumentParser(
        description="CNN training and evaluation"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--dummy",
        action="store_true",
    )

    group.add_argument(
        "--test",
        action="store_true",
        help="Evaluate frozen model on final test data",
    )

    args = parser.parse_args()

    if args.dummy:
        run_dummy()

    elif args.test:
        if not WEIGHTS.exists():
            raise FileNotFoundError(
                "Train the CNN before running final test."
            )

        RESULTS.mkdir(parents=True, exist_ok=True)

        model = tf.keras.models.load_model(WEIGHTS)
        report(model, "test")

    else:
        train()


if __name__ == "__main__":
    main()

