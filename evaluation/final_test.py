"""One-time evaluation of the four FROZEN HAR checkpoints on the official test split.

Check readiness without predicting:
    python -m evaluation.final_test --check

Evaluate frozen, already-trained checkpoints once:
    python -m evaluation.final_test --run

This script never calls compile(), fit(), or trains/tunes any model.
It deliberately writes to results/final_test/ (not per-model metrics.json)
to avoid mixing old runs with the current four-checkpoint evaluation.
No --overwrite: a completed evaluation is immutable until archived manually.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from evaluation.metrics import evaluate
from training.data import INPUT_SHAPE, NUM_CLASSES, ROOT, load_split
from training.inference import MODEL_IDS, available_models, predict

TEST_SIZE = 2947
OUT_DIR = ROOT / "results" / "final_test"
NAMES = {
    "cnn": "CNN",
    "lstm": "LSTM",
    "cnn_lstm": "CNN-LSTM",
    "improved": "Improved CNN-BiLSTM",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_readiness() -> dict[str, Path]:
    """Reject missing/invalid inputs BEFORE writing any results."""
    paths = available_models()
    missing = [name for name in MODEL_IDS if name not in paths]
    if missing:
        raise FileNotFoundError(
            "Missing trained checkpoint(s): "
            + ", ".join(f"saved_models/{name}.keras" for name in missing)
        )
    base = ROOT / "data" / "processed"
    for filename in ("X_test.npy", "y_test.npy"):
        if not (base / filename).is_file():
            raise FileNotFoundError(f"Missing official processed test file: {base / filename}")
    x = np.load(base / "X_test.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(base / "y_test.npy", mmap_mode="r", allow_pickle=False)
    if x.shape != (TEST_SIZE, *INPUT_SHAPE) or x.dtype != np.float32:
        raise ValueError(f"Unexpected test features: {x.shape}, {x.dtype}")
    if y.shape != (TEST_SIZE,) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"Unexpected test labels: {y.shape}, {y.dtype}")
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            f"{OUT_DIR} already contains files. "
            "Keep that evaluation as the final result; don't rerun to tune models. "
            "For a legitimately separate frozen evaluation, archive it outside this folder first."
        )
    return paths


def save_chart(rows: list[dict], path: Path) -> None:
    labels = [row["Model"] for row in rows]
    ys = np.arange(len(rows))
    acc = [100.0 * row["Accuracy"] for row in rows]
    f1 = [100.0 * row["Macro F1"] for row in rows]
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor="white")
    ax.set_facecolor("white")
    ax.barh(ys - .16, acc, height=.30, color="#46799e", label="Accuracy")
    ax.barh(ys + .16, f1, height=.30, color="#0b8479", label="Macro F1")
    ax.set_yticks(ys, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Official held-out test score (%)")
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    for i, (a, b) in enumerate(zip(acc, f1)):
        ax.text(a+.6, i-.16, f"{a:.2f}%", va="center", fontsize=8)
        ax.text(b+.6, i+.16, f"{b:.2f}%", va="center", fontsize=8)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_final(paths: dict[str, Path]) -> None:
    # The test tensors are already normalized with train-only statistics.
    x_test, y_test = load_split("test")
    if len(y_test) != TEST_SIZE or x_test.shape != (TEST_SIZE, *INPUT_SHAPE):
        raise ValueError("Unexpected test split size or input contract.")

    rows = []
    reports = {}
    digests = {key: file_sha256(paths[key]) for key in MODEL_IDS}
    data_digests = {
        name: file_sha256(ROOT / "data" / "processed" / name)
        for name in ("X_test.npy", "y_test.npy")
    }
    for model_id in MODEL_IDS:
        print(f"\n[EVALUATING] {NAMES[model_id]} ({model_id}.keras) ...", flush=True)
        # predict() validates the (N,128,9) contract and loads with compile=False.
        p = predict(model_id, x_test)["probabilities"]
        score = evaluate(y_test, p, split="test")
        if score["n_samples"] != TEST_SIZE:
            raise RuntimeError("One model was evaluated on an unexpected sample count.")
        score["model_id"] = model_id
        score["checkpoint_sha256"] = digests[model_id]
        reports[model_id] = score
        rows.append({
            "Model": NAMES[model_id],
            "Model ID": model_id,
            "Split": "test",
            "Samples": TEST_SIZE,
            "Accuracy": score["accuracy"],
            "Precision Macro": score["precision_macro"],
            "Recall Macro": score["recall_macro"],
            "F1 Macro": score["f1_macro"],
            "Checkpoint SHA256": digests[model_id],
        })
        print(f"  Accuracy = {score['accuracy']:.4%} | Macro F1 = {score['f1_macro']:.4%}")

    # Save after ALL four evaluations succeed, so no incomplete comparison.
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    for model_id, report in reports.items():
        (OUT_DIR / f"metrics_{model_id}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    with (OUT_DIR / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT_DIR / "manifest.json").write_text(json.dumps({
        "purpose": "One-time evaluation of four frozen trained checkpoints",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": "test",
        "n_samples": TEST_SIZE,
        "input_shape": list(INPUT_SHAPE),
        "num_classes": NUM_CLASSES,
        "source_files_sha256": data_digests,
        "checkpoint_files_sha256": digests,
        "normalization": "Already applied by shared train-fitted preprocessing",
        "note": "No training or hyperparameter selection performed on test data.",
    }, indent=2), encoding="utf-8")
    save_chart(rows, OUT_DIR / "comparison.png")
    print("\nFINAL TEST SUMMARY (frozen checkpoints)")
    for row in rows:
        print(f"  {row['Model']:<22} Accuracy={row['Accuracy']:.2%}  Macro F1={row['F1 Macro']:.2%}")
    print(f"\n[SAVED] {OUT_DIR / 'comparison.csv'}")
    print(f"[SAVED] {OUT_DIR / 'comparison.png'}")
    print(f"[SAVED] {OUT_DIR / 'manifest.json'}")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check frozen checkpoints and test-file readiness")
    mode.add_argument("--run", action="store_true", help="Perform the one-time official test evaluation")
    args = cli.parse_args()
    paths = check_readiness()
    if args.check:
        print("READY: 4 saved model checkpoints and 2 processed test arrays found.")
        print(f"Test shape: ({TEST_SIZE}, {INPUT_SHAPE[0]}, {INPUT_SHAPE[1]}); "
              f"labels: ({TEST_SIZE},)")
        print("No training or test predictions executed.")
    else:
        run_final(paths)


if __name__ == "__main__":
    main()
