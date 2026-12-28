"""Read-only HAR preprocessing integrity audit.

Run from repo root: python -m preprocessing.audit

Reconstructs the exact original subject split and train-only Z-score transformation
from raw UCI inertial signals. Never modifies raw/processed files, test reports,
trained checkpoints, or Git history. No model evaluation or tuning.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from training.data import ROOT, CONFIG

RAW = ROOT / "data" / "raw" / "UCI HAR Dataset"
PROCESSED = ROOT / "data" / "processed"
CHANNELS = list(CONFIG["channels"])
SEED = CONFIG["seed"]
SIZES = {"train": 5879, "val": 1473, "test": 2947}
EXPECTED_LABELS = [
    "Walking", "Walking Upstairs", "Walking Downstairs",
    "Sitting", "Standing", "Laying"
]


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(f"FAIL: {label}")
    print(f"[PASS] {label}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for piece in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def load_raw(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signals = [
        np.loadtxt(RAW / split / "Inertial Signals" / f"{name}_{split}.txt",
                   dtype=np.float32)
        for name in CHANNELS
    ]
    x = np.stack(signals, axis=-1)
    y = np.loadtxt(RAW / split / f"y_{split}.txt", dtype=np.int64) - 1
    groups = np.loadtxt(RAW / split / f"subject_{split}.txt", dtype=np.int64)
    return x, y, groups


def load_processed(name: str) -> np.ndarray:
    return np.load(PROCESSED / f"{name}.npy", allow_pickle=False)


def check_duplicates(split_data: dict) -> None:
    """Informational: similar/identical overlapping windows can be real."""
    fingerprints = {}
    for split, (x, _, _) in split_data.items():
        duplicates = 0
        for window in x:
            key = hashlib.sha256(np.ascontiguousarray(window).tobytes()).digest()
            if key in fingerprints:
                duplicates += 1
            else:
                fingerprints[key] = split
        print(f"[INFO] {split}: {duplicates} byte-identical normalized windows "
              "seen earlier across/within splits; do not delete automatically")


def main() -> None:
    print("HAR PREPROCESSING AUDIT — READ ONLY")
    check(CHANNELS == [
        "total_acc_x", "total_acc_y", "total_acc_z",
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z"
    ], "Canonical UCI sensor ordering")
    check(CONFIG["labels"] == EXPECTED_LABELS, "Exact class mapping")

    for p in (RAW / "train", RAW / "test", PROCESSED):
        check(p.is_dir(), f"Input directory exists: {p.relative_to(ROOT)}")

    x_original, y_original, s_original = load_raw("train")
    x_test_raw, y_test_raw, s_test_raw = load_raw("test")
    check(x_original.shape == (7352, 128, 9)
          and x_test_raw.shape == (2947, 128, 9), "Official raw shapes")
    check(np.isfinite(x_original).all() and np.isfinite(x_test_raw).all(),
          "Raw sensors finite")
    check(not (set(s_original) & set(s_test_raw)), "Official subjects disjoint")
    check(np.array_equal(np.unique(y_original), np.arange(6))
          and np.array_equal(np.unique(y_test_raw), np.arange(6)),
          "Official class IDs 0–5")

    splitter = GroupShuffleSplit(n_splits=1, test_size=4 / 21, random_state=SEED)
    train_idx, val_idx = next(splitter.split(x_original, y_original,
                                           groups=s_original))
    raw_splits = {
        "train": (x_original[train_idx], y_original[train_idx], s_original[train_idx]),
        "val": (x_original[val_idx], y_original[val_idx], s_original[val_idx]),
        "test": (x_test_raw, y_test_raw, s_test_raw),
    }
    all_groups = [set(groups) for _, _, groups in raw_splits.values()]
    check(not (all_groups[0] & all_groups[1])
          and not (all_groups[0] & all_groups[2])
          and not (all_groups[1] & all_groups[2]),
          "No person shared by Train / Validation / Test")
    check(tuple(len(groups) for groups in all_groups) == (17, 4, 9),
          "Correct subject counts 17 / 4 / 9")

    stats = np.load(PROCESSED / "normalization.npz", allow_pickle=False)
    expected_mean = raw_splits["train"][0].mean(
        axis=(0, 1), dtype=np.float64, keepdims=True)
    expected_std = raw_splits["train"][0].std(
        axis=(0, 1), dtype=np.float64, keepdims=True)
    expected_std = np.where(expected_std < 1e-8, 1.0, expected_std)
    saved_mean = stats["mean"]
    saved_std = stats["std"]
    check(saved_mean.shape == (9,) and saved_std.shape == (9,),
          "Saved normalization has nine per-channel parameters")
    check(np.allclose(saved_mean, expected_mean.reshape(-1), atol=1e-6, rtol=1e-5)
          and np.allclose(saved_std, expected_std.reshape(-1), atol=1e-6, rtol=1e-5),
          "Mean/Std fitted on original training subjects ONLY")

    processed = {}
    for split, (x_raw, y_raw, subjects_raw) in raw_splits.items():
        x = load_processed(f"X_{split}")
        y = load_processed(f"y_{split}")
        subjects = load_processed(f"subject_{split}")
        check(x.shape == (SIZES[split], 128, 9) and x.dtype == np.float32
              and y.shape == (SIZES[split],) and np.issubdtype(y.dtype, np.integer)
              and subjects.shape == (SIZES[split],),
              f"{split}: saved tensor shapes, labels and subjects")
        check(np.isfinite(x).all(), f"{split}: no NaN/Inf")
        check(np.array_equal(y, y_raw) and np.array_equal(subjects, subjects_raw),
              f"{split}: exact row alignment, IDs and labels")
        # Reconstruct from the raw source using the ORIGINAL float64 accumulation
        # before casting to float32, matching preprocessing/preprocessing.py.
        expected_x = ((x_raw - expected_mean) / expected_std).astype(np.float32)
        check(np.allclose(x, expected_x, atol=2e-6, rtol=2e-6),
              f"{split}: every channel and time step matches train-only Z-score")
        processed[split] = (x, y, subjects)
        counts = np.bincount(y, minlength=6)
        print(f"[INFO] {split}: per-class windows = {counts.tolist()}")

    check(np.allclose(processed["train"][0].mean(axis=(0, 1)), 0,
                      atol=5e-4), "Normalized training mean ≈ 0 per channel")
    check(np.allclose(processed["train"][0].std(axis=(0, 1)), 1,
                      atol=5e-3), "Normalized training std ≈ 1 per channel")

    mapping = json.loads((PROCESSED / "label_mapping.json").read_text(encoding="utf-8"))
    check([mapping[str(i)] for i in range(6)] == EXPECTED_LABELS,
          "Saved label mapping matches model outputs")
    cfg = json.loads((PROCESSED / "preprocessing_config.json").read_text(encoding="utf-8"))
    check(cfg["channels"] == CHANNELS
          and cfg["seed"] == SEED
          and cfg["normalization_fit"] == "training only"
          and all(cfg[f"{split}_subjects"] == sorted(map(int, np.unique(groups)))
                  for split, (_, _, groups) in raw_splits.items())
          and all(cfg[f"{split}_samples"] == SIZES[split] for split in SIZES),
          "Saved preprocessing configuration matches real processed arrays")

    report = ROOT / "results" / "final_test" / "manifest.json"
    if report.is_file():
        manifest = json.loads(report.read_text(encoding="utf-8"))
        hashes = manifest.get("source_files_sha256", {})
        check(all(sha256(PROCESSED / filename) == hashes.get(filename)
                  for filename in ("X_test.npy", "y_test.npy")),
              "The audited test tensors EXACTLY match the frozen final evaluation")
    else:
        print("[INFO] No final test manifest found; skipped historical hash check.")

    check_duplicates(processed)
    print("\nALL AUDIT CHECKS PASSED: preprocessing artifacts match the raw UCI "
          "data and the published subject-split/normalization algorithm.")
    print("This is an integrity result, not a guarantee of model generalization.")


if __name__ == "__main__":
    main()
