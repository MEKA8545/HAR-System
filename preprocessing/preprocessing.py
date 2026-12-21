
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# =====================================
# 1. Configuration
# =====================================

DATA_DIR = Path("data/raw/UCI HAR Dataset")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_CLASSES = 6

CHANNELS = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z"
]

LABELS = {
    0: "Walking",
    1: "Walking Upstairs",
    2: "Walking Downstairs",
    3: "Sitting",
    4: "Standing",
    5: "Laying"
}


# =====================================
# 2. Load Sensor Signals
# =====================================

def load_signals(split):
    signals = []

    for channel in CHANNELS:
        file_path = (
            DATA_DIR / split /
            "Inertial Signals" /
            f"{channel}_{split}.txt"
        )

        data = np.loadtxt(
            file_path,
            dtype=np.float32
        )

        assert data.ndim == 2
        assert data.shape[1] == 128

        signals.append(data)

    # (Samples, 128, 9)
    return np.stack(signals, axis=-1)


# =====================================
# 3. Load Labels and Subjects
# =====================================

def load_metadata(split):

    y = np.loadtxt(
        DATA_DIR / split / f"y_{split}.txt",
        dtype=np.int64
    ) - 1

    subjects = np.loadtxt(
        DATA_DIR / split / f"subject_{split}.txt",
        dtype=np.int64
    )

    return y, subjects


print("=== LOADING DATA ===")

X_original = load_signals("train")
y_original, subjects_original = load_metadata("train")

X_test = load_signals("test")
y_test, subjects_test = load_metadata("test")

assert len(X_original) == len(y_original) == len(subjects_original)
assert len(X_test) == len(y_test) == len(subjects_test)

assert np.isfinite(X_original).all()
assert np.isfinite(X_test).all()

print("Original Train:", X_original.shape)
print("Original Test:", X_test.shape)


# =====================================
# 4. Subject-Wise Train/Validation Split
# =====================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=4 / 21,
    random_state=SEED
)

train_idx, val_idx = next(
    splitter.split(
        X_original,
        y_original,
        groups=subjects_original
    )
)

X_train = X_original[train_idx]
X_val = X_original[val_idx]

y_train = y_original[train_idx]
y_val = y_original[val_idx]

subject_train = subjects_original[train_idx]
subject_val = subjects_original[val_idx]

train_subject_ids = np.unique(subject_train)
val_subject_ids = np.unique(subject_val)
test_subject_ids = np.unique(subjects_test)

# Verify no subject overlaps
assert not (
    set(train_subject_ids) & set(val_subject_ids)
)

assert not (
    set(train_subject_ids) & set(test_subject_ids)
)

assert not (
    set(val_subject_ids) & set(test_subject_ids)
)

assert len(train_subject_ids) == 17
assert len(val_subject_ids) == 4

for y in [y_train, y_val, y_test]:
    assert set(np.unique(y)) == set(range(NUM_CLASSES))

print("\n=== SPLIT RESULTS ===")

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

print("Train Subjects:", train_subject_ids)
print("Validation Subjects:", val_subject_ids)


# =====================================
# 5. Normalization
# =====================================

# Mean and standard deviation for each
# channel, using TRAINING data only

mean = X_train.mean(
    axis=(0, 1),
    keepdims=True,
    dtype=np.float64
)

std = X_train.std(
    axis=(0, 1),
    keepdims=True,
    dtype=np.float64
)

# Prevent division by zero
std = np.where(std < 1e-8, 1.0, std)

# Apply the SAME normalization
X_train = ((X_train - mean) / std).astype(np.float32)
X_val = ((X_val - mean) / std).astype(np.float32)
X_test = ((X_test - mean) / std).astype(np.float32)

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()
assert np.isfinite(X_test).all()

print("\n=== NORMALIZATION ===")

for name, m, s in zip(
    CHANNELS,
    mean.reshape(-1),
    std.reshape(-1)
):
    print(f"{name:15s} Mean={m:10.5f} Std={s:10.5f}")

print("\nNormalized Train Mean:",
      X_train.mean(axis=(0, 1)).round(4))

print("Normalized Train Std:",
      X_train.std(axis=(0, 1)).round(4))


# =====================================
# 6. Save Processed Arrays
# =====================================

arrays = {
    "X_train": X_train,
    "X_val": X_val,
    "X_test": X_test,
    "y_train": y_train,
    "y_val": y_val,
    "y_test": y_test,
    "subject_train": subject_train,
    "subject_val": subject_val,
    "subject_test": subjects_test
}

for name, array in arrays.items():
    np.save(OUTPUT_DIR / f"{name}.npy", array)

np.savez(
    OUTPUT_DIR / "normalization.npz",
    mean=mean.reshape(-1).astype(np.float32),
    std=std.reshape(-1).astype(np.float32)
)

with open(
    OUTPUT_DIR / "label_mapping.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(LABELS, f, indent=4)

config = {
    "seed": SEED,
    "dataset": "UCI HAR Using Smartphones",
    "input_shape": [128, 9],
    "channels": CHANNELS,
    "normalization": "per-channel z-score",
    "normalization_fit": "training only",
    "train_subjects": train_subject_ids.tolist(),
    "val_subjects": val_subject_ids.tolist(),
    "test_subjects": test_subject_ids.tolist(),
    "train_samples": len(X_train),
    "val_samples": len(X_val),
    "test_samples": len(X_test)
}

with open(
    OUTPUT_DIR / "preprocessing_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(config, f, indent=4)


# =====================================
# 7. Final Validation
# =====================================

assert X_train.shape == (5879, 128, 9)
assert X_val.shape == (1473, 128, 9)
assert X_test.shape == (2947, 128, 9)

assert X_train.dtype == np.float32
assert X_val.dtype == np.float32
assert X_test.dtype == np.float32

print("\n=== PREPROCESSING COMPLETED ===")
print("All files saved to:", OUTPUT_DIR.resolve())

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)
