
# DISCUSSION NOTE: Path creates platform-independent file paths; json saves reproducible metadata.
from pathlib import Path
import json

import numpy as np
import pandas as pd
# DISCUSSION NOTE: GroupShuffleSplit keeps all windows of the same person together.
from sklearn.model_selection import GroupShuffleSplit


# =====================================
# 1. Configuration
# =====================================

# STEP 1 — Paths: raw files are inputs; processed files are model-ready outputs.
DATA_DIR = Path("data/raw/UCI HAR Dataset")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# DISCUSSION NOTE: A fixed seed reproduces the SAME person-level validation split.
SEED = 42
NUM_CLASSES = 6

# STEP 2 — The channel ordering is part of the model contract: 3 total accel, 3 body accel, 3 gyroscope.
# A mismatched order would silently change what each feature means to every model.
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

# Original UCI IDs are 1–6. Our model uses zero-based IDs 0–5.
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

# STEP 3 — Read nine (samples, 128) matrices, stack into (samples, 128, 9).
# 'split' is 'train' or 'test' from the official UCI dataset.
def load_signals(split):
    signals = []

    # Every sensor text file has 128 time readings per window; order must match CHANNELS.
    for channel in CHANNELS:
        file_path = (
            DATA_DIR / split /
            "Inertial Signals" /
            f"{channel}_{split}.txt"
        )

        # float32 keeps neural-network inputs compact and compatible with Keras.
        data = np.loadtxt(
            file_path,
            dtype=np.float32
        )

        assert data.ndim == 2
        assert data.shape[1] == 128

        signals.append(data)

    # (Samples, 128, 9)
    # axis=-1 makes sensor CHANNELS the last dimension; time stays in the middle.
    return np.stack(signals, axis=-1)


# =====================================
# 3. Load Labels and Subjects
# =====================================

# STEP 4 — Labels identify the activity; subject IDs identify the person who performed it.
def load_metadata(split):

    # Subtract 1 to convert UCI labels 1..6 to our softmax class indices 0..5.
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

# IMPORTANT: The official 'train' partition still contains 21 subjects; we split it again.
X_original = load_signals("train")
y_original, subjects_original = load_metadata("train")

# Hold out the official nine-subject test partition until final evaluation.
X_test = load_signals("test")
y_test, subjects_test = load_metadata("test")

assert len(X_original) == len(y_original) == len(subjects_original)
assert len(X_test) == len(y_test) == len(subjects_test)

# These assertions stop preprocessing if the sensor readings contain NaN or infinity.
assert np.isfinite(X_original).all()
assert np.isfinite(X_test).all()

print("Original Train:", X_original.shape)
print("Original Test:", X_test.shape)


# =====================================
# 4. Subject-Wise Train/Validation Split
# =====================================

# STEP 5 — 4 of the 21 official train subjects become VALIDATION subjects.
# GroupShuffleSplit splits by PERSON, not by individual overlapping time windows.
# This reduces leakage and tests generalization to previously unseen people.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=4 / 21,
    random_state=SEED
)

# The returned indices refer to ROWS; group separation is enforced using subject IDs.
train_idx, val_idx = next(
    splitter.split(
        X_original,
        y_original,
        groups=subjects_original
    )
)

# Apply identical indices to X, y, and subject IDs; otherwise features/labels misalign.
X_train = X_original[train_idx]
X_val = X_original[val_idx]

y_train = y_original[train_idx]
y_val = y_original[val_idx]

subject_train = subjects_original[train_idx]
subject_val = subjects_original[val_idx]

# Unique IDs let us verify person-disjoint train/validation/test subsets.
train_subject_ids = np.unique(subject_train)
val_subject_ids = np.unique(subject_val)
test_subject_ids = np.unique(subjects_test)

# Verify no subject overlaps
# LEAKAGE CHECK — An individual person must never appear in two partitions.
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

# Every partition must still include all six activity classes.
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

# STEP 6 — Train-only Z-score: mean/std are learned from TRAINING examples only.
# axis=(0,1) averages across windows and time, leaving ONE statistic per sensor.
# keepdims=True yields (1,1,9), so NumPy broadcasts over (N,128,9).
# float64 accumulation improves numerical accuracy of the statistics.
mean = X_train.mean(
    axis=(0, 1),
    keepdims=True,
    dtype=np.float64
)

# A separate standard deviation is calculated for each of the nine channels.
std = X_train.std(
    axis=(0, 1),
    keepdims=True,
    dtype=np.float64
)

# Prevent division by zero
# Avoid division by (near) zero if a channel is nearly constant.
std = np.where(std < 1e-8, 1.0, std)

# Apply the SAME normalization
# IMPORTANT: Apply the SAME train-fitted transform to train, validation and test.
# Never fit normalization on validation/test; that would introduce data leakage.
X_train = ((X_train - mean) / std).astype(np.float32)
X_val = ((X_val - mean) / std).astype(np.float32)
X_test = ((X_test - mean) / std).astype(np.float32)

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()
assert np.isfinite(X_test).all()

print("\n=== NORMALIZATION ===")

# Print sensor-wise mean/std so the transformation can be explained and checked.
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

# STEP 7 — Save aligned X, y and subject ID arrays in NumPy format.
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

# One .npy per split and data type; training scripts load these without rebuilding data.
for name, array in arrays.items():
    np.save(OUTPUT_DIR / f"{name}.npy", array)

# Save training mean/std for future inference on new RAW compatible sensor windows.
# Already-normalized samples must NOT be normalized a second time.
np.savez(
    OUTPUT_DIR / "normalization.npz",
    mean=mean.reshape(-1).astype(np.float32),
    std=std.reshape(-1).astype(np.float32)
)

# Save class names as JSON so UI labels match model output indices.
with open(
    OUTPUT_DIR / "label_mapping.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(LABELS, f, indent=4)

# Reproducibility metadata records exact split members, shapes, channels and method.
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

# STEP 8 — Final contract checks; shapes are specific to our frozen split (seed 42).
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
