
# EDA (Exploratory Data Analysis) inspects the RAW dataset without altering it.
from pathlib import Path
import pandas as pd

# 1. Dataset location
# Raw UCI HAR root: original files should remain unchanged.
DATA_DIR = Path("data/raw/UCI HAR Dataset")

# 2. Read activity labels
# STEP 1 — Read mapping from original label IDs 1..6 to activity names.
# sep=r'\s+' means one-or-more whitespace separators; header=None means no header row.
activities = pd.read_csv(
    DATA_DIR / "activity_labels.txt",
    sep=r"\s+",
    header=None,
    names=["activity_id", "activity_name"]
)

# 3. Read training labels and subjects
# STEP 2 — Every window has one activity ID and one subject (person) ID.
y_train = pd.read_csv(
    DATA_DIR / "train/y_train.txt",
    header=None,
    names=["activity_id"]
)

subjects_train = pd.read_csv(
    DATA_DIR / "train/subject_train.txt",
    header=None,
    names=["subject_id"]
)

# 4. Read testing labels and subjects
# Official test partition comes with its own labels and subject IDs.
y_test = pd.read_csv(
    DATA_DIR / "test/y_test.txt",
    header=None,
    names=["activity_id"]
)

subjects_test = pd.read_csv(
    DATA_DIR / "test/subject_test.txt",
    header=None,
    names=["subject_id"]
)

# 5. Dataset summary
# STEP 3 — Summarize dimensions, subjects and class balance before training.
print("=== HAR DATASET SUMMARY ===")

print("\nActivity Mapping:")
print(activities.to_string(index=False))

print("\nTrain Samples:", len(y_train))
print("Test Samples:", len(y_test))

print("\nTrain Subjects:",
      subjects_train["subject_id"].nunique())

print("Test Subjects:",
      subjects_test["subject_id"].nunique())

# 6. Check subject leakage
# LEAKAGE CHECK — Official training people and testing people must not overlap.
train_ids = set(subjects_train["subject_id"])
test_ids = set(subjects_test["subject_id"])

print("\nCommon Subjects:", train_ids & test_ids)

# 7. Activity distribution
# Class counts help detect strong imbalance and inform macro-averaged evaluation.
print("\nTraining Activity Distribution:")
print(y_train["activity_id"].value_counts().sort_index())

print("\nTesting Activity Distribution:")
print(y_test["activity_id"].value_counts().sort_index())

# ==============================
# 8. Load Inertial Signals
# ==============================

import numpy as np

# STEP 4 — Nine time-series: total acceleration xyz, body acceleration xyz, gyro xyz.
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


# Read each channel as (N,128), then stack on axis=-1 into (N,128,9).
def load_signals(split):
    signals = []

    # Same order and row alignment across all nine channel files is essential.
    for channel in CHANNELS:
        file_path = (
            DATA_DIR / split /
            "Inertial Signals" /
            f"{channel}_{split}.txt"
        )

        data = np.loadtxt(file_path, dtype=np.float32)

        print(f"{channel}: {data.shape}")

        signals.append(data)

    # Axis -1 = last dimension: time remains the 128-sample second axis.
    X = np.stack(signals, axis=-1)

    return X


print("\n=== LOADING TRAINING SIGNALS ===")
X_train = load_signals("train")

print("\n=== LOADING TESTING SIGNALS ===")
X_test = load_signals("test")

print("\nFinal X_train shape:", X_train.shape)
print("Final X_test shape:", X_test.shape)

# Verify alignment with labels
# Verify signal windows and activity labels have matching row counts.
assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

# Check for NaN and Infinity
# Check missing/non-finite sensor readings before passing anything to models.
print("\nTrain NaNs:", np.isnan(X_train).sum())
print("Train Infs:", np.isinf(X_train).sum())

print("Test NaNs:", np.isnan(X_test).sum())
print("Test Infs:", np.isinf(X_test).sum())

# ==============================
# 9. Sensor Signal Visualization
# ==============================

import matplotlib.pyplot as plt

# Original UCI activity IDs
# STEP 5 — Choose representative activities for signal visualization (not all classes).
ACTIVITY_IDS = {
    "Walking": 1,
    "Sitting": 4,
    "Standing": 5
}

# Channel indices from our fixed CHANNELS list
# Channel indices 3–5 are body acceleration; 6–8 are angular velocity.
BODY_ACC = [3, 4, 5]
BODY_GYRO = [6, 7, 8]

# Time axis: 128 samples collected at 50 Hz
# Sampling frequency is 50 Hz: each step is 0.02 s, whole window 2.56 s.
time = np.arange(128) / 50.0

# Directory to save figures
FIGURES_DIR = Path("results/eda")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# Plot a SINGLE representative window per activity, not a class-average profile.
def plot_activity_signals(activity_name, activity_id):

    # Find training windows belonging to the activity
    # Find positions of windows whose TRUE label matches the activity ID.
    indices = np.where(
        y_train["activity_id"].to_numpy() == activity_id
    )[0]

    # Select one sample window
    sample_index = indices[0]
    # Shape (128,9): 128 timestamps and nine channels for one person-window.
    sample = X_train[sample_index]  # Shape: (128, 9)

    # Two vertically aligned subplots share the same time axis.
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True
    )

    # Plot body acceleration
    # 'zip' pairs the three channel indices with their X/Y/Z axis names.
    for channel_index, axis_name in zip(
        BODY_ACC, ["X", "Y", "Z"]
    ):
        axes[0].plot(
            time,
            sample[:, channel_index],
            label=f"Acc {axis_name}"
        )

    axes[0].set_title("Body Accelerometer")
    axes[0].set_ylabel("Acceleration (g)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Plot gyroscope
    for channel_index, axis_name in zip(
        BODY_GYRO, ["X", "Y", "Z"]
    ):
        axes[1].plot(
            time,
            sample[:, channel_index],
            label=f"Gyro {axis_name}"
        )

    axes[1].set_title("Body Gyroscope")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Angular velocity (rad/s)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        f"{activity_name} — Sample {sample_index}",
        fontsize=15
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR /
        f"{activity_name.lower()}.png"
    )

    # Save figure for offline evidence in the course discussion.
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {output_path}")


for name, activity_id in ACTIVITY_IDS.items():
    plot_activity_signals(name, activity_id)

# ==============================
# 10. Statistical EDA
# ==============================

# Extract body accelerometer channels
# STEP 6 — Statistical EDA: take body-acceleration XYZ from all training windows.
body_acc = X_train[:, :, 3:6]

# Magnitude of acceleration at each time step
# Euclidean magnitude per timestep = sqrt(ax² + ay² + az²).
acc_magnitude = np.linalg.norm(body_acc, axis=2)

# RMS of each window
# RMS summarizes the magnitude of movement across the 128 readings per window.
acc_rms = np.sqrt(
    np.mean(acc_magnitude ** 2, axis=1)
)

# Prepare statistics dataframe
# Combine each window's RMS with its ACTUAL activity label.
stats_df = pd.DataFrame({
    "activity_id": y_train["activity_id"].to_numpy(),
    "acc_rms": acc_rms
})

stats_df = stats_df.merge(
    activities,
    on="activity_id"
)

# Statistics for each activity
# Compare class-wise counts and RMS mean/std/min/max.
summary = stats_df.groupby("activity_name")["acc_rms"].agg(
    ["count", "mean", "std", "min", "max"]
)

print("\n=== ACTIVITY RMS STATISTICS ===")
print(summary.round(4))

# Boxplot
plt.figure(figsize=(12, 6))

# Boxplot shows spread/outliers; do NOT delete valid high-motion windows automatically.
stats_df.boxplot(
    column="acc_rms",
    by="activity_name",
    grid=False,
    rot=30
)

plt.title("Body Acceleration RMS by Activity")
plt.suptitle("")
plt.xlabel("Activity")
plt.ylabel("Acceleration RMS (g)")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "activity_rms_boxplot.png",
    dpi=150
)

plt.close()

