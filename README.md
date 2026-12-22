# HAR Studio — Human Activity Recognition

**A deep learning course project** | 5-member team | Ain Shams University

Classifies **six everyday activities** from recorded smartphone accelerometer/gyroscope time series using CNN, LSTM, CNN-LSTM and an improved CNN-BiLSTM. The project includes leakage-safe preprocessing, shared validation, model comparison and a **native Tkinter desktop GUI**.

## Launch the desktop demo (Windows)

After checking out the integrated branch and preparing the local dataset and models:

```powershell
git switch integration/final-models
git pull --ff-only origin integration/final-models
python -m gui.app
```

Or just **double-click `run_gui.bat`** from the repository folder. This opens a Windows desktop window — **no browser or local web server**.

### What the interface includes

- **Overview:** dataset/architecture statistics and a validation leaderboard.
- **Predict Activity:** select a saved model and a preprocessed validation window; inspect actual predicted label, softmax confidence and all six class probabilities; visualize three-axis sensor traces.
- **Compare all models:** use *the same validation window* to compare real model predictions side by side.
- **Model Comparison:** accuracy, macro F1, macro precision, parameter counts, per-model confusion matrices and learning curves.
- **Dataset Explorer:** class distribution, subject-safe split and example time-series signals.
- **About the Project:** design decisions, limits and an academic presentation narrative.

Full GUI documentation: [gui/README.md](gui/README.md).

## Dataset & reproducibility

Source: [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

- 10,299 windows; 30 subjects; 6 activity classes.
- `X` shape: `(N,128,9)`, 50 Hz, 2.56-second windows.
- Channel order: `total_acc_x/y/z`, `body_acc_x/y/z`, `body_gyro_x/y/z`.
- Training 5,879 windows (17 subjects), validation 1,473 (4 subjects), original held-out test 2,947 (9 subjects).
- Train-fitted per-channel mean/std applied to other splits; no random window-level split across subjects.

Data and saved `.keras` weights stay local and are deliberately gitignored. See [data contract](docs/DATA_CONTRACT.md), [preprocessing report](docs/PREPROCESSING_REPORT.md) and [training protocol](docs/TRAINING_PROTOCOL.md).

## Model experiments

| Experiment | Model | Validation accuracy | Validation macro F1 |
|---|---|---:|---:|
| 1 | CNN baseline (Amr's reported validation run) | 97.42% | 97.47% |
| 2 | LSTM baseline | 97.35% | 97.39% |
| 3 | CNN-LSTM | 96.20% | 96.28% |
| 4 | Improved CNN-BiLSTM | 98.51% | 98.55% |

All four models have been successfully trained in the integration environment. Their trained `.keras` checkpoints remain **local-only** and are not included in Git. The validation scores above were used during model development and **are not final test accuracies**. The desktop GUI intentionally compares validation metrics only.

## Final held-out test evaluation

All four **frozen saved checkpoints** were tested on the same 2,947 original UCI HAR test windows on 22 December 2026. No retraining took place during this evaluation.

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| CNN baseline | **92.50%** | **92.57%** |
| LSTM baseline | 89.68% | 89.60% |
| CNN-LSTM | 91.79% | 91.88% |
| Improved CNN-BiLSTM | 91.65% | 91.77% |

The improved model led validation macro F1, while CNN achieved the highest final test macro F1. The final evaluation reports, figure, and checkpoint/data hashes are preserved locally in `results/final_test/`. For methodology and the exact one-time evaluation/recovery commands, see **[Final Evaluation Report](docs/FINAL_EVALUATION.md)**.

## Setup

Use Python 3.11 with a standard Windows Python install (including Tkinter):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tests.smoke_test
.\.venv\Scripts\python.exe -m unittest tests.gui_smoke_test -v
```

The GUI reads these local artifacts when available:

```text
data/processed/{X_train,y_train,X_val,y_val}.npy
saved_models/{lstm,cnn_lstm,improved,cnn}.keras
results/<model>/metrics_val.json
results/<model>/history.csv
results/<model>/config.json
```

If data/checkpoints are missing, the corresponding GUI views display their status instead of inventing predictions.

## Repo map

```text
config/              Shared constants and training settings
preprocessing/       EDA and subject-safe normalization
training/            Shared data loader and model inference
models/              CNN / LSTM / CNN-LSTM / improved CNN-BiLSTM
evaluation/          Shared classification metrics and comparisons
gui/                 Native Tkinter desktop app and clean charts
saved_models/        Local model files (not tracked)
data/                Local raw and processed arrays
results/             Training/validation artifacts
tests/               Contract and desktop UI smoke checks
docs/                Requirements, methods and team workflow
run_gui.bat          One-click Windows launcher
```

## Academic limitations

This is **offline sensor-based classification**, not video recognition or real-time sensor streaming. A confidence score describes one predicted probability distribution, not whole-model accuracy. The official test split is not accessed by the desktop dashboard.

The working integration branch is `integration/final-models`; merge to `main` only after verifying the final experiment outputs and the CNN baseline.
