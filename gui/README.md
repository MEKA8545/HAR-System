# HAR Studio — Tkinter Desktop Application

A lightweight **native Windows GUI**, built with standard-library Tkinter / ttk and embedded Matplotlib charts. No browser, web server, or Streamlit is required.

## How to run (Windows, PyCharm)

From the HAR-System repository root with your Python 3.11 virtual environment active:

```powershell
git status
git pull --ff-only origin integration/final-models
python -m gui.app
```

An independent **HAR Studio** window will open. You can also **double-click `run_gui.bat`** in the project folder on Windows for a one-click demo launcher (it uses `.venv` when present). For installation problems:

```powershell
python -m pip install -r requirements.txt
python -m unittest tests.gui_smoke_test -v
```

Tkinter ships with a standard Windows Python installation. Check with `python -m tkinter` if a Tcl/Tk installation error appears.

## What you get

- **Overview** — 4 compact statistics cards, actual validation model performance, checkpoint availability, and pipeline diagram.
- **Predict Activity** — select model, filter by actual class, pick a real normalized validation window, and run prediction; inspect its six probabilities and time-series signals.
- **Compare all models** — run every saved model on **exactly the same window** and see which predictions match ground truth.
- **Model Comparison** — live validation accuracy, macro F1, macro precision, size, confusion matrices and saved training curves. The interface never mixes test metrics into its leaderboard.
- **Dataset Explorer** — real train and validation class distribution, example sensor signals and leakage-safe preprocessing explanation.
- **About the Project** — academic methods and limitations ready for the course discussion.

## Local inputs

The Git repo deliberately excludes the large data and trained weights. Your computer must have:

- `saved_models/lstm.keras`, `cnn_lstm.keras`, `improved.keras` and eventually `cnn.keras`; the UI dynamically detects available models.
- `data/processed/X_val.npy`, `y_val.npy` to run predictions; `X_train.npy`, `y_train.npy` for Dataset Explorer.
- `results/<model_id>/metrics_val.json` and optionally `history.csv`, `config.json` for genuine validation metrics and charts.

**Do not delete these local files when pulling code.** Do not use `git clean -fd` or `git reset --hard` to prepare the GUI.

## Scientific integrity

The application only loads train and validation tensors and **does not access official test samples**. It is an offline inference demo of the UCI HAR nine-channel inertial windows (128 time steps at 50 Hz, 2.56s each). Model confidence is a per-window softmax probability, not dataset accuracy. All labels and charts are generated from real local outputs. A model without a saved checkpoint is marked pending rather than simulated.

## Demo plan

1. Run `python -m gui.app` — no model retraining.
2. Show Overview and the validation leaderboard.
3. Open Predict Activity, filter by class (e.g. Walking Upstairs), choose a model and click Predict.
4. Click Compare all models and discuss agreement/disagreement using the *same* sample.
5. Show Model Comparison confusion matrices and training curves.
6. Open Dataset Explorer to explain the subject-based split and normalization.
7. Describe separately how final held-out test evaluation will be reported once all model settings are frozen.

## Tests

```powershell
python -m unittest tests.gui_smoke_test -v
python -m tests.smoke_test
```

The desktop window itself can also be tested via a display-enabled environment with `tests.gui_app_smoke_test`.

Files: `gui/app.py` contains the native interface, `gui/core.py` handles validation-only data, `gui/desktop_charts.py` creates light-theme charts, and `training/inference.py` performs shared validated Keras inference.
