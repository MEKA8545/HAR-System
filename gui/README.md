# HAR Intelligence — Interactive Demo

**Streamlit dashboard** for the Human Activity Recognition course project.

## First-time setup (Windows / PyCharm)

Run from the repository root with the Python 3.11 virtual environment active:

```powershell
git pull --ff-only origin integration/final-models
python -m pip install -r requirements.txt
python -m tests.smoke_test
python -m unittest tests.gui_smoke_test -v
python -m streamlit run gui/app.py
```

The app normally opens a browser automatically. If not, open `http://localhost:8501`.

### Required local files

The GUI does **not** train models. Models and processed arrays are deliberately excluded from Git.

- `data/processed/X_val.npy`, `data/processed/y_val.npy`: normalized validation windows and labels.
- `data/processed/X_train.npy`, `data/processed/y_train.npy`: training set for Dataset Explorer.
- `saved_models/lstm.keras`, `cnn_lstm.keras`, `improved.keras`: trained checkpoints already produced by the team. `cnn.keras` is optional until the CNN baseline arrives.
- `results/<id>/metrics_val.json`: **validation** summary saved by local training scripts. A missing file is shown as unavailable, not replaced with invented data.
- `results/<id>/history.csv`, `config.json`: optional artifacts for plots and model details.
- `data/processed/normalization.npz`: optional table of train-fitted channel mean/std.

**Do not run the test split for a live demo before model configurations are frozen.** The dashboard never calls `load_split("test")` and never uses `results/<id>/metrics.json` for the validation leaderboard.

## Pages

1. **Overview**: headline, live checkpoint availability, research KPIs, actual validation leaderboard and pipeline.
2. **Activity Prediction**:
   - Choose a validation activity and a window.
   - Observe real predictions, six probabilities, true label and confidence.
   - Click **Compare all available models on this exact window** to run the same window through every trained model.
   - Click **Find model disagreement** to select a real validation window on which models disagree. The selection is deliberately an illustrative example, not a performance estimate.
   - Inspect body acceleration, total acceleration and body gyroscope time-series traces.
   - Optionally upload an **already normalized** compatible numeric `.npy` window, with shape `(128, 9)` or `(N, 128, 9)`.
3. **Model Comparison**: validation Accuracy / Macro F1 / Macro Precision / Macro Recall, confusion matrices, per-class performance, model size, training curves and CSV download.
4. **Dataset Explorer**: training & validation class distribution, real normalized sensor signals, subject-safe split and training-fitted normalization statistics.
5. **Project & Methods**: architecture explanations, the scientific evaluation protocol and limitations.

## What the app does NOT claim

- This is **offline** activity recognition from pre-recorded inertial windows. It is not real-time motion capture, video classification, or smartphone-to-PC live sensing.
- The input is **not** raw sensor data. UCI HAR's exact nine channels are required in order: `total_acc_x/y/z`, `body_acc_x/y/z`, and `body_gyro_x/y/z`.
- The input must already have been transformed using the **same train-fitted per-channel mean/std**. Do not normalize a preprocessed window twice or treat arbitrary 3-axis phone data as valid input.
- Model confidence (maximum softmax probability for **one** window) is **not** validation accuracy (the fraction of correct predictions over a whole dataset).
- Initial visualization and ranking use the **1,473 held-out validation windows**, disjoint in subject IDs from the training split. The official **2,947-window test set** is reserved for final frozen-model evaluation.

## Suggested presentation flow

Overview → Dataset Explorer (show subject grouping and scaling) → Activity Prediction (select Walking Upstairs and predict) → Compare All (same window, different networks) → Find model disagreement (optional honest failure analysis) → Model Comparison (Macro F1, confusion matrix, training curves) → Project & Methods.

For the final project, run the test evaluation **once per frozen model** using the separate evaluation protocol and report those scores distinctly; do not replace the validation dashboard figures with a mixed-split leaderboard.

## Troubleshooting

- **No models found:** confirm files under `saved_models/` are named exactly `lstm.keras`, `cnn_lstm.keras`, `improved.keras`, or `cnn.keras`; these files are local and gitignored.
- **Validation files missing:** run preprocessing locally using `python -m preprocessing.preprocessing`.
- **TensorFlow / Keras loading errors:** install the pinned dependencies via `python -m pip install -r requirements.txt`.
- **CNN missing:** expected until the team uploads its model and trained checkpoint; the dashboard disables that choice rather than showing a mock result.
- **Graphs or metrics missing:** rerun the relevant model's training *only if necessary* or ensure its `metrics_val.json`/history files exist. Avoid overwriting saved checkpoints without making a backup.
- **Port already used:** run `python -m streamlit run gui/app.py --server.port 8502`.

### Implementation

- `gui/app.py` — routing, Streamlit controls, real demo workflows.
- `gui/visuals.py` — read-only model/metric readers and dark figures.
- `gui/theme.css` — custom navy/cyan/purple design system.
- `training/inference.py` — common model loading, window validation, inference.
- `.streamlit/config.toml` — default app theme.

All images and predictions in the running dashboard come from real local project outputs; no invented activity probabilities are rendered.
