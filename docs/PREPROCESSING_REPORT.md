# HAR — EDA and Preprocessing Report

**Owner:** Member 1 (EDA, preprocessing; later GUI/integration)  
**Data source:** [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)  
**Implementation:** `preprocessing/eda.py`, `preprocessing/preprocessing.py`  
**Input representation:** multivariate time-series, 128 steps × 9 inertial channels

## 1. Problem and data
Predict one of six human activities using accelerometer and gyroscope recordings. The original dataset contains 10,299 pre-windowed samples from 30 subjects, each window containing 128 time steps at 50 Hz (2.56 seconds), with 50% overlap. We use the **Inertial Signals** files rather than the pre-engineered 561 features, to preserve temporal structure for Conv1D/LSTM.

The channel order (fixed in `config/project.json` and `docs/DATA_CONTRACT.md`) is:
`total_acc_x, total_acc_y, total_acc_z, body_acc_x, body_acc_y, body_acc_z, body_gyro_x, body_gyro_y, body_gyro_z`.

Labels are converted from the UCI IDs 1–6 to 0–5: Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying.

## 2. Initial EDA results (original data)
| Class (original ID) | Train samples | Test samples |
|---|---:|---:|
| Walking (1) | 1,226 | 496 |
| Walking Upstairs (2) | 1,073 | 471 |
| Walking Downstairs (3) | 986 | 420 |
| Sitting (4) | 1,286 | 491 |
| Standing (5) | 1,374 | 532 |
| Laying (6) | 1,407 | 537 |
| **Total** | **7,352** | **2,947** |

Original train/test subjects: 21 / 9, with no overlap. All nine signal files aligned: train `(7352,128)` per channel, test `(2947,128)`. Stacking produced `(7352,128,9)` and `(2947,128,9)`. No NaN or infinity values were detected in loaded signals. The dataset is relatively balanced, although individual class sizes differ.

### Representative signal plots
- [Walking](../results/eda/walking.png): relatively large fluctuations in body acceleration and angular velocity.
- [Standing](../results/eda/standing.png): much smaller fluctuations.
- [Sitting](../results/eda/sitting.png): early transient movement followed by more stable values in the selected window.

These are **single-window examples**, not class-level guarantees. Do not infer a definite sitting-down transition from a single plot.

### Body acceleration RMS (over the three body acceleration channels)
For each window, `RMS = sqrt(mean_t(body_acc_x[t]^2 + body_acc_y[t]^2 + body_acc_z[t]^2))`.

| Activity | Count | Mean RMS (g) | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| Laying | 1,407 | 0.0317 | 0.0649 | 0.0049 | 0.6012 |
| Sitting | 1,286 | 0.0237 | 0.0382 | 0.0048 | 0.3104 |
| Standing | 1,374 | 0.0222 | 0.0250 | 0.0049 | 0.2966 |
| Walking | 1,226 | 0.3161 | 0.0506 | 0.1822 | 0.4820 |
| Walking Downstairs | 986 | 0.4458 | 0.0763 | 0.2504 | 0.7491 |
| Walking Upstairs | 1,073 | 0.3498 | 0.0542 | 0.2151 | 0.5047 |

[Activity RMS boxplot](../results/eda/activity_rms_boxplot.png). Dynamic activities have markedly higher typical body acceleration RMS than static activities. Sitting and standing RMS overlap, so RMS alone will not reliably separate all six classes. High RMS points in static activities were **not removed**; they require further inspection before any cleaning decision.

## 3. Group-safe split
Keep the UCI official test subjects held out. Within the original 21 training subjects, use `GroupShuffleSplit(n_splits=1, test_size=4/21, random_state=42)` so windows from one person never cross training and validation. Subject IDs were verified disjoint.

| Split | Samples | Subjects | IDs |
|---|---:|---:|---|
| Training | 5,879 | 17 | 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 26, 28, 29, 30 |
| Validation | 1,473 | 4 | 1, 3, 25, 27 |
| Testing | 2,947 | 9 | Original official test subjects; see generated config |

Every split contains all six activity labels. The subject split matters because overlapping windows and movement patterns from one person can otherwise leak across train/validation. Test is reserved for final evaluation, not architecture or hyperparameter selection.

## 4. Normalization
The pipeline calculates a separate `mean` and `std` per sensor channel over **training samples and their time steps only**, `axis=(0,1)`, with float64 accumulation. Standard deviation < 1e-8 is replaced by 1. Then all three splits are transformed using **the same** training statistics and stored as float32.

Recorded pre-normalization training channel statistics:

| Channel | Mean | Std |
|---|---:|---:|
| total_acc_x | 0.80092 | 0.41795 |
| total_acc_y | 0.03260 | 0.38994 |
| total_acc_z | 0.07743 | 0.36777 |
| body_acc_x | -0.00056 | 0.20056 |
| body_acc_y | -0.00024 | 0.12260 |
| body_acc_z | -0.00030 | 0.10891 |
| body_gyro_x | 0.00047 | 0.40891 |
| body_gyro_y | -0.00092 | 0.39020 |
| body_gyro_z | -0.00091 | 0.26372 |

Normalized training channel means were approximately 0 and stds approximately 1 (printed values 0.9994–0.9999 reflect float32 rounding/accumulation). We do not re-fit on validation or testing, normalize each window independently or normalize preprocessed arrays a second time.

## 5. Generated files (local only)
After running the pipeline, `data/processed/` contains:

```
X_train.npy   X_val.npy   X_test.npy
y_train.npy   y_val.npy   y_test.npy
subject_train.npy subject_val.npy subject_test.npy
normalization.npz
label_mapping.json
preprocessing_config.json
```

The nine signal arrays are stacked in the exact fixed channel order. Inputs have shape `(N,128,9)` and float32 dtype; labels are int64, shape `(N,)`, with IDs 0..5. Original raw data, processed arrays and model weights are **not committed** to GitHub.

## 6. Reproduce and verify
From repository root with Python 3.11 and installed `requirements.txt`:

```powershell
python -m preprocessing.eda
python -m preprocessing.preprocessing
python -m tests.smoke_test
python -c "from training.data import load_split; [(lambda x,y: print(s, x.shape, y.shape))(*load_split(s)) for s in ['train','val','test']]"
```

Verified local outputs:
```
train (5879, 128, 9) (5879,)
val (1473, 128, 9) (1473,)
test (2947, 128, 9) (2947,)
```

This validates the shape/label compatibility with the team's shared loader, **not** any trained-model performance. For strict reproducibility across machines, preserve the source dataset version and record SHA256 hashes of raw and output artifacts in a future handoff; hashes have not yet been recorded.

## 7. Handoff and limitations
- Members 2–5 should use the **same processed arrays**, frozen subject split, channel ordering and label mapping; do not independently reshuffle.
- Share data through a private team channel if teammates cannot regenerate it; or each teammate can download UCI HAR and run the same code.
- The next steps are baseline model development, test-set isolation during tuning, common evaluation and error analysis.
- The dashboard/integration work remains open under Issue #1; the preprocessing milestone can be merged earlier.
- No neural-network training or test metrics are claimed in this report.
