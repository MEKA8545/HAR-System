# HAR Studio — Human Activity Recognition

**Machine Learning Practical Project | Computer Systems, Ain Shams University | 5-member team**

HAR Studio classifies **six human activities** using smartphone accelerometer and gyroscope time-series data. We implemented and evaluated four deep-learning models: **CNN, LSTM, CNN-LSTM, and Improved CNN-BiLSTM**. A Windows **Tkinter desktop GUI** demonstrates real predictions from saved Keras models.

## 1. Run the submitted project (Windows)

**Recommended:** Download and extract the supplied **HAR_Submission ZIP**. It contains the trained models and preprocessed arrays required by the demo. Python **3.11** is required; the Python installation should include Tkinter.

Open **PowerShell in the extracted project's root folder** (the folder containing `requirements.txt` and `run_gui.bat`) and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m gui.app
```

The application opens as a desktop window; **no web server, browser, hardware sensor, or retraining is needed**.

**Next runs:** Double-click `run_gui.bat` in the project folder, or run `.\.venv\Scripts\python.exe -m gui.app` again.

### How to try the GUI

1. **Overview:** see the dataset overview and validation-model leaderboard.
2. **Predict Activity:** select a trained model and an actual validation window, then click Predict. See the predicted activity, true activity, softmax confidence, six class probabilities, and sensor plots.
3. **Compare All Models:** compare CNN, LSTM, CNN-LSTM and Improved CNN-BiLSTM on **the same validation window**.
4. **Model Comparison:** inspect validation accuracy/F1, confusion matrices, and learning curves.
5. **Dataset Explorer:** inspect class balance and example signals.

**Important:** The GUI uses preprocessed **training/validation** data for demonstration. It deliberately does **not** show or query official test windows. A prediction's **confidence is not dataset accuracy**.

## 2. Required files and troubleshooting

These should exist inside the extracted submission:

```text
HAR_Submission/
├── README.md
├── requirements.txt
├── run_gui.bat
├── config/
├── preprocessing/
├── training/
├── models/
├── evaluation/
├── gui/
├── tests/
├── docs/
├── results/
│   ├── cnn/
│   ├── lstm/
│   ├── cnn_lstm/
│   ├── improved/
│   └── final_test/
├── saved_models/
│   ├── cnn.keras
│   ├── lstm.keras
│   ├── cnn_lstm.keras
│   └── improved.keras
└── data/
    └── processed/
        ├── X_train.npy / y_train.npy
        ├── X_val.npy / y_val.npy
        ├── X_test.npy / y_test.npy
        ├── subject_train.npy / subject_val.npy / subject_test.npy
        ├── normalization.npz
        └── preprocessing_config.json / label_mapping.json
```

- **Models or dataset missing?** Use the **submitted ZIP**, not GitHub source alone. Git intentionally excludes `.keras` checkpoints and `.npy` datasets.
- **Import error?** Install dependencies with the exact Python interpreter shown above. Use Python 3.11.
- **Tkinter error?** Install a standard Python distribution with Tcl/Tk support.
- **TensorFlow oneDNN / CPU messages?** These are informational messages, not necessarily errors.
- **Windows launch issue?** Run from the project root using PowerShell, not from inside the `gui/` folder.

### Verify installation (optional)

```powershell
.\.venv\Scripts\python.exe -m tests.smoke_test
.\.venv\Scripts\python.exe -m unittest tests.gui_smoke_test -v
```

These are smoke tests. For the complete data integrity audit, first download the original raw UCI dataset as described below.

## 3. Dataset and preprocessing

**Dataset:** [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

- **30 subjects**, **10,299 windows**, **6 activities**: Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying.
- Each model input is a **128 × 9** float32 array: 128 time steps at 50 Hz (**2.56 seconds**) and nine channels (total acceleration X/Y/Z, body acceleration X/Y/Z, body gyroscope X/Y/Z).
- Original windows were prepared with **50% overlap** by the UCI dataset authors.
- **Training:** 5,879 windows from 17 subjects. **Validation:** 1,473 windows from 4 different subjects. **Official test:** 2,947 windows from 9 additional subjects.
- We used **subject-wise splitting** and fitted each channel's **Z-score mean/standard deviation on training data only**, applying the saved values to validation and test.
- `preprocessing/eda.py` inspects signals and class distributions and analyzes body-acceleration RMS; `preprocessing/preprocessing.py` produces the normalized arrays.

**To reproduce preprocessing from scratch (optional):** obtain the official UCI HAR dataset and extract it so `data/raw/UCI HAR Dataset/train/Inertial Signals/` and `data/raw/UCI HAR Dataset/test/Inertial Signals/` exist, along with the official label/subject files. From the project root:

```powershell
.\.venv\Scripts\python.exe -m preprocessing.eda
.\.venv\Scripts\python.exe -m preprocessing.preprocessing
.\.venv\Scripts\python.exe -m preprocessing.audit
```

The **submitted demo ZIP includes processed arrays but not the original raw UCI files**. Re-running preprocessing is **not required** to launch the GUI or test saved models.

## 4. Experiments and final results

Four trained models were evaluated against the **same official held-out test set of 2,947 windows**, with saved weights frozen before final evaluation.

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| CNN baseline | **92.50%** | **92.57%** |
| LSTM baseline | 89.68% | 89.60% |
| CNN-LSTM | 91.79% | 91.88% |
| Improved CNN-BiLSTM | 91.65% | 91.77% |

The improved architecture performed best on **validation macro F1**; the **CNN baseline** performed best on the **held-out test macro F1**. Results are reported as observed, not selectively optimized against test data.

See `results/final_test/comparison.csv`, `results/final_test/comparison.png`, and `docs/FINAL_EVALUATION.md`. Training histories, validation confusion matrices, model configurations, and figures are in `results/<model_id>/`.

## 5. Source code and technical documentation

| Path | Purpose |
|---|---|
| `preprocessing/` | Exploratory analysis, subject-wise splitting, Z-score normalization, integrity audit |
| `models/` | CNN, LSTM, CNN-LSTM, and improved CNN-BiLSTM architectures and training scripts |
| `training/` | Shared array loading and saved-model inference |
| `evaluation/` | Metrics and final evaluation |
| `gui/` | Tkinter desktop interface and plots |
| `results/` | Validation histories and the final held-out test results |
| `docs/DATA_CONTRACT.md` | Exact data shapes, channel order, labels and split rules |
| `docs/PREPROCESSING_REPORT.md` | EDA and preprocessing methodology |
| `docs/FINAL_EVALUATION.md` | Final results, procedure, limitations and provenance |
| `docs/TRAINING_PROTOCOL.md` | Experimental conventions |
| `docs/PROJECT_REQUIREMENTS.md` | Mapping to the course's required experiments |

**Source repository (final integrated branch):** https://github.com/MEKA8545/HAR-System/tree/integration/final-models

## Scope and limitations

This is **offline, sensor-based activity classification**, not a real-time phone application or video recognition system. The GUI performs inference using previously trained weights and already-normalized UCI HAR validation windows. Source-only GitHub checkouts **cannot run the full prediction demo without the model and processed-data artifacts supplied separately**.
