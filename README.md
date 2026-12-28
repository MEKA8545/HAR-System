# HAR Studio — Human Activity Recognition

**Machine Learning Practical Project | Computer Systems, Ain Shams University | 5-member team**

HAR Studio classifies **six human activities** using smartphone accelerometer and gyroscope time-series data. We implemented and evaluated four deep-learning models: **CNN, LSTM, CNN-LSTM, and Improved CNN-BiLSTM**. A Windows **Tkinter desktop GUI** demonstrates real predictions from saved Keras models.

### Watch the demo video

A recorded walkthrough is included in the **submitted ZIP** at **[`Demo/HAR_GUI_Demo.mp4`](Demo/HAR_GUI_Demo.mp4)**. After extracting the archive, open the `Demo` folder and **double-click `HAR_GUI_Demo.mp4`** to play it in Windows Media Player or another MP4 video player. The demo is optional to watch; the project can also be run using the instructions below.

## 1. Run the submitted project (Windows)

**Recommended:** Extract the supplied **`HAR-System-Final-Submission.zip` into a new, empty folder**. This ZIP includes the four trained models, the preprocessed data, evaluation results and documentation. Install Python **3.11** (standard Windows installer with Tkinter) before continuing. Do not use an earlier `HAR-Submission-Final-Check` or `HAR_Submission_Verify` folder: those were temporary tests, not the delivered archive.

Open **PowerShell in the newly extracted project's root folder** (you must see `README.md`, `requirements.txt` and `run_gui.bat` there). Run each command **separately**:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m gui.app
```

The application opens as a desktop window; **no web server, browser, hardware sensor, or retraining is needed**. The first dependency installation downloads packages, including TensorFlow, and requires an internet connection. Subsequent runs do not need to reinstall packages.

**If `py -3.11 -m venv .venv` says `Permission denied`:** a `.venv` directory may already exist or be in use. **Do not overwrite an active virtual environment**. Instead extract the ZIP into a **different empty folder**, then repeat the three commands there.

**If you see `SyntaxError: source code string cannot contain null bytes`:** you are probably running a corrupted **old** extracted submission. Extract the supplied **final ZIP** into a new empty folder; the final archive was verified to contain no such bytes.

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

## 4. Experiments and results — Validation vs. Final Test

**IMPORTANT: The GUI shows VALIDATION results, not FINAL TEST results. These are two different, subject-disjoint datasets. The numbers are not contradictory.**

- **Validation (1,473 windows, 4 subjects):** used to compare experiments and select model settings during development. These are the approximately 96–99% accuracy values displayed in **Overview** and **Model Comparison** in the desktop GUI.
- **Final held-out test (2,947 windows, 9 different subjects):** evaluated once on four frozen trained checkpoints to report generalization to unseen people. These are the approximately 90–93% accuracy values in the final evaluation report. The GUI intentionally does not load the official test split.

| Model | Validation accuracy | Validation macro F1 | Final test accuracy | Final test macro F1 |
|---|---:|---:|---:|---:|
| CNN baseline | 97.42% | 97.47% | **92.50%** | **92.57%** |
| LSTM baseline | 97.35% | 97.39% | 89.68% | 89.60% |
| CNN-LSTM | 96.20% | 96.28% | 91.79% | 91.88% |
| Improved CNN-BiLSTM | **98.51%** | **98.55%** | 91.65% | 91.77% |

**Why is validation performance higher?** The models were evaluated on different, unseen subjects. Performance can change between subject groups, and the validation set was also used during model development. The difference by itself is **not proof of a bug or data leakage**.

**Main finding:** Improved CNN-BiLSTM led on validation macro F1, whereas the simpler CNN baseline achieved the highest **final test macro F1**. We report both honestly; we do not replace the held-out test result with the higher validation score.

**Evidence:** Validation scores come from `results/{cnn,lstm,cnn_lstm,improved}/metrics_val.json` (each records `split: val`). Final test scores come from `results/final_test/comparison.csv` (`Split: test`), with additional reports, checkpoint hashes and methodology in `docs/FINAL_EVALUATION.md`. Learning curves and validation confusion matrices are in `results/<model_id>/`. **See [Final Evaluation and Experiment Analysis](docs/FINAL_EVALUATION.md) for a complete validation-versus-test table, parameter counts, confusion matrix interpretation, training and validation accuracy/loss curves, and per-model figures.**

**For the examiner:** To reproduce the numbers shown on the GUI, open **Model Comparison**. To inspect final generalization results, open `results/final_test/comparison.csv` and `docs/FINAL_EVALUATION.md`. These are deliberately separate evaluations.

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
