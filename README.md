# HAR System | Human Activity Recognition

Machine Learning course project — 5-member team.

Classify six human activities from smartphone accelerometer and gyroscope time-series using CNN, LSTM and hybrid CNN-LSTM networks. Compare a fourth improved architecture. An optional Streamlit dashboard and final integration are owned by the preprocessing lead (Member 1).

## Start here
1. Read [course requirements](docs/PROJECT_REQUIREMENTS.md), [team tasks](docs/TEAM_TASKS.md), [data contract](docs/DATA_CONTRACT.md), and [training protocol](docs/TRAINING_PROTOCOL.md).
2. Choose your assigned task in [Issues](https://github.com/MEKA8545/HAR-System/issues) and use its feature branch.
3. Install Python 3.11 and dependencies, then run the dummy-data smoke test below. Do not wait for the real dataset to write model code.
4. Use the same frozen subject-wise split, channel order, labels, normalization and evaluation code. Do not tune using test data.

## Setup (Windows PowerShell)
```powershell
git clone https://github.com/MEKA8545/HAR-System.git
cd HAR-System
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tests.smoke_test
```
On macOS/Linux use python3.11 -m venv .venv and .venv/bin/python instead.

## Dataset
[UCI HAR Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
30 subjects, 10,299 windows, 128 time steps, 9 inertial channels, 6 activities. Original train/test contain 7,352/2,947 windows; validation must be separated from training by subject.
Use the inertial signal files, not the engineered 561-feature tables. See [data instructions](data/README.md).

## Architecture and ownership
| Task | Branch | Folder |
|---|---|---|
| 1. EDA, preprocessing + final GUI/integration | feature/preprocessing | preprocessing/, gui/ |
| 2. CNN baseline | feature/cnn | models/cnn/ |
| 3. LSTM baseline | feature/lstm | models/lstm/ |
| 4. Proposed CNN-LSTM | feature/cnn-lstm | models/cnn_lstm/ |
| 5. Architecture improvement + comparison | feature/improvement | models/improved/ |

## Structure
```
config/          Shared constants and experiment defaults
data/            Raw and processed data (local; not committed)
preprocessing/   Dataset exploration and preprocessing
models/          Four independent architecture implementations
training/        Shared loader, dummy data and training conventions
evaluation/      Shared metrics and comparison
saved_models/    Local trained .keras models
results/         Per-model metrics, history and plots
gui/             Optional dashboard (after core work)
tests/           Shared smoke checks
docs/            Requirements, proposal, contracts and workflow
```

## Day-one dependencies
All members can design and smoke-test on dummy data immediately. Tasks 2–5 require Task 1's frozen data for real training. Task 5 additionally requires Task 4's agreed baseline architecture/configuration and its validation results for comparison, not necessarily its trained weights. Task 1 handles final integration after model outputs arrive. See [team tasks](docs/TEAM_TASKS.md).

## Status
Starter scaffold only — no real training, results, or finished GUI yet. Each member owns their implementation and design justification. Do not present dummy results as real.
