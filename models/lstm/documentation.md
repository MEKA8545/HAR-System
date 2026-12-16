# LSTM-Only Baseline (`lstm`) — Documentation

## 1. Architecture Rationale & Design Decisions
- **Input**: `(128, 9)` multivariate time-series window (2.56 s at 50 Hz; 9 inertial channels per `DATA_CONTRACT.md`). Time order is preserved; no convolutional layers are used.
- **Stacked unidirectional LSTMs**:
  - Layer 1: `LSTM(64, return_sequences=True, dropout=0.2)` learns local recurrent transitions across all 128 steps.
  - Layer 2: `LSTM(32, return_sequences=False, dropout=0.2)` aggregates the sequence into a 32-dimensional window embedding from the final hidden state.
- **Why two layers (64 → 32)**: A single LSTM layer can model basic periodicity, but stacked layers allow hierarchical temporal features while keeping parameter count small (~33k) to reduce overfitting under subject-wise splits.
- **Standard vs. Bidirectional**: Standard unidirectional LSTM is selected for the baseline. Bidirectional LSTMs look ahead across the window and are reserved for Experiment 4 (improved model) so the effect of bidirectionality can be isolated cleanly.
- **Regularization**: Dropout (`0.2` inside each LSTM, `0.3` before output) and L2 (`1e-4`) on kernel/recurrent weights of LSTM and Dense layers.
- **Classification head**: `Dense(32, relu)` → `Dropout(0.3)` → `Dense(6, softmax)`.

## 2. Layer Shapes & Parameter Count
Run `python -m models.lstm.train --dummy` to print the live summary. Expected flow:

| Layer | Output Shape | Notes |
|---|---|---|
| `sensor_window` (Input) | `(None, 128, 9)` | float32 |
| `lstm_1` | `(None, 128, 64)` | `return_sequences=True`, dropout=0.2, L2=1e-4 |
| `lstm_2` | `(None, 32)` | `return_sequences=False`, dropout=0.2, L2=1e-4 |
| `dense_features` | `(None, 32)` | ReLU, L2=1e-4 |
| `head_dropout` | `(None, 32)` | Dropout=0.3 |
| `activity_probs` | `(None, 6)` | Softmax |

Trainable parameter count is recorded automatically in `results/lstm/config.json` (`trainable_parameters`).

## 3. Training Setup (Protocol Defaults)
- Seed: `42`
- Optimizer: Adam, `lr=0.001`
- Loss: `sparse_categorical_crossentropy`
- Batch size: `64`
- Max epochs: `50`
- EarlyStopping: monitor `val_loss`, patience `5`, `restore_best_weights=True`
- Checkpoint: `saved_models/lstm.keras` (best `val_loss`)
- Data: frozen subject-wise split from `data/processed/` (Task 1)

## 4. Run Commands (from repo root)
```bash
# 1) Dummy forward-pass + smoke training test (can run before Task 1 finishes)
python -m models.lstm.train --dummy

# 2) Shared repo smoke test
python -m tests.smoke_test

# 3) Real training + validation + final test evaluation
python -m models.lstm.train

# Optional: train/val only while freezing configurations
python -m models.lstm.train --skip-test