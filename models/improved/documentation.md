# Improved Model (Experiment 4): CNN-BiLSTM Architecture

## 1. Objective & Design Rationale
This model implements **Experiment 4** for the Human Activity Recognition (HAR) project. Starting from the hybrid **CNN-LSTM** baseline (Task 4), the key architectural modification is replacing the standard unidirectional LSTM layer with a **Bidirectional LSTM (BiLSTM)**, combined with **Batch Normalization**, **Dropout**, and **L2 Regularization**.

- **Why Bidirectional LSTM?** Sensor windows contain 128 timesteps (2.56s at 50 Hz). Reading the sequence in both forward and backward directions allows the model to capture full temporal context around each motion event, helping distinguish symmetric or similar activities (e.g., *Walking Upstairs* vs. *Walking Downstairs*, *Sitting* vs. *Standing*).
- **Why Batch Normalization & Dropout?** Stabilizes activations during training and reduces overfitting on the 17 training subjects.

## 2. Architecture & Tensor Shapes
| Layer | Output Shape | Notes |
|---|---|---|
| Input | `(None, 128, 9)` | 9 inertial signal channels |
| Conv1D (64, k=3) + BN + ReLU | `(None, 128, 64)` | Local temporal feature extraction |
| MaxPooling1D (pool=2) + Dropout | `(None, 64, 64)` | Downsampling by 2x |
| Conv1D (128, k=3) + BN + ReLU | `(None, 64, 128)` | Higher-level motion patterns |
| MaxPooling1D (pool=2) + Dropout | `(None, 32, 128)` | Downsampling by 2x |
| Bidirectional(LSTM(64)) + Dropout | `(None, 128)` | Forward + backward temporal modeling |
| Dense (64, ReLU) + Dropout | `(None, 64)` | Fully connected projection |
| Dense (6, Softmax) | `(None, 6)` | Class probabilities (0–5) |

Total parameters (default config `bilstm_k3_u64_d04`): **134,726**.

## 3. Environment Setup
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install "keras<3.7"  # Required for compatibility with numpy==1.26.4