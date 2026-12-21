# Error Analysis — Improved CNN-BiLSTM (Experiment 4)

> **Status:** Final validation tuning and test evaluation completed on real UCI HAR processed data (`SEED=42`).

## 1. Summary of Validation Tuning (`tuning.csv`)
| Trial | Kernel | LSTM Units | Dropout | Params | Val Accuracy | Val Loss | Val F1 Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bilstm_k3_u64_d04` | 3 | 64 | 0.4 | 134,726 | 0.9701 | 0.1550 | 0.9707 |
| **`bilstm_k5_u64_d04` (Selected)** | **5** | **64** | **0.4** | **152,262** | **0.9790** | **0.1251** | **0.9797** |
| `bilstm_k3_u96_d05` | 3 | 96 | 0.5 | 212,806 | 0.9728 | 0.1290 | 0.9722 |

- Selection metric: Highest Validation `f1_macro` (tie-break: lower `val_loss`).
- Larger temporal kernel (`k=5`) captured slightly broader motion context and outperformed both `k=3` variants with fewer parameters than `u=96`.

## 2. Final Test Metrics (`metrics.json`)
- **Split:** `test` (2,947 windows)
- **Accuracy:** `0.9114` (91.14%)
- **Macro Precision:** `0.9143` (91.43%)
- **Macro Recall:** `0.9129` (91.29%)
- **Macro F1:** `0.9114` (91.14%)
- **Total Parameters:** `152,262`
- **Training Time:** `30.62 s` (CPU)

## 3. Most Confused Activity Pairs
- On validation (`confusion_matrix.png`), the dominant error mode was **Standing vs. Sitting** (17 Standing windows predicted as Sitting), which is expected in IMU data because both are static postures with very similar gravitational acceleration profiles.
- Dynamic activities were separated very cleanly (*Walking Downstairs* reached `1.000` F1 on validation).

## 4. Comparison vs. Baselines & Proposed CNN-LSTM
- Comparison table and chart generated via `python -m evaluation.comparison` (`results/comparison.csv`, `results/comparison.png`).
- Currently contains `Improved CNN-BiLSTM`; re-run `python -m evaluation.comparison` once `results/cnn/metrics.json`, `results/lstm/metrics.json`, and `results/cnn_lstm/metrics.json` are merged from Tasks 2–4.