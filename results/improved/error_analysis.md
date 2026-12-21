# Error Analysis — Improved CNN-BiLSTM (Experiment 4)

> **Status:** Pipeline verified on synthetic dummy data (`--dummy`). Real metrics and analysis will be populated after Task 1's processed arrays and Task 4's baseline config are finalized.

## 1. Summary of Validation Tuning (`tuning.csv`)
- Best configuration: *(TBD after real training)*
- Selection metric: Validation `f1_macro` (tie-break: lower `val_loss`)

## 2. Final Test Metrics
- Accuracy: *(TBD)*
- Macro Precision / Recall / F1: *(TBD)*

## 3. Most Confused Activity Pairs
- *(Analyze `confusion_matrix.png` here — e.g., Sitting vs. Standing, Walking Upstairs vs. Walking Downstairs, and discuss physical/sensor reasons).*

## 4. Comparison vs. Baselines & Proposed CNN-LSTM
- Does CNN-LSTM outperform standalone CNN and LSTM? *(TBD after Tasks 2–4 results)*
- Does the BiLSTM modification improve over the standard CNN-LSTM? *(TBD — report honestly, including negative results if any).*