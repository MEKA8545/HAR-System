# Improved CNN-BiLSTM — validation tuning and final evaluation

The final experiment uses the UCI HAR 128×9 inertial windows, with a subject-disjoint training/validation/test setup and training-only channel normalization.

## Model selection (validation only)

The archived tuning trials in [tuning.csv](tuning.csv) tested:

| Trial | Kernel size | LSTM units | Dropout | Parameters | Trial validation accuracy | Trial validation macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| `bilstm_k3_u64_d04` | 3 | 64 | 0.4 | 134,726 | 97.01% | 97.07% |
| **`bilstm_k5_u64_d04` (selected)** | **5** | **64** | **0.4** | **152,262** | **97.90%** | **97.97%** |
| `bilstm_k3_u96_d05` | 3 | 96 | 0.5 | 212,806 | 97.28% | 97.22% |

These are **tuning-trial snapshots**, not the finalized metrics of the frozen checkpoint. After selection, the final validation report [metrics_val.json](metrics_val.json) gives **98.51% accuracy** and **98.55% macro F1** on 1,473 validation windows.

The finalized **held-out test evaluation across all four frozen models** on 2,947 windows gives **91.65% accuracy**, **91.97% macro precision**, and **91.77% macro F1** for Improved CNN-BiLSTM. Use [../final_test/metrics_improved.json](../final_test/metrics_improved.json) as the authoritative test source. An earlier `metrics.json` was produced during an individual model experiment; its different score should **not** be substituted for the shared final comparison.

## Error analysis and learning curves

- The finalized validation confusion matrix reports **17 Standing windows predicted as Sitting** and **2 Sitting windows predicted as Standing**.
- Sitting and Standing are similar stationary activities, making them relatively hard to separate from motion signals.
- The model achieved the highest **validation** macro F1 among the four models, but CNN achieved the best **held-out test** macro F1.

![Improved validation confusion matrix](confusion_matrix_val.png)

![Improved training/validation accuracy](accuracy.png)

![Improved training/validation loss](loss.png)

See the consolidated [Final Evaluation and Experiment Analysis](../../docs/FINAL_EVALUATION.md) for all model comparisons and the distinction between validation and test.
