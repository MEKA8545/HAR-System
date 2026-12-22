# Final evaluation — four frozen HAR checkpoints

**Recorded:** 22 December 2026  
**Environment:** User's local Windows/Python 3.11 project environment  
**Test split:** UCI HAR original held-out test, 2,947 windows, 9 subjects  
**Input:** Train-normalized `(N,128,9)` inertial windows; same split and channel order for every model  
**Procedure:** `python -m evaluation.final_test --run` (weights loaded with `compile=False`; **no training or tuning** on test data)

## Results — official held-out test

| Rank by test macro F1 | Architecture | Test accuracy | Test macro F1 |
|---:|---|---:|---:|
| 1 | CNN baseline | **92.50%** | **92.57%** |
| 2 | CNN-LSTM | 91.79% | 91.88% |
| 3 | Improved CNN-BiLSTM | 91.65% | 91.77% |
| 4 | LSTM baseline | 89.68% | 89.60% |

Scores above are rounded from the user's successful **four-checkpoint test run** on 22 December 2026. These are not copied from earlier individual-team test experiments. The four stored evaluation reports and the manifest are on the machine that ran the experiment, at `results/final_test/`; they are not necessarily committed to GitHub.

## Validation-vs-test comparison (different metrics contexts)

| Model | Validation accuracy | Test accuracy | Accuracy difference (percentage points) |
|---|---:|---:|---:|
| CNN baseline | 97.42% | 92.50% | 4.92 |
| LSTM baseline | 97.35% | 89.68% | 7.67 |
| CNN-LSTM | 96.20% | 91.79% | 4.41 |
| Improved CNN-BiLSTM | 98.51% | 91.65% | 6.86 |

The **improved CNN-BiLSTM** ranked first on **validation macro F1** (98.55%), but the simpler **CNN baseline** ranked first on **final test macro F1** (92.57%). This is an observed generalization difference on previously unseen subjects, **not proof by itself** of either a coding bug or data leakage. The comparison is observational: architecture, regularization and training procedures may differ, and a single held-out test set does not establish universal superiority.

**Important academic rule:** Treat these scores as final observations; do **not** retune or retrain based on the held-out test set. If retraining is unavoidable for a separate future experiment, it must be disclosed and evaluated using a new, genuinely independent holdout.

## Original local artifacts and provenance

The evaluation produces:

```text
results/final_test/
├── comparison.csv
├── comparison.png
├── manifest.json
├── metrics_cnn.json
├── metrics_lstm.json
├── metrics_cnn_lstm.json
└── metrics_improved.json
```

The `manifest.json` contains SHA256 checksums of the four checkpoint files and the processed test feature/label arrays. The original run saved **all metrics and the manifest**, but hit a plotting-only `KeyError` because the chart expected `Macro F1` while the CSV column was `F1 Macro`. After a code fix, the user ran:

```powershell
python -m evaluation.final_test --repair-chart
```

This successfully checked all four saved reports and produced `comparison.png` **without reloading test data, running inference, or retraining**.

The project's **Tkinter desktop GUI intentionally shows validation data and validation model comparisons**, not this final test set. Refer to this document and the frozen output files when presenting final generalization results.

## Reproducibility reminder

You can validate the script and plotting logic without accessing the real test data:

```powershell
python -m unittest tests.final_test_safety_test -v
```

The real frozen checkpoints, input data and their manifest hashes are required for independently reproducing the exact reported test metrics.
