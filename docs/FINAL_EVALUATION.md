# Final Evaluation and Experiment Analysis — HAR Studio

**Project:** Human Activity Recognition using smartphone inertial sensors  
**Models:** CNN, LSTM, CNN-LSTM, Improved CNN-BiLSTM  
**Frozen final evaluation performed:** 22 December 2026  
**Environment:** Windows, Python 3.11, TensorFlow/Keras  
**Dataset:** [UCI HAR Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

## 1. Dataset, experimental design, and fair evaluation

The task is to classify six activities: **Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing and Laying**. Each input is a 128-step by 9-channel inertial sensor window sampled at 50 Hz. All four models use the same processed arrays and the same ordered activity labels.

| Split | Windows | Subjects | Role |
|---|---:|---:|---|
| Training | 5,879 | 17 | Fit model weights and normalization statistics |
| Validation | 1,473 | 4 | Monitor training, select/tune model settings, compare experiments |
| Official held-out test | 2,947 | 9 | One-time evaluation of frozen checkpoints |

Subjects are **disjoint between the three splits**. Each of the nine sensor channels was standardized using training-only mean and standard deviation. Test data did not contribute to fitting the preprocessing parameters, model selection, or tuning. See [Preprocessing Report](PREPROCESSING_REPORT.md) and [Data Contract](DATA_CONTRACT.md).

**Read the results correctly:** Validation and test use different people and different windows. The Tkinter demo's **Model Comparison** page deliberately shows **validation** results, whereas the table of **final test** results below is the frozen held-out assessment. They are not supposed to be identical.

## 2. Complete experiment comparison

All validation metrics below are calculated on the **same 1,473 validation windows**, read from the `results/<model>/metrics_val.json` files. Parameter counts are from the saved model configurations.

| Model | Parameters | Validation accuracy | Validation macro precision | Validation macro F1 | Final test accuracy | Final test macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| CNN baseline | 86,214 | 97.42% | 97.64% | 97.47% | **92.50%** | **92.57%** |
| LSTM baseline | 32,614 | 97.35% | 97.41% | 97.39% | 89.68% | 89.60% |
| CNN-LSTM | 97,990 | 96.20% | 96.51% | 96.28% | 91.79% | 91.88% |
| Improved CNN-BiLSTM | 152,262 | **98.51%** | **98.54%** | **98.55%** | 91.65% | 91.77% |

The **improved CNN-BiLSTM** ranked first on validation macro F1. However, the **CNN baseline** ranked first on the frozen official test split. More parameters and the strongest validation score did not guarantee the highest test score on different subjects.

### Final held-out test comparison

The four saved checkpoints were evaluated on the **same 2,947 official UCI HAR test windows** after freezing model choices. No retraining was performed for this evaluation.

![Final held-out test: four-model accuracy and macro F1 comparison](../results/final_test/comparison.png)

| Test rank by macro F1 | Model | Accuracy | Macro precision | Macro F1 |
|---:|---|---:|---:|---:|
| 1 | CNN baseline | **92.50%** | 92.63% | **92.57%** |
| 2 | CNN-LSTM | 91.79% | 91.96% | 91.88% |
| 3 | Improved CNN-BiLSTM | 91.65% | 91.97% | 91.77% |
| 4 | LSTM baseline | 89.68% | 90.04% | 89.60% |

Source: [Final Test Comparison CSV](../results/final_test/comparison.csv). Full unrounded results, per-class metrics and confusion matrices are preserved in `results/final_test/metrics_<model>.json`.

## 3. Confusion matrices: what errors do the models make?

In each matrix, **rows are true activities and columns are predicted activities**. Diagonal cells indicate correct predictions; off-diagonal cells show mistakes.

The primary error pattern is **Sitting vs. Standing**, two static postures with relatively similar inertial readings. This can remain challenging even with high overall accuracy.

### Experiment 1 — CNN baseline

- Validation: **97.42% accuracy**, **97.47% macro F1**, **86,214 parameters**.
- Validation errors: **37 Standing windows were classified as Sitting** and **one Sitting window as Walking Upstairs**, totaling 38 errors.
- Final test: **92.50% accuracy**, the best held-out performance of the four experiments.

![CNN validation confusion matrix](../results/cnn/confusion_matrix_val.png)

![CNN training and validation accuracy curves](../results/cnn/accuracy.png)

![CNN training and validation loss curves](../results/cnn/loss.png)

### Experiment 2 — LSTM baseline

- Validation: **97.35% accuracy**, **97.39% macro F1**, **32,614 parameters** (smallest model).
- Validation: **15 Standing → Sitting**, **11 Sitting → Standing**; other errors are spread across adjacent activity labels.
- Final test: **89.68% accuracy**.

The LSTM validation confusion matrix below is reconstructed directly from `results/lstm/metrics_val.json` (1,473 samples). Columns/rows: W = Walking; WU = Walking Upstairs; WD = Walking Downstairs; Sit = Sitting; Stand = Standing; Lay = Laying.

| Actual \ Predicted | W | WU | WD | Sit | Stand | Lay |
|---|---:|---:|---:|---:|---:|---:|
| W | **282** | 2 | 0 | 0 | 0 | 0 |
| WU | 7 | **221** | 0 | 0 | 0 | 0 |
| WD | 0 | 1 | **199** | 0 | 0 | 0 |
| Sit | 0 | 0 | 1 | **221** | 11 | 1 |
| Stand | 1 | 0 | 0 | 15 | **252** | 0 |
| Lay | 0 | 0 | 0 | 0 | 0 | **259** |

![LSTM training and validation accuracy curves](../results/lstm/accuracy.png)

![LSTM training and validation loss curves](../results/lstm/loss.png)

### Experiment 3 — Proposed CNN-LSTM hybrid

- Validation: **96.20% accuracy**, **96.28% macro F1**, **97,990 parameters**.
- Validation errors include **37 Standing → Sitting**, **7 Walking Upstairs → Walking** and **6 Walking Upstairs → Standing**.
- Final test: **91.79% accuracy**. The hybrid outperformed the LSTM baseline on final test, but not the CNN-only baseline.

![CNN-LSTM validation confusion matrix](../results/cnn_lstm/confusion_matrix_val.png)

![CNN-LSTM training and validation accuracy curves](../results/cnn_lstm/accuracy.png)

![CNN-LSTM training and validation loss curves](../results/cnn_lstm/loss.png)

### Experiment 4 — Improved CNN-BiLSTM

- Validation: **98.51% accuracy**, **98.55% macro F1**, **152,262 parameters** (largest model).
- Validation errors include **17 Standing → Sitting** and **2 Sitting → Standing**; the model reduced static-posture confusion on this validation split.
- Final test: **91.65% accuracy**, below the CNN baseline. This highlights that validation selection does not guarantee a lead on a separate held-out population.

![Improved CNN-BiLSTM validation confusion matrix](../results/improved/confusion_matrix_val.png)

![Improved CNN-BiLSTM training and validation accuracy curves](../results/improved/accuracy.png)

![Improved CNN-BiLSTM training and validation loss curves](../results/improved/loss.png)

The learning curves are from training and validation, **not** the frozen test set. They can be used to discuss convergence, generalization gaps and possible overfitting; the test scores should not be used to choose training settings retroactively.

## 4. What did the experiments show?

1. **Accuracy alone is incomplete:** Macro F1 and confusion matrices help analyze per-class performance and errors.
2. **CNN, LSTM and CNN-LSTM learned useful representations** of the same time-series data; the proposed hybrid did not consistently beat a simpler CNN.
3. **The Improved CNN-BiLSTM was strongest during validation** but the CNN achieved better results on the held-out test subjects.
4. **Static activities are hardest to separate:** Sitting/Standing confusions appear throughout the experiments. The magnitude varies by model and by subject split.
5. **Model capacity does not guarantee generalization:** The smallest (LSTM) and largest (Improved) models both scored below the CNN on this final test.
6. **These conclusions are descriptive, not universal:** A single train/validation/test design does not establish which architecture will always be best.

## 5. Reproducibility and provenance

The final evaluated checkpoints were loaded for inference with `compile=False`, using the command:

```powershell
python -m evaluation.final_test --run
```

The final run saved these **committed** outputs under `results/final_test/`:

```text
comparison.csv
comparison.png
manifest.json
metrics_cnn.json
metrics_lstm.json
metrics_cnn_lstm.json
metrics_improved.json
```

`manifest.json` documents SHA256 checksums of saved model checkpoints and processed arrays. An initial plotting-only issue (`Macro F1` versus `F1 Macro` CSV column names) was corrected by regenerating the chart using:

```powershell
python -m evaluation.final_test --repair-chart
```

This chart repair did **not** rerun model inference, touch the test set or retrain checkpoints. For code-level safety checks:

```powershell
python -m unittest tests.final_test_safety_test -v
```

Reproducing the exact frozen test inference requires the **final submission ZIP** with all four saved Keras models and processed arrays; these binaries are not in GitHub source because they are gitignored. The native Tkinter interface is a **validation-only** demonstration. Its **confidence** for one window is the highest softmax probability, not an accuracy metric across the dataset.
