# CNN-LSTM error analysis

Split: val, samples: 1473

| True | Predicted | Count |
| --- | --- | --- |
| Standing | Sitting | 36 |
| Walking Upstairs | Walking | 19 |
| Walking | Walking Upstairs | 1 |

## Analysis (validation)

- 56 of 1473 windows were misclassified (accuracy 96.20%).
- Standing -> Sitting (36) is the largest error. Both are static postures with little body acceleration.
- Walking Upstairs -> Walking (19) is second. Both are periodic walking motions.
- The only other error is Walking -> Walking Upstairs (1).
- Comparison with the CNN and LSTM baselines is pending their validation results.
