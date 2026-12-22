
# CNN Architecture

```text
Input
(128, 9)
   |
   v
Conv1D
64 filters, kernel=5, ReLU
   |
   v
Batch Normalization
   |
   v
Conv1D
128 filters, kernel=3, ReLU
   |
   v
Batch Normalization
   |
   v
MaxPooling1D
pool_size=2
   |
   v
Conv1D
128 filters, kernel=3, ReLU
   |
   v
Batch Normalization
   |
   v
Global Average Pooling 1D
   |
   v
Dense
64 units, ReLU
   |
   v
Dropout
rate=0.4
   |
   v
Dense
6 units, Softmax
   |
   v
Activity Probabilities
```

## Layer Output Shapes

| Layer | Output Shape |
|---|---|
| Input | (128, 9) |
| Conv1D | (128, 64) |
| BatchNormalization | (128, 64) |
| Conv1D | (128, 128) |
| BatchNormalization | (128, 128) |
| MaxPooling1D | (64, 128) |
| Conv1D | (64, 128) |
| BatchNormalization | (64, 128) |
| GlobalAveragePooling1D | (128) |
| Dense | (64) |
| Dropout | (64) |
| Output Dense | (6) |

Total parameters: 86,854.
