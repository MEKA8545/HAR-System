# CNN-LSTM architecture

```
Input                      (128, 9)
  Conv1D 64, kernel 5, ReLU    (128, 64)
  MaxPooling1D 2               (64, 64)
  Conv1D 128, kernel 5, ReLU   (64, 128)
  MaxPooling1D 2               (32, 128)
  Dropout 0.3                  (32, 128)
  LSTM 64                      (64)
  Dropout 0.3                  (64)
  Dense 64, ReLU               (64)
  Dense 6, softmax             (6)
```

Trainable parameters: 97,990
