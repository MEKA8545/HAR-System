# CNN-LSTM (`cnn_lstm`)

## Idea

Convolution layers extract short local patterns from the sensor signals, then an LSTM learns how those patterns follow each other over the window.

## Input

One window of shape `(128, 9)`: 2.56 s at 50 Hz with 9 inertial channels, as defined in `docs/DATA_CONTRACT.md`.

## Layers

| Layer | Output shape | Parameters |
| --- | --- | --- |
| Conv1D 64, kernel 5, same, ReLU | (128, 64) | 2,944 |
| MaxPooling1D 2 | (64, 64) | 0 |
| Conv1D 128, kernel 5, same, ReLU | (64, 128) | 41,088 |
| MaxPooling1D 2 | (32, 128) | 0 |
| Dropout 0.3 | (32, 128) | 0 |
| LSTM 64 | (64) | 49,408 |
| Dropout 0.3 | (64) | 0 |
| Dense 64, ReLU | (64) | 4,160 |
| Dense 6, softmax | (6) | 390 |

Total trainable parameters: 97,990

## Design choices

- **Two convolution layers:** the first finds simple changes in the signal, the second combines them into larger patterns.
- **64 then 128 filters:** later layers need more filters to describe more complex patterns.
- **Kernel 5:** covers 0.1 s in the first layer, and a longer span after pooling.
- **Max pooling 2:** halves the time steps (128 to 32), which keeps strong responses and makes the LSTM faster.
- **No flatten before the LSTM:** the LSTM needs the time dimension.
- **One LSTM with 64 units:** the convolutions already extract features, so one recurrent layer keeps the model small.
- **Unidirectional:** kept as the base. Bidirectional is a candidate change for the improvement experiment.
- **Dropout 0.3:** reduces overfitting to the training subjects.
- **Softmax with sparse categorical crossentropy:** six exclusive classes with integer labels.

## Training settings

Taken from `config/project.json`: seed 42, Adam with learning rate 0.001, batch size 64, up to 50 epochs, early stopping on `val_loss` with patience 5.

## Run

Python 3.11, from the repository root:

```bash
pip install -r requirements.txt
pip install keras==3.3.3
python -m models.cnn_lstm.train --dummy
python -m models.cnn_lstm.train
python -m models.cnn_lstm.train --test
```

- `--dummy` checks shapes on synthetic data and saves nothing.
- With no option, the model trains and is evaluated on the validation split.
- `--test` evaluates the saved model on the test split. Run it only after all four configurations are frozen. It replaces the validation `metrics.json`, confusion matrix and error analysis.

`keras==3.3.3` is needed because saving the model fails when a newer Keras is installed with the pinned TensorFlow 2.16.1 and NumPy 1.26.4.

## Status

Trained on the processed UCI HAR data. Validation accuracy 96.20%, macro F1 96.28%. Test evaluation is pending.
