# CNN Model Documentation

## 1. Overview

This model is a 1D Convolutional Neural Network (CNN) designed for Human Activity Recognition (HAR).

It classifies multivariate sensor time-series windows into six human activities.

## 2. Input and Output

- Input shape: (128, 9)
- Window length: 128 time steps
- Number of sensor channels: 9
- Number of output classes: 6
- Output activation: Softmax

### Activity Classes

1. Walking
2. Walking Upstairs
3. Walking Downstairs
4. Sitting
5. Standing
6. Laying

## 3. Model Architecture

The model consists of:

1. Input layer.
2. Conv1D with 64 filters and kernel size 5.
3. Batch Normalization.
4. Conv1D with 128 filters and kernel size 3.
5. Batch Normalization.
6. MaxPooling1D with pool size 2.
7. Conv1D with 128 filters and kernel size 3.
8. Batch Normalization.
9. Global Average Pooling.
10. Dense layer with 64 units and ReLU activation.
11. Dropout with rate 0.4.
12. Output Dense layer with 6 units and Softmax activation.

L2 regularization with coefficient 0.0001 is applied to convolutional and dense layers.

## 4. Training Configuration

The model follows the shared project training protocol.

- Optimizer: Adam
- Learning rate: 0.001
- Loss: Sparse Categorical Crossentropy
- Batch size: 64
- Maximum epochs: 50
- Early stopping monitor: Validation loss
- Early stopping patience: 5
- Random seed: 42

The selected checkpoint is based on the highest validation macro F1 score. Validation loss is used as a tie-breaker.

## 5. Dataset

The model uses the preprocessed dataset provided by the project.

- Training samples: 5,879
- Validation samples: 1,473
- Test samples: 2,947

The input arrays have shape (N, 128, 9) and use float32 values.

No additional preprocessing is performed by the CNN training script.

## 6. Model Complexity

- Total parameters: 86,854
- Trainable parameters: 86,214
- Non-trainable parameters: 640

## 7. Experimental Results

### Validation Results

- Accuracy: 97.42%
- Macro F1: 97.47%
- Selected epoch: 6

### Earlier Test Run (not used for model selection)

- Reported accuracy: 93.72%
- Reported macro F1: 93.78%

These figures came from Amr's separate run. We have **not** imported the test metrics into the integration leaderboard. The team should evaluate all four frozen checkpoints using the same official test set at the end of the project, rather than using these earlier test results for tuning.

## 8. Output Files

Training outputs are stored in `results/cnn/`.

- `history.csv`
- `config.json`
- `metrics.json`
- `metrics_val.json`
- `metrics_test.json`
- `accuracy.png`
- `loss.png`
- `confusion_matrix_val.png`
- `confusion_matrix_test.png`
- `error_analysis_val.md`
- `error_analysis_test.md`

The trained model is saved at:

`saved_models/cnn.keras`

## 9. Reproducing the Experiment

Run the following commands from the project root:

### Dummy Test

`python -m models.cnn.train --dummy`

### Training

`python -m models.cnn.train`

### Final Test Evaluation

`python -m models.cnn.train --test`

The final test evaluation loads the saved model and does not retrain it.
