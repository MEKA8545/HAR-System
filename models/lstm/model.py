"""LSTM-only baseline architecture for Human Activity Recognition.

Input contract:
    - Shape: (128, 9) float32 window (50 Hz, 2.56 s, 9 inertial channels)
    - Output: (6,) softmax probabilities for UCI HAR classes 0-5
"""

from __future__ import annotations

import keras
from keras import layers, regularizers


def build_model(
    input_shape: tuple[int, int] = (128, 9),
    num_classes: int = 6,
) -> keras.Model:
    """Build and return the LSTM-only baseline classifier.

    Architecture rationale:
    - Two stacked unidirectional LSTM layers capture low-level and higher-level
      temporal dependencies over 128 time steps without convolutional layers.
    - First LSTM returns full sequence (return_sequences=True) for the second layer.
    - Second LSTM returns only the final hidden state (return_sequences=False),
      summarizing the 2.56 s window into a fixed 32-d representation.
    - Dropout + L2 regularization mitigate overfitting under subject-wise splits.
    - Standard unidirectional LSTM is chosen for the baseline so bidirectional
      or deeper variants can be isolated in Experiment 4 (improved model).
    """
    l2_reg = regularizers.l2(1e-4)

    inputs = keras.Input(shape=input_shape, name="sensor_window")

    # Layer 1: sequence-to-sequence LSTM
    x = layers.LSTM(
        units=64,
        return_sequences=True,
        dropout=0.2,
        kernel_regularizer=l2_reg,
        recurrent_regularizer=l2_reg,
        name="lstm_1",
    )(inputs)

    # Layer 2: sequence-to-vector LSTM
    x = layers.LSTM(
        units=32,
        return_sequences=False,
        dropout=0.2,
        kernel_regularizer=l2_reg,
        recurrent_regularizer=l2_reg,
        name="lstm_2",
    )(x)

    # Fully connected classification head
    x = layers.Dense(
        units=32,
        activation="relu",
        kernel_regularizer=l2_reg,
        name="dense_features",
    )(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)

    outputs = layers.Dense(
        units=num_classes,
        activation="softmax",
        name="activity_probs",
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="har_lstm_baseline")
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()