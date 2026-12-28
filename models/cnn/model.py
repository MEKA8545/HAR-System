"""1D CNN baseline for Human Activity Recognition."""

from __future__ import annotations

import keras
from keras import layers, regularizers


def build_model(
    input_shape: tuple[int, int] = (128, 9),
    num_classes: int = 6,
) -> keras.Model:
    """Build a 1D CNN classifier for multivariate sensor time series."""

    if len(input_shape) != 2 or any(dim <= 0 for dim in input_shape):
        raise ValueError("input_shape must contain two positive dimensions")

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")

    l2_reg = regularizers.l2(1e-4)

    inputs = keras.Input(shape=input_shape, name="sensor_window")

    # First convolution block
    x = layers.Conv1D(
        filters=64,
        kernel_size=5,
        padding="same",
        activation="relu",
        kernel_regularizer=l2_reg,
        name="conv1",
    )(inputs)
    x = layers.BatchNormalization(name="bn1")(x)

    # Second convolution block
    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu",
        kernel_regularizer=l2_reg,
        name="conv2",
    )(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="pool1")(x)

    # Third convolution block
    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu",
        kernel_regularizer=l2_reg,
        name="conv3",
    )(x)
    x = layers.BatchNormalization(name="bn3")(x)

    # Classification head
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=l2_reg,
        name="dense_features",
    )(x)
    x = layers.Dropout(0.4, name="head_dropout")(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="activity_probs",
    )(x)

    return keras.Model(inputs, outputs, name="har_cnn_baseline")


if __name__ == "__main__":
    model = build_model()
    model.summary()
