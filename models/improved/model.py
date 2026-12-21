import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_model(
    input_shape=(128, 9),
    num_classes=6,
    conv_filters=(64, 128),
    kernel_size=3,
    lstm_units=64,
    dropout_rate=0.4,
    l2_reg=1e-4,
    use_bidirectional=True,
):
    """
    Build the improved CNN-LSTM architecture (CNN + Bidirectional LSTM) for HAR.
    Required interface: build_model(input_shape=(128, 9), num_classes=6) -> Keras Model
    """
    reg = regularizers.l2(l2_reg) if l2_reg and l2_reg > 0 else None

    inputs = layers.Input(shape=input_shape, name="sensor_input")

    # Conv Block 1: (128, 9) -> (64, conv_filters[0])
    x = layers.Conv1D(
        filters=conv_filters[0],
        kernel_size=kernel_size,
        padding="same",
        kernel_regularizer=reg,
        name="conv1d_1",
    )(inputs)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Activation("relu", name="relu_1")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_1")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="dropout_1")(x)

    # Conv Block 2: (64, conv_filters[0]) -> (32, conv_filters[1])
    x = layers.Conv1D(
        filters=conv_filters[1],
        kernel_size=kernel_size,
        padding="same",
        kernel_regularizer=reg,
        name="conv1d_2",
    )(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Activation("relu", name="relu_2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_2")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="dropout_2")(x)

    # Temporal Modeling: Bidirectional LSTM (Experiment 4 modification)
    if use_bidirectional:
        x = layers.Bidirectional(
            layers.LSTM(lstm_units, return_sequences=False, kernel_regularizer=reg),
            name="bilstm",
        )(x)
    else:
        x = layers.LSTM(
            lstm_units,
            return_sequences=False,
            kernel_regularizer=reg,
            name="lstm",
        )(x)

    x = layers.Dropout(dropout_rate, name="dropout_lstm")(x)

    # Classification Head: -> (num_classes,) softmax probabilities
    x = layers.Dense(64, activation="relu", kernel_regularizer=reg, name="dense_fc")(x)
    x = layers.Dropout(dropout_rate * 0.5, name="dropout_fc")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="HAR_Improved_CNN_BiLSTM")