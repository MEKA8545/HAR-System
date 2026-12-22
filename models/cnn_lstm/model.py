import tensorflow as tf
from tensorflow.keras import layers


def build_model(input_shape=(128, 9), num_classes=6):
    return tf.keras.Sequential(
        [
            layers.Input(shape=input_shape, name="sensor_window"),
            layers.Conv1D(64, 5, padding="same", activation="relu", name="conv_1"),
            layers.MaxPooling1D(2, name="pool_1"),
            layers.Conv1D(128, 5, padding="same", activation="relu", name="conv_2"),
            layers.MaxPooling1D(2, name="pool_2"),
            layers.Dropout(0.3, name="conv_dropout"),
            layers.LSTM(64, name="lstm"),
            layers.Dropout(0.3, name="lstm_dropout"),
            layers.Dense(64, activation="relu", name="dense"),
            layers.Dense(num_classes, activation="softmax", name="activity_probs"),
        ],
        name="cnn_lstm",
    )
