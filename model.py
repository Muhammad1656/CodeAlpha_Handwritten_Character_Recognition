"""
model.py
========
Defines the CNN architecture used for handwritten character recognition.

The network is intentionally a clean, well-regularized Sequential CNN --
deep enough to capture the stroke-level features that distinguish visually
similar characters (e.g., 'O' vs '0', 'I' vs 'l'), but compact enough to
train quickly on CPU or a single GPU.

Author: Senior CV/AI Engineering Team
Project: CodeAlpha_Character_Recognition
"""

from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.optimizers import Adam

import config


def build_cnn_model(input_shape: tuple = config.INPUT_SHAPE,
                     num_classes: int = config.NUM_CLASSES,
                     learning_rate: float = config.LEARNING_RATE) -> models.Sequential:
    """
    Build and compile a CNN for multi-class character classification.

    Architecture rationale:
        - Block 1 (32 filters): learns low-level edge/stroke features.
        - Block 2 (64 filters): learns mid-level shape/curvature features.
        - Block 3 (128 filters): learns higher-level character-specific
          patterns, important for distinguishing visually similar glyphs.
        - BatchNormalization after each conv layer stabilizes and speeds
          up training by normalizing activations.
        - MaxPooling2D progressively downsamples spatial dimensions while
          retaining the strongest activations (28->14->7->3).
        - Dropout (both spatial and dense) combats overfitting, which is
          critical given how visually similar many EMNIST classes are.
        - Dense(256) acts as the classification head, followed by a
          softmax output layer sized to `num_classes`.

    Args:
        input_shape: Shape of a single input image, e.g. (28, 28, 1).
        num_classes: Number of output classes (derived from config based
            on the active EMNIST split).
        learning_rate: Initial learning rate for the Adam optimizer.

    Returns:
        A compiled tf.keras.models.Sequential model, ready for .fit().

    Raises:
        ValueError: If input_shape or num_classes are invalid.
    """
    if len(input_shape) != 3:
        raise ValueError(
            f"input_shape must be a 3-tuple (H, W, C), got {input_shape}"
        )
    if num_classes < 2:
        raise ValueError(
            f"num_classes must be >= 2 for classification, got {num_classes}"
        )

    model = models.Sequential(name="HandwrittenCharacterRecognitionCNN")

    # ---------------- Input Layer ----------------
    # Using an explicit Input layer (rather than passing input_shape= to
    # the first Conv2D) is the current Keras-recommended pattern and
    # avoids deprecation warnings in recent TensorFlow/Keras versions.
    model.add(layers.Input(shape=input_shape, name="input_layer"))

    # ---------------- Convolutional Block 1 ----------------
    model.add(layers.Conv2D(
        filters=32, kernel_size=(3, 3), padding="same",
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="conv1_1"
    ))
    model.add(layers.BatchNormalization(name="bn1_1"))
    model.add(layers.Conv2D(
        filters=32, kernel_size=(3, 3), padding="same",
        activation="relu", kernel_regularizer=regularizers.l2(1e-4),
        name="conv1_2"
    ))
    model.add(layers.BatchNormalization(name="bn1_2"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool1"))   # 28x28 -> 14x14
    model.add(layers.Dropout(0.25, name="dropout1"))

    # ---------------- Convolutional Block 2 ----------------
    model.add(layers.Conv2D(
        filters=64, kernel_size=(3, 3), padding="same",
        activation="relu", kernel_regularizer=regularizers.l2(1e-4),
        name="conv2_1"
    ))
    model.add(layers.BatchNormalization(name="bn2_1"))
    model.add(layers.Conv2D(
        filters=64, kernel_size=(3, 3), padding="same",
        activation="relu", kernel_regularizer=regularizers.l2(1e-4),
        name="conv2_2"
    ))
    model.add(layers.BatchNormalization(name="bn2_2"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool2"))   # 14x14 -> 7x7
    model.add(layers.Dropout(0.25, name="dropout2"))

    # ---------------- Convolutional Block 3 ----------------
    model.add(layers.Conv2D(
        filters=128, kernel_size=(3, 3), padding="same",
        activation="relu", kernel_regularizer=regularizers.l2(1e-4),
        name="conv3_1"
    ))
    model.add(layers.BatchNormalization(name="bn3_1"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool3"))   # 7x7 -> 3x3
    model.add(layers.Dropout(0.3, name="dropout3"))

    # ---------------- Classification Head ----------------
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(
        256, activation="relu", kernel_regularizer=regularizers.l2(1e-4),
        name="dense1"
    ))
    model.add(layers.BatchNormalization(name="bn_dense1"))
    model.add(layers.Dropout(0.5, name="dropout_dense1"))
    model.add(layers.Dense(num_classes, activation="softmax", name="predictions"))

    # ---------------- Compilation ----------------
    # sparse_categorical_crossentropy is used because EMNIST labels are
    # provided as plain integer class indices (not one-hot vectors). This
    # avoids the memory/compute overhead of one-hot encoding 47-62 classes.
    optimizer = Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    # Quick smoke test: build the model and print its summary so the
    # architecture can be visually inspected/verified independently of
    # the training pipeline.
    cnn = build_cnn_model()
    cnn.summary()
