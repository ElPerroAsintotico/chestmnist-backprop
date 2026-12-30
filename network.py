"""Shape check of the four-class model in the dissertation appendix."""

import keras  # type: ignore[import-untyped]  # Keras ships no py.typed marker.
from keras import layers as nn


def residual(x: keras.KerasTensor, width: int) -> keras.KerasTensor:
    """Match the shortcut channels before adding the two paths."""
    skip = x if x.shape[-1] == width else nn.Conv2D(width, 1)(x)
    for i in range(2):
        x = nn.Conv2D(
            width, 3, padding="same", kernel_regularizer=keras.regularizers.L2(1e-4)
        )(x)
        x = nn.BatchNormalization()(x)
        if i == 0:
            x = nn.ReLU()(x)
    return nn.ReLU()(nn.Add()([x, skip]))


def classifier() -> keras.Model:
    """Rebuild the architecture with fresh weights and no dataset dependency."""
    image = keras.Input(shape=(128, 128, 1))
    x = nn.Conv2D(32, 3, padding="same")(image)
    x = nn.ReLU()(nn.BatchNormalization()(x))
    for width in (32, 64, 128, 256):
        x = nn.MaxPooling2D()(residual(x, width))
    x = residual(x, 512)
    x = nn.Conv2D(256, 1, activation="relu")(x)
    x = nn.GlobalAveragePooling2D()(x)
    x = nn.Dense(128, activation="relu")(x)
    output = nn.Dense(4, activation="softmax")(nn.Dropout(0.5)(x))
    model = keras.Model(image, output)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy"
    )
    return model


if __name__ == "__main__":
    model = classifier()
    scores = model(keras.ops.zeros((1, 128, 128, 1)), training=False)
    assert tuple(scores.shape) == (1, 4)
    print(f"One blank input: {model.input_shape} → {model.output_shape}")
    print(f"{model.count_params():,} parameters, randomly initialised")
