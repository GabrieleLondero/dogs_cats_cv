import keras
import tensorflow as tf
import json

from pathlib import Path
from data import train_ds, validation_ds

# Crea le cartelle se non esistono
Path("models").mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(parents=True, exist_ok=True)

# Data augmentation
data_augmentation_layers = [
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomZoom(0.2),
]

def data_augmentation(images, labels):
    for layer in data_augmentation_layers:
        images = layer(images, training=True)
    return images, labels

# Applica l'augmentation solo al training set
augmented_train_ds = train_ds.map(
    data_augmentation,
    num_parallel_calls=tf.data.AUTOTUNE
)

augmented_train_ds = augmented_train_ds.prefetch(
    buffer_size=tf.data.AUTOTUNE
)

# Costruzione della CNN
inputs = keras.Input(shape=(180, 180, 3))

x = keras.layers.Rescaling(1.0 / 255)(inputs)

x = keras.layers.Conv2D(32, 3, activation="relu")(x)
x = keras.layers.MaxPooling2D(2)(x)

x = keras.layers.Conv2D(64, 3, activation="relu")(x)
x = keras.layers.MaxPooling2D(2)(x)

x = keras.layers.Conv2D(128, 3, activation="relu")(x)
x = keras.layers.MaxPooling2D(2)(x)

x = keras.layers.Conv2D(256, 3, activation="relu")(x)
x = keras.layers.MaxPooling2D(2)(x)

x = keras.layers.Conv2D(512, 3, activation="relu")(x)

x = keras.layers.GlobalAveragePooling2D()(x)

x = keras.layers.Dropout(0.5)(x)

outputs = keras.layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs=inputs, outputs=outputs)

# Compilazione
model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

# Callbacks
callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath="models/cats_vs_dogs_augmented.keras",
        monitor="val_loss",
        save_best_only=True
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )
]

# Training
history = model.fit(
    augmented_train_ds,
    epochs=100,
    validation_data=validation_ds,
    callbacks=callbacks
)

# Salvataggio dello storico
with open("reports/history_augmented.json", "w") as f:
    json.dump(history.history, f)