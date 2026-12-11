"""Custom 2D CNN architecture and training pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.collect_data import GESTURE_CLASSES
from src.preprocessing import (
    build_tf_dataset,
    compute_class_weights,
    load_dataset_arrays,
    split_custom_dataset,
)


def build_gesture_cnn(
    input_shape: tuple[int, int, int] = (128, 128, 3),
    num_classes: int = len(GESTURE_CLASSES),
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a custom 2D CNN for 8-class gesture recognition."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="gesture_cnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(
    dataset_dir: Path = Path("dataset"),
    model_path: Path = Path("models/gesture_cnn.keras"),
    epochs: int = 40,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    patience: int = 8,
) -> tuple[tf.keras.Model, tf.keras.callbacks.History]:
    """Train the 2D CNN with augmentation, LR scheduling, early stopping, and checkpointing."""
    tr_samples, va_samples, te_samples = split_custom_dataset(dataset_dir)
    x_train, y_train = load_dataset_arrays(tr_samples)
    x_val, y_val = load_dataset_arrays(va_samples)
    x_test, y_test = load_dataset_arrays(te_samples)

    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("Need non-empty train and val data in dataset/. Run src.collect_data first.")

    train_ds = build_tf_dataset(x_train, y_train, batch_size=batch_size, shuffle=True, augment=True)
    val_ds = build_tf_dataset(x_val, y_val, batch_size=batch_size, shuffle=False, augment=False)

    model = build_gesture_cnn(learning_rate=learning_rate)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    (model_path.parent / "class_names.json").write_text(json.dumps(list(GESTURE_CLASSES), indent=2))

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path), monitor="val_accuracy", save_best_only=True
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        shuffle=False,
        callbacks=callbacks,
        class_weight=compute_class_weights(y_train),
    )

    if len(x_test) > 0:
        test_ds = build_tf_dataset(x_test, y_test, batch_size=batch_size, shuffle=False, augment=False)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom 2D CNN on dataset/.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--model-path", type=Path, default=Path("models/gesture_cnn.keras"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    train_model(
        dataset_dir=args.dataset_dir,
        model_path=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
