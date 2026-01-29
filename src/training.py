"""Training helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


def compile_model(
    model: tf.keras.Model,
    learning_rate: float = 1e-3,
    use_sparse_labels: bool = True,
) -> tf.keras.Model:
    loss = "sparse_categorical_crossentropy" if use_sparse_labels else "categorical_crossentropy"
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    return model


def train_model(
    model: tf.keras.Model,
    X_train,
    y_train,
    X_val,
    y_val,
    batch_size: int,
    epochs: int,
    model_name: str,
    output_dir: str | Path,
    patience: int = 3,
) -> Tuple[tf.keras.Model, tf.keras.callbacks.History, Path]:
    """Train a model and save the best checkpoint."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"{model_name}_best.keras"
    log_path = output_dir / f"{model_name}_training_log.csv"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(1, patience // 2), verbose=1),
        CSVLogger(str(log_path)),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    return model, history, ckpt_path
