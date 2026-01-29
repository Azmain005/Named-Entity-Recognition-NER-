"""Hyperparameter tuning (simple grid search)"""

from __future__ import annotations

import gc
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import tensorflow as tf

from .models import get_builder
from .training import compile_model


@dataclass
class TuningResult:
    best_params: Dict
    best_val_loss: float
    trials: pd.DataFrame


def grid_search(
    model_type: str,
    X_train,
    y_train,
    X_val,
    y_val,
    vocab_size: int,
    max_len: int,
    num_classes: int,
    grid: Dict[str, List],
    tune_epochs: int = 5,
    early_stopping_patience: int = 2,
    use_sparse_labels: bool = True,
    output_dir: str | Path | None = None,
) -> TuningResult:
    """Run a small grid-search to pick hyperparameters based on best (min) val_loss."""
    builder = get_builder(model_type)

    best_params: Dict | None = None
    best_loss: float = float("inf")
    rows = []

    combos = list(itertools.product(
        grid.get("embedding_dim", [100]),
        grid.get("hidden_units", [100]),
        grid.get("learning_rate", [1e-3]),
        grid.get("batch_size", [32]),
    ))

    print(f"[Tuning] {model_type}: {len(combos)} trial(s)")

    for emb, hid, lr, bs in combos:
        tf.keras.backend.clear_session()
        gc.collect()

        model = builder(vocab_size, max_len, num_classes, embedding_dim=emb, hidden_units=hid)
        compile_model(model, learning_rate=lr, use_sparse_labels=use_sparse_labels)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=0,
            )
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=tune_epochs,
            batch_size=bs,
            verbose=0,
            callbacks=callbacks,
        )

        val_loss = float(min(history.history.get("val_loss", [float("inf")])))
        rows.append({
            "model_type": model_type,
            "embedding_dim": emb,
            "hidden_units": hid,
            "learning_rate": lr,
            "batch_size": bs,
            "best_val_loss": val_loss,
        })
        print(f"  - emb={emb}, hid={hid}, lr={lr}, bs={bs} -> val_loss={val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_params = {
                "embedding_dim": emb,
                "hidden_units": hid,
                "learning_rate": lr,
                "batch_size": bs,
            }

    trials_df = pd.DataFrame(rows).sort_values("best_val_loss", ascending=True).reset_index(drop=True)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        trials_path = out / f"tuning_{model_type}.csv"
        trials_df.to_csv(trials_path, index=False)
        print(f"[Tuning] Saved trials to: {trials_path}")

    assert best_params is not None, "Tuning produced no parameters (unexpected)."
    print(f"[Tuning] {model_type} best params: {best_params} | val_loss={best_loss:.4f}")
    return TuningResult(best_params=best_params, best_val_loss=best_loss, trials=trials_df)
