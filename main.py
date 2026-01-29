#!/usr/bin/env python3
"""NER model comparison pipeline (script version of the original notebook).

This script:
- loads the provided sentence-level NER CSV dataset
- creates a validation split
- performs dataset EDA + saves plots
- trains & evaluates multiple sequence models (RNN, LSTM, GRU, BiLSTM)
- optionally runs a small grid search per model
- saves all plots, reports, and the best model checkpoints

Run:
    python main.py --data_dir data --output_dir outputs
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf

from src.config import ProjectConfig
from src.data_utils import (
    build_tag_vocab,
    build_word_vocab,
    encode_sentences,
    encode_tags,
    extract_sentences_and_tags,
    load_data,
    pad_2d,
    tag_token_counts,
)
from src.evaluation import evaluate_model
from src.gpu_utils import setup_gpu
from src.models import get_builder
from src.training import compile_model, train_model
from src.tuning import grid_search
from src.viz import (
    compare_models_plot,
    plot_per_tag_f1,
    plot_sentence_length_distribution,
    plot_tag_distribution,
    plot_training_history,
    save_annotated_examples,
)


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NER model comparison pipeline")
    p.add_argument("--data_dir", type=str, default=None, help="Directory containing train/test CSVs")
    p.add_argument("--train_csv", type=str, default=None, help="Path to training CSV")
    p.add_argument("--test_csv", type=str, default=None, help="Path to test CSV")
    p.add_argument("--output_dir", type=str, default=None, help="Where to write outputs (plots, reports, models)")
    p.add_argument("--val_split", type=float, default=None, help="Validation split ratio (default: 0.2)")
    p.add_argument("--epochs", type=int, default=None, help="Training epochs (default: 15)")
    p.add_argument("--tune_epochs", type=int, default=None, help="Epochs per grid-search trial (default: 5)")
    p.add_argument("--no_tune", action="store_true", help="Skip hyperparameter tuning (use defaults)")
    p.add_argument("--models", type=str, default=None,
                   help="Comma-separated list of models to run: rnn,lstm,gru,bilstm")
    p.add_argument("--max_len", type=int, default=None, help="Optional maximum sequence length (truncate/pad)")
    p.add_argument("--mixed_precision", action="store_true", help="Enable mixed precision (faster on some GPUs)")
    p.add_argument("--cpu", action="store_true", help="Force CPU (ignore GPU)")
    p.add_argument("--categorical", action="store_true", help="Use one-hot labels + categorical_crossentropy")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig()

    # Resolve paths
    if args.data_dir:
        data_dir = Path(args.data_dir)
        cfg.data.train_csv = str(data_dir / "Dataset_B_Tag_train.csv")
        cfg.data.test_csv = str(data_dir / "Dataset_B_Tag_test.csv")
    if args.train_csv:
        cfg.data.train_csv = args.train_csv
    if args.test_csv:
        cfg.data.test_csv = args.test_csv
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.val_split is not None:
        cfg.data.val_split = args.val_split
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.tune_epochs is not None:
        cfg.training.tune_epochs = args.tune_epochs
    if args.models:
        cfg.model_types = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    if args.max_len is not None:
        cfg.data.max_len = args.max_len
    if args.categorical:
        cfg.training.use_sparse_labels = False

    output_dir = Path(cfg.output_dir)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    (output_dir / "tuning").mkdir(parents=True, exist_ok=True)
    (output_dir / "eda").mkdir(parents=True, exist_ok=True)

    # Save the resolved config
    (output_dir / "config_resolved.json").write_text(json.dumps(cfg, default=lambda o: o.__dict__, indent=2))

    # GPU setup
    if args.cpu:
        try:
            tf.config.set_visible_devices([], "GPU")
            print("[Device] Forced CPU via --cpu")
        except Exception as e:
            print(f"[Device] Failed to force CPU: {e}")
    else:
        setup_gpu(memory_growth=True, mixed_precision=args.mixed_precision)

    set_seeds(cfg.data.random_state)

    # Load data
    train_df, val_df, test_df = load_data(
        cfg.data.train_csv,
        cfg.data.test_csv,
        val_split=cfg.data.val_split,
        random_state=cfg.data.random_state,
    )

    # ===== Dataset EDA / Visualizations =====
    print("[EDA] Extracting tokens/tags for exploration...")
    train_sentences, train_tags = extract_sentences_and_tags(train_df, lowercase=cfg.data.lowercase)
    val_sentences, val_tags = extract_sentences_and_tags(val_df, lowercase=cfg.data.lowercase)
    test_sentences, test_tags = extract_sentences_and_tags(test_df, lowercase=cfg.data.lowercase)

    lengths = [len(s) for s in train_sentences]
    tag_counts = tag_token_counts(train_tags)
    plot_tag_distribution(tag_counts, output_dir / "eda" / "tag_distribution.png")
    plot_sentence_length_distribution(lengths, output_dir / "eda" / "sentence_length_distribution.png")
    save_annotated_examples(train_sentences, train_tags, output_dir / "eda" / "annotated_examples.txt", n=25)

    # Basic stats report
    stats = {
        "n_train_sentences": len(train_sentences),
        "n_val_sentences": len(val_sentences),
        "n_test_sentences": len(test_sentences),
        "avg_train_len": float(np.mean(lengths)),
        "max_train_len": int(np.max(lengths)),
        "tag_counts": dict(tag_counts),
    }
    (output_dir / "eda" / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[EDA] Saved EDA plots/reports to: {(output_dir / 'eda').resolve()}")

    # ===== Preprocessing =====
    print("[Preprocess] Building vocabularies from training split...")
    word_to_idx = build_word_vocab(train_sentences)
    tag_to_idx, idx_to_tag = build_tag_vocab(train_tags)

    # Compute max_len across all splits unless user overrides
    computed_max_len = max(max(len(s) for s in train_sentences), max(len(s) for s in test_sentences))
    max_len = cfg.data.max_len if cfg.data.max_len is not None else computed_max_len
    print(f"[Preprocess] max_len={max_len} (computed={computed_max_len})")

    # Encode + pad
    X_train = pad_2d(encode_sentences(train_sentences, word_to_idx), max_len, word_to_idx["<PAD>"])
    y_train = pad_2d(encode_tags(train_tags, tag_to_idx), max_len, tag_to_idx["<PAD>"])

    X_val = pad_2d(encode_sentences(val_sentences, word_to_idx), max_len, word_to_idx["<PAD>"])
    y_val = pad_2d(encode_tags(val_tags, tag_to_idx), max_len, tag_to_idx["<PAD>"])

    X_test = pad_2d(encode_sentences(test_sentences, word_to_idx), max_len, word_to_idx["<PAD>"])
    y_test = pad_2d(encode_tags(test_tags, tag_to_idx), max_len, tag_to_idx["<PAD>"])

    vocab_size = len(word_to_idx)
    num_classes = len(tag_to_idx)
    print(f"[Preprocess] vocab_size={vocab_size} | num_classes={num_classes}")

    # Save mappings
    (output_dir / "word_to_idx.json").write_text(json.dumps(word_to_idx, indent=2))
    (output_dir / "tag_to_idx.json").write_text(json.dumps(tag_to_idx, indent=2))
    (output_dir / "idx_to_tag.json").write_text(json.dumps(idx_to_tag, indent=2))

    # If using categorical labels, convert to one-hot here
    if not cfg.training.use_sparse_labels:
        y_train = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
        y_val = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)
        y_test_for_eval = tf.keras.utils.to_categorical(y_test, num_classes=num_classes)
    else:
        y_test_for_eval = y_test

    # ===== Train + Evaluate =====
    results: Dict[str, Dict[str, float]] = {}

    for model_type in cfg.model_types:
        model_key = model_type.upper()
        print(f"\n===== {model_key} =====")

        if args.no_tune:
            best_params = {
                "embedding_dim": cfg.tuning.grid["embedding_dim"][0],
                "hidden_units": cfg.tuning.grid["hidden_units"][0],
                "learning_rate": cfg.tuning.grid["learning_rate"][0],
                "batch_size": cfg.tuning.grid["batch_size"][0],
            }
            print(f"[Tuning] Skipped (using defaults): {best_params}")
        else:
            tuning_res = grid_search(
                model_type=model_type,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                vocab_size=vocab_size,
                max_len=max_len,
                num_classes=num_classes,
                grid=cfg.tuning.grid,
                tune_epochs=cfg.training.tune_epochs,
                early_stopping_patience=2,
                use_sparse_labels=cfg.training.use_sparse_labels,
                output_dir=output_dir / "tuning",
            )
            best_params = tuning_res.best_params

        builder = get_builder(model_type)
        model = builder(
            vocab_size=vocab_size,
            max_len=max_len,
            num_classes=num_classes,
            embedding_dim=best_params["embedding_dim"],
            hidden_units=best_params["hidden_units"],
        )
        compile_model(
            model,
            learning_rate=best_params["learning_rate"],
            use_sparse_labels=cfg.training.use_sparse_labels,
        )
        print(model.summary())

        model, history, ckpt_path = train_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            batch_size=best_params["batch_size"],
            epochs=cfg.training.epochs,
            model_name=model_type,
            output_dir=output_dir / "models",
            patience=cfg.training.early_stopping_patience,
        )
        print(f"[Model] Best checkpoint saved to: {ckpt_path}")

        # Training plots
        plot_training_history(
            history,
            model_name=model_key,
            out_path=output_dir / "plots" / f"{model_type}_training_history.png",
        )

        # Evaluation
        metrics = evaluate_model(
            model=model,
            X=X_test,
            y_true=y_test_for_eval,
            idx_to_tag=idx_to_tag,
            model_name=model_type,
            output_dir=output_dir / "reports",
        )
        results[model_key] = metrics

        # Per-tag F1 plot
        report_csv = output_dir / "reports" / f"{model_type}_classification_report.csv"
        plot_per_tag_f1(report_csv, output_dir / "plots" / f"{model_type}_per_tag_f1.png")

        print(f"[Results] {model_key}: {metrics}")

    # Compare models
    comparison_df = compare_models_plot(results, output_dir / "plots" / "model_comparison.png")
    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2))

    print("\n===== Model comparison =====")
    print(comparison_df.to_string(index=False))
    print(f"\nAll outputs saved under: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
