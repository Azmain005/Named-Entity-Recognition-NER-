"""Visualization utilities for dataset exploration and results."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_tag_distribution(tag_counts: Dict[str, int], out_path: str | Path, title: str = "Tag Distribution") -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort by frequency
    items = sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)
    tags = [k for k, _ in items]
    counts = [v for _, v in items]

    plt.figure(figsize=(12, max(6, 0.35 * len(tags))))
    sns.barplot(x=counts, y=tags)
    plt.title(title)
    plt.xlabel("Count")
    plt.ylabel("Tag")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_sentence_length_distribution(lengths: List[int], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.hist(lengths, bins=30)
    plt.title("Sentence Length Distribution")
    plt.xlabel("Tokens per sentence")
    plt.ylabel("Number of sentences")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_annotated_examples(
    sentences: List[List[str]],
    tags: List[List[str]],
    out_path: str | Path,
    n: int = 20,
) -> None:
    """Save a few example sentences with token/tag pairs to a text file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    n = min(n, len(sentences))
    for i in range(n):
        lines.append(f"Example #{i+1}")
        for tok, tag in zip(sentences[i], tags[i]):
            lines.append(f"  {tok}\t{tag}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_training_history(history, model_name: str, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history.get("loss", []))
    plt.plot(history.history.get("val_loss", []))
    plt.title(f"{model_name} - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(["Train", "Validation"], loc="upper right")

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history.history.get("accuracy", []))
    plt.plot(history.history.get("val_accuracy", []))
    plt.title(f"{model_name} - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(["Train", "Validation"], loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def compare_models_plot(results: Dict[str, Dict[str, float]], out_path: str | Path) -> pd.DataFrame:
    """Create a comparison table and bar chart for model metrics."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name, metrics in results.items():
        rows.append({
            "Model": model_name,
            "Accuracy": metrics.get("accuracy", np.nan),
            "F1 Macro": metrics.get("f1_macro", np.nan),
            "F1 Weighted": metrics.get("f1_weighted", np.nan),
        })

    df = pd.DataFrame(rows).sort_values("F1 Macro", ascending=False).reset_index(drop=True)

    # Bar chart (grouped)
    df_melt = df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df_melt, x="Model", y="Score", hue="Metric")
    plt.ylim(0, 1)
    plt.title("Model Comparison")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    return df


def plot_per_tag_f1(
    report_csv: str | Path,
    out_path: str | Path,
    exclude: Optional[set[str]] = None,
) -> None:
    """Plot per-tag F1 scores from a sklearn classification_report CSV (saved by evaluation.py)."""
    report_csv = Path(report_csv)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exclude = exclude or {"macro avg", "weighted avg", "accuracy"}

    df = pd.read_csv(report_csv, index_col=0)
    df = df.loc[~df.index.isin(exclude)]
    if "f1-score" not in df.columns:
        return

    # Sort by support (or f1)
    df = df.sort_values("support", ascending=False)

    plt.figure(figsize=(12, max(6, 0.35 * len(df))))
    sns.barplot(x=df["f1-score"].values, y=df.index.tolist())
    plt.title("Per-tag F1 Score")
    plt.xlabel("F1")
    plt.ylabel("Tag")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
