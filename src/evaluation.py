"""Evaluation utilities (token-level metrics + plots)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def _ensure_2d_labels(y_true: np.ndarray) -> np.ndarray:
    """Accept either sparse (N, T) or one-hot (N, T, C) labels."""
    if y_true.ndim == 3:
        return np.argmax(y_true, axis=-1)
    return y_true


def evaluate_model(
    model,
    X: np.ndarray,
    y_true: np.ndarray,
    idx_to_tag: Dict[int, str],
    model_name: str,
    output_dir: str | Path,
    batch_size: int = 128,
    print_report: bool = True,
) -> Dict[str, float]:
    """Evaluate a sequence tagging model.

    Metrics:
    - token accuracy (excluding padding)
    - macro F1 (excluding padding)
    - weighted F1 (excluding padding)

    Also saves:
    - classification_report text + CSV
    - confusion matrix heatmap(s)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true_2d = _ensure_2d_labels(y_true)

    # Predict
    y_pred_probs = model.predict(X, batch_size=batch_size, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=-1)

    # Mask padding using X (PAD token id == 0)
    mask = (X != 0)
    y_true_flat = y_true_2d[mask].astype(int)
    y_pred_flat = y_pred[mask].astype(int)

    # Build labels excluding PAD
    all_label_ids = sorted(idx_to_tag.keys())
    label_ids = [i for i in all_label_ids if idx_to_tag[i] != "<PAD>"]
    target_names = [idx_to_tag[i] for i in label_ids]

    report_dict = classification_report(
        y_true_flat,
        y_pred_flat,
        labels=label_ids,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    accuracy = float(np.mean(y_true_flat == y_pred_flat))
    f1_macro = float(report_dict["macro avg"]["f1-score"])
    f1_weighted = float(report_dict["weighted avg"]["f1-score"])

    # Save report
    report_text = classification_report(
        y_true_flat,
        y_pred_flat,
        labels=label_ids,
        target_names=target_names,
        zero_division=0,
    )
    report_txt_path = output_dir / f"{model_name}_classification_report.txt"
    report_txt_path.write_text(report_text, encoding="utf-8")

    report_df = pd.DataFrame(report_dict).T
    report_df.to_csv(output_dir / f"{model_name}_classification_report.csv")

    if print_report:
        print(f"\n[Report] {model_name.upper()} classification report (token-level, no PAD):\n")
        print(report_text)
        print(f"[Report] Saved to: {report_txt_path.resolve()}\n")

    # Confusion matrix (excluding PAD)
    cm = confusion_matrix(y_true_flat, y_pred_flat, labels=label_ids)
    _plot_confusion_matrix(
        cm,
        labels=target_names,
        title=f"{model_name} Confusion Matrix (no PAD)",
        out_path=output_dir / f"{model_name}_confusion_matrix.png",
    )

    # Optional: entity-only confusion matrix (exclude 'O' as well, if present)
    if "O" in target_names:
        entity_label_ids = [i for i in label_ids if idx_to_tag[i] not in {"<PAD>", "O"}]
        if entity_label_ids:
            entity_names = [idx_to_tag[i] for i in entity_label_ids]
            cm_ent = confusion_matrix(y_true_flat, y_pred_flat, labels=entity_label_ids)
            _plot_confusion_matrix(
                cm_ent,
                labels=entity_names,
                title=f"{model_name} Confusion Matrix (entities only)",
                out_path=output_dir / f"{model_name}_confusion_matrix_entities.png",
            )

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


def _plot_confusion_matrix(cm: np.ndarray, labels: List[str], title: str, out_path: Path) -> None:
    plt.figure(figsize=(max(8, 0.5 * len(labels)), max(6, 0.5 * len(labels))))
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    # Normalize rows to make it easier to read
    with np.errstate(divide="ignore", invalid="ignore"):
        df_norm = df_cm.div(df_cm.sum(axis=1).replace(0, np.nan), axis=0)
    sns.heatmap(df_norm, annot=False, cmap="Blues", cbar=True)
    plt.title(title)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
