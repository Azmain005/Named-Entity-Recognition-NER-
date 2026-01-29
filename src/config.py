"""Project configuration defaults.

You can override these values via CLI arguments in main.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class DataConfig:
    train_csv: str = "data/Dataset_B_Tag_train.csv"
    test_csv: str = "data/Dataset_B_Tag_test.csv"
    val_split: float = 0.2
    random_state: int = 42
    lowercase: bool = True
    # If not None, sequences longer than max_len will be truncated (post).
    max_len: int | None = None


@dataclass
class TrainingConfig:
    epochs: int = 15
    tune_epochs: int = 5
    early_stopping_patience: int = 3
    batch_size: int = 32
    # Use sparse labels (int) + sparse_categorical_crossentropy (recommended).
    use_sparse_labels: bool = True


@dataclass
class TuningConfig:
    # Simple grid search (same spirit as the notebook)
    grid: Dict[str, List] = field(default_factory=lambda: {
        "embedding_dim": [50, 100],
        "hidden_units":  [32, 64],
        "learning_rate": [1e-3, 5e-4],
        "batch_size":    [32, 64],
    })


@dataclass
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    # Which model types to run
    model_types: List[str] = field(default_factory=lambda: ["rnn", "lstm", "gru", "bilstm"])
    output_dir: str = "outputs"
