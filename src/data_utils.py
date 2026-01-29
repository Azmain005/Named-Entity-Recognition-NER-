"""Data loading & preprocessing utilities for the NER comparison project."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = ["Sentence #", "Sentence", "Tag"]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalize common column name variants."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename: Dict[str, str] = {}
    for c in df.columns:
        low = c.lower().strip()
        if low in {"sentence #", "sentence#", "sentence_id", "sentence id", "sent_id", "id"}:
            rename[c] = "Sentence #"
        elif low in {"sentence", "text", "sent", "tokens"}:
            rename[c] = "Sentence"
        elif low in {"tag", "tags", "label", "labels", "ner", "ner_tag", "ner tags"}:
            rename[c] = "Tag"

    if rename:
        df = df.rename(columns=rename)
    return df


def read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path.resolve()}")
    df = pd.read_csv(path)
    return normalize_columns(df)


def load_data(
    train_csv: str | Path,
    test_csv: str | Path,
    val_split: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/test CSVs and create a validation split by sentence id."""
    train_df = read_csv(train_csv)
    test_df = read_csv(test_csv)

    missing = [c for c in REQUIRED_COLUMNS if c not in train_df.columns]
    if missing:
        raise KeyError(f"Training CSV is missing required columns: {missing}. Found: {train_df.columns.tolist()}")
    missing = [c for c in REQUIRED_COLUMNS if c not in test_df.columns]
    if missing:
        raise KeyError(f"Test CSV is missing required columns: {missing}. Found: {test_df.columns.tolist()}")

    # Validation split by sentence id (preferred)
    if "Sentence #" in train_df.columns:
        sent_ids = train_df["Sentence #"].unique()
        train_ids, val_ids = train_test_split(sent_ids, test_size=val_split, random_state=random_state)
        train_df_final = train_df[train_df["Sentence #"].isin(train_ids)].reset_index(drop=True)
        val_df = train_df[train_df["Sentence #"].isin(val_ids)].reset_index(drop=True)
    else:
        train_df_final, val_df = train_test_split(train_df, test_size=val_split, random_state=random_state)

    print(f"[Data] Train: {train_df_final.shape} | Val: {val_df.shape} | Test: {test_df.shape}")
    return train_df_final, val_df, test_df


def _parse_tag_cell(cell) -> List[str]:
    """Parse the 'Tag' cell into a list of tag strings."""
    if isinstance(cell, list):
        return [str(t).strip() for t in cell]
    if isinstance(cell, str):
        cell = cell.strip()
        # Many datasets store Python-literal lists in the CSV; ast.literal_eval handles that.
        try:
            parsed = ast.literal_eval(cell)
            if isinstance(parsed, list):
                return [str(t).strip() for t in parsed]
        except Exception:
            pass
        # Fallback: attempt to split on whitespace/commas if it's not a list literal
        if "," in cell:
            return [t.strip().strip("'\"") for t in cell.split(",") if t.strip()]
        return [t.strip() for t in cell.split() if t.strip()]
    # Unknown type
    return [str(cell).strip()]


def align_tokens_and_tags(tokens: List[str], tags: List[str], pad_tag: str = "O") -> Tuple[List[str], List[str]]:
    """Ensure tokens and tags have the same length.

    - If tags are shorter: pad with pad_tag
    - If tags are longer: truncate
    """
    if len(tokens) == len(tags):
        return tokens, tags
    if len(tags) < len(tokens):
        tags = tags + [pad_tag] * (len(tokens) - len(tags))
        return tokens, tags
    # tags longer than tokens
    tags = tags[: len(tokens)]
    return tokens, tags


def extract_sentences_and_tags(
    df: pd.DataFrame,
    lowercase: bool = True,
) -> Tuple[List[List[str]], List[List[str]]]:
    """Convert a dataframe into token sequences and tag sequences."""
    df = normalize_columns(df)
    for c in REQUIRED_COLUMNS:
        if c not in df.columns:
            raise KeyError(f"Dataframe must contain columns {REQUIRED_COLUMNS}. Found: {df.columns.tolist()}")

    sentences: List[List[str]] = []
    tag_seqs: List[List[str]] = []

    # Each row is a sentence in this dataset
    for _, row in df.iterrows():
        sent = str(row["Sentence"]).strip()
        tokens = [t.strip() for t in sent.split() if t.strip()]
        if lowercase:
            tokens = [t.lower() for t in tokens]

        tags = _parse_tag_cell(row["Tag"])
        tags = [t.strip() for t in tags if str(t).strip()]
        tokens, tags = align_tokens_and_tags(tokens, tags, pad_tag="O")

        sentences.append(tokens)
        tag_seqs.append(tags)

    return sentences, tag_seqs


def build_word_vocab(
    sentences: Iterable[Iterable[str]],
    min_freq: int = 1,
) -> Dict[str, int]:
    """Build word -> index mapping.

    Indices:
    - 0: <PAD>
    - 1: <UNK>
    - 2+: words
    """
    counter = Counter(w for sent in sentences for w in sent)
    vocab = {w for w, c in counter.items() if c >= min_freq}

    word_to_idx: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for w in sorted(vocab):
        if w in word_to_idx:
            continue
        word_to_idx[w] = len(word_to_idx)
    return word_to_idx


def build_tag_vocab(tag_sequences: Iterable[Iterable[str]]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build tag <-> index mapping with an explicit PAD tag at index 0."""
    tag_set = {t for seq in tag_sequences for t in seq}
    # Ensure a stable order (alphabetical), but keep PAD at 0
    tags_sorted = sorted(tag_set)
    tag_to_idx: Dict[str, int] = {"<PAD>": 0}
    for t in tags_sorted:
        if t == "<PAD>":
            continue
        tag_to_idx[t] = len(tag_to_idx)
    idx_to_tag = {i: t for t, i in tag_to_idx.items()}
    return tag_to_idx, idx_to_tag


def encode_sentences(
    sentences: List[List[str]],
    word_to_idx: Dict[str, int],
) -> List[List[int]]:
    unk = word_to_idx.get("<UNK>", 1)
    return [[word_to_idx.get(w, unk) for w in sent] for sent in sentences]


def encode_tags(
    tag_seqs: List[List[str]],
    tag_to_idx: Dict[str, int],
) -> List[List[int]]:
    # If we ever see an unseen tag (shouldn't happen), map it to 'O' if present, else to PAD.
    fallback = tag_to_idx.get("O", tag_to_idx.get("<PAD>", 0))
    return [[tag_to_idx.get(t, fallback) for t in seq] for seq in tag_seqs]


def pad_2d(
    sequences: List[List[int]],
    max_len: int,
    pad_value: int,
    dtype=np.int32,
) -> np.ndarray:
    """Pad a list of integer sequences to a (N, max_len) array."""
    arr = np.full((len(sequences), max_len), pad_value, dtype=dtype)
    for i, seq in enumerate(sequences):
        seq_trunc = seq[:max_len]
        arr[i, : len(seq_trunc)] = np.asarray(seq_trunc, dtype=dtype)
    return arr


@dataclass
class EncodedDataset:
    X: np.ndarray
    y: np.ndarray
    sentences: List[List[str]]
    tags: List[List[str]]


def preprocess_split(
    df: pd.DataFrame,
    word_to_idx: Dict[str, int],
    tag_to_idx: Dict[str, int],
    max_len: int,
    lowercase: bool = True,
) -> EncodedDataset:
    sentences, tag_seqs = extract_sentences_and_tags(df, lowercase=lowercase)
    X_list = encode_sentences(sentences, word_to_idx)
    y_list = encode_tags(tag_seqs, tag_to_idx)

    X = pad_2d(X_list, max_len=max_len, pad_value=word_to_idx["<PAD>"])
    y = pad_2d(y_list, max_len=max_len, pad_value=tag_to_idx["<PAD>"])
    return EncodedDataset(X=X, y=y, sentences=sentences, tags=tag_seqs)


def compute_max_len(*sentence_lists: List[List[str]]) -> int:
    """Compute maximum sentence length across one or more sentence lists."""
    max_len = 0
    for sentences in sentence_lists:
        for sent in sentences:
            if len(sent) > max_len:
                max_len = len(sent)
    return max_len


def tag_token_counts(tag_sequences: Iterable[Iterable[str]]) -> Counter:
    return Counter(t for seq in tag_sequences for t in seq)
