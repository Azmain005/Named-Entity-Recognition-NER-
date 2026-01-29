"""Model definitions (Keras) for NER sequence labeling."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    GRU,
    LSTM,
    SimpleRNN,
    TimeDistributed,
)


def build_simple_rnn_model(
    vocab_size: int,
    max_len: int,
    num_classes: int,
    embedding_dim: int = 100,
    hidden_units: int = 100,
    dropout: float = 0.2,
) -> tf.keras.Model:
    model = Sequential(name="SimpleRNN")
    model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True, input_length=max_len))
    model.add(SimpleRNN(hidden_units, return_sequences=True))
    model.add(Dropout(dropout))
    model.add(TimeDistributed(Dense(num_classes, activation="softmax", dtype="float32")))
    return model


def build_lstm_model(
    vocab_size: int,
    max_len: int,
    num_classes: int,
    embedding_dim: int = 100,
    hidden_units: int = 100,
    dropout: float = 0.2,
) -> tf.keras.Model:
    model = Sequential(name="LSTM")
    model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True, input_length=max_len))
    model.add(LSTM(hidden_units, return_sequences=True))
    model.add(Dropout(dropout))
    model.add(TimeDistributed(Dense(num_classes, activation="softmax", dtype="float32")))
    return model


def build_gru_model(
    vocab_size: int,
    max_len: int,
    num_classes: int,
    embedding_dim: int = 100,
    hidden_units: int = 100,
    dropout: float = 0.2,
) -> tf.keras.Model:
    model = Sequential(name="GRU")
    model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True, input_length=max_len))
    model.add(GRU(hidden_units, return_sequences=True))
    model.add(Dropout(dropout))
    model.add(TimeDistributed(Dense(num_classes, activation="softmax", dtype="float32")))
    return model


def build_bilstm_model(
    vocab_size: int,
    max_len: int,
    num_classes: int,
    embedding_dim: int = 100,
    hidden_units: int = 100,
    dropout: float = 0.2,
) -> tf.keras.Model:
    model = Sequential(name="BiLSTM")
    model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True, input_length=max_len))
    model.add(Bidirectional(LSTM(hidden_units, return_sequences=True)))
    model.add(Dropout(dropout))
    model.add(TimeDistributed(Dense(num_classes, activation="softmax", dtype="float32")))
    return model


def get_builder(model_type: str):
    model_type = model_type.lower()
    if model_type == "rnn":
        return build_simple_rnn_model
    if model_type == "lstm":
        return build_lstm_model
    if model_type == "gru":
        return build_gru_model
    if model_type == "bilstm":
        return build_bilstm_model
    raise ValueError(f"Unknown model_type: {model_type}. Choose from: rnn, lstm, gru, bilstm")
