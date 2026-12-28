"""Dense NSL-KDD model factory."""

import numpy as np

from src.core.backend import NumpyBackend
from src.nn.activations import Dropout, ReLU, Sigmoid, Softmax
from src.nn.layers import Dense
from src.nn.models import Sequential


def create_dnn_nsl_kdd(
    input_dim: int = 125,
    num_classes: int = 5,
    hidden_layers: tuple[int, ...] | list[int] = (512, 256, 128),
    dropout_rate: float = 0.2,
    seed: int = 42,
    backend: NumpyBackend | None = None,
    dropout_after: tuple[int, ...] | None = None,
) -> Sequential:
    backend = backend or NumpyBackend()
    rng = np.random.default_rng(seed)
    layers = []
    previous_size = input_dim
    for index, width in enumerate(hidden_layers):
        layers.append(Dense(previous_size, width, seed=int(rng.integers(2**32)), backend=backend))
        layers.append(ReLU(backend=backend))
        if dropout_rate > 0 and (dropout_after is None or index in dropout_after):
            layers.append(Dropout(dropout_rate, seed=int(rng.integers(2**32)), backend=backend))
        previous_size = width
    layers.append(Dense(previous_size, num_classes, seed=int(rng.integers(2**32)), backend=backend))
    layers.append(Softmax(backend=backend))
    return Sequential(layers, backend=backend)


def create_dnn_nsl_kdd_sigmoid(
    input_dim: int = 125,
    num_classes: int = 5,
    hidden_layers: tuple[int, ...] | list[int] = (512, 256, 128),
    dropout_rate: float = 0.2,
    seed: int = 42,
    backend: NumpyBackend | None = None,
    dropout_after: tuple[int, ...] | None = None,
) -> Sequential:
    """DNN multiclass one-vs-rest: same hidden stack, Dense(K) + Sigmoid per class."""
    backend = backend or NumpyBackend()
    rng = np.random.default_rng(seed)
    layers = []
    previous_size = input_dim
    for index, width in enumerate(hidden_layers):
        layers.append(Dense(previous_size, width, seed=int(rng.integers(2**32)), backend=backend))
        layers.append(ReLU(backend=backend))
        if dropout_rate > 0 and (dropout_after is None or index in dropout_after):
            layers.append(Dropout(dropout_rate, seed=int(rng.integers(2**32)), backend=backend))
        previous_size = width
    layers.append(Dense(previous_size, num_classes, seed=int(rng.integers(2**32)), backend=backend))
    layers.append(Sigmoid(backend=backend))
    return Sequential(layers, backend=backend)


def create_dnn_binary(
    input_dim: int,
    hidden_layers: tuple[int, ...] | list[int] = (512, 256, 128),
    dropout_rate: float = 0.01,
    seed: int = 42,
    backend: NumpyBackend | None = None,
    dropout_after: tuple[int, ...] | None = None,
) -> Sequential:
    """Binary DNN: same hidden stack, Dense(1) + Sigmoid output."""
    backend = backend or NumpyBackend()
    rng = np.random.default_rng(seed)
    layers = []
    previous_size = input_dim
    for index, width in enumerate(hidden_layers):
        layers.append(Dense(previous_size, width, seed=int(rng.integers(2**32)), backend=backend))
        layers.append(ReLU(backend=backend))
        if dropout_rate > 0 and (dropout_after is None or index in dropout_after):
            layers.append(Dropout(dropout_rate, seed=int(rng.integers(2**32)), backend=backend))
        previous_size = width
    layers.append(Dense(previous_size, 1, seed=int(rng.integers(2**32)), backend=backend))
    layers.append(Sigmoid(backend=backend))
    return Sequential(layers, backend=backend)


__all__ = ["create_dnn_binary", "create_dnn_nsl_kdd", "create_dnn_nsl_kdd_sigmoid"]
