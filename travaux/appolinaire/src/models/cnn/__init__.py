"""CNN architectures for 1D network-traffic data.

Paper architecture (Table 3): the feature vector is treated as a 1D
sequence with a single channel.

    ExpandDims -> Conv1D(256) -> ReLU -> Conv1D(128) -> ReLU -> MaxPool1D
    -> Conv1D(64) -> ReLU -> MaxPool1D -> Flatten -> Dense(128)
    -> Dropout(0.2) -> Dense(num_classes) -> Softmax/Sigmoid

The paper does not specify kernel sizes or pooling strides; we use the
standard kernel_size=3, stride=1 and non-overlapping pool_size=2.
"""

from __future__ import annotations

import numpy as np

from src.core.backend import NumpyBackend
from src.cnn.layers import Conv1D, ExpandDims, Flatten, MaxPool1D
from src.nn.activations import Dropout, ReLU, Sigmoid, Softmax
from src.nn.layers import Dense
from src.nn.models import Sequential


def _shape_after_convs(input_dim: int, conv_specs, pool_sizes) -> int:
    """Mirror the layer order: conv -> conv -> pool -> conv -> pool."""
    steps = input_dim
    pools = iter(pool_sizes)
    for index, (kernel_size, _filters) in enumerate(conv_specs):
        steps = steps - kernel_size + 1
        if index in (1, 2) and pool_sizes:
            steps //= next(pools)
    return steps


def create_cnn_1d(
    input_dim: int,
    num_classes: int,
    *,
    conv_specs=((3, 256), (3, 128), (3, 64)),
    pool_sizes=(2, 2),
    dense_dim: int = 128,
    dropout_rate: float = 0.2,
    binary: bool = False,
    seed: int = 42,
    backend: NumpyBackend | None = None,
) -> Sequential:
    """Conv1D stack -> flatten -> dense head, per the paper's CNN."""
    backend = backend or NumpyBackend()
    rng = np.random.default_rng(seed)

    def next_seed() -> int:
        return int(rng.integers(2**32))

    layers = [ExpandDims(axis=-1, backend=backend)]
    in_channels = 1
    pools = iter(pool_sizes)
    for index, (kernel_size, filters) in enumerate(conv_specs):
        layers.append(Conv1D(
            in_channels, filters, kernel_size,
            seed=next_seed(), backend=backend,
        ))
        layers.append(ReLU(backend=backend))
        in_channels = filters
        # Paper pools after the 2nd and 3rd conv blocks.
        if index in (1, 2) and pool_sizes:
            layers.append(MaxPool1D(pool_size=next(pools), backend=backend))

    layers.append(Flatten(backend=backend))
    flat_dim = _shape_after_convs(input_dim, conv_specs, pool_sizes) * conv_specs[-1][1]
    layers.append(Dense(flat_dim, dense_dim, seed=next_seed(), backend=backend))
    layers.append(ReLU(backend=backend))
    if dropout_rate > 0:
        layers.append(Dropout(dropout_rate, seed=next_seed(), backend=backend))
    layers.append(Dense(dense_dim, num_classes, seed=next_seed(), backend=backend))
    layers.append(Sigmoid(backend=backend) if binary else Softmax(backend=backend))
    return Sequential(layers, backend=backend)


def create_cnn_nsl_kdd(
    input_dim: int = 125,
    num_classes: int = 5,
    binary: bool = False,
    seed: int = 42,
    backend: NumpyBackend | None = None,
) -> Sequential:
    return create_cnn_1d(
        input_dim, 1 if binary else num_classes,
        binary=binary, seed=seed, backend=backend,
    )


__all__ = ["create_cnn_1d", "create_cnn_nsl_kdd"]
