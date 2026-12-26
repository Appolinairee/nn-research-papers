from __future__ import annotations

from dataclasses import dataclass, field

from src.core.backend import NumpyBackend
from src.core.types import Array


@dataclass
class MaxPool1D:
    """1D max pooling over the step axis.

    Input:  (batch, steps, channels)
    Output: (batch, out_steps, channels)
    out_steps = (steps - pool_size) // stride + 1  (windows may overlap if stride < pool_size)
    Ties resolve to the earliest window position.
    """

    pool_size: int
    stride: int | None = None
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    _cached_X: Array | None = field(init=False, default=None, repr=False)
    _cached_out_steps: int | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if self.pool_size < 1:
            raise ValueError("pool_size must be positive")
        if self.stride is None:
            self.stride = self.pool_size
        if self.stride < 1:
            raise ValueError("stride must be positive")

    def forward(self, X: Array) -> Array:
        xp = self.backend.xp
        X = self.backend.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"expected input (batch, steps, channels), got {X.shape}")
        steps = X.shape[1]
        out_steps = (steps - self.pool_size) // self.stride + 1
        if out_steps < 1:
            raise ValueError("pool_size larger than input sequence")
        out = None
        for j in range(self.pool_size):
            window = X[:, j:j + self.stride * out_steps:self.stride, :]
            out = window if out is None else xp.maximum(out, window)
        self._cached_X = X
        self._cached_out_steps = out_steps
        return out

    def backward(self, dY: Array) -> Array:
        if self._cached_X is None or self._cached_out_steps is None:
            raise ValueError("forward must be called before backward")
        xp = self.backend.xp
        X, out_steps = self._cached_X, self._cached_out_steps
        dY = self.backend.asarray(dY)
        # Recompute the pooled output to locate argmax positions.
        pooled = None
        windows = []
        for j in range(self.pool_size):
            window = X[:, j:j + self.stride * out_steps:self.stride, :]
            windows.append(window)
            pooled = window if pooled is None else xp.maximum(pooled, window)
        dX = xp.zeros_like(X)
        first_max = xp.ones(pooled.shape, dtype=bool)
        for j, window in enumerate(windows):
            match = window == pooled
            take = match & first_max
            dX[:, j:j + self.stride * out_steps:self.stride, :] += xp.where(
                take, dY, 0.0
            )
            first_max = first_max & ~match
        return dX
