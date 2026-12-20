from __future__ import annotations

from dataclasses import dataclass, field

from src.core.backend import NumpyBackend
from src.core.types import Array


@dataclass
class Flatten:
    """Flattens all axes after the batch axis: (batch, ...) -> (batch, prod(...))."""

    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    _cached_shape: tuple | None = field(init=False, default=None, repr=False)

    def forward(self, X: Array) -> Array:
        X = self.backend.asarray(X)
        self._cached_shape = tuple(X.shape)
        return self.backend.xp.reshape(X, (X.shape[0], -1))

    def backward(self, dA: Array) -> Array:
        if self._cached_shape is None:
            raise ValueError("forward must be called before backward")
        dA = self.backend.asarray(dA)
        return self.backend.xp.reshape(dA, self._cached_shape)

    def apply_gradients(self, optimizer=None, *, lr=None) -> None:
        return None


@dataclass
class ExpandDims:
    """Appends a trailing singleton axis: (batch, steps) -> (batch, steps, 1)."""

    axis: int = -1
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    _cached_ndim: int | None = field(init=False, default=None, repr=False)

    def forward(self, X: Array) -> Array:
        X = self.backend.asarray(X)
        self._cached_ndim = X.ndim
        return self.backend.xp.expand_dims(X, axis=self.axis)

    def backward(self, dA: Array) -> Array:
        if self._cached_ndim is None:
            raise ValueError("forward must be called before backward")
        dA = self.backend.asarray(dA)
        axis = self.axis if self.axis >= 0 else self.axis
        return self.backend.xp.squeeze(dA, axis=axis)

    def apply_gradients(self, optimizer=None, *, lr=None) -> None:
        return None
