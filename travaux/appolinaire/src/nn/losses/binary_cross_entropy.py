from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.core.backend import NumpyBackend
from src.core.types import Array


def bernoulli_nll(y: float, p: float, eps: float = 1e-12) -> float:
    p = float(np.clip(p, eps, 1.0 - eps))
    return float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def dataset_binary_cross_entropy(y: Array, p: Array, eps: float = 1e-12) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    p = np.clip(p, eps, 1.0 - eps)
    loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(np.mean(loss))


@dataclass
class BinaryCrossEntropy:
    """Binary cross-entropy on probabilities, averaged over the batch.

    y_true and y_pred have shape (n, 1). backward() returns dL/dy_pred
    (mean over the batch); the Sigmoid layer applies its own derivative.
    """

    eps: float = 1e-12
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    pos_weight: float | None = None
    _cached_y_true: Array | None = field(init=False, default=None, repr=False)
    _cached_y_pred: Array | None = field(init=False, default=None, repr=False)

    def forward(self, y_true: Array, y_pred: Array) -> float:
        xp = self.backend.xp
        y_true = self.backend.asarray(y_true)
        y_pred = self.backend.asarray(y_pred)
        probabilities = xp.clip(y_pred, self.eps, 1.0 - self.eps)
        weights = xp.ones_like(y_true) if self.pos_weight is None else xp.where(
            y_true > 0.5, self.pos_weight, 1.0
        )
        loss = -(weights * (y_true * xp.log(probabilities)
                            + (1.0 - y_true) * xp.log(1.0 - probabilities)))
        self._cached_y_true = y_true
        self._cached_y_pred = probabilities
        return self.backend.scalar(xp.mean(loss))

    def backward(self) -> Array:
        if self._cached_y_true is None or self._cached_y_pred is None:
            raise ValueError("forward must be called before backward")
        xp = self.backend.xp
        y, p = self._cached_y_true, self._cached_y_pred
        weights = xp.ones_like(y) if self.pos_weight is None else xp.where(
            y > 0.5, self.pos_weight, 1.0
        )
        gradient = -weights * (y / p - (1.0 - y) / (1.0 - p))
        return gradient / len(y)
