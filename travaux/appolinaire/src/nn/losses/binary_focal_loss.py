from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from src.core.backend import NumpyBackend
from src.core.types import Array


@dataclass
class BinaryFocalLoss:
    """Binary focal loss on probabilities, averaged over the batch.

    pt = p if y == 1 else 1 - p
    loss = -alpha_t (1 - pt)^gamma log(pt)
    alpha_t = alpha for positives, 1 - alpha for negatives (Lin et al.).
    y_true and y_pred have shape (n, 1).
    """

    gamma: float = 2.0
    alpha: float = 0.25
    eps: float = 1e-12
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    pos_weight: float | None = None
    _cached_y_true: Array | None = field(init=False, default=None, repr=False)
    _cached_pt: Array | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("gamma must be finite and non-negative")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")

    def forward(self, y_true: Array, y_pred: Array) -> float:
        xp = self.backend.xp
        y_true = self.backend.asarray(y_true)
        y_pred = self.backend.asarray(y_pred)
        p = xp.clip(y_pred, self.eps, 1.0 - self.eps)
        pt = y_true * p + (1.0 - y_true) * (1.0 - p)
        pt = xp.clip(pt, self.eps, 1.0 - self.eps)
        alpha_t = self.alpha * y_true + (1.0 - self.alpha) * (1.0 - y_true)
        if self.pos_weight is not None:
            alpha_t = alpha_t * xp.where(y_true > 0.5, self.pos_weight, 1.0)
        remaining = 1.0 - pt
        loss = -alpha_t * remaining ** self.gamma * xp.log(pt)
        self._cached_y_true = y_true
        self._cached_pt = pt
        return self.backend.scalar(xp.mean(loss))

    def backward(self) -> Array:
        if self._cached_y_true is None or self._cached_pt is None:
            raise ValueError("forward must be called before backward")
        xp = self.backend.xp
        y, pt = self._cached_y_true, self._cached_pt
        alpha_t = self.alpha * y + (1.0 - self.alpha) * (1.0 - y)
        if self.pos_weight is not None:
            alpha_t = alpha_t * xp.where(y > 0.5, self.pos_weight, 1.0)
        remaining = xp.clip(1.0 - pt, 1e-12, None)
        # dL/dpt = -a (1-pt)^g [1/pt - g log(pt)/(1-pt)]
        dL_dpt = -alpha_t * remaining ** self.gamma * (
            1.0 / pt - self.gamma * xp.log(pt) / remaining
        )
        # dpt/dp = 2y - 1 ; then average over the batch
        dL_dp = dL_dpt * (2.0 * y - 1.0)
        return dL_dp / len(y)
