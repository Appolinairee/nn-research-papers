from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from src.core.backend import NumpyBackend
from src.core.types import Array


@dataclass
class BinaryAsymmetricLoss:
    """Asymmetric Loss (ASL) for binary classification, averaged over the batch.

    Ridnik et al., ICCV 2021 (arXiv:2009.14119), Eq. 7:
        L+ = -(1 - p)^gamma_pos * log(p)
        L- = -(p_m)^gamma_neg * log(1 - p_m),  p_m = max(p - margin, 0)

    Positive term is standard focal on positives; negative term applies
    asymmetric focusing (gamma_neg) plus a probability margin that zeroes
    the loss of negatives with p <= margin.
    y_true and y_pred have shape (n, 1).
    """

    gamma_pos: float = 0.0
    gamma_neg: float = 4.0
    margin: float = 0.05
    eps: float = 1e-12
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    _cached_y_true: Array | None = field(init=False, default=None, repr=False)
    _cached_p: Array | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        for name, value in (("gamma_pos", self.gamma_pos), ("gamma_neg", self.gamma_neg)):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not isfinite(self.margin) or self.margin < 0:
            raise ValueError("margin must be finite and non-negative")

    def forward(self, y_true: Array, y_pred: Array) -> float:
        xp = self.backend.xp
        y_true = self.backend.asarray(y_true)
        y_pred = self.backend.asarray(y_pred)
        p = xp.clip(y_pred, self.eps, 1.0 - self.eps)

        remaining_pos = xp.clip(1.0 - p, self.eps, None)
        loss_pos = -(remaining_pos ** self.gamma_pos) * xp.log(p)

        p_m = xp.clip(p - self.margin, 0.0, None)
        one_minus_pm = xp.clip(1.0 - p_m, self.eps, None)
        loss_neg = -(p_m ** self.gamma_neg) * xp.log(one_minus_pm)

        loss = y_true * loss_pos + (1.0 - y_true) * loss_neg
        self._cached_y_true = y_true
        self._cached_p = p
        return self.backend.scalar(xp.mean(loss))

    def backward(self) -> Array:
        if self._cached_y_true is None or self._cached_p is None:
            raise ValueError("forward must be called before backward")
        xp = self.backend.xp
        y, p = self._cached_y_true, self._cached_p

        # dL+/dp = gamma_pos * (1-p)^(gamma_pos-1) * log(p) - (1-p)^gamma_pos / p
        w = xp.clip(1.0 - p, self.eps, None)
        dpos = (self.gamma_pos * w ** (self.gamma_pos - 1.0) * xp.log(p)
                - w ** self.gamma_pos / p)

        # dL-/dp = active * p_m^(gamma_neg-1) * (p_m/(1-p_m) - gamma_neg*log(1-p_m))
        p_m = xp.clip(p - self.margin, 0.0, None)
        u = xp.clip(p_m, self.eps, None)
        v = xp.clip(1.0 - p_m, self.eps, None)
        dneg_unclipped = u ** (self.gamma_neg - 1.0) * (
            u / v - self.gamma_neg * xp.log(v)
        )
        active = (p > self.margin).astype(float)
        dneg = active * dneg_unclipped

        gradient = y * dpos + (1.0 - y) * dneg
        return gradient / len(y)
