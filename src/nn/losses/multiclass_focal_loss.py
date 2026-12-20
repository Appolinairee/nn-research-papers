from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from src.core.backend import NumpyBackend
from src.core.types import Array

from ._log_softmax import log_softmax, log_softmax_backward


@dataclass
class MulticlassFocalLoss:
    """Multiclass focal loss with a global coefficient or one per class.

    With logits, soft labels average the per-class focal terms using the
    target distribution. One-hot labels select only the true class term.
    """

    gamma: float = 2.0
    alpha: float = 0.25
    eps: float = 1e-12
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    from_logits: bool = False
    class_weights: tuple[float, ...] | None = None
    _gradient: Array | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("gamma must be finite and non-negative")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if self.class_weights is not None and (
            not len(self.class_weights)
            or any(not isfinite(weight) or weight <= 0 for weight in self.class_weights)
        ):
            raise ValueError("class weights must be finite and positive")

    def forward(self, y_true: Array, y_pred: Array) -> float:
        xp = self.backend.xp
        y_true = self.backend.asarray(y_true)
        y_pred = self.backend.asarray(y_pred)
        weights = self.alpha
        if self.class_weights is not None:
            if len(self.class_weights) != y_true.shape[1]:
                raise ValueError("provide one weight per class")
            weights = self.alpha * self.backend.asarray(self.class_weights)

        if self.from_logits:
            log_p = log_softmax(y_pred, self.backend)
            loss, derivative = self._terms(log_p, y_true * weights)
            self._gradient = log_softmax_backward(derivative, log_p, self.backend)
        else:
            clipped = xp.clip(y_pred, self.eps, 1.0 - self.eps)
            true_probability = xp.sum(y_true * clipped, axis=1)
            loss, derivative = self._terms(xp.log(true_probability), xp.sum(y_true * weights, axis=1))
            inside = (y_pred >= self.eps) & (y_pred <= 1.0 - self.eps)
            self._gradient = inside * y_true * (derivative / true_probability)[:, None]
        return self.backend.scalar(xp.sum(loss) / len(y_true))

    def _terms(self, log_p: Array, weights: Array) -> tuple[Array, Array]:
        xp = self.backend.xp
        remaining = -xp.expm1(log_p)
        focus = remaining ** self.gamma
        loss = -weights * focus * log_p
        # dL/d(log p) = -w (1-p)^gamma [1 + gamma p (-log p)/(1-p)].
        safe_remaining = xp.where(remaining > 0, remaining, 1.0)
        derivative = -weights * focus * (
            1.0 + self.gamma * xp.exp(log_p) * (-log_p / safe_remaining)
        )
        return loss, derivative

    def backward(self) -> Array:
        if self._gradient is None:
            raise ValueError("forward must be called before backward")
        return self._gradient / len(self._gradient)
