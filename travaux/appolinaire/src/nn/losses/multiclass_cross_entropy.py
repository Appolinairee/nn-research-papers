from __future__ import annotations

from dataclasses import dataclass, field

from src.core.backend import NumpyBackend
from src.core.types import Array

from ._log_softmax import log_softmax, log_softmax_backward


@dataclass
class MulticlassCrossEntropy:
    eps: float = 1e-12
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    from_logits: bool = False
    _gradient: Array | None = field(init=False, default=None, repr=False)

    def forward(self, y_true: Array, y_pred: Array) -> float:
        xp = self.backend.xp
        y_true = self.backend.asarray(y_true)
        y_pred = self.backend.asarray(y_pred)
        if self.from_logits:
            log_probabilities = log_softmax(y_pred, self.backend)
            self._gradient = log_softmax_backward(-y_true, log_probabilities, self.backend)
        else:
            probabilities = xp.clip(y_pred, self.eps, 1.0 - self.eps)
            log_probabilities = xp.log(probabilities)
            inside = (y_pred >= self.eps) & (y_pred <= 1.0 - self.eps)
            self._gradient = xp.where(inside, -y_true / probabilities, 0.0)
        return self.backend.scalar(-xp.sum(y_true * log_probabilities) / len(y_true))

    def backward(self) -> Array:
        if self._gradient is None:
            raise ValueError("forward must be called before backward")
        return self._gradient / len(self._gradient)
