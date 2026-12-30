from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from src.core.backend import NumpyBackend
from src.core.types import Array


@dataclass
class MulticlassAsymmetricLoss:
    """Single-label ASL (ASLSingleLabel, Ridnik et al. ICCV 2021).

    Exact port of the official implementation: softmax probabilities,
    per-class asymmetric focusing weights and label smoothing eps.

    For each class c with target indicator t_c and probability p_c:
        w_c = (1 - p_c*t_c - (1-p_c)*(1-t_c))^(gamma_pos*t_c + gamma_neg*(1-t_c))
            = (1-p*)^gamma_pos          for the true class
            = p_c^gamma_neg            for the other classes
        t'_c = t_c*(1-eps) + eps/K     (label smoothing, default eps=0.1)
        L_i  = -sum_c t'_c * log(p_c) * w_c
    """

    gamma_pos: float = 0.0
    gamma_neg: float = 4.0
    eps: float = 0.1
    clip_eps: float = 1e-12
    backend: NumpyBackend = field(default_factory=NumpyBackend, repr=False)
    _terms: tuple | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not isfinite(self.gamma_pos) or self.gamma_pos < 0:
            raise ValueError("gamma_pos must be finite and non-negative")
        if not isfinite(self.gamma_neg) or self.gamma_neg < 0:
            raise ValueError("gamma_neg must be finite and non-negative")
        if not 0 <= self.eps < 1:
            raise ValueError("eps must be in [0, 1)")

    def forward(self, y_true: Array, y_pred: Array) -> float:
        xp = self.backend.xp
        y_true = self.backend.asarray(y_true)
        y_pred = self.backend.asarray(y_pred)
        p = xp.clip(y_pred, self.clip_eps, 1.0 - self.clip_eps)
        log_p = xp.log(p)
        n_classes = p.shape[1]

        is_target = y_true > 0.5
        gamma = xp.where(is_target, self.gamma_pos, self.gamma_neg)
        # base = 1 - xs_pos - xs_neg = (1-p) for target, p otherwise
        base = xp.where(is_target, 1.0 - p, p)
        w = base ** gamma

        t_smooth = y_true * (1.0 - self.eps) + self.eps / n_classes
        loss = -xp.sum(t_smooth * log_p * w, axis=1)
        self._terms = (t_smooth, log_p, gamma, is_target, p)
        return self.backend.scalar(xp.sum(loss) / len(y_true))

    def backward(self) -> Array:
        if self._terms is None:
            raise ValueError("forward must be called before backward")
        xp = self.backend.xp
        t_smooth, log_p, gamma, is_target, p = self._terms
        w = xp.where(is_target, 1.0 - p, p) ** gamma
        # dL_i/dp_j = -t'_j * [ w_j/p_j + log(p_j) * dw_j/dp_j ]
        # w_j = base_j^gamma_j, base_j = (1-p_j) if target else p_j
        # dw_j/dp_j = gamma_j * base_j^(gamma_j-1) * d(base_j)/dp_j
        #           = -gamma_j*base^(gamma-1) for target, +gamma_j*p^(gamma-1) else
        sign = xp.where(is_target, -1.0, 1.0)  # d(base)/dp
        base = xp.where(is_target, 1.0 - p, p)
        safe_base = xp.where(base > 0, base, 1.0)
        dw_dp = gamma * sign * safe_base ** xp.maximum(gamma - 1.0, 0.0)
        dw_dp = xp.where(gamma > 0, dw_dp, 0.0)
        grad = -t_smooth * (w / p + log_p * dw_dp)
        self._terms = None
        return grad / len(grad)
