"""Adam with independent moment estimates and step counters per parameter."""

from collections.abc import Hashable
from dataclasses import dataclass, field
from math import isfinite

from src.core.types import Array


@dataclass
class Adam:
    lr: float = 0.001
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    decay: float = 0.0
    m: dict[Hashable, Array] = field(default_factory=dict, init=False, repr=False)
    v: dict[Hashable, Array] = field(default_factory=dict, init=False, repr=False)
    t: dict[Hashable, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isfinite(self.lr) or self.lr < 0 or not isfinite(self.decay) or self.decay < 0:
            raise ValueError("lr and decay must be finite and non-negative")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if not isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")

    def step(self, w: Array, grad: Array, param_id: Hashable = "default") -> Array:
        """Use a stable param_id per tensor when updating multiple tensors."""
        step = self.t.get(param_id, 0) + 1
        self.t[param_id] = step
        first = self.beta1 * self.m.get(param_id, 0.0) + (1 - self.beta1) * grad
        second = self.beta2 * self.v.get(param_id, 0.0) + (1 - self.beta2) * grad ** 2
        self.m[param_id] = first
        self.v[param_id] = second
        first_corrected = first / (1 - self.beta1 ** step)
        second_corrected = second / (1 - self.beta2 ** step)
        lr = self.lr / (1 + self.decay * (step - 1))
        return w - lr * first_corrected / (second_corrected ** 0.5 + self.epsilon)
