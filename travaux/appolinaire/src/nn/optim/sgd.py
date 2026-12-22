"""Stochastic Gradient Descent optimizer."""

from dataclasses import dataclass, field
from math import isfinite
from collections.abc import Hashable

from src.core.types import Array


def sgd_step(w: Array, grad: Array, lr: float) -> Array:
    """Apply a single SGD update step.
    
    Args:
        w: Current parameters
        grad: Gradient of loss with respect to parameters
        lr: Learning rate
        
    Returns:
        Updated parameters
    """
    return w - lr * grad


@dataclass
class SGD:
    """Stochastic Gradient Descent optimizer with optional momentum.
    
    Attributes:
        lr: Learning rate
        momentum: Momentum coefficient (0 = no momentum)
        velocity: Accumulated velocity for momentum (initialized on first step)
    """
    lr: float = 0.01
    momentum: float = 0.0
    velocity: dict[Hashable, Array] = field(default_factory=dict, repr=False)
    
    def __post_init__(self) -> None:
        if not isfinite(self.lr) or self.lr < 0:
            raise ValueError("lr must be finite and non-negative")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in [0, 1)")

    def step(self, w: Array, grad: Array, param_id: Hashable = "default") -> Array:
        """Apply SGD update with momentum.
        
        Args:
            w: Current parameters
            grad: Gradient
            param_id: Identifier for parameter (for tracking momentum)
            
        Returns:
            Updated parameters
        """
        if self.momentum == 0.0:
            return sgd_step(w, grad, self.lr)
        
        previous = self.velocity.get(param_id, 0.0)
        velocity = self.momentum * previous + (1.0 - self.momentum) * grad
        self.velocity[param_id] = velocity
        return sgd_step(w, velocity, self.lr)
