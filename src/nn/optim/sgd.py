"""Stochastic Gradient Descent optimizer."""

from dataclasses import dataclass, field

import numpy as np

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
    velocity: dict[str, Array] = field(default_factory=dict, repr=False)
    
    def step(self, w: Array, grad: Array, param_id: str = "default") -> Array:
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
        
        # Initialize velocity if needed
        if param_id not in self.velocity:
            self.velocity[param_id] = np.zeros_like(w)
        
        # Update velocity: v = momentum * v + lr * grad
        self.velocity[param_id] = self.momentum * self.velocity[param_id] + self.lr * grad
        
        # Update parameters: w = w - v
        return w - self.velocity[param_id]
