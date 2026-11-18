"""Adam optimizer."""

from dataclasses import dataclass, field

import numpy as np

from src.core.types import Array


@dataclass
class Adam:
    """Adam optimizer (Adaptive Moment Estimation).
    
    Combines momentum and RMSprop for adaptive learning rates.
    
    Attributes:
        lr: Learning rate
        beta1: Exponential decay rate for first moment estimates
        beta2: Exponential decay rate for second moment estimates
        epsilon: Small constant for numerical stability
        m: First moment vector (mean of gradients)
        v: Second moment vector (uncentered variance of gradients)
        t: Time step counter
    """
    lr: float = 0.001
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    m: dict[str, Array] = field(default_factory=dict, repr=False)
    v: dict[str, Array] = field(default_factory=dict, repr=False)
    t: int = field(default=0, repr=False)
    
    def step(self, w: Array, grad: Array, param_id: str = "default") -> Array:
        """Apply Adam update.
        
        Args:
            w: Current parameters
            grad: Gradient
            param_id: Identifier for parameter
            
        Returns:
            Updated parameters
        """
        # Initialize moment estimates if needed
        if param_id not in self.m:
            self.m[param_id] = np.zeros_like(w)
            self.v[param_id] = np.zeros_like(w)
        
        # Increment time step
        self.t += 1
        
        # Update biased first moment estimate
        self.m[param_id] = self.beta1 * self.m[param_id] + (1 - self.beta1) * grad
        
        # Update biased second raw moment estimate
        self.v[param_id] = self.beta2 * self.v[param_id] + (1 - self.beta2) * (grad ** 2)
        
        # Compute bias-corrected first moment estimate
        m_hat = self.m[param_id] / (1 - self.beta1 ** self.t)
        
        # Compute bias-corrected second raw moment estimate
        v_hat = self.v[param_id] / (1 - self.beta2 ** self.t)
        
        # Update parameters
        return w - self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
