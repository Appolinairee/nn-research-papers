"""Regularization techniques for neural networks."""

from dataclasses import dataclass

import numpy as np


@dataclass
class L2Regularization:
    """L2 (Ridge) regularization.
    
    Adds penalty proportional to the square of the magnitude of parameters.
    
    Attributes:
        lambda_: Regularization strength
    """
    lambda_: float = 0.01
    
    def penalty(self, model) -> float:
        """Calculate regularization penalty.
        
        Args:
            model: Model with layers that have weights
            
        Returns:
            Regularization penalty value
        """
        penalty = 0.0
        
        for layer in model.layers:
            if hasattr(layer, 'W'):
                penalty += np.sum(layer.W ** 2)
        
        return 0.5 * self.lambda_ * penalty
    
    def apply(self, model, optimizer) -> None:
        """Apply regularization during parameter update.
        
        Args:
            model: Model with layers
            optimizer: Optimizer to use for updates
        """
        for layer in model.layers:
            if hasattr(layer, 'W') and hasattr(layer, 'dW'):
                # Add L2 gradient: dW += lambda * W
                regularized_dW = layer.dW + self.lambda_ * layer.W
                layer.W = optimizer.step(layer.W, regularized_dW, param_id=f"{id(layer)}_W")
            
            if hasattr(layer, 'b') and hasattr(layer, 'db'):
                # Bias is typically not regularized, but we update it
                layer.b = optimizer.step(layer.b, layer.db, param_id=f"{id(layer)}_b")
