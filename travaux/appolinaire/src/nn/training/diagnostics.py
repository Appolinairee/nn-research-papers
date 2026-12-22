"""Training diagnostics and monitoring."""

from dataclasses import dataclass

import numpy as np

from src.core.types import Array


@dataclass
class LayerDiagnostics:
    """Diagnostics for a single layer.
    
    Attributes:
        name: Layer name or index
        activation_mean: Mean of activations
        activation_std: Standard deviation of activations
        gradient_mean: Mean of gradients (if available)
        gradient_std: Standard deviation of gradients (if available)
        weight_mean: Mean of weights (if applicable)
        weight_std: Standard deviation of weights (if applicable)
    """
    name: str
    activation_mean: float
    activation_std: float
    gradient_mean: float | None = None
    gradient_std: float | None = None
    weight_mean: float | None = None
    weight_std: float | None = None


def collect_diagnostics(model, X: Array) -> list[LayerDiagnostics]:
    """Collect diagnostic information from model layers.
    
    Args:
        model: Sequential model
        X: Input data
        
    Returns:
        List of layer diagnostics
    """
    diagnostics = []
    
    # Forward pass to collect activations
    A = X
    for i, layer in enumerate(model.layers):
        if hasattr(layer, 'forward'):
            A = layer.forward(A)
            
            diag = LayerDiagnostics(
                name=f"layer_{i}_{type(layer).__name__}",
                activation_mean=float(np.mean(A)),
                activation_std=float(np.std(A)),
            )
            
            # Add weight statistics if available
            if hasattr(layer, 'W'):
                diag.weight_mean = float(np.mean(layer.W))
                diag.weight_std = float(np.std(layer.W))
            
            diagnostics.append(diag)
    
    return diagnostics
