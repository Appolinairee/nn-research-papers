"""Metrics for neural network evaluation."""

import numpy as np

from src.core.types import Array


def multiclass_accuracy(y_true: Array, y_pred: Array) -> float:
    """Calculate multiclass classification accuracy.
    
    Args:
        y_true: True labels (one-hot encoded or class indices)
        y_pred: Predicted probabilities (one-hot encoded or class indices)
        
    Returns:
        Accuracy score between 0 and 1
    """
    # Convert to class indices if one-hot encoded
    if y_true.ndim > 1 and y_true.shape[1] > 1:
        y_true = np.argmax(y_true, axis=1)
    
    if y_pred.ndim > 1 and y_pred.shape[1] > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    return np.mean(y_true == y_pred)
