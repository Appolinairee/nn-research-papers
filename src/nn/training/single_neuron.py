"""Training utilities for single neuron models."""

from dataclasses import dataclass
from typing import List

import numpy as np

from src.core.types import Array


@dataclass
class TrainingStep:
    """Single training step record.
    
    Attributes:
        epoch: Epoch number
        cost: Cost value
        w: Weight parameters
        b: Bias parameter
    """
    epoch: int
    cost: float
    w: Array
    b: float


def build_batches(X: Array, y: Array, batch_size: int, seed: int | None = None) -> List[tuple[Array, Array]]:
    """Build batches from dataset.
    
    Args:
        X: Features
        y: Labels
        batch_size: Batch size
        seed: Random seed for shuffling
        
    Returns:
        List of (X_batch, y_batch) tuples
    """
    n_samples = X.shape[0]
    
    # Shuffle indices
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    
    # Build batches
    batches = []
    for i in range(0, n_samples, batch_size):
        batch_indices = indices[i:i + batch_size]
        batches.append((X[batch_indices], y[batch_indices]))
    
    return batches


def run_single_neuron_training(
    neuron,
    X: Array,
    y: Array,
    epochs: int = 100,
    batch_size: int | None = None,
    seed: int | None = None,
) -> List[TrainingStep]:
    """Train a single neuron model.
    
    Args:
        neuron: SingleNeuron instance with train_step method
        X: Training features
        y: Training labels
        epochs: Number of epochs
        batch_size: Batch size (if None, use full dataset)
        seed: Random seed
        
    Returns:
        List of training steps
    """
    history = []
    current_neuron = neuron
    
    for epoch in range(epochs):
        if batch_size is None:
            # Full batch gradient descent
            current_neuron = current_neuron.train_step(X, y, lr=neuron.lr if hasattr(neuron, 'lr') else 0.01)
        else:
            # Mini-batch gradient descent
            batches = build_batches(X, y, batch_size, seed=seed)
            for X_batch, y_batch in batches:
                current_neuron = current_neuron.train_step(X_batch, y_batch, lr=neuron.lr if hasattr(neuron, 'lr') else 0.01)
        
        # Record step
        cost = current_neuron.cost(X, y)
        history.append(TrainingStep(
            epoch=epoch,
            cost=cost,
            w=current_neuron.w.copy(),
            b=current_neuron.b,
        ))
    
    return history
