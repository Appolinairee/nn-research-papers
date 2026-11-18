"""NSL-KDD experiment configuration and runner."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.core.types import Array


@dataclass
class NSLKDDModelConfig:
    """Configuration for NSL-KDD experiment.
    
    Attributes:
        architecture: Layer sizes for DNN (e.g., [512, 256, 128])
        loss_type: Type of loss function ('cross_entropy' or 'focal_loss')
        focal_gamma: Gamma parameter for focal loss
        learning_rate: Learning rate for optimizer
        batch_size: Batch size for training
        epochs: Number of training epochs
        optimizer: Optimizer type ('sgd' or 'adam')
        early_stopping: Patience for early stopping (None to disable)
    """
    architecture: list[int]
    loss_type: Literal["cross_entropy", "focal_loss"] = "cross_entropy"
    focal_gamma: float = 2.0
    learning_rate: float = 0.001
    batch_size: int = 128
    epochs: int = 100
    optimizer: Literal["sgd", "adam"] = "adam"
    early_stopping: int | None = 10


def run_nsl_kdd_comparison(
    X_train: Array,
    y_train: Array,
    X_val: Array,
    y_val: Array,
    X_test: Array,
    y_test: Array,
    config: NSLKDDModelConfig,
    seed: int = 42,
):
    """Run NSL-KDD experiment with given configuration.
    
    Args:
        X_train: Training features
        y_train: Training labels (one-hot)
        X_val: Validation features
        y_val: Validation labels (one-hot)
        X_test: Test features
        y_test: Test labels (one-hot)
        config: Experiment configuration
        seed: Random seed
        
    Returns:
        Dictionary with model, history, and test metrics
    """
    from src.nn.models import Sequential
    from src.nn.layers import Dense
    from src.nn.activations import ReLU, Softmax
    from src.nn.losses import MulticlassCrossEntropy, MulticlassFocalLoss
    from src.nn.optim import SGD, Adam
    from src.nn.training import train_multiclass_classifier
    
    np.random.seed(seed)
    
    # Build model
    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]
    
    layers = []
    prev_dim = input_dim
    
    for hidden_dim in config.architecture:
        layers.append(Dense(input_dim=prev_dim, output_dim=hidden_dim, seed=seed))
        layers.append(ReLU())
        prev_dim = hidden_dim
    
    # Output layer
    layers.append(Dense(input_dim=prev_dim, output_dim=output_dim, seed=seed))
    layers.append(Softmax())
    
    model = Sequential(layers)
    
    # Loss function
    if config.loss_type == "focal_loss":
        loss_fn = MulticlassFocalLoss(gamma=config.focal_gamma)
    else:
        loss_fn = MulticlassCrossEntropy()
    
    # Optimizer
    if config.optimizer == "adam":
        optimizer = Adam(lr=config.learning_rate)
    else:
        optimizer = SGD(lr=config.learning_rate)
    
    # Train
    history = train_multiclass_classifier(
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=config.epochs,
        batch_size=config.batch_size,
        early_stopping=config.early_stopping,
        verbose=True,
    )
    
    # Evaluate on test set
    y_pred = model.predict_proba(X_test)
    test_loss = loss_fn.forward(y_test, y_pred)
    test_accuracy = np.mean(np.argmax(y_pred, axis=1) == np.argmax(y_test, axis=1))
    
    return {
        "model": model,
        "history": history,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
    }
