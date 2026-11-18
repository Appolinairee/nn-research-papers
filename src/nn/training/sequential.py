"""Training functions for sequential neural networks."""

from typing import Callable

import numpy as np

from src.core.types import Array
from src.nn.training.history import TrainingHistory, EpochMetrics


def train_multiclass_classifier(
    model,
    loss_fn,
    optimizer,
    X_train: Array,
    y_train: Array,
    X_val: Array | None = None,
    y_val: Array | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    regularization=None,
    scheduler=None,
    early_stopping: int | None = None,
    verbose: bool = True,
    eval_batch_size: int | None = None,
) -> TrainingHistory:
    """Train a multiclass classification model.
    
    Args:
        model: Model to train (must have forward, backward, apply_gradients methods)
        loss_fn: Loss function (must have forward, backward methods)
        optimizer: Optimizer for parameter updates
        X_train: Training features
        y_train: Training labels (one-hot encoded)
        X_val: Validation features (optional)
        y_val: Validation labels (optional)
        epochs: Number of training epochs
        batch_size: Batch size for training
        regularization: Regularization object (optional)
        scheduler: Learning rate scheduler (optional)
        early_stopping: Stop if validation loss doesn't improve for N epochs (optional)
        verbose: Print progress
        eval_batch_size: Batch size for evaluation (if None, use full dataset)
        
    Returns:
        Training history
    """
    history = []
    best_val_loss = float("inf")
    patience_counter = 0
    
    n_samples = X_train.shape[0]
    
    for epoch in range(epochs):
        # Shuffle training data
        indices = np.random.permutation(n_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        
        # Mini-batch training
        epoch_losses = []
        for i in range(0, n_samples, batch_size):
            X_batch = X_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]
            
            # Forward pass
            y_pred = model.forward(X_batch, training=True)
            loss = loss_fn.forward(y_batch, y_pred)
            
            # Add regularization penalty
            if regularization is not None:
                loss += regularization.penalty(model)
            
            epoch_losses.append(loss)
            
            # Backward pass
            dA = loss_fn.backward()
            model.backward(dA)
            
            # Update parameters
            if regularization is not None:
                regularization.apply(model, optimizer)
            else:
                model.apply_gradients(optimizer)
        
        # Evaluate on training set
        train_loss, train_acc = _evaluate_in_batches(
            model, loss_fn, X_train, y_train, eval_batch_size
        )
        
        # Evaluate on validation set
        val_loss, val_acc = None, None
        if X_val is not None and y_val is not None:
            val_loss, val_acc = _evaluate_in_batches(
                model, loss_fn, X_val, y_val, eval_batch_size
            )
            
            # Learning rate scheduling
            if scheduler is not None:
                scheduler.step(val_loss, optimizer)
            
            # Early stopping
            if early_stopping is not None:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping:
                        if verbose:
                            print(f"Early stopping at epoch {epoch + 1}")
                        break
        
        # Record metrics
        metrics = EpochMetrics(
            epoch=epoch + 1,
            loss=train_loss,
            accuracy=train_acc,
            val_loss=val_loss,
            val_accuracy=val_acc,
        )
        history.append(metrics)
        
        # Print progress
        if verbose and (epoch + 1) % 10 == 0:
            msg = f"Epoch {epoch + 1}/{epochs} - loss: {train_loss:.4f} - acc: {train_acc:.4f}"
            if val_loss is not None:
                msg += f" - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"
            print(msg)
    
    return TrainingHistory(epochs=history)


def _evaluate_in_batches(model, loss_fn, X: Array, y: Array, batch_size: int | None) -> tuple[float, float]:
    """Evaluate model on dataset, optionally in batches.
    
    Args:
        model: Model to evaluate
        loss_fn: Loss function
        X: Features
        y: Labels (one-hot encoded)
        batch_size: Batch size (if None, evaluate on full dataset)
        
    Returns:
        Tuple of (loss, accuracy)
    """
    if batch_size is None:
        # Evaluate on full dataset
        y_pred = model.predict_proba(X)
        loss = loss_fn.forward(y, y_pred)
        accuracy = np.mean(np.argmax(y_pred, axis=1) == np.argmax(y, axis=1))
        return loss, accuracy
    
    # Evaluate in batches
    n_samples = X.shape[0]
    losses = []
    correct = 0
    
    for i in range(0, n_samples, batch_size):
        X_batch = X[i:i + batch_size]
        y_batch = y[i:i + batch_size]
        
        y_pred = model.predict_proba(X_batch)
        loss = loss_fn.forward(y_batch, y_pred)
        losses.append(loss * len(X_batch))
        
        correct += np.sum(np.argmax(y_pred, axis=1) == np.argmax(y_batch, axis=1))
    
    avg_loss = sum(losses) / n_samples
    accuracy = correct / n_samples
    
    return avg_loss, accuracy


def train_binary_classifier(
    model,
    X: Array,
    y: Array,
    loss,
    optimizer,
    epochs: int = 100,
    batch_size: int = 32,
    shuffle: bool = True,
    seed: int | None = None,
    verbose: bool = False,
) -> TrainingHistory:
    """Train a binary classification model.
    
    Args:
        model: Model to train
        X: Training features
        y: Training labels (0 or 1, shape (n, 1))
        loss: Loss function (BinaryCrossEntropy)
        optimizer: Optimizer for parameter updates
        epochs: Number of training epochs
        batch_size: Batch size for training
        shuffle: Whether to shuffle data each epoch
        seed: Random seed for reproducibility
        verbose: Print progress
        
    Returns:
        Training history
    """
    if seed is not None:
        np.random.seed(seed)
    
    history = []
    n_samples = X.shape[0]
    
    for epoch in range(epochs):
        # Shuffle training data
        if shuffle:
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
        else:
            X_shuffled = X
            y_shuffled = y
        
        # Mini-batch training
        for i in range(0, n_samples, batch_size):
            X_batch = X_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]
            
            # Forward pass
            y_pred = model.forward(X_batch, training=True)
            loss.forward(y_batch, y_pred)
            
            # Backward pass
            dA = loss.backward()
            model.backward(dA)
            
            # Update parameters
            model.apply_gradients(optimizer)
        
        # Evaluate on full dataset
        y_pred_train = model.predict_proba(X)
        train_loss = loss.forward(y, y_pred_train)
        train_acc = np.mean((y_pred_train > 0.5) == (y > 0.5))
        
        # Record metrics
        metrics = EpochMetrics(
            epoch=epoch + 1,
            loss=float(train_loss),
            accuracy=float(train_acc),
            val_loss=None,
            val_accuracy=None,
        )
        history.append(metrics)
        
        # Print progress
        if verbose and (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{epochs} - loss: {train_loss:.4f} - acc: {train_acc:.4f}")
    
    return TrainingHistory(epochs=history)
