"""Training functions for sequential neural networks."""

import numpy as np

from src.core.types import Array
from src.evaluation.classification import report_from_predictions
from src.nn.layers import Dense
from src.nn.training.history import EpochMetrics, TrainingHistory


def train_multiclass_classifier(
    model,
    loss_fn=None,
    optimizer=None,
    X_train: Array | None = None,
    y_train: Array | None = None,
    X_val: Array | None = None,
    y_val: Array | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    regularization=None,
    scheduler=None,
    early_stopping: int | None = None,
    verbose: bool = True,
    eval_batch_size: int | None = None,
    *,
    shuffle: bool = True,
    seed: int | None = None,
    selection_metric: str = "val_loss",
    X: Array | None = None,
    y: Array | None = None,
    loss=None,
    validation_data: tuple[Array, Array] | None = None,
    regularizer=None,
    early_stopping_patience: int | None = None,
) -> TrainingHistory:
    """Train a classifier and restore the parameters selected on validation."""
    X_train = X if X_train is None else X_train
    y_train = y if y_train is None else y_train
    loss_fn = loss if loss_fn is None else loss_fn
    regularization = regularizer if regularization is None else regularization
    early_stopping = early_stopping_patience if early_stopping is None else early_stopping
    if validation_data is not None:
        if X_val is not None or y_val is not None:
            raise ValueError("provide validation data only once")
        X_val, y_val = validation_data
    if X_train is None or y_train is None or loss_fn is None or optimizer is None:
        raise ValueError("training requires features, labels, a loss and an optimizer")
    if not len(X_train) or len(X_train) != len(y_train):
        raise ValueError("training features and labels must have the same positive length")
    if (X_val is None) != (y_val is None) or (
        X_val is not None and (not len(X_val) or len(X_val) != len(y_val))
    ):
        raise ValueError("validation features and labels must have the same positive length")
    if epochs < 1 or batch_size < 1 or (eval_batch_size is not None and eval_batch_size < 1):
        raise ValueError("epochs and batch sizes must be positive")
    if early_stopping is not None and early_stopping < 1:
        raise ValueError("early_stopping must be positive")
    if selection_metric not in {"val_loss", "val_accuracy", "val_macro_f1"}:
        raise ValueError("unsupported validation selection metric")

    backend = model.backend
    X_train, y_train = backend.asarray(X_train), backend.asarray(y_train)
    if X_val is not None:
        X_val, y_val = backend.asarray(X_val), backend.asarray(y_val)
    logits = getattr(loss_fn, "from_logits", False)
    rng = np.random.default_rng(seed)
    forward_options = {"logits": True} if logits else {}
    history = TrainingHistory([], selection_metric=selection_metric)
    best_score = float("-inf")
    best_parameters = []
    patience_counter = 0
    for epoch in range(1, epochs + 1):
        indices = rng.permutation(len(X_train)) if shuffle else np.arange(len(X_train))
        for start in range(0, len(indices), batch_size):
            batch = backend.asarray(indices[start:start + batch_size], dtype=int)
            outputs = model.forward(X_train[batch], training=True, **forward_options)
            loss_fn.forward(y_train[batch], outputs)
            model.backward(loss_fn.backward(), **forward_options)
            if regularization is not None:
                regularization.add_to_gradients(model)
            model.apply_gradients(optimizer)

        train_loss, train_accuracy, _ = _evaluate_in_batches(
            model, loss_fn, X_train, y_train, eval_batch_size
        )
        if regularization is not None:
            train_loss += regularization.penalty(model)
        metrics = EpochMetrics(epoch, train_loss, train_accuracy)
        history.epochs.append(metrics)
        if X_val is None:
            continue

        metrics.val_loss, metrics.val_accuracy, metrics.val_macro_f1 = _evaluate_in_batches(
            model, loss_fn, X_val, y_val, eval_batch_size,
            macro_f1=selection_metric == "val_macro_f1",
        )
        if scheduler is not None:
            scheduler.step(metrics.val_loss, optimizer)
        score = getattr(metrics, selection_metric)
        if selection_metric == "val_loss":
            score = -score
        if score > best_score:
            best_score = score
            best_parameters = [
                (layer, layer.W.copy(), layer.b.copy())
                for layer in model.layers if isinstance(layer, Dense)
            ]
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} - loss: {train_loss:.4f} - val_loss: {metrics.val_loss:.4f}", flush=True)
        if early_stopping is not None and patience_counter >= early_stopping:
            break

    for layer, weights, biases in best_parameters:
        layer.W, layer.b = weights, biases
    return history


def _evaluate_in_batches(model, loss_fn, X, y, batch_size, *, macro_f1=False):
    backend = model.backend
    xp = backend.xp
    batch_size = len(X) if batch_size is None else batch_size
    predict = model.predict_logits if getattr(loss_fn, "from_logits", False) else model.predict_proba
    predicted = []
    total_loss = 0.0
    for start in range(0, len(X), batch_size):
        outputs = predict(X[start:start + batch_size])
        labels = y[start:start + batch_size]
        total_loss += loss_fn.forward(labels, outputs) * len(labels)
        predicted.append(xp.argmax(outputs, axis=1))
    predicted = xp.concatenate(predicted)
    actual = xp.argmax(y, axis=1)
    accuracy = backend.scalar(xp.mean(predicted == actual))
    f1 = None
    if macro_f1:
        f1 = report_from_predictions(
            backend.to_host(actual), backend.to_host(predicted), y.shape[1]
        ).macro_f1
    return total_loss / len(X), accuracy, f1


def _evaluate_binary_in_batches(model, loss_fn, X, y, batch_size, *, macro_f1=False):
    backend = model.backend
    xp = backend.xp
    batch_size = len(X) if batch_size is None else batch_size
    total_loss = 0.0
    predicted, actual = [], []
    for start in range(0, len(X), batch_size):
        outputs = model.predict_proba(X[start:start + batch_size])
        labels = y[start:start + batch_size]
        total_loss += loss_fn.forward(labels, outputs) * len(labels)
        predicted.append((outputs > 0.5).astype(int).reshape(-1))
        actual.append(labels.reshape(-1).astype(int))
    predicted = xp.concatenate(predicted)
    actual = xp.concatenate(actual)
    accuracy = backend.scalar(xp.mean(predicted == actual))
    f1 = None
    if macro_f1:
        f1 = report_from_predictions(
            backend.to_host(actual), backend.to_host(predicted), 2
        ).macro_f1
    return total_loss / len(X), accuracy, f1


def train_binary_classifier(
    model,
    X: Array | None = None,
    y: Array | None = None,
    loss=None,
    optimizer=None,
    epochs: int = 100,
    batch_size: int = 32,
    shuffle: bool = True,
    seed: int | None = None,
    verbose: bool = False,
    X_val: Array | None = None,
    y_val: Array | None = None,
    early_stopping: int | None = None,
    eval_batch_size: int | None = None,
    selection_metric: str = "val_loss",
    loss_fn=None,
) -> TrainingHistory:
    """Train a binary classifier and restore the parameters selected on validation."""
    loss_fn = loss if loss_fn is None else loss_fn
    if loss_fn is None:
        raise ValueError("training requires a loss")
    if X is None or y is None or optimizer is None:
        raise ValueError("training requires features, labels and an optimizer")
    if not len(X) or len(X) != len(y):
        raise ValueError("training features and labels must have the same positive length")
    if (X_val is None) != (y_val is None) or (
        X_val is not None and (not len(X_val) or len(X_val) != len(y_val))
    ):
        raise ValueError("validation features and labels must have the same positive length")
    if epochs < 1 or batch_size < 1 or (eval_batch_size is not None and eval_batch_size < 1):
        raise ValueError("epochs and batch sizes must be positive")
    if early_stopping is not None and early_stopping < 1:
        raise ValueError("early_stopping must be positive")
    if selection_metric not in {"val_loss", "val_accuracy", "val_macro_f1"}:
        raise ValueError("unsupported validation selection metric")

    backend = model.backend
    X, y = backend.asarray(X), backend.asarray(y)
    if X_val is not None:
        X_val, y_val = backend.asarray(X_val), backend.asarray(y_val)
    rng = np.random.default_rng(seed)
    history = TrainingHistory([], selection_metric=selection_metric)
    best_score = float("-inf")
    best_parameters = []
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        indices = rng.permutation(len(X)) if shuffle else np.arange(len(X))
        for start in range(0, len(indices), batch_size):
            batch = backend.asarray(indices[start:start + batch_size], dtype=int)
            outputs = model.forward(X[batch], training=True)
            loss_fn.forward(y[batch], outputs)
            model.backward(loss_fn.backward())
            model.apply_gradients(optimizer)

        train_loss, train_accuracy, _ = _evaluate_binary_in_batches(
            model, loss_fn, X, y, eval_batch_size
        )
        metrics = EpochMetrics(epoch, train_loss, train_accuracy)
        history.epochs.append(metrics)
        if X_val is None:
            continue

        metrics.val_loss, metrics.val_accuracy, metrics.val_macro_f1 = _evaluate_binary_in_batches(
            model, loss_fn, X_val, y_val, eval_batch_size,
            macro_f1=selection_metric == "val_macro_f1",
        )
        score = getattr(metrics, selection_metric)
        if selection_metric == "val_loss":
            score = -score
        if score > best_score:
            best_score = score
            best_parameters = [
                (layer, layer.W.copy(), layer.b.copy())
                for layer in model.layers if isinstance(layer, Dense)
            ]
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} - loss: {train_loss:.4f} - val_loss: {metrics.val_loss:.4f}", flush=True)
        if early_stopping is not None and patience_counter >= early_stopping:
            break

    for layer, weights, biases in best_parameters:
        layer.W, layer.b = weights, biases
    return history
