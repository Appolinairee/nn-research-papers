"""Paired NSL-KDD experiments with validation-based model selection."""

from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Literal

import numpy as np

from src.core.backend import NumpyBackend
from src.core.types import Array
from src.data.nsl_kdd import NSLKDD_CLASSES, NSLKDDData
from src.evaluation.classification import ClassificationReport, evaluate_multiclass, report_from_predictions
from src.models.dnn import create_dnn_binary, create_dnn_nsl_kdd
from src.nn.activations import Dropout, Softmax
from src.nn.layers import Dense
from src.nn.losses import (
    BinaryAsymmetricLoss,
    BinaryCrossEntropy,
    BinaryFocalLoss,
    MulticlassAsymmetricLoss,
    MulticlassCrossEntropy,
    MulticlassFocalLoss,
    dataset_binary_cross_entropy,
)
from src.nn.models import Sequential
from src.nn.optim import Adam, SGD
from src.nn.training import TrainingHistory, train_binary_classifier, train_multiclass_classifier


@dataclass
class NSLKDDModelConfig:
    architecture: list[int] = field(default_factory=lambda: [512, 256, 128])
    loss_type: Literal["cross_entropy", "focal_loss"] = "cross_entropy"
    focal_gamma: float = 2.0
    learning_rate: float = 0.001
    batch_size: int = 128
    epochs: int = 100
    optimizer: Literal["sgd", "adam"] = "adam"
    early_stopping: int | None = 10
    focal_alpha: float = 1.0
    adam_decay: float = 0.0
    dropout_rate: float = 0.01
    eval_batch_size: int = 2048
    dropout_after: tuple[int, ...] | None = None
    selection_metric: str = "val_macro_f1"
    tune_threshold: bool = False


@dataclass
class NSLKDDResult:
    model: Sequential
    history: TrainingHistory
    report: ClassificationReport
    probabilities: np.ndarray
    hidden_activations: np.ndarray
    test_loss: float
    elapsed_seconds: float
    threshold: float = 0.5


def build_nsl_kdd_model(config, input_dim, class_count=len(NSLKDD_CLASSES), *, seed=42, backend=None):
    return create_dnn_nsl_kdd(
        input_dim, class_count, config.architecture, config.dropout_rate, seed, backend,
        dropout_after=config.dropout_after,
    )


def build_nsl_kdd_cross_entropy(backend=None):
    return MulticlassCrossEntropy(backend=backend or NumpyBackend(), from_logits=True)


def build_nsl_kdd_loss(config, backend=None, *, class_weights=None):
    return MulticlassFocalLoss(
        gamma=config.focal_gamma, alpha=config.focal_alpha, backend=backend or NumpyBackend(),
        from_logits=True, class_weights=class_weights,
    )


def build_nsl_kdd_losses(config, backend=None):
    return {
        "cross_entropy": build_nsl_kdd_cross_entropy(backend),
        "focal_loss": build_nsl_kdd_loss(config, backend),
    }


def extract_penultimate_activation(model, X):
    layers = model.layers[:-1] if isinstance(model.layers[-1], Softmax) else model.layers
    if not layers or not isinstance(layers[-1], Dense):
        raise ValueError("expected a final Dense classification layer")
    activations = model.backend.asarray(X)
    for layer in layers[:-1]:
        if isinstance(layer, Dropout):
            activations = layer.forward(activations, training=False)
        else:
            activations = layer.forward(activations)
    return activations


def run_nsl_kdd_comparison(
    X_train: Array | None = None,
    y_train: Array | None = None,
    X_val: Array | None = None,
    y_val: Array | None = None,
    X_test: Array | None = None,
    y_test: Array | None = None,
    config: NSLKDDModelConfig | None = None,
    seed: int = 42,
    *,
    data: NSLKDDData | None = None,
    backend: NumpyBackend | None = None,
    focal_class_weights: tuple[float, ...] | None = None,
    collect_hidden: bool = True,
    verbose: bool = True,
    model_factory=None,
):
    """Fit paired models on the same data and seed.

    Pass data= for a comparison, optionally including both weighted objectives.
    The six-array calling form runs the single loss specified in config.
    model_factory(input_dim, num_classes, seed, backend) overrides the DNN.
    """
    config = NSLKDDModelConfig() if config is None else config
    backend = backend or NumpyBackend()
    losses = build_nsl_kdd_losses(config, backend)
    arrays = (X_train, y_train, X_val, y_val, X_test, y_test)
    if data is not None:
        if any(array is not None for array in arrays):
            raise ValueError("provide data or explicit arrays")
        arrays = (data.X_train, data.y_train, data.X_validation, data.y_validation, data.X_test, data.y_test)
        if focal_class_weights is not None:
            weighted_focal = build_nsl_kdd_loss(config, backend, class_weights=focal_class_weights)
            losses["weighted_cross_entropy"] = replace(weighted_focal, gamma=0.0, alpha=1.0)
            losses["weighted_focal_loss"] = weighted_focal
        factory = model_factory or (
            lambda input_dim, class_count, seed, backend: build_nsl_kdd_model(
                config, input_dim, class_count, seed=seed, backend=backend
            )
        )
        return {
            name: _run(*arrays, config, loss, seed, backend, collect_hidden, verbose, factory)
            for name, loss in losses.items()
        }

    if any(array is None for array in arrays):
        raise ValueError("provide data or all six split arrays")
    if config.loss_type not in losses:
        raise ValueError(f"unknown loss: {config.loss_type}")
    factory = model_factory or (
        lambda input_dim, class_count, seed, backend: build_nsl_kdd_model(
            config, input_dim, class_count, seed=seed, backend=backend
        )
    )
    result = _run(*arrays, config, losses[config.loss_type], seed, backend, collect_hidden, verbose, factory)
    return {
        "model": result.model, "history": result.history, "test_loss": result.test_loss,
        "test_accuracy": result.report.accuracy, "report": result.report,
    }


def _run(X_train, y_train, X_val, y_val, X_test, y_test, config, loss, seed, backend, collect_hidden, verbose, model_factory=None):
    if config.optimizer == "adam":
        optimizer = Adam(lr=config.learning_rate, decay=config.adam_decay)
    elif config.optimizer == "sgd":
        optimizer = SGD(lr=config.learning_rate)
    else:
        raise ValueError(f"unknown optimizer: {config.optimizer}")

    class_count = y_train.shape[1]
    if model_factory is None:
        model = build_nsl_kdd_model(config, X_train.shape[1], class_count, seed=seed, backend=backend)
    else:
        model = model_factory(X_train.shape[1], class_count, seed, backend)
    if verbose:
        print(f"Début de l’entraînement sur {backend.xp.__name__} avec {type(loss).__name__}", flush=True)
    start = perf_counter()
    history = train_multiclass_classifier(
        model, loss, optimizer, X_train, y_train, X_val, y_val,
        epochs=config.epochs, batch_size=config.batch_size,
        early_stopping=config.early_stopping, eval_batch_size=config.eval_batch_size,
        selection_metric=config.selection_metric, seed=seed, verbose=verbose,
    )
    backend.synchronize()
    elapsed_seconds = perf_counter() - start

    probabilities = []
    hidden = []
    for start in range(0, len(X_test), config.eval_batch_size):
        batch = X_test[start:start + config.eval_batch_size]
        probabilities.append(backend.to_host(model.predict_proba(batch)))
        if collect_hidden:
            hidden.append(backend.to_host(extract_penultimate_activation(model, batch)))
    probabilities = np.concatenate(probabilities)
    y_test_indices = backend.to_host(y_test).argmax(axis=1)
    report = report_from_predictions(y_test_indices, probabilities.argmax(axis=1), class_count)
    # Report one shared, unweighted objective across the models.
    test_loss = evaluate_multiclass(
        model, X_test, y_test, build_nsl_kdd_cross_entropy(backend), config.eval_batch_size
    ).loss
    return NSLKDDResult(
        model, history, report, probabilities,
        np.concatenate(hidden) if hidden else np.empty((len(X_test), 0)),
        test_loss, elapsed_seconds,
    )


def build_nsl_kdd_binary_losses(config, backend=None, *, pos_weight=None):
    backend = backend or NumpyBackend()
    focal = BinaryFocalLoss(
        gamma=config.focal_gamma, alpha=config.focal_alpha, backend=backend,
        pos_weight=pos_weight,
    )
    losses = {
        "binary_cross_entropy": BinaryCrossEntropy(backend=backend, pos_weight=pos_weight),
        "binary_focal_loss": focal,
    }
    if pos_weight is None:
        losses["binary_asymmetric_loss"] = BinaryAsymmetricLoss(backend=backend)
    return losses


def _run_binary(X_train, y_train, X_val, y_val, X_test, y_test_idx, config, loss, seed, backend, verbose, model_factory=None):
    if config.optimizer == "adam":
        optimizer = Adam(lr=config.learning_rate, decay=config.adam_decay)
    elif config.optimizer == "sgd":
        optimizer = SGD(lr=config.learning_rate)
    else:
        raise ValueError(f"unknown optimizer: {config.optimizer}")

    if model_factory is None:
        model = create_dnn_binary(
            X_train.shape[1], config.architecture, config.dropout_rate, seed, backend,
            dropout_after=config.dropout_after,
        )
    else:
        model = model_factory(X_train.shape[1], 1, seed, backend)
    if verbose:
        print(f"Début binaire sur {backend.xp.__name__} avec {type(loss).__name__}", flush=True)
    start = perf_counter()
    history = train_binary_classifier(
        model, X_train, y_train, loss, optimizer,
        epochs=config.epochs, batch_size=config.batch_size,
        early_stopping=config.early_stopping, eval_batch_size=config.eval_batch_size,
        selection_metric=config.selection_metric, seed=seed, verbose=verbose,
        X_val=X_val, y_val=y_val,
    )
    backend.synchronize()
    elapsed_seconds = perf_counter() - start

    probabilities = []
    for start in range(0, len(X_test), config.eval_batch_size):
        batch = X_test[start:start + config.eval_batch_size]
        probabilities.append(backend.to_host(model.predict_proba(batch)))
    probabilities = np.concatenate(probabilities).reshape(-1)
    threshold = 0.5
    if config.tune_threshold:
        val_probs = []
        for start in range(0, len(X_val), config.eval_batch_size):
            batch = X_val[start:start + config.eval_batch_size]
            val_probs.append(backend.to_host(model.predict_proba(batch)).reshape(-1))
        val_probs = np.concatenate(val_probs)
        y_val_idx = backend.to_host(y_val).reshape(-1).astype(int)
        threshold = _best_binary_threshold(y_val_idx, val_probs)
    predictions = (probabilities >= threshold).astype(int)
    report = report_from_predictions(y_test_idx, predictions, 2)
    test_loss = _binary_eval_loss(model, X_test, y_test_idx, config, backend)
    return NSLKDDResult(
        model, history, report, probabilities.reshape(-1, 1),
        np.empty((len(X_test), 0)), test_loss, elapsed_seconds, threshold,
    )


def _best_binary_threshold(y_val_idx: np.ndarray, probabilities: np.ndarray) -> float:
    """Pick the decision threshold maximizing macro-F1 on validation."""
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.951, 0.01):
        report = report_from_predictions(y_val_idx, (probabilities >= threshold).astype(int), 2)
        if report.macro_f1 > best_f1:
            best_f1, best_threshold = report.macro_f1, float(threshold)
    return best_threshold


def _binary_eval_loss(model, X, y_idx, config, backend):
    y = backend.asarray(y_idx.reshape(-1, 1).astype(np.float32))
    total, count = 0.0, 0
    loss = BinaryCrossEntropy(backend=backend)
    for start in range(0, len(X), config.eval_batch_size):
        batch = X[start:start + config.eval_batch_size]
        outputs = backend.to_host(model.predict_proba(batch))
        total += dataset_binary_cross_entropy(
            backend.to_host(y[start:start + config.eval_batch_size]).reshape(-1, 1), outputs
        ) * len(batch)
        count += len(batch)
    return total / count


def run_nsl_kdd_multiclass_asl(
    X_train, y_train, X_val, y_val, X_test, y_test,
    config, seed=42, backend=None, verbose=False,
):
    """Multiclass ASL single-label (ASLSingleLabel, Ridnik et al. ICCV 2021).

    Exact port of the official loss: softmax probabilities, gamma_pos=0,
    gamma_neg=4, label smoothing eps=0.1. y_* are one-hot arrays (n, K).
    """
    backend = backend or NumpyBackend()
    return _run(
        X_train, y_train, X_val, y_val, X_test, y_test,
        config, MulticlassAsymmetricLoss(backend=backend),
        seed, backend, False, verbose,
    )


def run_nsl_kdd_binary_comparison(
    X_train, y_train_idx, X_val, y_val_idx, X_test, y_test_idx,
    config, seed=42, backend=None, verbose=False, weighted=False, model_factory=None,
):
    """Paired binary runs: BCE and binary focal loss, optionally class-weighted."""
    backend = backend or NumpyBackend()
    y_train = backend.asarray(y_train_idx.reshape(-1, 1).astype(np.float32))
    y_val = backend.asarray(y_val_idx.reshape(-1, 1).astype(np.float32))

    pos_weight = None
    if weighted:
        n_pos = float(np.sum(y_train_idx)); n_neg = len(y_train_idx) - n_pos
        pos_weight = float(np.sqrt(n_neg / max(n_pos, 1.0)))

    losses = build_nsl_kdd_binary_losses(config, backend, pos_weight=pos_weight)
    suffix = "_weighted" if weighted else ""
    results = {}
    for name, loss in losses.items():
        results[f"binary_{name}{suffix}"] = _run_binary(
            X_train, y_train, X_val, y_val, X_test, y_test_idx, config, loss,
            seed, backend, verbose, model_factory,
        )
    return results
