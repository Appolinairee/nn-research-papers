from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NIDSData:
    """Encoded NIDS benchmark splits shared by all dataset loaders."""

    X_train: np.ndarray
    X_validation: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    y_train_idx: np.ndarray
    y_validation_idx: np.ndarray
    y_test_idx: np.ndarray
    feature_names: tuple[str, ...]
    classes: tuple[str, ...]


def binarize_nids_data(data: NIDSData, normal_class: str = "Normal") -> NIDSData:
    """Collapse labels to ('normal', 'attack') keeping the same features."""
    classes = ("normal", "attack")
    lowered = [name.lower() for name in data.classes]
    if normal_class.lower() not in lowered:
        raise ValueError(f"unknown normal class {normal_class!r} in {data.classes}")
    normal_index = lowered.index(normal_class.lower())

    def binarize_one_hot(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        indices = y.argmax(axis=1)
        binary = (indices != normal_index).astype(int)
        return np.eye(2, dtype=np.float32)[binary], binary

    y_train, y_train_idx = binarize_one_hot(data.y_train)
    y_validation, y_validation_idx = binarize_one_hot(data.y_validation)
    y_test, y_test_idx = binarize_one_hot(data.y_test)
    return NIDSData(
        X_train=data.X_train,
        X_validation=data.X_validation,
        X_test=data.X_test,
        y_train=y_train,
        y_validation=y_validation,
        y_test=y_test,
        y_train_idx=y_train_idx,
        y_validation_idx=y_validation_idx,
        y_test_idx=y_test_idx,
        feature_names=data.feature_names,
        classes=classes,
    )


def encode_tabular(
    raw_train: np.ndarray,
    raw_test: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    categorical_columns: tuple[int, ...],
    categorical_names: dict[int, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """One-hot encode categoricals and standardize numerics.

    Fitted on the training rows only. Returns encoded splits plus the
    integer label arrays needed to build one-hot targets.
    """
    category_maps = {
        column: {
            value: index
            for index, value in enumerate(np.unique(raw_train[train_indices, column]))
        }
        for column in categorical_columns
    }
    numerical = [c for c in range(raw_train.shape[1]) if c not in category_maps]
    training_numeric = raw_train[np.ix_(train_indices, numerical)].astype(np.float64)
    mean = training_numeric.mean(axis=0)
    std = training_numeric.std(axis=0)
    std[std == 0.0] = 1.0

    feature_names = [f"feature_{c}" for c in numerical]
    for column, mapping in category_maps.items():
        name = categorical_names.get(column, f"cat_{column}")
        feature_names.extend(f"{name}={value}" for value in mapping)
        feature_names.append(f"{name}=<unknown>")

    def encode(raw: np.ndarray) -> np.ndarray:
        numeric = ((raw[:, numerical].astype(np.float64) - mean) / std).astype(np.float32)
        columns = [numeric]
        for column, mapping in category_maps.items():
            values = raw[:, column]
            unknown = len(mapping)
            indices = np.fromiter(
                (mapping.get(value, unknown) for value in values), dtype=int, count=len(values)
            )
            encoded = np.zeros((len(values), unknown + 1), dtype=np.float32)
            encoded[np.arange(len(values)), indices] = 1.0
            columns.append(encoded)
        return np.concatenate(columns, axis=1)

    return (
        encode(raw_train[train_indices]),
        encode(raw_train[validation_indices]),
        encode(raw_test),
        numerical,
        mean,
        std,
        tuple(feature_names),
    )


def one_hot(labels: np.ndarray, class_count: int) -> np.ndarray:
    return np.eye(class_count, dtype=np.float32)[labels]


def stratified_split(labels: np.ndarray, validation_fraction: float, seed: int = 42):
    """Stratified train/validation split, same algorithm as the NSL-KDD loader."""
    rng = np.random.default_rng(seed)
    class_indices = [rng.permutation(np.flatnonzero(labels == label)) for label in np.unique(labels)]
    counts = np.array([len(indices) for indices in class_indices])
    maximum = counts - 1
    target = min(round(len(labels) * validation_fraction), int(maximum.sum()))
    if target < 1:
        raise ValueError("validation split needs at least one repeated class")
    minimum = (counts > 1).astype(int)
    if minimum.sum() > target:
        minimum[:] = 0
    expected = counts * target / len(labels)
    allocated = np.clip(np.floor(expected).astype(int), minimum, maximum)
    while allocated.sum() < target:
        index = np.argmax(np.where(allocated < maximum, expected - allocated, -np.inf))
        allocated[index] += 1
    while allocated.sum() > target:
        index = np.argmax(np.where(allocated > minimum, allocated - expected, -np.inf))
        allocated[index] -= 1
    train = np.concatenate([indices[n:] for indices, n in zip(class_indices, allocated)])
    validation = np.concatenate([indices[:n] for indices, n in zip(class_indices, allocated)])
    return rng.permutation(train), rng.permutation(validation)


def stratified_subsample(labels: np.ndarray, max_samples: int, seed: int = 42) -> np.ndarray:
    """Return row indices keeping at most max_samples, stratified by label."""
    if len(labels) <= max_samples:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    fraction = max_samples / len(labels)
    chosen = [
        rng.choice(np.flatnonzero(labels == label), size=max(1, int(round(fraction * count))), replace=False)
        for label, count in zip(*np.unique(labels, return_counts=True))
    ]
    return np.sort(np.concatenate(chosen))
