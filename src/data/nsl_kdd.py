from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


NSLKDD_CLASSES = ("normal", "dos", "probe", "r2l", "u2r")
_CATEGORICAL_COLUMNS = (1, 2, 3)
_ATTACK_GROUPS = {
    "normal": "normal",
    "back": "dos",
    "land": "dos",
    "neptune": "dos",
    "pod": "dos",
    "smurf": "dos",
    "teardrop": "dos",
    "mailbomb": "dos",
    "apache2": "dos",
    "processtable": "dos",
    "udpstorm": "dos",
    "worm": "dos",
    "ipsweep": "probe",
    "nmap": "probe",
    "portsweep": "probe",
    "satan": "probe",
    "mscan": "probe",
    "saint": "probe",
    "ftp_write": "r2l",
    "guess_passwd": "r2l",
    "imap": "r2l",
    "multihop": "r2l",
    "phf": "r2l",
    "spy": "r2l",
    "warezclient": "r2l",
    "warezmaster": "r2l",
    "sendmail": "r2l",
    "named": "r2l",
    "snmpgetattack": "r2l",
    "snmpguess": "r2l",
    "xlock": "r2l",
    "xsnoop": "r2l",
    "httptunnel": "r2l",
    "buffer_overflow": "u2r",
    "loadmodule": "u2r",
    "perl": "u2r",
    "rootkit": "u2r",
    "ps": "u2r",
    "sqlattack": "u2r",
    "xterm": "u2r",
}
_CLASS_TO_INDEX = {name: index for index, name in enumerate(NSLKDD_CLASSES)}


@dataclass(frozen=True)
class NSLKDDData:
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
    classes: tuple[str, ...] = NSLKDD_CLASSES


def read_nsl_kdd(path: Path) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[str]] = []
    labels: list[int] = []
    with path.open(newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 42:
                raise ValueError(f"NSL-KDD row has fewer than 42 columns: {path}")
            raw_label = row[41].rstrip(".")
            try:
                class_name = _ATTACK_GROUPS[raw_label]
            except KeyError as exc:
                raise ValueError(f"Unknown NSL-KDD label: {raw_label}") from exc
            features.append(row[:41])
            labels.append(_CLASS_TO_INDEX[class_name])
    return np.asarray(features, dtype=object), np.asarray(labels, dtype=int)


def load_nsl_kdd(
    train_path: Path,
    test_path: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> NSLKDDData:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    raw_train, labels = read_nsl_kdd(train_path)
    raw_test, test_labels = read_nsl_kdd(test_path)
    train_indices, validation_indices = _stratified_split(labels, validation_fraction, seed)

    category_maps = {
        column: {
            value: index
            for index, value in enumerate(np.unique(raw_train[train_indices, column]))
        }
        for column in _CATEGORICAL_COLUMNS
    }

    # Fit preprocessing on the training partition. One-hot columns, including
    # the unknown category, keep their original 0/1 scale.
    numerical = [column for column in range(raw_train.shape[1]) if column not in category_maps]
    training_numeric = raw_train[np.ix_(train_indices, numerical)].astype(np.float64)
    mean = training_numeric.mean(axis=0)
    std = training_numeric.std(axis=0)
    std[std == 0.0] = 1.0

    categorical_names = {1: "protocol", 2: "service", 3: "flag"}
    feature_names = [f"feature_{column}" for column in numerical]
    for column, mapping in category_maps.items():
        name = categorical_names[column]
        feature_names.extend(f"{name}={value}" for value in mapping)
        feature_names.append(f"{name}=<unknown>")

    def encode(raw_features: np.ndarray) -> np.ndarray:
        numeric = ((raw_features[:, numerical].astype(np.float64) - mean) / std).astype(np.float32)
        columns = [numeric]
        for column, mapping in category_maps.items():
            values = raw_features[:, column]
            unknown = len(mapping)
            indices = np.fromiter(
                (mapping.get(value, unknown) for value in values), dtype=int, count=len(values)
            )
            encoded = np.zeros((len(values), unknown + 1), dtype=np.float32)
            encoded[np.arange(len(values)), indices] = 1.0
            columns.append(encoded)
        return np.concatenate(columns, axis=1)

    train_labels = labels[train_indices]
    validation_labels = labels[validation_indices]
    one_hot = np.eye(len(NSLKDD_CLASSES), dtype=np.float32)
    return NSLKDDData(
        X_train=encode(raw_train[train_indices]),
        X_validation=encode(raw_train[validation_indices]),
        X_test=encode(raw_test),
        y_train=one_hot[train_labels],
        y_validation=one_hot[validation_labels],
        y_test=one_hot[test_labels],
        y_train_idx=train_labels,
        y_validation_idx=validation_labels,
        y_test_idx=test_labels,
        feature_names=tuple(feature_names),
    )


def load_nsl_kdd_lab_protocol(
    train_path: Path,
    test_path: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> NSLKDDData:
    """Replicates the NTUST lab preprocessing (setyawp25/KDD-CNNLSTM).

    Differences vs ``load_nsl_kdd``: one-hot categories fit on the full
    training file with no ``<unknown>`` bucket (unseen test categories map
    to an all-zero row), and MinMax scaling fitted separately on the train
    file and on the test file.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    raw_train, labels = read_nsl_kdd(train_path)
    raw_test, test_labels = read_nsl_kdd(test_path)

    category_maps = {
        column: {value: index for index, value in enumerate(np.unique(raw_train[:, column]))}
        for column in _CATEGORICAL_COLUMNS
    }
    numerical = [column for column in range(raw_train.shape[1]) if column not in category_maps]

    def minmax_fit(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = raw[:, numerical].astype(np.float64)
        low = values.min(axis=0)
        high = values.max(axis=0)
        span = np.where(high > low, high - low, 1.0)
        return low, span

    def encode(raw_features: np.ndarray, low: np.ndarray, span: np.ndarray) -> np.ndarray:
        numeric = ((raw_features[:, numerical].astype(np.float64) - low) / span).astype(np.float32)
        columns = [numeric]
        for column, mapping in category_maps.items():
            size = len(mapping)
            encoded = np.zeros((len(raw_features), size), dtype=np.float32)
            for row_index, value in enumerate(raw_features[:, column]):
                position = mapping.get(value)
                if position is not None:
                    encoded[row_index, position] = 1.0
            columns.append(encoded)
        return np.concatenate(columns, axis=1)

    train_low, train_span = minmax_fit(raw_train)
    test_low, test_span = minmax_fit(raw_test)
    encoded_train = encode(raw_train, train_low, train_span)
    encoded_test = encode(raw_test, test_low, test_span)

    train_indices, validation_indices = _stratified_split(labels, validation_fraction, seed)
    train_labels = labels[train_indices]
    validation_labels = labels[validation_indices]
    one_hot = np.eye(len(NSLKDD_CLASSES), dtype=np.float32)

    categorical_names = {1: "protocol", 2: "service", 3: "flag"}
    feature_names = [f"feature_{column}" for column in numerical]
    for column, mapping in category_maps.items():
        name = categorical_names[column]
        feature_names.extend(f"{name}={value}" for value in mapping)

    return NSLKDDData(
        X_train=encoded_train[train_indices],
        X_validation=encoded_train[validation_indices],
        X_test=encoded_test,
        y_train=one_hot[train_labels],
        y_validation=one_hot[validation_labels],
        y_test=one_hot[test_labels],
        y_train_idx=train_labels,
        y_validation_idx=validation_labels,
        y_test_idx=test_labels,
        feature_names=tuple(feature_names),
        classes=NSLKDD_CLASSES,
    )


def _stratified_split(labels, validation_fraction, seed):
    rng = np.random.default_rng(seed)
    class_indices = [rng.permutation(np.flatnonzero(labels == label)) for label in np.unique(labels)]
    counts = np.array([len(indices) for indices in class_indices])
    maximum = counts - 1  # Keep at least one example per class for training.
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
