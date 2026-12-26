from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .nids import NIDSData, encode_tabular, one_hot, stratified_split, stratified_subsample


UNSW_NB15_CLASSES = (
    "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers",
    "Generic", "Normal", "Reconnaissance", "Shellcode", "Worms",
)
_CLASS_TO_INDEX = {name: index for index, name in enumerate(UNSW_NB15_CLASSES)}

# Column layout of UNSW_NB15_{training,testing}-set.csv (45 columns).
_LABEL_COLUMN = 43   # attack_cat
_BINARY_COLUMN = 44  # label (0 = normal, 1 = attack); kept for sanity checks
_DROP_COLUMNS = (0, _LABEL_COLUMN, _BINARY_COLUMN)  # id, attack_cat, label
_CATEGORICAL_COLUMNS = (2, 3, 4, 39)  # proto, service, state, ct_flw_http_mthd
_CATEGORICAL_NAMES = {2: "proto", 3: "service", 4: "state", 39: "ct_flw_http_mthd"}


def read_unsw_nb15(path: Path) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[str]] = []
    labels: list[int] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        next(reader)  # header
        for row in reader:
            if len(row) < 45:
                raise ValueError(f"UNSW-NB15 row has fewer than 45 columns: {path}")
            raw_label = row[_LABEL_COLUMN]
            if raw_label not in _CLASS_TO_INDEX:
                raise ValueError(f"Unknown UNSW-NB15 attack_cat: {raw_label}")
            features.append([value for index, value in enumerate(row) if index not in _DROP_COLUMNS])
            labels.append(_CLASS_TO_INDEX[raw_label])
    return np.asarray(features, dtype=object), np.asarray(labels, dtype=int)


def load_unsw_nb15(
    train_path: Path,
    test_path: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
    max_train_samples: int | None = None,
) -> NIDSData:
    """Load the official UNSW-NB15 train/test CSVs.

    Note: the mrwellsdavid/unsw-nb15 Kaggle mirror ships the files swapped
    relative to the official names — pass the 175k-row file as train_path.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    raw_train, labels = read_unsw_nb15(train_path)
    raw_test, test_labels = read_unsw_nb15(test_path)

    if max_train_samples is not None:
        keep = stratified_subsample(labels, max_train_samples, seed)
        raw_train, labels = raw_train[keep], labels[keep]

    train_indices, validation_indices = stratified_split(labels, validation_fraction, seed)

    # Feature columns are re-indexed after dropping id/attack_cat/label:
    # proto 2->1, service 3->2, state 4->3, ct_flw_http_mthd 39->38.
    kept = [i for i in range(45) if i not in _DROP_COLUMNS]
    categorical_kept = tuple(kept.index(c) for c in _CATEGORICAL_COLUMNS)
    categorical_names = {kept.index(c): _CATEGORICAL_NAMES[c] for c in _CATEGORICAL_COLUMNS}

    X_train, X_validation, X_test, _, _, _, feature_names = encode_tabular(
        raw_train, raw_test, train_indices, validation_indices,
        categorical_kept, categorical_names,
    )

    train_labels = labels[train_indices]
    validation_labels = labels[validation_indices]
    return NIDSData(
        X_train=X_train,
        X_validation=X_validation,
        X_test=X_test,
        y_train=one_hot(train_labels, len(UNSW_NB15_CLASSES)),
        y_validation=one_hot(validation_labels, len(UNSW_NB15_CLASSES)),
        y_test=one_hot(test_labels, len(UNSW_NB15_CLASSES)),
        y_train_idx=train_labels,
        y_validation_idx=validation_labels,
        y_test_idx=test_labels,
        feature_names=feature_names,
        classes=UNSW_NB15_CLASSES,
    )
