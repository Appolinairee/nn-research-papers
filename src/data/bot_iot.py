from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .nids import NIDSData, stratified_split


BOT_IOT_CLASSES = ("Normal", "DDoS", "DoS", "Reconnaissance", "Theft")
_CLASS_TO_INDEX = {name: index for index, name in enumerate(BOT_IOT_CLASSES)}

_LABEL_COLUMN = "category"
# Dropped: identifiers, timestamps, IPs, string proto/state/flgs (their
# *_number counterparts are kept), attack flag, category and subcategory.
_DROP_COLUMNS = {
    "pkSeqID", "stime", "flgs", "proto", "saddr", "daddr", "state",
    "ltime", "seq", "attack", "category", "subcategory",
}


def _read_bot_iot_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    keep = [c for c in pd.read_csv(path, nrows=0).columns if c not in (_DROP_COLUMNS - {_LABEL_COLUMN})]
    frame = pd.read_csv(path, usecols=keep, low_memory=False)
    labels = frame.pop(_LABEL_COLUMN).map(_CLASS_TO_INDEX)
    if labels.isna().any():
        raise ValueError(f"Unknown BoT-IoT category in {path}")
    features = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return features, labels.to_numpy(dtype=int)


def load_bot_iot(
    csv_paths: list[Path] | Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
    max_rows: int | None = None,
) -> NIDSData:
    """Load UNSW BoT-IoT CSVs (e.g. the Kaggle 5% reduced files).

    The 5% mirror is extremely imbalanced: only a few hundred 'Normal'
    rows exist. When max_rows caps the dataset, every Normal row is kept
    and attack rows are subsampled proportionally.
    """
    paths = [csv_paths] if isinstance(csv_paths, Path) else list(csv_paths)
    features_parts, label_parts = [], []
    for path in paths:
        features, labels = _read_bot_iot_file(path)
        features_parts.append(features)
        label_parts.append(labels)
    X_raw = np.nan_to_num(np.concatenate(features_parts), nan=0.0, posinf=0.0, neginf=0.0)
    labels = np.concatenate(label_parts)

    if max_rows is not None and len(labels) > max_rows:
        rng = np.random.default_rng(seed)
        normal = np.flatnonzero(labels == _CLASS_TO_INDEX["Normal"])
        attack = np.flatnonzero(labels != _CLASS_TO_INDEX["Normal"])
        attack_keep = min(len(attack), max_rows - len(normal))
        attack_idx = rng.choice(attack, size=attack_keep, replace=False)
        keep = np.sort(np.concatenate([normal, attack_idx]))
        X_raw, labels = X_raw[keep], labels[keep]

    # No official test file in the 5% mirror: carve a stratified test split
    # first, then a validation split from the remainder.
    rest_indices, test_indices = stratified_split(labels, 0.2, seed)
    rest_labels = labels[rest_indices]
    train_local, validation_local = stratified_split(rest_labels, validation_fraction, seed)
    train_indices = rest_indices[train_local]
    validation_indices = rest_indices[validation_local]

    fit_rows = X_raw[train_indices]
    mean = fit_rows.mean(axis=0)
    std = fit_rows.std(axis=0)
    std[std == 0.0] = 1.0

    def encode(rows: np.ndarray) -> np.ndarray:
        return ((rows - mean) / std).astype(np.float32)

    train_labels = labels[train_indices]
    validation_labels = labels[validation_indices]
    test_labels = labels[test_indices]
    eye = np.eye(len(BOT_IOT_CLASSES), dtype=np.float32)
    return NIDSData(
        X_train=encode(X_raw[train_indices]),
        X_validation=encode(X_raw[validation_indices]),
        X_test=encode(X_raw[test_indices]),
        y_train=eye[train_labels],
        y_validation=eye[validation_labels],
        y_test=eye[test_labels],
        y_train_idx=train_labels,
        y_validation_idx=validation_labels,
        y_test_idx=test_labels,
        feature_names=tuple(f"feature_{i}" for i in range(X_raw.shape[1])),
        classes=BOT_IOT_CLASSES,
    )
