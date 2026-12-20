import numpy as np
import pytest

from src.data.nids import NIDSData
from src.nn.experiments import run_gbdt


def _synthetic_data(n_train=800, n_val=200, n_test=200, n_features=10, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)

    def make(n):
        X = rng.normal(size=(n, n_features)).astype(np.float32)
        scores = X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=n) * 0.2
        y = np.digitize(scores, np.quantile(scores, [1 / 3, 2 / 3]))
        return X, y

    Xtr, ytr = make(n_train)
    Xv, yv = make(n_val)
    Xte, yte = make(n_test)
    eye = np.eye(n_classes, dtype=np.float32)
    classes = ("Normal",) + tuple(f"attack_{i}" for i in range(n_classes - 1))
    return NIDSData(
        X_train=Xtr, X_validation=Xv, X_test=Xte,
        y_train=eye[ytr], y_validation=eye[yv], y_test=eye[yte],
        y_train_idx=ytr, y_validation_idx=yv, y_test_idx=yte,
        feature_names=tuple(f"f{i}" for i in range(n_features)),
        classes=classes,
    )


def test_gbdt_multiclass_shapes_and_report():
    result = run_gbdt(_synthetic_data(), task="multiclass", seed=42,
                      n_estimators=30, verbose=False)
    assert result.probabilities.shape == (200, 3)
    assert np.allclose(result.probabilities.sum(axis=1), 1.0, atol=1e-6)
    assert 0.0 <= result.report.accuracy <= 1.0
    assert 0.0 <= result.report.macro_f1 <= 1.0
    assert result.test_loss > 0
    assert result.elapsed_seconds > 0


def test_gbdt_binary_shapes_and_report():
    result = run_gbdt(_synthetic_data(), task="binary", seed=42,
                      n_estimators=30, verbose=False)
    assert result.probabilities.shape == (200, 1)
    assert np.all((result.probabilities >= 0.0) & (result.probabilities <= 1.0))
    assert 0.0 <= result.report.macro_f1 <= 1.0


def test_gbdt_seed_reproducibility():
    data = _synthetic_data()
    r1 = run_gbdt(data, task="multiclass", seed=42, n_estimators=30, verbose=False)
    r2 = run_gbdt(data, task="multiclass", seed=42, n_estimators=30, verbose=False)
    assert np.allclose(r1.probabilities, r2.probabilities)
