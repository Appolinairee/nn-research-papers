"""Gradient-boosting baseline runner, scored like the NN experiments."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from src.baselines.gbdt import GradientBoostingClassifier
from src.data.nids import NIDSData, binarize_nids_data
from src.evaluation.classification import ClassificationReport, report_from_predictions


@dataclass
class GBDTResult:
    report: ClassificationReport
    probabilities: np.ndarray
    test_loss: float
    elapsed_seconds: float
    best_iteration: int | None


def _logloss(y_idx: np.ndarray, probabilities: np.ndarray) -> float:
    eps = 1e-15
    p = np.clip(probabilities, eps, 1.0 - eps)
    if p.ndim == 1 or p.shape[1] == 1:
        p_pos = p.reshape(-1)
        return float(-np.mean(y_idx * np.log(p_pos) + (1 - y_idx) * np.log(1 - p_pos)))
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(np.take_along_axis(p, y_idx.reshape(-1, 1), axis=1)).ravel()))


def run_gbdt(
    data: NIDSData,
    *,
    task: str = "multiclass",
    seed: int = 42,
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    early_stopping_rounds: int = 50,
    verbose: bool = True,
) -> GBDTResult:
    """Fit a LightGBM baseline on the same splits/seeds as the NN runs."""
    if task == "binary":
        data = binarize_nids_data(data)
    elif task != "multiclass":
        raise ValueError(f"unknown task: {task}")

    model = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        early_stopping_rounds=early_stopping_rounds,
        random_state=seed,
        verbose=0 if not verbose else 100,
    )
    start = perf_counter()
    model.fit(
        data.X_train, data.y_train_idx,
        X_val=data.X_validation, y_val_idx=data.y_validation_idx,
    )
    elapsed = perf_counter() - start

    probabilities = model.predict_proba(data.X_test)
    if probabilities.shape[1] == 2 and task == "binary":
        # report on the attack (positive) probability, threshold 0.5
        p_pos = probabilities[:, 1]
        predictions = (p_pos >= 0.5).astype(int)
        report = report_from_predictions(data.y_test_idx, predictions, 2)
        test_loss = _logloss(data.y_test_idx, p_pos)
        probabilities = p_pos.reshape(-1, 1)
    else:
        predictions = probabilities.argmax(axis=1)
        report = report_from_predictions(data.y_test_idx, predictions, probabilities.shape[1])
        test_loss = _logloss(data.y_test_idx, probabilities)

    if verbose:
        print(f"GBDT {task} seed={seed}: acc={report.accuracy:.4f} "
              f"macro-F1={report.macro_f1:.4f} iters={model.best_iteration} "
              f"({elapsed:.1f}s)", flush=True)
    return GBDTResult(report, probabilities, test_loss, elapsed, model.best_iteration)


def run_gbdt_comparison(
    data: NIDSData,
    *,
    tasks=("multiclass", "binary"),
    seeds=(42, 43, 44),
    **kwargs,
) -> dict[str, dict[int, GBDTResult]]:
    """GBDT over tasks x seeds: {task: {seed: result}}."""
    return {
        task: {seed: run_gbdt(data, task=task, seed=seed, **kwargs) for seed in seeds}
        for task in tasks
    }
