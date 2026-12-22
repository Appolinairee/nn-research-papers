"""LightGBM gradient-boosting baseline.

Wraps LGBMClassifier behind a minimal fit/predict_proba interface so the
experiment runners can score it with the same classification reports as the
neural networks. LightGBM handles both multiclass (softmax objective) and
binary tasks natively.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GradientBoostingClassifier:
    """Gradient boosting baseline trained with LightGBM."""

    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 31
    early_stopping_rounds: int = 50
    random_state: int = 42
    verbose: int = -1
    _model: object = field(init=False, default=None, repr=False)

    def fit(self, X, y_idx: np.ndarray, X_val=None, y_val_idx=None) -> "GradientBoostingClassifier":
        import lightgbm as lgb

        n_classes = int(np.max(y_idx)) + 1
        objective = "binary" if n_classes == 2 else "multiclass"
        self._model = lgb.LGBMClassifier(
            objective=objective,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            random_state=self.random_state,
            verbose=self.verbose,
        )
        fit_kwargs = {}
        if X_val is not None and y_val_idx is not None:
            fit_kwargs = {
                "eval_set": [(np.asarray(X_val), np.asarray(y_val_idx))],
                "eval_metric": "multi_logloss" if objective == "multiclass" else "binary_logloss",
                "callbacks": [lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
            }
        self._model.fit(np.asarray(X), np.asarray(y_idx), **fit_kwargs)
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self._model is None:
            raise ValueError("fit must be called before predict_proba")
        proba = self._model.predict_proba(np.asarray(X))
        return np.asarray(proba, dtype=np.float64)

    @property
    def best_iteration(self) -> int | None:
        if self._model is None:
            return None
        return int(getattr(self._model, "best_iteration_", -1)) or None
