from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fx_trader.models.base import FitResult


Task = Literal["classification", "regression"]


@dataclass
class SklearnModel:
    task: Task
    pipeline: Pipeline
    meta: dict[str, Any]

    def fit(self, X: np.ndarray, y: np.ndarray) -> FitResult:
        self.pipeline.fit(X, y)
        return FitResult(meta={"task": self.task, **self.meta})

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.task != "classification":
            raise AttributeError("predict_proba only available for classification.")
        return self.pipeline.predict_proba(X)


def make_logreg(*, C: float = 1.0, max_iter: int = 200) -> SklearnModel:
    clf = LogisticRegression(
        C=C,
        max_iter=max_iter,
        n_jobs=None,
        multi_class="auto",
        class_weight="balanced",
        solver="lbfgs",
    )
    pipe = Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True)), ("model", clf)])
    return SklearnModel(task="classification", pipeline=pipe, meta={"kind": "logreg", "C": C, "max_iter": max_iter})


def make_ridge(*, alpha: float = 1.0) -> SklearnModel:
    reg = Ridge(alpha=alpha)
    pipe = Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True)), ("model", reg)])
    return SklearnModel(task="regression", pipeline=pipe, meta={"kind": "ridge", "alpha": alpha})

