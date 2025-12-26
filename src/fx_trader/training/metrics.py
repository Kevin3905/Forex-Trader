from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error


Task = Literal["classification", "regression"]


@dataclass(frozen=True)
class Metrics:
    values: dict[str, Any]


def compute_metrics(*, task: Task, y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if task == "classification":
        return Metrics(
            values={
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
                "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
            }
        )

    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if y_true.std() > 0 and y_pred.std() > 0 else float("nan")
    return Metrics(values={"mse": mse, "mae": mae, "corr": corr})

