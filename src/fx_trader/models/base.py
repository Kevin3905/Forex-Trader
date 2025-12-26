from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class FitResult:
    meta: dict[str, Any]


class Classifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> FitResult: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


class Regressor(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> FitResult: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...

