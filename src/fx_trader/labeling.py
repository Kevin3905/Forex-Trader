from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from fx_trader.data.schema import MarketData


Task = Literal["classification", "regression"]


@dataclass(frozen=True)
class Labels:
    y: pd.Series
    meta: dict[str, Any]


def make_labels(md: MarketData, *, cfg: dict[str, Any]) -> Labels:
    """
    Labels based on future close-to-close returns over horizon bars:
      future_ret[t] = close[t+h] / close[t] - 1
    - classification: {-1, 0, +1} via threshold
    - regression: continuous future_ret
    """
    horizon = int(cfg.get("horizon", 3))
    threshold = float(cfg.get("threshold", 0.0005))
    task: Task = cfg.get("task", "classification")

    close = md.df["close"].astype(float)
    future = close.shift(-horizon)
    future_ret = future / close - 1.0

    if task == "regression":
        y = future_ret
    elif task == "classification":
        y = pd.Series(np.where(future_ret > threshold, 1, np.where(future_ret < -threshold, -1, 0)), index=close.index)
        y = y.astype("int8")
    else:
        raise ValueError(f"Unknown task: {task}")

    meta = {"horizon": horizon, "threshold": threshold, "task": task}
    return Labels(y=y, meta=meta)

