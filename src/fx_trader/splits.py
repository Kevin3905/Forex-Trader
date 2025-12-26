from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class Split:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def walk_forward_splits(
    n: int,
    *,
    train_bars: int,
    val_bars: int,
    test_bars: int,
    step_bars: int,
    embargo_bars: int = 0,
) -> Iterator[Split]:
    """
    Generate walk-forward splits:
    [train][val][embargo][test] then advance by step_bars.

    Embargo prevents leakage when labels overlap due to future horizon / feature windows.
    """
    if min(train_bars, val_bars, test_bars, step_bars) <= 0:
        raise ValueError("All split sizes must be positive.")

    start = 0
    while True:
        tr0 = start
        tr1 = tr0 + train_bars
        va0 = tr1
        va1 = va0 + val_bars
        te0 = va1 + embargo_bars
        te1 = te0 + test_bars

        if te1 > n:
            return

        train_idx = np.arange(tr0, tr1)
        val_idx = np.arange(va0, va1)
        test_idx = np.arange(te0, te1)
        yield Split(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)

        start += step_bars

