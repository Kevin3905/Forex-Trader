from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PSIResult:
    psi: float
    per_bin: np.ndarray
    meta: dict[str, Any]


def population_stability_index(
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> PSIResult:
    """
    PSI for drift monitoring:
      PSI = sum_i (a_i - e_i) * ln(a_i / e_i)
    where e_i and a_i are proportions in bin i.
    """
    e = np.asarray(expected, dtype=np.float64)
    a = np.asarray(actual, dtype=np.float64)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if len(e) == 0 or len(a) == 0:
        return PSIResult(psi=float("nan"), per_bin=np.array([]), meta={"n_bins": n_bins})

    qs = np.linspace(0, 1, n_bins + 1)
    bins = np.quantile(e, qs)
    bins[0] = -np.inf
    bins[-1] = np.inf

    e_counts, _ = np.histogram(e, bins=bins)
    a_counts, _ = np.histogram(a, bins=bins)

    e_p = e_counts / max(1, e_counts.sum())
    a_p = a_counts / max(1, a_counts.sum())

    e_p = np.clip(e_p, eps, 1.0)
    a_p = np.clip(a_p, eps, 1.0)
    per = (a_p - e_p) * np.log(a_p / e_p)
    return PSIResult(psi=float(per.sum()), per_bin=per, meta={"n_bins": n_bins})

