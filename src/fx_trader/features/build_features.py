from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fx_trader.data.schema import MarketData


@dataclass(frozen=True)
class FeatureFrame:
    X: pd.DataFrame
    meta: dict[str, Any]


def _safe_pct_change(s: pd.Series, periods: int) -> pd.Series:
    return s.pct_change(periods=periods)


def build_features(md: MarketData, *, cfg: dict[str, Any]) -> FeatureFrame:
    """
    Build features aligned to time t, using only data up to and including bar t.
    (Rolling indicators inherently use past; we also shift some derived targets as needed.)
    """
    df = md.df.copy()
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float) if "volume" in df.columns else None

    X: dict[str, pd.Series] = {}

    # Returns (past-looking)
    for lag in cfg.get("returns_lags", [1, 2, 3, 6, 12, 24]):
        X[f"ret_{lag}"] = _safe_pct_change(close, lag)

    # Volatility proxy: rolling std of 1-bar returns
    r1 = _safe_pct_change(close, 1)
    for w in [10, 20, 50]:
        X[f"ret1_std_{w}"] = r1.rolling(w).std()

    # Technical indicators via `ta`
    try:
        from ta.momentum import RSIIndicator
        from ta.trend import EMAIndicator, SMAIndicator
        from ta.volatility import AverageTrueRange, BollingerBands
    except Exception as e:  # pragma: no cover
        raise ImportError("Install `ta` (in requirements.txt) to compute indicators.") from e

    for w in cfg.get("rsi_windows", [14]):
        X[f"rsi_{w}"] = RSIIndicator(close=close, window=w).rsi()

    for w in cfg.get("sma_windows", [10, 20, 50]):
        X[f"sma_{w}"] = SMAIndicator(close=close, window=w).sma_indicator()
        X[f"close_over_sma_{w}"] = close / X[f"sma_{w}"] - 1.0

    for w in cfg.get("ema_windows", [10, 20, 50]):
        X[f"ema_{w}"] = EMAIndicator(close=close, window=w).ema_indicator()
        X[f"close_over_ema_{w}"] = close / X[f"ema_{w}"] - 1.0

    for w in cfg.get("atr_windows", [14]):
        X[f"atr_{w}"] = AverageTrueRange(high=high, low=low, close=close, window=w).average_true_range()
        X[f"atr_pct_{w}"] = X[f"atr_{w}"] / close

    bb_std = float(cfg.get("bb_std", 2.0))
    for w in cfg.get("bb_windows", [20]):
        bb = BollingerBands(close=close, window=w, window_dev=bb_std)
        X[f"bb_mavg_{w}"] = bb.bollinger_mavg()
        X[f"bb_hband_{w}"] = bb.bollinger_hband()
        X[f"bb_lband_{w}"] = bb.bollinger_lband()
        X[f"bb_pband_{w}"] = bb.bollinger_pband()
        X[f"bb_wband_{w}"] = bb.bollinger_wband()

    if volume is not None:
        X["vol_log"] = np.log1p(volume)
        X["vol_chg_1"] = volume.pct_change(1)

    Xdf = pd.DataFrame(X, index=df.index)

    # Leakage-safety: features can use bar t data, but when trading you typically act on next bar.
    # We keep X aligned to bar close; the backtester will shift signals by 1 bar by default.
    meta = {"n_features": Xdf.shape[1]}
    return FeatureFrame(X=Xdf, meta=meta)

