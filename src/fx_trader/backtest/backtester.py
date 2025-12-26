from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd


Task = Literal["classification", "regression"]


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    positions: pd.Series
    trades: pd.Series
    summary: dict[str, Any]


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def run_backtest(
    *,
    prices: pd.Series,
    signal: pd.Series,
    initial_cash: float = 100_000.0,
    trade_size: float = 10_000.0,
    spread_bps: float = 1.0,
    slippage_bps: float = 0.5,
    fee_per_trade: float = 0.0,
    max_position: int = 1,
    signal_shift: int = 1,
) -> BacktestResult:
    """
    Simple position backtest:
    - `signal` is desired position in {-1,0,1} (or continuous; will be clipped)
    - we apply `signal_shift=1` to avoid lookahead (trade on next bar)
    - PnL computed on close-to-close returns with constant notional `trade_size`
    """
    px = prices.astype(float).copy()
    sig = signal.reindex(px.index).astype(float)

    # Only backtest where signal is available
    m = sig.notna()
    px = px[m]
    sig = sig[m]

    pos = sig.shift(signal_shift).fillna(0.0)
    pos = pos.clip(-max_position, max_position)

    ret = px.pct_change().fillna(0.0)
    gross_pnl = pos * trade_size * ret

    # Costs on position changes
    dpos = pos.diff().fillna(pos)
    trades = dpos.abs()
    cost_bps = float(spread_bps) + float(slippage_bps)
    costs = trades * trade_size * (cost_bps / 10_000.0) + (trades > 0).astype(float) * float(fee_per_trade)

    net_pnl = gross_pnl - costs
    equity = pd.Series(initial_cash, index=px.index, dtype=float) + net_pnl.cumsum()
    returns = equity.pct_change().fillna(0.0)

    summary = {
        "start": str(px.index[0]),
        "end": str(px.index[-1]),
        "bars": int(len(px)),
        "initial_cash": float(initial_cash),
        "final_equity": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / initial_cash - 1.0),
        "max_drawdown": _max_drawdown(equity),
        "avg_trade_per_bar": float(trades.mean()),
    }

    # "Per-bar Sharpe" (frequency-agnostic; annualization depends on bar size)
    if returns.std() > 0:
        summary["sharpe_per_bar"] = float(returns.mean() / returns.std())
    else:
        summary["sharpe_per_bar"] = float("nan")

    return BacktestResult(
        equity=equity,
        returns=returns,
        positions=pos,
        trades=trades,
        summary=summary,
    )

