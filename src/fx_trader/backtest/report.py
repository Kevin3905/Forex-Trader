from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from fx_trader.backtest.backtester import BacktestResult


def save_report(bt: BacktestResult, *, out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Equity curve
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(1, 1, 1)
    bt.equity.plot(ax=ax, title="Equity Curve")
    ax.set_xlabel("Time")
    ax.set_ylabel("Equity")
    fig.tight_layout()
    eq_path = out / "equity.png"
    fig.savefig(eq_path, dpi=150)
    plt.close(fig)

    return {"equity_png": str(eq_path)}

