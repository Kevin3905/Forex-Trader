from __future__ import annotations

import argparse
import json

from fx_trader.backtest.backtester import run_backtest
from fx_trader.backtest.report import save_report
from fx_trader.config import Config
from fx_trader.data.loaders import load_ohlcv_csv
from fx_trader.training.train import train_from_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/example.yaml")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    md = load_ohlcv_csv(
        cfg.get("data", "csv_path"),
        timestamp_col=cfg.get("data", "timestamp_col", default="timestamp"),
        tz=cfg.get("data", "tz", default="UTC"),
    )

    out = train_from_config(cfg)
    px = md.df["close"]

    bt_cfg = cfg.get("backtest", default={})
    bt = run_backtest(
        prices=px,
        signal=out.oos_pred,
        initial_cash=float(bt_cfg.get("initial_cash", 100_000.0)),
        trade_size=float(bt_cfg.get("trade_size", 10_000.0)),
        spread_bps=float(bt_cfg.get("spread_bps", 1.0)),
        slippage_bps=float(bt_cfg.get("slippage_bps", 0.5)),
        fee_per_trade=float(bt_cfg.get("fee_per_trade", 0.0)),
        max_position=int(bt_cfg.get("max_position", 1)),
        signal_shift=1,
    )

    art_dir = cfg.artifacts_dir()
    rep = save_report(bt, out_dir=art_dir)

    print(json.dumps({"backtest_summary": bt.summary, **rep}, indent=2))


if __name__ == "__main__":
    main()

