from __future__ import annotations

import argparse
import time

import numpy as np

from fx_trader.config import Config
from fx_trader.data.loaders import load_ohlcv_csv
from fx_trader.features.build_features import build_features
from fx_trader.live.broker import PaperBroker
from fx_trader.live.load_model import load_artifact


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/example.yaml")
    ap.add_argument("--model-path", default=None, help="Path to saved artifact; defaults to artifacts/..")
    ap.add_argument("--poll-seconds", type=float, default=10.0)
    ap.add_argument("--once", action="store_true", help="Run a single decision tick and exit.")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    art_dir = cfg.artifacts_dir()

    model_path = args.model_path or (
        str(art_dir / "sklearn_model.joblib") if (art_dir / "sklearn_model.joblib").exists() else str(art_dir / "torch_model.pt")
    )
    model = load_artifact(model_path)

    bt_cfg = cfg.get("backtest", default={})
    prev_price = None
    broker = None

    while True:
        md = load_ohlcv_csv(
            cfg.get("data", "csv_path"),
            timestamp_col=cfg.get("data", "timestamp_col", default="timestamp"),
            tz=cfg.get("data", "tz", default="UTC"),
        )
        feats = build_features(md, cfg=cfg.get("features", default={}))
        Xdf = feats.X[model.feature_columns].dropna()
        if Xdf.empty:
            print("No usable features yet (NaNs due to warmup). Waiting...")
            time.sleep(args.poll_seconds)
            continue

        px = md.df["close"].reindex(Xdf.index)
        if broker is None:
            broker = PaperBroker(
                prices=px,
                initial_cash=float(bt_cfg.get("initial_cash", 100_000.0)),
                trade_size=float(bt_cfg.get("trade_size", 10_000.0)),
            )
        broker.prices = px

        last_price = float(px.iloc[-1])
        if prev_price is not None:
            pnl = broker.mark_to_market(prev_price, last_price)
            print(f"MTM pnl={pnl:.2f} cash={broker.cash:.2f} pos={broker.position}")
        prev_price = last_price

        if model.model_kind in {"lstm", "transformer"}:
            seq_len = int(model.seq_len or 0)
            if len(Xdf) < seq_len:
                print("Not enough rows for seq_len. Waiting...")
                time.sleep(args.poll_seconds)
                continue
            X_latest = Xdf.to_numpy(dtype=np.float32)[-seq_len:]
        else:
            X_latest = Xdf.to_numpy(dtype=np.float32)[-1]

        pred = model.predict_latest(X_latest)
        target_pos = int(np.sign(pred))
        if target_pos != broker.position:
            print(f"Signal={pred:.4f} -> target_pos={target_pos}")
            broker.set_target_position(target_pos)

        if args.once:
            break

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()

