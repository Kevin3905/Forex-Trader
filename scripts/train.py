from __future__ import annotations

import argparse
import json

from fx_trader.config import Config
from fx_trader.training.train import save_artifacts, train_from_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/example.yaml")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    out = train_from_config(cfg)
    model_path = save_artifacts(out, cfg=cfg)

    print(f"Saved model to: {model_path}")
    print(json.dumps(out.report, indent=2))


if __name__ == "__main__":
    main()

