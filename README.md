## FX-Trader (ML Engineer scaffold)

This repo is a **Forex trading bot** foundation with:
- **Feature engineering** from OHLCV + technical indicators (leakage-safe rolling)
- **Supervised models**: sklearn baselines now; LSTM/Transformer modules included
- **Walk-forward evaluation** + backtesting hooks
- **Overfitting & drift** utilities (purged splits + PSI drift checks)
- **Deployment-ready** paper trading loop via a broker adapter interface

### Quickstart

- **Install**:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

- **Train a baseline on CSV data**:

```bash
python scripts/train.py --config configs/example.yaml
```

- **Backtest**:

```bash
python scripts/backtest.py --config configs/example.yaml
```

- **Paper-trade loop (demo)**:

```bash
python scripts/paper_trade.py --config configs/example.yaml
```

### Data format (CSV)

Provide a CSV with at least:
- `timestamp` (ISO8601 or epoch ms)
- `open`, `high`, `low`, `close`
- optional: `volume`

See `configs/example.yaml` for `data.csv_path`.

### Notes on realism

This scaffold includes configuration for **spread/slippage/fees** and walk-forward evaluation.
For live trading, add a broker adapter (OANDA/IB/MT5, etc.) under `src/fx_trader/live/`.

