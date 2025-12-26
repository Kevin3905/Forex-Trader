from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from fx_trader.config import Config
from fx_trader.data.loaders import load_ohlcv_csv
from fx_trader.features.build_features import build_features
from fx_trader.labeling import make_labels
from fx_trader.models.sklearn_baselines import make_logreg, make_ridge
from fx_trader.models.torch_seq import make_lstm_classifier, make_transformer_classifier
from fx_trader.splits import walk_forward_splits
from fx_trader.training.metrics import compute_metrics
from fx_trader.training.torch_train import train_torch_seq


Task = Literal["classification", "regression"]


@dataclass(frozen=True)
class TrainOutput:
    task: Task
    feature_columns: list[str]
    scaler: StandardScaler
    model_kind: str
    model: Any
    oos_pred: pd.Series
    report: dict[str, Any]


def _align_dropna(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    df = X.join(y.rename("y"), how="inner")
    df = df.dropna(axis=0)
    y2 = df.pop("y")
    return df, y2


def train_from_config(cfg: Config) -> TrainOutput:
    md = load_ohlcv_csv(
        cfg.get("data", "csv_path"),
        timestamp_col=cfg.get("data", "timestamp_col", default="timestamp"),
        tz=cfg.get("data", "tz", default="UTC"),
    )
    feats = build_features(md, cfg=cfg.get("features", default={}))
    labels = make_labels(md, cfg=cfg.get("labeling", default={}))

    Xdf, y = _align_dropna(feats.X, labels.y)
    task: Task = labels.meta["task"]

    X = Xdf.to_numpy(dtype=np.float32)
    y_np = y.to_numpy()

    splits_cfg = cfg.get("splits", default={})
    splits = list(
        walk_forward_splits(
            len(X),
            train_bars=int(splits_cfg.get("train_bars", 5000)),
            val_bars=int(splits_cfg.get("val_bars", 1000)),
            test_bars=int(splits_cfg.get("test_bars", 1000)),
            step_bars=int(splits_cfg.get("step_bars", 1000)),
            embargo_bars=int(splits_cfg.get("embargo_bars", 0)),
        )
    )
    if not splits:
        raise ValueError("Not enough data to create any walk-forward split. Reduce split sizes or add more data.")

    model_cfg = cfg.get("model", default={})
    kind = str(model_cfg.get("kind", "logreg")).lower()

    fold_reports = []
    last_model = None
    last_scaler = None
    oos = np.full(len(X), np.nan, dtype=np.float32)

    for fold_i, sp in enumerate(splits):
        X_train, y_train = X[sp.train_idx], y_np[sp.train_idx]
        X_val, y_val = X[sp.val_idx], y_np[sp.val_idx]
        X_test, y_test = X[sp.test_idx], y_np[sp.test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)

        train_cfg = cfg.get("training", default={})
        if kind == "logreg":
            if task != "classification":
                raise ValueError("logreg only supports classification; set labeling.task=classification.")
            m = make_logreg(C=float(model_cfg.get("logreg", {}).get("C", 1.0)), max_iter=int(model_cfg.get("logreg", {}).get("max_iter", 200)))
            m.fit(X_train_s, y_train)
            yhat_val = m.predict(X_val_s)
            yhat_test = m.predict(X_test_s)
            extra = {}
        elif kind == "ridge":
            if task != "regression":
                raise ValueError("ridge only supports regression; set labeling.task=regression.")
            m = make_ridge(alpha=float(model_cfg.get("ridge", {}).get("alpha", 1.0)))
            m.fit(X_train_s, y_train.astype(np.float32))
            yhat_val = m.predict(X_val_s)
            yhat_test = m.predict(X_test_s)
            extra = {}
        elif kind == "lstm":
            if task != "classification":
                raise ValueError("This scaffold currently wires LSTM for classification. Use labeling.task=classification.")
            lstm_cfg = model_cfg.get("lstm", {})
            m = make_lstm_classifier(
                n_features=X_train_s.shape[1],
                seq_len=int(lstm_cfg.get("seq_len", 64)),
                hidden_size=int(lstm_cfg.get("hidden_size", 64)),
                num_layers=int(lstm_cfg.get("num_layers", 2)),
                dropout=float(lstm_cfg.get("dropout", 0.2)),
            )
            m, tr = train_torch_seq(
                m,
                X_train=X_train_s,
                y_train=y_train,
                X_val=X_val_s,
                y_val=y_val,
                batch_size=int(train_cfg.get("batch_size", 256)),
                epochs=int(train_cfg.get("epochs", 30)),
                lr=float(train_cfg.get("lr", 1e-3)),
                weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
                early_stopping_patience=int(train_cfg.get("early_stopping_patience", 5)),
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            yhat_val = _torch_predict_aligned(m, X_val_s, device=device)
            yhat_test = _torch_predict_aligned(m, X_test_s, device=device)
            extra = {"best_val_loss": tr.best_val_loss, "epochs": tr.epochs_trained}
        elif kind == "transformer":
            if task != "classification":
                raise ValueError("This scaffold currently wires Transformer for classification. Use labeling.task=classification.")
            tr_cfg = model_cfg.get("transformer", {})
            m = make_transformer_classifier(
                n_features=X_train_s.shape[1],
                seq_len=int(tr_cfg.get("seq_len", 128)),
                d_model=int(tr_cfg.get("d_model", 64)),
                nhead=int(tr_cfg.get("nhead", 4)),
                num_layers=int(tr_cfg.get("num_layers", 3)),
                dropout=float(tr_cfg.get("dropout", 0.1)),
            )
            m, tr = train_torch_seq(
                m,
                X_train=X_train_s,
                y_train=y_train,
                X_val=X_val_s,
                y_val=y_val,
                batch_size=int(train_cfg.get("batch_size", 256)),
                epochs=int(train_cfg.get("epochs", 30)),
                lr=float(train_cfg.get("lr", 1e-3)),
                weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
                early_stopping_patience=int(train_cfg.get("early_stopping_patience", 5)),
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            yhat_val = _torch_predict_aligned(m, X_val_s, device=device)
            yhat_test = _torch_predict_aligned(m, X_test_s, device=device)
            extra = {"best_val_loss": tr.best_val_loss, "epochs": tr.epochs_trained}
        else:
            raise ValueError(f"Unknown model.kind: {kind}")

        # Align y for seq models (they lose seq_len-1 samples at start)
        if kind in {"lstm", "transformer"}:
            drop = m.seq_len - 1  # type: ignore[attr-defined]
            y_val2 = y_val[drop:]
            y_test2 = y_test[drop:]
            test_fill_idx = sp.test_idx[drop:]
        else:
            y_val2, y_test2 = y_val, y_test
            test_fill_idx = sp.test_idx

        # Store out-of-sample test predictions for later backtesting
        if len(test_fill_idx) != len(yhat_test):
            raise RuntimeError("Prediction length mismatch for out-of-sample storage.")
        oos[test_fill_idx] = yhat_test.astype(np.float32)

        val_metrics = compute_metrics(task=task, y_true=y_val2, y_pred=yhat_val)
        test_metrics = compute_metrics(task=task, y_true=y_test2, y_pred=yhat_test)

        fold_reports.append(
            {
                "fold": fold_i,
                "n_train": int(len(X_train)),
                "n_val": int(len(y_val2)),
                "n_test": int(len(y_test2)),
                "val": val_metrics.values,
                "test": test_metrics.values,
                **extra,
            }
        )

        last_model = m
        last_scaler = scaler

    report = {
        "task": task,
        "model_kind": kind,
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "folds": fold_reports,
    }

    assert last_model is not None and last_scaler is not None
    return TrainOutput(
        task=task,
        feature_columns=list(Xdf.columns),
        scaler=last_scaler,
        model_kind=kind,
        model=last_model,
        oos_pred=pd.Series(oos, index=Xdf.index, name="oos_pred"),
        report=report,
    )


def _torch_predict_aligned(model, X_scaled: np.ndarray, *, device):
    # Build sequences [N-seq_len+1, seq_len, F]
    seq_len = int(model.seq_len)
    n = len(X_scaled)
    if n < seq_len:
        return np.array([], dtype=np.int8)
    X_seq = np.stack([X_scaled[i : i + seq_len] for i in range(0, n - seq_len + 1)], axis=0)
    return model.predict(X_seq, device=device)


def save_artifacts(out: TrainOutput, *, cfg: Config) -> Path:
    art_dir = cfg.artifacts_dir()
    art_dir.mkdir(parents=True, exist_ok=True)

    meta_path = art_dir / "train_report.json"
    meta_path.write_text(json.dumps(out.report, indent=2), encoding="utf-8")

    # Save scaler + model
    if out.model_kind in {"logreg", "ridge"}:
        import joblib

        joblib.dump(
            {
                "model_kind": out.model_kind,
                "task": out.task,
                "feature_columns": out.feature_columns,
                "scaler": out.scaler,
                "model": out.model,
            },
            art_dir / "sklearn_model.joblib",
        )
        return art_dir / "sklearn_model.joblib"

    # Torch
    import torch

    torch.save(
        {
            "model_kind": out.model_kind,
            "task": out.task,
            "feature_columns": out.feature_columns,
            "scaler_mean": out.scaler.mean_.astype(np.float32),
            "scaler_scale": out.scaler.scale_.astype(np.float32),
            "seq_len": int(out.model.seq_len),
            "state_dict": out.model.net.state_dict(),
        },
        art_dir / "torch_model.pt",
    )
    return art_dir / "torch_model.pt"

