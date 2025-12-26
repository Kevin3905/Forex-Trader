from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.preprocessing import StandardScaler


Task = Literal["classification", "regression"]


@dataclass(frozen=True)
class LoadedModel:
    model_kind: str
    task: Task
    feature_columns: list[str]
    scaler: StandardScaler
    model: Any
    seq_len: int | None = None

    def predict_latest(self, X_latest: np.ndarray) -> float:
        """
        Predict for a single row of features (sklearn) or a full sequence (torch).
        - sklearn: X_latest is [F]
        - torch: X_latest is [T, F] where T == seq_len
        Returns:
          - classification: float in {-1,0,1}
          - regression: float continuous
        """
        if self.model_kind in {"logreg", "ridge"}:
            xs = self.scaler.transform(X_latest.reshape(1, -1))
            pred = self.model.predict(xs)[0]
            return float(pred)

        # torch
        import torch

        assert self.seq_len is not None
        xs = self.scaler.transform(X_latest).astype(np.float32)
        X_seq = xs.reshape(1, self.seq_len, -1)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        y = self.model.predict(X_seq, device=device)[0]
        return float(y)


def load_artifact(path: str | Path) -> LoadedModel:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    if p.suffix == ".joblib":
        import joblib

        d = joblib.load(p)
        return LoadedModel(
            model_kind=d["model_kind"],
            task=d["task"],
            feature_columns=list(d["feature_columns"]),
            scaler=d["scaler"],
            model=d["model"],
        )

    if p.suffix == ".pt":
        import torch
        from fx_trader.models.torch_seq import make_lstm_classifier, make_transformer_classifier

        d = torch.load(p, map_location="cpu")
        model_kind = d["model_kind"]
        task = d["task"]
        feature_columns = list(d["feature_columns"])
        mean = np.asarray(d["scaler_mean"], dtype=np.float64)
        scale = np.asarray(d["scaler_scale"], dtype=np.float64)
        scaler = StandardScaler()
        scaler.mean_ = mean
        scaler.scale_ = scale
        scaler.n_features_in_ = mean.shape[0]

        seq_len = int(d["seq_len"])
        n_features = len(feature_columns)
        if model_kind == "lstm":
            model = make_lstm_classifier(n_features=n_features, seq_len=seq_len)
        elif model_kind == "transformer":
            model = make_transformer_classifier(n_features=n_features, seq_len=seq_len)
        else:
            raise ValueError(f"Unknown torch model_kind: {model_kind}")

        model.net.load_state_dict(d["state_dict"])
        return LoadedModel(
            model_kind=model_kind,
            task=task,
            feature_columns=feature_columns,
            scaler=scaler,
            model=model,
            seq_len=seq_len,
        )

    raise ValueError(f"Unknown artifact type: {p}")

