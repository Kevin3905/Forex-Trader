from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn


Task = Literal["classification", "regression"]


class LSTMHead(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        y, _ = self.lstm(x)
        last = y[:, -1, :]  # [B, H]
        return self.head(last)


class TransformerEncoderHead(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(n_features, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        h = self.in_proj(x)
        z = self.encoder(h)
        last = z[:, -1, :]
        return self.head(last)


@dataclass
class TorchSeqModel:
    task: Task
    net: nn.Module
    seq_len: int

    def to(self, device: torch.device) -> "TorchSeqModel":
        self.net.to(device)
        return self

    @torch.no_grad()
    def predict(self, X_seq: np.ndarray, *, device: torch.device, batch_size: int = 512) -> np.ndarray:
        self.net.eval()
        outs = []
        for i in range(0, len(X_seq), batch_size):
            xb = torch.tensor(X_seq[i : i + batch_size], dtype=torch.float32, device=device)
            logits = self.net(xb).detach().cpu().numpy()
            outs.append(logits)
        out = np.concatenate(outs, axis=0)
        if self.task == "classification":
            cls = out.argmax(axis=1)
            # map 0,1,2 -> -1,0,1
            return (cls - 1).astype(np.int8)
        return out.squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, X_seq: np.ndarray, *, device: torch.device, batch_size: int = 512) -> np.ndarray:
        if self.task != "classification":
            raise AttributeError("predict_proba only available for classification.")
        self.net.eval()
        outs = []
        for i in range(0, len(X_seq), batch_size):
            xb = torch.tensor(X_seq[i : i + batch_size], dtype=torch.float32, device=device)
            logits = self.net(xb)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            outs.append(probs)
        return np.concatenate(outs, axis=0)


def make_lstm_classifier(
    *,
    n_features: int,
    seq_len: int,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
) -> TorchSeqModel:
    net = LSTMHead(
        n_features=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        out_dim=3,
    )
    return TorchSeqModel(task="classification", net=net, seq_len=seq_len)


def make_transformer_classifier(
    *,
    n_features: int,
    seq_len: int,
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 3,
    dropout: float = 0.1,
) -> TorchSeqModel:
    net = TransformerEncoderHead(
        n_features=n_features,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=dropout,
        out_dim=3,
    )
    return TorchSeqModel(task="classification", net=net, seq_len=seq_len)

