from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from fx_trader.models.torch_seq import TorchSeqModel


class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, *, seq_len: int) -> None:
        if X.ndim != 2:
            raise ValueError("X must be 2D [N, F].")
        if len(X) != len(y):
            raise ValueError("X and y must have same length.")
        self.X = X.astype(np.float32)
        self.y = y
        self.seq_len = int(seq_len)
        if self.seq_len <= 1:
            raise ValueError("seq_len must be > 1.")

    def __len__(self) -> int:
        # last index is used as label time; need seq_len history
        return max(0, len(self.X) - self.seq_len + 1)

    def __getitem__(self, idx: int):
        x = self.X[idx : idx + self.seq_len]
        y = self.y[idx + self.seq_len - 1]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y)


@dataclass(frozen=True)
class TorchTrainResult:
    best_val_loss: float
    epochs_trained: int


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_torch_seq(
    model: TorchSeqModel,
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 256,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
) -> tuple[TorchSeqModel, TorchTrainResult]:
    device = _device()
    model.to(device)

    # Map labels for classification: {-1,0,1} -> {0,1,2}
    if model.task == "classification":
        y_train2 = (y_train.astype(np.int64) + 1).clip(0, 2)
        y_val2 = (y_val.astype(np.int64) + 1).clip(0, 2)
        loss_fn: nn.Module = nn.CrossEntropyLoss()
    else:
        y_train2 = y_train.astype(np.float32)
        y_val2 = y_val.astype(np.float32)
        loss_fn = nn.MSELoss()

    tr_ds = SeqDataset(X_train, y_train2, seq_len=model.seq_len)
    va_ds = SeqDataset(X_val, y_val2, seq_len=model.seq_len)
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    opt = torch.optim.AdamW(model.net.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_state = None
    bad = 0

    for ep in range(epochs):
        model.net.train()
        for xb, yb in tr_dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model.net(xb)
            if model.task == "classification":
                loss = loss_fn(out, yb.long())
            else:
                loss = loss_fn(out.squeeze(-1), yb.float())
            loss.backward()
            opt.step()

        # Validate
        model.net.eval()
        losses = []
        with torch.no_grad():
            for xb, yb in va_dl:
                xb = xb.to(device)
                yb = yb.to(device)
                out = model.net(xb)
                if model.task == "classification":
                    loss = loss_fn(out, yb.long())
                else:
                    loss = loss_fn(out.squeeze(-1), yb.float())
                losses.append(float(loss.detach().cpu().item()))
        val_loss = float(np.mean(losses)) if losses else float("inf")

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= early_stopping_patience:
                break

    if best_state is not None:
        model.net.load_state_dict(best_state)

    return model, TorchTrainResult(best_val_loss=best_val, epochs_trained=ep + 1)

