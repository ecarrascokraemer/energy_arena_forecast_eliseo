"""Bidirectional LSTM over the 96 quarter hours of the delivery day.

Every time step carries that quarter hour's as-of features (weather per
cluster and area means, load, price lags D-k / D-k-1 / D-7, rolling price
statistics, TTF / EUA / gas cost, calendar, MTU as sin/cos).  The LSTM reads
the whole day in both directions (all inputs are forecasts known at the
cut-off, the target day's prices are never an input) and outputs one price
per quarter hour.

Training data: sliding windows of 96 steps (stride 2 h) over the
chronologically concatenated training days -> ~700 sequences from 60 days
instead of 60.  Target robustly standardised and arcsinh-transformed (as
LEAR).  Small network, dropout, weight decay, gradient clipping and an
average over 3 seeds against the tiny sample size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.models import _robust, row_columns

SEQ_LEN = 96
STRIDE = 8


class _Net:
    def __new__(cls, n_in: int, hidden: int, dropout: float):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout))
                self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True,
                                    bidirectional=True, dropout=dropout)
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

            def forward(self, x):
                out, _ = self.lstm(self.inp(x))
                return self.head(out).squeeze(-1)

        return Net()


class LSTMForecaster:
    name = "lstm"

    def __init__(self, hidden: int = 48, dropout: float = 0.2, epochs: int = 30, seeds: int = 3,
                 lr: float = 2e-3, weight_decay: float = 1e-4, batch: int = 32):
        self.hidden, self.dropout, self.epochs, self.seeds = hidden, dropout, epochs, seeds
        self.lr, self.weight_decay, self.batch = lr, weight_decay, batch

    # ---- preprocessing ------------------------------------------------------
    def _design(self, rows: pd.DataFrame) -> np.ndarray:
        X = rows[self.columns].astype(float).fillna(self.fill).fillna(0.0)
        Z = (X.to_numpy() - self.mean) / self.std
        angle = 2 * np.pi * rows["mtu"].to_numpy() / 96
        return np.column_stack([Z, np.sin(angle), np.cos(angle)]).astype("float32")

    def fit(self, rows: pd.DataFrame, days=None):
        import torch

        rows = rows.sort_index()
        self.columns = [c for c in row_columns(rows) if c not in ("mtu", "hour")]
        X = rows[self.columns].astype(float)
        self.fill = X.median()
        X = X.fillna(self.fill).fillna(0.0)
        self.mean, self.std = X.mean().to_numpy(), X.std().replace(0, 1).fillna(1).to_numpy()
        design = self._design(rows)
        y = rows["y"].to_numpy(dtype=float)
        self.y_center, self.y_scale = _robust(y[np.isfinite(y)])
        target = np.arcsinh((y - self.y_center) / self.y_scale).astype("float32")

        # sliding windows over contiguous 15-min stretches with known target
        step_ok = np.r_[True, np.diff(rows.index.asi8) == 15 * 60 * 10**9]
        starts = [s for s in range(0, len(rows) - SEQ_LEN + 1, STRIDE)
                  if step_ok[s + 1:s + SEQ_LEN].all() and np.isfinite(target[s:s + SEQ_LEN]).all()]
        Xs = torch.tensor(np.stack([design[s:s + SEQ_LEN] for s in starts]))
        Ys = torch.tensor(np.stack([target[s:s + SEQ_LEN] for s in starts]))

        torch.set_num_threads(8)
        self.nets = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            net = _Net(Xs.shape[-1], self.hidden, self.dropout)
            optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
            net.train()
            for _ in range(self.epochs):
                order = torch.randperm(len(Xs))
                for i in range(0, len(Xs), self.batch):
                    idx = order[i:i + self.batch]
                    optimizer.zero_grad()
                    loss = torch.nn.functional.mse_loss(net(Xs[idx]), Ys[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
            net.eval()
            self.nets.append(net)
        self.n_sequences = len(starts)
        return self

    def predict(self, rows: pd.DataFrame, days=None) -> pd.Series:
        import torch

        rows = rows.sort_index()
        x = torch.tensor(self._design(rows))[None]
        with torch.no_grad():
            z = np.mean([net(x)[0].numpy() for net in self.nets], axis=0)
        return pd.Series(self.y_center + self.y_scale * np.sinh(z), index=rows.index)

