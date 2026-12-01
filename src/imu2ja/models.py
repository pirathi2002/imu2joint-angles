"""Models: ridge regression on lagged window features, a non-causal TCN, and a small bi-LSTM."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

# ----------------------------------------------------------------------------- ridge baseline
LAGS = (-32, -16, -8, -4, 0, 4, 8, 16, 32)  # samples at 60 Hz (+-0.53 s)
STAT_HALF = 16


def window_features(x: np.ndarray) -> np.ndarray:
    """x: (T, C) normalised signals -> (T, C*(len(LAGS)+2)) lagged samples + local mean/std."""
    T, C = x.shape
    pad = max(abs(l) for l in LAGS)
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    feats = [xp[pad + l: pad + l + T] for l in LAGS]
    k = 2 * STAT_HALF + 1
    cs = np.cumsum(np.pad(x, ((STAT_HALF + 1, STAT_HALF), (0, 0)), mode="edge"), 0)
    cs2 = np.cumsum(np.pad(x**2, ((STAT_HALF + 1, STAT_HALF), (0, 0)), mode="edge"), 0)
    mean = (cs[k:] - cs[:-k]) / k
    var = (cs2[k:] - cs2[:-k]) / k - mean**2
    feats += [mean, np.sqrt(np.clip(var, 0, None))]
    return np.concatenate(feats, 1)


class Ridge:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, Y):
        self.mx, self.my = X.mean(0), Y.mean(0)
        Xc = X - self.mx
        A = Xc.T @ Xc + self.alpha * len(X) * 1e-3 * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, Xc.T @ (Y - self.my))
        return self

    def predict(self, X):
        return (X - self.mx) @ self.W + self.my


# ----------------------------------------------------------------------------- deep models
class ChannelNorm(nn.Module):
    """LayerNorm over channels at each time step (independent of sequence length)."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):  # (B, C, T)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class TCN(nn.Module):
    """Non-causal dilated residual 1D CNN; sequence-to-sequence (one angle vector per sample).

    Receptive field = 1 + (k-1) * sum(dilations) = 1 + 4*31 = 125 samples (~2.1 s at 60 Hz).
    """

    def __init__(self, c_in: int, c_out: int, width: int = 64, k: int = 5, dilations=(1, 2, 4, 8, 16), p_drop: float = 0.1):
        super().__init__()
        self.inp = nn.Conv1d(c_in, width, 1)
        self.blocks = nn.ModuleList()
        for d in dilations:
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(width, width, k, dilation=d, padding=d * (k - 1) // 2),
                    ChannelNorm(width),
                    nn.GELU(),
                    nn.Dropout(p_drop),
                    nn.Conv1d(width, width, 1),
                )
            )
        self.out = nn.Conv1d(width, c_out, 1)

    def forward(self, x):  # x: (B, T, C)
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h).transpose(1, 2)


class BiLSTM(nn.Module):
    def __init__(self, c_in: int, c_out: int, hidden: int = 64, layers: int = 2, p_drop: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(c_in, hidden)
        self.lstm = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True, dropout=p_drop)
        self.out = nn.Linear(2 * hidden, c_out)

    def forward(self, x):
        h, _ = self.lstm(torch.relu(self.inp(x)))
        return self.out(h)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
