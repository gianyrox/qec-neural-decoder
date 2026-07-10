"""A recurrent (GRU) decoder — the temporal fast-path.

Why recurrent. A syndrome is not one flat vector: it is a SEQUENCE of measurement rounds.
A physical error at round t lights detectors at t; a *measurement* error lights a detector
at t and the same check at t+1 (a vertical edge in the matching graph). That temporal
correlation is exactly what a recurrent net is built to model — it walks the rounds in
order, carrying a hidden state, and shares one set of weights across every round (so it
learns the per-round update rule once and applies it T times, the temporal analogue of a
CNN's spatial weight-sharing). This is why the field's strongest decoders (Google's
AlphaQubit) are recurrent over rounds rather than flat MLPs.

Layout: the syndrome is reshaped to (batch, T rounds, S spatial checks) from Stim detector
coordinates (grid_layout: last coord = time, rest = flattened space), a GRU consumes the T
rounds, and a tiny head reads the final hidden state to predict the logical flip. Small
hidden width keeps the FLOP-intrinsic latency (src/latency.py) tiny and ~flat in distance —
the fast-path stays fast while gaining the temporal prior.

Runs on GPU (CUDA/ROCm) if available, else CPU.
"""
from __future__ import annotations
import numpy as np

from .features import grid_layout


def _torch():
    import torch
    return torch


class GRUDecoder:
    def __init__(self, circuit, hidden=64, layers=1, seed=0):
        torch = _torch()
        torch.manual_seed(seed)
        self.T, self.S, self.idx = grid_layout(circuit)
        self.H, self.L = hidden, layers
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gru = torch.nn.GRU(input_size=self.S, hidden_size=hidden,
                                num_layers=layers, batch_first=True).to(self.device)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        ).to(self.device)

    def _seq(self, detectors: np.ndarray):
        """Reshape a batch of raw syndromes to (n, T, S) sequences over rounds."""
        torch = _torch()
        n = len(detectors)
        g = np.zeros((n, self.T, self.S), dtype=np.float32)
        valid = self.idx >= 0
        g[:, valid] = detectors[:, self.idx[valid]].astype(np.float32)
        return torch.from_numpy(g).to(self.device)                  # (n, T, S)

    def _params(self):
        return list(self.gru.parameters()) + list(self.head.parameters())

    def _forward(self, X):
        out, h = self.gru(X)                 # out: (n, T, H)
        return self.head(out[:, -1, :]).squeeze(1)   # last round's hidden state

    def fit(self, detectors, observables, epochs=25, batch=1024, lr=2e-3, verbose=False):
        torch = _torch()
        X = self._seq(detectors)
        y = torch.from_numpy(observables[:, 0].astype(np.float32)).to(self.device)
        opt = torch.optim.Adam(self._params(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        n = len(X)
        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            tot = 0.0
            self.gru.train(); self.head.train()
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = lossf(self._forward(X[idx]), y[idx])
                loss.backward(); opt.step()
                tot += float(loss) * len(idx)
            if verbose:
                print(f"  epoch {ep+1}/{epochs} loss {tot/n:.4f}")
        return self

    def predict_proba1(self, detectors):
        torch = _torch()
        self.gru.eval(); self.head.eval()
        with torch.no_grad():
            return torch.sigmoid(self._forward(self._seq(detectors))).cpu().numpy()

    def decode_batch(self, detectors):
        return (self.predict_proba1(detectors) >= 0.5).astype(np.uint8)[:, None]

    def flops(self) -> int:
        """Forward-pass FLOPs (2*MACs). One GRU cell = 3 gates, each S*H + H*H MACs,
        applied over T rounds; plus the 2-layer head."""
        S, H, T, L = self.S, self.H, self.T, self.L
        per_cell = 3 * (S * H + H * H)          # first layer input = S
        per_cell_upper = 3 * (H * H + H * H)    # stacked layers input = H
        gru = per_cell + (L - 1) * per_cell_upper
        f = 2 * gru * T                         # over all rounds
        f += 2 * (H * H + H * 1)                # head
        return int(f)

    def param_count(self) -> int:
        return sum(p.numel() for p in self._params())


class ConvGRUDecoder:
    """AlphaQubit-lite: a spatial conv extracts per-round defect features (weight-shared
    across space), then a GRU integrates those features across rounds (weight-shared across
    time). Spatial structure AND temporal structure, each with its own weight-sharing prior
    — the combination the pure CNN (space only) and pure GRU (time only) each lack. This is
    the shape of the field's strong decoders, shrunk to stay inside the latency budget."""

    def __init__(self, circuit, conv_channels=16, hidden=64, seed=0):
        torch = _torch()
        torch.manual_seed(seed)
        self.T, self.S, self.idx = grid_layout(circuit)
        self.C, self.H = conv_channels, hidden
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # per-round spatial feature extractor: Conv1d over the S checks (shared across rounds)
        self.conv = torch.nn.Sequential(
            torch.nn.Conv1d(1, conv_channels, kernel_size=3, padding=1), torch.nn.ReLU(),
        ).to(self.device)
        self.emb = self.C * self.S                       # per-round embedding width
        self.gru = torch.nn.GRU(input_size=self.emb, hidden_size=hidden,
                                batch_first=True).to(self.device)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        ).to(self.device)

    def _seq(self, detectors):
        torch = _torch()
        n = len(detectors)
        g = np.zeros((n, self.T, self.S), dtype=np.float32)
        valid = self.idx >= 0
        g[:, valid] = detectors[:, self.idx[valid]].astype(np.float32)
        return torch.from_numpy(g).to(self.device)       # (n, T, S)

    def _params(self):
        return (list(self.conv.parameters()) + list(self.gru.parameters())
                + list(self.head.parameters()))

    def _forward(self, X):                                # X: (n, T, S)
        n, T, S = X.shape
        c = self.conv(X.reshape(n * T, 1, S))            # (n*T, C, S)
        c = c.reshape(n, T, self.emb)                    # (n, T, C*S)
        out, _ = self.gru(c)                             # (n, T, H)
        return self.head(out[:, -1, :]).squeeze(1)

    def fit(self, detectors, observables, epochs=25, batch=1024, lr=2e-3, verbose=False):
        torch = _torch()
        X = self._seq(detectors)
        y = torch.from_numpy(observables[:, 0].astype(np.float32)).to(self.device)
        opt = torch.optim.Adam(self._params(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        n = len(X)
        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            self.conv.train(); self.gru.train(); self.head.train()
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = lossf(self._forward(X[idx]), y[idx])
                loss.backward(); opt.step()
        return self

    def predict_proba1(self, detectors):
        torch = _torch()
        self.conv.eval(); self.gru.eval(); self.head.eval()
        with torch.no_grad():
            return torch.sigmoid(self._forward(self._seq(detectors))).cpu().numpy()

    def decode_batch(self, detectors):
        return (self.predict_proba1(detectors) >= 0.5).astype(np.uint8)[:, None]

    def flops(self) -> int:
        S, C, H, T = self.S, self.C, self.H, self.T
        conv = 2 * S * (1 * C * 3) * T           # Conv1d over space, every round
        gru = 2 * 3 * (self.emb * H + H * H) * T  # GRU over rounds
        head = 2 * (H * H + H * 1)
        return int(conv + gru + head)

    def param_count(self) -> int:
        return sum(p.numel() for p in self._params())
