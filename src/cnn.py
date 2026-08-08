"""A small convolutional decoder, the structure-aware fast-path.

Why a CNN. The engineered neighbor-XOR features (src/features.py) gave the network the
*locality signal* but a flat MLP still has to relearn the same local rule at every grid
position independently, so it needs lots of data and still degrades with distance. A
convolution applies ONE shared local filter across the whole space-time grid, it learns
the defect rule once and reuses it everywhere. That weight-sharing is exactly the prior
MWPM has by construction, and it is why the field's decoders are CNNs/GNNs rather than MLPs.

The syndrome is reshaped to its (time × space) grid (from Stim detector coordinates), a
couple of small 2-D convolutions extract local defect patterns, global pooling makes the
head size-independent, and a tiny fully-connected head predicts the logical flip. The net
stays small, so its FLOP-intrinsic latency (src/latency.py) is still ~flat and tiny, the
whole point is accuracy-at-scale WITHOUT giving up the ns-scale latency.

Runs on GPU (ROCm/CUDA) if available, else CPU, a small CNN trains fast either way.
"""
from __future__ import annotations
import time
import numpy as np

from .features import grid_layout


def _torch():
    import torch
    return torch


class CNNDecoder:
    def __init__(self, circuit, channels=(16, 32), seed=0):
        torch = _torch()
        torch.manual_seed(seed)
        self.T, self.S, self.idx = grid_layout(circuit)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        C1, C2 = channels
        # Convolutions share a local defect filter across the grid (the structure prior),
        # then FLATTEN, keeping every position, so the head can read the GLOBAL parity of
        # the defect pattern. Global pooling was wrong here: averaging destroys the parity
        # that determines the logical flip.
        self._C2 = C2
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, C1, kernel_size=3, padding=1), torch.nn.ReLU(),
            torch.nn.Conv2d(C1, C2, kernel_size=3, padding=1), torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(C2 * self.T * self.S, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        ).to(self.device)

    def _grid(self, detectors: np.ndarray):
        torch = _torch()
        n = len(detectors)
        g = np.zeros((n, self.T, self.S), dtype=np.float32)
        valid = self.idx >= 0
        g[:, valid] = detectors[:, self.idx[valid]].astype(np.float32)
        return torch.from_numpy(g[:, None, :, :]).to(self.device)   # (n,1,T,S)

    def fit(self, detectors, observables, epochs=15, batch=1024, lr=2e-3, verbose=False):
        torch = _torch()
        X = self._grid(detectors)
        y = torch.from_numpy(observables[:, 0].astype(np.float32)).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        n = len(X)
        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            tot = 0.0
            self.net.train()
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                out = self.net(X[idx]).squeeze(1)
                loss = lossf(out, y[idx])
                loss.backward(); opt.step()
                tot += float(loss) * len(idx)
            if verbose:
                print(f"  epoch {ep+1}/{epochs} loss {tot/n:.4f}")
        return self

    def predict_proba1(self, detectors):
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            out = self.net(self._grid(detectors)).squeeze(1)
            return torch.sigmoid(out).cpu().numpy()

    def decode_batch(self, detectors):
        return (self.predict_proba1(detectors) >= 0.5).astype(np.uint8)[:, None]

    def flops(self) -> int:
        """Forward-pass FLOPs (2*MACs): conv layers + flattened FC head."""
        px = self.T * self.S
        C1, C2 = 16, self._C2
        f = 2 * px * (1 * C1 * 9)            # conv1
        f += 2 * px * (C1 * C2 * 9)          # conv2
        f += 2 * (C2 * px) * 64 + 2 * 64     # FC1 (flattened) + FC2
        return int(f)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters())
