"""An EXACT 2D-structure decoder for the surface code — Conv3d over the real (x, y, t)
lattice.

Everything before this reshaped the syndrome to (time × flattened-space) and ran a 2D conv.
That flattening throws away the surface code's true 2D adjacency: two checks next to each
other on the lattice can land far apart in the flattened ordering, so the conv's locality
prior is weaker than it should be (FINDINGS §8, §9). The fix is to keep the geometry: place
each detector at its real (t, y, x) cell and convolve with a 3D kernel that sees genuine
space-space-time neighbours — the exact structure MWPM's matching graph has, and the exact
structure AlphaQubit's per-round 2D conv exploits.

`grid_layout_3d` builds the (T, Y, X) index grid from Stim's (x, y, time) detector
coordinates (empty cells — the checkerboard's other colour — stay -1 → 0). `Conv3dDecoder`
runs two small 3D convs, keeps every position (flatten, not pool — global pooling destroys
the parity that determines the logical flip, FINDINGS §6), and a tiny head reads the flip.

Falls back gracefully on the repetition code (one spatial axis → Y=1, a degenerate 3D conv).
Runs on GPU (CUDA/ROCm) if available, else CPU.
"""
from __future__ import annotations
import numpy as np
import stim


def grid_layout_3d(circuit: stim.Circuit):
    """Map each detector to a (t, y, x) cell from its (x, y, time) coordinates.
    Returns (T, Y, X, idx_grid) where idx_grid[t, y, x] = detector index (or -1).

    Time is the LAST coordinate axis (Stim convention). The two leading spatial axes are
    the surface-code lattice; if there is only one spatial axis (repetition code), Y is
    collapsed to size 1 so the same Conv3d path still runs."""
    coords = circuit.get_detector_coordinates()
    n = circuit.num_detectors
    ndim = max(len(coords[i]) for i in range(n))
    ts = sorted({coords[i][-1] for i in range(n)})
    if ndim >= 3:                                   # (x, y, time) — surface code
        xs = sorted({coords[i][0] for i in range(n)})
        ys = sorted({coords[i][1] for i in range(n)})
    else:                                           # (x, time) — repetition code
        xs = sorted({coords[i][0] for i in range(n)})
        ys = [0.0]
    t_of = {v: j for j, v in enumerate(ts)}
    x_of = {v: j for j, v in enumerate(xs)}
    y_of = {v: j for j, v in enumerate(ys)}
    idx = -np.ones((len(ts), len(ys), len(xs)), dtype=int)
    for i in range(n):
        c = coords[i]
        y = y_of[c[1]] if ndim >= 3 else 0
        idx[t_of[c[-1]], y, x_of[c[0]]] = i
    return len(ts), len(ys), len(xs), idx


def _torch():
    import torch
    return torch


class Conv3dDecoder:
    def __init__(self, circuit, channels=(8, 16), head=64, seed=0):
        torch = _torch()
        torch.manual_seed(seed)
        self.T, self.Y, self.X, self.idx = grid_layout_3d(circuit)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        C1, C2 = channels
        self._C1, self._C2, self._head = C1, C2, head
        self.net = torch.nn.Sequential(
            torch.nn.Conv3d(1, C1, kernel_size=3, padding=1), torch.nn.ReLU(),
            torch.nn.Conv3d(C1, C2, kernel_size=3, padding=1), torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(C2 * self.T * self.Y * self.X, head), torch.nn.ReLU(),
            torch.nn.Linear(head, 1),
        ).to(self.device)

    def _grid(self, detectors):
        torch = _torch()
        n = len(detectors)
        g = np.zeros((n, self.T, self.Y, self.X), dtype=np.float32)
        valid = self.idx >= 0
        g[:, valid] = detectors[:, self.idx[valid]].astype(np.float32)
        return torch.from_numpy(g[:, None]).to(self.device)     # (n,1,T,Y,X)

    def fit(self, detectors, observables, epochs=25, batch=1024, lr=2e-3, verbose=False):
        torch = _torch()
        X = self._grid(detectors)
        y = torch.from_numpy(observables[:, 0].astype(np.float32)).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        n = len(X)
        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            self.net.train()
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = lossf(self.net(X[idx]).squeeze(1), y[idx])
                loss.backward(); opt.step()
        return self

    def predict_proba1(self, detectors):
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(self._grid(detectors)).squeeze(1)).cpu().numpy()

    def decode_batch(self, detectors):
        return (self.predict_proba1(detectors) >= 0.5).astype(np.uint8)[:, None]

    def flops(self) -> int:
        cells = self.T * self.Y * self.X
        C1, C2 = self._C1, self._C2
        f = 2 * cells * (1 * C1 * 27)                    # conv1 (3x3x3)
        f += 2 * cells * (C1 * C2 * 27)                  # conv2
        f += 2 * (C2 * cells) * self._head + 2 * self._head  # FC head
        return int(f)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters())
