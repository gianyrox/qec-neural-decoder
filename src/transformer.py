"""A syndrome transformer — the AlphaQubit-style architecture, attacking d=7 on accuracy.

The GPU experiment (FINDINGS §15) showed that scaling a Conv3d up does not close d=7: the
gap is architectural. The field's answer (Google DeepMind's AlphaQubit) is a recurrent
transformer over the syndrome — self-attention lets every detector talk to every other
detector directly, so a defect and its far-away partner (a long error chain, the thing that
flips the logical) are one attention hop apart, instead of many message-passing/conv steps.

This is a compact, dependency-light version of that idea. Each detector becomes a TOKEN
carrying (a) its syndrome bit and (b) a learned positional embedding of its real (x, y, t)
coordinate — so the transformer knows the space-time geometry. A stack of standard
transformer-encoder layers (multi-head self-attention + FFN) mixes the tokens globally, and
a mean-pool + head reads off the logical flip.

Honest scope. Attention is O(tokens^2), so this decoder is FIRMLY in the accurate-but-slow
corner (AlphaQubit itself is >10 us/round — too slow for the 1 us budget). It is NOT a
real-time fast-path. Its job here is to answer the ACCURACY question the Conv3d could not:
does a genuinely more expressive architecture decode d=7 better? Latency is reported honestly
(FLOP-based) so the trade-off is explicit.

Runs on GPU (ROCm/CUDA) if available.
"""
from __future__ import annotations
import numpy as np
import stim


def _coords(circuit: stim.Circuit):
    """Normalized (0..1 per axis) detector coordinates, shape (n, ndim). The token positions."""
    cmap = circuit.get_detector_coordinates()
    n = circuit.num_detectors
    ndim = max((len(cmap[i]) for i in range(n)), default=1)
    C = np.zeros((n, ndim), dtype=np.float32)
    for i in range(n):
        c = cmap.get(i, [])
        for j in range(ndim):
            C[i, j] = c[j] if j < len(c) else 0.0
    lo, hi = C.min(0), C.max(0)
    return (C - lo) / np.where(hi - lo > 0, hi - lo, 1.0)


def _torch():
    import torch
    return torch


class TransformerDecoder:
    def __init__(self, circuit, d_model=64, nhead=4, layers=3, ff=128, seed=0):
        torch = _torch()
        torch.manual_seed(seed)
        self.n = circuit.num_detectors
        self.d_model, self.nhead, self.layers, self.ff = d_model, nhead, layers, ff
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        coords = _coords(circuit)
        self.ndim = coords.shape[1]
        self.pos = torch.from_numpy(coords).to(self.device)          # (n, ndim), constant
        self.bit_embed = torch.nn.Linear(1, d_model).to(self.device)
        self.pos_embed = torch.nn.Linear(self.ndim, d_model).to(self.device)
        enc = torch.nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff,
            batch_first=True, dropout=0.0)
        self.encoder = torch.nn.TransformerEncoder(enc, num_layers=layers).to(self.device)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_model), torch.nn.ReLU(),
            torch.nn.Linear(d_model, 1),
        ).to(self.device)

    def _params(self):
        return (list(self.bit_embed.parameters()) + list(self.pos_embed.parameters())
                + list(self.encoder.parameters()) + list(self.head.parameters()))

    def _tokens(self, detectors):
        torch = _torch()
        B = len(detectors)
        bit = torch.from_numpy(detectors.astype(np.float32)[:, :, None]).to(self.device)
        tok = self.bit_embed(bit) + self.pos_embed(self.pos).unsqueeze(0)  # (B, n, d_model)
        return tok

    def _forward(self, detectors):
        h = self.encoder(self._tokens(detectors))       # (B, n, d_model)
        return self.head(h.mean(dim=1)).squeeze(1)       # mean-pool over tokens

    def fit(self, detectors, observables, epochs=25, batch=512, lr=1e-3, verbose=False):
        torch = _torch()
        y = torch.from_numpy(observables[:, 0].astype(np.float32)).to(self.device)
        opt = torch.optim.Adam(self._params(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        n = len(detectors)
        idx_all = np.arange(n)
        for ep in range(epochs):
            self.encoder.train(); self.head.train()
            perm = np.random.default_rng(ep).permutation(n)
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                opt.zero_grad()
                out = self._forward(detectors[b])
                loss = lossf(out, y[b])
                loss.backward(); opt.step()
            if verbose:
                print(f"  epoch {ep+1}/{epochs}", flush=True)
        return self

    def predict_proba1(self, detectors, batch=4096):
        torch = _torch()
        self.encoder.eval(); self.head.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(detectors), batch):
                outs.append(torch.sigmoid(self._forward(detectors[i:i + batch])).cpu().numpy())
        return np.concatenate(outs)

    def decode_batch(self, detectors):
        return (self.predict_proba1(detectors) >= 0.5).astype(np.uint8)[:, None]

    def flops(self) -> int:
        """Forward FLOPs (2*MACs). Per encoder layer: QKV + out projections (4·n·d²),
        attention scores + weighted values (2·n²·d), FFN (2·n·d·ff). Plus embeddings + head."""
        n, d, L, ff = self.n, self.d_model, self.layers, self.ff
        per_layer = 2 * (4 * n * d * d) + 2 * (2 * n * n * d) + 2 * (2 * n * d * ff)
        f = 2 * (n * 1 * d) + 2 * (n * self.ndim * d)   # bit + pos embeddings
        f += L * per_layer
        f += 2 * (d * d + d * 1)                         # head
        return int(f)

    def param_count(self) -> int:
        return sum(p.numel() for p in self._params())
