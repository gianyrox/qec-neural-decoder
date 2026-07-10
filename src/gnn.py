"""A graph neural network decoder on the matching graph — the field's scaling architecture.

Every decoder before this fed the syndrome to a grid (CNN) or a sequence (GRU). But the
object MWPM actually works on is a GRAPH: nodes are detectors, and an edge joins the two
detectors a single error mechanism flips (Stim's decomposed detector error model, the exact
graph PyMatching matches on). A GNN operates on that native structure — each detector node
starts with its syndrome bit, exchanges messages with its graph neighbours for a few rounds,
and a global readout predicts the logical flip.

Why this is the right tool for scale. A conv's cost grows with the whole (T·Y·X) grid; a
GNN's message passing grows with the number of EDGES, which for these codes is sparse and
grows ~linearly in detectors, not with the padded grid volume. And it respects the exact
geometry — space edges AND time edges — with one shared message function, so it does not
relearn locality per position (CNN) or flatten the 2D lattice (§8). This is why the strongest
published neural decoders (Google's AlphaQubit family, Riverlane) are graph/recurrent, not
plain convs. Here it is, small and dependency-light (hand-rolled scatter-add message passing,
no torch_geometric).

Readout is SUM-pool, not mean: the logical observable is a parity of error mechanisms, and a
sum preserves the parity signal a mean would wash out (the §6 lesson, on a graph).

Runs on GPU (CUDA/ROCm) if available, else CPU.
"""
from __future__ import annotations
import numpy as np
import pymatching

from .code import detector_error_model


def build_graph(circuit):
    """Edge list of the detector matching graph, from PyMatching. Returns (num_nodes,
    edge_index [2,E] undirected, edge_weight [E], node_coords [n,ndim]). Boundary edges (one
    real endpoint) are dropped for message passing, but each node also gets a boundary flag
    baked into its coords via a degree feature. Coords come from Stim (normalized 0..1) so
    nodes have a positional identity — without it, every lit detector looks the same and a
    shallow GNN cannot tell an interior defect from a boundary one."""
    m = pymatching.Matching.from_detector_error_model(detector_error_model(circuit))
    n = circuit.num_detectors
    src, dst, w = [], [], []
    boundary = np.zeros(n, dtype=np.float32)
    for e in m.edges():
        u, v, attr = e[0], e[1], e[2]
        weight = float(attr.get("weight", 1.0)) if isinstance(attr, dict) else 1.0
        if v is None or u is None:
            if u is not None:
                boundary[u] = 1.0          # this node connects to the code boundary
            continue
        src += [u, v]; dst += [v, u]; w += [weight, weight]
    edge_index = np.array([src, dst], dtype=np.int64) if src else np.zeros((2, 0), np.int64)
    edge_weight = np.array(w, dtype=np.float32) if w else np.zeros((0,), np.float32)
    # positional encoding: normalized detector coordinates + the boundary flag
    coords_map = circuit.get_detector_coordinates()
    ndim = max((len(coords_map[i]) for i in range(n)), default=1)
    coords = np.zeros((n, ndim), dtype=np.float32)
    for i in range(n):
        c = coords_map.get(i, [])
        for j in range(ndim):
            coords[i, j] = c[j] if j < len(c) else 0.0
    lo, hi = coords.min(0), coords.max(0)
    coords = (coords - lo) / np.where(hi - lo > 0, hi - lo, 1.0)     # 0..1 per axis
    node_feat = np.concatenate([coords, boundary[:, None]], axis=1)  # [n, ndim+1]
    return n, edge_index, edge_weight, node_feat


def _torch():
    import torch
    return torch


class GNNDecoder:
    def __init__(self, circuit, hidden=32, layers=3, seed=0):
        torch = _torch()
        torch.manual_seed(seed)
        self.n, ei, ew, nf = build_graph(circuit)
        self.E = ei.shape[1]
        self.H, self.L = hidden, layers
        self.Fin = nf.shape[1] + 1                       # positional feats + syndrome bit
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.edge_index = torch.from_numpy(ei).to(self.device)
        # per-edge gate from the matching-graph weight (the same signal MWPM uses), 0..1
        ew_t = torch.from_numpy(ew).to(self.device)
        self.edge_gate = torch.exp(-ew_t).view(1, -1, 1) if self.E > 0 else None
        self.node_feat = torch.from_numpy(nf).to(self.device).unsqueeze(0)  # (1,n,Fpos)
        self.embed = torch.nn.Linear(self.Fin, hidden).to(self.device)
        # one shared message function per layer: combine self + aggregated neighbour messages
        self.self_lin = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, hidden) for _ in range(layers)]).to(self.device)
        self.msg_lin = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, hidden) for _ in range(layers)]).to(self.device)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        ).to(self.device)

    def _params(self):
        ps = list(self.embed.parameters()) + list(self.head.parameters())
        for m in self.self_lin: ps += list(m.parameters())
        for m in self.msg_lin: ps += list(m.parameters())
        return ps

    def _forward(self, x):                 # x: (B, n, Fin) — coords + boundary + syndrome bit
        torch = _torch()
        h = torch.relu(self.embed(x))      # (B, n, H)
        src, dst = self.edge_index[0], self.edge_index[1]
        for li in range(self.L):
            if self.E > 0:
                msg = self.msg_lin[li](h).index_select(1, src)   # (B, E, H)
                msg = msg * self.edge_gate                       # weight the message
                agg = torch.zeros_like(h)
                agg.index_add_(1, dst, msg)                      # agg[dst] += gated msg[src]
            else:
                agg = torch.zeros_like(h)
            h = torch.relu(self.self_lin[li](h) + agg)
        pooled = h.sum(dim=1)              # SUM-pool preserves parity
        return self.head(pooled).squeeze(1)

    def _x(self, detectors):
        torch = _torch()
        B = len(detectors)
        bit = torch.from_numpy(detectors.astype(np.float32)[:, :, None]).to(self.device)
        pos = self.node_feat.expand(B, -1, -1)      # broadcast positional feats over batch
        return torch.cat([pos, bit], dim=2)         # (B, n, Fin)

    def fit(self, detectors, observables, epochs=25, batch=512, lr=2e-3, verbose=False):
        torch = _torch()
        X = self._x(detectors)
        y = torch.from_numpy(observables[:, 0].astype(np.float32)).to(self.device)
        opt = torch.optim.Adam(self._params(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        n = len(X)
        for ep in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for m in list(self.self_lin) + list(self.msg_lin): m.train()
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = lossf(self._forward(X[idx]), y[idx])
                loss.backward(); opt.step()
        return self

    def predict_proba1(self, detectors):
        torch = _torch()
        with torch.no_grad():
            return torch.sigmoid(self._forward(self._x(detectors))).cpu().numpy()

    def decode_batch(self, detectors):
        return (self.predict_proba1(detectors) >= 0.5).astype(np.uint8)[:, None]

    def flops(self) -> int:
        """Forward FLOPs (2*MACs): embed + L×(self-linear + message-linear over nodes +
        edge aggregation) + head. Aggregation is E·H adds; linears are n·H·H each."""
        n, E, H, L = self.n, self.E, self.H, self.L
        f = 2 * n * (self.Fin * H)                           # embed (positional + bit)
        for _ in range(L):
            f += 2 * n * (H * H)                             # self linear
            f += 2 * n * (H * H)                             # message linear
            f += E * H                                       # gated scatter-add aggregation
        f += 2 * (H * H + H * 1)                             # head
        return int(f)

    def param_count(self) -> int:
        return sum(p.numel() for p in self._params())
