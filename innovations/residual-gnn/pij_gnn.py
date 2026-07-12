"""A structure-aware GNN decoder that consumes Google's pij correlation prior — the one
untested path to beating MWPM on real Sycamore data.

The flat learned residual (innovations/residual/) could not beat MWPM because the exploitable
correlated-noise signal is not in the raw syndrome bits — it lives in the detector-pair
correlation matrix (`pij_*.dem`) that Google's correlated-matching and tensor-network decoders
consume to *reweight the matching graph*. This decoder gives a learned model that same signal:
message passing runs on the matching graph, and every edge carries the circuit-modeled AND the
empirically-measured (pij) probability plus their difference, gated by a small learned edge MLP.
So the network can learn how to trust each edge exactly the way correlated matching does, then
read a global parity for the logical observable.

Two heads are supported:
  - "direct"  : predict the logical observable outright.
  - "residual": predict a correction bit XOR-ed onto a base decoder's prediction (base = MWPM
                on the circuit DEM, or on the pij DEM). The base already carries the matching
                optimum; the GNN only has to spot where the correlated prior flips the class.

Runs on GPU (ROCm/CUDA) if available.
"""
from __future__ import annotations
import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.pij_features import build_pij_graph  # noqa: E402


def _torch():
    import torch
    return torch


class PijGNN:
    """GNN over the matching graph with pij-informed edge gating.

    use_pij=False drops the pij features (ablation: circuit-only edges) so we can isolate
    exactly how much the correlation prior buys.
    """

    def __init__(self, folder, hidden=64, layers=4, seed=0,
                 use_pij=True, pij_file="pij_from_even_for_odd.dem"):
        torch = _torch()
        torch.manual_seed(seed)
        g = build_pij_graph(folder, pij_file=pij_file)
        self.n = g["n"]
        self.H, self.L = hidden, layers
        self.use_pij = use_pij
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        ei = g["edge_index"]
        self.E = ei.shape[1]
        self.edge_index = torch.from_numpy(ei).to(self.device)

        # edge features: with pij = full 7-dim vector; without = circuit-only columns (0,3,6)
        ef = g["edge_feat"]
        if not use_pij and self.E > 0:
            ef = ef[:, [0, 3, 6]]                     # circ_p, circ_logit, flips_obs
        self.Fe = ef.shape[1] if self.E > 0 else 1
        self.edge_feat = (torch.from_numpy(ef).to(self.device).unsqueeze(0)
                          if self.E > 0 else None)    # (1, E, Fe)

        # node features: positional always; pij node stats (last 4 cols) only when use_pij
        nf = g["node_feat"]
        if not use_pij:
            nf = nf[:, :-4]                           # keep coords + boundary, drop pij stats
        self.node_feat = torch.from_numpy(nf).to(self.device).unsqueeze(0)  # (1,n,Fn)
        self.Fn = nf.shape[1]
        self.Fin = self.Fn + 1                        # + syndrome bit

        # learned edge gate from edge features -> scalar in (0,1)
        self.edge_mlp = torch.nn.Sequential(
            torch.nn.Linear(self.Fe, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        ).to(self.device)
        self.embed = torch.nn.Linear(self.Fin, hidden).to(self.device)
        self.self_lin = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, hidden) for _ in range(layers)]).to(self.device)
        self.msg_lin = torch.nn.ModuleList(
            [torch.nn.Linear(hidden, hidden) for _ in range(layers)]).to(self.device)
        self.norms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(hidden) for _ in range(layers)]).to(self.device)
        self.pool_norm = torch.nn.LayerNorm(hidden).to(self.device)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        ).to(self.device)

    def _modules(self):
        return ([self.edge_mlp, self.embed, self.head, self.pool_norm]
                + list(self.self_lin) + list(self.msg_lin) + list(self.norms))

    def _params(self):
        ps = []
        for m in self._modules():
            ps += list(m.parameters())
        return ps

    def _edge_gate(self):
        torch = _torch()
        if self.E == 0:
            return None
        return torch.sigmoid(self.edge_mlp(self.edge_feat))    # (1, E, 1)

    def _forward(self, x):                     # x: (B, n, Fin)
        torch = _torch()
        h = torch.relu(self.embed(x))
        gate = self._edge_gate()
        src, dst = self.edge_index[0], self.edge_index[1]
        for li in range(self.L):
            if self.E > 0:
                msg = self.msg_lin[li](h).index_select(1, src)   # (B,E,H)
                msg = msg * gate                                 # learned per-edge gate
                agg = torch.zeros_like(h)
                agg.index_add_(1, dst, msg)
            else:
                agg = torch.zeros_like(h)
            h = self.norms[li](torch.relu(self.self_lin[li](h) + agg))
        pooled = h.sum(dim=1) / (self.n ** 0.5)   # sum-pool (parity) with scale control
        return self.head(self.pool_norm(pooled)).squeeze(1)

    def _x(self, detectors):
        torch = _torch()
        B = len(detectors)
        bit = torch.from_numpy(detectors.astype(np.float32)[:, :, None]).to(self.device)
        pos = self.node_feat.expand(B, -1, -1)
        return torch.cat([pos, bit], dim=2)

    def fit(self, detectors, targets, epochs=40, batch=1024, lr=1e-3,
            val=None, patience=8, verbose=False):
        """Train to predict `targets` (0/1 per shot): the logical observable (direct) or the
        correction bit (residual). Early-stops on validation BCE if `val=(Xv,yv)` given."""
        torch = _torch()
        X = self._x(detectors)
        y = torch.from_numpy(targets.astype(np.float32)).to(self.device)
        opt = torch.optim.Adam(self._params(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        n = len(X)
        best, best_state, bad = float("inf"), None, 0
        Xv = self._x(val[0]) if val is not None else None
        yv = (torch.from_numpy(val[1].astype(np.float32)).to(self.device)
              if val is not None else None)
        for ep in range(epochs):
            for m in self._modules():
                m.train()
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = lossf(self._forward(X[idx]), y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._params(), 5.0)
                opt.step()
            if val is not None:
                for m in self._modules():
                    m.eval()
                with torch.no_grad():
                    vloss = lossf(self._forward(Xv), yv).item()
                if verbose:
                    print(f"  ep{ep:02d} val_bce={vloss:.4f}")
                if vloss < best - 1e-4:
                    best, bad = vloss, 0
                    best_state = [ {k: v.detach().clone() for k, v in m.state_dict().items()}
                                   for m in self._modules() ]
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if best_state is not None:
            for m, st in zip(self._modules(), best_state):
                m.load_state_dict(st)
        return self

    def free(self):
        """Release GPU memory held by this model (call before building the next one)."""
        torch = _torch()
        for attr in ("edge_index", "edge_feat", "node_feat"):
            setattr(self, attr, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict_proba1(self, detectors, batch=1024):
        torch = _torch()
        for m in self._modules():
            m.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(detectors), batch):
                x = self._x(detectors[i:i + batch])
                outs.append(torch.sigmoid(self._forward(x)).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros(0)

    def predict_bit(self, detectors, thresh=0.5):
        return (self.predict_proba1(detectors) >= thresh).astype(np.uint8)

    def param_count(self):
        return sum(p.numel() for p in self._params())
