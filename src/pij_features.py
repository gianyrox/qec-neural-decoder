"""Turn Google's measured detector-pair correlation matrix (`pij_*.dem`) into edge and
node features on the surface-code matching graph — the signal correlated-matching / TN use.

Background. Plain MWPM decodes from the circuit's *modeled* detector error model (DEM): the
per-edge weights come from the ideal noise model baked into the Stim circuit. Real Sycamore
noise is correlated and non-uniform, so those modeled weights are wrong in a structured way.
Google ships, alongside each experiment, an *empirical* DEM estimated from the actual shots —
`pij_from_even_for_odd.dem` / `pij_from_odd_for_even.dem` — where every edge probability is
re-measured from detector-pair correlations (the p_ij matrix). Their correlated-matching and
tensor-network decoders consume exactly this. Our flat learned residual could not beat MWPM
because the raw syndrome bits do not carry this per-edge prior; this module hands it to a
learned decoder as graph features.

Key fact (verified on the data): the circuit DEM matching graph and the pij DEM matching graph
have the *identical* edge topology — same detector pairs — differing only in weights. So we can
attach, to every edge of the matching graph, both the modeled and the empirical probability, and
their difference — which is precisely the correlated-noise signal MWPM throws away.

`build_pij_graph(folder)` returns everything a GNN needs, with edge features aligned 1:1 to the
directed `edge_index` (each undirected edge appears twice, u->v and v->u).
"""
from __future__ import annotations
import numpy as np
import pymatching
import stim


def _edge_map(matching):
    """{(min(u,v),max(u,v)): (weight, error_probability, flips_obs)} for interior edges;
    boundary edges (one real endpoint) keyed by (u, -1)."""
    out = {}
    for e in matching.edges():
        u, v, attr = e[0], e[1], e[2]
        w = float(attr.get("weight", 0.0)) if isinstance(attr, dict) else 0.0
        p = float(attr.get("error_probability", 0.0)) if isinstance(attr, dict) else 0.0
        fault = attr.get("fault_ids", set()) if isinstance(attr, dict) else set()
        flips = 1.0 if (fault and len(fault) > 0) else 0.0
        if u is None and v is None:
            continue
        if v is None or u is None:
            node = u if u is not None else v
            key = (node, -1)
        else:
            key = (min(u, v), max(u, v))
        # combine duplicates as independent errors (probabilistic OR on p; sum has same sign)
        if key in out:
            w0, p0, f0 = out[key]
            p = p0 + p - 2 * p0 * p
            w = min(w0, w)          # keep the lower (more likely) weight
            flips = max(f0, flips)
        out[key] = (w, p, flips)
    return out


def _clip_logit(p, eps=1e-6):
    p = min(max(p, eps), 1 - eps)
    return float(np.log(p / (1 - p)))


def build_pij_graph(folder, pij_file="pij_from_even_for_odd.dem"):
    """Build the matching graph with per-edge circuit+pij features.

    Returns dict with:
      n           : num detectors
      edge_index  : int64 [2, E_dir]  (undirected edges, each direction listed once)
      edge_feat   : float32 [E_dir, Fe]  features per directed edge (see FEAT_NAMES)
      node_feat   : float32 [n, Fn]   positional (coords + boundary) + aggregated pij node stats
      circ_gate   : float32 [E_dir]   exp(-circuit_weight), the plain matching gate (ablation)
      pij_gate    : float32 [E_dir]   exp(-pij_weight),     the correlated-prior gate
    """
    circ = stim.Circuit.from_file(f"{folder}/circuit_noisy.stim")
    n = circ.num_detectors
    dem_circ = circ.detector_error_model(decompose_errors=True)
    m_circ = pymatching.Matching.from_detector_error_model(dem_circ)
    dem_pij = stim.DetectorErrorModel.from_file(f"{folder}/{pij_file}")
    m_pij = pymatching.Matching.from_detector_error_model(dem_pij)

    ce, pe = _edge_map(m_circ), _edge_map(m_pij)

    # positional node features (coords normalized 0..1 + boundary flag), same recipe as src.gnn
    coords_map = circ.get_detector_coordinates()
    ndim = max((len(coords_map[i]) for i in range(n)), default=1)
    coords = np.zeros((n, ndim), dtype=np.float32)
    for i in range(n):
        c = coords_map.get(i, [])
        for j in range(ndim):
            coords[i, j] = c[j] if j < len(c) else 0.0
    lo, hi = coords.min(0), coords.max(0)
    coords = (coords - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
    boundary = np.zeros(n, dtype=np.float32)

    # aggregate per-node pij stats (how correlated/noisy this detector's neighbourhood is)
    node_pij_sum = np.zeros(n, dtype=np.float32)     # sum of incident pij probs
    node_pij_max = np.zeros(n, dtype=np.float32)     # strongest incident pij edge
    node_delta_sum = np.zeros(n, dtype=np.float32)   # sum of (pij - circuit) prob (the signal)
    node_bdry_pij = np.zeros(n, dtype=np.float32)    # boundary-edge pij prob
    node_obs_bdry = np.zeros(n, dtype=np.float32)    # connects to the logical observable boundary

    src, dst, efeat, cgate, pgate = [], [], [], [], []
    for key, (cw, cp, cf) in ce.items():
        pw, pp, pf = pe.get(key, (cw, cp, cf))       # fall back to circuit if pij misses it
        u, v = key
        if v == -1:
            boundary[u] = 1.0
            node_bdry_pij[u] = pp
            node_obs_bdry[u] = max(node_obs_bdry[u], cf)   # boundary edge flips observable
            continue
        # per-edge feature vector (symmetric; same for both directions)
        delta = pp - cp
        feat = [
            cp, pp, delta,                            # circuit prob, pij prob, difference
            _clip_logit(cp) / 10.0, _clip_logit(pp) / 10.0,   # log-odds, scaled
            float(np.log((pp + 1e-6) / (cp + 1e-6))),         # log-ratio pij/circuit
            cf,                                       # this edge flips the logical observable
        ]
        for a, b in ((u, v), (v, u)):
            src.append(a); dst.append(b); efeat.append(feat)
            cgate.append(float(np.exp(-cw))); pgate.append(float(np.exp(-pw)))
        node_pij_sum[u] += pp; node_pij_sum[v] += pp
        node_pij_max[u] = max(node_pij_max[u], pp); node_pij_max[v] = max(node_pij_max[v], pp)
        node_delta_sum[u] += delta; node_delta_sum[v] += delta

    edge_index = (np.array([src, dst], dtype=np.int64) if src
                  else np.zeros((2, 0), dtype=np.int64))
    edge_feat = (np.array(efeat, dtype=np.float32) if efeat
                 else np.zeros((0, 7), dtype=np.float32))

    # first (ndim+2) columns are pij-free positional feats; last 4 are the pij node stats
    node_feat = np.concatenate([
        coords, boundary[:, None], node_obs_bdry[:, None],
        node_pij_sum[:, None], node_pij_max[:, None],
        node_delta_sum[:, None], node_bdry_pij[:, None],
    ], axis=1).astype(np.float32)

    return {
        "n": n,
        "edge_index": edge_index,
        "edge_feat": edge_feat,
        "node_feat": node_feat,
        "circ_gate": np.array(cgate, dtype=np.float32),
        "pij_gate": np.array(pgate, dtype=np.float32),
    }


FEAT_NAMES = ["circ_p", "pij_p", "delta_p", "circ_logit/10", "pij_logit/10",
              "log_ratio", "flips_obs"]
