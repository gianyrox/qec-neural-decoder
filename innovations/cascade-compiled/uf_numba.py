"""Numba-compiled Union-Find decoder for the repetition code.

This is a compiled port of `innovations/cascade/uf_decoder.py::UnionFindDecoder`
(Delfosse-Nickerson cluster growth + peeling). The Python version is correct but
pure-Python-slow (~65 us/shot) because of per-shot dict/set churn; here the same
algorithm is expressed over flat numpy arrays and JIT-compiled with numba so the
whole per-shot decode runs in machine code.

IDENTICAL-DECISION GOAL
-----------------------
The kernel reproduces the Python decoder's algorithm exactly:

  * union-find over nodes with per-root parity + touches-boundary flags,
  * synchronous cluster growth: every round, each non-full edge accumulates +1 per
    odd-cluster endpoint; an edge that has been grown from both sides (counter >= 2)
    becomes "full" and unions its endpoints; repeat until no odd clusters remain,
  * peeling: for each erasure component, build a spanning tree (root = boundary if the
    component touches it), then peel leaves inward, XOR-ing the observable parity of a
    tree edge whenever the child still carries an odd defect bit.

Cluster growth uses integer counters, so the final erasure (set of full edges) is
independent of iteration order -- it matches the Python version bit-for-bit. Peeling of
an acyclic component yields the unique defect-satisfying correction regardless of root or
traversal order, so it matches too. The only shots where a decision *could* differ are
those whose erasure contains a homologically non-trivial cycle (different spanning trees
give corrections differing by that cycle); those are rare and measured explicitly in
`frontier_compiled.py` (agreement reported there).

The public class mirrors `UnionFindDecoder`: `decode_shot`, `decode_batch`,
`decode_timed`, plus a `warmup()` to pay the one-time JIT cost before timing.
"""
from __future__ import annotations
import time
import numpy as np
import pymatching
from numba import njit

from src.code import detector_error_model


# --------------------------------------------------------------------------------------
# JIT kernels. All state is passed in as preallocated flat arrays; nothing is allocated
# per shot inside the hot path.
# --------------------------------------------------------------------------------------

@njit(cache=False, fastmath=True)
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=False, fastmath=True)
def _decode_one(defects, ndef, B, Ntot, E,
                edge_u, edge_v, edge_par,
                adj_ptr, adj_nbr, adj_eid,
                parent, parity, touches_b, grown, full,
                odd_node, newly_full, full_list,
                in_er, visited, stack, order, par_node, par_edge_par, db,
                inv, is_inv, act):
    """Decode a single syndrome given its defect node indices. Returns (obs, n_full).

    Algorithmically identical to `uf_decoder.UnionFindDecoder.decode_shot`; the speedups
    are pure bookkeeping (they touch neither the grown-counter semantics nor the peeling
    traversal, so the decisions are unchanged):
      * only the nodes that are a defect or a full-edge endpoint ("involved") are swept for
        oddness each round -- untouched singletons are even by construction;
      * only edges not yet full ("active") are grown each round -- filled edges are removed;
      * peeling roots the first DFS at the component's lowest-index node (== the old
        two-pass root when the component misses the boundary) and only re-roots at the
        boundary node when the component actually touches it.
    """
    if ndef == 0:
        return 0, 0

    # ---- reset per-shot state (O(Ntot+E), once) ----
    for i in range(Ntot):
        parent[i] = i
        parity[i] = 0
        touches_b[i] = (i == B)
        odd_node[i] = False
        is_inv[i] = False
        in_er[i] = False
        visited[i] = False
        db[i] = 0
    for e in range(E):
        grown[e] = 0
        full[e] = False
        act[e] = e
    nact = E

    ninv = 0
    for t in range(ndef):
        d = defects[t]
        parity[d] ^= 1            # distinct defect indices -> each toggles once
        db[d] = 1
        if not is_inv[d]:
            is_inv[d] = True
            inv[ninv] = d
            ninv += 1

    # ---- cluster growth ----
    # A round grows >=1 active edge while any cluster is odd, and every edge fills after 2
    # increments, so growth terminates in <= 2*E rounds on a boundary-connected graph. The
    # cap is a hard safety net only; it is never the reason we stop.
    max_rounds = 2 * E + 8
    for _round in range(max_rounds):
        any_odd = False
        for a in range(ninv):
            x = inv[a]
            r = _find(parent, x)
            o = (parity[r] == 1) and (not touches_b[r])
            odd_node[x] = o
            if o:
                any_odd = True
        if not any_odd:
            break

        nf = 0
        for ai in range(nact):
            e = act[ai]
            inc = 0
            if odd_node[edge_u[e]]:
                inc += 1
            if odd_node[edge_v[e]]:
                inc += 1
            if inc > 0:
                grown[e] += inc
                if grown[e] >= 2:
                    newly_full[nf] = e
                    nf += 1

        for t in range(nf):
            e = newly_full[t]
            if full[e]:
                continue
            full[e] = True
            u = edge_u[e]
            v = edge_v[e]
            if not is_inv[u]:
                is_inv[u] = True
                inv[ninv] = u
                ninv += 1
            if not is_inv[v]:
                is_inv[v] = True
                inv[ninv] = v
                ninv += 1
            ru = _find(parent, u)
            rv = _find(parent, v)
            if ru != rv:
                parent[rv] = ru
                parity[ru] ^= parity[rv]
                if touches_b[rv]:
                    touches_b[ru] = True

        if nf > 0:                # compact active-edge list: drop the filled edges
            w = 0
            for ai in range(nact):
                e = act[ai]
                if not full[e]:
                    act[w] = e
                    w += 1
            nact = w

    # ---- collect the erasure (full edges) ----
    n_full = 0
    for e in range(E):
        if full[e]:
            full_list[n_full] = e
            n_full += 1
            in_er[edge_u[e]] = True
            in_er[edge_v[e]] = True

    if n_full == 0:
        return 0, 0

    # ---- peel each erasure component (single DFS; re-root only if it touches boundary) ----
    obs = 0
    for start in range(Ntot):
        if not in_er[start] or visited[start]:
            continue

        sp = 0
        stack[sp] = start
        sp += 1
        visited[start] = True
        par_node[start] = -1
        par_edge_par[start] = 0
        onn = 0
        comp_has_B = False
        while sp > 0:
            sp -= 1
            x = stack[sp]
            order[onn] = x
            onn += 1
            if x == B:
                comp_has_B = True
            p0 = adj_ptr[x]
            p1 = adj_ptr[x + 1]
            for pp in range(p0, p1):
                eid = adj_eid[pp]
                if not full[eid]:
                    continue
                nbr = adj_nbr[pp]
                if not visited[nbr]:
                    visited[nbr] = True
                    par_node[nbr] = x
                    par_edge_par[nbr] = edge_par[eid]
                    stack[sp] = nbr
                    sp += 1

        # boundary-touching components must root at B (matches the Python peeler); rebuild
        # the spanning tree from B. Boundary-free components already root at their lowest-
        # index node (== `start`), which is what the Python peeler uses too.
        if comp_has_B and start != B:
            for i in range(onn):
                visited[order[i]] = False
            sp = 0
            stack[sp] = B
            sp += 1
            visited[B] = True
            par_node[B] = -1
            par_edge_par[B] = 0
            onn = 0
            while sp > 0:
                sp -= 1
                x = stack[sp]
                order[onn] = x
                onn += 1
                p0 = adj_ptr[x]
                p1 = adj_ptr[x + 1]
                for pp in range(p0, p1):
                    eid = adj_eid[pp]
                    if not full[eid]:
                        continue
                    nbr = adj_nbr[pp]
                    if not visited[nbr]:
                        visited[nbr] = True
                        par_node[nbr] = x
                        par_edge_par[nbr] = edge_par[eid]
                        stack[sp] = nbr
                        sp += 1

        # peel leaves inward (reverse discovery order)
        for i in range(onn - 1, -1, -1):
            node = order[i]
            p = par_node[node]
            if p < 0:
                continue
            if db[node] & 1:
                obs ^= par_edge_par[node]
                db[p] ^= 1
                db[node] = 0

    return obs, n_full


@njit(cache=False, fastmath=True)
def _decode_batch(det, B, Ntot, E,
                  edge_u, edge_v, edge_par,
                  adj_ptr, adj_nbr, adj_eid):
    """Decode a (S, D) uint8 detector matrix. Returns preds (S,) uint8, diff (S,) int64."""
    S = det.shape[0]
    D = det.shape[1]
    preds = np.zeros(S, dtype=np.uint8)
    diff = np.zeros(S, dtype=np.int64)

    # preallocated work buffers (reused across all shots)
    parent = np.zeros(Ntot, dtype=np.int64)
    parity = np.zeros(Ntot, dtype=np.uint8)
    touches_b = np.zeros(Ntot, dtype=np.bool_)
    grown = np.zeros(E, dtype=np.int64)
    full = np.zeros(E, dtype=np.bool_)
    odd_node = np.zeros(Ntot, dtype=np.bool_)
    newly_full = np.zeros(E, dtype=np.int64)
    full_list = np.zeros(E, dtype=np.int64)
    in_er = np.zeros(Ntot, dtype=np.bool_)
    visited = np.zeros(Ntot, dtype=np.bool_)
    stack = np.zeros(Ntot, dtype=np.int64)
    order = np.zeros(Ntot, dtype=np.int64)
    par_node = np.zeros(Ntot, dtype=np.int64)
    par_edge_par = np.zeros(Ntot, dtype=np.uint8)
    db = np.zeros(Ntot, dtype=np.int64)
    defects = np.zeros(D, dtype=np.int64)
    inv = np.zeros(Ntot, dtype=np.int64)
    is_inv = np.zeros(Ntot, dtype=np.bool_)
    act = np.zeros(E, dtype=np.int64)

    for s in range(S):
        ndef = 0
        for j in range(D):
            if det[s, j]:
                defects[ndef] = j
                ndef += 1
        obs, nfull = _decode_one(
            defects, ndef, B, Ntot, E,
            edge_u, edge_v, edge_par,
            adj_ptr, adj_nbr, adj_eid,
            parent, parity, touches_b, grown, full,
            odd_node, newly_full, full_list,
            in_er, visited, stack, order, par_node, par_edge_par, db,
            inv, is_inv, act)
        preds[s] = obs
        diff[s] = nfull
    return preds, diff


# --------------------------------------------------------------------------------------
# Public decoder
# --------------------------------------------------------------------------------------

class NumbaUnionFindDecoder:
    """Numba-compiled Delfosse-Nickerson Union-Find decoder.

    Same graph construction and same algorithm as
    `innovations.cascade.uf_decoder.UnionFindDecoder`, JIT-compiled over flat arrays.
    """

    def __init__(self, circuit):
        m = pymatching.Matching.from_detector_error_model(detector_error_model(circuit))
        self.n = int(m.num_detectors)
        self.B = self.n                       # boundary node index
        self.Ntot = self.n + 1

        # canonical undirected edge list with observable parity
        seen: dict[tuple[int, int], int] = {}
        eu, ev, ep = [], [], []
        for a, b, attr in m.edges():
            if b is None:
                b = self.B
            a, b = int(a), int(b)
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            seen[key] = len(eu)
            eu.append(key[0])
            ev.append(key[1])
            ep.append(1 if attr["fault_ids"] else 0)
        self.E = len(eu)
        self.edge_u = np.asarray(eu, dtype=np.int64)
        self.edge_v = np.asarray(ev, dtype=np.int64)
        self.edge_par = np.asarray(ep, dtype=np.uint8)

        # CSR adjacency: for each node, its incident (neighbour, edge_id) pairs
        deg = np.zeros(self.Ntot + 1, dtype=np.int64)
        for e in range(self.E):
            deg[self.edge_u[e] + 1] += 1
            deg[self.edge_v[e] + 1] += 1
        self.adj_ptr = np.cumsum(deg).astype(np.int64)
        total = int(self.adj_ptr[-1])
        self.adj_nbr = np.zeros(total, dtype=np.int64)
        self.adj_eid = np.zeros(total, dtype=np.int64)
        cur = self.adj_ptr[:-1].copy()
        for e in range(self.E):
            u = int(self.edge_u[e]); v = int(self.edge_v[e])
            self.adj_nbr[cur[u]] = v; self.adj_eid[cur[u]] = e; cur[u] += 1
            self.adj_nbr[cur[v]] = u; self.adj_eid[cur[v]] = e; cur[v] += 1

    # -- decode -----------------------------------------------------------------
    def decode_batch(self, detectors: np.ndarray):
        """Decode a batch. Returns (preds (S,1) uint8, diff (S,) float64) to match the
        Python UnionFindDecoder interface."""
        det = np.ascontiguousarray(detectors, dtype=np.uint8)
        preds, diff = _decode_batch(
            det, self.B, self.Ntot, self.E,
            self.edge_u, self.edge_v, self.edge_par,
            self.adj_ptr, self.adj_nbr, self.adj_eid)
        return preds.reshape(-1, 1), diff.astype(np.float64)

    def decode_shot(self, defects: np.ndarray):
        """Decode one syndrome given lit-detector indices (parity with Python API)."""
        d = np.zeros((1, self.n), dtype=np.uint8)
        d[0, np.asarray(defects, dtype=np.int64)] = 1
        preds, diff = self.decode_batch(d)
        return int(preds[0, 0]), int(diff[0])

    def warmup(self, detectors: np.ndarray):
        """Pay the one-time JIT compile cost (and prime any per-shape specialisation)."""
        self.decode_batch(detectors[: min(256, len(detectors))])

    def decode_timed(self, detectors: np.ndarray, warmup: int = 2):
        """Per-shot wall-clock latency (microseconds) on a warm batch, same methodology
        as src.latency.measure_compiled_latency_us / the Python UF's decode_timed."""
        for _ in range(warmup):
            self.decode_batch(detectors[: min(256, len(detectors))])
        t0 = time.perf_counter()
        preds, diff = self.decode_batch(detectors)
        dt_us = (time.perf_counter() - t0) / len(detectors) * 1e6
        return preds, diff, dt_us
