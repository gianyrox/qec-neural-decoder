"""Numba-compiled Union-Find decoder for the ROTATED SURFACE CODE.

WHY THE REPETITION UF DOES NOT WORK HERE
----------------------------------------
`innovations/cascade-compiled/uf_numba.py` decodes the repetition code by collapsing
*every* boundary edge onto a single virtual node `B = n`. That is fine for the 1D
repetition graph (one boundary), but it is WRONG on the 2D surface-code matching graph:

  * The rotated surface code has TWO spatially-separated logical boundaries. Collapsing
    both onto one node `B` lets a cluster touching the top boundary and a cluster touching
    the bottom boundary become the SAME erasure component (they meet at `B`). During
    peeling, the spanning tree through `B` can then route a defect from one boundary to the
    opposite boundary — a homologically NON-TRIVIAL path that flips the logical observable
    for no physical reason. MWPM would never do this. The result is a decoder whose LER is
    far worse than MWPM (or ~random), which is exactly the failure the task warns about.

THE FIX (Delfosse–Nickerson with proper boundaries)
---------------------------------------------------
Give every boundary edge its OWN private virtual boundary node. Node layout:

    real detectors : 0 .. n-1
    virtual nodes  : n .. n+nb-1   (one per boundary edge, degree 1, `touches_b = True`)

Consequences, all of which make peeling correct on the 2D lattice:

  * A virtual node is degree-1, so it can never fuse two real clusters. Two clusters that
    each reach the boundary stay SEPARATE erasure components — no spurious cross-boundary
    path can be built.
  * Cluster growth is unchanged in spirit: a cluster becomes neutral ("even") the moment it
    contains a boundary/virtual node (`touches_b`), so it stops growing once it reaches the
    boundary — correct for a code with open boundaries.
  * Peeling roots each boundary-touching component at one of its virtual nodes, so leftover
    defect parity flows OUT across that boundary edge (absorbing the observable parity of
    exactly that edge). Components that miss the boundary must have even parity and root at
    their lowest-index node, exactly like the interior repetition case.

Two more changes vs. the repetition kernel, both about being an honest near-linear decoder
whose latency can actually undercut MWPM as the graph grows:

  * FRONTIER GROWTH. Grow only the edges incident to nodes that sit in an ODD cluster
    (this is the Python reference `uf_decoder.UnionFindDecoder` behaviour), instead of
    sweeping all active edges every round. On a big sparse surface-code graph most edges are
    nowhere near a cluster; touching only the odd-cluster frontier keeps growth near-linear
    in the number of defects rather than in the number of edges.
  * DIRTY RESET. Per-shot state is cleared by walking only the nodes/edges this shot
    actually touched (tracked in `inv` / `touched_edges`), not the whole O(Ntot+E) arrays.
    The fixed per-shot cost is then ~O(defects) instead of ~O(edges), which is what lets the
    ratio r = UF/MWPM fall below 1 on the larger distances.

The algorithm is otherwise the standard DN Union-Find: synchronous cluster growth with
integer half-edge counters (an edge fills after it has been grown from both sides, i.e.
counter >= 2) until no odd cluster remains, then peeling of the erasure forest.

Uniform (unweighted) growth is used — the classic DN choice. It makes UF an APPROXIMATE
decoder (~1.5–2x the LER of exact MWPM), which is the accepted regime for a fast middle
tier.
"""
from __future__ import annotations
import time
import numpy as np
import pymatching
from numba import njit

from src.code import detector_error_model


# =====================================================================================
# JIT kernels. All state lives in preallocated flat arrays; a shot dirties a few entries
# and cleans exactly those up, so nothing is O(Ntot+E) per shot except the very first
# allocation.
# =====================================================================================

@njit(cache=False, fastmath=True)
def _find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=False, fastmath=True)
def _peel_from(root, full, edge_par, adj_ptr, adj_nbr, adj_eid,
               visited, stack, order, par_node, par_edge_par, db):
    """Peel one erasure component rooted at `root` in a single DFS. Builds a spanning tree
    over full edges, then peels leaves inward (reverse discovery order), XOR-ing an edge's
    observable parity into the running total whenever its child still carries an odd defect
    bit and pushing that bit up to the parent. Returns this component's observable flip.
    The root absorbs any leftover parity (a boundary/virtual root => absorbed at the
    boundary; an interior root => the component is even so nothing is left)."""
    sp = 0
    stack[sp] = root
    sp += 1
    visited[root] = True
    par_node[root] = -1
    par_edge_par[root] = 0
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
    obs = 0
    for i in range(onn - 1, -1, -1):
        node = order[i]
        p = par_node[node]
        if p < 0:
            continue
        if db[node] & 1:
            obs ^= par_edge_par[node]
            db[p] ^= 1
            db[node] = 0
    return obs


@njit(cache=False, fastmath=True)
def _decode_one(defects, ndef, n_real, Ntot, E,
                edge_u, edge_v, edge_par,
                adj_ptr, adj_nbr, adj_eid,
                parent, parity, touches_b, grown, full,
                nlive, front, newly_full,
                in_er, visited, stack, order, par_node, par_edge_par, db,
                inv, is_inv, touched_e, do_grow, do_peel):
    """Decode a single syndrome given its lit-detector indices. Returns (obs, n_full).

    On entry ALL persistent arrays are in their clean default state:
      parent[i]=i, parity[i]=0, touches_b[i]=(i>=n_real),
      is_inv[i]=False, in_er[i]=False, visited[i]=False, db[i]=0, grown[e]=0, full[e]=False.
    On exit they are restored to that state (dirty-reset), so the caller can reuse them.

    Growth walks a compacting FRONTIER node-list: a node stays on `front` only while it has an
    unresolved incident edge (`nlive>0`), and only nodes whose cluster is currently ODD grow.
    Dead/interior nodes drop off for good, so per-round work tracks the shrinking growth
    frontier, not the whole cluster -- the near-linear behaviour that lets the per-shot cost
    track defect count rather than edge count.
    """
    if ndef == 0:
        return 0, 0

    # ---- seed: each defect is a singleton odd cluster; the frontier is the defect set ----
    ninv = 0
    for t in range(ndef):
        d = defects[t]
        parity[d] ^= 1                 # distinct defect indices -> each toggles once
        db[d] ^= 1
        if not is_inv[d]:
            is_inv[d] = True
            inv[ninv] = d
            nlive[d] = adj_ptr[d + 1] - adj_ptr[d]
            front[ninv] = d            # frontier == involved nodes (compacted as they die)
            ninv += 1
    nfront = ninv

    # ---- cluster growth (synchronous DN, frontier node-list) ----
    # `front` holds every node that still has an unresolved incident edge (`nlive>0`). Each
    # round we compact it (dropping nodes that have gone dead), and grow the live edges of
    # the nodes whose cluster is currently ODD. Dead/interior nodes leave the list for good,
    # so the per-round work tracks the shrinking growth frontier, not the whole cluster.
    nte = 0                            # number of touched edges (grown at least once)
    max_rounds = 2 * E + 8             # hard safety net; growth terminates well before this
    for _round in range(max_rounds):
        if not do_grow:
            break
        nf = 0
        wr = 0
        any_odd = False
        for i in range(nfront):
            node = front[i]
            if nlive[node] == 0:
                continue               # permanently dead -> drop from the frontier
            front[wr] = node
            wr += 1
            r = _find(parent, node)
            if parity[r] == 0 or touches_b[r]:
                continue               # cluster currently even/neutral -> node dormant
            any_odd = True
            p0 = adj_ptr[node]
            p1 = adj_ptr[node + 1]
            for pp in range(p0, p1):
                e = adj_eid[pp]
                if grown[e] >= 2:      # already resolved (tree edge or dropped chord)
                    continue
                if grown[e] == 0:
                    touched_e[nte] = e
                    nte += 1
                grown[e] += 1
                if grown[e] >= 2:
                    newly_full[nf] = e
                    nf += 1
        nfront = wr
        if not any_odd:
            break

        # resolve fully-grown edges: keep only the ones that MERGE two clusters as erasure
        # (tree) edges; an edge whose endpoints are already one cluster is a cycle-closing
        # chord and is dropped, so the erasure stays a spanning FOREST -- smaller to peel and
        # to reset, with no change to the correction (peeling only ever used a spanning tree).
        for t in range(nf):
            e = newly_full[t]
            u = edge_u[e]
            v = edge_v[e]
            if not is_inv[u]:
                is_inv[u] = True
                inv[ninv] = u
                ninv += 1
                nlive[u] = adj_ptr[u + 1] - adj_ptr[u]
                front[nfront] = u      # a freshly-touched node joins the frontier
                nfront += 1
            if not is_inv[v]:
                is_inv[v] = True
                inv[ninv] = v
                ninv += 1
                nlive[v] = adj_ptr[v + 1] - adj_ptr[v]
                front[nfront] = v
                nfront += 1
            nlive[u] -= 1              # this edge is now resolved for both endpoints
            nlive[v] -= 1
            ru = _find(parent, u)
            rv = _find(parent, v)
            if ru != rv:
                full[e] = True             # erasure (spanning-tree) edge
                parent[rv] = ru
                parity[ru] ^= parity[rv]
                if touches_b[rv]:
                    touches_b[ru] = True

    # ---- collect the erasure (full edges) + mark erasure nodes ----
    n_full = 0
    for t in range(nte):
        e = touched_e[t]
        if full[e]:
            n_full += 1
            in_er[edge_u[e]] = True
            in_er[edge_v[e]] = True

    # ---- peel each erasure component in a SINGLE DFS ----
    # A component that touches the boundary must root at one of its virtual nodes so leftover
    # parity is absorbed across a boundary edge (correct 2D gauge). We get that root for free
    # -- and skip the repetition kernel's second re-rooting DFS -- by peeling from every
    # unvisited erasure VIRTUAL node first (each is a valid boundary root), then peeling the
    # remaining interior (boundary-free, even-parity) components from their lowest node.
    obs = 0
    if do_peel:
        for vr in range(n_real, Ntot):
            if in_er[vr] and not visited[vr]:
                obs ^= _peel_from(vr, full, edge_par, adj_ptr, adj_nbr, adj_eid,
                                  visited, stack, order, par_node, par_edge_par, db)
        for a in range(ninv):
            start = inv[a]
            if in_er[start] and not visited[start]:
                obs ^= _peel_from(start, full, edge_par, adj_ptr, adj_nbr, adj_eid,
                                  visited, stack, order, par_node, par_edge_par, db)

    # ---- dirty reset: restore only what this shot touched ----
    for a in range(ninv):
        x = inv[a]
        parent[x] = x
        parity[x] = 0
        touches_b[x] = (x >= n_real)
        is_inv[x] = False
        in_er[x] = False
        visited[x] = False
        db[x] = 0
    for t in range(nte):
        e = touched_e[t]
        grown[e] = 0
        full[e] = False

    return obs, n_full


@njit(cache=False, fastmath=True)
def _decode_batch(det, n_real, Ntot, E,
                  edge_u, edge_v, edge_par,
                  adj_ptr, adj_nbr, adj_eid, do_grow, do_peel):
    """Decode a (S, D) uint8 detector matrix. Returns preds (S,) uint8, diff (S,) int64."""
    S = det.shape[0]
    D = det.shape[1]
    preds = np.zeros(S, dtype=np.uint8)
    diff = np.zeros(S, dtype=np.int64)

    # persistent work buffers (allocated once, reused across all shots, kept clean)
    parent = np.arange(Ntot).astype(np.int64)
    parity = np.zeros(Ntot, dtype=np.uint8)
    touches_b = np.zeros(Ntot, dtype=np.bool_)
    for i in range(Ntot):
        touches_b[i] = (i >= n_real)
    grown = np.zeros(E, dtype=np.int64)
    full = np.zeros(E, dtype=np.bool_)
    nlive = np.zeros(Ntot, dtype=np.int64)
    front = np.zeros(Ntot, dtype=np.int64)
    newly_full = np.zeros(E, dtype=np.int64)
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
    touched_e = np.zeros(E, dtype=np.int64)

    for s in range(S):
        ndef = 0
        for j in range(D):
            if det[s, j]:
                defects[ndef] = j
                ndef += 1
        obs, nfull = _decode_one(
            defects, ndef, n_real, Ntot, E,
            edge_u, edge_v, edge_par,
            adj_ptr, adj_nbr, adj_eid,
            parent, parity, touches_b, grown, full,
            nlive, front, newly_full,
            in_er, visited, stack, order, par_node, par_edge_par, db,
            inv, is_inv, touched_e, do_grow, do_peel)
        preds[s] = obs
        diff[s] = nfull
    return preds, diff


# =====================================================================================
# Public decoder
# =====================================================================================

class SurfaceUnionFindDecoder:
    """Numba-compiled Delfosse–Nickerson Union-Find for the rotated surface code.

    Same public API as the repetition `NumbaUnionFindDecoder`
    (`decode_batch`, `decode_shot`, `decode_timed`, `warmup`), but with a boundary model
    and peeling gauge that are correct on the 2D matching graph.
    """

    def __init__(self, circuit):
        m = pymatching.Matching.from_detector_error_model(detector_error_model(circuit))
        self.n = int(m.num_detectors)          # real detector count
        self.n_real = self.n

        seen: dict[tuple[int, int], int] = {}  # dedup real-real edges
        eu, ev, ep = [], [], []
        vnode = self.n                         # next virtual boundary node id
        for a, b, attr in m.edges():
            par = 1 if attr["fault_ids"] else 0
            if b is None:
                # private virtual boundary node for this boundary edge
                v = vnode
                vnode += 1
                eu.append(int(a))
                ev.append(v)
                ep.append(par)
            else:
                a, b = int(a), int(b)
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen[key] = len(eu)
                eu.append(key[0])
                ev.append(key[1])
                ep.append(par)
        self.Ntot = vnode                      # n_real + number of boundary edges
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
            u = int(self.edge_u[e])
            v = int(self.edge_v[e])
            self.adj_nbr[cur[u]] = v
            self.adj_eid[cur[u]] = e
            cur[u] += 1
            self.adj_nbr[cur[v]] = u
            self.adj_eid[cur[v]] = e
            cur[v] += 1

    def decode_batch(self, detectors: np.ndarray, do_grow: bool = True,
                     do_peel: bool = True):
        """Decode a batch. Returns (preds (S,1) uint8, diff (S,) float64) — same shape
        contract as the repetition decoders. `do_grow`/`do_peel` are for latency profiling
        only (they isolate the fixed reset/seed cost from growth and peeling)."""
        det = np.ascontiguousarray(detectors, dtype=np.uint8)
        preds, diff = _decode_batch(
            det, self.n_real, self.Ntot, self.E,
            self.edge_u, self.edge_v, self.edge_par,
            self.adj_ptr, self.adj_nbr, self.adj_eid, do_grow, do_peel)
        return preds.reshape(-1, 1), diff.astype(np.float64)

    def decode_shot(self, defects: np.ndarray):
        """Decode one syndrome given lit-detector indices."""
        d = np.zeros((1, self.n), dtype=np.uint8)
        d[0, np.asarray(defects, dtype=np.int64)] = 1
        preds, diff = self.decode_batch(d)
        return int(preds[0, 0]), int(diff[0])

    def warmup(self, detectors: np.ndarray):
        """Pay the one-time JIT compile cost before timing."""
        self.decode_batch(detectors[: min(256, len(detectors))])

    def decode_timed(self, detectors: np.ndarray, warmup: int = 2):
        """Per-shot wall-clock latency (microseconds) on a warm batch, same methodology
        as src.latency.measure_compiled_latency_us."""
        for _ in range(warmup):
            self.decode_batch(detectors[: min(256, len(detectors))])
        t0 = time.perf_counter()
        preds, diff = self.decode_batch(detectors)
        dt_us = (time.perf_counter() - t0) / len(detectors) * 1e6
        return preds, diff, dt_us
