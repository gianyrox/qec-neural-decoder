"""Cheap middle-tier decoder for the repetition code: greedy defect-pairing on the
space-time matching graph.

WHY A MIDDLE TIER
-----------------
The standard fast-net -> MWPM hybrid escalates every syndrome the neural net is unsure
about straight to full minimum-weight perfect matching (Blossom). But many of those
"medium-hard" syndromes don't need the global optimality of Blossom -- a near-linear,
locally-greedy matcher pairs the defects correctly. Only the genuinely hard, ambiguous
syndromes need MWPM. This module is that near-linear middle tier.

WHAT IT DOES
------------
The repetition-code memory decode graph is a (d-1) x (rounds+1) space-time grid of
detector nodes plus a boundary. An error flips two adjacent detectors (an edge) or one
detector + the boundary. A syndrome lights up a set of nodes ("defects"); a valid
correction pairs the defects up along graph edges (each defect to another defect or to
the boundary). The logical observable is flipped by the parity of right-boundary
crossings in that pairing.

MWPM finds the globally minimum-weight such pairing (Blossom, super-linear). We instead
do GREEDY nearest-defect pairing: precompute all-pairs shortest paths on the fixed graph
once, then per shot sort the candidate pairings by weight and accept them greedily. This
is O(k^2 log k) in the number of defects k (and a genuine Union-Find / peeling decoder
would be O(k alpha(k)) near-linear) -- algorithmically cheaper than Blossom, at the cost
of occasionally disagreeing with the optimal matching on ambiguous syndromes. That
disagreement is exactly the escalation signal for the third tier.

This is an APPROXIMATE middle tier: greedy matching, not optimal matching. Its standalone
LER is validated against MWPM in cascade_mvp.py.
"""
from __future__ import annotations
import heapq
import time
import numpy as np
import pymatching

from src.code import detector_error_model


class GreedyMatchingDecoder:
    """Greedy defect-pairing decoder built from a Stim circuit's matching graph."""

    def __init__(self, circuit):
        m = pymatching.Matching.from_detector_error_model(detector_error_model(circuit))
        self.n = int(m.num_detectors)
        self.B = self.n                      # virtual boundary node index
        N = self.n + 1
        # weighted adjacency with per-edge observable parity
        adj = [[] for _ in range(N)]
        for a, b, attr in m.edges():
            w = float(attr["weight"])
            par = 1 if attr["fault_ids"] else 0
            if b is None:
                b = self.B
            a = int(a); b = int(b)
            adj[a].append((b, w, par))
            adj[b].append((a, w, par))
        self.adj = adj
        # all-pairs shortest path distance + observable parity of that path
        self.dist = np.full((N, N), np.inf)
        self.par = np.zeros((N, N), dtype=np.uint8)
        for s in range(N):
            d, p = self._dijkstra(s)
            self.dist[s] = d
            self.par[s] = p

    def _dijkstra(self, src: int):
        N = self.n + 1
        dist = np.full(N, np.inf)
        par = np.zeros(N, dtype=np.uint8)
        dist[src] = 0.0
        pq = [(0.0, 0, src)]           # (weight, path_parity, node)
        seen = np.zeros(N, dtype=bool)
        while pq:
            d, pr, u = heapq.heappop(pq)
            if seen[u]:
                continue
            seen[u] = True
            par[u] = pr
            for v, w, ep in self.adj[u]:
                if not seen[v] and d + w < dist[v]:
                    dist[v] = d + w
                    heapq.heappush(pq, (d + w, pr ^ ep, v))
        return dist, par

    def decode_shot(self, defects: np.ndarray):
        """Decode one syndrome. `defects` = indices of lit detectors.
        Returns (obs_pred, difficulty) where difficulty = total matched weight."""
        k = len(defects)
        if k == 0:
            return 0, 0.0
        B = self.B
        # candidate edges: every defect-defect pair + every defect-boundary link
        cand = []                                  # (weight, i, j)  j == -1 means boundary
        for a in range(k):
            i = int(defects[a])
            cand.append((self.dist[i, B], a, -1))
            di = self.dist[i]
            for b in range(a + 1, k):
                j = int(defects[b])
                cand.append((di[j], a, b))
        cand.sort(key=lambda e: e[0])
        matched = np.zeros(k, dtype=bool)
        obs = 0
        total_w = 0.0
        nleft = k
        for w, a, b in cand:
            if nleft == 0:
                break
            if matched[a]:
                continue
            if b == -1:                            # pair a to boundary
                matched[a] = True
                nleft -= 1
                obs ^= int(self.par[int(defects[a]), B])
                total_w += w
            elif not matched[b]:                   # pair a to b
                matched[a] = matched[b] = True
                nleft -= 2
                obs ^= int(self.par[int(defects[a]), int(defects[b])])
                total_w += w
        return obs, total_w

    def decode_batch(self, detectors: np.ndarray):
        """Decode a batch. Returns (preds (S,1) uint8, difficulty (S,) float)."""
        S = len(detectors)
        preds = np.zeros((S, 1), dtype=np.uint8)
        diff = np.zeros(S, dtype=np.float64)
        for s in range(S):
            defects = np.flatnonzero(detectors[s])
            o, w = self.decode_shot(defects)
            preds[s, 0] = o
            diff[s] = w
        return preds, diff

    def decode_timed(self, detectors: np.ndarray, warmup: int = 1):
        """Per-shot wall-clock latency (microseconds), measured on a warm batch."""
        for _ in range(warmup):
            self.decode_batch(detectors[: min(256, len(detectors))])
        t0 = time.perf_counter()
        preds, diff = self.decode_batch(detectors)
        dt_us = (time.perf_counter() - t0) / len(detectors) * 1e6
        return preds, diff, dt_us


class UnionFindDecoder:
    """Delfosse-Nickerson Union-Find decoder on the repetition-code matching graph.

    Near-linear O(k alpha(k)) in the number of defects k. Grows a cluster around each
    unpaired defect until every cluster has even parity (or touches the boundary), then
    peels the resulting erasure to a correction and reads the logical observable off it.
    Its accuracy sits close to MWPM (much closer than naive greedy pairing) because it
    respects cluster growth, so it is the honest "cheap-but-nearly-exact" middle tier.

    Difficulty signal for escalation: the size of the final erasure (number of grown
    edges). Small erasures are the easy, unambiguous syndromes UF gets right; large
    erasures are where UF is most likely to diverge from optimal matching, so they are
    the shots worth escalating to MWPM.
    """

    def __init__(self, circuit):
        m = pymatching.Matching.from_detector_error_model(detector_error_model(circuit))
        self.n = int(m.num_detectors)
        self.B = self.n                          # boundary node
        N = self.n + 1
        self.edge_par: dict[tuple[int, int], int] = {}
        self.node_edges: list[list[tuple[int, tuple[int, int]]]] = [[] for _ in range(N)]
        for a, b, attr in m.edges():
            if b is None:
                b = self.B
            a, b = int(a), int(b)
            key = (a, b) if a < b else (b, a)
            self.edge_par[key] = 1 if attr["fault_ids"] else 0
            self.node_edges[a].append((b, key))
            self.node_edges[b].append((a, key))

    def decode_shot(self, defects: np.ndarray):
        """Decode one syndrome. Returns (obs_pred, difficulty) where difficulty is the
        number of edges in the final erasure (0 for a trivial syndrome)."""
        if len(defects) == 0:
            return 0, 0
        B = self.B
        # ---- union-find state over the nodes actually involved ----
        parent: dict[int, int] = {}
        parity: dict[int, int] = {}
        touches_b: dict[int, bool] = {}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def ensure(x):
            if x not in parent:
                parent[x] = x
                parity[x] = 0
                touches_b[x] = (x == B)

        for d in defects:
            d = int(d)
            ensure(d)
            parity[d] ^= 1

        def is_odd(root):
            return parity[root] == 1 and not touches_b[root]

        odd_roots = {find(int(d)) for d in defects}
        odd_roots = {r for r in odd_roots if is_odd(r)}

        grown: dict[tuple[int, int], int] = {}
        full: set[tuple[int, int]] = set()

        def union(u, v):
            ru, rv = find(u), find(v)
            if ru == rv:
                return
            # union by nothing fancy; merge rv into ru
            parent[rv] = ru
            parity[ru] ^= parity[rv]
            touches_b[ru] = touches_b[ru] or touches_b[rv]

        # ---- grow odd clusters until none remain ----
        while odd_roots:
            # collect nodes of each odd cluster lazily: grow every incident non-full edge
            # of every node whose root is odd
            newly_full = []
            # gather the set of nodes belonging to any odd cluster
            odd_set = set()
            for x in list(parent.keys()):
                r = find(x)
                if r in odd_roots:
                    odd_set.add(x)
            for node in odd_set:
                for nbr, key in self.node_edges[node]:
                    if key in full:
                        continue
                    grown[key] = grown.get(key, 0) + 1
                    if grown[key] >= 2:
                        newly_full.append(key)
            for key in newly_full:
                if key in full:
                    continue
                full.add(key)
                u, v = key
                ensure(u); ensure(v)
                union(u, v)
            odd_roots = {find(x) for x in parent}
            odd_roots = {r for r in odd_roots if is_odd(r)}

        # ---- peel the erasure (full edges) to a correction ----
        er_adj: dict[int, list[tuple[int, tuple[int, int]]]] = {}
        for key in full:
            u, v = key
            er_adj.setdefault(u, []).append((v, key))
            er_adj.setdefault(v, []).append((u, key))
        defect_bit = {}
        for d in defects:
            defect_bit[int(d)] = defect_bit.get(int(d), 0) ^ 1

        visited = set()
        obs = 0
        # BFS spanning forest, rooting at boundary when present in a component
        for start in list(er_adj.keys()):
            if start in visited:
                continue
            # find a root: prefer boundary node in this component
            comp = []
            stack = [start]
            seen_local = {start}
            while stack:
                x = stack.pop()
                comp.append(x)
                for nbr, key in er_adj[x]:
                    if nbr not in seen_local:
                        seen_local.add(nbr)
                        stack.append(nbr)
            root = B if B in seen_local else start
            # BFS from root building parent pointers over a spanning tree
            order = []
            par_node = {root: None}
            par_edge = {root: None}
            q = [root]
            seen2 = {root}
            while q:
                x = q.pop()
                order.append(x)
                for nbr, key in er_adj[x]:
                    if nbr not in seen2:
                        seen2.add(nbr)
                        par_node[nbr] = x
                        par_edge[nbr] = key
                        q.append(nbr)
            visited |= seen2
            # peel leaves inward: reverse BFS order
            db = {node: defect_bit.get(node, 0) for node in order}
            for node in reversed(order):
                e = par_edge[node]
                if e is None:
                    continue
                if db.get(node, 0):
                    obs ^= self.edge_par[e]
                    p = par_node[node]
                    db[p] = db.get(p, 0) ^ 1
                    db[node] = 0
        return obs, len(full)

    def decode_batch(self, detectors: np.ndarray):
        S = len(detectors)
        preds = np.zeros((S, 1), dtype=np.uint8)
        diff = np.zeros(S, dtype=np.float64)
        for s in range(S):
            defects = np.flatnonzero(detectors[s])
            o, w = self.decode_shot(defects)
            preds[s, 0] = o
            diff[s] = w
        return preds, diff

    def decode_timed(self, detectors: np.ndarray, warmup: int = 1):
        for _ in range(warmup):
            self.decode_batch(detectors[: min(256, len(detectors))])
        t0 = time.perf_counter()
        preds, diff = self.decode_batch(detectors)
        dt_us = (time.perf_counter() - t0) / len(detectors) * 1e6
        return preds, diff, dt_us
