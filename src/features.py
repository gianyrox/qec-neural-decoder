"""Structured features: give the decoder the code's space-time locality instead of a
flat bit vector.

A repetition-code syndrome is not an unordered 24-bit blob — it lives on a
(time × space) grid (Stim's detector coordinates), and a single error creates a pair of
adjacent lit detectors (a "defect", in space or in time). MWPM wins because it works on
that graph; a plain MLP has to rediscover the adjacency from scratch, which is why it
degrades with distance. We hand the network the locality directly:

  raw          : the syndrome bits themselves
  time_xor     : XOR of temporally-adjacent detectors (a defect BETWEEN two rounds)
  space_xor    : XOR of spatially-adjacent detectors (a defect BETWEEN two checks)

These XOR features light up exactly where the matching graph has an edge — the same
signal MWPM uses — so a small MLP on top can learn near-optimal decoding without growing
(the feature transform is O(detectors), and the net stays tiny, so latency stays ~flat).
This is the dependency-light stand-in for a 1D-CNN: same locality prior, no new framework.
"""
from __future__ import annotations
import numpy as np
import stim


def grid_layout(circuit: stim.Circuit):
    """Map each detector to a (time_index, space_index) grid cell from its coordinates.
    Returns (T, S, idx_grid) where idx_grid[t, s] = detector index (or -1 if absent).

    Dimension-agnostic: Stim puts the round/time on the LAST coordinate axis for both the
    repetition code (space, time) and the surface code (x, y, time). We take the last axis
    as time and flatten every remaining spatial axis into one space index — so the same
    (time × space) grid + 2-D CNN works on both codes. For the surface code this flattens
    the true 2-D (x, y) adjacency into a 1-D ordering (an honest approximation: it keeps
    per-position weights and the time structure, but a conv sees flattened-space neighbours
    rather than the real 2-D lattice; a Conv3d over (x, y, t) is the exact version)."""
    coords = circuit.get_detector_coordinates()
    n = circuit.num_detectors
    ts = sorted({coords[i][-1] for i in range(n)})               # last axis = time
    spatial = sorted({tuple(coords[i][:-1]) for i in range(n)})  # all leading axes = space
    t_of = {v: j for j, v in enumerate(ts)}
    s_of = {v: j for j, v in enumerate(spatial)}
    idx = -np.ones((len(ts), len(spatial)), dtype=int)
    for i in range(n):
        c = coords[i]
        idx[t_of[c[-1]], s_of[tuple(c[:-1])]] = i
    return len(ts), len(spatial), idx


class StructuredFeatures:
    """Turn a batch of raw syndromes into [raw | time_xor | space_xor]."""

    def __init__(self, circuit: stim.Circuit):
        self.T, self.S, self.idx = grid_layout(circuit)

    def transform(self, detectors: np.ndarray) -> np.ndarray:
        n = len(detectors)
        # reshape to grid (missing cells -> 0)
        g = np.zeros((n, self.T, self.S), dtype=np.uint8)
        valid = self.idx >= 0
        g[:, valid] = detectors[:, self.idx[valid]]
        time_xor = (g[:, 1:, :] ^ g[:, :-1, :]).reshape(n, -1)      # (n, (T-1)*S)
        space_xor = (g[:, :, 1:] ^ g[:, :, :-1]).reshape(n, -1)     # (n, T*(S-1))
        return np.concatenate([detectors, time_xor, space_xor], axis=1).astype(np.uint8)
