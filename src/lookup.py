"""The lookup-table decoder: the fastest possible, and the honest counterexample.

Build a dictionary from every syndrome SEEN IN TRAINING to the most-likely observable
flip for that syndrome. Decoding is then an O(1) hash lookup — no matching, no matrix
multiply. It is the fastest decoder there is, and it anchors the "fast" corner of the
accuracy-vs-latency frontier.

Its honest limit is memory and coverage: the number of distinct syndromes grows
exponentially with the number of detectors, so the table (a) explodes in size and (b)
misses syndromes never seen in training (we fall back to "no flip" on a miss). That is
exactly why lookup decoding does not scale — and showing that tradeoff on the same chart
as MWPM and the neural decoder is the point. Fast, but only for small codes.
"""
from __future__ import annotations
import time
import numpy as np


class LookupDecoder:
    def __init__(self):
        self.table = {}
        self.default = 0

    @staticmethod
    def _key(row: np.ndarray) -> bytes:
        return np.packbits(row).tobytes()

    def fit(self, detectors: np.ndarray, observables: np.ndarray):
        # majority observable per syndrome
        from collections import defaultdict
        acc = defaultdict(lambda: [0, 0])
        for d, o in zip(detectors, observables[:, 0]):
            acc[self._key(d)][int(o)] += 1
        self.table = {k: (1 if v[1] > v[0] else 0) for k, v in acc.items()}
        self.default = int(round(observables[:, 0].mean()))   # global prior on a miss
        return self

    def decode_batch(self, detectors: np.ndarray) -> np.ndarray:
        out = np.empty((len(detectors), 1), dtype=np.uint8)
        for i, d in enumerate(detectors):
            out[i, 0] = self.table.get(self._key(d), self.default)
        return out

    def decode_timed(self, detectors: np.ndarray):
        t0 = time.perf_counter()
        preds = self.decode_batch(detectors)
        dt_us = (time.perf_counter() - t0) / len(detectors) * 1e6
        return preds, dt_us

    def table_size(self) -> int:
        return len(self.table)
