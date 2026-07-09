"""The classical baseline decoder: Minimum-Weight Perfect Matching (MWPM).

MWPM is the standard decoder the whole field measures against (Google, Riverlane, every
surface-code paper). The idea: the detector error model is a graph whose edges are
error mechanisms, each with a weight = -log(probability). A syndrome lights up a set of
detector nodes; MWPM finds the minimum-total-weight set of edges that pairs them up —
i.e. the most likely combination of errors that would produce exactly this syndrome —
and reads off which logical observables that flips. PyMatching (Blossom + local search)
solves it exactly and fast.

MWPM is accurate and, on the repetition/surface code, quite fast — which is exactly why
it is the honest bar a neural decoder must clear on BOTH axes: a neural decoder is only
interesting if it is at least as accurate AND competitive (or faster) in latency. That
comparison is the whole point of this project.
"""
from __future__ import annotations
import time
import numpy as np
import pymatching
import stim

from .code import detector_error_model


class MWPMDecoder:
    """Wrap PyMatching's Matching for a given Stim circuit."""

    def __init__(self, circuit: stim.Circuit):
        dem = detector_error_model(circuit)
        self.matching = pymatching.Matching.from_detector_error_model(dem)

    def decode_batch(self, detectors: np.ndarray) -> np.ndarray:
        """Predict observable flips for a batch of syndromes -> (shots, num_obs)."""
        return self.matching.decode_batch(detectors).astype(np.uint8)

    def decode_timed(self, detectors: np.ndarray):
        """Same as decode_batch but also return mean per-shot latency in microseconds."""
        t0 = time.perf_counter()
        preds = self.decode_batch(detectors)
        dt_us = (time.perf_counter() - t0) / len(detectors) * 1e6
        return preds, dt_us


def logical_error_rate(predictions: np.ndarray, observables: np.ndarray) -> float:
    """Fraction of shots where the predicted observable flips disagree with the truth.
    A shot is a logical error iff ANY observable is mispredicted."""
    wrong = (predictions != observables).any(axis=1)
    return float(wrong.mean())
