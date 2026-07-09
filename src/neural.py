"""Neural decoder + a confidence-gated hybrid, kept deliberately small and honest.

NEURAL DECODER
--------------
A syndrome is a binary vector; the label is the observable flip (binary for the
repetition code). Decoding is therefore a plain supervised classification: learn
P(logical flip | syndrome). We use a small multilayer perceptron (sklearn
`MLPClassifier`) — no GPU, no heavy framework — trained on Stim-sampled shots. This is
the simplest neural decoder; the point is not to beat the fancy GNNs on accuracy but to
put a *learned* decoder on the same accuracy-vs-latency axes as MWPM, honestly.

Key property for the trilemma: once trained, an MLP's inference is a couple of dense
matrix multiplies whose cost depends on the network size, **not** on growing a matching
graph — so its latency is roughly flat in code distance, where MWPM's grows. Whether that
flat cost is actually *below* the 1 µs budget is the empirical question this measures.

CONFIDENCE-GATED HYBRID
-----------------------
The field's current answer to "accurate but too slow": run the fast neural decoder on
every syndrome, but when it is *unsure* (predicted probability near 0.5) escalate that
shot to the slow, accurate MWPM decoder. Most syndromes are easy, so only a few percent
escalate — you keep near-neural latency with near-MWPM accuracy. We implement it in a few
lines and measure exactly what fraction escalates and what it buys (cf. arXiv:2607.05814).
"""
from __future__ import annotations
import time
import numpy as np
from sklearn.neural_network import MLPClassifier


class NeuralDecoder:
    """Small MLP mapping syndrome -> observable flip. Single-observable (repetition
    code) for now; multi-observable is a straightforward extension."""

    def __init__(self, hidden=(256, 256), seed=0, max_iter=400):
        # early_stopping holds out 10% and stops when validation stops improving —
        # trains to convergence instead of a fixed cap, and guards against overfit.
        self.clf = MLPClassifier(hidden_layer_sizes=hidden, random_state=seed,
                                 max_iter=max_iter, early_stopping=True,
                                 n_iter_no_change=20, learning_rate="adaptive")
        self.trivial = None      # if a training set has one class only

    def fit(self, detectors: np.ndarray, observables: np.ndarray):
        y = observables[:, 0]
        if len(np.unique(y)) < 2:
            self.trivial = int(y[0])
        else:
            self.clf.fit(detectors, y)
        return self

    def predict_proba1(self, detectors: np.ndarray) -> np.ndarray:
        """P(observable flip = 1) per shot."""
        if self.trivial is not None:
            return np.full(len(detectors), float(self.trivial))
        return self.clf.predict_proba(detectors)[:, 1]

    def decode_batch(self, detectors: np.ndarray) -> np.ndarray:
        return (self.predict_proba1(detectors) >= 0.5).astype(np.uint8)[:, None]

    def decode_timed(self, detectors: np.ndarray):
        t0 = time.perf_counter()
        preds = self.decode_batch(detectors)
        dt_us = (time.perf_counter() - t0) / len(detectors) * 1e6
        return preds, dt_us


class HybridDecoder:
    """Confidence-gated: neural fast-path, escalate low-confidence shots to MWPM.

    `confidence_threshold` is on |p - 0.5| * 2 (0 = coin-flip, 1 = certain). A shot is
    escalated when the neural decoder's confidence is below the threshold.
    """

    def __init__(self, neural: NeuralDecoder, mwpm, confidence_threshold=0.9):
        self.neural = neural
        self.mwpm = mwpm
        self.thr = confidence_threshold
        self.last_escalation_rate = None

    def decode_timed(self, detectors: np.ndarray):
        t0 = time.perf_counter()
        p1 = self.neural.predict_proba1(detectors)
        conf = np.abs(p1 - 0.5) * 2.0
        preds = (p1 >= 0.5).astype(np.uint8)[:, None]
        escalate = conf < self.thr
        self.last_escalation_rate = float(escalate.mean())
        if escalate.any():
            preds[escalate] = self.mwpm.decode_batch(detectors[escalate])
        dt_us = (time.perf_counter() - t0) / len(detectors) * 1e6
        return preds, dt_us
