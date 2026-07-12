"""Escalation referees — deeper than the MVP: structure-aware, on the honest latency frontier.

The MVP (`innovations/referee/`) showed a flat logistic referee (a net trained to predict "will
the fast decoder err") escalates better than the fast decoder's own confidence, on an *escalation
budget* axis. This module takes it to the axis that matters for the paper — honest LATENCY — and
asks the harder questions the MVP left open:

  1. Does a STRUCTURE-AWARE referee (a Conv3d over the (x,y,t) lattice) beat the flat logistic
     one at finding the fast decoder's errors?
  2. On the honest latency frontier — where the referee's OWN compute is now paid on every shot
     (fast cost + referee cost + escalation x MWPM cost) — does a smarter-but-heavier referee
     still win, or does its cost eat the gain?
  3. Does it hold with a STRONG fast decoder (Conv3d), not the weak MLP the MVP used?

Three gating policies, identical fast decoder and shots:
  - confidence : |p_fast - 0.5|                 (referee cost 0 — reuses the fast decoder)
  - flat       : logistic on [syndrome | p_fast] (referee cost ~ tiny)
  - struct     : a Conv3d predicting P(fast errs) (referee cost = a second small conv)

A Conv3d referee is just `Conv3dDecoder` trained on the binary label "fast decoder erred" instead
of the observable — so it reuses the exact architecture and its honest FLOP count.
"""
from __future__ import annotations
import numpy as np

from .conv3d import Conv3dDecoder
from .latency import flops_to_latency_us


class ConfidenceReferee:
    """Escalate the shots the fast decoder is least confident about. Referee cost = 0."""
    name = "confidence"

    def __init__(self, p_fast):
        self._score = -np.abs(p_fast - 0.5)      # higher = more likely to be escalated

    def scores(self):
        return self._score

    def latency_us(self):
        return 0.0


class FlatReferee:
    """Logistic on [syndrome bits | fast prob], trained to predict 'fast decoder erred'."""
    name = "flat"

    def __init__(self, seed=0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        self.clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))
        self._nfeat = None

    def _feat(self, det, p_fast):
        return np.concatenate([det.astype(np.float32), p_fast[:, None]], axis=1)

    def fit(self, det, p_fast, erred):
        X = self._feat(det, p_fast); self._nfeat = X.shape[1]
        self.clf.fit(X, erred.astype(int))
        return self

    def scores(self, det, p_fast):
        return self.clf.predict_proba(self._feat(det, p_fast))[:, 1]

    def latency_us(self):
        # one dot product over the features (2*MACs); negligible but counted honestly
        return flops_to_latency_us(2 * self._nfeat)


class StructReferee:
    """A Conv3d over the (x,y,t) lattice predicting P(fast decoder erred). Reuses Conv3dDecoder:
    train it on the binary 'erred' label instead of the observable."""
    name = "struct"

    def __init__(self, circuit, channels=(4, 8), head=32, seed=0):
        self.net = Conv3dDecoder(circuit, channels=channels, head=head, seed=seed)

    def fit(self, det, erred, epochs=20):
        self.net.fit(det, erred.astype(np.uint8)[:, None], epochs=epochs)
        return self

    def scores(self, det):
        return self.net.predict_proba1(det)

    def latency_us(self):
        return flops_to_latency_us(self.net.flops())
