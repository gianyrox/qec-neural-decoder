"""Sample training/eval data from a QEC memory experiment.

Each shot gives:
  - `detectors`   : a length-D binary vector, the SYNDROME (which parity checks fired
                    across all rounds). This is the decoder's INPUT.
  - `observables` : a length-L binary vector, whether the logical bit actually flipped.
                    This is the LABEL the decoder must predict (so a correction can be
                    applied). A decode is "wrong" iff the predicted observable flips
                    disagree with the true ones.

Stim samples these directly from the detector error model, fast and exact — no manual
Pauli-frame bookkeeping. This is the single source of data for both the MWPM baseline
and the neural decoder, so they are compared on identical shots.
"""
from __future__ import annotations
import numpy as np
import stim


def sample(circuit: stim.Circuit, shots: int, seed: int | None = None):
    """Return (detectors, observables) as uint8 arrays of shape
    (shots, num_detectors) and (shots, num_observables)."""
    sampler = circuit.compile_detector_sampler(seed=seed)
    det, obs = sampler.sample(shots, separate_observables=True)
    return det.astype(np.uint8), obs.astype(np.uint8)
