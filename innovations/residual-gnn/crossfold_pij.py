"""Leakage-free MWPM(pij) baseline, exactly as Google applies it.

Google's `pij_from_even_for_odd.dem` is estimated from EVEN-index shots and meant to decode
ODD-index shots (and vice versa) — a clean cross-fold so the reweighting never sees the shot it
decodes. The main harness (run.py) applies a single pij DEM to all test shots for simplicity,
which leaks mildly into the ~half of test shots whose original index matches the DEM's estimation
fold. This script computes the honest cross-fold number: decode each shot with the pij DEM
estimated from the *other* parity, then score on the same held-out test split.

Run:  python innovations/residual-gnn/crossfold_pij.py
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pymatching
import stim

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from src.hardware import load_experiment                              # noqa: E402
from src.stats import ler_ci, bootstrap_diff                         # noqa: E402

DATA = os.environ.get("QEC_DATA", "/tmp/google_qec")
EXPS = [
    "surface_code_bX_d5_r05_center_5_5", "surface_code_bZ_d5_r05_center_5_5",
    "surface_code_bX_d5_r09_center_5_5", "surface_code_bZ_d5_r09_center_5_5",
]


def crossfold(tag, seed=1):
    folder = os.path.join(DATA, tag)
    circ, det, obs = load_experiment(folder)
    n = len(det)
    idx = np.arange(n)
    te = np.random.default_rng(seed).permutation(n)[: n // 2]

    m_circ = pymatching.Matching.from_detector_error_model(
        circ.detector_error_model(decompose_errors=True))
    # cross-fold pij: EVEN original index -> use odd_for_even; ODD index -> even_for_odd
    m_eo = pymatching.Matching.from_detector_error_model(
        stim.DetectorErrorModel.from_file(folder + "/pij_from_even_for_odd.dem"))
    m_oe = pymatching.Matching.from_detector_error_model(
        stim.DetectorErrorModel.from_file(folder + "/pij_from_odd_for_even.dem"))

    p_circ = m_circ.decode_batch(det[te])
    p_pij_leaky = m_eo.decode_batch(det[te])
    # cross-fold prediction, per original shot index parity
    p_pij_cf = np.zeros_like(p_pij_leaky)
    even = (te % 2 == 0)
    if even.any():
        p_pij_cf[even] = m_oe.decode_batch(det[te[even]])
    if (~even).any():
        p_pij_cf[~even] = m_eo.decode_batch(det[te[~even]])

    ote = obs[te]
    ci_circ = ler_ci(p_circ, ote)
    ci_leaky = ler_ci(p_pij_leaky, ote)
    ci_cf = ler_ci(p_pij_cf, ote)
    bd_leaky = bootstrap_diff(p_pij_leaky, p_circ, ote, reps=4000, seed=0)
    bd_cf = bootstrap_diff(p_pij_cf, p_circ, ote, reps=4000, seed=0)
    print(f"{tag}")
    print(f"  MWPM(circuit)        {ci_circ['ler']:.4f} [{ci_circ['lo']:.4f},{ci_circ['hi']:.4f}]")
    print(f"  MWPM(pij, leaky)     {ci_leaky['ler']:.4f} [{ci_leaky['lo']:.4f},{ci_leaky['hi']:.4f}]"
          f"  P(beats MWPM)={bd_leaky['p_a_better']:.3f}  d={bd_leaky['delta']:+.4f}")
    print(f"  MWPM(pij, crossfold) {ci_cf['ler']:.4f} [{ci_cf['lo']:.4f},{ci_cf['hi']:.4f}]"
          f"  P(beats MWPM)={bd_cf['p_a_better']:.3f}  d={bd_cf['delta']:+.4f}")
    return {"experiment": tag,
            "mwpm": round(ci_circ["ler"], 5),
            "pij_leaky": round(ci_leaky["ler"], 5), "p_leaky": bd_leaky["p_a_better"],
            "pij_crossfold": round(ci_cf["ler"], 5), "p_crossfold": bd_cf["p_a_better"]}


if __name__ == "__main__":
    import json
    out = [crossfold(t) for t in EXPS]
    with open(os.path.join(HERE, "crossfold_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote crossfold_results.json")
