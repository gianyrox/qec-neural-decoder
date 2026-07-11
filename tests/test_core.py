"""Core correctness tests. Run:  python -m pytest tests/ -q   (or  python tests/test_core.py)

These guard the properties the whole study rests on: the codes build with the right shapes,
sampling is deterministic under a seed, MWPM decodes below threshold, the statistics are
correct on known inputs, and every torch decoder produces valid predictions. No GPU required
(torch decoders run on CPU here at tiny distance).
"""
from __future__ import annotations
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.code import build_code, build_repetition_code, build_surface_code, shape
from src.simulate import sample
from src.mwpm import MWPMDecoder, logical_error_rate
from src.stats import wilson_interval, ler_ci, shots_for_precision, bootstrap_diff


def test_code_shapes():
    rep = build_repetition_code(distance=5, rounds=5, p=0.05)
    assert rep.num_observables == 1
    assert shape(rep)["num_detectors"] == rep.num_detectors > 0
    surf = build_surface_code(distance=3, rounds=3, p=0.01)
    assert surf.num_detectors == 24 and surf.num_observables == 1
    # dispatcher agrees
    assert build_code("repetition", distance=5).num_detectors == rep.num_detectors
    assert build_code("surface", distance=3).num_detectors == surf.num_detectors


def test_circuit_level_adds_noise_edges():
    base = build_surface_code(3, 3, 0.01, circuit_level=False)
    cl = build_surface_code(3, 3, 0.01, circuit_level=True)
    # circuit-level adds two-qubit gate noise -> strictly more error mechanisms
    assert len(cl.detector_error_model(decompose_errors=True)) > \
           len(base.detector_error_model(decompose_errors=True))


def test_sampling_deterministic_and_shaped():
    circ = build_repetition_code(5, 5, 0.05)
    d1, o1 = sample(circ, 2000, seed=7)
    d2, o2 = sample(circ, 2000, seed=7)
    assert np.array_equal(d1, d2) and np.array_equal(o1, o2)      # seed determinism
    assert d1.shape == (2000, circ.num_detectors)
    assert o1.shape == (2000, circ.num_observables)
    assert set(np.unique(d1)).issubset({0, 1})
    d3, _ = sample(circ, 2000, seed=8)
    assert not np.array_equal(d1, d3)                             # different seed differs


def test_mwpm_decodes_below_threshold():
    circ = build_repetition_code(5, 5, 0.03)
    det, obs = sample(circ, 5000, seed=1)
    ler = logical_error_rate(MWPMDecoder(circ).decode_batch(det), obs)
    assert 0.0 <= ler < 0.15          # well below the ~5.6% threshold, corrects most errors


def test_mwpm_beats_trivial():
    circ = build_repetition_code(5, 5, 0.05)
    det, obs = sample(circ, 5000, seed=2)
    mwpm = logical_error_rate(MWPMDecoder(circ).decode_batch(det), obs)
    trivial = float((obs[:, 0] != 0).mean())      # always-guess-0 baseline
    assert mwpm < trivial


def test_wilson_interval_known():
    lo, hi = wilson_interval(50, 1000)               # p̂ = 0.05
    assert lo < 0.05 < hi and 0.03 < lo and hi < 0.07
    assert wilson_interval(0, 100)[0] < 1e-3         # no errors -> lower bound ~0
    assert wilson_interval(100, 100)[1] > 1 - 1e-3   # all errors -> upper bound ~1
    # wider interval for fewer shots
    assert (wilson_interval(5, 100)[1] - wilson_interval(5, 100)[0]) > \
           (wilson_interval(50, 1000)[1] - wilson_interval(50, 1000)[0])


def test_ler_ci_brackets_point():
    pred = np.zeros((1000, 1), np.uint8)
    obs = np.zeros((1000, 1), np.uint8); obs[:37] = 1     # 37 errors
    ci = ler_ci(pred, obs)
    assert ci["errors"] == 37 and ci["n"] == 1000
    assert ci["lo"] <= ci["ler"] <= ci["hi"] and abs(ci["ler"] - 0.037) < 1e-9


def test_shots_for_precision_monotone():
    # rarer target LER needs more shots to resolve to the same relative width
    assert shots_for_precision(0.001) > shots_for_precision(0.01) > shots_for_precision(0.1)


def test_bootstrap_diff_detects_clear_winner():
    obs = np.zeros((2000, 1), np.uint8)
    a = obs.copy(); a[:20] = 1          # A wrong on 20
    b = obs.copy(); b[:200] = 1         # B wrong on 200 -> A clearly better
    r = bootstrap_diff(a, b, obs, reps=500, seed=0)
    assert r["p_a_better"] > 0.99 and r["delta"] < 0


def test_torch_decoders_predict_valid():
    # tiny surface code so torch decoders run fast on CPU; just check output validity
    circ = build_surface_code(3, 3, 0.01)
    det, obs = sample(circ, 1500, seed=1)
    from src.conv3d import Conv3dDecoder
    dec = Conv3dDecoder(circ, channels=(4, 8), head=24).fit(det, obs, epochs=2)
    pred = dec.decode_batch(det)
    assert pred.shape == (1500, 1) and set(np.unique(pred)).issubset({0, 1})
    assert 0.0 <= logical_error_rate(pred, obs) <= 1.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn(); passed += 1; print(f"PASS {fn.__name__}")
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
