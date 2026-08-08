"""Multi-seed error bars on the headline numbers (hardening task 2).

Several headline numbers in the paper are single-seed. This re-runs the key comparisons over >=5
seeds and reports mean +/- std, so we can say which claims are stable across seeds and which sit inside
the noise. Small models and modest shots are fine here, the deliverable is error bars rather than record
accuracy.

Three blocks:
 A. MWPM baseline LER at surface d=3/5/7 (circuit-level), the reference every hybrid is measured
 against. Per-seed Wilson CI plus across-seed mean +/- std.
 B. ConvGRU-hybrid on repetition d=7 (the "0.019 @ 0.88 us inside budget" headline, PAPER 4.3).
 C. Conv3d-hybrid on surface d=5 (the "matches MWPM under budget at d=5" headline, PAPER 4.4).

Latency uses the FLOP-intrinsic fast-path cost + escalation x batched MWPM cost (the paper's
accounting; the single-shot correction is quantified separately in src/latency_singleshot).

Run: OMP_NUM_THREADS=4 python -m src.multiseed_headlines
"""
from __future__ import annotations
import json
import os
import numpy as np

from .code import build_code
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .recurrent import ConvGRUDecoder
from .conv3d import Conv3dDecoder
from .latency import flops_to_latency_us, measure_compiled_latency_us
from .stats import ler_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
BUDGET_US = 1.0


def _mean_std(xs):
    return float(np.mean(xs)), float(np.std(xs))


def mwpm_baseline(distances=(3, 5, 7), p=0.005, test=20000, seeds=(1, 2, 3, 4, 5)):
    block = {}
    for d in distances:
        circ = build_code("surface", distance=d, rounds=d, p=p, circuit_level=True)
        dec = MWPMDecoder(circ)
        lers = []
        per_seed = []
        for s in seeds:
            X, O = sample(circ, test, seed=s * 7 + d)
            ci = ler_ci(dec.decode_batch(X), O)
            lers.append(ci["ler"])
            per_seed.append({"seed": s, **ci})
        m, sd = _mean_std(lers)
        block[str(d)] = {"detectors": circ.num_detectors, "mean_ler": round(m, 5),
                         "std_ler": round(sd, 5), "per_seed": per_seed}
    return block


def _hybrid_at(fast, mwpm, Xte, ote, mlat, thresholds):
    """Confidence-gated hybrid (paper's gate: escalate |p-0.5|*2 < threshold). Returns per-thr dict."""
    fast_lat = flops_to_latency_us(fast.flops())
    p1 = fast.predict_proba1(Xte)
    conf = np.abs(p1 - 0.5) * 2
    res = {}
    for thr in thresholds:
        esc = conf < thr
        preds = (p1 >= 0.5).astype(np.uint8)[:, None]
        if esc.any():
            preds[esc] = mwpm.decode_batch(Xte[esc])
        ler = logical_error_rate(preds, ote)
        res[thr] = {"ler": ler, "escalation": float(esc.mean()),
                    "honest_latency_us": fast_lat + float(esc.mean()) * mlat}
    return res, fast_lat


def hybrid_block(kind, distance, p, fast_cls, fast_kwargs, thresholds,
                 train=40000, test=20000, epochs=20, seeds=(1, 2, 3, 4, 5)):
    circ = build_code(kind, distance=distance, rounds=distance, p=p,
                      circuit_level=(kind == "surface"))
    mwpm = MWPMDecoder(circ)
    per_seed = []
    for s in seeds:
        Xtr, otr = sample(circ, train, seed=s)
        Xte, ote = sample(circ, test, seed=s + 1000)
        mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
        mlat = measure_compiled_latency_us(lambda X: mwpm.decode_batch(X), Xte)["latency_us"]
        fast = fast_cls(circ, **fast_kwargs, seed=s).fit(Xtr, otr, epochs=epochs)
        res, fast_lat = _hybrid_at(fast, mwpm, Xte, ote, mlat, thresholds)
        per_seed.append({"seed": s, "mwpm_ler": mler, "mwpm_lat": mlat,
                         "fast_lat": fast_lat, "thresholds": res})
    # aggregate
    agg = {"kind": kind, "distance": distance, "p": p,
           "detectors": circ.num_detectors,
           "mwpm_ler": _mean_std([r["mwpm_ler"] for r in per_seed]),
           "mwpm_lat": _mean_std([r["mwpm_lat"] for r in per_seed]),
           "by_threshold": {}}
    for thr in thresholds:
        lers = [r["thresholds"][thr]["ler"] for r in per_seed]
        escs = [r["thresholds"][thr]["escalation"] for r in per_seed]
        lats = [r["thresholds"][thr]["honest_latency_us"] for r in per_seed]
        agg["by_threshold"][str(thr)] = {
            "ler": _mean_std(lers), "escalation": _mean_std(escs),
            "honest_latency_us": _mean_std(lats),
            "under_budget_all_seeds": all(l <= BUDGET_US for l in lats)}
    agg["per_seed_raw"] = per_seed
    return agg


def run(seeds=(1, 2, 3, 4, 5)):
    print(f"\n########## MULTI-SEED HEADLINES ({len(seeds)} seeds) ##########")

    print("\n--- A. MWPM baseline LER, surface d=3/5/7 (circuit-level p=0.005) ---")
    A = mwpm_baseline(seeds=seeds)
    for d, b in A.items():
        print(f"  d={d} ({b['detectors']} dets): LER {b['mean_ler']:.5f} ± {b['std_ler']:.5f}")

    print("\n--- B. ConvGRU-hybrid, repetition d=7 (p=0.05) ---")
    B = hybrid_block("repetition", 7, 0.05, ConvGRUDecoder,
                     {"conv_channels": 16, "hidden": 64}, thresholds=(0.9, 0.95, 0.99),
                     seeds=seeds)
    print(f"  MWPM LER {B['mwpm_ler'][0]:.4f}±{B['mwpm_ler'][1]:.4f} @ "
          f"{B['mwpm_lat'][0]:.2f}±{B['mwpm_lat'][1]:.2f}us")
    for thr, t in B["by_threshold"].items():
        print(f"  @thr={thr}: LER {t['ler'][0]:.4f}±{t['ler'][1]:.4f}  "
              f"esc {t['escalation'][0]*100:.1f}±{t['escalation'][1]*100:.1f}%  "
              f"lat {t['honest_latency_us'][0]:.3f}±{t['honest_latency_us'][1]:.3f}us  "
              f"{'<=budget(all seeds)' if t['under_budget_all_seeds'] else 'OVER budget'}")

    print("\n--- C. Conv3d-hybrid, surface d=5 (circuit-level p=0.005) ---")
    C = hybrid_block("surface", 5, 0.005, Conv3dDecoder,
                     {"channels": (4, 8), "head": 32}, thresholds=(0.9, 0.99),
                     train=50000, test=20000, epochs=25, seeds=seeds)
    print(f"  MWPM LER {C['mwpm_ler'][0]:.4f}±{C['mwpm_ler'][1]:.4f} @ "
          f"{C['mwpm_lat'][0]:.2f}±{C['mwpm_lat'][1]:.2f}us")
    for thr, t in C["by_threshold"].items():
        matches = t["ler"][0] <= C["mwpm_ler"][0] + C["mwpm_ler"][1] + t["ler"][1]
        print(f"  @thr={thr}: LER {t['ler'][0]:.4f}±{t['ler'][1]:.4f}  "
              f"esc {t['escalation'][0]*100:.1f}±{t['escalation'][1]*100:.1f}%  "
              f"lat {t['honest_latency_us'][0]:.3f}±{t['honest_latency_us'][1]:.3f}us  "
              f"{'<=budget(all seeds)' if t['under_budget_all_seeds'] else 'OVER budget'}")

    out = {"seeds": list(seeds), "A_mwpm_baseline": A, "B_convgru_rep_d7": B,
           "C_conv3d_surface_d5": C}
    fn = os.path.join(RESULTS, "multiseed_headlines.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2, default=list)
    print(f"\nwrote {fn}")
    return out


if __name__ == "__main__":
    run()
