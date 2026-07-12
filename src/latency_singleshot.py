"""Single-shot vs batched MWPM latency (hardening task 4).

`src/latency.py::measure_compiled_latency_us` times MWPM as the per-shot cost of one big
`decode_batch` call. That amortises call overhead and lets PyMatching pipeline thousands of
syndromes — great throughput, but NOT how a real-time decoder runs. In the QEC control loop a
decoder receives ONE syndrome per round and must return a correction before the next round; there
is no batch to amortise over. So the honest real-time number is the SINGLE-SHOT latency: decode
one syndrome, warmed up, averaged over many reps.

This module measures both at surface and repetition d=3/5/7 and reports the single-shot / batched
ratio. If single-shot is materially slower, then the hybrid's "escalate X% to MWPM" latency in the
paper (which multiplies the escalation fraction by the *batched* per-shot MWPM cost) is understated
by that ratio on the escalation term. We recompute the headline hybrid operating points with the
single-shot MWPM cost and report the corrected honest latency.

Run:  OMP_NUM_THREADS=4 python -m src.latency_singleshot
"""
from __future__ import annotations
import json
import os
import time
import numpy as np

from .code import build_code
from .simulate import sample
from .mwpm import MWPMDecoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def batched_latency_us(dec, X):
    """Per-shot latency inside one big decode_batch (the paper's current number)."""
    dec.decode_batch(X[: min(256, len(X))])          # warmup
    t0 = time.perf_counter()
    dec.decode_batch(X)
    return (time.perf_counter() - t0) / len(X) * 1e6


def singleshot_latency_us(dec, X, reps=4000, warmup=500):
    """Latency of decoding ONE syndrome at a time, warmed up, over many distinct reps.
    Uses PyMatching's single-syndrome `decode` (the real-time call), cycling through X so we
    never decode the same syndrome twice in a row (defeats any trivial caching)."""
    n = len(X)
    m = dec.matching
    for i in range(warmup):
        m.decode(X[i % n])
    t0 = time.perf_counter()
    for i in range(reps):
        m.decode(X[i % n])
    return (time.perf_counter() - t0) / reps * 1e6


def measure(kinds=("surface", "repetition"), distances=(3, 5, 7),
            ps=None, shots=20000, reps=4000, seed=1):
    ps = ps or {"surface": 0.005, "repetition": 0.05}
    rows = []
    for kind in kinds:
        for d in distances:
            circ = build_code(kind, distance=d, rounds=d, p=ps[kind], circuit_level=True)
            X, _ = sample(circ, shots, seed=seed)
            dec = MWPMDecoder(circ)
            batched = batched_latency_us(dec, X)
            single = singleshot_latency_us(dec, X, reps=reps)
            rows.append({"kind": kind, "distance": d, "detectors": circ.num_detectors,
                         "batched_us": round(batched, 4), "singleshot_us": round(single, 4),
                         "ratio": round(single / batched, 2)})
    return rows


# headline hybrid operating points from the paper (escalation fraction + fast-path cost)
HEADLINES = [
    {"name": "ConvGRU-hybrid @0.95 (repetition d=7)", "kind": "repetition", "distance": 7,
     "fast_us": 0.5044, "escalation": 0.2107, "reported_latency_us": 0.8778, "budget": 1.0},
    {"name": "ConvGRU-hybrid @0.99 (repetition d=7)", "kind": "repetition", "distance": 7,
     "fast_us": 0.5044, "escalation": 0.3167, "reported_latency_us": 1.0658, "budget": 1.0},
    {"name": "Conv3d-hybrid @0.9 (surface d=5)", "kind": "surface", "distance": 5,
     "fast_us": 0.59, "escalation": 0.1113, "reported_latency_us": 0.6467, "budget": 1.0},
    {"name": "Conv3d-hybrid @0.99 (surface d=5)", "kind": "surface", "distance": 5,
     "fast_us": 0.59, "escalation": 0.2065, "reported_latency_us": 0.7118, "budget": 1.0},
]


def correct_headlines(rows, headlines=HEADLINES):
    idx = {(r["kind"], r["distance"]): r for r in rows}
    out = []
    for h in headlines:
        r = idx[(h["kind"], h["distance"])]
        corr = h["fast_us"] + h["escalation"] * r["singleshot_us"]
        reported = h["fast_us"] + h["escalation"] * r["batched_us"]
        out.append({**h, "mwpm_batched_us": r["batched_us"], "mwpm_singleshot_us": r["singleshot_us"],
                    "reported_recomputed_us": round(reported, 4),
                    "corrected_latency_us": round(corr, 4),
                    "under_budget_batched": reported <= h["budget"],
                    "under_budget_singleshot": corr <= h["budget"]})
    return out


def run(shots=20000, reps=4000):
    rows = measure(shots=shots, reps=reps)
    corrected = correct_headlines(rows)
    print("\n=== single-shot vs batched MWPM latency (circuit-level) ===")
    print(f"{'code':<11}{'d':>3}{'dets':>6}{'batched_us':>13}{'single_us':>12}{'ratio':>8}")
    for r in rows:
        print(f"{r['kind']:<11}{r['distance']:>3}{r['detectors']:>6}"
              f"{r['batched_us']:>13.3f}{r['singleshot_us']:>12.3f}{r['ratio']:>8.1f}x")
    print("\n=== corrected headline hybrid latency (escalation term uses single-shot MWPM) ===")
    for c in corrected:
        flag_b = "OK" if c["under_budget_batched"] else "OVER"
        flag_s = "OK" if c["under_budget_singleshot"] else "OVER"
        print(f"{c['name']}")
        print(f"   escalate {c['escalation']*100:.1f}%  |  MWPM batched {c['mwpm_batched_us']:.3f}us "
              f"single {c['mwpm_singleshot_us']:.3f}us")
        print(f"   reported (batched) {c['reported_recomputed_us']:.3f}us [{flag_b} budget]  ->  "
              f"corrected (single-shot) {c['corrected_latency_us']:.3f}us [{flag_s} budget]")
    out = {"rows": rows, "headlines_corrected": corrected,
           "note": "batched amortises call overhead and pipelines; single-shot is the real-time "
                   "per-syndrome cost. The paper's escalation-latency uses the batched number."}
    fn = os.path.join(RESULTS, "latency_singleshot.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    try:
        make_plot(rows)
    except Exception as e:
        print(f"(plot skipped: {e})")
    return out


def make_plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, kind in zip(axes, ("surface", "repetition")):
        rr = [r for r in rows if r["kind"] == kind]
        ds = [r["distance"] for r in rr]
        b = [r["batched_us"] for r in rr]
        s = [r["singleshot_us"] for r in rr]
        ax.plot(ds, b, "o-", color="#5b8cff", label="batched (paper)")
        ax.plot(ds, s, "s-", color="#c0606a", label="single-shot (real-time)")
        for r in rr:
            ax.annotate(f"{r['ratio']:.0f}x", (r["distance"], r["singleshot_us"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=8, color="#c0606a")
        ax.set_xlabel("code distance d")
        ax.set_ylabel("MWPM latency per shot (µs)")
        ax.set_title(f"{kind.capitalize()} code")
        ax.set_xticks(ds)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
    fig.suptitle("MWPM: single-shot decode is slower than batched per-shot throughput", fontsize=11)
    fig.tight_layout()
    png = os.path.join(RESULTS, "latency_singleshot.png")
    fig.savefig(png, dpi=140)
    print(f"wrote {png}")


if __name__ == "__main__":
    run()
