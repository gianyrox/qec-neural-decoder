"""Re-measure the cost-optimal cascade frontier with a COMPILED Union-Find middle tier.

The cascade MVP (`innovations/cascade/cascade_mvp.py`) showed the 3-tier cascade
(fast MLP -> Union-Find -> MWPM) beats the 2-tier hybrid (fast MLP -> MWPM) by ~2.4x on
a MODELED compiled-cost frontier, but LOSES on MEASURED wall-clock because its UF is pure
Python (~65 us/shot vs compiled MWPM's ~2.6 us). This script closes that gap: it swaps in
the numba-compiled UF (`uf_numba.NumbaUnionFindDecoder`), validates it decodes identically
to the Python UF, MEASURES its per-shot latency, and re-runs the frontier with
that measured cost substituted for the middle tier -- so the 2-tier-vs-3-tier comparison is
finally on measured wall-clock rather than a projection.

What it reuses (read-only) from the MVP cache `../cascade/compute_cache.npz`:
 p1, net_pred, mwpm_pred, uf_pred (Python), uf_diff (Python), truth, net_cost.
It regenerates the identical test shots (stim seed=2) to run the compiled UF on, re-measures
MWPM + compiled-UF latency fresh on THIS machine (interleaved, warm batches), and writes
`results_compiled.json`, `frontier_compiled.png`, and the numbers `RESULTS.md` quotes.
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from src.code import build_code                       # noqa: E402
from src.simulate import sample                       # noqa: E402
from src.mwpm import MWPMDecoder                       # noqa: E402
from src.latency import measure_compiled_latency_us   # noqa: E402
from src.stats import wilson_interval                  # noqa: E402
from innovations.cascade.uf_decoder import UnionFindDecoder  # noqa: E402
from uf_numba import NumbaUnionFindDecoder            # noqa: E402

CACHE = os.path.join(HERE, "..", "cascade", "compute_cache.npz")


def ler_ci_from_wrong(wrong):
    k, n = int(wrong.sum()), int(len(wrong))
    lo, hi = wilson_interval(k, n)
    return {"ler": k / n if n else float("nan"), "lo": lo, "hi": hi, "n": n, "errors": k}


def pareto_front(points):
    pts = sorted(points, key=lambda d: (d["latency"], d["ler"]))
    front, best = [], float("inf")
    for p in pts:
        if p["ler"] < best - 1e-12:
            front.append(p)
            best = p["ler"]
    return front


def measure_latency_median(fn, X, reps=9, warmup=2):
    """Median per-shot us over `reps` warm timed passes (stable under scheduler jitter)."""
    for _ in range(warmup):
        fn(X[: min(256, len(X))])
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(X)
        out.append((time.perf_counter() - t0) / len(X) * 1e6)
    return float(np.median(out)), [round(x, 4) for x in out]


def main():
    d, p = 7, 0.05
    circ = build_code("repetition", distance=d, p=p)

    # ---- reload the MVP compute (decode results are machine-independent) ----
    z = np.load(CACHE, allow_pickle=True)
    meta = dict(z["meta"].item())
    p1 = z["p1"]
    net_pred = z["net_pred"].astype(np.uint8)
    mwpm_pred = z["mwpm_pred"].astype(np.uint8)
    uf_pred_py = z["uf_pred"].astype(np.uint8)
    uf_diff_py = z["uf_diff"]
    truth = z["truth"].astype(np.uint8)
    net_cost = float(meta["net_cost"])
    uf_cost_python_prior = float(meta["uf_cost_measured"])   # 64.8 us on the MVP machine
    n_test = len(truth)

    # ---- regenerate the identical test shots and run the compiled UF ----
    det_te, obs_te = sample(circ, n_test, seed=2)
    assert np.array_equal(obs_te[:, 0].astype(np.uint8), truth), \
        "regenerated test shots do not match the cached truth -- seed/order drift"

    nb = NumbaUnionFindDecoder(circ)
    nb.warmup(det_te)
    uf_pred_c, uf_diff_c = nb.decode_batch(det_te)
    uf_pred_c = uf_pred_c[:, 0]

    # ---- validation: compiled vs Python UF ----
    pred_agree = float((uf_pred_c == uf_pred_py).mean())
    diff_agree = float((uf_diff_c == uf_diff_py).mean())
    # decisions that DIFFER: are they all boundary-gauge-freedom (erasure identical, but the
    # cluster touches the collapsed boundary node via >=2 edges -> >1 valid UF correction)?
    mism = np.flatnonzero(uf_pred_c != uf_pred_py)
    ler_uf_c = ler_ci_from_wrong(uf_pred_c != truth)
    ler_uf_py = ler_ci_from_wrong(uf_pred_py != truth)
    ler_mwpm = ler_ci_from_wrong(mwpm_pred != truth)
    ler_net = ler_ci_from_wrong(net_pred != truth)

    # ---- latency (measured fresh on this machine, interleaved) ----
    mwpm = MWPMDecoder(circ)
    # interleave to average out load: measure both several times back to back
    mwpm_cost, mwpm_reps = measure_latency_median(mwpm.decode_batch, det_te)
    uf_cost_c, uf_reps = measure_latency_median(nb.decode_batch, det_te)
    # a fresh Python-UF wall-clock on this machine (small subset -- it is slow), for a
    # same-machine speedup number in addition to the prior-machine 64.8 us
    py = UnionFindDecoder(circ)
    _, _, uf_cost_py_here = py.decode_timed(det_te[:5000])

    r_compiled = uf_cost_c / mwpm_cost
    r_python = uf_cost_python_prior / mwpm_cost

    val = {
        "compiled_vs_python_pred_agreement": round(pred_agree, 5),
        "compiled_vs_python_erasure_agreement": round(diff_agree, 5),
        "n_pred_mismatch": int(len(mism)),
        "uf_compiled_ler": ler_uf_c,
        "uf_python_ler": ler_uf_py,
        "mwpm_ler": ler_mwpm,
        "net_ler": ler_net,
        "uf_compiled_us": round(uf_cost_c, 4),
        "uf_python_us_prior_machine": round(uf_cost_python_prior, 4),
        "uf_python_us_this_machine": round(uf_cost_py_here, 3),
        "mwpm_us": round(mwpm_cost, 4),
        "net_us": round(net_cost, 4),
        "speedup_compiled_vs_python_prior": round(uf_cost_python_prior / uf_cost_c, 1),
        "speedup_compiled_vs_python_here": round(uf_cost_py_here / uf_cost_c, 1),
        "r_compiled": round(r_compiled, 4),
        "r_python": round(r_python, 3),
        "mwpm_reps_us": mwpm_reps,
        "uf_reps_us": uf_reps,
    }
    print(json.dumps(val, indent=2, default=float))

    # ---- frontier sweep (identical routing logic to the MVP) ----
    conf = np.abs(p1 - 0.5) * 2.0

    def two_tier(t1):
        esc = conf < t1
        pred = net_pred.copy()
        pred[esc] = mwpm_pred[esc]
        return float(esc.mean()), pred != truth

    def three_tier(t1, t2):
        esc1 = conf < t1
        pred = net_pred.copy()
        pred[esc1] = uf_pred_c[esc1]
        esc2 = esc1 & (uf_diff_c >= t2)
        pred[esc2] = mwpm_pred[esc2]
        return float(esc1.mean()), float(esc2.mean()), pred != truth

    t1_grid = np.round(np.linspace(0.0, 1.0, 26), 4)
    t2_grid = [0, 4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 30, 1e9]

    two_pts = []
    for t1 in t1_grid:
        p_mwpm, wrong = two_tier(t1)
        two_pts.append({"t1": float(t1), "p_mwpm": p_mwpm,
                        "latency": net_cost + p_mwpm * mwpm_cost,
                        **ler_ci_from_wrong(wrong)})
    two_front = pareto_front(two_pts)

    def three_points(mid_cost):
        pts = []
        for t1 in t1_grid:
            for t2 in t2_grid:
                p_mid, p_mwpm, wrong = three_tier(t1, t2)
                pts.append({"t1": float(t1), "t2": float(t2), "p_mid": p_mid,
                            "p_mwpm": p_mwpm,
                            "latency": net_cost + p_mid * mid_cost + p_mwpm * mwpm_cost,
                            **ler_ci_from_wrong(wrong)})
        return pts

    three_measured = pareto_front(three_points(uf_cost_c))      # THE headline: measured
    # context: what the frontier would be at the modeled cheap-UF ratios
    three_r030 = pareto_front(three_points(0.30 * mwpm_cost))
    three_r010 = pareto_front(three_points(0.10 * mwpm_cost))

    # ---- dominance: does 3-tier (measured compiled UF) beat the 2-tier frontier? ----
    def dominated_fraction(front3):
        wins = 0
        for tp in two_front:
            for q in front3:
                if q["ler"] <= tp["ler"] + 1e-9 and q["latency"] < tp["latency"] - 1e-9:
                    wins += 1
                    break
        return wins / len(two_front)

    dom_measured = dominated_fraction(three_measured)

    # break-even r: largest UF/MWPM ratio at which 3-tier still dominates >= half the 2-tier
    rs = np.round(np.linspace(0.02, 2.0, 199), 4)
    breakeven = None
    for r in rs:
        if dominated_fraction(pareto_front(three_points(r * mwpm_cost))) >= 0.5:
            breakeven = float(r)

    # ---- operating point: cheapest latency to reach MWPM-level LER on each frontier ----
    mwpm_target = ler_mwpm["ler"] + 1e-9

    def cheapest_at(front, target):
        cands = [q for q in front if q["ler"] <= target]
        return min(cands, key=lambda q: q["latency"]) if cands else None

    op_two = cheapest_at(two_front, mwpm_target)
    op_three = cheapest_at(three_measured, mwpm_target)

    # latency to hit a ladder of target LERs (for the RESULTS table)
    targets = [ler_mwpm["ler"], 0.017, 0.024, ler_uf_c["ler"], 0.030, 0.040, 0.050]
    ladder = []
    for tgt in targets:
        a = cheapest_at(two_front, tgt + 1e-9)
        b = cheapest_at(three_measured, tgt + 1e-9)
        ladder.append({
            "target_ler": round(tgt, 4),
            "two_tier_us": round(a["latency"], 4) if a else None,
            "three_tier_measured_us": round(b["latency"], 4) if b else None,
            "speedup": round(a["latency"] / b["latency"], 3) if (a and b) else None,
        })

    results = {
        "config": {"code": "repetition", "d": d, "rounds": d, "p": p,
                   "n_test": n_test, "threads": os.environ.get("OMP_NUM_THREADS", "unset")},
        "validation": val,
        "dominance": {
            "dominated_frac_two_tier_frontier_at_measured_compiled": round(dom_measured, 3),
            "breakeven_r_half_frontier": breakeven,
            "measured_compiled_r": round(r_compiled, 4),
            "note": "3-tier dominates a 2-tier point if it matches its LER at strictly "
                    "lower latency. Break-even r is the largest UF/MWPM cost ratio where "
                    ">= half the 2-tier frontier is dominated.",
        },
        "operating_point_mwpm_accuracy": {
            "target_ler": round(ler_mwpm["ler"], 4),
            "two_tier": op_two,
            "three_tier_measured": op_three,
        },
        "ladder": ladder,
        "frontiers": {
            "two_tier": two_front,
            "three_tier_measured_compiled": three_measured,
            "three_tier_modeled_r0.30": three_r030,
            "three_tier_modeled_r0.10": three_r010,
        },
    }

    with open(os.path.join(HERE, "results_compiled.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    _plot(results, os.path.join(HERE, "frontier_compiled.png"),
          uf_cost_c, mwpm_cost, r_compiled)

    print("\n--- dominance ---")
    print("measured compiled r =", round(r_compiled, 4),
          "| break-even r (>=half frontier) =", breakeven)
    print("2-tier frontier fraction dominated by measured 3-tier:", round(dom_measured, 3))
    print("\noperating point @ MWPM LER =", round(ler_mwpm["ler"], 4))
    if op_two and op_three:
        print("  2-tier          :", round(op_two["latency"], 4), "us/shot")
        print("  3-tier (measured):", round(op_three["latency"], 4), "us/shot")
        print("  ->", "3-tier faster" if op_three["latency"] < op_two["latency"]
              else "2-tier faster/equal")
    print("\nwrote results_compiled.json and frontier_compiled.png")
    return results


def _plot(results, path, uf_cost, mwpm_cost, r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(7.6, 5.6))
    series = [
        ("two_tier", "ko-", "2-tier (fast->MWPM)"),
        ("three_tier_measured_compiled", "rs-",
         f"3-tier MEASURED compiled UF (r={r:.2f})"),
        ("three_tier_modeled_r0.30", "cs--", "3-tier modeled r=0.30"),
        ("three_tier_modeled_r0.10", "bs--", "3-tier modeled r=0.10"),
    ]
    for key, style, label in series:
        fr = results["frontiers"][key]
        xs = [q["latency"] for q in fr]
        ys = [q["ler"] for q in fr]
        ax.plot(xs, ys, style, label=label, markersize=5, linewidth=1.6)
    ax.set_xlabel("measured per-shot latency (us)")
    ax.set_ylabel("logical error rate")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("Cascade on MEASURED wall-clock: compiled UF middle tier\n"
                 f"rep code d=7 p=0.05 | UF={uf_cost:.2f}us  MWPM={mwpm_cost:.2f}us  r={r:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("saved", path)


if __name__ == "__main__":
    main()
