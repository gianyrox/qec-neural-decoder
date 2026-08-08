"""Surface-code cascade: measured latency trend + 2-tier-vs-3-tier frontier.

Produces every number `RESULTS.md` quotes:

  1. r = UF/MWPM per-shot latency vs code distance (d=5,7,9,11,13), the crux. Batched
     (interleaved medians, the load-stable ratio) + single-shot (real-time-loop) numbers.
  2. The cost-optimal cascade frontier on MEASURED wall-clock at d=7 and d=9:
       * 2-tier  = fast MLP -> MWPM
       * 3-tier  = fast MLP -> surface-UF -> MWPM
     routed by confidence gates (net confidence t1, UF erasure-size gate t2), with each
     tier charged its measured per-shot cost. Reports whether the 3-tier dominates the
     2-tier Pareto frontier and the operating point at MWPM-level LER, with Wilson CIs.

CPU only. Run:
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python innovations/cascade-surface/measure.py
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for pth in (ROOT, HERE):
    if pth not in sys.path:
        sys.path.insert(0, pth)

from src.code import build_code
from src.simulate import sample
from src.mwpm import MWPMDecoder
from src.neural import NeuralDecoder
from src.latency import mlp_flops, flops_to_latency_us
from src.stats import wilson_interval
from surface_uf import SurfaceUnionFindDecoder

P = 0.005                     # circuit-level physical error rate
N_TEST = 20000
N_TRAIN = 40000
SEED_TEST = 7
SEED_TRAIN = 11
D_LATENCY = (5, 7, 9, 11, 13)
D_FRONTIER = (7, 9)
BREAKEVEN_R = 0.82            # from the repetition cascade: 3-tier wins iff UF/MWPM <= this


def ler_ci_from_wrong(wrong):
    k, n = int(wrong.sum()), int(len(wrong))
    lo, hi = wilson_interval(k, n)
    return {"ler": k / n if n else float("nan"), "lo": lo, "hi": hi, "n": n, "errors": k}


def measure_batched_median(fn, X, reps=5, warmup=2):
    for _ in range(warmup):
        fn(X[: min(256, len(X))])
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(X)
        out.append((time.perf_counter() - t0) / len(X) * 1e6)
    return float(np.median(out))


def interleaved_r(uf, mwpm, X, rounds=6):
    """Median UF and MWPM per-shot cost measured back-to-back each round, so the ratio is
    stable under machine-load drift. Returns (uf_us, mwpm_us)."""
    us, ms = [], []
    for _ in range(rounds):
        ms.append(measure_batched_median(mwpm.decode_batch, X, reps=3, warmup=1))
        us.append(measure_batched_median(lambda Z: uf.decode_batch(Z), X, reps=3, warmup=1))
    return float(np.median(us)), float(np.median(ms))


def singleshot_us(decode_one, X, reps=3000, warmup=300):
    n = len(X)
    for i in range(warmup):
        decode_one(X[i % n])
    t0 = time.perf_counter()
    for i in range(reps):
        decode_one(X[i % n])
    return (time.perf_counter() - t0) / reps * 1e6


def pareto_front(points):
    pts = sorted(points, key=lambda d: (d["latency"], d["ler"]))
    front, best = [], float("inf")
    for p in pts:
        if p["ler"] < best - 1e-12:
            front.append(p)
            best = p["ler"]
    return front


def latency_trend():
    print("=" * 66)
    print("1. LATENCY TREND  r = UF/MWPM  (circuit-level p=%.3f)" % P)
    print("=" * 66)
    rows = []
    for d in D_LATENCY:
        circ = build_code("surface", distance=d, p=P, circuit_level=True)
        n_shots = N_TEST if d <= 11 else 15000
        det, _ = sample(circ, n_shots, seed=SEED_TEST)
        uf = SurfaceUnionFindDecoder(circ)
        uf.warmup(det)
        mwpm = MWPMDecoder(circ)
        uf_us, mwpm_us = interleaved_r(uf, mwpm, det)
        r = uf_us / mwpm_us
        # single-shot (real-time loop): MWPM via pymatching decode; UF via 1-row decode_batch
        ss_mwpm = singleshot_us(mwpm.matching.decode, det)
        one = np.zeros((1, det.shape[1]), dtype=np.uint8)

        def uf_one(row, one=one, uf=uf):
            one[0] = row
            uf.decode_batch(one)
        ss_uf = singleshot_us(uf_one, det)
        row = {"d": d, "n_det": uf.n, "Ntot": uf.Ntot, "E": uf.E,
               "uf_us": round(uf_us, 3), "mwpm_us": round(mwpm_us, 3), "r": round(r, 3),
               "uf_singleshot_us": round(ss_uf, 3), "mwpm_singleshot_us": round(ss_mwpm, 3),
               "r_singleshot": round(ss_uf / ss_mwpm, 3)}
        rows.append(row)
        print(f"d={d:2d} n_det={uf.n:4d} | batched UF={uf_us:6.2f} MWPM={mwpm_us:6.2f} "
              f"r={r:.3f} | single-shot UF={ss_uf:6.2f} MWPM={ss_mwpm:6.2f} "
              f"r={ss_uf/ss_mwpm:.3f}")
    return rows


def frontier_at(d):
    print("\n" + "=" * 66)
    print(f"2. CASCADE FRONTIER  d={d}  (circuit-level p={P})")
    print("=" * 66)
    circ = build_code("surface", distance=d, p=P, circuit_level=True)
    det_tr, obs_tr = sample(circ, N_TRAIN, seed=SEED_TRAIN)
    det_te, obs_te = sample(circ, N_TEST, seed=SEED_TEST)
    truth = obs_te[:, 0].astype(np.uint8)

    # --- decoders ---
    net = NeuralDecoder(hidden=(256, 256), seed=0).fit(det_tr, obs_tr)
    p1 = net.predict_proba1(det_te)
    net_pred = (p1 >= 0.5).astype(np.uint8)

    uf = SurfaceUnionFindDecoder(circ)
    uf.warmup(det_te)
    uf_pred_arr, uf_diff = uf.decode_batch(det_te)
    uf_pred = uf_pred_arr[:, 0]

    mwpm = MWPMDecoder(circ)
    mwpm_pred = mwpm.decode_batch(det_te)[:, 0]

    ler_net = ler_ci_from_wrong(net_pred != truth)
    ler_uf = ler_ci_from_wrong(uf_pred != truth)
    ler_mwpm = ler_ci_from_wrong(mwpm_pred != truth)
    print(f"  standalone LER:  net={ler_net['ler']:.4f}  UF={ler_uf['ler']:.4f}  "
          f"MWPM={ler_mwpm['ler']:.4f}")

    # --- measured per-shot tier costs ---
    uf_us, mwpm_us = interleaved_r(uf, mwpm, det_te)
    net_cost = flops_to_latency_us(mlp_flops(net.clf))
    r = uf_us / mwpm_us
    print(f"  measured costs:  net={net_cost:.3f}us  UF={uf_us:.3f}us  "
          f"MWPM={mwpm_us:.3f}us  r=UF/MWPM={r:.3f}")

    conf = np.abs(p1 - 0.5) * 2.0

    def two_tier(t1):
        esc = conf < t1
        pred = net_pred.copy()
        pred[esc] = mwpm_pred[esc]
        return float(esc.mean()), pred != truth

    def three_tier(t1, t2):
        esc1 = conf < t1
        pred = net_pred.copy()
        pred[esc1] = uf_pred[esc1]
        esc2 = esc1 & (uf_diff >= t2)
        pred[esc2] = mwpm_pred[esc2]
        return float(esc1.mean()), float(esc2.mean()), pred != truth

    t1_grid = np.round(np.linspace(0.0, 1.0, 26), 4)
    diff_max = int(uf_diff.max())
    t2_grid = sorted(set([0] + list(np.linspace(1, diff_max + 1, 16).astype(int)) + [10 ** 9]))

    two_pts = []
    for t1 in t1_grid:
        p_mwpm, wrong = two_tier(t1)
        two_pts.append({"t1": float(t1), "p_mwpm": p_mwpm,
                        "latency": net_cost + p_mwpm * mwpm_us,
                        **ler_ci_from_wrong(wrong)})
    two_front = pareto_front(two_pts)

    def three_points(mid_cost):
        pts = []
        for t1 in t1_grid:
            for t2 in t2_grid:
                p_mid, p_mwpm, wrong = three_tier(t1, t2)
                pts.append({"t1": float(t1), "t2": float(t2), "p_mid": p_mid,
                            "p_mwpm": p_mwpm,
                            "latency": net_cost + p_mid * mid_cost + p_mwpm * mwpm_us,
                            **ler_ci_from_wrong(wrong)})
        return pts

    three_measured = pareto_front(three_points(uf_us))
    # context: where the frontier would sit if the UF were cheaper (the modeled regime)
    three_r070 = pareto_front(three_points(0.70 * mwpm_us))
    three_r050 = pareto_front(three_points(0.50 * mwpm_us))

    def dominated_fraction(front3):
        wins = 0
        for tp in two_front:
            for q in front3:
                if q["ler"] <= tp["ler"] + 1e-9 and q["latency"] < tp["latency"] - 1e-9:
                    wins += 1
                    break
        return wins / len(two_front)

    dom_measured = dominated_fraction(three_measured)
    rs = np.round(np.linspace(0.05, 1.6, 156), 4)
    breakeven = None
    for rr in rs:
        if dominated_fraction(pareto_front(three_points(rr * mwpm_us))) >= 0.5:
            breakeven = float(rr)

    def cheapest_at(front, target):
        cands = [q for q in front if q["ler"] <= target]
        return min(cands, key=lambda q: q["latency"]) if cands else None

    tgt = ler_mwpm["ler"] + 1e-9
    op_two = cheapest_at(two_front, tgt)
    op_three = cheapest_at(three_measured, tgt)

    targets = sorted(set([round(ler_mwpm["ler"], 4), round(1.3 * ler_mwpm["ler"], 4),
                          round(ler_uf["ler"], 4), round(1.5 * ler_uf["ler"], 4),
                          round(2.0 * ler_uf["ler"], 4)]))
    ladder = []
    for t in targets:
        a = cheapest_at(two_front, t + 1e-9)
        b = cheapest_at(three_measured, t + 1e-9)
        ladder.append({"target_ler": t,
                       "two_tier_us": round(a["latency"], 4) if a else None,
                       "three_tier_us": round(b["latency"], 4) if b else None,
                       "ratio_3over2": round(b["latency"] / a["latency"], 3)
                       if (a and b) else None})

    print(f"  break-even r (>=half 2-tier frontier dominated) = {breakeven}")
    print(f"  measured r = {r:.3f} -> 3-tier dominates "
          f"{dom_measured*100:.0f}% of the 2-tier frontier")
    if op_two and op_three:
        print(f"  @ MWPM LER={ler_mwpm['ler']:.4f}: 2-tier={op_two['latency']:.3f}us  "
              f"3-tier={op_three['latency']:.3f}us  "
              f"({'3-tier faster' if op_three['latency']<op_two['latency'] else '2-tier faster/equal'})")

    return {
        "d": d, "p": P, "n_test": N_TEST, "n_train": N_TRAIN,
        "standalone_ler": {"net": ler_net, "uf": ler_uf, "mwpm": ler_mwpm},
        "costs_us": {"net": round(net_cost, 4), "uf": round(uf_us, 4),
                     "mwpm": round(mwpm_us, 4), "r": round(r, 4)},
        "dominance": {"measured_r": round(r, 4), "breakeven_r": breakeven,
                      "dominated_frac_measured": round(dom_measured, 3),
                      "breakeven_ref": BREAKEVEN_R},
        "operating_point_mwpm_ler": {"target_ler": round(ler_mwpm["ler"], 4),
                                     "two_tier": op_two, "three_tier": op_three},
        "ladder": ladder,
        "frontiers": {"two_tier": two_front, "three_tier_measured": three_measured,
                      "three_tier_modeled_r0.70": three_r070,
                      "three_tier_modeled_r0.50": three_r050},
    }


def main():
    trend = latency_trend()
    fronts = {str(d): frontier_at(d) for d in D_FRONTIER}
    results = {"config": {"code": "surface_code:rotated_memory_z", "circuit_level": True,
                          "p": P, "threads": os.environ.get("OMP_NUM_THREADS", "unset"),
                          "breakeven_r": BREAKEVEN_R},
               "latency_trend": trend, "frontiers": fronts}
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("\nwrote results.json")
    try:
        _plot(results)
    except Exception as e:
        print("plot skipped:", e)
    return results


def _plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trend = results["latency_trend"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    ds = [r["d"] for r in trend]
    rs = [r["r"] for r in trend]
    ax.plot(ds, rs, "o-", color="crimson", label="measured r = UF/MWPM (batched)")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhline(BREAKEVEN_R, color="green", ls="--", lw=1.4,
               label=f"cascade break-even r={BREAKEVEN_R}")
    ax.set_xlabel("code distance d")
    ax.set_ylabel("r = UF / MWPM per-shot latency")
    ax.set_title("The crux: does UF undercut MWPM?\nsurface code, circuit-level p=%.3f" % P)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    for ax, d in zip(axes[1:], D_FRONTIER):
        fr = results["frontiers"][str(d)]
        for key, style, lab in [
            ("two_tier", "ko-", "2-tier (fast->MWPM)"),
            ("three_tier_measured", "rs-",
             f"3-tier measured UF (r={fr['costs_us']['r']:.2f})"),
            ("three_tier_modeled_r0.70", "c^--", "3-tier modeled r=0.70"),
            ("three_tier_modeled_r0.50", "b^--", "3-tier modeled r=0.50"),
        ]:
            pts = fr["frontiers"][key]
            ax.plot([q["latency"] for q in pts], [q["ler"] for q in pts], style,
                    label=lab, markersize=5, linewidth=1.5)
        ax.set_xlabel("measured per-shot latency (us)")
        ax.set_ylabel("logical error rate")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
        ax.set_title(f"Cascade frontier d={d}\nUF={fr['costs_us']['uf']:.2f}us "
                     f"MWPM={fr['costs_us']['mwpm']:.2f}us")
    fig.tight_layout()
    path = os.path.join(HERE, "frontier_surface.png")
    fig.savefig(path, dpi=130)
    print("saved", path)


if __name__ == "__main__":
    main()
