"""Cost-optimal cascade decoder MVP for the repetition code (d=7, p=0.05).

THESIS
------
The standard fast-neural -> MWPM hybrid is TWO tiers: a cheap learned decoder handles
the easy syndromes, and everything it is unsure about escalates straight to full
minimum-weight perfect matching (Blossom). The claim tested here is that a THREE-tier
cascade with a cheap-but-nearly-exact MIDDLE tier is on a better accuracy-vs-latency
frontier:

    fast net  --(unsure, conf < t1)-->  Union-Find  --(hard, erasure >= t2)-->  MWPM

Union-Find is near-linear (O(k alpha(k)) in the number of defects k) and much cheaper
than Blossom, yet its accuracy is close to MWPM. If most of the "medium-hard" syndromes
the net escalates can be finished correctly by UF, only the genuinely ambiguous handful
reach MWPM -- lowering latency at the same logical error rate.

WHAT THIS SCRIPT DOES
---------------------
1. Samples train/test shots, trains the fast MLP (src.neural.NeuralDecoder).
2. Validates the UF middle tier standalone: LER + Wilson CI + speed vs MWPM.
3. Sweeps (t1, t2) for the 3-tier cascade and t1 for the 2-tier hybrid, computing for
   each: overall LER (Wilson CI) and honest per-shot latency
        latency = net_cost + p_mid * mid_cost + p_mwpm * mwpm_cost.
4. Extracts the Pareto frontier of each and plots them to frontier.png.

COST MODEL (honest, following src/latency.py philosophy)
--------------------------------------------------------
- net_cost:  intrinsic MLP forward-pass FLOPs -> latency at 1 TFLOP/s (exact, framework-
             independent -- what an FPGA/ASIC neural decoder is bounded by).
- mwpm_cost: MEASURED compiled PyMatching (C++) per-shot time on a warm batch.
- mid_cost:  the UF middle tier. Our UF is pure Python, so its MEASURED wall-clock is far
             above compiled MWPM -- an implementation artifact, not an algorithmic one
             (compiled UF decoders are faster than Blossom in the literature). We
             therefore report the frontier BOTH ways:
               (a) measured  -> mid_cost = measured Python UF time (honest, pessimistic);
               (b) compiled  -> mid_cost = r * mwpm_cost for a swept ratio r < 1, the
                   algorithmically-fair regime a compiled UF would live in.
             The break-even r (where 3-tier starts beating 2-tier) is the headline result.
"""
from __future__ import annotations
import json
import os
import numpy as np

from src.code import build_code
from src.simulate import sample
from src.mwpm import MWPMDecoder
from src.neural import NeuralDecoder
from src.latency import neural_latency_us, measure_compiled_latency_us
from src.stats import wilson_interval

from innovations.cascade.uf_decoder import UnionFindDecoder

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "compute_cache.npz")


def ler_ci_from_wrong(wrong: np.ndarray):
    k, n = int(wrong.sum()), int(len(wrong))
    lo, hi = wilson_interval(k, n)
    return {"ler": k / n if n else float("nan"), "lo": lo, "hi": hi, "n": n, "errors": k}


def pareto_front(points):
    """points: list of dicts with 'latency' and 'ler'. Return the lower-left Pareto set
    (minimise both), sorted by latency."""
    pts = sorted(points, key=lambda d: (d["latency"], d["ler"]))
    front = []
    best_ler = float("inf")
    for p in pts:
        if p["ler"] < best_ler - 1e-12:
            front.append(p)
            best_ler = p["ler"]
    return front


def compute(force=False):
    """Expensive phase: sample, train net, decode all tiers, measure costs. Cached to
    an npz so the sweep/plot phase can iterate cheaply."""
    if os.path.exists(CACHE) and not force:
        print("loading compute cache", CACHE)
        z = np.load(CACHE, allow_pickle=True)
        return {k: z[k] for k in z.files}, dict(z["meta"].item())

    rng_seed = 0
    d, p = 7, 0.05
    circ = build_code("repetition", distance=d, p=p)

    print("sampling ...", flush=True)
    det_tr, obs_tr = sample(circ, 80_000, seed=1)
    det_te, obs_te = sample(circ, 20_000, seed=2)

    print("training fast MLP ...", flush=True)
    # leaner net + capped iterations: a fast decoder for the confidence gate, not a
    # state-of-the-art one. Accuracy of the net is not the object under study.
    net = NeuralDecoder(hidden=(128, 64), seed=rng_seed, max_iter=60)
    net.fit(det_tr, obs_tr)

    print("decoding tiers ...", flush=True)
    mwpm = MWPMDecoder(circ)
    uf = UnionFindDecoder(circ)
    p1 = net.predict_proba1(det_te)
    net_pred = (p1 >= 0.5).astype(np.uint8)
    mwpm_pred = mwpm.decode_batch(det_te)[:, 0]
    uf_pred, uf_diff = uf.decode_batch(det_te)
    uf_pred = uf_pred[:, 0]

    print("measuring costs ...", flush=True)
    net_cost = neural_latency_us(net.clf)["latency_us"]
    mwpm_cost = measure_compiled_latency_us(mwpm.decode_batch, det_te)["latency_us"]
    _, _, uf_cost_measured = uf.decode_timed(det_te)

    arrays = {
        "p1": p1, "net_pred": net_pred, "mwpm_pred": mwpm_pred,
        "uf_pred": uf_pred, "uf_diff": uf_diff, "truth": obs_te[:, 0],
    }
    meta = {"d": d, "p": p, "net_cost": float(net_cost),
            "mwpm_cost": float(mwpm_cost),
            "uf_cost_measured": float(uf_cost_measured),
            "net_niter": int(net.clf.n_iter_)}
    np.savez(CACHE, meta=np.array(meta, dtype=object), **arrays)
    print("cached compute to", CACHE, flush=True)
    return arrays, meta


def main():
    A, meta = compute(force=bool(int(os.environ.get("CASCADE_FORCE", "0"))))
    p1 = A["p1"]
    conf = np.abs(p1 - 0.5) * 2.0
    net_pred = A["net_pred"].astype(np.uint8)
    mwpm_pred = A["mwpm_pred"].astype(np.uint8)
    uf_pred = A["uf_pred"].astype(np.uint8)
    uf_diff = A["uf_diff"]
    truth = A["truth"].astype(np.uint8)
    d, p = meta["d"], meta["p"]
    net_cost = meta["net_cost"]
    mwpm_cost = meta["mwpm_cost"]
    uf_cost_measured = meta["uf_cost_measured"]

    # ---- standalone validation numbers ----
    val = {
        "mwpm_ler": ler_ci_from_wrong(mwpm_pred != truth),
        "uf_ler": ler_ci_from_wrong(uf_pred != truth),
        "net_ler": ler_ci_from_wrong(net_pred != truth),
        "uf_vs_mwpm_agreement": float((uf_pred == mwpm_pred).mean()),
        "net_cost_us": net_cost,
        "mwpm_cost_us": mwpm_cost,
        "uf_cost_measured_us": round(uf_cost_measured, 3),
    }
    print(json.dumps(val, indent=2))

    # ---- sweep helpers -------------------------------------------------------
    def two_tier(t1):
        """fast net, escalate conf<t1 straight to MWPM."""
        esc = conf < t1
        pred = net_pred.copy()
        pred[esc] = mwpm_pred[esc]
        wrong = pred != truth
        p_mwpm = float(esc.mean())
        return esc, wrong, p_mwpm

    def three_tier(t1, t2):
        """fast net -> UF (conf<t1) -> MWPM (UF erasure>=t2)."""
        esc1 = conf < t1                              # to UF
        pred = net_pred.copy()
        pred[esc1] = uf_pred[esc1]
        esc2 = esc1 & (uf_diff >= t2)                 # UF -> MWPM
        pred[esc2] = mwpm_pred[esc2]
        wrong = pred != truth
        return float(esc1.mean()), float(esc2.mean()), wrong

    t1_grid = np.round(np.linspace(0.0, 1.0, 26), 4)
    # t2 over the observed erasure-size range (0 = escalate all UF shots to MWPM;
    # inf = never escalate, pure UF middle tier)
    t2_grid = [0, 4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 30, 1e9]

    def build_points(mid_cost):
        two = []
        for t1 in t1_grid:
            esc, wrong, p_mwpm = two_tier(t1)
            lat = net_cost + p_mwpm * mwpm_cost
            c = ler_ci_from_wrong(wrong)
            two.append({"t1": float(t1), "p_mwpm": p_mwpm, "latency": lat, **c})
        three = []
        for t1 in t1_grid:
            for t2 in t2_grid:
                p_mid, p_mwpm, wrong = three_tier(t1, t2)
                lat = net_cost + p_mid * mid_cost + p_mwpm * mwpm_cost
                c = ler_ci_from_wrong(wrong)
                three.append({"t1": float(t1), "t2": float(t2), "p_mid": p_mid,
                              "p_mwpm": p_mwpm, "latency": lat, **c})
        return two, three

    # frontier variants: measured Python UF, and compiled UF at several cost ratios
    variants = {
        "measured_python": uf_cost_measured,
        "compiled_r0.05": 0.05 * mwpm_cost,
        "compiled_r0.10": 0.10 * mwpm_cost,
        "compiled_r0.20": 0.20 * mwpm_cost,
        "compiled_r0.30": 0.30 * mwpm_cost,
    }

    results = {"config": {"d": d, "p": p, "n_train": 80000, "n_test": 20000},
               "validation": val, "costs": {}, "frontiers": {}, "breakeven": None}

    two_ref, _ = build_points(0.0)
    two_front = pareto_front(two_ref)
    results["frontiers"]["two_tier"] = two_front

    for name, mid_cost in variants.items():
        _, three = build_points(mid_cost)
        three_front = pareto_front(three)
        results["frontiers"][f"three_tier_{name}"] = three_front
        results["costs"][name] = round(mid_cost, 4)

    # ---- dominance vs the 2-tier frontier as a function of the UF/MWPM cost ratio r.
    #      For each 2-tier Pareto point, the 3-tier "dominates" it if some 3-tier point
    #      reaches <= its LER at strictly lower latency. We report the fraction of the
    #      2-tier frontier dominated, and the LARGEST r at which 3-tier still dominates
    #      at least half of it (above that r the cheap middle tier stops paying off). ----
    def dominated_fraction(mid_cost):
        _, three = build_points(mid_cost)
        tf = pareto_front(three)
        wins = 0
        for tp in two_front:
            for p3 in tf:
                if p3["ler"] <= tp["ler"] + 1e-9 and p3["latency"] < tp["latency"] - 1e-9:
                    wins += 1
                    break
        return wins / len(two_front)

    rs = np.round(np.linspace(0.02, 30.0, 300), 4)
    frac_by_r = [(float(r), dominated_fraction(r * mwpm_cost)) for r in rs]
    # largest r where >= half the 2-tier frontier is dominated
    breakeven = None
    for r, fr in frac_by_r:
        if fr >= 0.5:
            breakeven = r
    # largest r where 3-tier dominates ANY 2-tier point at all
    breakeven_any = None
    for r, fr in frac_by_r:
        if fr > 0:
            breakeven_any = r
    measured_r = uf_cost_measured / mwpm_cost
    results["breakeven"] = {
        "largest_r_half_frontier": breakeven,
        "largest_r_any": breakeven_any,
        "measured_python_r": round(measured_r, 3),
        "dominated_frac_at_measured_python": round(dominated_fraction(uf_cost_measured), 3),
        "dominated_frac_at_r0.10": round(dominated_fraction(0.10 * mwpm_cost), 3),
        "dominated_frac_at_r0.30": round(dominated_fraction(0.30 * mwpm_cost), 3),
        "meaning": "3-tier dominates a 2-tier point if it matches its LER at lower "
                   "latency; break-even r is the largest UF/MWPM cost ratio where "
                   ">=half the 2-tier frontier is dominated.",
    }
    print("largest r (>=half frontier dominated):", breakeven)
    print("largest r (any point dominated):", breakeven_any)
    print("measured-Python r:", round(measured_r, 3),
          "-> dominated frac:", round(dominated_fraction(uf_cost_measured), 3))

    # ---- plot ----------------------------------------------------------------
    _plot(results, os.path.join(HERE, "frontier.png"))

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("wrote results.json and frontier.png")
    return results


def _plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    def draw(ax, fronts, title, logy=True):
        for label, style in fronts:
            fr = results["frontiers"][label]
            xs = [p["latency"] for p in fr]
            ys = [p["ler"] for p in fr]
            ax.plot(xs, ys, style, label=label.replace("three_tier_", "3T ").replace("two_tier", "2T (fast->MWPM)"),
                    markersize=5, linewidth=1.6)
        ax.set_xlabel("honest per-shot latency (us)")
        ax.set_ylabel("logical error rate")
        if logy:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)

    # left: measured (pessimistic, Python UF)
    draw(axes[0],
         [("two_tier", "ko-"), ("three_tier_measured_python", "rs--")],
         "Measured wall-clock (Python UF vs C++ MWPM)")

    # right: compiled-equivalent cost model
    draw(axes[1],
         [("two_tier", "ko-"),
          ("three_tier_compiled_r0.05", "gs--"),
          ("three_tier_compiled_r0.10", "bs--"),
          ("three_tier_compiled_r0.20", "ms--"),
          ("three_tier_compiled_r0.30", "cs--")],
         "Compiled-equivalent (UF cost = r * MWPM)")

    fig.suptitle("Cost-optimal cascade: 2-tier (fast->MWPM) vs 3-tier (fast->UF->MWPM), rep code d=7 p=0.05",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("saved", path)


if __name__ == "__main__":
    main()
