"""MWPM analytic complementary gap as an escalation signal (hardening task 3).

The referee claim is that a *learned* failure-predictor gates escalation better than signals a
referee could get for free. Dentelski et al. (arXiv:2606.08758) set the bar: a learned confidence
signal must beat not just the fast decoder's own softmax but also the **MWPM complementary gap** —
the analytic difference in matching weight between the two logical classes. A small gap means the
two corrections are nearly equally likely, i.e. the syndrome is hard; a large gap means MWPM is
confident. That gap is the classical, decoder-intrinsic difficulty score.

We compute the EXACT complementary gap by promoting the logical observable to an extra detector
node. For `rotated_memory_z` every observable-flipping error in the decomposed DEM is a boundary
edge (touches exactly one real detector), so reconnecting those edges to a single extra node gives
a valid matching graph whose min-weight matching, with the extra node forced to parity b, is the
best correction in logical class b. Decoding the syndrome with the extra bit = 0 and = 1 gives the
two class weights; their difference is the complementary gap. (Verified: the argmin class matches
plain PyMatching on every shot.)

We then compare THREE escalation policies on surface d=5, identical fast decoder and shots:
  - confidence : |p_fast - 0.5|          (free — reuses the fast decoder's own output)
  - referee    : a Conv3d trained to predict "fast decoder erred" (the learned referee)
  - mwpm_gap   : -complementary_gap      (small gap escalates first)
reporting ROC-AUC at ranking the fast decoder's errors and the escalation LER curve for each.

Honest accounting caveat: the gap costs TWO augmented MWPM decodes per shot, on every shot — so as
a *gate* it is self-defeating (you would already have MWPM's answer). Its role here is as the
ranking-quality baseline Dentelski compares against, not a cheap gate. We report its per-shot cost
so the reader sees this.

Run:  OMP_NUM_THREADS=4 python -m src.mwpm_gap
"""
from __future__ import annotations
import json
import os
import time
import numpy as np
import pymatching
from sklearn.metrics import roc_auc_score

from .code import build_code, detector_error_model, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .conv3d import Conv3dDecoder
from .referee import StructReferee
from .latency import flops_to_latency_us, measure_compiled_latency_us
from .stats import ler_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def build_gap_matching(circuit):
    """Return (aug_matching, num_detectors). The augmented graph promotes the single logical
    observable to detector node index `num_detectors`, so decoding [syndrome, b] yields the best
    correction in logical class b. Valid only when every observable-flipping edge is a boundary
    edge (true for rotated_memory_z with decompose_errors)."""
    dem = detector_error_model(circuit)
    m = pymatching.Matching.from_detector_error_model(dem)
    D = m.num_detectors
    if m.num_fault_ids != 1:
        raise ValueError(f"gap builder supports one observable, got {m.num_fault_ids}")
    obs = D
    aug = pymatching.Matching()
    for n1, n2, attr in m.edges():
        w = attr["weight"]
        flips = len(attr.get("fault_ids", set())) > 0
        if flips:
            if n2 is not None:
                raise ValueError("observable-flipping edge touches two real detectors — "
                                 "augmentation not exact for this circuit")
            aug.add_edge(n1, obs, weight=w, merge_strategy="smallest-weight")
        elif n2 is None:
            aug.add_boundary_edge(n1, weight=w, merge_strategy="smallest-weight")
        else:
            aug.add_edge(n1, n2, weight=w, merge_strategy="smallest-weight")
    return aug, D


def complementary_gaps(aug, D, detectors):
    """Exact complementary gap for a batch of syndromes: |w(class0) - w(class1)|."""
    n = len(detectors)
    z0 = np.concatenate([detectors, np.zeros((n, 1), dtype=np.uint8)], axis=1)
    z1 = np.concatenate([detectors, np.ones((n, 1), dtype=np.uint8)], axis=1)
    _, w0 = aug.decode_batch(z0, return_weights=True)
    _, w1 = aug.decode_batch(z1, return_weights=True)
    return np.abs(w0 - w1)


def _hybrid_ler(p_fast, esc_scores, ote, mwpm, Xte, frac):
    """Escalate the top-`frac` highest-scored shots to MWPM; return (ler, ci)."""
    n = len(p_fast)
    k = int(round(frac * n))
    preds = (p_fast >= 0.5).astype(np.uint8)[:, None]
    if k > 0:
        esc = np.argsort(-esc_scores)[:k]
        preds[esc] = mwpm.decode_batch(Xte[esc])
    ci = ler_ci(preds, ote)
    return ci["ler"], ci


def run_seed(distance=5, p=0.005, train=80000, reftrain=30000, test=30000, seed=1,
             fracs=(0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)):
    circ = build_code("surface", distance=distance, rounds=distance, p=p, circuit_level=True)
    Xtr, otr = sample(circ, train, seed=seed)
    Xrf, orf = sample(circ, reftrain, seed=seed + 100)
    Xte, ote = sample(circ, test, seed=seed + 200)

    mwpm = MWPMDecoder(circ)
    mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
    mlat = measure_compiled_latency_us(lambda X: mwpm.decode_batch(X), Xte)["latency_us"]

    fast = Conv3dDecoder(circ, channels=(4, 8), head=32, seed=seed).fit(Xtr, otr, epochs=25)
    fast_lat = flops_to_latency_us(fast.flops())
    p_fast_rf = fast.predict_proba1(Xrf)
    erred_rf = ((p_fast_rf >= 0.5).astype(np.uint8) != orf[:, 0]).astype(int)
    p_fast_te = fast.predict_proba1(Xte)
    erred_te = ((p_fast_te >= 0.5).astype(np.uint8) != ote[:, 0]).astype(int)
    fast_ler = float(erred_te.mean())

    # learned referee (struct Conv3d) + the two analytic signals
    struct = StructReferee(circ, channels=(4, 8), head=32, seed=seed).fit(Xrf, erred_rf, epochs=20)

    aug, D = build_gap_matching(circ)
    # per-shot cost of the gap = two augmented decodes on every shot
    gap_lat = measure_compiled_latency_us(
        lambda X: complementary_gaps(aug, D, X), Xte)["latency_us"]
    gap_te = complementary_gaps(aug, D, Xte)

    policies = {
        "confidence": (-np.abs(p_fast_te - 0.5), 0.0),
        "referee": (struct.scores(Xte), flops_to_latency_us(struct.net.flops())),
        "mwpm_gap": (-gap_te, gap_lat),
    }
    aucs = {name: float(roc_auc_score(erred_te, s)) for name, (s, _) in policies.items()}

    curves = {}
    for name, (scores, ref_lat) in policies.items():
        pts = []
        for f in fracs:
            ler, ci = _hybrid_ler(p_fast_te, scores, ote, mwpm, Xte, f)
            pts.append({"frac": f, "ler": round(ler, 5), "lo": ci["lo"], "hi": ci["hi"],
                        "honest_latency_us": round(fast_lat + ref_lat + f * mlat, 4)})
        curves[name] = pts

    return {"seed": seed, "distance": distance, "p": p,
            "detectors": shape(circ)["num_detectors"],
            "mwpm": {"ler": round(mler, 5), "latency_us": round(mlat, 4)},
            "fast": {"ler": round(fast_ler, 5), "latency_us": round(fast_lat, 4)},
            "policy_latency_us": {k: round(v[1], 4) for k, v in policies.items()},
            "auc": aucs, "curves": curves}


def run(seeds=(1, 2, 3, 4, 5), **kw):
    outs = [run_seed(seed=s, **kw) for s in seeds]
    names = ["confidence", "referee", "mwpm_gap"]
    auc_agg = {n: (float(np.mean([o["auc"][n] for o in outs])),
                   float(np.std([o["auc"][n] for o in outs]))) for n in names}
    print(f"\n=== MWPM complementary-gap vs learned referee: surface d={outs[0]['distance']}, "
          f"p={outs[0]['p']} ({outs[0]['detectors']} dets), {len(seeds)} seeds ===")
    print(f"MWPM {outs[0]['mwpm']['ler']} @ {outs[0]['mwpm']['latency_us']}us | "
          f"fast(Conv3d) {outs[0]['fast']['ler']} @ {outs[0]['fast']['latency_us']}us")
    print("per-shot signal cost:", outs[0]["policy_latency_us"])
    print("\nROC-AUC at ranking the fast decoder's errors (mean±std over seeds):")
    for n in names:
        print(f"  {n:<11} {auc_agg[n][0]:.4f} ± {auc_agg[n][1]:.4f}")
    print("\nHybrid LER at escalation fracs (mean±std over seeds):")
    fracs = [c["frac"] for c in outs[0]["curves"]["confidence"]]
    for f in (0.1, 0.2, 0.4):
        if f in fracs:
            j = fracs.index(f)
            row = {n: (float(np.mean([o["curves"][n][j]["ler"] for o in outs])),
                       float(np.std([o["curves"][n][j]["ler"] for o in outs]))) for n in names}
            print(f"  frac={int(f*100)}%: " + "  ".join(
                f"{n} {row[n][0]:.4f}±{row[n][1]:.4f}" for n in names))
    out = {"seeds": list(seeds), "auc_mean_std": auc_agg, "runs": outs}
    fn = os.path.join(RESULTS, "mwpm_gap_frontier.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    try:
        make_plot(out)
    except Exception as e:
        print(f"(plot skipped: {e})")
    return out


def make_plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["confidence", "referee", "mwpm_gap"]
    colors = {"confidence": "#5b8cff", "referee": "#c06bff", "mwpm_gap": "#e08a3a"}
    runs = out["runs"]
    fracs = [c["frac"] for c in runs[0]["curves"]["confidence"]]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    # left: ROC-AUC bars with error bars
    xs = np.arange(len(names))
    means = [out["auc_mean_std"][n][0] for n in names]
    errs = [out["auc_mean_std"][n][1] for n in names]
    a1.bar(xs, means, yerr=errs, color=[colors[n] for n in names], capsize=4, alpha=0.85)
    a1.set_xticks(xs)
    a1.set_xticklabels(names, fontsize=9)
    a1.set_ylabel("ROC-AUC at ranking fast-decoder errors")
    a1.set_ylim(0.5, max(means) + 0.05)
    a1.set_title("Ranking quality (higher better)")
    for i, (m, e) in enumerate(zip(means, errs)):
        a1.text(i, m + e + 0.003, f"{m:.3f}", ha="center", fontsize=8)
    a1.grid(True, axis="y", alpha=0.2)

    # right: escalation curves (LER vs escalation fraction), mean over seeds
    for n in names:
        y = [np.mean([r["curves"][n][j]["ler"] for r in runs]) for j in range(len(fracs))]
        ye = [np.std([r["curves"][n][j]["ler"] for r in runs]) for j in range(len(fracs))]
        a2.errorbar([f * 100 for f in fracs], y, yerr=ye, fmt="o-", color=colors[n],
                    label=n, capsize=3, ms=4)
    a2.axhline(runs[0]["mwpm"]["ler"], ls="--", color="#c0606a", label="MWPM (all-escalate)")
    a2.set_xlabel("escalation fraction (%)")
    a2.set_ylabel("hybrid logical error rate")
    a2.set_title(f"Escalation curves (surface d={runs[0]['distance']}, {len(runs)} seeds)")
    a2.legend(fontsize=8)
    a2.grid(True, alpha=0.2)
    fig.tight_layout()
    png = os.path.join(RESULTS, "mwpm_gap_frontier.png")
    fig.savefig(png, dpi=140)
    print(f"wrote {png}")


if __name__ == "__main__":
    run()
