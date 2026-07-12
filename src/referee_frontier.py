"""Deeper referee experiment: structure-aware escalation on the honest LATENCY frontier.

Fast decoder = Conv3d (a STRONG fast-path, unlike the MVP's weak MLP). Three escalation
policies (confidence / flat logistic / structure-aware Conv3d referee) are compared on:
  (a) ROC-AUC at finding the fast decoder's errors,
  (b) the honest accuracy-vs-latency frontier, where the referee's OWN compute is paid on
      every shot: honest_latency = fast_cost + referee_cost + escalation x MWPM_cost.
Multi-seed for error bars. Surface d=5, circuit-level noise.

Run:  HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m src.referee_frontier
"""
from __future__ import annotations
import json
import os
import numpy as np
from sklearn.metrics import roc_auc_score

from .code import build_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .conv3d import Conv3dDecoder
from .referee import ConfidenceReferee, FlatReferee, StructReferee
from .latency import flops_to_latency_us, measure_compiled_latency_us
from .stats import ler_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def _hybrid_ler(p_fast, scores, ote, mwpm, Xte, frac):
    """Escalate the top-`frac` highest-scored shots to MWPM; return (ler, ci_dict)."""
    n = len(p_fast)
    k = int(round(frac * n))
    preds = (p_fast >= 0.5).astype(np.uint8)[:, None]
    if k > 0:
        esc = np.argsort(-scores)[:k]
        preds[esc] = mwpm.decode_batch(Xte[esc])
    ci = ler_ci(preds, ote)
    return ci["ler"], ci


def run_seed(distance=5, p=0.005, train=80000, reftrain=30000, test=30000, seed=1,
             fast_channels=(4, 8), fast_head=32, ref_channels=(4, 8), ref_head=32,
             fracs=(0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)):
    circ = build_code("surface", distance=distance, rounds=distance, p=p, circuit_level=True)
    Xtr, otr = sample(circ, train, seed=seed)
    Xrf, orf = sample(circ, reftrain, seed=seed + 100)
    Xte, ote = sample(circ, test, seed=seed + 200)

    mwpm = MWPMDecoder(circ)
    mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
    mlat = measure_compiled_latency_us(lambda X: mwpm.decode_batch(X), Xte)["latency_us"]

    # STRONG fast decoder
    fast = Conv3dDecoder(circ, channels=fast_channels, head=fast_head, seed=seed).fit(
        Xtr, otr, epochs=25)
    fast_lat = flops_to_latency_us(fast.flops())
    p_fast_rf = fast.predict_proba1(Xrf)
    erred_rf = ((p_fast_rf >= 0.5).astype(np.uint8) != orf[:, 0]).astype(int)
    p_fast_te = fast.predict_proba1(Xte)
    erred_te = ((p_fast_te >= 0.5).astype(np.uint8) != ote[:, 0]).astype(int)
    fast_ler = float(erred_te.mean())

    # referees
    conf = ConfidenceReferee(p_fast_te)
    flat = FlatReferee(seed=seed).fit(Xrf, p_fast_rf, erred_rf)
    struct = StructReferee(circ, channels=ref_channels, head=ref_head, seed=seed).fit(
        Xrf, erred_rf, epochs=20)

    policies = {
        "confidence": (conf.scores(), conf.latency_us()),
        "flat": (flat.scores(Xte, p_fast_te), flat.latency_us()),
        "struct": (struct.scores(Xte), struct.latency_us()),
    }
    # oracle: perfect error ranking (escalate the true errors first)
    oracle_score = erred_te + np.random.default_rng(seed).uniform(0, 1e-6, len(erred_te))

    aucs = {name: float(roc_auc_score(erred_te, s)) for name, (s, _) in policies.items()}

    curves = {}
    for name, (scores, ref_lat) in policies.items():
        pts = []
        for f in fracs:
            ler, ci = _hybrid_ler(p_fast_te, scores, ote, mwpm, Xte, f)
            honest_lat = fast_lat + ref_lat + f * mlat
            pts.append({"frac": f, "ler": round(ler, 5), "lo": ci["lo"], "hi": ci["hi"],
                        "honest_latency_us": round(honest_lat, 4)})
        curves[name] = pts
    # oracle curve (referee cost 0 — it's an upper bound on ranking quality)
    curves["oracle"] = [
        {"frac": f, **dict(zip(("ler",), (_hybrid_ler(p_fast_te, oracle_score, ote, mwpm, Xte, f)[0],))),
         "honest_latency_us": round(fast_lat + f * mlat, 4)} for f in fracs]

    return {"seed": seed, "distance": distance, "p": p, "detectors": shape(circ)["num_detectors"],
            "mwpm": {"ler": round(mler, 5), "latency_us": round(mlat, 4)},
            "fast": {"ler": round(fast_ler, 5), "latency_us": round(fast_lat, 4),
                     "params": fast.param_count()},
            "referee_latency_us": {k: round(v[1], 4) for k, v in policies.items()},
            "auc": aucs, "curves": curves}


def run(seeds=(1, 2, 3), **kw):
    outs = [run_seed(seed=s, **kw) for s in seeds]
    # aggregate AUCs and the LER at a couple of fracs across seeds
    names = ["confidence", "flat", "struct"]
    auc_agg = {n: (float(np.mean([o["auc"][n] for o in outs])),
                   float(np.std([o["auc"][n] for o in outs]))) for n in names}
    print(f"\n=== deeper referee: surface d={outs[0]['distance']}, p={outs[0]['p']} "
          f"({outs[0]['detectors']} dets), {len(seeds)} seeds ===")
    print(f"MWPM {outs[0]['mwpm']['ler']} @ {outs[0]['mwpm']['latency_us']}us | "
          f"fast(Conv3d) {outs[0]['fast']['ler']} @ {outs[0]['fast']['latency_us']}us")
    print("ref latency/shot:", outs[0]['referee_latency_us'])
    print("\nROC-AUC at finding fast-decoder errors (mean±std over seeds):")
    for n in names:
        print(f"  {n:<11} {auc_agg[n][0]:.4f} ± {auc_agg[n][1]:.4f}")
    # LER at matched escalation fracs, mean±std
    print("\nHybrid LER at escalation fracs (mean±std over seeds):")
    fracs = [c["frac"] for c in outs[0]["curves"]["confidence"]]
    for f in (0.1, 0.2):
        if f in fracs:
            j = fracs.index(f)
            row = {n: (float(np.mean([o["curves"][n][j]["ler"] for o in outs])),
                       float(np.std([o["curves"][n][j]["ler"] for o in outs]))) for n in names}
            lat = {n: outs[0]["curves"][n][j]["honest_latency_us"] for n in names}
            print(f"  frac={int(f*100)}%: " + "  ".join(
                f"{n} {row[n][0]:.4f}±{row[n][1]:.4f}@{lat[n]:.2f}us" for n in names))
    out = {"seeds": list(seeds), "auc_mean_std": auc_agg, "runs": outs}
    fn = os.path.join(RESULTS, "referee_frontier.json")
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
    run0 = out["runs"][0]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    colors = {"confidence": "#5b8cff", "flat": "#46c08a", "struct": "#c06bff", "oracle": "#999"}
    for name in ("confidence", "flat", "struct", "oracle"):
        c = run0["curves"][name]
        x = [pt["honest_latency_us"] for pt in c]; y = [pt["ler"] for pt in c]
        ls = "--" if name == "oracle" else "o-"
        ax.plot(x, y, ls, color=colors[name], label=name, zorder=3, ms=4)
    ax.scatter(run0["mwpm"]["latency_us"], run0["mwpm"]["ler"], s=90, color="#c0606a",
               zorder=4, label="MWPM")
    ax.set_xlabel("honest latency per shot (µs) = fast + referee + escalation×MWPM")
    ax.set_ylabel("hybrid logical error rate")
    ax.set_title(f"Escalation policy on the honest latency frontier (surface d={run0['distance']})\n"
                 "does a structure-aware referee beat confidence once its own cost is paid?")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.2)
    fig.tight_layout()
    png = os.path.join(RESULTS, "referee_frontier.png")
    fig.savefig(png, dpi=140)
    print(f"wrote {png}")


if __name__ == "__main__":
    run()
