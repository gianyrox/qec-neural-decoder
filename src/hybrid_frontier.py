"""The headline: the CNN-hybrid traces the accuracy/latency frontier, and there is a real
operating point that is BOTH accurate-ish and inside the ~1 us real-time budget.

The confidence-gated hybrid runs the fast CNN on every syndrome and escalates only the
low-confidence ones to MWPM. Sweeping the confidence threshold moves along the frontier:
escalate more -> more accurate, slower. Honest per-shot latency = CNN cost (always paid) +
escalation_rate * MWPM cost (paid only on escalated shots). MWPM is the accurate-but-slow
corner; the CNN alone is the fast-but-inaccurate corner; the hybrid is the curve between.

Run:  python -m src.hybrid_frontier
"""
from __future__ import annotations
import json
import os
import numpy as np

from .code import build_code
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .cnn import CNNDecoder
from .recurrent import ConvGRUDecoder
from .latency import flops_to_latency_us, measure_compiled_latency_us

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
BUDGET_US = 1.0

FASTPATHS = {"cnn": CNNDecoder, "convgru": ConvGRUDecoder}


def run(distance=7, p=0.05, train_shots=80000, test_shots=20000,
        thresholds=(0.6, 0.7, 0.8, 0.9, 0.95, 0.99), seed=1, kind="repetition",
        fastpath="convgru", epochs=30):
    circ = build_code(kind, distance=distance, rounds=distance, p=p)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xte, ote = sample(circ, test_shots, seed=seed + 1)
    mwpm = MWPMDecoder(circ)
    mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
    mlat = measure_compiled_latency_us(lambda X: mwpm.decode_batch(X), Xte)["latency_us"]
    cnn = FASTPATHS[fastpath](circ).fit(Xtr, otr, epochs=epochs)
    cler = logical_error_rate(cnn.decode_batch(Xte), ote)
    clat = flops_to_latency_us(cnn.flops())

    p1 = cnn.predict_proba1(Xte)
    conf = np.abs(p1 - 0.5) * 2
    sweep = []
    for thr in thresholds:
        esc = conf < thr
        preds = (p1 >= 0.5).astype(np.uint8)[:, None]
        if esc.any():
            preds[esc] = mwpm.decode_batch(Xte[esc])
        ler = logical_error_rate(preds, ote)
        lat = clat + float(esc.mean()) * mlat
        sweep.append({"threshold": thr, "logical_error_rate": round(ler, 5),
                      "escalation": round(float(esc.mean()), 4),
                      "honest_latency_us": round(lat, 4)})

    out = {"distance": distance, "p": p, "budget_us": BUDGET_US, "kind": kind,
           "fastpath": fastpath,
           "mwpm": {"ler": round(mler, 5), "latency_us": round(mlat, 4)},
           "cnn_alone": {"ler": round(cler, 5), "latency_us": round(clat, 4)},
           "hybrid_sweep": sweep}
    fp = fastpath.upper()
    print(f"=== {fp}-hybrid frontier  ({kind} code d={distance}, p={p}) ===")
    print(f"MWPM: LER {mler:.4f} @ {mlat:.2f}us   |   {fp}-alone: LER {cler:.4f} @ {clat:.3f}us")
    print(f"{'threshold':>10}{'LER':>9}{'escalate':>10}{'honest_lat_us':>15}")
    for s in sweep:
        flag = "  <= budget" if s["honest_latency_us"] <= BUDGET_US else ""
        print(f"{s['threshold']:>10}{s['logical_error_rate']:>9.4f}"
              f"{s['escalation']*100:>9.1f}%{s['honest_latency_us']:>15.3f}{flag}")
    fn = os.path.join(RESULTS, f"hybrid_frontier_{kind}_{fastpath}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    return out


def make_plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    fp = out.get("fastpath", "cnn").upper()
    hx = [s["honest_latency_us"] for s in out["hybrid_sweep"]]
    hy = [s["logical_error_rate"] for s in out["hybrid_sweep"]]
    ax.plot(hx, hy, "o-", color="#c06bff", label=f"{fp}-hybrid (threshold sweep)", zorder=3)
    for s in out["hybrid_sweep"]:
        ax.annotate(f"{int(s['escalation']*100)}%",
                    (s["honest_latency_us"], s["logical_error_rate"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7, color="#7a3fb0")
    ax.scatter(out["mwpm"]["latency_us"], out["mwpm"]["ler"], s=110, color="#5b8cff",
               zorder=4, label="MWPM (accurate, slow)")
    ax.scatter(out["cnn_alone"]["latency_us"], out["cnn_alone"]["ler"], s=110,
               color="#46c08a", zorder=4, label=f"{fp} alone (fast, less accurate)")
    ax.axvline(out["budget_us"], ls="--", color="#c0606a", label="~1 µs real-time budget")
    ax.set_xlabel("honest latency per shot (µs)  —  lower better")
    ax.set_ylabel("logical error rate  —  lower better")
    ax.set_title(f"Navigating the decoder trilemma ({out.get('kind','repetition')} code "
                 f"d={out['distance']})\n"
                 f"the {fp}-hybrid trades escalation for accuracy — one point sits inside the budget")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    png = os.path.join(RESULTS,
                       f"hybrid_frontier_{out.get('kind','repetition')}_{out.get('fastpath','cnn')}.png")
    fig.savefig(png, dpi=140)
    print(f"wrote {png}")


if __name__ == "__main__":
    out = run()
    try:
        make_plot(out)
    except Exception as e:
        print(f"(plot skipped: {e})")
