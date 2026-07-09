"""The headline: put every decoder on ONE accuracy-vs-latency chart, with the 1 us
real-time line drawn. This is the honest frontier most neural-decoder papers omit.

Run:  python -m src.benchmark          # d=7, p=0.05 by default
"""
from __future__ import annotations
import json
import os
import numpy as np

from .code import build_repetition_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .neural import NeuralDecoder, HybridDecoder
from .lookup import LookupDecoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
REALTIME_US = 1.0            # ~1 us syndrome cadence on superconducting hardware


def run(distance=7, p=0.05, train_shots=60000, test_shots=20000, seed=1):
    circ = build_repetition_code(distance=distance, rounds=distance, p=p)
    dtr, otr = sample(circ, train_shots, seed=seed)
    dte, ote = sample(circ, test_shots, seed=seed + 1)

    mwpm = MWPMDecoder(circ)
    neural = NeuralDecoder().fit(dtr, otr)
    lookup = LookupDecoder().fit(dtr, otr)
    hybrid = HybridDecoder(neural, mwpm, confidence_threshold=0.9)

    rows = []
    for name, dec in [("MWPM", mwpm), ("neural (MLP)", neural),
                      ("lookup", lookup), ("hybrid", hybrid)]:
        preds, lat = dec.decode_timed(dte)
        ler = logical_error_rate(preds, ote)
        row = {"decoder": name, "logical_error_rate": round(ler, 5),
               "latency_us_per_shot": round(lat, 3)}
        if name == "hybrid":
            row["escalation_rate"] = round(hybrid.last_escalation_rate, 4)
        if name == "lookup":
            row["table_size"] = lookup.table_size()
        rows.append(row)

    out = {"distance": distance, "p": p, "syndrome_len": shape(circ)["num_detectors"],
           "train_shots": train_shots, "test_shots": test_shots,
           "realtime_budget_us": REALTIME_US, "decoders": rows}
    print(f"=== accuracy vs latency  (repetition code d={distance}, p={p}, "
          f"syndrome_len={out['syndrome_len']}) ===")
    print(f"{'decoder':<14}{'logical err':>13}{'latency us':>13}{'note':>22}")
    for r in rows:
        note = (f"escalate {r['escalation_rate']*100:.1f}%" if "escalation_rate" in r
                else (f"table {r['table_size']}" if "table_size" in r else ""))
        flag = "  <-- > 1us" if r["latency_us_per_shot"] > REALTIME_US else ""
        print(f"{r['decoder']:<14}{r['logical_error_rate']:>13.5f}"
              f"{r['latency_us_per_shot']:>13.3f}{note:>22}{flag}")
    with open(os.path.join(RESULTS, "frontier.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {RESULTS}/frontier.json")
    return out


def make_plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"MWPM": "#5b8cff", "neural (MLP)": "#46c08a",
              "lookup": "#e0b450", "hybrid": "#c06bff"}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for r in out["decoders"]:
        ax.scatter(r["latency_us_per_shot"], r["logical_error_rate"], s=90,
                   color=colors.get(r["decoder"], "#888"), zorder=3, label=r["decoder"])
        ax.annotate(r["decoder"], (r["latency_us_per_shot"], r["logical_error_rate"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.axvline(out["realtime_budget_us"], ls="--", color="#c0606a",
               label=f"~{out['realtime_budget_us']} us real-time budget")
    ax.set_xscale("log")
    ax.set_xlabel("decode latency (us / shot)  — lower is better")
    ax.set_ylabel("logical error rate  — lower is better")
    ax.set_title(f"Decoder accuracy vs latency  (repetition code d={out['distance']}, p={out['p']})")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    png = os.path.join(RESULTS, "frontier.png")
    fig.savefig(png, dpi=140)
    print(f"wrote {png}")


if __name__ == "__main__":
    out = run()
    try:
        make_plot(out)
    except Exception as e:
        print(f"(plot skipped: {e})")
