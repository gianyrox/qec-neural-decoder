"""Does an EXACT 2D-structure decoder (Conv3d over the real (x,y,t) lattice) close the
surface-code gap that the flattened-space CNN/ConvGRU left open (FINDINGS §8-§10)?

Compares, on the surface code, honest latency throughout:
  MWPM     : exact baseline
  ConvGRU  : flattened-space conv + recurrent (prior best learned)
  Conv3d   : real (x,y,t) lattice conv (this file's point)
and then runs the Conv3d as a confidence-gated hybrid fast-path.

Run:  python -m src.surface_deep
"""
from __future__ import annotations
import json
import os
import numpy as np

from .code import build_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .recurrent import ConvGRUDecoder
from .conv3d import Conv3dDecoder
from .latency import flops_to_latency_us, measure_compiled_latency_us

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
BUDGET_US = 1.0


def run(distance=5, p=0.01, train_shots=80000, test_shots=20000, epochs=30,
        thresholds=(0.8, 0.9, 0.95, 0.99), seed=1, channels=(4, 8), head=48):
    circ = build_code("surface", distance=distance, rounds=distance, p=p)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xte, ote = sample(circ, test_shots, seed=seed + 1)

    mwpm = MWPMDecoder(circ)
    mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
    mlat = measure_compiled_latency_us(lambda X: mwpm.decode_batch(X), Xte)["latency_us"]

    cg = ConvGRUDecoder(circ, conv_channels=16, hidden=64).fit(Xtr, otr, epochs=epochs)
    cgler = logical_error_rate(cg.decode_batch(Xte), ote)
    cglat = flops_to_latency_us(cg.flops())

    c3 = Conv3dDecoder(circ, channels=channels, head=head).fit(Xtr, otr, epochs=epochs)
    c3ler = logical_error_rate(c3.decode_batch(Xte), ote)
    c3lat = flops_to_latency_us(c3.flops())

    # Conv3d as the hybrid fast-path
    p1 = c3.predict_proba1(Xte)
    conf = np.abs(p1 - 0.5) * 2
    sweep = []
    for thr in thresholds:
        esc = conf < thr
        preds = (p1 >= 0.5).astype(np.uint8)[:, None]
        if esc.any():
            preds[esc] = mwpm.decode_batch(Xte[esc])
        sweep.append({"threshold": thr,
                      "logical_error_rate": round(logical_error_rate(preds, ote), 5),
                      "escalation": round(float(esc.mean()), 4),
                      "honest_latency_us": round(c3lat + float(esc.mean()) * mlat, 4)})

    out = {"kind": "surface", "distance": distance, "p": p, "budget_us": BUDGET_US,
           "detectors": shape(circ)["num_detectors"],
           "mwpm": {"ler": round(mler, 5), "latency_us": round(mlat, 4)},
           "convgru": {"ler": round(cgler, 5), "latency_us": round(cglat, 4),
                       "params": cg.param_count()},
           "conv3d": {"ler": round(c3ler, 5), "latency_us": round(c3lat, 4),
                      "params": c3.param_count()},
           "conv3d_hybrid": sweep}

    print(f"=== surface code d={distance}, p={p} ({out['detectors']} detectors) ===")
    print(f"{'decoder':<16}{'LER':>9}{'latency_us':>12}{'params':>9}  budget")
    print(f"{'MWPM':<16}{mler:>9.4f}{mlat:>12.3f}{'-':>9}  {'<=1us' if mlat<=1 else 'OVER'}")
    print(f"{'ConvGRU(flat)':<16}{cgler:>9.4f}{cglat:>12.3f}{cg.param_count():>9}  "
          f"{'<=1us' if cglat<=1 else 'OVER'}")
    print(f"{'Conv3d(x,y,t)':<16}{c3ler:>9.4f}{c3lat:>12.3f}{c3.param_count():>9}  "
          f"{'<=1us' if c3lat<=1 else 'OVER'}")
    print(f"\n-- Conv3d-hybrid frontier --")
    print(f"{'threshold':>10}{'LER':>9}{'escalate':>10}{'honest_lat_us':>15}")
    for s in sweep:
        flag = "  <= budget" if s["honest_latency_us"] <= BUDGET_US else ""
        print(f"{s['threshold']:>10}{s['logical_error_rate']:>9.4f}"
              f"{s['escalation']*100:>9.1f}%{s['honest_latency_us']:>15.3f}{flag}")

    fn = os.path.join(RESULTS, f"surface_deep_d{distance}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    return out


if __name__ == "__main__":
    run()
