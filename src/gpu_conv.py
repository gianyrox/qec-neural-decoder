"""GPU Conv3d scaling — the focused version. Does a full-size Conv3d (which the CPU couldn't
train) close the surface-code d=7 frontier, and can we reach d=9?

The GNN was dropped from the GPU sweep: even on GPU my hand-rolled index_add message passing
is too slow to train at scale (real GNN decoders use optimized sparse kernels), and it
already underperforms the Conv3d everywhere (FINDINGS §13). So the GPU budget goes to the
decoder that can actually win. Conv3d standalone + confidence-gated hybrid, circuit-level
noise, at d=5/7/9.

Run:  HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m src.gpu_conv
"""
from __future__ import annotations
import json
import os
import time
import numpy as np

from .code import build_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .conv3d import Conv3dDecoder
from .latency import flops_to_latency_us, measure_compiled_latency_us

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
BUDGET_US = 1.0


def run(distance=7, p=0.005, train_shots=120000, test_shots=30000, epochs=30,
        channels=(16, 32), head=96, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99),
        seed=1):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    circ = build_code("surface", distance=distance, rounds=distance, p=p, circuit_level=True)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xte, ote = sample(circ, test_shots, seed=seed + 1)
    print(f"[d={distance}] {shape(circ)['num_detectors']} dets on {dev}; "
          f"shots={train_shots} ep={epochs} conv={channels} head={head}", flush=True)

    mwpm = MWPMDecoder(circ)
    mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
    mlat = measure_compiled_latency_us(lambda X: mwpm.decode_batch(X), Xte)["latency_us"]
    print(f"[d={distance}] MWPM LER {mler:.4f} @ {mlat:.2f}us; training Conv3d...", flush=True)

    t = time.time()
    c3 = Conv3dDecoder(circ, channels=channels, head=head).fit(Xtr, otr, epochs=epochs)
    train_s = time.time() - t
    p1 = c3.predict_proba1(Xte)
    cler = logical_error_rate((p1 >= 0.5).astype(np.uint8)[:, None], ote)
    clat = flops_to_latency_us(c3.flops())
    print(f"[d={distance}] Conv3d LER {cler:.4f} @ {clat:.3f}us "
          f"({c3.param_count()} params, trained {train_s:.0f}s)", flush=True)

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
                      "honest_latency_us": round(clat + float(esc.mean()) * mlat, 4)})

    out = {"device": dev, "kind": "surface", "noise": "circuit-level",
           "distance": distance, "p": p, "detectors": shape(circ)["num_detectors"],
           "train_shots": train_shots, "epochs": epochs, "budget_us": BUDGET_US,
           "mwpm": {"ler": round(mler, 5), "latency_us": round(mlat, 4)},
           "conv3d": {"ler": round(cler, 5), "latency_us": round(clat, 4),
                      "params": c3.param_count(), "channels": list(channels),
                      "head": head, "train_s": round(train_s, 1)},
           "hybrid": sweep}
    print(f"  {'thr':>6}{'LER':>9}{'esc':>8}{'honest_lat_us':>15}")
    for s in sweep:
        fl = "  <=budget" if s["honest_latency_us"] <= BUDGET_US else ""
        print(f"  {s['threshold']:>6}{s['logical_error_rate']:>9.4f}"
              f"{s['escalation']*100:>7.1f}%{s['honest_latency_us']:>15.3f}{fl}", flush=True)
    fn = os.path.join(RESULTS, f"gpu_conv_d{distance}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}", flush=True)
    return out


if __name__ == "__main__":
    run(distance=7, train_shots=120000, epochs=30)
    run(distance=9, train_shots=120000, epochs=25)
