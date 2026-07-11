"""GPU scaling run — does more model + more data (now that we have a real GPU) close the
surface-code d=7 frontier, and can we reach d=9 at all?

On CPU the fast-path had to stay tiny (Conv3d channels (2,4)), which was too weak at d=7
(FINDINGS §11) — and a proper GNN was untrainable. With the RX 7600 (ROCm) we can train
larger nets on more shots for more epochs. This runs the two structure-aware decoders at
full size on the surface code with circuit-level noise, standalone + confidence-gated
hybrid, at d=7 and d=9.

Run (needs the ROCm venv + gfx override):
  HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m src.gpu_scale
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
from .gnn import GNNDecoder
from .latency import flops_to_latency_us, measure_compiled_latency_us

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
BUDGET_US = 1.0


def _hybrid(fast_p1, mwpm, Xte, ote, fast_lat, mwpm_lat, thresholds):
    conf = np.abs(fast_p1 - 0.5) * 2
    out = []
    for thr in thresholds:
        esc = conf < thr
        preds = (fast_p1 >= 0.5).astype(np.uint8)[:, None]
        if esc.any():
            preds[esc] = mwpm.decode_batch(Xte[esc])
        out.append({"threshold": thr,
                    "logical_error_rate": round(logical_error_rate(preds, ote), 5),
                    "escalation": round(float(esc.mean()), 4),
                    "honest_latency_us": round(fast_lat + float(esc.mean()) * mwpm_lat, 4)})
    return out


def run(distance=7, p=0.005, train_shots=200000, test_shots=40000, epochs=40,
        conv_channels=(16, 32), conv_head=128, gnn_hidden=64, gnn_layers=6,
        thresholds=(0.6, 0.7, 0.8, 0.9, 0.95, 0.99), seed=1):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    circ = build_code("surface", distance=distance, rounds=distance, p=p, circuit_level=True)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xte, ote = sample(circ, test_shots, seed=seed + 1)

    print(f"[d={distance}] {shape(circ)['num_detectors']} dets on {dev}; "
          f"train_shots={train_shots} epochs={epochs}", flush=True)
    mwpm = MWPMDecoder(circ)
    mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
    mlat = measure_compiled_latency_us(lambda X: mwpm.decode_batch(X), Xte)["latency_us"]
    print(f"[d={distance}] MWPM done: LER {mler:.4f} @ {mlat:.2f}us; training Conv3d...",
          flush=True)

    t = time.time()
    c3 = Conv3dDecoder(circ, channels=conv_channels, head=conv_head).fit(
        Xtr, otr, epochs=epochs)
    c3_train = time.time() - t
    print(f"[d={distance}] Conv3d trained in {c3_train:.0f}s; training GNN...", flush=True)
    c3_p1 = c3.predict_proba1(Xte)
    c3ler = logical_error_rate((c3_p1 >= 0.5).astype(np.uint8)[:, None], ote)
    c3lat = flops_to_latency_us(c3.flops())
    c3_hy = _hybrid(c3_p1, mwpm, Xte, ote, c3lat, mlat, thresholds)

    t = time.time()
    gnn = GNNDecoder(circ, hidden=gnn_hidden, layers=gnn_layers).fit(Xtr, otr, epochs=epochs)
    gnn_train = time.time() - t
    g_p1 = gnn.predict_proba1(Xte)
    gler = logical_error_rate((g_p1 >= 0.5).astype(np.uint8)[:, None], ote)
    glat = flops_to_latency_us(gnn.flops())
    g_hy = _hybrid(g_p1, mwpm, Xte, ote, glat, mlat, thresholds)

    out = {"device": dev, "kind": "surface", "noise": "circuit-level",
           "distance": distance, "p": p, "detectors": shape(circ)["num_detectors"],
           "edges": gnn.E // 2, "train_shots": train_shots, "budget_us": BUDGET_US,
           "mwpm": {"ler": round(mler, 5), "latency_us": round(mlat, 4)},
           "conv3d": {"ler": round(c3ler, 5), "latency_us": round(c3lat, 4),
                      "params": c3.param_count(), "channels": conv_channels,
                      "head": conv_head, "train_s": round(c3_train, 1), "hybrid": c3_hy},
           "gnn": {"ler": round(gler, 5), "latency_us": round(glat, 4),
                   "params": gnn.param_count(), "hidden": gnn_hidden,
                   "layers": gnn_layers, "train_s": round(gnn_train, 1), "hybrid": g_hy}}

    def show(name, d):
        print(f"\n{name}: LER {d['ler']:.4f} @ {d['latency_us']:.3f}us  "
              f"{d['params']} params  (train {d['train_s']}s)  "
              f"{'<=1us' if d['latency_us']<=1 else 'OVER'}")
        print(f"  {'thr':>6}{'LER':>9}{'esc':>8}{'lat_us':>10}")
        for s in d["hybrid"]:
            fl = " <=bud" if s["honest_latency_us"] <= BUDGET_US else ""
            print(f"  {s['threshold']:>6}{s['logical_error_rate']:>9.4f}"
                  f"{s['escalation']*100:>7.1f}%{s['honest_latency_us']:>10.3f}{fl}")

    print(f"\n=== GPU scale: surface d={distance}, p={p} circuit-level "
          f"({out['detectors']} dets, {out['edges']} edges) on {dev} ===")
    print(f"MWPM: LER {mler:.4f} @ {mlat:.2f}us  {'OVER' if mlat>1 else '<=1us'}")
    show("Conv3d", out["conv3d"]); show("GNN", out["gnn"])
    fn = os.path.join(RESULTS, f"gpu_scale_d{distance}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    return out


if __name__ == "__main__":
    # GPU-appropriate sizes: enough model+data to test the d=7 frontier without OOM/hours.
    run(distance=7, train_shots=100000, test_shots=30000, epochs=30,
        conv_channels=(16, 32), conv_head=96, gnn_hidden=48, gnn_layers=5)
    run(distance=9, train_shots=100000, test_shots=30000, epochs=25,
        conv_channels=(16, 32), conv_head=96, gnn_hidden=48, gnn_layers=6)
