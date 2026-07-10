"""Does the matching-graph GNN close the surface-code gap — especially at d=7, where MWPM
is over budget and the Conv3d fast-path was too weak (FINDINGS §11)?

The GNN's structural bet: its message passing scales with EDGES (sparse, ~linear in
detectors), and it respects the exact code geometry, so it should hold accuracy as the code
grows better than a grid conv. We test it standalone and as a confidence-gated hybrid
fast-path, on the surface code with circuit-level noise, vs the MWPM baseline.

Run:  python -m src.gnn_bench            # d=5 and d=7
"""
from __future__ import annotations
import json
import os
import numpy as np

from .code import build_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .gnn import GNNDecoder
from .latency import flops_to_latency_us, measure_compiled_latency_us

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
BUDGET_US = 1.0


def run(distance=5, p=0.005, train_shots=60000, test_shots=20000, epochs=30,
        hidden=32, layers=4, thresholds=(0.6, 0.7, 0.8, 0.9, 0.95), seed=1):
    circ = build_code("surface", distance=distance, rounds=distance, p=p, circuit_level=True)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xte, ote = sample(circ, test_shots, seed=seed + 1)

    mwpm = MWPMDecoder(circ)
    mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
    mlat = measure_compiled_latency_us(lambda X: mwpm.decode_batch(X), Xte)["latency_us"]

    gnn = GNNDecoder(circ, hidden=hidden, layers=layers).fit(Xtr, otr, epochs=epochs)
    gler = logical_error_rate(gnn.decode_batch(Xte), ote)
    glat = flops_to_latency_us(gnn.flops())

    p1 = gnn.predict_proba1(Xte)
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
                      "honest_latency_us": round(glat + float(esc.mean()) * mlat, 4)})

    out = {"kind": "surface", "noise": "circuit-level", "distance": distance, "p": p,
           "detectors": shape(circ)["num_detectors"], "edges": gnn.E // 2,
           "budget_us": BUDGET_US,
           "mwpm": {"ler": round(mler, 5), "latency_us": round(mlat, 4)},
           "gnn": {"ler": round(gler, 5), "latency_us": round(glat, 4),
                   "params": gnn.param_count(), "hidden": hidden, "layers": layers},
           "gnn_hybrid": sweep}
    print(f"\n=== GNN on surface code d={distance}, p={p} (circuit-level, "
          f"{out['detectors']} detectors, {out['edges']} edges) ===")
    print(f"MWPM: LER {mler:.4f} @ {mlat:.2f}us {'(OVER)' if mlat>1 else '(<=1us)'}   |   "
          f"GNN(H{hidden},L{layers}): LER {gler:.4f} @ {glat:.3f}us  {gnn.param_count()} params")
    print(f"{'threshold':>10}{'LER':>9}{'escalate':>10}{'honest_lat_us':>15}")
    for s in sweep:
        flag = "  <= budget" if s["honest_latency_us"] <= BUDGET_US else ""
        print(f"{s['threshold']:>10}{s['logical_error_rate']:>9.4f}"
              f"{s['escalation']*100:>9.1f}%{s['honest_latency_us']:>15.3f}{flag}")
    fn = os.path.join(RESULTS, f"gnn_surface_d{distance}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    return out


if __name__ == "__main__":
    run(distance=5, p=0.005, hidden=32, layers=4)
    run(distance=7, p=0.005, hidden=24, layers=4, train_shots=50000)
