"""Head-to-head of the structure-aware fast-paths against MWPM, on both codes.

Compares the accuracy/latency of every learned architecture we've built —
  MLP     : flat, no structure
  CNN     : spatial weight-sharing (2-D conv over the grid)
  GRU     : temporal weight-sharing (recurrent over rounds)
  ConvGRU : both — per-round conv then recurrent core (AlphaQubit-lite)
against the MWPM baseline, using the honest latency methodology (FLOP-intrinsic for the
nets, measured compiled C++ for MWPM). Writes results/deep_bench_{kind}_d{d}.json.

Run:  python -m src.deep_bench
"""
from __future__ import annotations
import json
import os
import numpy as np

from .code import build_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate
from .neural import NeuralDecoder
from .cnn import CNNDecoder
from .recurrent import GRUDecoder, ConvGRUDecoder
from .latency import (measure_compiled_latency_us, flops_to_latency_us,
                      neural_latency_us)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
BUDGET_US = 1.0


def run(kind="repetition", distance=7, p=None, train_shots=60000, test_shots=20000,
        epochs=30, seed=1):
    if p is None:
        p = 0.05 if kind == "repetition" else 0.01
    circ = build_code(kind, distance=distance, rounds=distance, p=p)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xte, ote = sample(circ, test_shots, seed=seed + 1)
    rows = []

    def add(name, ler, lat, params, note=""):
        rows.append({"decoder": name, "logical_error_rate": round(float(ler), 5),
                     "latency_us": round(float(lat), 4),
                     "params": params, "note": note})

    mw = MWPMDecoder(circ)
    add("MWPM", logical_error_rate(mw.decode_batch(Xte), ote),
        measure_compiled_latency_us(lambda X: mw.decode_batch(X), Xte)["latency_us"],
        None, "algorithmic baseline")

    ml = NeuralDecoder(hidden=(64, 64)).fit(Xtr, otr)
    add("MLP", logical_error_rate(ml.decode_batch(Xte), ote),
        neural_latency_us(ml.clf)["latency_us"], None, "flat, no structure")

    cn = CNNDecoder(circ).fit(Xtr, otr, epochs=epochs)
    add("CNN", logical_error_rate(cn.decode_batch(Xte), ote),
        flops_to_latency_us(cn.flops()), cn.param_count(), "spatial conv")

    gr = GRUDecoder(circ, hidden=64).fit(Xtr, otr, epochs=epochs)
    add("GRU", logical_error_rate(gr.decode_batch(Xte), ote),
        flops_to_latency_us(gr.flops()), gr.param_count(), "recurrent over rounds")

    cg = ConvGRUDecoder(circ, conv_channels=16, hidden=64).fit(Xtr, otr, epochs=epochs)
    add("ConvGRU", logical_error_rate(cg.decode_batch(Xte), ote),
        flops_to_latency_us(cg.flops()), cg.param_count(), "conv+recurrent (AlphaQubit-lite)")

    out = {"kind": kind, "distance": distance, "p": p,
           "detectors": shape(circ)["num_detectors"],
           "train_shots": train_shots, "test_shots": test_shots,
           "budget_us": BUDGET_US, "decoders": rows}
    print(f"\n=== deep bench  ({kind} code d={distance}, p={p}, "
          f"{out['detectors']} detectors) ===")
    print(f"{'decoder':<10}{'LER':>9}{'latency_us':>12}{'params':>9}   note")
    for r in sorted(rows, key=lambda r: r["logical_error_rate"]):
        pr = r["params"] if r["params"] is not None else "-"
        bud = " <=1us" if r["latency_us"] <= BUDGET_US else " OVER"
        print(f"{r['decoder']:<10}{r['logical_error_rate']:>9.4f}"
              f"{r['latency_us']:>12.3f}{str(pr):>9}  {bud}  {r['note']}")
    fn = os.path.join(RESULTS, f"deep_bench_{kind}_d{distance}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    return out


if __name__ == "__main__":
    run("repetition", 7)
    run("surface", 5)
