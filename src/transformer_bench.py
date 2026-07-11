"""Does the AlphaQubit-style transformer decode d=7 better than the Conv3d? (Accuracy test.)

Compares MWPM, Conv3d, and the syndrome Transformer on the surface code with circuit-level
noise, reporting each LER with a 95% Wilson CI and a paired-bootstrap significance test for
Transformer-vs-Conv3d (do the CIs separate, and does the transformer win on resampled shots?).
Honest FLOP latency throughout — the transformer is the accurate-but-slow corner, so this is
an ACCURACY question, decoupled from the 1 us budget.

Run:  HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m src.transformer_bench
"""
from __future__ import annotations
import json
import os
import time
import numpy as np

from .code import build_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder
from .conv3d import Conv3dDecoder
from .transformer import TransformerDecoder
from .latency import flops_to_latency_us, measure_compiled_latency_us
from .stats import ler_ci, fmt_ler, bootstrap_diff

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def run(distance=7, p=0.005, train_shots=120000, test_shots=40000, epochs=30,
        d_model=64, nhead=4, layers=3, ff=128,
        conv_channels=(8, 16), conv_head=48, seed=1):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    circ = build_code("surface", distance=distance, rounds=distance, p=p, circuit_level=True)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xte, ote = sample(circ, test_shots, seed=seed + 1)
    print(f"[d={distance}] {shape(circ)['num_detectors']} dets on {dev}; "
          f"train={train_shots} test={test_shots} ep={epochs}", flush=True)

    mwpm = MWPMDecoder(circ)
    mw_pred = mwpm.decode_batch(Xte)
    mw = ler_ci(mw_pred, ote)
    mw["latency_us"] = round(measure_compiled_latency_us(
        lambda X: mwpm.decode_batch(X), Xte)["latency_us"], 4)
    print(f"[d={distance}] MWPM {fmt_ler(mw)} @ {mw['latency_us']}us", flush=True)

    t = time.time()
    c3 = Conv3dDecoder(circ, channels=conv_channels, head=conv_head).fit(Xtr, otr, epochs=epochs)
    c3_pred = c3.decode_batch(Xte)
    c3 = {**ler_ci(c3_pred, ote), "latency_us": round(flops_to_latency_us(c3.flops()), 4),
          "params": c3.param_count(), "train_s": round(time.time() - t, 1)}
    print(f"[d={distance}] Conv3d {fmt_ler(c3)} @ {c3['latency_us']}us "
          f"({c3['params']}p, {c3['train_s']}s)", flush=True)

    t = time.time()
    tf = TransformerDecoder(circ, d_model=d_model, nhead=nhead, layers=layers, ff=ff)
    tf.fit(Xtr, otr, epochs=epochs)
    tf_pred = tf.decode_batch(Xte)
    tf_flops = tf.flops()
    tf = {**ler_ci(tf_pred, ote), "latency_us": round(flops_to_latency_us(tf_flops), 4),
          "params": tf.param_count(), "flops": tf_flops, "train_s": round(time.time() - t, 1)}
    print(f"[d={distance}] Transformer {fmt_ler(tf)} @ {tf['latency_us']}us "
          f"({tf['params']}p, {tf['train_s']}s)", flush=True)

    # significance: does the transformer beat the conv on the SAME shots?
    sig = bootstrap_diff(tf_pred, c3_pred, ote, reps=2000, seed=0)
    print(f"[d={distance}] Transformer vs Conv3d: delta LER {sig['delta']:+.4f}, "
          f"P(transformer better) = {sig['p_a_better']:.3f}", flush=True)

    out = {"device": dev, "kind": "surface", "noise": "circuit-level", "distance": distance,
           "p": p, "detectors": shape(circ)["num_detectors"], "train_shots": train_shots,
           "test_shots": test_shots, "epochs": epochs,
           "mwpm": mw, "conv3d": c3, "transformer": tf,
           "transformer_vs_conv3d": {k: round(v, 4) for k, v in sig.items()}}
    fn = os.path.join(RESULTS, f"transformer_d{distance}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}", flush=True)
    return out


if __name__ == "__main__":
    run(distance=5, train_shots=100000, epochs=30)
    run(distance=7, train_shots=120000, epochs=30)
