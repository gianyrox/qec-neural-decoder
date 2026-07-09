"""Honest latency accounting for the trilemma.

The problem with wall-clock timing: an sklearn `.predict()` is dominated by Python and
framework overhead (tens of microseconds of it), which has nothing to do with the real
cost of a decoder deployed on an FPGA/ASIC in the QEC control loop. Comparing that
against PyMatching's compiled C++ time is apples-to-oranges and would make the trilemma
plot meaningless.

So we report each decoder on the cost model that reflects how it would actually run:

  NEURAL  -> INTRINSIC COMPUTE (FLOPs). A trained MLP forward pass is a fixed sequence of
             dense matrix-vector products; its FLOP count is exact and independent of any
             framework. Convert to a latency estimate at a stated hardware throughput.
             This is what a real FPGA/ASIC neural decoder is bounded by.

  MWPM    -> MEASURED COMPILED TIME. PyMatching is optimised C++; its per-shot decode time
             is a fair, real number — and crucially it GROWS with code distance (bigger
             matching graph). We measure it on a large warm batch to amortise call overhead.

  LOOKUP  -> a single hashed memory access: intrinsically ~constant time, but memory-BOUND
             (table size explodes with distance), so we report its table size, not FLOPs.

The honest trilemma then reads: MWPM is accurate but its latency grows with distance; a
small neural decoder's latency is tiny and flat, but its accuracy degrades with distance.
Both statements are on their own correct cost model, and we say which is which.

Throughput assumption (documented, adjustable): a modern FPGA/ASIC sustaining ~1e12
FLOP/s (1 TFLOP/s) of low-precision MACs — conservative for a tiny decoder net. Halve or
10x it and the neural latency scales linearly; the qualitative picture (flat vs growing)
does not change.
"""
from __future__ import annotations
import time
import numpy as np

THROUGHPUT_FLOPS = 1e12          # 1 TFLOP/s reference hardware (stated assumption)


def mlp_flops(clf) -> int:
    """Exact forward-pass FLOPs of a trained sklearn MLPClassifier: for each dense layer
    (a -> b) a matrix-vector product is 2*a*b (one multiply + one add per weight)."""
    sizes = [clf.n_features_in_] + list(clf.hidden_layer_sizes) + [clf.n_outputs_]
    return int(sum(2 * a * b for a, b in zip(sizes[:-1], sizes[1:])))


def flops_to_latency_us(flops: int, throughput=THROUGHPUT_FLOPS) -> float:
    """Intrinsic single-inference latency in microseconds at the stated throughput."""
    return flops / throughput * 1e6


def neural_latency_us(clf) -> dict:
    """FLOP-based intrinsic latency for a trained MLP decoder."""
    f = mlp_flops(clf)
    return {"kind": "flop_estimate", "flops": f,
            "latency_us": round(flops_to_latency_us(f), 4)}


def measure_compiled_latency_us(decode_fn, X, warmup=1) -> dict:
    """Fair wall-clock per-shot latency of a compiled decoder (MWPM), amortised over a
    large warm batch to remove one-time call overhead."""
    for _ in range(warmup):
        decode_fn(X[: min(256, len(X))])
    t0 = time.perf_counter()
    decode_fn(X)
    dt = time.perf_counter() - t0
    return {"kind": "measured_compiled", "latency_us": round(dt / len(X) * 1e6, 4)}
