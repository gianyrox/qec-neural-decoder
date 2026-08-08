"""Validation gates for the surface-code Union-Find decoder (run BEFORE trusting anything).

Gates (task spec):
  (a) UF LER within ~2x of MWPM at d=3 and d=5 (an approximate near-linear decoder is
      ~1.5-2x MWPM; 5x+ worse or ~0.5 random => the decoder is WRONG).
  (b) UF agrees with MWPM on a high fraction of shots (>90%).
  (c) LER improves with distance (d=3 worse than d=5) below threshold.

Also prints per-shot latency r = UF/MWPM at d=5,7,9 as an early signal on the crux.
"""
from __future__ import annotations
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for pth in (ROOT, HERE):
    if pth not in sys.path:
        sys.path.insert(0, pth)

from src.code import build_code
from src.simulate import sample
from src.mwpm import MWPMDecoder
from src.stats import wilson_interval
from surface_uf import SurfaceUnionFindDecoder


def ler_ci(pred, truth):
    wrong = (pred.reshape(-1) != truth.reshape(-1))
    k, n = int(wrong.sum()), int(len(wrong))
    lo, hi = wilson_interval(k, n)
    return {"ler": k / n, "lo": lo, "hi": hi, "n": n, "errors": k}


def measure_median(fn, X, reps=7, warmup=2):
    for _ in range(warmup):
        fn(X[: min(256, len(X))])
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(X)
        out.append((time.perf_counter() - t0) / len(X) * 1e6)
    return float(np.median(out))


def main():
    p = float(os.environ.get("SURF_P", "0.005"))
    shots = int(os.environ.get("SURF_SHOTS", "40000"))
    print(f"# Surface-code UF validation | circuit-level p={p} | {shots} shots/dist\n")

    ler_by_d = {}
    for d in (3, 5, 7, 9):
        circ = build_code("surface", distance=d, p=p, circuit_level=True)
        det, obs = sample(circ, shots, seed=7)
        truth = obs[:, 0].astype(np.uint8)

        mwpm = MWPMDecoder(circ)
        mwpm_pred = mwpm.decode_batch(det)[:, 0]

        uf = SurfaceUnionFindDecoder(circ)
        uf.warmup(det)
        uf_pred, uf_diff = uf.decode_batch(det)
        uf_pred = uf_pred[:, 0]

        agree = float((uf_pred == mwpm_pred).mean())
        lu = ler_ci(uf_pred, truth)
        lm = ler_ci(mwpm_pred, truth)
        ratio = lu["ler"] / lm["ler"] if lm["ler"] > 0 else float("inf")
        ler_by_d[d] = lu["ler"]

        print(f"d={d}: n_det={uf.n} Ntot={uf.Ntot} E={uf.E} "
              f"mean_defects={det.sum(1).mean():.1f}")
        print(f"   MWPM LER = {lm['ler']:.4f} [{lm['lo']:.4f},{lm['hi']:.4f}]")
        print(f"   UF   LER = {lu['ler']:.4f} [{lu['lo']:.4f},{lu['hi']:.4f}]  "
              f"(UF/MWPM = {ratio:.2f}x)")
        print(f"   shot-agreement UF vs MWPM = {agree*100:.2f}%")

        if d in (5, 7, 9):
            mwpm_us = measure_median(mwpm.decode_batch, det)
            uf_us = measure_median(uf.decode_batch, det)
            print(f"   latency: UF={uf_us:.2f}us  MWPM={mwpm_us:.2f}us  "
                  f"r=UF/MWPM={uf_us/mwpm_us:.2f}")
        print()

    # ---- gate checks ----
    print("=" * 60)
    print("GATE (c) LER improves with distance (below threshold):")
    order_ok = ler_by_d[3] > ler_by_d[5] > ler_by_d[7] > ler_by_d[9]
    print(f"   d3={ler_by_d[3]:.4f} > d5={ler_by_d[5]:.4f} > "
          f"d7={ler_by_d[7]:.4f} > d9={ler_by_d[9]:.4f}  -> "
          f"{'PASS' if order_ok else 'CHECK'}")


if __name__ == "__main__":
    main()
