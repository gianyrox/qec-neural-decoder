"""Statistical rigor for logical-error-rate estimates.

A logical error rate measured over N test shots is a Bernoulli proportion: p̂ = k/N. Quoting
p̂ alone is not enough — with N=20,000 shots a p̂ of 0.010 has a 95% CI of roughly
[0.0087, 0.0115], and two decoders whose intervals overlap are not distinguishable at that
sample size. This module gives the tools to report LER honestly:

  wilson_interval : 95% CI for a Bernoulli proportion (Wilson score — correct in the tails
                    and for small k, unlike the naive normal approximation).
  ler_ci          : LER point estimate + CI from predictions vs observables.
  shots_for_precision : how many shots you need to resolve a target LER to a relative width.
  bootstrap_diff  : bootstrap p-value that decoder A beats decoder B on the same shots
                    (paired — the shots are identical, so we resample shot indices).

Every headline number in this project should be quoted as p̂ [lo, hi], and any "A beats B"
claim should clear a significance check, not just a point-estimate gap.
"""
from __future__ import annotations
import numpy as np


def wilson_interval(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for k successes in n Bernoulli trials. Returns (lo, hi)."""
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (phat + z2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(phat * (1 - phat) / n + z2 / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def ler_ci(predictions: np.ndarray, observables: np.ndarray, z: float = 1.96):
    """Logical error rate with a 95% Wilson CI. A shot is an error iff ANY observable is wrong.
    Returns dict {ler, lo, hi, n, errors}."""
    wrong = (predictions != observables).any(axis=1)
    k, n = int(wrong.sum()), int(len(wrong))
    lo, hi = wilson_interval(k, n, z)
    return {"ler": k / n if n else float("nan"), "lo": round(lo, 6), "hi": round(hi, 6),
            "n": n, "errors": k}


def fmt_ler(ci: dict) -> str:
    """Compact 'p̂ [lo, hi]' string for tables."""
    return f"{ci['ler']:.4f} [{ci['lo']:.4f}, {ci['hi']:.4f}]"


def shots_for_precision(target_ler: float, rel_width: float = 0.1, z: float = 1.96) -> int:
    """Shots needed so the 95% CI half-width is rel_width * target_ler (normal approx)."""
    if target_ler <= 0:
        return 0
    return int(np.ceil(z * z * (1 - target_ler) / (target_ler * rel_width * rel_width)))


def bootstrap_diff(pred_a, pred_b, observables, reps: int = 2000, seed: int = 0):
    """Paired bootstrap over shots: P(A's LER < B's LER). The shots are identical for both
    decoders, so we resample shot indices and recompute both LERs on each resample.
    Returns {ler_a, ler_b, delta, p_a_better} where p_a_better is the fraction of resamples
    in which A had the lower LER (a one-sided significance signal)."""
    wa = (pred_a != observables).any(axis=1).astype(np.float64)
    wb = (pred_b != observables).any(axis=1).astype(np.float64)
    n = len(wa)
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        if wa[idx].mean() < wb[idx].mean():
            wins += 1
    return {"ler_a": float(wa.mean()), "ler_b": float(wb.mean()),
            "delta": float(wa.mean() - wb.mean()), "p_a_better": wins / reps}
