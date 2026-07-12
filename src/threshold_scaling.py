"""Finite-size scaling collapse for the surface-code threshold (hardening task 1).

The crude estimator in `src/threshold.py` finds `p_th` by minimizing the spread of the LER
curves across distances — the eyeball crossing, quantified. That gives no error bar and no
critical exponent. This module does the standard thing instead: fit the finite-size scaling
collapse

        LER(p, d)  =  F( (p - p_th) * d^(1/nu) )

with F a low-order polynomial (quadratic by default), extracting BOTH the threshold `p_th`
and the correlation-length critical exponent `nu`, each with a bootstrap uncertainty. Near the
threshold every distance's LER curve, replotted against the rescaled variable
`x = (p - p_th) * d^(1/nu)`, collapses onto one universal curve F(x); the (p_th, nu) that make
that collapse tightest are the physical values (Wang, Harrington & Preskill 2003; Harrington
thesis). We restrict `p` to a window around the crossing where the single-parameter scaling
ansatz holds.

Uncertainty: parametric bootstrap. At each (d, p) we have k logical errors out of n shots
(pooled over seeds). We resample k* ~ Binomial(n, k/n), refit (p_th, nu, F), and take the std
over bootstrap replicas. This propagates shot noise into the threshold and exponent.

Surface code, circuit-level noise, MWPM (so the crossing reflects the code, not a decoder
artefact). Compare `p_th` to the literature circuit-level rotated-surface-code band 0.5-0.7%.

Run:  OMP_NUM_THREADS=4 python -m src.threshold_scaling
"""
from __future__ import annotations
import json
import os
import numpy as np
from scipy.optimize import minimize

from .code import build_code
from .simulate import sample
from .mwpm import MWPMDecoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

# window bracketing the circuit-level crossing (near ~0.6-0.7%), dense enough to resolve curvature
DEFAULT_PS = [0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011, 0.012, 0.013]


def collect_counts(distances=(3, 5, 7), ps=None, shots=20000, seeds=(1, 2, 3, 4, 5)):
    """Decode with MWPM and return per-(d,p) pooled logical-error counts k and totals n."""
    ps = list(ps or DEFAULT_PS)
    K = {d: np.zeros(len(ps), dtype=np.int64) for d in distances}
    N = {d: np.zeros(len(ps), dtype=np.int64) for d in distances}
    for d in distances:
        for j, p in enumerate(ps):
            circ = build_code("surface", distance=d, rounds=d, p=p, circuit_level=True)
            dec = MWPMDecoder(circ)
            for s in seeds:
                det, obs = sample(circ, shots, seed=int(s) * 1000 + d)
                pred = dec.decode_batch(det)
                wrong = (pred != obs).any(axis=1)
                K[d][j] += int(wrong.sum())
                N[d][j] += int(len(wrong))
    return ps, distances, K, N


def _collapse_residual(params, ps, distances, ler, order):
    """SSR of the polynomial collapse for given (p_th, inv_nu). F fitted by linear LSQ."""
    p_th, inv_nu = params
    if inv_nu <= 0:
        return 1e9
    xs, ys = [], []
    for d in distances:
        x = (np.asarray(ps) - p_th) * (d ** inv_nu)
        xs.append(x)
        ys.append(ler[d])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    # design matrix for a degree-`order` polynomial in x
    A = np.vstack([x ** k for k in range(order + 1)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    return float(np.sum((y - pred) ** 2))


def fit_collapse(ps, distances, ler, order=2, p0=0.006):
    """Fit (p_th, nu) minimizing the collapse residual. `ler` is dict d -> array over ps."""
    best = None
    for pth0 in np.linspace(min(ps) + 1e-4, max(ps) - 1e-4, 9):
        for innu0 in (0.4, 0.6, 0.8, 1.0, 1.3):
            r = minimize(_collapse_residual, x0=[pth0, innu0],
                         args=(ps, distances, ler, order), method="Nelder-Mead",
                         options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 4000})
            if best is None or r.fun < best.fun:
                best = r
    p_th, inv_nu = best.x
    return {"p_th": float(p_th), "inv_nu": float(inv_nu), "nu": float(1.0 / inv_nu),
            "ssr": float(best.fun), "order": order}


def run(shots=20000, seeds=(1, 2, 3, 4, 5), order=2, boot=300, ps=None,
        distances=(3, 5, 7), seed_boot=0):
    ps, distances, K, N = collect_counts(distances, ps, shots, seeds)
    ler = {d: (K[d] / N[d]) for d in distances}
    point = fit_collapse(ps, distances, ler, order=order)

    # parametric bootstrap over shot noise
    rng = np.random.default_rng(seed_boot)
    pths, nus = [], []
    for _ in range(boot):
        ler_b = {d: rng.binomial(N[d], K[d] / N[d]) / N[d] for d in distances}
        # local refit seeded at the point estimate (bootstrap measures the spread)
        r = minimize(_collapse_residual, x0=[point["p_th"], point["inv_nu"]],
                     args=(ps, distances, ler_b, order), method="Nelder-Mead",
                     options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 3000})
        pths.append(float(r.x[0]))
        nus.append(float(1.0 / r.x[1]) if r.x[1] > 0 else np.nan)
    pths = np.array(pths)
    nus = np.array(nus[:])
    nus = nus[np.isfinite(nus)]

    out = {
        "kind": "surface", "noise": "circuit-level", "decoder": "MWPM",
        "shots_per_seed": shots, "seeds": list(seeds), "ps": ps,
        "distances": list(distances), "order": order, "bootstrap": boot,
        "counts": {str(d): {"k": K[d].tolist(), "n": N[d].tolist(),
                            "ler": [round(v, 6) for v in ler[d].tolist()]} for d in distances},
        "p_th": round(point["p_th"], 6),
        "p_th_err": round(float(np.std(pths)), 6),
        "p_th_ci": [round(float(np.percentile(pths, 2.5)), 6),
                    round(float(np.percentile(pths, 97.5)), 6)],
        "nu": round(point["nu"], 4),
        "nu_err": round(float(np.std(nus)), 4),
        "nu_ci": [round(float(np.percentile(nus, 2.5)), 4),
                  round(float(np.percentile(nus, 97.5)), 4)],
        "ssr": point["ssr"],
    }
    print("\n=== surface-code finite-size scaling collapse (circuit-level, MWPM) ===")
    print(f"shots/seed={shots}  seeds={list(seeds)}  ps={ps}")
    print(f"p_th = {out['p_th']*100:.3f}%  ± {out['p_th_err']*100:.3f}%  "
          f"(95% CI [{out['p_th_ci'][0]*100:.3f}, {out['p_th_ci'][1]*100:.3f}]%)")
    print(f"nu   = {out['nu']:.3f}  ± {out['nu_err']:.3f}  "
          f"(95% CI [{out['nu_ci'][0]:.3f}, {out['nu_ci'][1]:.3f}])")
    print(f"literature circuit-level rotated-surface band: 0.5-0.7%  "
          f"-> {'IN band' if 0.005 <= out['p_th'] <= 0.007 else 'OUTSIDE band'}")
    fn = os.path.join(RESULTS, "threshold_scaling_surface.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    try:
        make_plot(out)
    except Exception as e:
        print(f"(plot skipped: {e})")
    return out


def make_plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps = np.array(out["ps"])
    distances = out["distances"]
    inv_nu = 1.0 / out["nu"]
    p_th = out["p_th"]
    colors = ["#5b8cff", "#c06bff", "#46c08a", "#e08a3a"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    # left: raw LER vs p with the fitted threshold
    for k, d in enumerate(distances):
        ler = out["counts"][str(d)]["ler"]
        a1.plot(ps * 100, ler, "o-", color=colors[k % len(colors)], label=f"d = {d}")
    a1.axvline(p_th * 100, ls="--", color="#c0606a",
               label=f"$p_{{th}}$ = {p_th*100:.2f}% ± {out['p_th_err']*100:.2f}%")
    a1.set_xlabel("physical error rate  p  (%)  — circuit-level")
    a1.set_ylabel("logical error rate")
    a1.set_title("Threshold crossing")
    a1.legend(fontsize=8)
    a1.grid(True, alpha=0.2)

    # right: the collapse — LER vs rescaled x
    for k, d in enumerate(distances):
        ler = np.array(out["counts"][str(d)]["ler"])
        x = (ps - p_th) * (d ** inv_nu)
        a2.plot(x, ler, "o", color=colors[k % len(colors)], label=f"d = {d}")
    # universal curve
    allx, ally = [], []
    for d in distances:
        allx.append((ps - p_th) * (d ** inv_nu))
        ally.append(np.array(out["counts"][str(d)]["ler"]))
    allx = np.concatenate(allx)
    ally = np.concatenate(ally)
    A = np.vstack([allx ** j for j in range(out["order"] + 1)]).T
    coef = np.linalg.lstsq(A, ally, rcond=None)[0]
    gx = np.linspace(allx.min(), allx.max(), 200)
    gy = np.vstack([gx ** j for j in range(out["order"] + 1)]).T @ coef
    a2.plot(gx, gy, "-", color="#333", lw=1.5, label="universal $F(x)$")
    a2.set_xlabel(r"rescaled  $x = (p - p_{th})\, d^{1/\nu}$")
    a2.set_ylabel("logical error rate")
    a2.set_title(f"Finite-size scaling collapse\n$p_{{th}}$={p_th*100:.2f}%  "
                 f"$\\nu$={out['nu']:.2f}±{out['nu_err']:.2f}")
    a2.legend(fontsize=8)
    a2.grid(True, alpha=0.2)
    fig.tight_layout()
    png = os.path.join(RESULTS, "threshold_scaling_surface.png")
    fig.savefig(png, dpi=140)
    print(f"wrote {png}")


if __name__ == "__main__":
    run()
