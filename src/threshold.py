"""The threshold plot — the single most important physics number for a QEC code.

A code only helps *below* its threshold physical error rate `p_th`. Below it, adding qubits
(larger distance d) suppresses the logical error rate exponentially; above it, more qubits
make things *worse*. So on a plot of logical-error-rate vs `p` for several distances, the
curves all **cross at one point** — that crossing is the threshold. Showing that crossing is
the standard way to prove a decoder + code actually work.

We sweep `p` across a range at several distances, decode with MWPM (the near-optimal
baseline, so the crossing reflects the *code's* threshold, not a decoder artefact), and plot
LER vs p on log-log with the crossing marked. Uses the **circuit-level** noise model
(two-qubit gate noise included) so the number is comparable to quoted hardware thresholds.

Run:  python -m src.threshold                 # surface code
      python -m src.threshold repetition
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np

from .code import build_code
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

# sensible sweep windows that bracket the known circuit-level thresholds
DEFAULT_PS = {
    "surface": [0.002, 0.003, 0.005, 0.007, 0.01, 0.013, 0.017, 0.022, 0.03],
    "repetition": [0.02, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.16, 0.20],
}


def _estimate_crossing(curves, ps):
    """Find the p where the d-curves cross (in log-log): the p minimizing the spread of
    LER across distances. A coarse, robust estimate — the eyeball value, quantified."""
    logp = np.log(ps)
    best_p, best_spread = None, np.inf
    grid = np.linspace(logp.min(), logp.max(), 400)
    interp = {d: np.interp(grid, logp, np.log(np.clip(v, 1e-6, 1))) for d, v in curves.items()}
    ds = sorted(curves)
    for j, gp in enumerate(grid):
        vals = [interp[d][j] for d in ds]
        spread = max(vals) - min(vals)
        if spread < best_spread:
            best_spread, best_p = spread, float(np.exp(gp))
    return best_p


def run(kind="surface", distances=(3, 5, 7), ps=None, shots=40000, seed=1):
    ps = ps or DEFAULT_PS[kind]
    curves = {}
    for d in distances:
        lers = []
        for p in ps:
            circ = build_code(kind, distance=d, rounds=d, p=p, circuit_level=True)
            det, obs = sample(circ, shots, seed=seed)
            dec = MWPMDecoder(circ)
            lers.append(round(float(logical_error_rate(dec.decode_batch(det), obs)), 5))
        curves[d] = lers
    p_th = _estimate_crossing({d: np.array(v) for d, v in curves.items()}, np.array(ps))

    out = {"kind": kind, "noise": "circuit-level", "shots": shots,
           "ps": ps, "curves": curves, "threshold_estimate": round(p_th, 4)}
    print(f"\n=== {kind} code threshold (circuit-level noise, MWPM) ===")
    header = "  p      " + "".join(f"  d={d:<7}" for d in distances)
    print(header)
    for i, p in enumerate(ps):
        row = f"{p:<7.4f}  " + "".join(f"  {curves[d][i]:<7.4f}" for d in distances)
        print(row)
    print(f"\nestimated threshold p_th ≈ {p_th*100:.2f}%  "
          f"(below it, larger d ⇒ lower LER; above it, larger d ⇒ higher LER)")
    fn = os.path.join(RESULTS, f"threshold_{kind}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {fn}")
    return out


def make_plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps = out["ps"]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    colors = ["#5b8cff", "#c06bff", "#46c08a", "#e08a3a"]
    for k, (d, lers) in enumerate(sorted(out["curves"].items())):
        ax.plot(ps, lers, "o-", color=colors[k % len(colors)], label=f"d = {d}", zorder=3)
    pth = out["threshold_estimate"]
    ax.axvline(pth, ls="--", color="#c0606a",
               label=f"threshold ≈ {pth*100:.2f}%")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("physical error rate  p  (circuit-level)")
    ax.set_ylabel("logical error rate  —  lower better")
    ax.set_title(f"{out['kind'].capitalize()} code threshold (MWPM)\n"
                 "curves cross at the threshold: below it, more qubits help; above it, they hurt")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()
    png = os.path.join(RESULTS, f"threshold_{out['kind']}.png")
    fig.savefig(png, dpi=140)
    print(f"wrote {png}")


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "surface"
    out = run(kind)
    try:
        make_plot(out)
    except Exception as e:
        print(f"(plot skipped: {e})")
