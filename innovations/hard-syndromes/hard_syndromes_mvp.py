"""Hard-syndrome science for a learned QEC decoder.

QUESTION (science, not just engineering)
----------------------------------------
A fast learned decoder (small MLP) is cheap enough for real-time QEC but less accurate
than MWPM. *Which* syndromes does it get wrong, and *why*? If "hardness" has structure,
that structure is (a) a publishable insight into learned decoders and (b) a signal for
what to escalate to a slow exact decoder.

We take the rotated surface code (d=5, circuit-level noise, p=0.005), train a small MLP
fast-path, then on held-out test shots split them into WRONG (the fast decoder made a
logical error) vs RIGHT. For every shot we compute interpretable, physics-grounded
features from the syndrome and Stim's detector coordinates, compare their distributions
across WRONG/RIGHT, and ask two things:

  1. Predictability -- can a trivial model (syndrome-weight threshold, or logistic on a
     handful of features) predict "the fast decoder will err"? How does that AUC compare
     to a predictor that reads the *whole* syndrome? This measures how much of hardness
     is captured by simple structure.

  2. Fixability (the headline) -- of the fast decoder's errors, how many are on syndromes
     MWPM *also* fails (intrinsically ambiguous -- an exact decoder cannot help either),
     versus syndromes MWPM gets RIGHT (a fixable decoder gap the hybrid can close by
     escalating)? This is the most important number: it bounds how much accuracy a
     confidence-gated hybrid can ever recover.

Everything writes under innovations/hard-syndromes/ only. CPU-only, a few minutes.
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np

# repo root on path so `src.*` imports work when run from anywhere
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.code import build_code
from src.simulate import sample
from src.mwpm import MWPMDecoder
from src.neural import NeuralDecoder
from src.stats import wilson_interval

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------- configuration --------------------------------
KIND = "surface"
DISTANCE = 5
CIRCUIT_LEVEL = True
P = 0.005
N_TRAIN = 80_000
N_TEST = 30_000
SEED = 7
HIDDEN = (128, 128)


# ----------------------------- feature extraction ---------------------------
def build_feature_table(circuit, det: np.ndarray):
    """Per-shot interpretable features from raw syndromes + detector coordinates.

    Detector coordinates on the rotated surface code are (x, y, time). We use them to
    turn each lit-detector pattern into physically meaningful scalars.
    """
    n_shots, n_det = det.shape
    coords = circuit.get_detector_coordinates()
    C = np.array([coords[i] for i in range(n_det)], dtype=float)  # (n_det, 3): x,y,t
    xy = C[:, :2]
    t = C[:, 2]
    t_min, t_max = t.min(), t.max()
    is_time_boundary = (t == t_min) | (t == t_max)   # first/last measurement layer

    # syndrome weight: number of lit detectors
    weight = det.sum(axis=1).astype(float)

    # time-boundary vs bulk lit-detector counts
    n_time_boundary = det[:, is_time_boundary].sum(axis=1).astype(float)
    n_bulk = weight - n_time_boundary

    # spatial spread of the lit defects (std of xy positions of lit detectors) and
    # max pairwise distance in full (x,y,t) space among lit detectors.
    spatial_spread = np.zeros(n_shots)
    max_pair_dist = np.zeros(n_shots)
    n_time_layers = np.zeros(n_shots)   # distinct measurement rounds that lit up
    for i in range(n_shots):
        lit = np.nonzero(det[i])[0]
        if lit.size == 0:
            continue
        pts_xy = xy[lit]
        spatial_spread[i] = np.sqrt(pts_xy.var(axis=0).sum())   # RMS spatial radius
        n_time_layers[i] = np.unique(t[lit]).size
        if lit.size >= 2:
            P3 = C[lit]
            d2 = ((P3[:, None, :] - P3[None, :, :]) ** 2).sum(-1)
            max_pair_dist[i] = np.sqrt(d2.max())

    feats = {
        "syndrome_weight": weight,
        "n_time_boundary": n_time_boundary,
        "n_bulk": n_bulk,
        "frac_bulk": np.divide(n_bulk, weight, out=np.zeros_like(weight), where=weight > 0),
        "spatial_spread": spatial_spread,
        "max_pair_dist": max_pair_dist,
        "n_time_layers": n_time_layers,
    }
    return feats


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardized mean difference (WRONG minus RIGHT), pooled SD."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def rate_ci(k: int, n: int):
    lo, hi = wilson_interval(k, n)
    return {"rate": k / n if n else float("nan"), "lo": lo, "hi": hi, "k": k, "n": n}


# ----------------------------- main -----------------------------------------
def main():
    t_start = time.time()
    print(f"[setup] {KIND} d={DISTANCE} circuit_level={CIRCUIT_LEVEL} p={P}")
    circ = build_code(KIND, distance=DISTANCE, circuit_level=CIRCUIT_LEVEL, p=P)
    print(f"[setup] detectors={circ.num_detectors} observables={circ.num_observables}")

    det_tr, obs_tr = sample(circ, N_TRAIN, seed=SEED)
    det_te, obs_te = sample(circ, N_TEST, seed=SEED + 1)
    print(f"[data] train={N_TRAIN} test={N_TEST} "
          f"mean_weight={det_te.sum(1).mean():.2f} obs_flip_rate={obs_te.mean():.3f}")

    # fast learned decoder
    t0 = time.time()
    net = NeuralDecoder(hidden=HIDDEN, seed=0).fit(det_tr, obs_tr)
    print(f"[train] MLP {HIDDEN} trained in {time.time()-t0:.1f}s")

    p1 = net.predict_proba1(det_te)                     # P(logical flip=1)
    net_pred = (p1 >= 0.5).astype(np.uint8)[:, None]
    net_conf = np.abs(p1 - 0.5) * 2.0                   # 0=coin flip, 1=certain
    net_wrong = (net_pred != obs_te).any(axis=1)

    # MWPM baseline on the same test shots
    mwpm = MWPMDecoder(circ)
    mwpm_pred = mwpm.decode_batch(det_te)
    mwpm_wrong = (mwpm_pred != obs_te).any(axis=1)

    net_ler = net_wrong.mean()
    mwpm_ler = mwpm_wrong.mean()
    print(f"[ler] fast MLP LER={net_ler:.4f}  MWPM LER={mwpm_ler:.4f}")

    # feature table
    feats = build_feature_table(circ, det_te)
    feats["mwpm_wrong"] = mwpm_wrong.astype(float)

    # -------- feature comparison: WRONG vs RIGHT --------
    W = net_wrong
    R = ~net_wrong
    rows = []
    for name, v in feats.items():
        d = cohens_d(v[W], v[R])
        rows.append({
            "feature": name,
            "mean_wrong": float(v[W].mean()),
            "mean_right": float(v[R].mean()),
            "cohens_d": d,
        })
    rows.sort(key=lambda r: abs(r["cohens_d"]), reverse=True)

    # -------- fixability breakdown (headline) --------
    n_net_err = int(W.sum())
    both_wrong = int((W & mwpm_wrong).sum())          # intrinsic / unavoidable
    net_only_wrong = int((W & ~mwpm_wrong).sum())     # fixable decoder gap
    frac_intrinsic = both_wrong / n_net_err if n_net_err else float("nan")
    frac_fixable = net_only_wrong / n_net_err if n_net_err else float("nan")
    ci_intrinsic = rate_ci(both_wrong, n_net_err)
    ci_fixable = rate_ci(net_only_wrong, n_net_err)

    # conditional error rates with Wilson CIs
    cond = {
        "P(net wrong | mwpm wrong)": rate_ci(int((W & mwpm_wrong).sum()), int(mwpm_wrong.sum())),
        "P(net wrong | mwpm right)": rate_ci(int((W & ~mwpm_wrong).sum()), int((~mwpm_wrong).sum())),
    }

    # -------- predictive check: can we predict net_wrong? --------
    # split test shots into fit/eval halves for the learned predictors
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(W))
    half = len(perm) // 2
    fit_idx, ev_idx = perm[:half], perm[half:]
    y = W.astype(int)

    feat_names = ["syndrome_weight", "n_time_boundary", "n_bulk", "frac_bulk",
                  "spatial_spread", "max_pair_dist", "n_time_layers"]
    X = np.column_stack([feats[k] for k in feat_names])

    auc = {}
    # 1) single-feature threshold: syndrome weight (monotone -> AUC is threshold-free)
    auc["syndrome_weight_only"] = float(roc_auc_score(y, feats["syndrome_weight"]))
    # 1b) the net's own confidence (low confidence should predict error)
    auc["net_confidence"] = float(roc_auc_score(y, -net_conf))
    # 2) logistic on the handful of interpretable features
    sc = StandardScaler().fit(X[fit_idx])
    lr = LogisticRegression(max_iter=1000).fit(sc.transform(X[fit_idx]), y[fit_idx])
    auc["logistic_features"] = float(
        roc_auc_score(y[ev_idx], lr.predict_proba(sc.transform(X[ev_idx]))[:, 1]))
    # 3) logistic on the WHOLE syndrome (120 raw bits)
    lr_full = LogisticRegression(max_iter=1000).fit(det_te[fit_idx], y[fit_idx])
    auc["logistic_full_syndrome"] = float(
        roc_auc_score(y[ev_idx], lr_full.predict_proba(det_te[ev_idx])[:, 1]))

    print("[auc]", {k: round(v, 3) for k, v in auc.items()})
    print(f"[headline] fast-decoder errors: {frac_intrinsic:.1%} intrinsic (MWPM also wrong), "
          f"{frac_fixable:.1%} fixable (MWPM right)")

    # -------- plots --------
    make_plots(feats, W, R)

    # -------- write results --------
    results = {
        "config": {"kind": KIND, "distance": DISTANCE, "circuit_level": CIRCUIT_LEVEL,
                   "p": P, "n_train": N_TRAIN, "n_test": N_TEST, "hidden": list(HIDDEN),
                   "num_detectors": circ.num_detectors},
        "ler": {"fast_mlp": float(net_ler), "mwpm": float(mwpm_ler),
                "n_net_err": n_net_err},
        "feature_table": rows,
        "auc": auc,
        "fixability": {
            "n_net_err": n_net_err,
            "intrinsic_both_wrong": both_wrong,
            "fixable_net_only": net_only_wrong,
            "frac_intrinsic": frac_intrinsic,
            "frac_fixable": frac_fixable,
            "ci_intrinsic": ci_intrinsic,
            "ci_fixable": ci_fixable,
        },
        "conditional_rates": cond,
        "runtime_s": time.time() - t_start,
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    write_results_md(results)
    print(f"[done] {results['runtime_s']:.1f}s -> RESULTS.md, results.json, *.png")
    return results


def make_plots(feats, W, R):
    keys = ["syndrome_weight", "spatial_spread", "max_pair_dist",
            "n_bulk", "n_time_boundary", "n_time_layers"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, k in zip(axes.ravel(), keys):
        vw, vr = feats[k][W], feats[k][R]
        lo = min(vw.min(), vr.min())
        hi = max(vw.max(), vr.max())
        bins = np.linspace(lo, hi, 30)
        ax.hist(vr, bins=bins, density=True, alpha=0.55, label="RIGHT", color="#4c72b0")
        ax.hist(vw, bins=bins, density=True, alpha=0.55, label="WRONG", color="#c44e52")
        ax.axvline(vr.mean(), color="#4c72b0", ls="--", lw=1)
        ax.axvline(vw.mean(), color="#c44e52", ls="--", lw=1)
        ax.set_title(k)
        ax.legend(fontsize=8)
    fig.suptitle("Syndrome features: WRONG (fast-decoder error) vs RIGHT", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "feature_histograms.png"), dpi=110)
    plt.close(fig)


def write_results_md(r):
    cfg = r["config"]
    fx = r["fixability"]
    lines = []
    A = lines.append
    A("# Hard syndromes: which shots does a learned QEC decoder get wrong, and why?")
    A("")
    A(f"*Rotated surface code d={cfg['distance']}, circuit-level noise, p={cfg['p']}, "
      f"{cfg['num_detectors']} detectors. Fast decoder: MLP{tuple(cfg['hidden'])}. "
      f"Train {cfg['n_train']:,} / test {cfg['n_test']:,} shots. "
      f"CPU, run in {r['runtime_s']:.0f}s.*")
    A("")
    A("## The question")
    A("")
    A("A small MLP is fast enough for real-time decoding but less accurate than MWPM. "
      "Which syndromes does it get wrong, and is that hardness *structured* (predictable, "
      "and therefore escalatable) or noise? And critically: are its errors on syndromes "
      "MWPM **also** fails (intrinsically ambiguous, unavoidable) or on syndromes MWPM "
      "gets **right** (a fixable decoder gap)?")
    A("")
    A("## Decoder accuracy on the test set")
    A("")
    A(f"- Fast MLP logical error rate: **{r['ler']['fast_mlp']:.4f}**")
    A(f"- MWPM logical error rate: **{r['ler']['mwpm']:.4f}**")
    A(f"- Fast-decoder logical errors analysed: **{r['ler']['n_net_err']:,}** shots")
    A("")
    A("## Feature comparison: WRONG vs RIGHT")
    A("")
    A("Effect size is Cohen's d (WRONG minus RIGHT, pooled SD). |d|>0.2 small, "
      ">0.5 medium, >0.8 large. Sorted by |d|.")
    A("")
    A("| feature | mean (WRONG) | mean (RIGHT) | Cohen's d |")
    A("|---|---|---|---|")
    for row in r["feature_table"]:
        A(f"| {row['feature']} | {row['mean_wrong']:.2f} | {row['mean_right']:.2f} "
          f"| {row['cohens_d']:+.2f} |")
    A("")
    A("![feature histograms](feature_histograms.png)")
    A("")
    A("## Predictive check: can we predict *that the fast decoder will err*?")
    A("")
    A("AUC of predicting the binary `net_wrong` label. Single-feature scores are "
      "threshold-free ROC AUC; logistic models are fit on half the test shots and scored "
      "on the other half.")
    A("")
    A("| predictor | AUC |")
    A("|---|---|")
    for k, v in r["auc"].items():
        A(f"| {k} | {v:.3f} |")
    A("")
    A("Read: how close `logistic_features` (a handful of interpretable scalars) gets to "
      "`logistic_full_syndrome` (all raw bits) is how much of hardness is captured by "
      "simple structure. `net_confidence` is the net's own uncertainty as a self-report.")
    A("")
    A("## Headline: how much of the fast decoder's error is fixable?")
    A("")
    ci_i, ci_f = fx["ci_intrinsic"], fx["ci_fixable"]
    A(f"Of **{fx['n_net_err']:,}** fast-decoder logical errors:")
    A("")
    A(f"- **Intrinsic (MWPM also wrong):** {fx['intrinsic_both_wrong']:,} "
      f"= **{fx['frac_intrinsic']:.1%}** "
      f"[{ci_i['lo']:.1%}, {ci_i['hi']:.1%}] 95% Wilson CI. "
      f"An exact decoder cannot help these -- the syndrome is genuinely ambiguous.")
    A(f"- **Fixable (MWPM right):** {fx['fixable_net_only']:,} "
      f"= **{fx['frac_fixable']:.1%}** "
      f"[{ci_f['lo']:.1%}, {ci_f['hi']:.1%}] 95% Wilson CI. "
      f"A confidence-gated hybrid that escalates these to MWPM recovers them -- this is "
      f"the ceiling on what escalation can buy.")
    A("")
    A("### Conditional error rates (Wilson CIs)")
    A("")
    A("| condition | rate | 95% CI |")
    A("|---|---|---|")
    for name, c in r["conditional_rates"].items():
        A(f"| {name} | {c['rate']:.3f} | [{c['lo']:.3f}, {c['hi']:.3f}] |")
    A("")
    A("## How to go deeper")
    A("")
    A("- **Escalate on the fixable tail:** confirm that gating on low `net_confidence` "
      "(or a threshold on syndrome weight / spatial spread) actually captures the "
      "MWPM-right errors, and measure the realized hybrid LER + escalation fraction.")
    A("- **2-D locality:** these features flatten (x,y); a Conv3d over the true "
      "(x,y,time) lattice may separate WRONG/RIGHT better and shrink the fixable gap.")
    A("- **Per-region analysis:** map errors to lattice location (boundary vs bulk "
      "plaquettes) to see if the net's gap is spatially concentrated.")
    A("- **Scale:** repeat at d=7 and several p to see whether the intrinsic/fixable "
      "split is stable or shifts with distance and noise strength.")
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
