"""MWPM + learned residual: try to BEAT plain MWPM on REAL Google Sycamore data.

THE IDEA
--------
MWPM decodes from the circuit's *uniform* detector error model, so it ignores the
hardware's correlated, non-uniform noise. Google's own correlated-matching and
tensor-network decoders beat plain MWPM on this exact data for that reason. This MVP
asks a narrower question: can a *tiny learned residual* sitting on top of MWPM recover
some of that gap? MWPM does the heavy lifting; a small classifier learns "on which
syndromes is MWPM wrong" and flips MWPM's output there.

METHOD (per experiment)
-----------------------
  1. Load a real experiment (circuit + real detection_events + real obs_flips_actual).
  2. Shuffle shots with a fixed seed, split 50/50 train/test.
  3. MWPM on both splits (from the circuit's decomposed DEM). Baseline = MWPM on test.
  4. Residual classifier: features = syndrome detection bits (+ MWPM's predicted obs);
     target on TRAIN = (MWPM_pred != actual_obs), i.e. "is MWPM wrong here". Class
     imbalance handled with balanced sample weights. Combined predictor =
     MWPM_pred XOR (residual says MWPM is wrong).
  5. HONEST threshold: the "flip" probability threshold is tuned on an INNER validation
     split held out of TRAIN (the model never trained on it and the test set is never
     touched), then applied unchanged to test. Tuning on the same data the model fit on
     would reward memorization; the inner split blocks that.
  6. Score MWPM vs MWPM+residual on test with Wilson CIs; paired bootstrap for
     P(combined < MWPM). Google's own decoders scored on the identical test shots.

Two residual models are reported for every experiment: a linear one (LogisticRegression,
balanced) and a small tree ensemble (HistGradientBoosting, balanced weights).

Run:  python -m innovations.residual.residual_mvp [/tmp/google_qec] [--experiments d5_r05,d3_r05]
Writes innovations/residual/results.json and prints a table.
"""
from __future__ import annotations
import os
# Be a good neighbour on a shared box: single-thread BLAS/OpenMP. (Deep unlimited-depth
# trees under CPU oversubscription were pathologically slow; capping threads + depth fixes it.)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import json
import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")

# Reuse the repo's own building blocks (do not reimplement).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.hardware import load_experiment, _find  # noqa: E402
from src.mwpm import MWPMDecoder, logical_error_rate  # noqa: E402
from src.stats import ler_ci, fmt_ler, bootstrap_diff  # noqa: E402

import stim  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))


def _google_pred(folder, name, nobs):
    path = _find(folder, f"obs_flips_predicted_by_{name}.01")
    if not path:
        return None
    return stim.read_shot_data_file(path=path, format="01",
                                    num_detectors=0, num_observables=nobs).astype(np.uint8)


def _combine(mwpm_pred, flip):
    """Combined = MWPM prediction XOR flip. `flip` is a per-shot 0/1 vector; when 1 we
    flip ALL observables of that shot (surface-code memory has one observable, so this is
    'flip MWPM's answer on this shot')."""
    out = mwpm_pred.copy()
    out[flip.astype(bool)] ^= 1
    return out


def _tune_threshold(p_val, mwpm_val, obs_val):
    """Pick the flip-probability threshold minimizing combined LER on a validation split
    the model never trained on. Returns (best_threshold, best_val_ler). 1.01 => never flip
    (safe fallback to plain MWPM)."""
    base = logical_error_rate(mwpm_val, obs_val)
    best_thr, best = 1.01, base
    cand = np.unique(np.round(np.quantile(p_val, np.linspace(0.50, 0.999, 60)), 4))
    for thr in cand:
        ler = logical_error_rate(_combine(mwpm_val, (p_val >= thr).astype(np.uint8)), obs_val)
        if ler < best - 1e-12:
            best, best_thr = ler, float(thr)
    return best_thr, best


def _make_model(kind, seed):
    if kind == "logreg":
        return LogisticRegression(max_iter=400, class_weight="balanced", C=0.5)
    if kind == "gbm":
        return HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=150, max_depth=4, max_leaf_nodes=16,
            l2_regularization=1.0, early_stopping=True, n_iter_no_change=15,
            random_state=seed)
    raise ValueError(kind)


def _fit_residual(kind, Xtr, ytr, seed):
    """Fit with an inner train/val split so the flip-threshold can be tuned honestly.
    Returns (model, p_val, val_idx-relative mwpm/obs handled by caller via returned val mask)."""
    rng = np.random.default_rng(seed + 100)
    perm = rng.permutation(len(ytr))
    n_in = int(len(ytr) * 0.75)
    itr, ival = perm[:n_in], perm[n_in:]
    model = _make_model(kind, seed)
    pos = ytr[itr].mean()
    if kind == "gbm" and 0 < pos < 1:
        w = np.where(ytr[itr] == 1, 0.5 / pos, 0.5 / (1 - pos))
        model.fit(Xtr[itr], ytr[itr], sample_weight=w)
    else:
        model.fit(Xtr[itr], ytr[itr])
    p_val = model.predict_proba(Xtr[ival])[:, 1]
    return model, ival, p_val


def run_experiment(folder, seed=1, use_mwpm_feature=True, boot_reps=5000):
    circuit, det, obs = load_experiment(folder)
    n, nobs = len(det), obs.shape[1]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    ntr = n // 2
    tr, te = perm[:ntr], perm[ntr:]

    mwpm = MWPMDecoder(circuit)
    mtr = mwpm.decode_batch(det[tr])
    mte = mwpm.decode_batch(det[te])
    otr, ote = obs[tr], obs[te]

    ytr = (mtr != otr).any(axis=1).astype(np.uint8)   # 1 = MWPM wrong on this train shot
    feat_tr = np.hstack([det[tr], mtr]).astype(np.float32) if use_mwpm_feature else det[tr].astype(np.float32)
    feat_te = np.hstack([det[te], mte]).astype(np.float32) if use_mwpm_feature else det[te].astype(np.float32)

    tag = os.path.basename(folder.rstrip("/"))
    base_ci = ler_ci(mte, ote)
    base_ler = base_ci["ler"]

    result = {
        "experiment": tag, "shots": int(n), "detectors": int(circuit.num_detectors),
        "observables": int(nobs), "train_wrong_frac": round(float(ytr.mean()), 5),
        "mwpm": base_ci, "residuals": {},
    }

    if len(np.unique(ytr)) < 2:
        result["note"] = "MWPM has a single class on train (no residual signal)."
    else:
        for kind in ("logreg", "gbm"):
            model, ival, p_val = _fit_residual(kind, feat_tr, ytr, seed)
            thr, val_ler = _tune_threshold(p_val, mtr[ival], otr[ival])
            flip_te = (model.predict_proba(feat_te)[:, 1] >= thr).astype(np.uint8)
            combined = _combine(mte, flip_te)
            comb_ci = ler_ci(combined, ote)
            boot = bootstrap_diff(combined, mte, ote, reps=boot_reps, seed=7)
            result["residuals"][kind] = {
                "flip_threshold": round(thr, 4),
                "test_flip_frac": round(float(flip_te.mean()), 5),
                "val_combined_ler": round(float(val_ler), 5),
                "combined": comb_ci,
                "delta_vs_mwpm": round(comb_ci["ler"] - base_ler, 5),
                "p_combined_better": boot["p_a_better"],
            }

    # Google's own decoders on the SAME test shots (context)
    google = {}
    for key, nm in [("pymatching", "pymatching"),
                    ("correlated_matching", "correlated_matching"),
                    ("tensor_network", "tensor_network_contraction")]:
        gp = _google_pred(folder, nm, nobs)
        google[key] = ler_ci(gp[te], ote) if gp is not None else None
    result["google"] = google
    return result


def _pick_folders(root, patterns):
    circuits = glob.glob(os.path.join(root, "**", "circuit_noisy.stim"), recursive=True)
    folders = sorted({os.path.dirname(c) for c in circuits})
    if patterns:
        folders = [f for f in folders if any(p in os.path.basename(f) for p in patterns)]
    return folders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="/tmp/google_qec")
    ap.add_argument("--experiments", default="d5_r05_center_5_5,d3_r05_center_5_5",
                    help="comma-separated substrings of experiment folder names to run")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--boot-reps", type=int, default=5000)
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    patterns = [s for s in args.experiments.split(",") if s] if args.experiments else None
    folders = _pick_folders(args.root, patterns)
    if not folders:
        print(f"no experiment folders matching {patterns} under {args.root}")
        sys.exit(1)

    print(f"running MWPM+residual on {len(folders)} real experiments\n", flush=True)
    results = []
    for f in folders:
        r = run_experiment(f, seed=args.seed, boot_reps=args.boot_reps)
        results.append(r)
        m = r["mwpm"]
        print(f"{r['experiment']:<34} shots={r['shots']:>6} dets={r['detectors']:>3} "
              f"wrong={r['train_wrong_frac']:.3f}", flush=True)
        print(f"    MWPM        {fmt_ler(m)}", flush=True)
        for kind, rs in r.get("residuals", {}).items():
            c = rs["combined"]
            print(f"    +{kind:<9} {fmt_ler(c)}  d={rs['delta_vs_mwpm']:+.5f} "
                  f"flip={rs['test_flip_frac']:.3f}  thr={rs['flip_threshold']:.3f}  "
                  f"P(better)={rs['p_combined_better']:.3f}", flush=True)
        g = r.get("google") or {}
        for k in ("pymatching", "correlated_matching", "tensor_network"):
            if g.get(k):
                print(f"    google:{k:<20} {fmt_ler(g[k])}", flush=True)
        print(flush=True)

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {args.out}", flush=True)
    return results


if __name__ == "__main__":
    main()
