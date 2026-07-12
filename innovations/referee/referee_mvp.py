"""Learned escalation referee for QEC decoding (MVP).

THE IDEA
--------
A hybrid decoder runs a fast neural decoder on every syndrome and escalates the
"hard" shots to slow-but-accurate MWPM. The standard way to pick which shots to
escalate is the fast decoder's OWN confidence: escalate the shots where the
predicted probability sits closest to 0.5. But that confidence is poorly
calibrated -- being unsure is not the same as being wrong.

We test whether a dedicated REFEREE -- trained specifically to predict "will the
fast decoder make a logical error on this shot?" -- escalates smarter. At a fixed
escalation budget, does the referee catch more of the fast decoder's actual
errors (higher recall) and thus give a lower hybrid logical-error rate?

PIPELINE
--------
1. Surface code d=5, circuit-level noise, p=0.005. Three disjoint seed splits:
   ~60k train (fast decoder), ~20k referee-train, ~20k test.
2. Fast decoder = sklearn MLP (src.neural.NeuralDecoder). Train on the 60k.
3. On the 20k referee-train set, label each shot with whether the fast decoder
   erred (pred != observable). Train the referee on
   [syndrome bits, p_fast, |p_fast - 0.5|] -> "fast errs".
   Two referee variants (the confidence signal is an INPUT to both, so a fair
   referee should at worst tie confidence):
     - MLP   : StandardScaler + MLPClassifier (nonlinear).
     - LOGIT : StandardScaler + LogisticRegression(class_weight="balanced")
               (handles the ~13% error base rate explicitly).
4. On the 20k test set, compare escalation policies at budgets
   {0,2,5,10,20,40}%: (a) confidence (smallest |p_fast-0.5|), (b) referee
   (highest "will err" score). Escalated shots take MWPM's prediction.
   Report hybrid LER + 95% Wilson CI, error-recall, ranking AUC, and an oracle
   (perfect-referee) recall bound.

Writes frontier.png + prints the tables. Run from repo root with the venv active:
    python -u innovations/referee/referee_mvp.py
"""
from __future__ import annotations
import os
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

from src.code import build_code
from src.simulate import sample
from src.mwpm import MWPMDecoder
from src.neural import NeuralDecoder
from src.stats import ler_ci, fmt_ler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- config -----------------------------------------------------------------
DISTANCE = 5
P = 0.005
N_TRAIN = 60_000
N_REF = 20_000
N_TEST = 20_000
SEED_TRAIN, SEED_REF, SEED_TEST = 101, 202, 303
BUDGETS = [0, 2, 5, 10, 20, 40]
OUT_PNG = os.path.join(_HERE, "frontier.png")


def referee_features(det: np.ndarray, p_fast: np.ndarray) -> np.ndarray:
    """Referee input = syndrome bits + fast-decoder probability + its (un)certainty
    |p-0.5|. Handing the referee the confidence signal means it can at worst recover
    the confidence policy and at best improve on it with syndrome structure."""
    extra = np.column_stack([p_fast, np.abs(p_fast - 0.5)])
    return np.hstack([det.astype(np.float64), extra])


def hybrid_ci_recall(fast_pred, mwpm_pred, obs, escalate_mask, fast_err_mask):
    """Hybrid: escalated shots take MWPM, the rest keep the fast decoder.
    Returns (ci_dict, recall, caught) where recall = fraction of the fast
    decoder's original errors that fall inside the escalated set."""
    hybrid = fast_pred.copy()
    hybrid[escalate_mask] = mwpm_pred[escalate_mask]
    ci = ler_ci(hybrid, obs)
    n_err = int(fast_err_mask.sum())
    caught = int((fast_err_mask & escalate_mask).sum())
    recall = caught / n_err if n_err else float("nan")
    return ci, recall, caught


def top_k_mask(score, k, descending):
    """Boolean mask selecting the k highest (or lowest) scoring shots."""
    m = np.zeros(len(score), dtype=bool)
    if k > 0:
        order = np.argsort(-score if descending else score, kind="stable")
        m[order[:k]] = True
    return m


def main():
    print(f"== Learned escalation referee: surface d={DISTANCE}, circuit-level, p={P} ==\n")
    circ = build_code("surface", distance=DISTANCE, circuit_level=True, p=P)

    print("Sampling shots (train/ref/test disjoint seeds)...")
    det_tr, obs_tr = sample(circ, N_TRAIN, seed=SEED_TRAIN)
    det_rf, obs_rf = sample(circ, N_REF, seed=SEED_REF)
    det_te, obs_te = sample(circ, N_TEST, seed=SEED_TEST)

    print("Training fast decoder (small MLP; the point is the referee, not a record decoder)...")
    fast = NeuralDecoder(hidden=(128,), seed=0, max_iter=120).fit(det_tr, obs_tr)
    mwpm = MWPMDecoder(circ)

    # ---- referee target: does the fast decoder err on referee-train shots? ----
    p_rf = fast.predict_proba1(det_rf)
    fast_pred_rf = (p_rf >= 0.5).astype(np.uint8)[:, None]
    y_ref = (fast_pred_rf != obs_rf).any(axis=1).astype(int)
    base = y_ref.mean()
    print(f"Referee-train fast-decoder error rate (target base rate): "
          f"{base:.4f} ({y_ref.sum()}/{len(y_ref)}) -- imbalanced.\n")
    if len(np.unique(y_ref)) < 2:
        raise RuntimeError("Referee target single-class; raise N_REF or p.")

    X_rf = referee_features(det_rf, p_rf)
    print("Training referees (scaled MLP + class-weighted logistic)...")
    ref_mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), random_state=0,
                      max_iter=300, early_stopping=True, n_iter_no_change=15))
    ref_mlp.fit(X_rf, y_ref)
    ref_logit = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0))
    ref_logit.fit(X_rf, y_ref)

    # ---- test set --------------------------------------------------------------
    p_te = fast.predict_proba1(det_te)
    fast_pred_te = (p_te >= 0.5).astype(np.uint8)[:, None]
    fast_err_te = (fast_pred_te != obs_te).any(axis=1)
    mwpm_pred_te = mwpm.decode_batch(det_te)
    n_err = int(fast_err_te.sum())

    X_te = referee_features(det_te, p_te)
    conf_score = -np.abs(p_te - 0.5)                 # higher = escalate first
    mlp_score = ref_mlp.predict_proba(X_te)[:, 1]
    logit_score = ref_logit.predict_proba(X_te)[:, 1]

    # ranking quality: AUC of each score against the true "fast erred" label
    auc = {
        "confidence": roc_auc_score(fast_err_te, conf_score),
        "referee-MLP": roc_auc_score(fast_err_te, mlp_score),
        "referee-LOGIT": roc_auc_score(fast_err_te, logit_score),
    }
    print("Ranking AUC vs true 'fast erred' label (higher = better error-finder):")
    for k, v in auc.items():
        print(f"    {k:<14} {v:.4f}")
    print()

    fast_ci = ler_ci(fast_pred_te, obs_te)
    mwpm_ci = ler_ci(mwpm_pred_te, obs_te)
    print(f"Fast-decoder-only test LER : {fmt_ler(fast_ci)}  ({n_err} errors)")
    print(f"MWPM-only test LER         : {fmt_ler(mwpm_ci)}\n")

    # pick the stronger referee (by AUC) as the headline "REFEREE"
    if auc["referee-MLP"] >= auc["referee-LOGIT"]:
        ref_name, ref_score = "MLP", mlp_score
    else:
        ref_name, ref_score = "LOGIT", logit_score
    print(f"Headline referee = {ref_name} (higher AUC).\n")

    # ---- sweep -----------------------------------------------------------------
    rows = []
    for b in BUDGETS:
        k = int(round(b / 100.0 * N_TEST))
        conf_m = top_k_mask(conf_score, k, descending=True)
        mlp_m = top_k_mask(mlp_score, k, descending=True)
        logit_m = top_k_mask(logit_score, k, descending=True)
        c_ci, c_rec, c_c = hybrid_ci_recall(fast_pred_te, mwpm_pred_te, obs_te, conf_m, fast_err_te)
        m_ci, m_rec, m_c = hybrid_ci_recall(fast_pred_te, mwpm_pred_te, obs_te, mlp_m, fast_err_te)
        l_ci, l_rec, l_c = hybrid_ci_recall(fast_pred_te, mwpm_pred_te, obs_te, logit_m, fast_err_te)
        oracle_rec = min(k, n_err) / n_err if n_err else float("nan")
        rows.append(dict(budget=b, k=k,
                         conf_ler=c_ci, conf_rec=c_rec, conf_c=c_c,
                         mlp_ler=m_ci, mlp_rec=m_rec, mlp_c=m_c,
                         logit_ler=l_ci, logit_rec=l_rec, logit_c=l_c,
                         oracle_rec=oracle_rec))

    _print_tables(rows, n_err, mwpm_ci)
    _plot(rows, mwpm_ci)
    return rows, fast_ci, mwpm_ci, auc


def _print_tables(rows, n_err, mwpm_ci):
    print("=" * 92)
    print("HYBRID LER vs ESCALATION BUDGET  (95% Wilson CI)")
    print("=" * 92)
    print(f"{'bud%':>5} {'k':>6} | {'CONFIDENCE':>24} | {'REFEREE-MLP':>24} | {'REFEREE-LOGIT':>24}")
    print("-" * 92)
    for r in rows:
        print(f"{r['budget']:>5} {r['k']:>6} | {fmt_ler(r['conf_ler']):>24} | "
              f"{fmt_ler(r['mlp_ler']):>24} | {fmt_ler(r['logit_ler']):>24}")
    print()
    print("=" * 92)
    print(f"ERROR-RECALL  (of {n_err} fast-decoder test errors, how many escalated)")
    print("=" * 92)
    print(f"{'bud%':>5} {'k':>6} | {'CONF':>7} | {'MLP':>7} | {'LOGIT':>7} | {'ORACLE':>7} | "
          f"{'best-vs-conf':>12}")
    print("-" * 92)
    for r in rows:
        best = max(r['mlp_rec'], r['logit_rec'])
        d = best - r['conf_rec']
        ds = f"{d:+.3f}" if np.isfinite(d) else " n/a"
        print(f"{r['budget']:>5} {r['k']:>6} | {r['conf_rec']:>7.3f} | {r['mlp_rec']:>7.3f} | "
              f"{r['logit_rec']:>7.3f} | {r['oracle_rec']:>7.3f} | {ds:>12}")
    print()
    print(f"MWPM-only floor: {fmt_ler(mwpm_ci)} (what 100% escalation approaches)")


def _plot(rows, mwpm_ci):
    budgets = [r['budget'] for r in rows]

    def band(key):
        return ([r[key]['ler'] - r[key]['lo'] for r in rows],
                [r[key]['hi'] - r[key]['ler'] for r in rows])

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.errorbar(budgets, [r['conf_ler']['ler'] for r in rows], yerr=band('conf_ler'),
                marker="o", capsize=3, color="#c0392b", lw=1.8, label="confidence-thresholding")
    ax.errorbar(budgets, [r['mlp_ler']['ler'] for r in rows], yerr=band('mlp_ler'),
                marker="s", capsize=3, color="#2471a3", lw=1.8, label="referee (MLP)")
    ax.errorbar(budgets, [r['logit_ler']['ler'] for r in rows], yerr=band('logit_ler'),
                marker="^", capsize=3, color="#1e8449", lw=1.8, label="referee (logistic)")
    ax.axhline(mwpm_ci['ler'], ls="--", color="#555", lw=1,
               label=f"MWPM floor ({mwpm_ci['ler']:.4f})")
    ax.set_xlabel("escalation budget (% of shots sent to MWPM)")
    ax.set_ylabel("hybrid logical error rate")
    ax.set_title(f"Learned escalation referee vs confidence\n"
                 f"surface d={DISTANCE}, circuit-level, p={P}  (bars = 95% Wilson CI)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130)
    print(f"\nSaved plot -> {OUT_PNG}")


if __name__ == "__main__":
    main()
