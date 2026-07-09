"""Combine the winners — properly. The breadth sweep showed naive voting HURTS because
it averages in the failing linear models. Here we combine only the strong nonlinear
learners, three ways, and put them next to MWPM and the best single model:

  strong_vote : soft-vote of {MLP, random_forest, hist_gbdt} (drop logreg/naive_bayes)
  stack       : a meta-MLP trained on the strong learners' predicted probabilities
                (learns WHEN to trust which base model)
  hybrid       : confidence-gated — MLP fast-path, escalate low-confidence shots to MWPM
                (the practical 'accurate and fast' combination)

Run:  python -m src.combine            # d=5 by default (where there's a gap to close)
"""
from __future__ import annotations
import json
import os
import time
import numpy as np

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from .code import build_repetition_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def run(distance=5, p=0.05, train_shots=60000, test_shots=15000, seed=1):
    circ = build_repetition_code(distance=distance, rounds=distance, p=p)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xva, ova = sample(circ, 15000, seed=seed + 5)     # meta-learner train set
    Xte, ote = sample(circ, test_shots, seed=seed + 1)
    ytr, yva, yte = otr[:, 0], ova[:, 0], ote[:, 0]

    mwpm = MWPMDecoder(circ)
    strong = {
        "mlp": MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=80,
                             early_stopping=True, n_iter_no_change=10, random_state=0),
        "random_forest": RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=0),
        "hist_gbdt": HistGradientBoostingClassifier(random_state=0),
    }
    for m in strong.values():
        m.fit(Xtr, ytr)

    def proba(model, X):
        return model.predict_proba(X)[:, 1]

    rows = []

    def record(name, preds, lat, note=""):
        rows.append({"model": name, "logical_error_rate": round(float((preds != yte).mean()), 5),
                     "latency_us": round(lat, 3), "note": note})

    # reference points
    t = time.perf_counter(); mp = mwpm.decode_batch(Xte)[:, 0]
    record("MWPM", mp, (time.perf_counter() - t) / len(Xte) * 1e6, "algorithmic")
    t = time.perf_counter(); bp = (proba(strong["mlp"], Xte) >= 0.5).astype(int)
    record("mlp (best single)", bp, (time.perf_counter() - t) / len(Xte) * 1e6)

    # strong soft-vote
    t = time.perf_counter()
    sv = (np.mean([proba(m, Xte) for m in strong.values()], axis=0) >= 0.5).astype(int)
    record("strong_vote", sv, (time.perf_counter() - t) / len(Xte) * 1e6, "MLP+RF+GBDT")

    # stacking: meta-MLP on the base models' probabilities (trained on held-out Xva)
    meta_tr = np.column_stack([proba(m, Xva) for m in strong.values()])
    meta = MLPClassifier(hidden_layer_sizes=(16,), max_iter=200, random_state=0).fit(meta_tr, yva)
    t = time.perf_counter()
    meta_te = np.column_stack([proba(m, Xte) for m in strong.values()])
    st = meta.predict(meta_te).astype(int)
    record("stack (meta-MLP)", st, (time.perf_counter() - t) / len(Xte) * 1e6, "learns whom to trust")

    # confidence-gated hybrid: MLP fast-path, escalate low-confidence to MWPM
    for thr in (0.8, 0.9, 0.95):
        t = time.perf_counter()
        p1 = proba(strong["mlp"], Xte)
        conf = np.abs(p1 - 0.5) * 2
        preds = (p1 >= 0.5).astype(int)
        esc = conf < thr
        if esc.any():
            preds[esc] = mwpm.decode_batch(Xte[esc])[:, 0]
        lat = (time.perf_counter() - t) / len(Xte) * 1e6
        record(f"hybrid@{thr}", preds, lat, f"escalate {esc.mean()*100:.1f}%")

    rows.sort(key=lambda r: r["logical_error_rate"])
    out = {"distance": distance, "p": p, "syndrome_len": shape(circ)["num_detectors"], "models": rows}
    print(f"\n=== combine the winners  (d={distance}, p={p}) — ranked by accuracy ===")
    print(f"{'model':<20}{'logical err':>13}{'latency us':>12}   note")
    for r in rows:
        print(f"{r['model']:<20}{r['logical_error_rate']:>13.5f}{r['latency_us']:>12.3f}   {r['note']}")
    with open(os.path.join(RESULTS, f"combine_d{distance}.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run(distance=5)
