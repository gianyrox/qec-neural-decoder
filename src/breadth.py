"""Breadth sweep: throw many DIFFERENT model families at the same decoding problem,
on identical train/test shots, and rank by accuracy AND speed. The point is to see which
inductive biases actually fit QEC decoding before we deepen or combine the winners.

Families compared (deliberately diverse):
  baselines   : most-frequent (trivial), lookup table (memorization),
                MWPM (algorithmic, uses the noise model)
  linear      : logistic regression
  probabilistic: Bernoulli naive Bayes
  instance    : k-nearest-neighbours
  trees       : random forest, histogram gradient boosting
  neural      : small MLP
  combined    : soft-vote ensemble of the learned models,
                confidence-gated hybrid (best neural fast-path + MWPM escalation)

Latency here is wall-clock per shot (framework-bound) — fine for relative "fast vs slow",
but the winners' real latency is re-measured properly (FLOP-based for neural, compiled for
MWPM) in the deeper pass. Kept small/fast so the whole panel runs in a minute or two.

Run:  python -m src.breadth              # d=3 and d=5
"""
from __future__ import annotations
import json
import os
import time
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier,
                              HistGradientBoostingClassifier)
from sklearn.neural_network import MLPClassifier

from .code import build_code, shape
from .simulate import sample
from .mwpm import MWPMDecoder, logical_error_rate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def _learned_models():
    return {
        "logreg": LogisticRegression(max_iter=500),
        "naive_bayes": BernoulliNB(),
        "knn": KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "random_forest": RandomForestClassifier(n_estimators=120, n_jobs=-1,
                                                random_state=0),
        "hist_gbdt": HistGradientBoostingClassifier(random_state=0),
        "mlp": MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=80,
                             early_stopping=True, n_iter_no_change=10, random_state=0),
    }


def _timed_predict(fn, X):
    t0 = time.perf_counter()
    out = fn(X)
    return out, (time.perf_counter() - t0) / len(X) * 1e6


def run(distance=3, p=0.05, train_shots=40000, test_shots=15000, seed=1, kind="repetition"):
    circ = build_code(kind, distance=distance, rounds=distance, p=p)
    Xtr, otr = sample(circ, train_shots, seed=seed)
    Xte, ote = sample(circ, test_shots, seed=seed + 1)
    ytr, yte = otr[:, 0], ote[:, 0]
    rows = []

    def record(name, preds, lat, fit_s=None, extra=""):
        ler = float((preds != yte).mean())
        rows.append({"model": name, "logical_error_rate": round(ler, 5),
                     "latency_us": round(lat, 3),
                     "fit_s": round(fit_s, 1) if fit_s is not None else None,
                     "note": extra})

    # --- baselines ---
    maj = int(round(ytr.mean()))
    record("most_frequent", np.full(len(yte), maj), 0.0, 0.0, "trivial")
    from .lookup import LookupDecoder
    t = time.time(); lut = LookupDecoder().fit(Xtr, otr); fs = time.time() - t
    preds, lat = _timed_predict(lambda X: lut.decode_batch(X)[:, 0], Xte)
    record("lookup_table", preds, lat, fs, f"table {lut.table_size()}")
    mwpm = MWPMDecoder(circ)
    preds, lat = _timed_predict(lambda X: mwpm.decode_batch(X)[:, 0], Xte)
    record("MWPM", preds, lat, 0.0, "algorithmic")

    # --- learned families ---
    fitted = {}
    for name, model in _learned_models().items():
        t = time.time(); model.fit(Xtr, ytr); fs = time.time() - t
        fitted[name] = model
        preds, lat = _timed_predict(model.predict, Xte)
        record(name, preds.astype(int), lat, fs)

    # --- combined: soft-vote ensemble of the probabilistic learners ---
    voters = [n for n in ("logreg", "random_forest", "hist_gbdt", "mlp") if n in fitted]
    def ensemble_predict(X):
        probs = np.mean([fitted[n].predict_proba(X)[:, 1] for n in voters], axis=0)
        return (probs >= 0.5).astype(int)
    preds, lat = _timed_predict(ensemble_predict, Xte)
    record("ensemble_vote", preds, lat, None, "+".join(voters))

    rows.sort(key=lambda r: r["logical_error_rate"])
    out = {"distance": distance, "p": p, "syndrome_len": shape(circ)["num_detectors"],
           "train_shots": train_shots, "test_shots": test_shots, "models": rows}
    print(f"\n=== breadth sweep  ({kind} code d={distance}, p={p}, "
          f"syndrome_len={out['syndrome_len']}) — ranked by accuracy ===")
    print(f"{'model':<16}{'logical err':>13}{'latency us':>12}{'fit s':>8}   note")
    for r in rows:
        print(f"{r['model']:<16}{r['logical_error_rate']:>13.5f}{r['latency_us']:>12.3f}"
              f"{(r['fit_s'] if r['fit_s'] is not None else '-'):>8}   {r['note']}")
    with open(os.path.join(RESULTS, f"breadth_{kind}_d{distance}.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    for d in (3, 5):
        run(distance=d)
