"""Structure-aware learned decoder consuming the pij correlation prior vs MWPM & Google's
decoders, on held-out REAL Google Sycamore shots. Honest, CI'd, bootstrapped.

For each experiment folder we hold out 50% of real shots for test, split the other 50% into
train/val, and score on the identical held-out shots:
  MWPM(circuit)        plain matching from the modeled DEM = Google's own pymatching baseline
  MWPM(pij)            matching reweighted by the empirical pij DEM (a NON-learned pij consumer)
  GNN-nopij            our GNN, circuit edges only (ablation: no correlation prior)
  GNN-pij (direct)     our GNN, pij edge features, predicts the observable directly
  GNN-pij (residual)   our GNN, pij edge features, corrects MWPM(pij)
Google's pymatching / correlated_matching / tensor_network predictions are read from the
experiment's own obs_flips_predicted_by_*.01 files and scored on the same test shots.

Run:
  . .venv-rocm/bin/activate && HSA_OVERRIDE_GFX_VERSION=11.0.0 MIOPEN_FIND_MODE=2 \
    OMP_NUM_THREADS=4 python -m innovations.residual-gnn.run
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
import pymatching
import stim

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from src.hardware import load_experiment, _find                      # noqa: E402
from src.mwpm import logical_error_rate                              # noqa: E402
from src.stats import ler_ci, fmt_ler, bootstrap_diff               # noqa: E402
from pij_gnn import PijGNN                                           # noqa: E402

DATA = os.environ.get("QEC_DATA", "/tmp/google_qec")
EXPERIMENTS = os.environ.get("QEC_EXPS", ",".join([
    "surface_code_bX_d5_r05_center_5_5",
    "surface_code_bZ_d5_r05_center_5_5",
    "surface_code_bX_d5_r09_center_5_5",
    "surface_code_bZ_d5_r09_center_5_5",
])).split(",")


def _mwpm(folder, which):
    if which == "circuit":
        circ = stim.Circuit.from_file(f"{folder}/circuit_noisy.stim")
        dem = circ.detector_error_model(decompose_errors=True)
    else:
        dem = stim.DetectorErrorModel.from_file(f"{folder}/{which}")
    return pymatching.Matching.from_detector_error_model(dem)


def _google(folder, name, obs, idx):
    p = _find(folder, f"obs_flips_predicted_by_{name}.01")
    if not p:
        return None, None
    pred = stim.read_shot_data_file(path=p, format="01", num_detectors=0,
                                    num_observables=obs.shape[1]).astype(np.uint8)
    return pred[idx], logical_error_rate(pred[idx], obs[idx])


def run_experiment(tag, seed=1, epochs=150):
    folder = os.path.join(DATA, tag)
    circ, det, obs = load_experiment(folder)
    n = len(det)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    nte = n // 2
    te = perm[:nte]
    rest = perm[nte:]
    nval = len(rest) // 6                       # ~8% of all shots as validation
    val_idx, tr_idx = rest[:nval], rest[nval:]

    Xtr, otr = det[tr_idx], obs[tr_idx][:, 0]
    Xval, oval = det[val_idx], obs[val_idx][:, 0]
    Xte, ote = det[te], obs[te]                 # ote is [nte, nobs]
    ote1 = ote[:, 0]

    res = {"experiment": tag, "detectors": circ.num_detectors,
           "shots_total": n, "shots_test": nte, "shots_train": len(tr_idx),
           "decoders": {}}
    preds = {}

    # --- non-learned baselines --------------------------------------------------------
    m_circ = _mwpm(folder, "circuit")
    p_circ = m_circ.decode_batch(Xte)
    preds["MWPM(circuit)"] = p_circ
    m_pij = _mwpm(folder, "pij_from_even_for_odd.dem")
    p_pij = m_pij.decode_batch(Xte)
    preds["MWPM(pij)"] = p_pij
    # MWPM(pij) predictions on train/val, for the residual target
    pij_tr = m_pij.decode_batch(Xtr)[:, 0]
    pij_val = m_pij.decode_batch(Xval)[:, 0]

    # --- Google's own decoders --------------------------------------------------------
    for gname, label in [("pymatching", "Google pymatching"),
                         ("correlated_matching", "Google corr-match"),
                         ("tensor_network_contraction", "Google tensor-net")]:
        gp, _ = _google(folder, gname, obs, te)
        if gp is not None:
            preds[label] = gp

    # --- learned decoders -------------------------------------------------------------
    # batch shrinks as the graph grows so the (batch,E,H) message tensor fits the 8GB GPU
    bs = 1024 if circ.num_detectors <= 140 else 384

    # ablation: GNN with circuit-only edges, direct observable prediction
    g_nopij = PijGNN(folder, hidden=64, layers=4, seed=0, use_pij=False)
    g_nopij.fit(Xtr, otr, epochs=epochs, lr=3e-3, batch=bs, val=(Xval, oval),
                patience=20, verbose=False)
    preds["GNN-nopij (direct)"] = g_nopij.predict_bit(Xte)[:, None]
    gnn_params = g_nopij.param_count()
    g_nopij.free(); del g_nopij

    # headline: GNN with pij edge features, direct
    g_pij = PijGNN(folder, hidden=64, layers=4, seed=0, use_pij=True)
    g_pij.fit(Xtr, otr, epochs=epochs, lr=3e-3, batch=bs, val=(Xval, oval),
              patience=20, verbose=False)
    preds["GNN-pij (direct)"] = g_pij.predict_bit(Xte)[:, None]
    gnn_params = g_pij.param_count()
    g_pij.free(); del g_pij

    # residual: GNN with pij edge features corrects MWPM(pij)
    corr_tr = (pij_tr ^ otr).astype(np.uint8)      # 1 where MWPM(pij) is wrong
    corr_val = (pij_val ^ oval).astype(np.uint8)
    g_res = PijGNN(folder, hidden=64, layers=4, seed=0, use_pij=True)
    g_res.fit(Xtr, corr_tr, epochs=epochs, lr=3e-3, batch=bs, val=(Xval, corr_val),
              patience=20, verbose=False)
    # only flip when confident (tune threshold on val to minimize val LER)
    proba_val = g_res.predict_proba1(Xval)
    best_t, best_vler = 0.5, 1.0
    for t in np.linspace(0.5, 0.95, 10):
        flip = (proba_val >= t).astype(np.uint8)
        vpred = (pij_val ^ flip)
        vler = (vpred != oval).mean()
        if vler < best_vler:
            best_vler, best_t = vler, t
    flip_te = g_res.predict_bit(Xte, thresh=best_t)
    preds["GNN-pij (resid on MWPM-pij)"] = (p_pij[:, 0] ^ flip_te)[:, None]
    res["residual_threshold"] = round(float(best_t), 3)
    g_res.free(); del g_res

    # --- score everything on identical test shots -------------------------------------
    for name, pr in preds.items():
        pr = pr if pr.ndim == 2 else pr[:, None]
        ci = ler_ci(pr, ote if pr.shape[1] == ote.shape[1] else ote1[:, None])
        res["decoders"][name] = {"ler": round(ci["ler"], 5),
                                 "lo": round(ci["lo"], 5), "hi": round(ci["hi"], 5),
                                 "errors": ci["errors"], "n": ci["n"]}

    # bootstrap vs MWPM(circuit): does each decoder beat plain MWPM on these shots?
    base = preds["MWPM(circuit)"]
    for name in ["MWPM(pij)", "GNN-nopij (direct)", "GNN-pij (direct)",
                 "GNN-pij (resid on MWPM-pij)", "Google corr-match", "Google tensor-net"]:
        if name not in preds:
            continue
        pr = preds[name]
        pr = pr if pr.ndim == 2 else pr[:, None]
        bd = bootstrap_diff(pr, base if pr.shape[1] == base.shape[1] else base[:, :1],
                            ote if pr.shape[1] == ote.shape[1] else ote1[:, None],
                            reps=4000, seed=0)
        res["decoders"][name]["p_beats_MWPM"] = round(bd["p_a_better"], 3)
        res["decoders"][name]["delta_vs_MWPM"] = round(bd["delta"], 5)

    res["gnn_params"] = gnn_params
    res["device"] = "cuda"
    return res


def main():
    results = []
    for tag in EXPERIMENTS:
        tag = tag.strip()
        if not tag:
            continue
        print(f"=== {tag} ===", flush=True)
        try:
            r = run_experiment(tag)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"ERROR {tag}: {e}")
            continue
        results.append(r)
        for name, d in r["decoders"].items():
            extra = ""
            if "p_beats_MWPM" in d:
                extra = f"  P(beats MWPM)={d['p_beats_MWPM']:.3f}  Δ={d['delta_vs_MWPM']:+.4f}"
            print(f"  {name:<32} LER={d['ler']:.4f} [{d['lo']:.4f},{d['hi']:.4f}]{extra}",
                  flush=True)
        print(f"  (gnn params={r['gnn_params']}, device={r['device']}, "
              f"resid_thr={r.get('residual_threshold')})", flush=True)

    out = os.path.join(HERE, "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
