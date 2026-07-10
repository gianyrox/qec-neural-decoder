"""Decode REAL quantum-hardware syndromes — Google's Sycamore surface-code experiment.

Everything else in this repo runs on Stim (a simulator). This runs the same decoders on the
actual detection events from Google's 2023 experiment "Suppressing quantum errors by scaling
a surface code logical qubit" (Nature 614, 676) — real d=3 and d=5 surface-code memory runs
on the Sycamore processor. Data: Zenodo 6804040 (google_qec3v5_experiment_data.zip).

Why this matters. Real hardware has correlated, non-uniform noise that a simulator's uniform
model does not capture. MWPM decodes from the circuit's *modeled* error graph, so it leaves
that correlation on the table. A neural decoder TRAINED ON THE REAL DETECTION EVENTS can pick
up the correlation and beat MWPM — which is the single most-cited reason to use ML decoders,
and the one result in the landscape doc that was demonstrated on real hardware. This script
tests exactly that: MWPM (from the experiment's circuit) vs a neural decoder trained on a
split of the real shots, both scored on held-out real shots.

Each experiment folder holds:  circuit_noisy.stim,  detection_events (b8),  obs_flips_actual.
We load via Stim, so the format details are Stim's problem, not ours.

Run:  python -m src.hardware /path/to/unzipped/experiment/root
"""
from __future__ import annotations
import glob
import os
import sys
import numpy as np
import stim

from .mwpm import MWPMDecoder, logical_error_rate
from .neural import NeuralDecoder


def _find(folder, *names):
    for nm in names:
        hits = glob.glob(os.path.join(folder, "**", nm), recursive=True)
        if hits:
            return sorted(hits)[0]
    return None


def load_experiment(folder):
    """Load (circuit, detection_events uint8 [shots,dets], obs_flips uint8 [shots,obs])
    from one Google experiment folder, using Stim's shot-data readers."""
    circ_path = _find(folder, "circuit_noisy.stim", "circuit.stim", "*.stim")
    det_path = _find(folder, "detection_events.b8", "detection_events*.b8", "detection_events*")
    obs_path = _find(folder, "obs_flips_actual.01", "obs_flips_actual*", "obs_flips*")
    if not (circ_path and det_path and obs_path):
        raise FileNotFoundError(f"missing files in {folder}: "
                                f"circuit={circ_path} det={det_path} obs={obs_path}")
    circuit = stim.Circuit.from_file(circ_path)
    ndet = circuit.num_detectors
    nobs = circuit.num_observables
    det_fmt = "b8" if det_path.endswith(".b8") else "01"
    obs_fmt = "01" if obs_path.endswith(".01") else "b8"
    det = stim.read_shot_data_file(path=det_path, format=det_fmt,
                                   num_detectors=ndet, num_observables=0)
    obs = stim.read_shot_data_file(path=obs_path, format=obs_fmt,
                                   num_detectors=0, num_observables=nobs)
    return circuit, det.astype(np.uint8), obs.astype(np.uint8)


def _google_pred_ler(folder, name, obs_actual, idx):
    """LER of one of Google's own decoders on the SAME held-out shots (for context)."""
    path = _find(folder, f"obs_flips_predicted_by_{name}.01")
    if not path:
        return None
    nobs = obs_actual.shape[1]
    pred = stim.read_shot_data_file(path=path, format="01",
                                    num_detectors=0, num_observables=nobs).astype(np.uint8)
    return logical_error_rate(pred[idx], obs_actual[idx])


def run(folder, train_frac=0.5, seed=1):
    """MWPM (from the circuit) vs a neural decoder trained on real shots — both on held-out
    real shots — with Google's own decoder LERs on the same shots for context."""
    circuit, det, obs = load_experiment(folder)
    n = len(det)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    ntr = int(n * train_frac)
    tr_idx, te_idx = perm[:ntr], perm[ntr:]
    Xtr, otr = det[tr_idx], obs[tr_idx]
    Xte, ote = det[te_idx], obs[te_idx]

    mwpm = MWPMDecoder(circuit)
    mler = logical_error_rate(mwpm.decode_batch(Xte), ote)
    neural = NeuralDecoder(hidden=(256, 256)).fit(Xtr, otr)
    nler = logical_error_rate(neural.decode_batch(Xte), ote)

    # Google's own decoders, scored on the identical held-out shots
    g_pm = _google_pred_ler(folder, "pymatching", obs, te_idx)
    g_cm = _google_pred_ler(folder, "correlated_matching", obs, te_idx)
    g_tn = _google_pred_ler(folder, "tensor_network_contraction", obs, te_idx)

    tag = os.path.basename(folder.rstrip("/"))
    extra = f"  [google: pm {g_pm:.4f}" if g_pm is not None else "  ["
    if g_cm is not None: extra += f"  corr {g_cm:.4f}"
    if g_tn is not None: extra += f"  tn {g_tn:.4f}"
    extra += "]"
    print(f"{tag:<30} shots={n:>6} dets={circuit.num_detectors:>3}  "
          f"MWPM {mler:.4f}  neural {nler:.4f}  "
          f"{'NEURAL<MWPM' if nler < mler else 'mwpm<=neural'}{extra}")
    return {"experiment": tag, "shots": n, "detectors": circuit.num_detectors,
            "mwpm_ler": round(float(mler), 5), "neural_ler": round(float(nler), 5),
            "google_pymatching_ler": round(float(g_pm), 5) if g_pm is not None else None,
            "google_correlated_ler": round(float(g_cm), 5) if g_cm is not None else None,
            "google_tensornet_ler": round(float(g_tn), 5) if g_tn is not None else None}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/google_qec"
    # each leaf folder with a circuit is one experiment
    circuits = glob.glob(os.path.join(root, "**", "circuit_noisy.stim"), recursive=True)
    folders = sorted({os.path.dirname(c) for c in circuits})
    if not folders:
        print(f"no experiment folders under {root}")
        sys.exit(1)
    print(f"found {len(folders)} experiments under {root}\n")
    for f in folders:
        try:
            run(f)
        except Exception as e:
            print(f"{os.path.basename(f):<28} ERROR: {e}")
