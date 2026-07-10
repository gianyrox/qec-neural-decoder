"""The repetition code as a noisy memory experiment, built with Stim.

WHAT THE REPETITION CODE IS
---------------------------
The simplest quantum error-correcting code. Encode one logical bit across `d` data
qubits (all |0> or all |1>). Between the data qubits sit `d-1` parity-check qubits;
each checks whether its two neighbours agree. A single bit-flip on one data qubit
makes its two adjacent checks fire — that pattern of fired checks is the SYNDROME.
The decoder's job: from the syndrome, infer which qubits flipped and undo it, without
ever measuring the data (which would destroy the logical state).

We run it as a `d`-round MEMORY experiment: prepare the logical state, measure the
parity checks `rounds` times (so measurements are themselves noisy), then read out.
Stim compiles this into a circuit and, crucially, gives us the DETECTOR ERROR MODEL —
the graph of which noise events flip which detectors — which is what both the MWPM
baseline and the neural decoder consume.

This file is a thin, documented wrapper around `stim.Circuit.generated` so the rest of
the project treats "the code" as a single configurable object.
"""
from __future__ import annotations
import stim


def build_repetition_code(distance: int = 5, rounds: int | None = None,
                          p: float = 0.05, circuit_level: bool = False) -> stim.Circuit:
    """Build a distance-`distance` repetition-code memory experiment.

    Parameters
    ----------
    distance : number of data qubits = code distance d. Corrects up to (d-1)/2 flips.
    rounds   : number of noisy syndrome-measurement rounds (default: distance).
    p        : a single physical error rate applied to gates, resets, and measurements
               (one knob so the threshold sweep is clean).
    circuit_level : if True, also add DEPOLARIZE after every Clifford (the two-qubit gate
               noise). This is the difference between a *phenomenological* model (data +
               measurement noise only, the default) and a *circuit-level* model (gate noise
               too — what real hardware has, and what threshold numbers are quoted against).
    """
    if rounds is None:
        rounds = distance
    return stim.Circuit.generated(
        "repetition_code:memory",
        rounds=rounds,
        distance=distance,
        after_clifford_depolarization=p if circuit_level else 0.0,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def build_surface_code(distance: int = 3, rounds: int | None = None,
                       p: float = 0.01, circuit_level: bool = False) -> stim.Circuit:
    """Build a distance-`distance` ROTATED surface-code memory experiment (the 2D code
    every FTQC company runs). Same one-knob noise as the repetition code, so the whole
    pipeline — MWPM, the MLP/CNN decoders, the breadth sweep — works unchanged; only the
    code object differs. Surface-code detectors carry (x, y, time) coordinates, so the
    structured/CNN paths see a genuine 2D+time grid. `circuit_level=True` adds two-qubit
    gate noise (see build_repetition_code)."""
    if rounds is None:
        rounds = distance
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        rounds=rounds,
        distance=distance,
        after_clifford_depolarization=p if circuit_level else 0.0,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def build_code(kind: str = "repetition", **kw) -> stim.Circuit:
    """Dispatch: kind in {'repetition', 'surface'}."""
    if kind == "repetition":
        return build_repetition_code(**kw)
    if kind == "surface":
        return build_surface_code(**kw)
    raise ValueError(f"unknown code kind {kind!r}")


def detector_error_model(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """The decode graph: which noise mechanisms flip which detectors + observables.
    `decompose_errors=True` splits hyed­ges into matchable edges so MWPM can use it."""
    return circuit.detector_error_model(decompose_errors=True)


def shape(circuit: stim.Circuit) -> dict:
    """Handy dimensions of the decoding problem for a given circuit."""
    return {
        "num_detectors": circuit.num_detectors,      # syndrome length (NN input size)
        "num_observables": circuit.num_observables,  # logical bits to predict
    }
