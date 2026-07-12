# MWPM + learned residual on REAL Google Sycamore data

## Method (3 sentences)

MWPM decodes each syndrome from the circuit's *uniform* detector error model, so it ignores
the hardware's correlated, non-uniform noise — exactly the noise Google's own
correlated-matching and tensor-network decoders exploit to beat plain MWPM on this data.
We test whether a *tiny learned residual* recovers any of that gap: a small classifier
(LogisticRegression or a depth-4 HistGradientBoosting) is trained on the real train shots
to predict "is MWPM wrong on this syndrome" from the detection bits (plus MWPM's own
predicted observable), and the combined decoder flips MWPM's answer wherever the residual
fires — the flip threshold is tuned on an inner validation split held out of train, never on
test. Everything is scored on a held-out 50% of the real shots with Wilson CIs, and a paired
bootstrap tests whether combined < MWPM on the identical test shots.

Data: Google Sycamore surface-code memory experiments, Zenodo 6804040
(`google_qec3v5_experiment_data.zip`), real detection events + `obs_flips_actual`. 50,000
shots per experiment, split 50/50 train/test (seed 1). **This is real quantum-hardware data,
not simulation.** Reproduce: `python -m innovations.residual.residual_mvp /tmp/google_qec`.

## Results (real data, 25,000 test shots each, 95% Wilson CI)

Primary residual = HistGradientBoosting (`+resid` below); the linear LogisticRegression
residual behaved the same or weaker (it almost never flips — see `results.json`).

| Experiment | dets | MWPM LER | **MWPM + residual** | Δ | P(comb<MWPM) | Google corr-match | Google tensor-net |
|---|---|---|---|---|---|---|---|
| bZ d5 r05 | 120 | 0.1464 [.1420,.1508] | 0.1464 [.1420,.1508] | +0.0000 | 0.46 | 0.1275 [.1234,.1317] | **0.1045 [.1007,.1083]** |
| bX d5 r05 | 120 | 0.1463 [.1420,.1507] | 0.1463 [.1420,.1507] | +0.0000 | 0.00 | 0.1282 [.1241,.1324] | **0.1071 [.1033,.1110]** |
| bZ d3 r05 (c 3_5) | 40 | 0.1519 [.1475,.1564] | 0.1507 [.1463,.1552] | −0.0012 | 0.90 | 0.1406 [.1363,.1449] | **0.1250 [.1210,.1292]** |
| bX d3 r05 (c 3_5) | 40 | 0.1580 [.1535,.1625] | 0.1564 [.1519,.1609] | −0.0016 | 0.92 | 0.1473 [.1429,.1517] | **0.1284 [.1244,.1326]** |

`P(comb<MWPM)` = fraction of 4,000 paired bootstrap resamples in which the combined decoder
had the lower LER (one-sided significance signal; ~0.95+ would be a convincing win).

## Verdict — did we beat MWPM? No (not reliably).

**The residual does not beat MWPM on this real hardware data.** On both d=5 experiments it is a
dead wash: the residual learns there is nothing safe to flip and falls back to MWPM
(Δ = 0.0000). On the two smaller d=3 experiments it nudges the LER down by ~0.0012–0.0016
absolute, but the change is **not statistically significant** — the Wilson CIs overlap almost
completely and the bootstrap P(better) tops out at 0.92 (one-sided p ≈ 0.08, short of 0.05).
Across four experiments there is no reliable improvement over plain MWPM.

**The gap is real, but this method doesn't capture it.** Google's own decoders on the *same*
test shots show how much correlated-noise signal is actually on the table:
- correlated-matching cuts LER ~13% relative below MWPM (e.g. bZ d5: 0.1464 → 0.1275),
- tensor-network cuts it ~29% relative (bZ d5: 0.1464 → **0.1045**), and these are
  clean, non-overlapping-CI wins.

So there is a large, genuine correlated-noise gap — the residual just recovers ~0% of it.

**Why it fails (mechanism).** The exploitable structure lives in the space-time *correlation
matrix* between detector pairs (Google ships it as `pij_from_*.dem`), which correlated-matching
and TN use to **reweight the matching graph** before decoding. MWPM's residual errors are
precisely the shots where the syndrome is *consistent with a lower-weight wrong correction* —
they are logical-class ambiguities that are largely **unidentifiable from the raw syndrome
bits alone**. A generic classifier reading 40–120 syndrome bits from 25k shots can memorize
train-specific flips (the depth-unlimited GBM did exactly this in an earlier run: train LER
0.128 but test LER *rose* to 0.156), but it cannot generalize a correction MWPM already
proved it can't localize. On d=3 (40 detectors, smaller hypothesis space) a whisper of signal
survives; on d=5 it is gone.

## How to go deeper

1. **Structure-aware residual (the actual fix).** Feed the model the correlation prior, not
   raw bits: reweight the MWPM graph per-shot using `pij_from_even_for_odd.dem` /
   `pij_from_odd_for_even.dem` (this is literally how Google's correlated-matching wins), or
   learn edge-weight corrections on the decoding *graph* rather than a flat syndrome→flip map.
   A GNN over the detector graph (the repo already has `src/gnn.py`) is the right hypothesis
   class here; a flat MLP/GBM is not.
2. **More rounds / more distances.** r05 is deliberately low-round (more signal per shot). The
   dataset has r01…r25 for d3 and d5; sweeping rounds would show whether any residual signal
   grows or shrinks with circuit depth, and whether the d=3 nudge is a small-code artifact.
3. **Soft combination instead of hard XOR.** Blend MWPM's implied likelihood with the residual
   probability (belief-style) rather than a binary flip; Google's `belief_matching` file is a
   ready in-dataset comparison point for that direction.
4. **Directly target the ~29% TN gap.** The honest bar isn't "beat MWPM by a hair" — it's close
   the MWPM→tensor-network gap. That needs a decoder that consumes the noise correlations, which
   is where the field's real ML-decoder wins (and Google's non-ML correlated decoders) come from.

**Bottom line:** a flat learned residual on top of MWPM is a clean *negative* result on real
Sycamore data — it does not beat MWPM, and it recovers essentially none of the large correlated-
noise gap that Google's correlated-matching (~13%) and tensor-network (~29%) decoders capture.
The lesson is specific and useful: the signal is in the noise *correlations*, so a decoder has
to consume the correlation structure (graph reweighting / GNN), not a nonlinear function of the
raw syndrome bits.
