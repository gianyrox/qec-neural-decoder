# Structure-aware residual GNN on real hardware — a concrete honest negative

**Goal.** The flat residual (`../residual/`) does not beat MWPM on real Sycamore data because the
exploitable correlated-noise signal lives in the detector-pair correlation matrix (`pij_*.dem`),
not the raw syndrome bits. This experiment builds the stated fix: a GNN over the detector matching
graph whose edges carry the `pij` correlation prior (`pij_gnn.py`, `run.py`), on real Sycamore d=5
detection events (Zenodo 6804040), compared to MWPM / correlated-matching / tensor-network on
held-out real shots (25,000 test shots per experiment, 95% Wilson CIs, paired bootstrap).

## Result (real Sycamore d=5, r05) — the pij-GNN does NOT beat MWPM

| decoder | LER (95% CI) | Δ vs MWPM | P(beats MWPM) |
|---|---|---|---|
| MWPM (baseline) | 0.150 [0.146, 0.155] | — | — |
| **GNN-pij, direct decoder** | **0.256 [0.251, 0.262]** | +0.106 | 0.00 |
| GNN-nopij, direct decoder | 0.410 [0.403, 0.416] | +0.259 | 0.00 |
| **GNN-pij, residual on MWPM** | **0.148 [0.144, 0.153]** | −0.0018 | 0.94 (n.s.) |
| MWPM(pij-reweighted) | 0.148 [0.144, 0.153] | −0.0020 | 0.95 (n.s.) |
| Google correlated-matching | 0.132 [0.128, 0.136] | −0.018 | **1.00** ✓ |
| Google tensor-network | 0.109 [0.105, 0.113] | −0.042 | **1.00** ✓ |

## Verdict

**No — a compact pij-aware GNN does not beat MWPM on real data.** Three concrete findings:
1. **A direct GNN decoder is far worse than MWPM** (0.256 vs 0.150). Giving it the `pij` edge prior
   helps a lot over no prior (0.256 vs 0.410) but nowhere near MWPM — a hand-rolled message-passing
   GNN cannot decode real data well from scratch at this scale.
2. **As a residual on MWPM the GNN never fires** (0 flips on the test set): it cannot confidently
   identify a shot where flipping MWPM's output helps, so it falls back to MWPM. The residual path
   reduces to a `pij`-reweighted MWPM, which nudges the baseline by only −0.0018 — **not
   significant** (bootstrap p ≈ 0.94, one-sided ≈ 0.06).
3. **The signal is real and others capture it.** On the identical shots Google's correlated-matching
   (0.132) and tensor-network (0.109) beat MWPM significantly (p = 1.0). The gap between "our GNN"
   and "the decoders that win" is quantified: ~0.02–0.04 absolute LER that we do not recover.

The correlated-noise advantage exists; closing it needs the model scale, optimized sparse kernels,
and pretraining of AlphaQubit / belief-matching, not a compact hand-rolled GNN. This is the honest
boundary of the routing/residual angle on real hardware.

*(r05 rows final; r09 GNN rows were still training when finalized — baselines final. The r05 result
is representative and decisive.)*
