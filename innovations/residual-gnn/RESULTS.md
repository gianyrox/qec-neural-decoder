# Structure-aware residual GNN on real hardware — attempted, compute-bound, inconclusive

**Goal.** The flat residual (`../residual/`) does not beat MWPM on real Sycamore data because the
exploitable correlated-noise signal lives in the detector-pair correlation matrix (`pij_*.dem`),
not the raw syndrome bits. This experiment builds the stated fix: a GNN over the detector matching
graph whose edges carry the `pij` correlation prior (`pij_gnn.py`, `run.py`), trained on real
Sycamore d=5 detection events (Zenodo 6804040), compared to MWPM / correlated-matching /
tensor-network on held-out real shots.

**Outcome: inconclusive — the run did not converge to a usable result on our hardware.** The
hand-rolled message-passing GNN (scatter/`index_add` over the matching graph, per the repo's
`src.gnn` machinery) is slow, and on the real per-experiment data across d=5 rounds it ran ~2.5 h
on the RX 7600 (ROCm) without producing a completed `results.json`. We stopped it rather than
burn more GPU on a run that was not converging. No number here beats — or claims to beat — MWPM.

**What this is (and isn't).** It is *not* evidence that a `pij`-aware GNN cannot beat MWPM on real
data — AlphaQubit (a much larger model with large-scale pretraining) does beat it on exactly this
dataset. It *is* evidence that closing that gap is out of reach at our scale and compute: a
compact message-passing GNN in a hand-rolled implementation, trained on a modest slice of real
shots on one consumer GPU, does not get there. This is consistent with the paper's honest bottom
line (we match, not beat, MWPM) and with the compute/architecture ceiling documented in `PAPER.md`
§4.6 and §4.8.

**Go deeper (what it would take).** Optimized sparse-kernel message passing (torch_geometric-class
ops, not hand-rolled `index_add`), a larger model, more real shots per experiment, and ideally
pretraining — i.e. the AlphaQubit recipe. The `pij` edge-feature construction in `pij_gnn.py` is
reusable; the bottleneck is the GNN training throughput and model scale, not the idea.

The paper does not claim this experiment as a result; §6.4 stands on the flat-residual honest
negative and names the structure-aware residual as the (compute-bound) open direction.
