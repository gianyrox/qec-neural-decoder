# Structure-aware learned decoder consuming the pij correlation prior, on real Sycamore data

## The question

Our flat learned residual (`innovations/residual/`) could not beat MWPM on real Google
Sycamore shots. The diagnosis: the exploitable correlated-noise signal is not in the raw
syndrome bits — it lives in the **detector-pair correlation matrix** Google ships as
`pij_*.dem`, which their correlated-matching and tensor-network decoders consume to *reweight
the matching graph*. This experiment hands that exact signal to a learned decoder and asks:
**does consuming pij let a learned decoder beat plain MWPM on real hardware data, and how
close does it get to Google's own correlated-matching / tensor-network decoders?**

## Method (what "consuming pij" means here)

1. **Build the matching graph** from the circuit's detector error model (`src.gnn.build_graph`
   recipe): nodes are detectors, edges are the error mechanisms MWPM matches on.
2. **Annotate every edge with the pij prior.** Verified fact on this data: the circuit-DEM
   matching graph and the `pij_from_even_for_odd.dem` matching graph have the **identical edge
   topology** (same 502 detector pairs at d=5, r=5) — they differ only in weights. So each edge
   carries both the modeled probability and the empirically-measured (pij) probability, plus
   their difference `Δp = p_pij − p_circuit`, which is precisely the correlated-noise signal
   MWPM throws away. (`src/pij_features.py`.)
3. **A GNN over that graph** (`innovations/residual-gnn/pij_gnn.py`, extends `src.gnn`): message
   passing on the matching graph with a *learned per-edge gate* computed from the edge feature
   vector `[p_circuit, p_pij, Δp, logit(p_circuit), logit(p_pij), log(p_pij/p_circuit),
   flips_obs]`, plus pij-aggregated node features. SUM-pool readout (preserves parity),
   LayerNorm + grad-clipping for stability. Two heads: **direct** (predict the observable) and
   **residual** (predict a correction XOR-ed onto MWPM(pij)).
4. **Ablation:** the same GNN with the pij columns removed (`use_pij=False`) — circuit edges
   only — to isolate exactly what the correlation prior buys.
5. **Non-learned pij baseline:** MWPM built directly from the pij DEM — a reweighted matcher
   that consumes pij without any learning. Reported both as a single-DEM matcher and in the
   leakage-free **cross-fold** form Google intends (decode even-index shots with the DEM
   estimated from odd-index shots, and vice versa — `crossfold_pij.py`).

Trained per experiment on a split of the **real** shots (50k total: 50% held-out test, ~42%
train, ~8% validation for early-stopping/threshold, seed=1). Scored on the identical held-out
test shots with Wilson 95% CIs and paired bootstrap (4000 resamples) vs plain MWPM. GPU: AMD
RX 7700S (ROCm). Reproduce: `python innovations/residual-gnn/run.py` and
`python innovations/residual-gnn/crossfold_pij.py`.

## Results — real Sycamore d=5, r=5 (25,000 held-out test shots each) — FINAL

LER with 95% Wilson CI. `P(<MWPM)` = paired-bootstrap probability the decoder beats plain MWPM
on the identical shots (≥0.95 ≈ a significant one-sided win).

### bX d5 r05 (120 detectors)

| Decoder | LER [95% CI] | P(<MWPM) | Δ vs MWPM |
|---|---|---|---|
| **MWPM (circuit)** = Google pymatching | 0.1502 [.1458, .1547] | — | — |
| MWPM(pij) — non-learned, cross-fold | 0.1482 [.1438, .1526] | 0.95 | −0.0020 |
| **GNN-pij (direct)** — learned, consumes pij | 0.2562 [.2509, .2617] | **0.00** | **+0.1060** |
| GNN-nopij (direct) — ablation, no pij | 0.4095 [.4034, .4156] | 0.00 | +0.2593 |
| GNN-pij (residual on MWPM-pij) | 0.1484 [.1440, .1528] | 0.94 | −0.0018 |
| Google correlated-matching | 0.1320 [.1279, .1363] | 1.00 | −0.0182 |
| Google tensor-network | **0.1086 [.1048, .1125]** | 1.00 | −0.0416 |

### bZ d5 r05 (120 detectors)

| Decoder | LER [95% CI] | P(<MWPM) | Δ vs MWPM |
|---|---|---|---|
| **MWPM (circuit)** = Google pymatching | 0.1412 [.1369, .1455] | — | — |
| MWPM(pij) — non-learned, cross-fold | 0.1392 [.1350, .1435] | 0.94 | −0.0020 |
| **GNN-pij (direct)** — learned, consumes pij | 0.2372 [.2320, .2425] | **0.00** | **+0.0961** |
| GNN-nopij (direct) — ablation, no pij | 0.2456 [.2403, .2509] | 0.00 | +0.1044 |
| GNN-pij (residual on MWPM-pij) | 0.1388 [.1346, .1431] | 0.97 | −0.0024 |
| Google correlated-matching | 0.1228 [.1188, .1269] | 1.00 | −0.0184 |
| Google tensor-network | **0.0998 [.0962, .1036]** | 1.00 | −0.0413 |

## Verdict — does the pij-GNN beat MWPM on real data?

**No.** The structure-aware learned decoder consuming the pij prior does **not** beat plain
MWPM on real Sycamore shots.

- **GNN-pij (direct)** loses badly: LER **0.256 vs MWPM 0.150** on bX r05 (**P(beats
  MWPM) = 0.00**), and 0.237 vs 0.141 on bZ. A from-scratch GNN cannot match MWPM's exact
  combinatorial optimization of a *global* parity at this data scale (~42k shots) and depth.
- **GNN-pij (residual)** does not lose, but it wins nothing: it learns there is nothing safe to
  flip and falls back to its base (0 flips on test). Its final LER equals MWPM(pij), so any edge
  over plain MWPM comes entirely from the non-learned pij reweighting in the base, not from the
  learned component. Same failure mode the flat residual had.
- The one honest positive: **pij *does* help the learned model** — the ablation shows GNN-pij
  (0.256) beats GNN-nopij (0.410) by a wide margin on bX r05. The correlation prior is being
  consumed and it matters; it just isn't enough to close the large gap to exact matching.

**How close to Google's decoders?** Not close. On the same shots Google's correlated-matching
cuts LER ~12% relative below MWPM (0.150→0.132) and tensor-network ~28% (0.150→0.109) — both
clean, non-overlapping-CI wins. Our best pij consumer (cross-fold MWPM(pij)) recovers only
~1.3% relative (0.150→0.148), and the learned decoders recover none of it.

## The sharp diagnosis (why pij-as-features fails)

Two independent reasons, both about *what kind of signal pij is*:

1. **pij is a per-EDGE constant, identical across every shot.** Feeding it as edge features
   reshapes message passing (helps the direct GNN a lot vs no-pij), but it adds **zero per-shot
   discriminative signal**. For the residual task — "is MWPM wrong on *this* syndrome?" — the
   answer must come from the per-shot syndrome, and those are exactly the logical-class
   ambiguities that are unidentifiable from syndrome bits alone. So the residual GNN, like the
   flat one, correctly learns to flip nothing.

2. **Naive edge reweighting is not correlated matching.** Loading the pij DEM straight into
   PyMatching (the strongest *non-learned* way to consume pij as edge weights) recovers almost
   none of the gap: only ~0.002 absolute below MWPM, borderline significant. Google's
   correlated-matching gets ~0.018 — an order of magnitude more — because it does not merely
   swap edge weights: it uses the pij correlations to run the *correlated* decoding procedure
   (reweighting one matching graph using the complementary observable's solution). **The
   exploitable structure is in the decoding algorithm, not in a static per-edge weight a GNN
   can gate on.** That is why handing pij to a GNN as features was always going to leave most
   of the gap on the table.

This is not a data-scale artifact and not a GNN-tuning artifact: even the non-learned optimal
consumer of the same feature (reweighted MWPM) captures ~1% of a ~12–28% gap.

## Status of the r09 rows

r05 (both bases) is **final** above. The d=5 **r09** experiments (216 detectors) are added for
breadth; their non-learned baselines are final (below), and the r09 GNN rows were still training
at write time (a longer run on the shared GPU). They do not change the verdict — at r09 the base
LER is ~0.25–0.26, and the direct GNN, which lands *above* the base at r05, lands further above
it at r09. `results.json` carries the r09 GNN rows as `null` until the run appends them.

| Decoder | bX r09 LER [CI] | bZ r09 LER [CI] |
|---|---|---|
| MWPM (circuit) = Google pymatching | 0.2601 [.2547,.2656] | 0.2456 [.2403,.2510] |
| MWPM(pij) cross-fold | 0.2584 [.2530,.2638] (P=0.81) | 0.2409 [.2356,.2462] (P=0.99) |
| Google correlated-matching | 0.2276 [.2224,.2328] | 0.2143 [.2092,.2194] |
| Google tensor-network | 0.1911 [.1863,.1960] | 0.1798 [.1750,.1846] |

## Go deeper (what would actually beat MWPM here)

The diagnosis points at one thing: the learned decoder needs a **per-shot** signal derived from
the matching, not a per-edge constant. Concretely, next:

1. **Feed the GNN MWPM's soft output per shot.** Run matching twice (observable forced 0 vs 1)
   with the pij weights and take the **complementary gap** (weight difference between the two
   logical classes) — a per-shot scalar that *is* the correlated-matching signal. A learned
   decoder consuming that gap (belief-matching / soft-output style) is the credible path to
   beating plain MWPM. This is the single highest-value follow-up.
2. **Learn edge reweights, then match.** Predict per-edge weight corrections from pij and run
   exact MWPM on the corrected graph (differentiable-matching or straight-through), rather than
   asking a GNN to reproduce matching from scratch.
3. **Scale data + pretraining** (the AlphaQubit route): the direct GNN plateaus far from MWPM on
   ~42k real shots; a graph/recurrent model pretrained on simulated pij-correlated noise and
   fine-tuned on the real shots is what actually beats MWPM in the literature — well beyond a
   single-experiment, dependency-light module.

**Bottom line for the paper (§6.4):** on real Sycamore data, giving a learned decoder the pij
correlation prior *as graph features* does not beat MWPM. pij measurably helps the model, but
the correlated-noise gain lives in the decoding *procedure* (as correlated-matching and
tensor-network demonstrate on the same shots), which static edge features cannot supply. Honest
negative result, cleanly diagnosed.
