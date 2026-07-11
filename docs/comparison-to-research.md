# How this project compares to the QEC-decoder research

An honest placement of this repo against the published literature. Short version: this is a
**study-grade reference implementation** built solo on a consumer GPU. It does not claim to
be a state-of-the-art decoder. Its value is methodological rigor, correct validation against
real hardware and reference decoders, and reproducing the field's known results — including
the honest accuracy/latency framing most papers skip.

## The landscape

| Decoder | Accuracy vs MWPM | Real-time (~1 µs)? | Max distance | Notes / source |
|---|---|---|---|---|
| MWPM / PyMatching | the baseline | yes at small d, no by d≥5–7 | any (slows) | Higgott & Gidney, arXiv:2105.13082 |
| Union–Find | ≈ MWPM, slightly worse | yes (near-linear) | large | Delfosse–Nickerson |
| Riverlane (Local/Collision Clustering) | ≈ MWPM | **yes — real FPGA, <1 µs target** | production | the decoder-first company |
| **AlphaQubit** (DeepMind) | **beats MWPM + correlated matching**; most accurate on the *same* Sycamore data used here | **no — >10 µs/round even at d=3** | d=11 sim | Nature 2024 |
| Chalmers GNN (Lange, Granath) | beats MWPM to d=9 (sim); **matches MWPM on real Google rep-code data** | projected | d=9 | arXiv:2307.01241 — strongest verified real-hardware neural result |
| CNN + "mop-up" (Gicev, Usman) | — | projected, "distance-independent" (not measured) | d>1000 (projected) | Quantum 7, 1058 |
| Astra / GraphQEC (qLDPC GNNs) | 18–36× better than BP-OSD / PyMatching on their codes | O(T) projected | large (projected) | arXiv:2408.07038, 2502.19971 |
| Google correlated-matching / tensor-network | beat plain matching on real data | TN exponentially slow | d=5 real | shipped in the Zenodo dataset decoded here |
| **This project** | **matches MWPM via the hybrid; does not beat it standalone** | **yes at d≤5 (FLOP estimate)** | d=7 sim, d=5 real, d=9 MWPM-only | reference/study |

## Where this project holds up

1. **Same tools and same data as the pros.** Stim + PyMatching is the standard stack. The
   decoders are validated on the **identical real Sycamore d=3/d=5 dataset AlphaQubit used**
   (Zenodo 6804040), and our MWPM reproduces Google's own pymatching *to the digit*. Most
   informal projects never touch real hardware data or check correctness against a reference.

2. **Honest latency is the methodological contribution.** The field's own summary is that
   *latency is the unsolved problem* — AlphaQubit is "~10× too slow at d=3." Most neural-decoder
   papers report accuracy and either omit latency or quote wall-clock GPU numbers that are not
   deployment-realistic. This repo puts every decoder on one accuracy-vs-latency chart with the
   1 µs line drawn, using a consistent honest methodology (FLOP-intrinsic for nets, measured
   compiled C++ for MWPM). That framing is the thing the literature says is missing.

3. **The confidence-gated hybrid is a real published idea, independently reproduced.** Fast
   neural fast-path + escalate the low-confidence tail (~3–6%) to MWPM, accuracy rising toward
   MWPM — a pattern in the recent literature (e.g. arXiv:2607.05814). The ConvGRU/Conv3d hybrids
   here implement it and it works (surface d=5: 0.006 @ 0.97 µs, matching MWPM under budget).

4. **Correct physics.** Circuit-level threshold ≈ 0.67% (surface) / 5.65% (repetition), both
   in the literature band. The pipeline reproduces the defining threshold crossing.

## Where it falls short of SOTA (candidly)

- **It does not beat MWPM on accuracy.** AlphaQubit does; here the nets match MWPM at best,
  and only via the hybrid. Closing that gap is a DeepMind-scale effort (TPU pretraining, huge
  data) not replicable solo.
- **Small distances.** d≤7 simulated / d≤5 on real hardware, vs AlphaQubit's d=11.
- **The GNN is a toy** vs. the engineered Chalmers / GraphQEC graph decoders — documented
  honestly (FINDINGS §13): it learns only after positional encodings + edge weights and does
  not close d=7.
- **d=7 is a hard wall, confirmed on GPU.** Scaling the Conv3d up (RX 7600, ROCm) made it
  *worse and slower* (FINDINGS §15) — the gap is architectural, not compute.
- **Latency is a FLOP estimate**, not a real FPGA/ASIC implementation like Riverlane's.

## Bottom line

This sits where a strong solo study should: methodologically honest, correctly validated
against real hardware and reference decoders, reproducing the field's known results
(decoding is nonlinear, structure helps, the hybrid navigates the trilemma, latency is the
wall). It reaches the frontier and *names* what is open rather than overclaiming. The one
axis where it is arguably ahead of typical papers is latency honesty.

*Sources: `docs/ml-qec-decoders-landscape.md` (full cited landscape). Key refs: Nature 2024
(AlphaQubit); arXiv:2105.13082 (PyMatching); 2307.01241 (Chalmers GNN); Quantum 7 1058
(CNN mop-up); 2408.07038 (Astra); 2502.19971 (GraphQEC); Zenodo 6804040 (Google data).*
