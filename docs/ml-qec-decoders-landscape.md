# ML decoders for quantum error correction — an honest landscape

*Deep-research report. 22 sources fetched, 104 claims extracted, 24 confirmed / 1 killed
by 3-vote adversarial verification. Compiled 2026-07-09.*

**Bottom line.** On *accuracy*, neural decoders already beat the classical baselines in
simulation (GNNs, CNNs, temporal GNNs) — but almost entirely at small distances,
favorable error rates, and **in simulation, not on hardware**. The unsolved problem is
**latency**: the flagship neural decoder (Google DeepMind's **AlphaQubit**) exceeds
**10 µs per round even at distance 3 — roughly 10× too slow** for the ~1 µs real-time
budget. And improved *classical* belief propagation (IBM's Relay-BP) may make neural
decoders unnecessary for real-time decoding. So the open frontier is not "can a neural
net be accurate?" (yes) but "can it be accurate *and* fast enough to run in the loop,
and where does it actually beat improved classical decoders?" That accuracy/latency
frontier is exactly what this project measures.

---

## 1. The decoding problem and the real-time constraint

QEC measures parity checks (stabilizers) every cycle; the pattern of fired checks is the
**syndrome**. A **decoder** maps the syndrome to a correction — without measuring the
data qubits. On superconducting hardware a syndrome arrives roughly every **1 µs**, and
the decoder must keep pace: if per-round decode time exceeds the syndrome rate, syndromes
pile up and the effective clock collapses exponentially — **Terhal's backlog problem**
(2013). So a decoder has three coupled demands — **accuracy, latency, bandwidth** — and
improving one usually costs another. That is the trilemma.

## 2. Classical baselines (what a neural decoder must beat)

- **Minimum-Weight Perfect Matching (MWPM)** via **PyMatching** — the standard
  surface/repetition-code baseline. Its "local matching" variant reaches near-identical
  accuracy to full MWPM while running orders of magnitude faster than Blossom-V/NetworkX
  (Higgott, arXiv:2105.13082). *This is the baseline in this repo.*
- **Union-Find** (Delfosse–Nickerson) — comparable threshold to MWPM with near-linear
  amortized time; the fast-but-slightly-less-accurate corner. *(Note: a claim that
  union-find decodes < 1 µs up to d≤21 was **refuted** in verification — treat such
  latency numbers as hardware/implementation-specific.)*
- **Belief Propagation + Ordered Statistics Decoding (BP+OSD)** — the standard for
  **qLDPC** codes, whose non-local checks break matching. BP alone gets stuck; OSD
  post-processing fixes it but is slow.

## 3. Neural decoders — the papers and architectures

| Decoder | Architecture | Claim (simulation unless noted) | Source |
|---|---|---|---|
| **Chalmers GNN** (Lange, Granath et al.) | graph neural net on the detector graph | beats MWPM on circuit-level noise up to d=9 even when MWPM has full error-model info; **matches MWPM on real Google repetition-code hardware data** | arXiv:2307.01241 |
| **CNN + "mop-up"** (Gicev, Hollenberg, Usman) | CNN + residual cleanup | scales past **d>1000** (>4M qubits); ANN stage "in principle distance-independent" *(latency is projected, not measured)* | Quantum 7, 1058 |
| **Astra** (Maan & Paler) | learned message-passing on the Tanner graph | higher threshold + orders-of-magnitude lower LER than BP+OSD on bivariate-bicycle (BB) qLDPC codes; Astra+OSD faster than BP+OSD | arXiv:2408.07038 |
| **GraphQEC** (Hu et al.) | code-agnostic temporal GNN, O(T) in cycles | ~18× lower LER than BP-OSD on [[144,12,12]] BB at p=0.005; ~36% better than PyMatching on a small surface code | arXiv:2502.19971 |
| **AlphaQubit** (Google DeepMind) | recurrent transformer | most accurate decoder on Sycamore surface-code data — **but >10 µs/round at d=3** | Nature 2024 |

Architectures span MLP → CNN → GNN → transformer/RNN. Accuracy wins are real but
**mostly in-distribution simulation at small distance**.

## 4. The trilemma — latency is the unsolved problem

AlphaQubit is accurate and **~10× too slow** at the smallest code. That single fact is
why the field's active work is on *closing the latency gap*, not chasing more accuracy:

- **Confidence-gated hybrid decoding** — a lightweight neural fast-path decodes most
  syndromes and escalates only the low-confidence ones (~3–6%) to MWPM; accuracy rises
  from 99.21% (neural-only) to 99.81% at a 0.95 threshold (arXiv:2607.05814). *This is a
  simple, current idea a math/ML person can implement.*
- **Improved classical BP (IBM Relay-BP)** — chains BP runs with disordered memory to
  escape convergence traps; ~1–2 orders of magnitude lower LER than BP+OSD, and runs on
  **FPGA at 24 ns/iteration** — the honesty check on the whole neural program: classical
  decoders are catching up, and may be "sufficient" for real-time (arXiv:2506.01779).

## 5. Demonstrated on hardware vs simulation

Thin. The strongest verified *real-hardware* neural result is a **GNN matching MWPM on
Google's repetition-code data** — not the surface code, not beating the baseline. Every
other headline (Astra, GraphQEC, CNN-to-d1000) is **simulation-only**, and the
distance-independent-latency claims are *projections*, never measured end-to-end.

## 6. Industry

- **Google Quantum AI / DeepMind** — real-time decoding on Willow (d=5/7); AlphaQubit for
  max accuracy (too slow for real-time as-is).
- **Riverlane** — the decoder-first company: Local Clustering Decoder (<1 µs target),
  MegaQuOp→TeraQuOp roadmap, purpose-built QEC interconnect (commodity PCIe/GPU bottleneck
  past ~300 qubits).
- **IBM** — betting on qLDPC (bivariate-bicycle "gross" code) and Relay-BP for its
  decoding; qLDPC's non-local checks are the hard case.

## 7. Open gaps (where a math/ML person, no lab, can contribute)

1. **No neural decoder has beaten MWPM/BP+OSD on real *surface-code* hardware data.** The
   only real-hardware win is repetition-code, matching (not beating) MWPM.
2. **Is there a durable regime where a neural decoder is *required*** rather than improved
   classical BP (Relay-BP on FPGA)? Undecided — and a fair, reproducible head-to-head is
   missing.
3. **Do these decoders generalize** across noise models and distances without retraining?
   The code-agnostic / generalization claims are all reported **in-distribution**; nobody
   has cleanly shown out-of-distribution transfer.
4. **Real end-to-end latency** of neural and improved-BP decoders on FPGA/ASIC at
   practical distance (d≥11), for both surface and qLDPC — unmeasured.

All four are **simulation-tractable with Stim + PyMatching** — no hardware required.

## 8. Where this project fits

This repo builds the **honest accuracy-vs-latency frontier** most papers omit: on the
repetition code (the one code with a real-hardware neural result), it puts MWPM, a neural
decoder, and a lookup-table decoder on **one accuracy-vs-latency chart with the 1 µs
real-time line drawn** — and (planned) a **confidence-gated hybrid** as the "accurate and
fast" point. It reports latency, not just logical error rate. That directly targets gaps
#2 and #4 in miniature, reproducibly, with no lab.

## Sources (primary)
arXiv:2307.01241 (Chalmers GNN) · Quantum 7 1058 (CNN mop-up) · arXiv:2408.07038 (Astra) ·
arXiv:2502.19971 (GraphQEC) · Nature 2024 (AlphaQubit) · arXiv:2105.13082 (PyMatching) ·
arXiv:2306.09767 (union-find) · arXiv:2607.05814 (confidence-gated hybrid) ·
arXiv:2506.01779 (IBM Relay-BP) · arXiv:1302.3428 (Terhal backlog). 22 sources total.
