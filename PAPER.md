# Neural decoders for quantum error correction: navigating the accuracy/latency trilemma

**Gianangelo Dichio** · [github.com/gianyrox/qec-neural-decoder](https://github.com/gianyrox/qec-neural-decoder) · July 2026

---

## Abstract

A quantum error-correction (QEC) decoder must convert each round of syndrome measurements
into a correction within the time the hardware takes to produce the next round —
approximately one microsecond on superconducting qubits. Falling behind lets the syndrome
backlog grow without bound. The exact algorithm, minimum-weight perfect matching (MWPM), is
accurate but its latency grows with code distance and crosses the real-time budget by
distance five. We study a ladder of machine-learned decoders on the repetition code and the
rotated surface code, benchmarked against MWPM under a FLOP-intrinsic latency methodology,
and characterise the resulting accuracy/latency trade-off. The methodology is the contribution:
applied honestly it overturns several optimistic claims, including our own. First, a
confidence-gated hybrid recovers MWPM accuracy at surface code distance five (logical error rate
0.016 ± 0.001 vs MWPM 0.014, across seeds) — but under honest real-time accounting (circuit-level
noise, multiple seeds, and single-shot rather than batched MWPM latency) that accurate operating
point sits 1.4–3× over the one-microsecond budget, so *matching MWPM inside the budget at d ≥ 5
remains open*. Second, an exact three-dimensional convolution over the real (x, y, t) surface-code
lattice outperforms a flattened approximation and makes an effective hybrid fast-path. Third, at
distance seven the budget becomes acute: scaling any single learned decoder up increases latency
without recovering accuracy. A syndrome
transformer with global self-attention decodes significantly more accurately than a convolution
at distance five (paired bootstrap P = 1.000), but a fixed compact transformer loses that
advantage at distance seven (P = 0.000) while its attention latency grows quadratically past
150× the budget — the architectural gain is size- and data-dependent, and expressiveness does
not move latency. We validate the full pipeline on Google's real Sycamore experimental
syndromes, where our MWPM implementation reproduces Google's own decoder to the digit. All
logical-error-rate estimates are reported with Wilson confidence intervals, and decoder
comparisons with paired-bootstrap significance tests.

---

## 1. Introduction

Quantum computers need error correction to run algorithms of any depth. A QEC code spreads
one logical qubit across many physical qubits and, every cycle, measures a set of parity
checks (stabilizers) whose outcomes — the **syndrome** — reveal where errors occurred without
disturbing the encoded information. A **decoder** reads the syndrome and infers the correction.

The decoder sits on the critical path. Superconducting hardware produces a syndrome roughly
every microsecond, and if the decoder cannot keep pace the unprocessed syndromes accumulate
faster than they are cleared — the *backlog problem* (Terhal 2015), which forces an
exponential slowdown of the logical clock. So a decoder faces three coupled demands:

- **Accuracy** — a low logical error rate (LER).
- **Latency** — a decode time under the ~1 µs cycle.
- **Bandwidth/scale** — the syndrome and the decode graph grow with code distance.

The standard decoder, minimum-weight perfect matching (MWPM), is near-optimal in accuracy on
matchable noise and fast at small distance. Its latency grows with distance, and we measure it
crossing the 1 µs budget by distance five on the surface code. Machine-learned decoders offer
the opposite profile: a trained network's forward pass is a fixed set of matrix
multiplications whose intrinsic time is tens of nanoseconds and flat in distance, but accuracy
at scale is the open question.

This paper maps that trade-off explicitly. Contributions:

1. **An honest latency methodology** (§3.1) that compares learned decoders and MWPM on a
   consistent basis — FLOP-intrinsic time for networks, measured compiled time for MWPM —
   and a single accuracy-vs-latency frontier with the 1 µs budget drawn.
2. **A decoder ladder** (§3.2) from linear models through a CNN, a recurrent network, an
   exact-lattice 3D convolution, a matching-graph GNN, and a syndrome transformer, each adding
   one structural prior, evaluated identically.
3. **A confidence-gated hybrid** (§4.3) that traces the accuracy/latency frontier: a fast
   network handles most syndromes and escalates the uncertain tail to MWPM. It recovers MWPM
   accuracy, but — under honest single-shot MWPM latency and multi-seed averaging — not inside
   the 1 µs budget at d ≥ 5.
4. **A surface-code result and the d=7 wall** (§4.4–4.6): an exact 3D-lattice decoder recovers
   MWPM accuracy where a flattened one cannot; a GPU scaling study shows distance seven is an
   architectural limit, not a compute one.
5. **Validation on real hardware** (§4.7): on Google's Sycamore d=3/d=5 syndromes our MWPM
   reproduces Google's own pymatching to the digit, and Google's advanced decoders beat plain
   matching there — the real-noise advantage that motivates learned decoders.
6. **Cost-aware routing between fast and exact decoders** (§6): four decoder patterns — a
   fixable-vs-intrinsic error diagnostic, a decoupled learned escalation referee, a
   fast→Union-Find→MWPM cascade, and a learned residual on real hardware — each placed under the
   same honest-latency methodology with its prior art cited inline. We claim the framing and two
   specific quantifications, not the primitives, and report that our decoders match rather than
   beat MWPM.

All results are reproducible from the repository with fixed seeds; LERs carry 95% Wilson
confidence intervals and decoder comparisons carry bootstrap significance tests.

---

## 2. Background

**Codes.** The **repetition code** encodes one logical bit across `d` data qubits with `d-1`
parity checks; it corrects bit-flips only and is the field's teaching example. The **rotated
surface code** is the two-dimensional code deployed in practice, with X- and Z-type
stabilizers on a checkerboard lattice; it corrects both error types. We run each as a `d`-round
memory experiment: prepare the logical state, measure the stabilizers `d` times (so
measurements are themselves noisy), and read out. Circuits are generated with **Stim**
(Gidney 2021), which also produces the **detector error model** — the graph of which noise
mechanisms flip which detectors — consumed by every decoder here.

**Detectors and syndromes.** A *detector* is a deterministic parity of measurements that is 0
with no noise and 1 when a nearby error occurs. The syndrome is the vector of detector values.
On the surface code each detector carries an `(x, y, time)` coordinate; on the repetition code
`(space, time)`. A single error lights a local pair of detectors — a *defect* — and decoding
is the task of inferring, from the pattern of defects, whether the logical observable flipped.

**MWPM.** The detector error model is a graph with detector nodes and error-mechanism edges
weighted by `-log(probability)`. MWPM finds the minimum-weight pairing of lit detectors — the
most likely set of errors producing the observed syndrome — and reads off the logical flip.
We use **PyMatching** (Higgott & Gidney 2023), the standard implementation.

**Noise model.** Unless noted, experiments use a single physical error rate `p` applied to
data depolarization, measurement flips, and resets (a phenomenological model). For threshold
and GPU experiments we add two-qubit gate depolarization (`after_clifford_depolarization`),
giving a **circuit-level** model comparable to quoted hardware thresholds.

---

## 3. Methods

### 3.1 Honest latency

The comparison that makes this study meaningful is the latency methodology. Wall-clock timing
of a Python/scikit-learn decoder measures framework overhead, not decoder cost, so we discard
it. Instead:

- **Learned decoders: FLOP-intrinsic.** A trained network's forward pass is a fixed set of
  multiply-accumulates. We count them and convert to time at a fixed throughput
  (1 TFLOP/s, representative of what an FPGA/ASIC target sustains). This is the intrinsic
  compute cost, independent of framework.
- **MWPM: measured compiled time.** PyMatching runs compiled C++; we measure its per-shot
  batch-decode time directly.

A GPU is a training tool here, not the real-time deployment target (real-time decoders deploy
on FPGAs). GPU per-shot latency is therefore not used for the budget; the FLOP estimate is the
deployment proxy. The 1 µs budget is drawn on every frontier.

### 3.2 The decoder ladder

Each rung adds one structural prior over the previous, and all are trained and tested on
identical shots:

| decoder | structural prior | file |
|---|---|---|
| logistic regression, naive Bayes | none (linear) | `breadth.py` |
| lookup table | memorization | `lookup.py` |
| MLP | none (flat vector) | `neural.py` |
| CNN (2D) | spatial weight-sharing over the grid | `cnn.py` |
| GRU | temporal weight-sharing over rounds | `recurrent.py` |
| ConvGRU | spatial + temporal (AlphaQubit-lite) | `recurrent.py` |
| Conv3d | exact (x, y, t) surface lattice | `conv3d.py` |
| GNN | message passing on the matching graph | `gnn.py` |
| Transformer | global self-attention over detector tokens | `transformer.py` |

The **confidence-gated hybrid** runs a fast learned decoder on every syndrome, then escalates
those whose predicted probability is within a confidence threshold of 0.5 to MWPM. Per-shot
latency is the fast-path cost (always paid) plus the escalation fraction times the MWPM cost.

### 3.3 Statistics

An LER over N shots is a Bernoulli proportion. We report every LER as a point estimate with a
95% **Wilson score interval** (`stats.py`), correct in the tails and for rare errors where the
normal approximation fails. To resolve an LER of 0.01 to a 10% relative CI width requires
about 38,000 shots; test sets are sized accordingly. Claims that one decoder beats another are
checked with a **paired bootstrap** over shot indices (the shots are identical for both
decoders), reporting the fraction of resamples in which the claimed winner has the lower LER.

### 3.4 Setup

Stim 1.16, PyMatching 2.4, NumPy 2.5, scikit-learn 1.9 (Python 3.13, CPU); PyTorch 2.5.1
+rocm6.2 (Python 3.11) on an AMD RX 7600 (gfx1102) for the torch decoders. Training seed 1,
test seed 2 unless noted. Full commands in `reproduce.sh`.

---

## 4. Results

### 4.1 The MWPM baseline and the trilemma

MWPM accuracy improves with distance (the code working) while its latency grows past the
budget. Repetition code, `p=0.05`:

| d | detectors | MWPM LER | MWPM latency |
|---|---|---|---|
| 3 | 8 | 0.061 | 0.23 µs |
| 5 | 24 | 0.031 | 1.50 µs |
| 7 | 48 | 0.014 | 2.47 µs |

A small MLP, by contrast, has FLOP-intrinsic latency ~0.01 µs and flat in distance, but its
LER degrades from 0.062 (d=3) to 0.111 (d=7). The trilemma is precisely this crossing: the
accurate decoder is slow at scale and the fast decoder is inaccurate at scale.

### 4.2 Breadth: which model families decode at all

Across logistic regression, naive Bayes, kNN, random forest, gradient boosting, and an MLP on
identical data, two facts emerge. Decoding is **nonlinear** — logistic regression and naive
Bayes score no better than always guessing the majority. And among nonlinear families the MLP
holds up best as distance grows, while lookup-table memory and kNN latency both explode. This
sets the MLP as the learned baseline to improve with structure.

### 4.3 Structure and the hybrid

Adding structural priors improves the learned decoder monotonically. On repetition d=7 the
ranking is ConvGRU (0.065) < CNN (0.102) < GRU (0.105) < MLP (0.112): combining spatial and
temporal weight-sharing beats either alone, matching the field's choice of conv-plus-recurrent
architectures. Ensembling weak and strong models hurts, because one model dominates.

The confidence-gated hybrid is the combination that navigates the trilemma. With the ConvGRU
fast-path on repetition d=7:

| threshold | LER | escalation | honest latency | ≤ 1 µs |
|---|---|---|---|---|
| 0.80 | 0.027 | 12.5% | 0.73 µs | ✓ |
| 0.95 | 0.019 | 21.1% | 0.88 µs | ✓ |
| 0.99 | 0.016 | 31.7% | 1.07 µs | — |

The hybrid reaches LER 0.019 at 0.88 µs — 1.7× more accurate than the CNN-hybrid — because a
stronger fast-path escalates less often. This "inside budget" point holds under *batched* MWPM
throughput; under single-shot real-time MWPM (§3.1, and Task 4 of the hardening pass) the same
operating point is ~2.9 µs, over budget, and it depends on a strongly-trained fast-path (a modest
model escalates 30–60% and lands over budget under any latency model).

### 4.4 The surface code, exact lattice geometry, and the budget claim that does not survive

The pipeline generalises to the rotated surface code unchanged. A flat 2D-CNN loses there:
flattening the 2D lattice into one spatial axis destroys adjacency and bloats the readout. The
fix is an exact **3D convolution over the (x, y, t) lattice** (`conv3d.py`), which as a hybrid
fast-path recovers MWPM's accuracy where the flattened ConvGRU cannot. That geometry finding is
robust. The *budget* claim is where honest accounting bites, and it is worth stating plainly
because an earlier version of this section overstated it.

Surface d=5, circuit-level `p=0.005`, five seeds (`docs/hardening.md`). MWPM baseline LER
0.0144 ± 0.0004. The Conv3d-hybrid **recovers MWPM accuracy** — at escalation threshold 0.99 it
reaches 0.0159 ± 0.0010, statistically indistinguishable from MWPM — but only at high escalation,
and the latency depends on how MWPM is timed:

| operating point | LER | escalation | latency (batched MWPM) | latency (single-shot MWPM) |
|---|---|---|---|---|
| Conv3d-hybrid @0.90 | 0.021 ± 0.001 | 39.5% | 1.26 µs | 2.17 µs |
| Conv3d-hybrid @0.99 | 0.016 ± 0.001 | 62.5% | 1.69 µs | 3.12 µs |

The exact-geometry hybrid recovers MWPM accuracy, but **not inside the 1 µs budget**: recovering
it needs ~40–60% escalation, and freshly-measured circuit-level MWPM (1.5–1.85 µs batched,
4.15 µs single-shot — §3.1 and Task 4 of the hardening pass) puts the accurate operating point at
1.7–3.1 µs. An earlier phenomenological-noise, single-seed, batched-MWPM run put a favorable point
at 0.006 @ 0.97 µs; that does not survive circuit-level noise, multiple seeds, and single-shot
MWPM. Under honest real-time accounting, matching MWPM *inside the budget* at d=5 does not hold.

### 4.5 The threshold

With circuit-level noise the codes show the defining threshold crossing: below `p_th` more
qubits suppress errors, above it more qubits hurt. Decoded with MWPM so the crossing reflects
the code. A proper finite-size scaling collapse — LER = F((p − p_th)·d^{1/ν}) fit across d=3/5/7
with bootstrap uncertainties (`src/threshold_scaling.py`) — gives:

- **Surface:** `p_th = 0.64% +/- 0.03%`, critical exponent `nu = 1.20 +/- 0.02` — in the literature's
  0.5–0.7% band, with a plausible 2D-code exponent. (The ±0.03% includes fit systematics; the
  shot-noise-only band is ±0.01%.)
- **Repetition:** `p_th ~ 5.65%` — ~8× higher, because it corrects one error type.

The clean three-distance collapse confirms the pipeline reproduces the physics, not just a
decoder benchmark.

### 4.6 The d=7 wall — a GPU scaling study

Distance seven exposes the limit. On an AMD RX 7600 we trained full-size Conv3d decoders at
distances the CPU could not reach. Scaling the network up made the trilemma worse:

| Conv3d @ d=7 | LER | latency |
|---|---|---|
| tiny (CPU) | 0.130 | 0.375 µs |
| large (GPU) | 0.186 | 17.7 µs |

The 40× larger network is less accurate and 47× slower. Extending to distance nine (720
detectors, impossible on CPU) the learned decoder degrades further (LER 0.327) while MWPM holds
(0.007) at 12.5 µs. Learned accuracy falls off a cliff with distance (0.03 → 0.19 → 0.33 at
d=5/7/9) while MWPM stays accurate but slow. Closing distance seven under budget is an
architectural problem — it needs a fundamentally more data-efficient model plus dedicated
hardware, not more epochs.

### 4.7 Real hardware — Google Sycamore

We decode the actual detection events from Google's 2023 surface-code experiment (Zenodo
6804040): real d=3 and d=5 memory runs on Sycamore, 50,000 shots each. Our MWPM reproduces
Google's own pymatching **to the digit** on every experiment:

| experiment | detectors | our MWPM | Google pymatching | Google tensor-net |
|---|---|---|---|---|
| d=3, 3 rounds | 24 | 0.0925 | 0.0925 | 0.0766 |
| d=3, 9 rounds | 72 | 0.2562 | 0.2562 | 0.2172 |
| d=5, 3 rounds | 72 | 0.0730 | 0.0730 | 0.0516 |
| d=5, 5 rounds | 120 | 0.1464 | 0.1464 | 0.1045 |

This validates the whole Stim → detector-error-model → PyMatching pipeline on real hardware.
Google's advanced decoders (correlated matching, tensor network) beat plain matching on the
real shots, confirming that real hardware carries correlated noise a uniform model misses —
the advantage learned decoders are built to exploit. A plain MLP trained on the real shots
matches MWPM at low rounds but underfits as the syndrome grows; capturing the advantage needs
the sophisticated decoders and far more data.

### 4.8 The syndrome transformer — expressiveness buys accuracy, not latency

Section 4.6 located the distance-seven limit in architecture. AlphaQubit's answer is a
transformer, so we test whether global self-attention decodes better than a local convolution.
Each detector becomes a token carrying its syndrome bit and a learned positional embedding of
its `(x, y, t)` coordinate; a stack of transformer-encoder layers mixes the tokens; a mean-pool
head reads the flip. Attention lets the two ends of a logical-flipping error chain interact in
one hop instead of many convolution steps. Surface d=5, circuit-level `p=0.005`, with 95% Wilson
CIs and a paired bootstrap against the Conv3d over identical shots:

| decoder | LER (95% CI) | latency | params |
|---|---|---|---|
| MWPM (d=5) | 0.0145 [0.0134, 0.0157] | 1.66 µs | — |
| Conv3d (d=5) | 0.0839 [0.0812, 0.0866] | 1.92 µs | 170k |
| **Transformer (d=5)** | **0.0765 [0.0739, 0.0791]** | **34.7 µs** | 105k |
| MWPM (d=7) | 0.0101 [0.0091, 0.0111] | 5.12 µs | — |
| Conv3d (d=7) | 0.2038 [0.1999, 0.2078] | 4.55 µs | 397k |
| Transformer (d=7) | 0.2646 [0.2603, 0.2689] | 152.9 µs | 105k |

At distance five the transformer is significantly more accurate than the Conv3d: the CIs do not
overlap, and in a paired bootstrap the transformer had the lower LER in all 2000 resamples
(P = 1.000, ΔLER −0.0074). A more expressive architecture decodes better — the lever Section 4.6
pointed to.

The advantage does not survive to distance seven. The *same* compact transformer (105k
parameters, mean-pool readout) is significantly *worse* than the Conv3d there (0.2646 vs 0.2038,
ΔLER +0.061, P = 0.000): fixed in size it is under-parameterized for 336 tokens and averages the
defect signal over ~3× more of them, so it falls behind a convolution we did grow. Its latency
compounds the problem — 34.7 µs to 152.9 µs, because attention is quadratic in detector count,
153× over budget. The reading is precise: a small architecture swap is not a free win. The
transformer's accuracy edge is size- and data-dependent, exactly the regime where AlphaQubit's
real result lives — a much larger model with large-scale pretraining — and even there the
quadratic latency keeps attention out of the real-time budget. Neither learned decoder
approaches MWPM's accuracy at this noise level.

---

## 5. Related work and placement

The strongest published neural decoder, Google DeepMind's **AlphaQubit** (2024), a recurrent
transformer, beats MWPM in accuracy on the same Sycamore data used here, but exceeds 10 µs per
round even at distance three — too slow for the budget as-is. **Riverlane** implements
matching-class decoders in real time on FPGAs. Graph-network decoders (**Chalmers GNN**, Lange
et al. 2023; **GraphQEC**, 2025) match or beat MWPM in simulation and, in the Chalmers case,
match MWPM on real repetition-code hardware data. Against this landscape the present work is a
study-grade reference implementation: it matches MWPM via the hybrid but does not beat it
standalone, and it operates at smaller distances. Its contributions are methodological — the
honest accuracy/latency frontier the literature often omits — and validational — correctness
against real hardware and a reference decoder. A fuller comparison is in
`docs/comparison-to-research.md`.

---

## 6. Cost-aware routing between fast and exact decoders

The results above match, but do not beat, MWPM. Two attempts to beat it with a *better single
decoder* fail here — the transformer loses at distance seven (§4.8), and a learned residual does
not beat MWPM on real hardware (§6.4 below). The leverage is instead in **routing** between a
cheap fast decoder and exact MWPM. None of the four patterns in this section is a new idea; each
has direct prior art, cited inline. Our contribution is to place all four under one honest
accuracy-vs-latency methodology on shared data, plus two specific quantifications we did not find
pre-stated in this form. We under-claim the ideas and report the numbers.

### 6.1 Which errors are fixable — a diagnostic for a learned decoder

Splitting a learned decoder's logical errors into *fixable* (the reference decoder gets them
right, so the gap is recoverable) and *intrinsic* (the reference also fails) is gap-to-optimal
bookkeeping, standard since maximum-likelihood decoding (Bravyi, Suchara & Vargo 2014) and used
to bound matching's headroom (Harmony, arXiv:2401.12434). Applied as a per-regime diagnostic to a
*learned* decoder, on the surface code d=5 (circuit-level, p=0.005): of the fast decoder's logical
errors, **92.6%** [91.7, 93.5] are fixable and **7.4%** [6.5, 8.3] are intrinsic. On syndromes the
reference decodes correctly the fast net still errs 10% of the time; on syndromes the reference
fails, the net is at 50.7% — a coin flip. Hardness is driven by defect load (wrong shots carry
syndrome weight 11.3 vs 7.9, Cohen's d = 0.86), and is predictable — syndrome weight alone gives
AUC 0.74. The learned decoder's accuracy gap is a recoverable decoder gap, which motivates
escalation. Caveat: "intrinsic" is relative to the reference decoder we run (MWPM), a proxy for
optimality, not true maximum-likelihood.

### 6.2 A learned referee as the escalation gate

Confidence-gated escalation to MWPM is established (Overwater et al. 2022; Meinerz, Park & Trebst
2021; "Decoder Switching," Toshio et al. 2025; and our own arXiv:2607.05814). Dentelski et al.
(2026, arXiv:2606.08758) further show a *learned* confidence signal — a decoder's own logit — beats
MWPM's analytic gap for post-selection. Our increment is to decouple the signal from the decoder:
a **separately trained referee** whose target is "does the fast decoder commit a logical error
here," wired to the escalation decision rather than to abort. On surface d=5 this referee ranks the
fast decoder's errors better than its own confidence (ROC-AUC 0.856 vs 0.824). On an escalation
budget it ties confidence below ~10% and wins above it: at 40% escalation it cuts hybrid LER from
0.0307 to 0.0229 (non-overlapping CIs) and catches 90% of errors versus confidence's 84%. This is a
selective-classification increment on Dentelski, not a new architecture.

It clears Dentelski's bar. Ranking the fast decoder's errors on surface d=5 across five seeds
(`src/mwpm_gap.py`), the learned referee leads (ROC-AUC 0.862 ± 0.014), the fast decoder's softmax
confidence is close behind (0.843 ± 0.022), and the **MWPM complementary gap is the worst of the
three (0.762 ± 0.006)** — computed exactly by promoting the observable to a detector node, so the
argmin class matches PyMatching on every shot. The gap is not only beaten, it is the weakest signal
*and* the most expensive (16.5 µs/shot — two augmented MWPM decodes, so as a gate it is
self-defeating: you would already have run MWPM). Its weakness is structural: the gap scores MWPM's
difficulty, whereas escalation needs to flag where the *neural* decoder errs and MWPM would fix it.
Honest bound: the referee's edge over softmax confidence is real but modest (ΔAUC ≈ 0.02, ~1.3σ).

**The referee does not survive honest latency accounting.** The result above is on an
escalation-*budget* axis, which charges nothing for running the referee. We re-ran it on the
honest *latency* axis (referee cost paid on every shot) with a strong Conv3d fast decoder and
three seeds, adding a structure-aware referee — a Conv3d over the (x, y, t) lattice predicting
"will the fast decoder err." Two things change. First, with a strong fast decoder the ranking
edge collapses: ROC-AUC is 0.859 ± 0.015 (confidence), 0.854 ± 0.007 (flat), 0.864 ± 0.012
(structure) — all overlapping within error bars, so no referee meaningfully out-ranks plain
confidence. Second, the structure-aware referee costs 0.53 µs/shot (a second convolution), and
that cost is decisive: at a matched honest latency of 1.33 µs, plain confidence-gating reaches
LER 0.023 while the structure referee sits at 0.062 — confidence is ≈2.7× more accurate at equal
latency, because the referee's compute is far better spent on additional MWPM escalation. On the
honest latency frontier a learned referee is **dominated** by simple confidence-gating. The
apparent MVP win was an artifact of the budget axis and a weak fast decoder; the honest-latency
treatment overturns it. This is the methodology doing its job — it exposes an improvement that
does not pay for itself. (`src/referee_frontier.py`, `results/referee_frontier.png`.)

### 6.3 A cost-optimal cascade — fast net → Union-Find → MWPM

Cheap-then-expensive cascades and neural pre-decoders are well-established: the lazy/hierarchical
decoder (Delfosse 2020), local-plus-global matching (Chamberland et al. 2023), neural pre-decoders
(Chamberland et al. 2026), neural-local-plus-Union-Find-global (Meinerz et al. 2021), and adaptive
predecoding (Promatch, Vittal et al. 2024). We build the natural three-tier stack fast MLP →
Union-Find → MWPM on the repetition code d=7. Union-Find is a **near-linear approximate** decoder,
not exact — its LER (0.0265) sits ~1.9× above MWPM's (0.0140) with 98% agreement, and it serves as
a cheap middle tier that absorbs the medium-hard syndromes so only the hardest reach MWPM. On the
honest compiled-cost *model* the three-tier stack reaches MWPM-level accuracy at 1.12 µs versus the
two-tier hybrid's 2.67 µs (2.4×), dominant for any Union-Find/MWPM cost ratio ≤ 0.82.

We then compiled the Union-Find (numba JIT, faithful: identical erasures, LER 0.0267 vs 0.0265,
and a 20× speedup — 64.8 µs → ~2–3.5 µs) to test that model against measurement, and the win does
**not** survive. The compiled Union-Find lands at cost ratio r ≈ 1.1, not the modeled 0.1–0.3,
because on a 48-node repetition graph PyMatching's Blossom is already near-linear — there is
nothing to undercut. On measured wall-clock the three-tier stack is slower at every operating point
(52% slower at matched accuracy) and dominates 0% of the two-tier frontier. The algorithmic claim
(three-tier wins if r ≤ 0.82) holds, but that regime is not reached on a small graph.

We tested whether it reappears on the surface code, where MWPM's cost is super-linear in distance
while Union-Find stays near-linear. This needed a correct surface-code Union-Find — the repetition
version is wrong on the 2D code (its single collapsed boundary lets peeling route a correction
across a homologically non-trivial path); the fix is a degree-1 virtual node per boundary edge, so
boundary clusters stay separate (`innovations/cascade-surface/`, validated: LER within ~1.7–3× of
MWPM, 97–98% agreement, error-suppressing below threshold). The premise is **confirmed and
measured**: the cost ratio r = UF/MWPM falls monotonically with distance — 1.25 (d=5), 1.03 (d=7),
**0.94 (d=9)** — so Union-Find is measured *faster* than MWPM at d ≥ 9 (13.1 µs vs 14.0 µs), the
first Union-Find latency win here. But the *cascade* still does not win at d = 7 or 9 (1.8–1.9×
slower at matched accuracy), for two measured reasons: r clears the 0.82 break-even only near
d ≈ 13–15, and the raw-syndrome MLP first tier is near-random on the 2D code (standalone LER 0.35
at d=7), so there is no cheap triage. The scaling premise is real and now measured; the cascade
needs both larger distance and a 2D-capable first tier (CNN/GNN) — the honest, specific next step.
(`innovations/cascade-compiled/`, `innovations/cascade-surface/`.)

### 6.4 A learned residual on real hardware — an honest negative

Exploiting correlated hardware noise on top of matching is well-solved: correlated matching (Fowler
2013), belief-matching (Higgott et al. 2023), tensor-network decoding, and AlphaQubit (Bausch et
al. 2024), which learns correlated noise end-to-end and beats MWPM on the same Sycamore data. We
test the simplest learned variant — a classifier correcting MWPM's residual errors — on real Google
Sycamore d=3/d=5 syndromes (Zenodo 6804040). It does **not** beat MWPM (Δ≈0 at d=5; a −0.0016 nudge
at d=3, not significant), while Google's own correlated-matching (~13% relative) and tensor-network
(~29% relative) do. The exploitable signal lives in the detector-pair correlation matrix that those
decoders consume, not in the raw syndrome bits a flat model sees. We built the stated fix — a GNN
over the matching graph whose edges carry the `pij` correlation prior (`innovations/residual-gnn/`)
— and ran it on real Sycamore d=5 shots (25,000 test shots per experiment). It still does not beat
MWPM. A direct `pij`-GNN decoder is far worse (LER 0.256 vs MWPM 0.150); used as a residual on MWPM
it never fires (0 flips) and falls back to a `pij`-reweighted MWPM that nudges the baseline by only
0.0018, not significant (paired-bootstrap p ≈ 0.94). On the identical shots Google's own
correlated-matching (0.132) and tensor-network (0.109) do beat MWPM significantly (p = 1.0). The
correlated-noise signal is real and exploitable — Google's engineered decoders capture it — but our
compact hand-rolled GNN does not. The diagnosis is sharp and worth stating: `pij` is a per-edge
constant, identical across every shot, so as a feature it reshapes message passing (the ablation
confirms it helps the direct GNN a lot — 0.256 vs 0.410 without it) but adds no per-shot
discriminative signal for the residual task, which reduces to the flat-residual failure. And even
the strongest *non-learned* consumer of the same weights — loading the `pij` DEM straight into
PyMatching — recovers only ~1% of the ~12–28% gap, because Google's correlated-matching lives in
the decoding *algorithm* (reweighting one matching via the complementary observable's solution),
not in a static edge weight a network can gate on. Handing `pij` to a GNN as features was always
going to leave most of the gap. A concrete honest negative, with the mechanism, the quantified gap,
and the reason the obvious fix does not close it. The diagnosis points at the credible next lever:
give the network a genuine *per-shot* signal — MWPM's complementary-observable soft output (the gap
between the two logical-class matching weights, the belief-matching quantity) — rather than a
per-edge constant. That is the open direction, and it is the same soft-output machinery §6.2's
MWPM-gap baseline computes. Full synthesis and
prior-art audit: `innovations/README.md`, `docs/innovations-prior-art.md`.

---

## 7. Limitations and open problems

- Simulated distances are small (d ≤ 7); real-hardware validation is d ≤ 5.
- Learned decoders here match MWPM at best (via the hybrid); they do not beat it standalone, and
  they do not match it *inside the 1 µs budget* at d ≥ 5 under single-shot MWPM latency.
- Latency is bracketed, not pinned: neural cost is a FLOP-intrinsic estimate (a lower bound on
  real-time), MWPM single-shot includes Python call overhead (an upper bound). A deployed FPGA/ASIC
  would sit between. Our budget verdicts use the honest end of each.
- The GNN is a compact reference; production graph decoders use optimised sparse kernels and
  many message-passing layers.
- Robustness caveats from the hardening pass (`docs/hardening.md`): threshold uncertainty is
  dominated by fit systematics, not shot noise; the referee's edge over softmax confidence is
  modest (~1.3σ); the cascade's win depends on a super-linear MWPM regime (surface code) not tested
  here.
- **The central open problems:** an accurate real-time decoder at d ≥ 7 (§4.6 — needs a more
  data-efficient architecture plus dedicated hardware), and closing the hybrid's accurate operating
  point to *inside* the 1 µs budget at d ≥ 5 under single-shot MWPM.

---

## 8. Conclusion

Real-time QEC decoding is a three-way trade-off, and the honest way to study it is to put
accuracy and latency on one chart with the real-time budget drawn — and then to hold every
tentative win to that chart. The value of this study is what the discipline rejects. A
confidence-gated hybrid recovers MWPM accuracy at distance five, but not inside the one-microsecond
budget once MWPM is timed single-shot and the result is averaged over seeds. A learned escalation
referee ranks a decoder's errors better than its softmax confidence and better than the MWPM
complementary gap, but is dominated on the latency frontier once charged its own compute. A
three-tier cascade with a Union-Find middle tier wins on a cost model but loses once the
Union-Find is compiled and measured. A self-attention transformer decodes better than a
convolution at distance five but loses that edge at distance seven and never fits the latency
budget. Each is a published idea; each fails a specific honest test, and we report the failure.
What survives is solid: the threshold physics (p_th = 0.64% ± 0.03%, ν = 1.20 ± 0.02 from a proper
scaling collapse), the real-hardware validation (our MWPM reproduces Google's pymatching to the
digit on Sycamore data), and the candid bottom line that our decoders **match but do not beat
MWPM**, with an accurate real-time decoder at d ≥ 5 still open. The contribution is the honest
benchmark and the two quantifications it enables — not a new decoder, and not a budget-fitting
claim that does not withstand scrutiny.

---

## References

- Terhal, *Quantum error correction for quantum memories*, Rev. Mod. Phys. 87, 307 (2015).
- Gidney, *Stim: a fast stabilizer circuit simulator*, Quantum 5, 497 (2021).
- Higgott & Gidney, *Sparse Blossom / PyMatching v2*, arXiv:2303.15933 (2023).
- Google Quantum AI, *Suppressing quantum errors by scaling a surface code logical qubit*,
  Nature 614, 676 (2023). Data: Zenodo 6804040.
- Bausch et al. (Google DeepMind), *Learning high-accuracy error decoding for the surface code*
  (AlphaQubit), Nature (2024).
- Lange, Granath et al., *Data-driven decoding of quantum error correcting codes using graph
  neural networks*, arXiv:2307.01241 (2023).
- Additional references and the full landscape in `docs/ml-qec-decoders-landscape.md`.
