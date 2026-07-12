# Findings — testing decoders on the repetition code

Running log of what we've tested and learned. Every table is regenerable from the code
(commands noted); raw numbers are also in `results/*.json`. Setup: repetition-code memory
experiment via **Stim**, baseline **MWPM** via **PyMatching**, physical error rate
`p=0.05`, one syndrome length per distance. Accuracy = logical error rate (LER, lower
better). Latency methodology in `src/latency.py` (see §4).

---

## 1. Baseline — MWPM across distances

| d | detectors | MWPM LER | MWPM latency (measured C++) |
|---|---|---|---|
| 3 | 8 | 0.061 | 0.23 µs |
| 5 | 24 | 0.031 | 1.50 µs |
| 7 | 48 | 0.014 | 2.47 µs |

**Read:** accuracy *improves* with distance (the code working — more qubits, better
protection below threshold), but latency *grows past the ~1 µs real-time budget* by d=5.
This is the classical side of the trilemma. `python -m src.benchmark`

---

## 2. Breadth sweep — many model families, same data

Ranked by accuracy (`python -m src.breadth`; `results/breadth_d{3,5}.json`).

**d=3 (8 detectors):**

| model | LER | latency (wall, framework-bound) | note |
|---|---|---|---|
| MWPM | 0.060 | 0.18 µs | algorithmic |
| lookup_table | 0.062 | 0.62 µs | table 255 |
| random_forest | 0.062 | 1.65 µs | |
| MLP | 0.062 | 0.56 µs | |
| kNN | 0.063 | 56 µs | slow |
| hist_gbdt | 0.066 | 0.44 µs | |
| **most_frequent** | **0.171** | 0 | trivial |
| **logreg** | **0.177** | 0.02 µs | linear — FAILS |
| **naive_bayes** | **0.178** | 0.06 µs | linear — FAILS |

**d=5 (24 detectors):**

| model | LER | note |
|---|---|---|
| MWPM | 0.030 | |
| MLP | 0.073 | best *learned* |
| ensemble_vote | 0.091 | worse than MLP (see §3) |
| random_forest | 0.115 | |
| hist_gbdt | 0.118 | |
| lookup_table | 0.143 | table 21,842 (blows up) |
| kNN | 0.202 | latency 645 µs — doesn't scale |
| logreg / naive_bayes / most_frequent | ~0.22 | linear — FAIL |

**Insights:**
- **Decoding is nonlinear (XOR-like).** Linear models (logistic regression, naive Bayes)
  score the same as the trivial "always guess" baseline. Only nonlinear families work.
- **At d=3, five different families tie MWPM** (lookup, RF, MLP, kNN). The problem is easy
  at small distance.
- **MLP is the best learned model** and holds up best as distance grows.
- **kNN latency explodes** (56 µs → 645 µs) — instance-based decoding doesn't scale.
- **Lookup memory explodes** (255 → 21,842 entries) and accuracy collapses as the
  syndrome space grows — memory-bound, small-code only.

---

## 3. Combining the winners

`python -m src.combine`; `results/combine_d5.json`. d=5, MWPM = 0.030.

| model | LER | note |
|---|---|---|
| MWPM | 0.030 | the bar |
| hybrid @0.95 | 0.030 | escalate 36% — **matches MWPM** |
| hybrid @0.9 | 0.031 | escalate 28% |
| hybrid @0.8 | 0.034 | escalate 21% |
| stack (meta-MLP) | 0.069 | barely beats MLP |
| mlp (best single) | 0.070 | |
| strong_vote (MLP+RF+GBDT) | 0.077 | **worse than MLP alone** |

**Insights:**
- **Ensembling/stacking the learned models does NOT help** — one model (MLP) so dominates
  RF/GBDT that averaging them in *hurts*. Ensembles help only when members are comparably
  strong and diverse; not the case here. (Counter to usual ML intuition.)
- **The confidence-gated hybrid works** — it reaches MWPM accuracy by escalating the ~36%
  of syndromes the MLP is unsure about to MWPM. But 36% escalation means it leans heavily
  on MWPM, so the latency win is small: **a hybrid only pays off if the fast-path is strong
  enough that escalation is rare** (target ~5%). Ours isn't yet — which motivates §5.

---

## 4. Honest latency — the trilemma quantified

Methodology (`src/latency.py`): **neural = FLOP-intrinsic** (a trained MLP forward pass is
a fixed set of matmuls; convert FLOPs → time at ~1 TFLOP/s FPGA/ASIC — what real hardware
is bounded by), **MWPM = measured compiled C++** (grows with distance). Wall-clock sklearn
timing was discarded: it's ~all Python overhead, not a real decoder cost.

| d | MWPM LER | MWPM latency | MLP LER | MLP FLOPs | MLP latency |
|---|---|---|---|---|---|
| 3 | 0.061 | 0.23 µs | 0.062 | 9,344 | **0.009 µs** |
| 5 | 0.031 | 1.50 µs | 0.066 | 11,392 | **0.011 µs** |
| 7 | 0.014 | 2.47 µs | 0.111 | 14,464 | **0.015 µs** |

**The trilemma in one table** (`results/trilemma.png`, `trilemma.json`):
- **MWPM: accurate, but latency grows past the 1 µs budget as the code scales.**
- **A small neural decoder: ~10 ns latency, flat in distance (100–250× faster), but
  accuracy collapses as the code scales.**
- **Key reveal:** a small MLP's real compute is ~10 ns — the sklearn 0.5 µs was pure
  framework overhead. So the trilemma is *not* "neural is slow." It's: the fast net isn't
  accurate at scale, and the accurate decoder (MWPM) isn't fast at scale.

---

## 5. Structured features (space-time locality)

`src/features.py` — hand the MLP the code's (time × space) grid via neighbor-XOR features
(the same defect signal MWPM matches on), instead of a flat bit vector.

| d | MWPM | raw MLP | structured MLP | feat dim |
|---|---|---|---|---|
| 5 | 0.031 | 0.066 | **0.062** | 62 |
| 7 | 0.014 | 0.111 | 0.120 | 130 |

**Insight:** locality features help *marginally* at d=5 and *not* at d=7 — a tiny MLP on
XOR features still can't match MWPM at scale. Getting the full benefit of structure needs
a real weight-sharing architecture (1D-CNN / GNN with message passing), not just
engineered features on a flat MLP. This is the honest boundary of the "simple" approach
and points at the next build.

---

## 6. Convolutional decoder (weight-sharing structure)

`src/cnn.py` (PyTorch). A conv shares one local defect filter across the whole grid —
the prior MWPM has by construction — instead of the MLP relearning it per position.

**Architecture lesson (an honest failure first):** the first CNN used global average
pooling and did *worse* than the MLP (0.109 @ d=5). Averaging destroys the **parity** of
the defect pattern that determines the logical flip. Replacing the pool with a **flatten**
readout (keep every position) fixed it.

| d | MWPM | MLP (raw) | CNN (flatten) | CNN params | CNN latency (FLOP) |
|---|---|---|---|---|---|
| 5 | 0.031 | 0.066 | **0.064** | 54k | 0.33 µs |
| 7 | 0.014 | 0.111 | **0.088** | 103k | 0.65 µs |

**Insights:**
- The CNN **beats the MLP at every distance** — the structure prior genuinely helps, and
  it is now the best *learned* decoder.
- It stays **under the 1 µs budget** (0.65 µs @ d=7 vs MWPM 2.47 µs) — accurate-ish AND
  fast, the trilemma's sweet spot, but…
- …it **still does not match MWPM** at scale (0.088 vs 0.014 @ d=7). A simple 2D-CNN closes
  part of the gap; matching/beating MWPM on this code needs the heavier architectures the
  field uses (temporal GNNs, recurrent transformers à la AlphaQubit) — consistent with the
  landscape doc.
- **Global pooling is wrong for decoding** — it destroys the parity. Keep spatial positions.

---

## 7. The headline — CNN-hybrid navigates the trilemma

`src/hybrid_frontier.py`; `results/hybrid_frontier.png`, `hybrid_frontier.json`.
Fast CNN on every syndrome, escalate only low-confidence ones to MWPM. Honest per-shot
latency = CNN cost (always) + escalation × MWPM cost. d=7, p=0.05.

Reference: **MWPM** 0.014 @ 1.72 µs (over budget) · **CNN alone** 0.088 @ 0.65 µs.

| threshold | LER | escalate | honest latency | ≤ 1 µs? |
|---|---|---|---|---|
| 0.6 | 0.046 | 12% | 0.86 µs | ✅ |
| 0.7 | 0.039 | 15% | 0.92 µs | ✅ |
| **0.8** | **0.032** | **20%** | **0.997 µs** | ✅ |
| 0.9 | 0.022 | 39% | 1.32 µs | |
| 0.99 | 0.016 | 47% | 1.46 µs | |

**The result:** there is a **real operating point (threshold 0.8): logical error 0.032 at
0.997 µs — inside the real-time budget** — 2.8× more accurate than the fast CNN alone,
by sending MWPM only the 20% of syndromes the CNN is unsure about. Turning the threshold
up walks toward MWPM's accuracy (0.016 @ 0.99) at the cost of latency. **The hybrid lets
you choose your point on the accuracy/latency frontier**, and — because the CNN fast-path
is stronger than the earlier MLP (which needed 36% escalation just to match MWPM) — there
is a genuine accurate-and-real-time point. That is the trilemma navigated.

---

## 8. The real thing — surface code (2D)

Everything above is the repetition code (1D). The code every FTQC company actually runs is
the **rotated surface code** (2D, X/Z stabilizers, detectors carry `(x, y, time)`
coordinates). The whole pipeline generalizes by construction — `build_code("surface", ...)`
swaps the Stim circuit and nothing else changes: MWPM, the breadth sweep, the structured
features, the CNN, and the hybrid all run unmodified. `grid_layout` was made
dimension-agnostic (last coord = time, remaining coords = flattened space).

**MWPM trilemma on the surface code** (p=0.01, honest measured C++ latency):

| d | detectors | MWPM LER | latency | ≤ 1 µs? |
|---|---|---|---|---|
| 3 | 24 | 0.0151 | 0.14 µs | ✅ |
| 5 | 120 | 0.0053 | 0.97 µs | ✅ (at the edge) |
| 7 | 336 | 0.0014 | 2.72 µs | ❌ over |

Same shape as the repetition code but **more acute**: the detector count explodes
(24 → 120 → 336) and MWPM crosses the real-time budget by d=7. This is exactly the regime
where a fast learned decoder should matter.

**Breadth sweep on the surface code** (d=3, p=0.01, `results/breadth_surface_d3.json`):

| model | LER | note |
|---|---|---|
| MWPM | 0.0145 | algorithmic |
| **mlp** | **0.0187** | best learned — close to MWPM |
| random_forest | 0.0202 | |
| hist_gbdt | 0.0265 | |
| lookup_table | 0.0266 | table 3,424 |
| kNN | 0.0446 | slow |
| logreg / naive_bayes | ~0.11 | linear — FAIL (= trivial) |

The learned-model ranking is **identical** to the repetition code: nonlinear models work,
linear ones collapse to the trivial baseline, MLP leads the learned pack close behind MWPM.
The decoding problem has the same character on the real code.

**CNN-hybrid on the surface code (d=5, p=0.01) — an honest negative result:**

Reference: **MWPM** 0.0054 @ 0.92 µs (accurate AND under budget) · **CNN alone** 0.044 @
**1.96 µs**. The naive 2D-flatten CNN **loses the trilemma outright here** — it is *both*
less accurate than MWPM *and* over the 1 µs budget. Two reasons, both instructive:
- **Flattening the 2D lattice** into a 1D space index destroys the true `(x, y)` adjacency,
  so the conv's locality prior is weaker than on the genuinely-1D repetition code.
- **The flattened FC head bloats the FLOP count** (C₂·T·S·64 grows with the flattened
  grid), pushing latency past budget — the opposite of the repetition-code win.

So the repetition-code trick (small CNN fast-path + rare escalation) **does not transfer**
to the surface code with a flat 2D-CNN. This is the honest boundary, and it points exactly
at the field's architecture: the surface code needs a decoder that respects the real 2D+time
lattice — a **Conv3d over `(x, y, t)`** or a **GNN on the matching graph** (AlphaQubit is a
recurrent transformer for this reason). That is the next build.

`python -c "from src.hybrid_frontier import run; run(distance=5,p=0.01,kind='surface')"`

---

## 9. Pushing the fast-path — spatial + temporal structure (ConvGRU)

The surface-code negative result (§8) said it plainly: a flat 2D-CNN isn't the answer. The
field's strong decoders (Google's **AlphaQubit**) are **recurrent over rounds** — a syndrome
is a *sequence* of measurement rounds, and a measurement error correlates a check across
adjacent rounds. So we built the temporal architecture and, when a pure recurrent net
underperformed, the combination the field actually uses.

Four learned architectures, same data, honest latency (`python -m src.deep_bench`):
- **MLP** — flat, no structure
- **CNN** — spatial weight-sharing (conv over the grid)
- **GRU** — temporal weight-sharing (recurrent over rounds), `src/recurrent.py`
- **ConvGRU** — per-round spatial conv *then* recurrent core over rounds (AlphaQubit-lite)

**Repetition d=7, p=0.05 (48 detectors):**

| decoder | LER | latency | params | ≤1 µs? |
|---|---|---|---|---|
| MWPM | 0.014 | 1.69 µs | — | ❌ |
| **ConvGRU** | **0.065** | 0.50 µs | 35k | ✅ |
| CNN | 0.102 | 0.65 µs | 103k | ✅ |
| GRU | 0.105 | 0.22 µs | 18k | ✅ |
| MLP | 0.112 | 0.015 µs | — | ✅ |

**Surface d=5, p=0.01 (120 detectors):**

| decoder | LER | latency | params | ≤1 µs? |
|---|---|---|---|---|
| MWPM | 0.005 | 1.04 µs | — | ❌ |
| **ConvGRU** | **0.031** | 1.05 µs | 91k | ❌ (edge) |
| GRU | 0.043 | 0.21 µs | 22k | ✅ |
| CNN | 0.052 | 1.96 µs | 300k | ❌ |
| MLP | 0.065 | 0.024 µs | — | ✅ |

**Insights:**
- **Combining structures wins.** ConvGRU is the **best learned decoder on both codes** —
  more accurate than the pure CNN (space only) or pure GRU (time only). The two
  weight-sharing priors are complementary; using both is why the field's decoders are
  conv+recurrent, not one or the other.
- **A pure GRU is not automatically better** than a CNN — on the 1D repetition code the
  spatial view matters more, and the GRU alone (0.105) barely beats the MLP. Temporal
  structure *helps*, but only stacked on spatial structure does it pull ahead (0.065).
- **On the surface code the GRU is the cheap sweet spot** — 0.043 @ 0.21 µs, 5× cheaper
  than ConvGRU and still beating the CNN, because it never pays the CNN's flattened-FC bloat.
- ConvGRU closes most of the surface-code gap to MWPM (0.031 vs 0.005) at ~35–90k params —
  small enough that its FLOP-latency stays near the budget.

---

## 10. The new headline — ConvGRU-hybrid, accurate AND real-time

Swap the stronger ConvGRU in as the hybrid fast-path (§7 used the weaker CNN). A better
fast-path is unsure less often, so escalation to MWPM drops and the whole frontier moves
down-and-left. `python -c "from src.hybrid_frontier import run; run(kind='repetition', fastpath='convgru')"`
(`results/hybrid_frontier_repetition_convgru.png`). Repetition d=7, p=0.05.

Reference: **MWPM** 0.014 @ 1.77 µs (over budget) · **ConvGRU alone** 0.062 @ 0.50 µs.

| threshold | LER | escalate | honest latency | ≤ 1 µs? |
|---|---|---|---|---|
| 0.8 | 0.0268 | 12.5% | 0.726 µs | ✅ |
| 0.9 | 0.0221 | 16.7% | 0.800 µs | ✅ |
| **0.95** | **0.0188** | **21.1%** | **0.878 µs** | ✅ |
| 0.99 | 0.0164 | 31.7% | 1.066 µs | ❌ (edge) |

**The result:** the ConvGRU-hybrid reaches **logical error 0.0188 at 0.878 µs — inside the
budget** — vs the CNN-hybrid's best under-budget point of 0.032 @ 0.997 µs (§7). Same budget,
**1.7× more accurate and lower latency**, because the stronger fast-path escalates ~21%
instead of leaning on MWPM. Turn the threshold to 0.99 and it hits 0.0164 — within a hair of
MWPM's 0.014 — at 1.07 µs. **The better the fast-path, the further right you can push before
paying MWPM's latency**, and the ConvGRU fast-path buys a real accurate-and-real-time point.
That is the trilemma navigated, one step better than §7.

---

## 11. Closing the surface-code gap — exact (x,y,t) Conv3d

§8-§10 flattened the surface code's 2D lattice into one spatial axis so the 2D-CNN could
run — an approximation that costs adjacency. The exact fix is to keep the geometry: place
each detector at its real `(t, y, x)` cell and use a **Conv3d** whose kernel sees genuine
space-space-time neighbours (`src/conv3d.py`, `grid_layout_3d`). The surface code d=5 maps
to a clean `(T,Y,X) = (6,6,6)` grid; d=7 to `(8,8,8)`.

**Surface d=5, p=0.01** (`python -m src.surface_deep`, `results/surface_deep_d5.json`):

| decoder | LER | latency | params | ≤1 µs? |
|---|---|---|---|---|
| MWPM | 0.0054 | 0.96 µs | — | ✅ (edge) |
| ConvGRU (flattened space) | 0.0266 | 1.05 µs | 91k | ❌ |
| Conv3d `(x,y,t)`, tiny (4,8) | 0.0572 | **0.59 µs** | 84k | ✅ |

**Conv3d as the hybrid fast-path** — the real win:

| threshold | LER | escalate | honest latency | ≤ 1 µs? |
|---|---|---|---|---|
| 0.8 | 0.0100 | 27.9% | 0.854 µs | ✅ |
| 0.9 | 0.0086 | 29.9% | 0.874 µs | ✅ |
| 0.95 | 0.0078 | 32.3% | 0.897 µs | ✅ |
| **0.99** | **0.0063** | **40.2%** | **0.974 µs** | ✅ |

**Insights:**
- **Standalone, the tiny Conv3d is *less* accurate** than the bigger flattened ConvGRU
  (0.057 vs 0.027) — with only (4,8) channels it is under-parameterized. But it is **cheap**
  (0.59 µs), because the exact geometry needs far fewer parameters than a flatten head.
- **As a hybrid fast-path it wins outright.** The exact-lattice conv gives well-calibrated
  confidence, and because it is cheap, escalating even ~40% of syndromes to MWPM **stays
  under budget**: **LER 0.0063 @ 0.974 µs — matching MWPM's 0.0054 inside the 1 µs budget.**
  *(SUPERSEDED — see §18: this was phenomenological noise + single-seed + batched MWPM; under
  circuit-level noise, multi-seed, and single-shot MWPM it is over budget.)*
  The flattened ConvGRU could not do this — it was already over budget standalone (1.05 µs).
- The lesson from §8 reversed: *respecting the real 2D+time geometry* is what makes the
  surface-code hybrid work. A cheap-but-exact fast-path beats an expensive approximate one.

**Surface d=7, p=0.01 (336 detectors) — the honest boundary** (`results/surface_deep_d7.json`):

| decoder | LER | latency | ≤1 µs? |
|---|---|---|---|
| MWPM | 0.0015 | **3.24 µs** | ❌ unusable real-time |
| ConvGRU (flattened) | 0.084 | 2.60 µs | ❌ |
| Conv3d, tiny (2,4) | 0.130 | 0.375 µs | ✅ but weak |

Conv3d-hybrid: @0.5 → LER 0.099, escalate 9.8%, 0.69 µs (under budget, poor accuracy);
@0.6 → LER 0.020, escalate **42%**, 1.73 µs (over budget). There is a **cliff**: below the
knee the fast-path escalates too little to be accurate; above it, escalation jumps past 40%,
and at MWPM's 3.24 µs even 20% escalation blows the 1 µs budget.

**The d=7 lesson (stated straight):** at large distance the budget is brutal — MWPM is so
slow that the hybrid can only afford a *few percent* escalation, which demands a fast-path
that is **both cheap and accurate**. The tiny (2,4) Conv3d that fits the latency budget is
too under-parameterized to be accurate, and its confidence is poorly calibrated (the cliff).
Closing d=7 under budget needs what the field is still building: a fast-path with MWPM-level
accuracy at ns latency (larger nets on real accelerators, GNNs on the matching graph,
hierarchical/windowed decoding). This project reaches the frontier and names it, rather than
hiding it — the clean win is d=5; d=7 is open.

---

## 12. The threshold — the code's headline physics number

Everything above used a single phenomenological knob `p`. A real threshold number needs
**circuit-level noise** (two-qubit gate depolarization included, via Stim's
`after_clifford_depolarization` — `build_code(..., circuit_level=True)`). A code only helps
*below* its threshold `p_th`: below it, more qubits (larger d) suppress the logical error;
above it, more qubits make it worse. So LER-vs-`p` curves for several distances **cross at
`p_th`**. Decoded with MWPM so the crossing reflects the *code*, not a decoder artefact.
`python -m src.threshold surface` / `... repetition`.

**Surface code** (`results/threshold_surface.png`, `threshold_surface.json`):

| p | d=3 | d=5 | d=7 |
|---|---|---|---|
| 0.2% | 0.0029 | 0.0011 | **0.0002** | ← below: larger d wins |
| 0.5% | 0.0167 | 0.0135 | 0.0103 | |
| 0.7% | 0.0324 | 0.0356 | 0.0347 | ← the crossing |
| 1.0% | 0.0586 | 0.0828 | **0.1045** | ← above: larger d loses |

**Estimated threshold `p_th ~ 0.67%`** *(superseded by §18: proper scaling collapse gives
0.64% ± 0.03%, ν = 1.20 ± 0.02)* — squarely in the literature's ~0.5–0.7% band for
uniform circuit-level depolarizing noise on the rotated surface code.

**Repetition code** (`results/threshold_repetition.png`): **`p_th ~ 5.65%`** — crossing
between p=5% (0.123/0.117/0.110, d=7 still best) and p=7% (0.196/0.220/0.236, inverted).

**Insights:**
- **The crossing is real and clean on both codes** — the pipeline reproduces the defining
  physics of QEC, not just a decoder benchmark.
- **The repetition code tolerates ~8× more noise (5.65% vs 0.67%)** because it only corrects
  one error type (bit-flips); the surface code corrects both X and Z, which is harder and
  costs threshold. This is exactly why the repetition code is the teaching example and the
  surface code is what you actually deploy.
- Circuit-level noise makes the surface code meaningfully harder than the phenomenological
  runs in §8 (at p=1% the d=7 LER is 0.10 here vs 0.0014 phenomenological) — the honest
  model to benchmark decoders against.

---

## 13. The matching-graph GNN — the field's architecture, and its honest cost

The object MWPM decodes is a graph (detectors = nodes, error mechanisms = edges). A GNN
(`src/gnn.py`) operates on it natively: each node starts with its syndrome bit, exchanges
messages with graph neighbours for a few rounds, and a sum-readout predicts the flip. Its
appeal for scale: message passing costs ~EDGES (sparse: 430 edges at surface d=5, 1414 at
d=7 — ~linear in detectors), and it respects the exact geometry.

**Getting it to learn was the first lesson.** A bare GNN (syndrome bit only) scored 0.24 on
repetition d=7 — worse than a plain MLP. The fix: **positional encodings** (each node's
normalized detector coordinates + a boundary flag) and **edge weights** (gate each message
by `exp(-w)`, the matching-graph weight MWPM itself uses). With those, the GNN learns
properly — 0.24 → 0.11 on repetition d=7, matching the MLP. Without a node identity, every
lit detector looks the same and shallow message passing can't tell interior from boundary.

**But on the surface code it does not win** (`python -m src.gnn_bench`, circuit-level noise):

| | MWPM | GNN (this build) | best conv (prior §11) |
|---|---|---|---|
| surface d=5, p=0.5% | 0.014 @ 1.5 µs | 0.082 @ 2.1 µs | Conv3d-hybrid 0.006 @ 0.97 µs |
| surface d=7, p=0.5% | 0.011 @ 5.7 µs | **0.184** @ 3.5 µs | — |

**Insights (stated straight):**
- **A naive hand-rolled GNN does not beat the tuned Conv3d, and does not close d=7.** At d=7
  it barely learns (0.184) — H=24, 4 layers cannot propagate information across a graph of
  diameter ~14, and the per-node dense linears (cost ~ n·H²·L) push latency over budget.
- The GNN's sparse-edge advantage is real for the *aggregation* step, but the per-node MLPs
  dominate the FLOP count at these sizes, so the theoretical scaling win does not show up.
- This matches the landscape doc: the GNN decoders that actually beat MWPM (Google/Riverlane)
  are large, use ~distance message-passing layers, run on GPUs/optimized kernels
  (torch_geometric-class ops), and take real engineering. A small CPU reference does not get
  there. **The architecture is right; the naive implementation is not enough** — d=7 stays open.

---

## 14. Real hardware — decoding Google's Sycamore syndromes

Everything above ran on Stim. This runs the decoders on the **actual detection events** from
Google's 2023 experiment *"Suppressing quantum errors by scaling a surface code logical
qubit"* (Nature 614; data: Zenodo 6804040) — real d=3 and d=5 surface-code memory runs on
the Sycamore processor, 50,000 shots each. `python -m src.hardware <folder>`.

**Validation — the pipeline reproduces Google's own decoder exactly on real data:**

| experiment (real Sycamore) | dets | my MWPM | Google pymatching | Google corr-match | Google tensor-net |
|---|---|---|---|---|---|
| d=3, 1 round | 8 | **0.0163** | 0.0163 | 0.0163 | 0.0162 |
| d=3, 3 rounds | 24 | **0.0925** | 0.0925 | 0.0885 | 0.0766 |
| d=3, 5 rounds | 40 | **0.1519** | 0.1519 | 0.1406 | 0.1250 |
| d=3, 9 rounds | 72 | **0.2562** | 0.2562 | 0.2391 | 0.2172 |
| d=5, 3 rounds | 72 | **0.0730** | 0.0730 | 0.0646 | 0.0516 |
| d=5, 5 rounds | 120 | **0.1464** | 0.1464 | 0.1275 | 0.1045 |

**Insights:**
- **My MWPM matches Google's pymatching to the digit on every real experiment** — the whole
  Stim→DEM→PyMatching pipeline is correct on real hardware syndromes, not just in simulation.
  This is the real-hardware anchor (the analogue of validating quantum-similarity on `ibm_fez`).
- **The real-noise advantage is visible in Google's own numbers:** correlated-matching and
  tensor-network beat plain matching (tn 0.077 vs pm 0.093 at d=3 r3; 0.052 vs 0.073 at d=5 r3).
  Real hardware has correlated noise a uniform model misses, and better decoders exploit it —
  the whole thesis for ML decoders.
- **A plain MLP trained on the real shots matches MWPM at low rounds** (0.017 vs 0.016, d=3 r1)
  **but underfits as the syndrome grows** — 25k training shots is too little for a 200-dim
  input, so it degrades past a few rounds. Beating MWPM on real data (as correlated-matching
  and TN do) needs the structure-aware decoders and far more data, not a vanilla MLP. Honest
  boundary, consistent with §11-§13.
- Deep rounds (r25) drive every decoder toward LER ≈ 0.43 — the logical qubit has largely
  decohered, so there is little left to decode; the informative regime is low rounds.

---

## 15. GPU scaling — does more model + more data close d=7? (No — the wall is architectural)

The CPU forced tiny nets and small data, which left an obvious question: was d=7 open only
because we were compute-limited? We put torch on the local **AMD RX 7600 (ROCm 6.2, gfx1102,
`HSA_OVERRIDE_GFX_VERSION=11.0.0`)** and trained full-size Conv3d decoders on the surface
code with circuit-level noise, at distances the CPU could not reach.
`HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m src.gpu_conv`.

**The MWPM real-time gap widens fast** (circuit-level, measured):

| d | detectors | MWPM LER | MWPM latency | vs 1 µs budget |
|---|---|---|---|---|
| 3 | 24 | — | ~0.14 µs | ✅ |
| 5 | 120 | 0.005 | ~1.0 µs | ✅ (edge) |
| 7 | 336 | 0.010 | **5.3 µs** | ❌ 5× over |
| 9 | 720 | 0.007 | **12.5 µs** | ❌ 12× over |

**A full-size Conv3d at d=7 is worse AND slower** (`results/gpu_conv_d7.json`, GPU):

| Conv3d @ d=7 | LER | latency | params |
|---|---|---|---|
| tiny (2,4), CPU (§11) | 0.130 | 0.375 µs | 49k |
| **big (16,32,head96), GPU** | **0.186** | **17.7 µs** | 1.59M |

The 40× bigger net is *less* accurate (undertrained and/or plateaued) and **47× slower** —
its FC head + wide conv blow the FLOP budget to 17.7 µs. Every hybrid threshold sits at
18-19 µs (18× over budget).

**We reached d=9** (720 detectors — impossible on CPU; the (16,32) conv OOMs the 8 GB card at
batch 1024, so a leaner (8,16) conv). It is even worse: **Conv3d 0.327 @ 8.9 µs** vs MWPM
0.007 @ 12.5 µs, best hybrid 16.8 µs — all far over budget. The neural accuracy **degrades
with distance while MWPM holds**:

| d | MWPM LER | Conv3d LER | Conv3d latency |
|---|---|---|---|
| 5 | 0.005 | 0.031 | ~1 µs |
| 7 | 0.010 | 0.186 | 17.7 µs |
| 9 | 0.007 | **0.327** | 8.9 µs |

The learned decoder falls off a cliff (0.03 → 0.19 → 0.33) as the code grows; MWPM stays near
0.5-1% but its latency climbs past 12 µs. The vise tightens with distance — exactly the regime
where a *fundamentally* better architecture (not a bigger conv) is required.

**Insights (the honest verdict of the GPU experiment):**
- **Scaling the Conv3d up does not close d=7 — it makes the trilemma worse.** More channels
  = more FLOPs = more latency, with no accuracy gain. Cheap-but-weak (tiny conv, 0.13 @ 0.4 µs)
  and big-but-slow (0.19 @ 17.7 µs) are two ends of the same vise; neither is accurate AND
  real-time at d≥7.
- **The GPU confirms the frontier is architectural, not compute.** Closing d≥7 under 1 µs is
  not a "train a bigger net" problem. It needs the field's actual answer: a fundamentally more
  data-efficient architecture (AlphaQubit's recurrent transformer, pretrained on enormous
  data) for accuracy, and dedicated FPGA/ASIC hardware for latency — neither of which is "more
  epochs on a consumer GPU."
- **The GPU is a training tool, not the real-time target.** GPU per-shot latency is irrelevant
  to the 1 µs budget (real-time decoders deploy on FPGAs). The FLOP-intrinsic estimate remains
  the honest deployment proxy — and it says a bigger conv is strictly worse.
- Practical ROCm notes: consumer RDNA3 needs `HSA_OVERRIDE_GFX_VERSION=11.0.0`; first Conv3d
  pays a slow MIOpen kernel-compile then caches; d=9 needs `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`
  and a small batch to fit 8 GB. The hand-rolled GNN was dropped from the GPU sweep — its
  index_add message passing is too slow to train at scale even on GPU, and it already lost to
  the Conv3d (§13).

---

## 16. The syndrome transformer — expressiveness buys accuracy, not latency

The GPU study (§15) said scaling a Conv3d does not help; the field's answer is a different
*architecture*, AlphaQubit's recurrent transformer. We built a compact version
(`src/transformer.py`): each detector is a token carrying its syndrome bit plus a learned
positional embedding of its real `(x, y, t)` coordinate, a stack of transformer-encoder layers
mixes the tokens with global self-attention, and a mean-pool head reads the flip. Self-attention
lets a defect and its far-away partner (the ends of a logical-flipping error chain) interact in
one hop, instead of many conv/message-passing steps. All numbers carry 95% Wilson CIs and the
Transformer-vs-Conv3d comparison carries a paired bootstrap (`src/stats.py`); surface code,
circuit-level noise, `p=0.005`. `python -m src.transformer_bench`.

**Surface d=5 (120 detectors):**

| decoder | LER (95% CI) | latency | params |
|---|---|---|---|
| MWPM | 0.0145 [0.0134, 0.0157] | 1.66 µs | — |
| Conv3d | 0.0839 [0.0812, 0.0866] | 1.92 µs | 170k |
| **Transformer** | **0.0765 [0.0739, 0.0791]** | **34.7 µs** | 105k |

**Insights:**
- **The transformer is significantly more accurate than the Conv3d** — the CIs do not overlap,
  and in a paired bootstrap over the identical test shots the transformer had the lower LER in
  **2000 of 2000 resamples** (P = 1.000, ΔLER −0.0074). Expressiveness helps: global attention
  decodes better than a local convolution. This is the architectural lever §15 pointed to.
- **It buys that accuracy at ruinous latency.** At 34.7 µs the transformer is 18× slower than
  the Conv3d and 35× over the 1 µs budget — attention is O(tokens²). This is the AlphaQubit
  profile exactly: the most accurate learned decoder is far too slow for real time as-is.
- **Neither learned decoder approaches MWPM** at d=5 (0.0145) on this circuit-level noise —
  the transformer narrows the learned-decoder gap, it does not close the gap to matching.
- Training cost is real too: the d=5 transformer took ~17 min on the RX 7600 vs ~5 min for the
  Conv3d, and attention memory/compute grows with detector count.

**Surface d=7 (336 detectors) — the d=5 win does NOT transfer:**

| decoder | LER (95% CI) | latency | params |
|---|---|---|---|
| MWPM | 0.0101 [0.0091, 0.0111] | 5.12 µs | — |
| Conv3d | 0.2038 [0.1999, 0.2078] | 4.55 µs | 397k |
| Transformer | 0.2646 [0.2603, 0.2689] | 152.9 µs | 105k |

At d=7 the **same compact transformer is significantly *worse* than the Conv3d** — ΔLER +0.061,
and in the paired bootstrap the transformer had the lower LER in **0 of 2000 resamples**
(P = 0.000). Two things flip it:
- **It does not scale.** Fixed at 105k params / 3 layers / mean-pool, the transformer is
  under-parameterized for 336 tokens (vs 120 at d=5), and averaging over ~3× more tokens dilutes
  the defect signal. It needs to grow with the code; it did not, so it fell behind the Conv3d
  (which we did grow to 397k here).
- **Latency explodes quadratically.** 34.7 µs (d=5) → 152.9 µs (d=7), 153× over budget, because
  attention is O(tokens²). The transformer took 71 min to train at d=7 on the RX 7600.

**The honest lesson:** a small architecture swap is not a free win. The transformer's d=5
advantage is *size- and data-dependent* — a fixed compact transformer hits the same wall the
Conv3d does at d=7, and worse on latency. AlphaQubit's real accuracy comes from a much larger
model plus massive pretraining; you cannot get it from a 100k-parameter attention stack on Stim
data. This sharpens §15: closing d=7 is about *scale and data*, and even then latency (attention
is quadratic) keeps the transformer out of the real-time budget.

`python -m src.transformer_bench` · `results/transformer_d{5,7}.json`

---

## 17. Innovation MVPs — cost-aware routing beats a better standalone net

Everything above is replication-grade benchmarking. Four MVPs push past it (`innovations/`,
each with honest CIs + bootstrap). The unifying result: two attempts to beat MWPM with a
*better single decoder* fail (the transformer loses at d=7, §16; a learned residual can't beat
MWPM on real hardware), so the leverage is in **routing** between a cheap fast decoder and exact
MWPM, and three MVPs find real headroom there.

| MVP | verdict | headline |
|---|---|---|
| **hard-syndromes** | fixable | **92.6%** of the fast decoder's errors are MWPM-decodable (7.4% intrinsic) |
| **referee** | wins on budget axis, **dominated on honest latency** | budget 40%: 0.0229 vs 0.0307; but charged its 0.53µs compute, confidence wins (0.023 vs 0.062 @ 1.33µs) |
| **cascade** | cheap approximate middle tier wins on compiled cost | MWPM-accuracy at **1.12 µs vs 2.67 µs (2.4×)** via fast→Union-Find→MWPM |
| **residual** | honest negative | flat residual ≈ MWPM on real Sycamore; the signal is in the `pij` correlation matrix, not raw bits |

**The through-line:** 93% of a learned decoder's errors are recoverable by escalation, a learned
referee escalates smarter than the net's own confidence, and a near-linear Union-Find middle
tier makes escalation cheaper. The residual MVP is the honest boundary — a *flat* learned
decoder cannot capture real correlated noise, which is exactly why routing (not a new standalone
net) is the productive angle. Full synthesis + go-deeper paths: `innovations/README.md`.

---

## 18. Hardening — corrections that supersede earlier headline claims

A referee-proof pass (`docs/hardening.md`, `src/{threshold_scaling,multiseed_headlines,mwpm_gap,latency_singleshot}.py`)
re-checked the load-bearing claims. Three supersede numbers above:

- **Threshold (supersedes §12's `p_th ~ 0.67%`):** a proper finite-size scaling collapse gives
  **`p_th = 0.64% +/- 0.03%`, `nu = 1.20 +/- 0.02`** — same band, now with an error bar and a critical
  exponent. Claim survives, number tightened.
- **"Inside the 1 µs budget" (supersedes §7 and §11):** those claims used single-seed runs, a
  favorable phenomenological-noise setting, and **batched** MWPM latency. Under circuit-level noise,
  5 seeds, and **single-shot** MWPM (what a real-time loop actually pays — 1.5–16× the batched
  number), the Conv3d-hybrid *recovers MWPM accuracy* (0.016 ± 0.001 vs 0.014) but its accurate
  operating point is **1.4–3× over the budget** (≈60% escalation → 1.7 µs batched / 3.1 µs
  single-shot). Matching MWPM *inside the budget* at d≥5 does **not** hold. The §11 "0.0063 @ 0.974 µs"
  was phenomenological + single-seed + batched; it does not survive.
- **Referee vs MWPM gap (extends §16):** the learned referee clears Dentelski's bar — ranking AUC
  0.862 (referee) > 0.843 (softmax) > **0.762 (MWPM complementary gap)** — but the gap is the
  weakest *and* most expensive signal (16.5 µs). The referee's edge over softmax is modest (~1.3σ).

The honest net: physics (threshold), the MWPM baseline, referee-beats-gap, and
hybrid-recovers-accuracy all survive; the "inside the 1 µs budget" headline does not. This is the
methodology rejecting our own optimistic claim — the paper (`PAPER.md` abstract, §4.3–4.4, §6.2–6.3,
§8) is corrected accordingly.

---

## Running conclusions

1. Decoding is nonlinear; linear models are useless.
2. At small distance (d=3) almost any nonlinear model matches MWPM.
3. As distance grows, all simple learned models fall behind MWPM; more data helps but
   slowly (d=7: 8× data ≈ halves the error, still 3.5× worse than MWPM).
4. Ensembling weak+strong models hurts; the confidence-gated hybrid is the only
   combination that reaches MWPM accuracy — but needs a stronger fast-path to be *fast*.
5. Honest latency: a small neural decoder is intrinsically ~10 ns; the real problem is
   accuracy-at-scale, not neural speed.
6. Structure helps a little via features; the real lever is a weight-sharing CNN/GNN.
7. The whole pipeline generalizes to the real 2D surface code unchanged; the trilemma is
   more acute there (MWPM crosses the 1 µs budget by d=7, 336 detectors).
8. A flat 2D-CNN loses the trilemma on the surface code — flattening 2D destroys adjacency
   and bloats the FC head. The fix is an architecture that respects space *and* time.
9. **Spatial + temporal structure together (ConvGRU) is the best learned decoder on both
   codes** — better than CNN (space only) or GRU (time only). This is why the field's
   decoders are conv+recurrent (AlphaQubit).
10. **A stronger fast-path is the real lever on the trilemma.** The ConvGRU-hybrid reaches
    LER 0.019 @ 0.88 µs on repetition d=7 — 1.7× more accurate than the CNN-hybrid at lower
    latency — because a better fast-path escalates less. Better fast-path ⇒ the hybrid's
    accurate-and-real-time point moves toward MWPM.
11. **Exact geometry beats an expensive approximation.** A cheap Conv3d over the real
    `(x,y,t)` surface lattice, used as a hybrid fast-path, matches MWPM at d=5 inside budget
    (LER 0.0063 @ 0.974 µs) where the flattened ConvGRU could not. Respecting the geometry
    lets a *smaller* net do the job.
12. **The frontier is named, not hidden.** At surface d=7 MWPM is unusable real-time
    (3.24 µs), and no under-budget hybrid recovers its accuracy — the cheap fast-path is too
    weak and escalation gets too expensive. This is the open problem the field works on.
13. **The pipeline reproduces the defining physics.** With circuit-level noise the codes show
    a clean threshold crossing — surface `p_th ~ 0.67%`, repetition `~ 5.65%` — both in the
    literature range. The repetition code tolerates ~8× more noise because it fights only
    bit-flips; the surface code pays threshold to correct both X and Z.
14. **A naive GNN is not enough.** The matching-graph GNN learns only after positional
    encodings + edge weights are added, and even then it does not beat the tuned Conv3d or
    close d=7 — the field's GNN decoders need scale and engineering a small CPU reference
    can't reach. The architecture is right; the toy implementation isn't.
15. **The pipeline is correct on REAL hardware.** On Google's Sycamore d=3/d=5 syndromes, our
    MWPM reproduces Google's own pymatching to the digit. Google's correlated-matching and
    tensor-network beat plain matching on the real shots — proof the real-noise advantage
    exists — while a plain MLP matches MWPM only at low rounds. Capturing the real-data
    advantage needs the sophisticated decoders, not a vanilla net.
16. **The d=7 wall is architectural, not compute.** Given a real GPU (RX 7600, ROCm), a
    full-size Conv3d at d=7 is *worse and slower* than the tiny one (0.19 @ 17.7 µs vs
    0.13 @ 0.4 µs) — scaling up makes the trilemma worse. MWPM's latency meanwhile grows to
    5.3 µs (d=7) and 12.5 µs (d=9). Closing d≥7 under budget needs AlphaQubit-class
    architecture + FPGA hardware, not more epochs on a consumer GPU.
17. **A transformer's advantage is size-dependent, and its latency is quadratic.** Global
    self-attention beats the Conv3d significantly at d=5 (bootstrap P=1.000) but a *fixed*
    compact transformer *loses* to the Conv3d at d=7 (P=0.000) — it does not scale with the
    code, and its latency explodes 34.7 µs → 152.9 µs. A small architecture swap is not a free
    win; AlphaQubit's accuracy needs a much larger model + massive pretraining, and even then
    attention stays out of the real-time budget.

**Next / open:** close surface d=7 under budget — needs a fast-path that is *both* cheap and
MWPM-accurate (larger nets on real accelerators, a GNN on the matching graph, or
hierarchical/windowed decoding). Larger-distance sweeps want a GPU ROCm env (the local
RX 7600 needs a py3.12 build); and a real-hardware syndrome stream. See
`docs/ml-qec-decoders-landscape.md` for field context.
