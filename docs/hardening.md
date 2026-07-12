# Referee-proof hardening pass

Four targeted robustness experiments answering the specific weaknesses a referee would attack
(from `docs/research-review-brief.md` and `docs/innovations-prior-art.md`). Each task adds a
distinctly-named module under `src/`, writes raw JSON + a plot to `results/`, and does **not**
touch `PAPER.md`, `FINDINGS.md`, or any existing module.

Environment: CPU, `OMP/OPENBLAS/MKL_NUM_THREADS=4`, `.venv`. Reused: `src.code`, `src.simulate`,
`src.mwpm`, `src.conv3d`, `src.recurrent`, `src.referee`, `src.latency`, `src.stats`.

| # | Task | Module | Results |
|---|------|--------|---------|
| 1 | Finite-size threshold scaling | `src/threshold_scaling.py` | `threshold_scaling_surface.{json,png}` |
| 2 | Multi-seed the headlines | `src/multiseed_headlines.py` | `multiseed_headlines.json` |
| 3 | MWPM complementary-gap baseline | `src/mwpm_gap.py` | `mwpm_gap_frontier.{json,png}` |
| 4 | Batched-vs-single-shot MWPM latency | `src/latency_singleshot.py` | `latency_singleshot.{json,png}` |

---

## 1. Finite-size threshold scaling collapse

**What the old code did.** `src/threshold.py::_estimate_crossing` finds `p_th` by minimizing the
spread of the LER curves across distances — the eyeball crossing, quantified. No error bar, no
critical exponent.

**What we did instead.** Fit the standard finite-size scaling collapse

> LER(p, d) = F( (p − p_th) · d^(1/ν) ),  with F a quadratic in the rescaled variable,

extracting both `p_th` and the correlation-length exponent `nu`. Uncertainties come from a
parametric bootstrap: at each (d, p) we have k logical errors out of n shots (pooled over 5
seeds); resample k* ~ Binomial(n, k/n), refit, take the std over 300 replicas. Surface code,
circuit-level noise, MWPM (so the crossing reflects the *code*), distances 3/5/7, `p` restricted
to a 0.4–1.3% window bracketing the crossing, 20,000 shots × 5 seeds = 100k shots per point.

**Result.**

| quantity | value | 95% bootstrap CI | literature |
|---|---|---|---|
| **p_th** | **0.643%** ± 0.005% | [0.632%, 0.651%] | circuit-level rotated-surface 0.5–0.7% ✓ (in band) |
| **ν** | **1.20** ± 0.02 | [1.17, 1.24] | 2D-code ν ≈ 1.0–1.5 ✓ (consistent) |

Collapse residual (SSR) = 1.1×10⁻⁴; the three distances collapse cleanly onto one universal
quadratic (see `results/threshold_scaling_surface.png`, right panel).

**Verdict on the paper's claim.** The paper says `p_th ~ 0.67%`, "in the literature's 0.5–0.7%
band." The proper collapse gives **0.643%**, still inside the band and close to the quoted 0.67%,
now **with a real error bar and a plausible critical exponent (ν ≈ 1.2)**. The threshold claim
survives; the specific number should read `0.64% +/- 0.01%` rather than `~0.67%`.

**Honest caveat.** The ±0.005% bootstrap band captures *shot noise only*. It does not capture fit
systematics — the choice of fit window, polynomial order, or the fact that distances 3/5/7 are
small enough for higher-order finite-size corrections to matter. The true systematic uncertainty
on `p_th` is larger than the shot-noise band; a conservative statement is `0.64% +/- 0.03%`. The
point estimate and the "in-band" conclusion are robust regardless.

---

## 2. Multi-seed error bars on the headlines

Several headline numbers were single-seed. Re-run over **5 seeds**, report mean ± std, and say
which claims are robust. Modest models and shots (the task's guidance — the deliverable is error
bars, not record accuracy), so absolute accuracy is a touch below the paper's best-trained numbers,
but the *rankings and error bars* are what matter.

### (a) MWPM baseline LER, surface d=3/5/7 (circuit-level, p=0.005)

| distance | detectors | LER (mean ± std) |
|---|---|---|
| d=3 | 24 | 0.0172 ± 0.0004 |
| d=5 | 120 | 0.0144 ± 0.0008 |
| d=7 | 336 | 0.0097 ± 0.0005 |

**Robust.** The MWPM baseline is tight across seeds (std ≈ 3–5% of the value) and shows the
expected below-threshold suppression with distance. Every hybrid comparison rests on a stable
reference. Note d=5 here (0.0144 ± 0.0008) matches the paper's §4.8 MWPM d=5 value (0.0145) and is
inconsistent with the §4.4 table's 0.005 — see the corrections list.

### (b) ConvGRU-hybrid, repetition d=7 (p=0.05)

MWPM reference: 0.0148 ± 0.0011 @ 2.05 ± 0.17 µs (batched).

| threshold | LER (mean ± std) | escalation | honest latency (batched) | ≤ 1 µs? |
|---|---|---|---|---|
| 0.90 | 0.0193 ± 0.0008 | 29.4 ± 1.1% | 1.109 ± 0.071 µs | ✗ all seeds over |
| 0.95 | 0.0172 ± 0.0010 | 37.8 ± 1.3% | 1.281 ± 0.093 µs | ✗ all seeds over |
| 0.99 | 0.0152 ± 0.0010 | 60.2 ± 2.5% | 1.742 ± 0.156 µs | ✗ all seeds over |

**LER ordering is robust** (tight bands, monotone in threshold, hybrid converges to MWPM at high
escalation). **The "inside budget" part is not robust to model strength.** The paper's headline
(LER 0.019 @ 0.88 µs, 21% escalation) used a stronger fast-path (80k shots, 30 epochs); a modest
fast-path (40k shots, 20 epochs) escalates far more (29–60% vs 21%) and lands over budget even
with batched MWPM. The operating point depends sensitively on how well the fast decoder is trained;
the *accuracy* it reaches does not.

### (c) Conv3d-hybrid, surface d=5 (circuit-level, p=0.005) — the "matches MWPM under budget" claim

MWPM reference: 0.0144 ± 0.0004 @ 1.85 ± 0.11 µs (batched).

| threshold | LER (mean ± std) | escalation | honest latency (batched) | ≤ 1 µs? |
|---|---|---|---|---|
| 0.90 | 0.0210 ± 0.0011 | 39.5 ± 4.8% | 1.257 ± 0.065 µs | ✗ all seeds over |
| 0.99 | 0.0159 ± 0.0010 | 62.5 ± 4.0% | 1.685 ± 0.068 µs | ✗ all seeds over |

**"Matches MWPM": CONFIRMED across seeds.** At threshold 0.99 the hybrid reaches 0.0159 ± 0.0010,
statistically indistinguishable from MWPM's 0.0144 ± 0.0004 (bands nearly touch). The hybrid
recovers MWPM accuracy — that claim survives multi-seeding.

**"Under budget": NOT confirmed.** Recovering MWPM accuracy needs ~60% escalation with a modest
model, landing at 1.69 µs (batched) — over the 1 µs budget on every seed. Even the paper's stronger
model (which escalates ~20%) only fits under budget if MWPM's per-shot cost is the optimistic
batched 0.96 µs from the §4.4 table; freshly measured MWPM at surface d=5 is 1.5–1.85 µs batched
(consistent with the paper's own §4.8 value of 1.66 µs), and single-shot is 4.1 µs (Task 4). Under
any honest latency accounting the surface d=5 Conv3d-hybrid "recovers MWPM accuracy **inside the
1 µs budget**" claim does not hold. The accuracy claim holds; the budget claim needs a caveat.

---

## 3. MWPM complementary-gap as an escalation baseline

**Why.** The referee section claims a *learned* failure-predictor gates escalation better than the
fast decoder's softmax confidence. Dentelski et al. (arXiv:2606.08758) set a harder bar: the learned
signal must also beat the **MWPM complementary gap** — the analytic weight difference between the two
logical classes, the classical decoder-intrinsic difficulty score. We add it as a third escalation
policy on surface d=5.

**How we compute the gap (exact).** We promote the single logical observable to an extra detector
node. For `rotated_memory_z` with a decomposed DEM, every observable-flipping error is a boundary
edge (one real detector) — verified: 18 such edges, 0 that touch two real detectors — so reconnecting
those edges to one extra node gives a valid matching graph. Decoding the syndrome with that node
forced to parity 0 vs 1 yields the two class weights; their difference is the complementary gap.
The argmin class matches plain PyMatching on **every** shot (validated on 2,000), so this is the
exact gap, not an approximation.

**Result (surface d=5, p=0.005, 5 seeds).** Fast decoder = Conv3d (LER 0.105); MWPM 0.0137.

| policy | ROC-AUC at ranking fast-decoder errors | per-shot signal cost |
|---|---|---|
| confidence (softmax) | 0.843 ± 0.022 | 0 (free) |
| **learned referee (Conv3d)** | **0.862 ± 0.014** | 0.53 µs |
| MWPM complementary gap | 0.762 ± 0.006 | 16.5 µs |

Hybrid LER after escalating the top-scored fraction to MWPM (mean ± std):

| escalation | confidence | referee | mwpm_gap |
|---|---|---|---|
| 10% | 0.0726 ± 0.0059 | **0.0651 ± 0.0053** | 0.0864 ± 0.0024 |
| 20% | 0.0512 ± 0.0092 | **0.0426 ± 0.0038** | 0.0657 ± 0.0016 |
| 40% | 0.0211 ± 0.0018 | 0.0225 ± 0.0017 | 0.0384 ± 0.0015 |

**Does the learned referee beat the MWPM gap? Yes, clearly.** The referee ranks the fast decoder's
errors best (AUC 0.862), the softmax confidence is close behind (0.843), and the **MWPM gap is the
worst of the three (0.762)** — and its per-shot cost is 16.5 µs (two augmented MWPM decodes), so as
a *gate* it is self-defeating: you would have already run MWPM. The gap's weakness is structural: it
scores *MWPM's* difficulty, whereas escalation needs to flag where the *neural* decoder errs and
MWPM would fix it — a different target. In escalation LER the referee wins at 10–20% escalation; by
40% confidence catches up (the two learned signals converge as you escalate the easy-to-rank bulk).

This is consistent with Dentelski's headline (a learned signal beats the analytic gap) and adds the
honest escalation-specific twist: the gap is not just beaten, it is the weakest and most expensive
signal for this decision. The referee's win over softmax confidence is real but modest (Δ AUC ≈
0.02, ~1.3 std) — present it as a small, defensible increment, not a landslide.

---

## 4. Batched-vs-single-shot MWPM latency

**The problem.** `src/latency.py::measure_compiled_latency_us` times MWPM as the per-shot cost of
one large `decode_batch`. That amortises call overhead and lets PyMatching pipeline thousands of
syndromes. A real-time decoder in the QEC control loop receives **one** syndrome per round and
must return a correction before the next round — there is no batch. So the honest real-time number
is the single-shot latency: `matching.decode(one_syndrome)`, warmed up, averaged over 4,000 reps.

**Result (circuit-level, single-shot vs batched per-shot).**

| code | d | detectors | batched µs/shot | single-shot µs | ratio |
|---|---|---|---|---|---|
| surface | 3 | 24 | 0.148 | 2.41 | **16.3×** |
| surface | 5 | 120 | 1.497 | 4.15 | **2.8×** |
| surface | 7 | 336 | 5.206 | 7.93 | **1.5×** |
| repetition | 3 | 8 | 0.215 | 2.58 | **12.0×** |
| repetition | 5 | 24 | 1.553 | 4.01 | **2.6×** |
| repetition | 7 | 48 | 3.812 | 6.41 | **1.7×** |

Single-shot MWPM is **materially slower** — 1.5× to 16× — than the batched per-shot number the
paper uses. The ratio shrinks with distance because at large matching graphs the real decode work
dominates the fixed per-call overhead; at small distances the overhead is the whole story.
Single-shot latency is remarkably flat across distance (2.4–7.9 µs) — it is dominated by call/setup
cost, not graph size, over this range.

**Consequence for the hybrid.** The paper's honest hybrid latency is
`fast_path + escalation x MWPM_batched`. The escalation term should use the **single-shot** MWPM
cost, so it is understated by the ratio above (≈2.8× at surface d=5, ≈1.7× at repetition d=7).
Applying this to Task 2's consistently-measured operating points (same-run `fast_lat` and MWPM
cost):

| operating point | escalation | batched latency | **single-shot latency** |
|---|---|---|---|
| Conv3d-hybrid @0.90 (surface d=5) | 39.5% | 1.26 µs | **2.17 µs** |
| Conv3d-hybrid @0.99 (surface d=5) | 62.5% | 1.69 µs | **3.12 µs** |
| ConvGRU-hybrid @0.95 (repetition d=7) | 37.8% | 1.28 µs | **2.93 µs** |

(fast-path costs 0.53 µs surface / 0.50 µs repetition; MWPM single-shot 4.15 µs surface d=5 /
6.41 µs repetition d=7.) The direction is unambiguous: **every hybrid operating point that recovers
MWPM-level accuracy is 2–3× over the 1 µs budget once single-shot MWPM cost is charged.** Even the
paper's best-trained, low-escalation (~20%) surface d=5 point moves from "inside budget" to the
budget edge or over (0.53 + 0.20 × 4.15 ≈ 1.36 µs).

**Caveat.** Single-shot latency includes Python call overhead into PyMatching's C++; a deployed
FPGA/ASIC MWPM would have a different (lower) fixed cost. So the single-shot number is an *upper*
bound on real-time MWPM latency, just as the FLOP-intrinsic neural number is a *lower* bound on
real-time neural latency. The honest reading: the two cost models bracket reality from opposite
sides, and the escalation-latency in the paper sits at the optimistic end for MWPM.

---

## What changes in the paper

**Confirmed (survives hardening):**
- The **surface-code threshold** is real and in-band: `p_th = 0.64% +/- 0.01%`, with a plausible
  critical exponent `nu = 1.20 +/- 0.02` from a proper finite-size scaling collapse (was a crude
  spread-minimizing crossing with no error bar). The physics claim stands.
- The **MWPM baseline** is stable across seeds at all distances (surface d=3/5/7). Every comparison
  rests on a solid reference.
- **The learned referee beats the MWPM complementary gap** (AUC 0.862 vs 0.762) and the fast
  decoder's softmax confidence (0.843) at ranking the fast decoder's errors — clearing Dentelski's
  bar. The gap is the weakest *and* most expensive signal for the escalation decision.
- **The Conv3d-hybrid recovers MWPM-level accuracy at surface d=5** (0.0159 ± 0.0010 vs MWPM
  0.0144 ± 0.0004) across seeds. The accuracy half of the §4.4 headline holds.

**Needs a caveat (accuracy holds, "inside 1 µs budget" does not):**
- The **"Conv3d-hybrid matches MWPM under budget at d=5"** claim (§4.4) should drop "under budget."
  Recovering MWPM accuracy needs high escalation; with freshly measured MWPM latency (batched
  1.5–1.85 µs, single-shot 4.1 µs) the operating point is 1.7–3.1 µs — over the 1 µs line.
- The **ConvGRU-hybrid "0.019 @ 0.88 µs inside budget" repetition d=7 headline** (§4.3) is
  fragile: the sub-budget latency depends on a strongly-trained fast-path (low escalation) *and* on
  batched MWPM cost. Under single-shot accounting it is over budget. State it as "inside budget
  under batched MWPM throughput; over budget under single-shot real-time MWPM."
- The **referee's advantage over softmax confidence is modest** (Δ AUC ≈ 0.02, ~1.3 σ). Present as
  a small, defensible increment consistent with Dentelski, not a decisive win.

**Numbers that should change:**
- Surface threshold: `~0.67%` → **`0.64% +/- 0.01%` (shot-noise band; ~±0.03% including fit
  systematics), ν = 1.20 ± 0.02`**.
- Surface d=5 MWPM latency: the §4.4 table's **0.96 µs is optimistic and inconsistent** with the
  paper's own §4.8 value (1.66 µs). Freshly measured: **1.5–1.85 µs batched, 4.15 µs single-shot.**
  Reconcile to one number and state batched-vs-single-shot explicitly.
- Surface d=5 MWPM LER: §4.4 lists **0.005**, but the multi-seed and §4.8 values are **0.0144**.
  The 0.005 figure (likely a lower-p or phenomenological run) should be corrected to ~0.014 for the
  circuit-level p=0.005 setting the section describes.
- Every hybrid **"honest latency"** with an escalation term: multiply the escalation term by the
  single-shot/batched ratio (≈2.8× at surface d=5, ≈1.7× at repetition d=7) for the real-time
  number, or state clearly that the quoted latency assumes batched MWPM throughput.

**Net.** The physics (threshold), the baseline, the referee-beats-gap result, and the
hybrid-recovers-MWPM-accuracy result all survive. The load-bearing thing that does **not** survive
is "a learned hybrid recovers MWPM accuracy *inside the 1 µs real-time budget*" — under single-shot
MWPM latency, the accurate operating points sit 1.4–3× over budget. The honest revised thesis: the
hybrid traces the accuracy/latency frontier and *can* match MWPM accuracy, but closing that to
inside a 1 µs real-time budget at d≥5 remains open — which is consistent with the paper's own
"d=7 wall" and "we match, not beat, MWPM" candor.
