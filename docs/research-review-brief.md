# Brief for a Claude Science research-review session

Purpose: hand this repo to a Claude Science project acting as an **adversarial research
reviewer** for a machine-learned QEC-decoder study, and have it (1) find methodological flaws
a referee would catch, (2) verify our claims against the primary literature, and (3) propose
the highest-leverage next experiments. Honesty over praise — the goal is to make the work
survive scrutiny, not feel good.

## What to grant

- **Directory:** `~/agfarms/qec-neural-decoder/` (read access to the whole repo).
- Key files to read first: `PAPER.md` (the claims), `FINDINGS.md` (the full log + numbers),
  `results/*.json` (raw data behind every table), `src/latency.py` + `src/stats.py` +
  `src/hybrid_frontier.py` (the load-bearing methodology), `docs/ml-qec-decoders-landscape.md`
  and `docs/comparison-to-research.md` (the literature framing).

## Agent context (paste-ready)

> You are an adversarial reviewer and research collaborator for a machine-learned quantum
> error-correction decoder study (repository at `~/agfarms/qec-neural-decoder/`). The study
> benchmarks learned decoders (MLP, CNN, GRU, ConvGRU, Conv3d, GNN, transformer) against
> minimum-weight perfect matching on the repetition and rotated surface codes, using a
> FLOP-intrinsic latency methodology, validated on Google's real Sycamore syndromes. Your job
> is to make it correct and referee-proof. Read `PAPER.md` and `FINDINGS.md` for the claims and
> `results/*.json` for the raw numbers. For every headline claim, either confirm it from the
> code and data or state precisely why it fails. Prioritize methodological soundness (latency
> accounting, statistics, threshold estimation, train/test hygiene) over surface polish. Check
> our numbers against the primary literature and flag any overclaim. Propose concrete, ranked
> experiments that would most strengthen the work. Do not praise; report defects and fixes.

## The punch-list — what to actually check (ranked by leverage)

### 1. The latency methodology (the load-bearing claim — audit hardest)
- **Batched-vs-single-shot MWPM.** `src/latency.py::measure_compiled_latency_us` times MWPM as
  per-shot cost of a *batched* `decode_batch`. A real-time decoder processes one syndrome
  stream, not a batch. Is the per-shot batched throughput a fair stand-in for single-syndrome
  latency? If single-shot MWPM is materially slower, the hybrid's "escalate X% to MWPM" latency
  (`src/hybrid_frontier.py`) is understated. Quantify the gap and correct the accounting.
- **FLOP → time at 1 TFLOP/s.** Networks are often memory-bound, not compute-bound. Is a flat
  1 TFLOP/s defensible for these layer shapes, or should this be a roofline / arithmetic-
  intensity argument? Does the conclusion (small nets ~10 ns; transformer ~35 µs) survive a
  more careful model? Check the FLOP counts in each decoder's `flops()` against the actual
  layer arithmetic.
- Is drawing a single "1 µs budget" line fair given real cycle times vary by platform?

### 2. Statistics
- Headline numbers are single-seed. Re-run the key comparisons over ≥5 seeds and report
  mean ± std; do the CIs and the ConvGRU-hybrid / Conv3d-hybrid conclusions hold across seeds?
- Confirm the Wilson interval and paired-bootstrap (`src/stats.py`) are applied correctly and
  that "A beats B" claims (e.g. transformer > Conv3d at d=5) clear significance, not just a
  point gap.
- Multiple-comparison exposure: many decoders ranked on the same test set — is any "win" a
  multiple-testing artifact?

### 3. The threshold estimate
- `src/threshold.py` estimates `p_th` by minimizing LER spread across distances — crude.
  Redo it with proper **finite-size scaling collapse** (fit `LER = f((p - p_th) d^{1/ν})`,
  extract `p_th` and `ν` with uncertainties). Does the surface-code value stay ~0.67% with a
  real error bar? Compare to the literature circuit-level threshold for `rotated_memory_z`.

### 4. Claims vs primary literature (catch overclaims)
- AlphaQubit's actual latency at d=3 (we say ">10 µs/round") — verify against the paper.
- The rotated-surface-code circuit-level threshold band (we say 0.5–0.7%) — verify.
- PyMatching latency scaling with distance — is our measured curve consistent with published?
- The Chalmers-GNN "matches MWPM on real hardware" claim — cite precisely.

### 5. Higher-leverage experiments (the real gaps)
- **Decode the REAL Sycamore data with the structure-aware decoders** (Conv3d / transformer),
  not just the MLP (`src/hardware.py` currently trains only an MLP). The field's headline result
  is a learned decoder *beating* MWPM on real data by exploiting correlated noise — test whether
  our best decoder trained on real shots beats our MWPM there.
- **A fair transformer:** does more data / longer training / a recurrent core (true AlphaQubit
  shape) close the gap to MWPM at d=5, or does it plateau? Our current transformer beats the
  Conv3d but is far from MWPM.
- **d=7 under budget:** is any architecture both accurate and <1 µs at d=7, or is the honest
  conclusion "no learned decoder yet"? A windowed/streaming decoder (decode overlapping time
  windows) is the field's real-time trick — worth prototyping.

### 6. Code / math review
- Verify the FLOP counts, the parity-readout argument (why global pooling fails), the hybrid
  escalation logic, and that no test/train leakage exists in any experiment.

## Deliverable to ask Claude Science for

A single `REVIEW.md`: per-claim verdict (confirmed / overstated / wrong + why), the corrected
latency accounting, a ranked list of experiments with expected payoff, and any number that
should change in `PAPER.md`. Then, if useful, a follow-up PR implementing the top-1 fix.
