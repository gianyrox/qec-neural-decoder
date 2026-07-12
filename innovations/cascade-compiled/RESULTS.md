# Compiled Union-Find middle tier — measured wall-clock cascade frontier

**Goal.** The cascade MVP (`innovations/cascade/`) showed a 3-tier decoder
(fast MLP -> Union-Find -> MWPM) beats the 2-tier hybrid (fast MLP -> MWPM) by ~2.4x on
a **modeled** compiled-cost frontier, but loses on **measured** wall-clock because its UF
was pure Python (~65 us/shot vs compiled MWPM's ~2.6 us). This work compiles the UF with
numba and re-measures the frontier so the 2-tier-vs-3-tier verdict is on real wall-clock,
not a projection.

**Code:** repetition code, d=7, 7 rounds, p=0.05, 48 detectors, mean ~10 defects/shot.
20,000 test shots (stim seed=2, identical to the MVP). CPU only, `OMP/OPENBLAS/MKL=4`.

---

## 1. The compiled UF decodes the same as the Python UF

`uf_numba.NumbaUnionFindDecoder` is a faithful port of
`innovations/cascade/uf_decoder.py::UnionFindDecoder` — same Delfosse–Nickerson cluster
growth (integer half-edge counters) + peeling, expressed over flat numpy arrays and
JIT-compiled. Validated on the 20k test shots against the Python UF:

| check | value |
|---|---|
| **erasure agreement** (final full-edge set, = the `difficulty` signal) | **100.000 %** (20000/20000) |
| **decision agreement** (predicted logical observable) | **99.195 %** (19839/20000) |
| compiled-UF LER (95% Wilson CI) | **0.0267** [0.0246, 0.0290] |
| Python-UF LER | 0.0265 [0.0243, 0.0288] |
| MWPM LER (reference) | 0.0140 [0.0124, 0.0157] |

The erasure — the algorithmically meaningful output of cluster growth — is **bit-for-bit
identical on every shot**. The 161 decision differences (0.8%) are **all** boundary-gauge
freedom: on every one, the erasure cluster reaches the repetition code's single collapsed
boundary node through **≥2 edges**, so more than one correction satisfies the syndrome and
the two decoders pick different-but-equally-valid ones. (Verified: 161/161 mismatches have
boundary-degree ≥2; 0 mismatches on cluster shapes with a unique correction.) The Python
UF resolves the tie via its spanning-tree/`set`-iteration order — a CPython implementation
detail with no algorithmic content; the compiled UF resolves it deterministically. The two
LERs are statistically indistinguishable (534 vs 529 errors in 20k; CIs fully overlap), so
the port introduces no accuracy change — it only makes a different arbitrary choice on the
handful of shots where the UF answer was never unique.

**So: identical decisions wherever the UF correction is well-defined (100%); the residual
0.8% is gauge freedom, not a bug.** Best achievable exact-match against the Python version
without reproducing CPython `set` ordering is 99.2% (searched 6 deterministic
neighbor/root orderings; all land at 99.2% or below — the tie is genuinely arbitrary).

---

## 2. Measured latency: the Python penalty is gone, but so is the win

Per-shot latency, warm interleaved batches (medians; both decoders move with machine load,
so the **ratio r = UF/MWPM** is the load-robust number):

| decoder | per-shot latency | notes |
|---|---|---|
| fast MLP | 0.029 us | intrinsic FLOPs @ 1 TFLOP/s (unchanged) |
| **UF — Python** (MVP) | **64.8 us** (prior machine) / 73.7 us (here) | pure-Python dict/set churn |
| **UF — numba compiled** | **~2.0–3.5 us** | **~20x faster than Python UF** |
| MWPM — PyMatching C++ | ~2.0–3.1 us | |
| **r = UF_compiled / MWPM** | **≈ 1.0 – 1.15** (median ~1.1) | across runs; quiet box ≈1.0, loaded ≈1.15 |

Compiling the UF closes the **~20x** Python gap. But the compiled UF lands at
**r ≈ 1.0–1.15 — essentially at parity with (slightly slower than) compiled MWPM.** On the
d=7 repetition matching graph (48 nodes, 98 edges) pymatching's Blossom is already
near-linear and extremely fast, so a faithful round-based UF has nothing to undercut.

This is the crux: the MVP's modeled frontier assumed a compiled UF would live at
**r = 0.1–0.3**. The **actual measured** compiled UF is **r ≈ 1.1** — an order of magnitude
more expensive, relative to MWPM, than the model supposed.

---

## 3. Frontier on MEASURED wall-clock (the headline)

Cheapest per-shot latency to reach each target LER, real wall-clock, compiled UF as the
middle tier (`mid_cost` = its measured cost, `r=1.15` on this run):

| target LER | 2-tier (fast->MWPM) | 3-tier (measured compiled UF) | 3-tier / 2-tier |
|---|---|---|---|
| 0.0140 (≈MWPM) | **3.10 us** | 4.71 us | 1.52x **slower** |
| 0.0170 | **3.10 us** | 3.96 us | 1.28x slower |
| 0.0240 | **1.13 us** | 1.84 us | 1.63x slower |
| 0.0267 (≈UF floor) | **1.13 us** | 1.53 us | 1.36x slower |
| 0.0300 | **0.92 us** | 1.26 us | 1.37x slower |
| 0.0400 | **0.70 us** | 1.03 us | 1.47x slower |
| 0.0500 | **0.57 us** | 0.72 us | 1.26x slower |

**Operating point at MWPM accuracy (LER ≈ 0.014):** 2-tier reaches it at **3.10 us/shot**;
the 3-tier needs **4.71 us/shot** — **52% slower**. The 3-tier dominates **0%** of the
2-tier Pareto frontier at the measured r=1.15.

The break-even (largest r where the 3-tier still dominates ≥ half the 2-tier frontier) is
confirmed at **r ≤ 0.82**, exactly as the MVP predicted. The measured compiled UF (r≈1.1)
sits on the wrong side of it. See `frontier_compiled.png`: the red measured-3-tier curve is
worse than the black 2-tier everywhere, while the dashed modeled r=0.10 / r=0.30 curves
(where the 2–6x win lives) are nowhere near where the real compiled UF actually lands.

---

## 4. Honest verdict

**On measured wall-clock, for the d=7 repetition code, the cascade's 2.4x win is NOT real
once the UF is actually compiled — the 3-tier loses to the 2-tier at every operating point
(1.3–1.6x slower).** Compiling the UF did exactly what it should (killed the 20x Python
penalty, ~20x speedup, decisions unchanged), and it revealed that the middle tier's premise
does not hold here: a faithful compiled UF costs **about the same as** compiled MWPM
(r≈1.1), not the r=0.1–0.3 the modeled frontier assumed. On a 48-node graph, pymatching's
Blossom is too fast to be worth offloading to a UF of comparable per-shot cost — the extra
tier just adds work.

The MVP's algorithmic statement stands: **if** a UF middle tier costs ≤ 0.82x MWPM, the
3-tier wins, and by a wide margin. That regime is real — it is just **not** the regime a
straightforward compiled UF occupies on this tiny repetition graph. The win depends on a
cheap middle tier, and on d=7 rep there isn't one to be had.

**Where the win should reappear (go deeper).** The middle tier pays off precisely where
MWPM's cost **grows** and the UF's near-linear scaling opens a gap:

- **Surface code (rotated, d=5,7,9), the real target.** MWPM on the 2D+time graph is
  super-linear and its per-shot cost climbs steeply with distance; UF stays near-linear.
  There, r should fall below 0.82 as d grows, and the 3-tier frontier should overtake the
  2-tier — this is the experiment that would turn the modeled win into a measured one.
  (Reuse `src.code.build_surface_code`; the UF port needs the 2D+time matching graph, which
  the array kernel here already supports since it is graph-agnostic — only the boundary
  handling and the peeling gauge choice need a surface-code review.)
- **Higher-distance repetition (d=11,15,…).** Cheaper probe of the same scaling trend on
  the graph the current kernel already handles unchanged.
- **A tighter UF kernel.** The kernel here is a faithful, array-based DN with synchronous
  round growth; a frontier/worklist UF (no full-round sweeps) or a Rust/C port could shave
  r further, but on a 48-node graph the ceiling is low — the honest lever is graph size.

---

## Files

- `uf_numba.py` — `NumbaUnionFindDecoder`: numba-compiled DN Union-Find, array kernels,
  same public API as the Python `UnionFindDecoder` (`decode_batch`, `decode_shot`,
  `decode_timed`, plus `warmup()` for the one-time JIT cost).
- `frontier_compiled.py` — validates compiled-vs-Python agreement + LER, measures latency
  (interleaved medians), re-runs the (t1,t2) cascade sweep with the measured compiled-UF
  cost, computes dominance + break-even, writes the JSON + plot.
- `results_compiled.json` — all frontier points, validation, latency, dominance numbers.
- `frontier_compiled.png` — measured-wall-clock frontier: 2-tier vs measured 3-tier, with
  the modeled r=0.10 / r=0.30 curves for contrast.

**Reproduce:**
```bash
cd ~/agfarms/qec-neural-decoder && . .venv/bin/activate
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python innovations/cascade-compiled/frontier_compiled.py
```
(numba is a new dependency: `pip install numba`; it pins numpy < 2.5, so it downgraded the
env's numpy 2.5.1 -> 2.4.6 — the rest of the pipeline runs unchanged.)

*Note: absolute latencies drift with machine load; the compiled-UF/MWPM ratio r≈1.0–1.15
is the load-robust quantity and is what the verdict rests on. Every run reproduces
r > 0.82, hence 3-tier loses on measured wall-clock for d=7 repetition.*
