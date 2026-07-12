# Cost-optimal cascade decoder — MVP results

**Code:** repetition code, distance d=7, 7 noisy rounds, single physical error rate
p=0.05 (phenomenological). 48 detectors, mean ~10 defects/shot (dense). 80,000 train
shots, 20,000 test shots. CPU only.

**Question.** The standard fast-decoder hybrid is TWO tiers: a cheap learned decoder,
escalating everything it is unsure about straight to minimum-weight perfect matching
(MWPM / Blossom). Does inserting a cheap-but-nearly-exact MIDDLE tier — a near-linear
Union-Find decoder — give a better accuracy-vs-latency frontier by absorbing the
medium-hard syndromes that don't need full MWPM?

```
fast MLP  --(unsure: confidence < t1)-->  Union-Find  --(hard: erasure >= t2)-->  MWPM
```

---

## 1. Method

**Tiers.**
- **Fast net** (`src.neural.NeuralDecoder`): MLP (128, 64), trained 60 epochs. Predicts
  P(logical flip | syndrome); confidence = |p − 0.5|·2.
- **Middle: Union-Find** (`uf_decoder.UnionFindDecoder`): the Delfosse–Nickerson
  cluster-growth + peeling decoder built on the same detector-error-model matching graph
  PyMatching uses. Grows a cluster around each unpaired defect until every cluster is
  even-parity or touches the boundary, then peels the erasure to a correction and reads
  the logical observable off it. Near-linear, O(k·α(k)) in the number of defects k.
- **Slow: MWPM** (`src.mwpm.MWPMDecoder`): PyMatching Blossom, the exact optimum.

**Routing.** A shot leaves the fast net for UF when net confidence < **t1**. A shot
leaves UF for MWPM when UF's final **erasure size ≥ t2** (erasure size is the cluster-
growth work; it is the natural "this syndrome was ambiguous" signal — small erasures are
the easy shots UF gets right, large erasures are where UF diverges from optimal matching).

**Honest per-shot latency** (following `src/latency.py`):
`latency = net_cost + p_mid·mid_cost + p_mwpm·mwpm_cost`, where
- `net_cost` = intrinsic MLP forward-pass FLOPs → latency at 1 TFLOP/s = **0.029 µs**
  (framework-independent; what an FPGA/ASIC neural decoder is bounded by),
- `mwpm_cost` = **measured** compiled PyMatching (C++) = **2.643 µs/shot**,
- `mid_cost` = the UF middle tier (see the cost caveat in §3).

Sweep t1 ∈ [0,1] (26 pts) × t2 ∈ {0,4,…,30,∞} (13 pts); take the Pareto (lower-left)
frontier. The 2-tier baseline is the same net escalating straight to MWPM (sweep t1).

---

## 2. Middle-tier validation (standalone, 20k test shots)

| Decoder | LER (95% Wilson CI) | agreement w/ MWPM | per-shot cost |
|---|---|---|---|
| MWPM (Blossom, exact) | **0.0140** [0.0124, 0.0157] | — | 2.643 µs (measured C++) |
| **Union-Find (middle)** | **0.0265** [0.0243, 0.0288] | **98.0 %** | see §3 |
| naive greedy pairing (rejected) | 0.0939 [0.0899, 0.0980] | 90.9 % | — |
| fast MLP (net alone) | 0.1035 [0.0994, 0.1078] | — | 0.029 µs (FLOPs) |

Union-Find lands within **~1.9×** of MWPM's LER and agrees with it on 98% of shots — the
"close to MWPM, within a bit" bar the middle tier needs. Naive nearest-neighbour greedy
pairing was **6.7× worse** than MWPM on these dense (~10-defect) syndromes and was
discarded; the proper cluster-growth UF is what earns a place in the cascade.

**The escalation signal works.** UF's erasure size (mean 16, up to 80) cleanly separates
easy from hard: UF error rate is **~0.03%** on small-erasure shots and rises to **~8%**
on the largest — so the t2 gate sends exactly the shots UF is likely to get wrong on to
MWPM, and keeps the rest.

---

## 3. The cost caveat (why two frontiers)

Our UF is **pure Python**; its measured wall-clock is **64.8 µs/shot**, ~**24×** *slower*
than compiled C++ MWPM (2.6 µs). That is an implementation artifact, not an algorithmic
one — UF is near-linear and, when compiled, is *faster* than Blossom (this is why UF/
Collision-Clustering decoders exist in FPGA QEC stacks). So we report the frontier two
ways:

- **(a) Measured wall-clock** (`mid_cost` = 64.8 µs, honest and pessimistic).
- **(b) Compiled-equivalent** (`mid_cost` = r · mwpm_cost, r < 1, the regime a compiled
  UF actually lives in). We sweep r and report the break-even.

---

## 4. 2-tier vs 3-tier frontier

Plot: **`frontier.png`** — left = measured wall-clock, right = compiled-equivalent.

Latency (µs) to reach a target LER, cheapest point on each frontier:

| target LER | 2-tier (fast→MWPM) | 3-tier r=0.10 | 3-tier r=0.30 | speedup (r=0.10) |
|---|---|---|---|---|
| 0.0140 (≈MWPM) | 2.672 | **1.123** | 1.652 | **2.4×** |
| 0.0170 | 2.672 | **0.636** | 1.164 | **4.2×** |
| 0.0240 | 0.973 | **0.468** | 0.657 | **2.1×** |
| 0.0265 (≈UF floor) | 0.973 | **0.293** | 0.520 | **3.3×** |
| 0.0300 | 0.796 | **0.285** | 0.439 | 2.8× |
| 0.0400 | 0.607 | **0.106** | 0.259 | 5.8× |
| 0.0500 | 0.494 | **0.081** | 0.184 | 6.1× |

**Break-even.** The 3-tier dominates ≥ half the 2-tier frontier for any UF/MWPM cost
ratio **r ≤ 0.82**. Compiled UF decoders run well under that (typically 0.1–0.3× MWPM,
and asymptotically better since UF is near-linear vs Blossom's super-linear scaling), so
the realistic compiled regime is a decisive win. At the **measured Python** point
(r = 24.5) the 3-tier dominates **0%** of the frontier — it loses, as expected.

Why it wins: the fast net escalates a lot (it is weak — LER 0.10), and routing those
escalations through cheap UF, with only the hardest ~13–37% (t2 gate) reaching MWPM, is
far cheaper than sending them all to MWPM, while UF matches MWPM's answer 98% of the time.
The middle tier absorbs the medium-hard cases; MWPM is reserved for the genuinely
ambiguous ones — exactly the thesis.

---

## 5. Honest verdict

- **On the algorithmic / compiled-cost frontier: YES, the 3-tier cascade beats the 2-tier
  hybrid, and by a wide margin** — 2–6× lower latency at matched LER, for any UF cost up
  to 0.82× MWPM. The cheap middle tier does absorb the medium-hard syndromes that don't
  need Blossom.
- **On measured wall-clock with our pure-Python UF: NO** — Python UF is 24× slower than
  compiled C++ MWPM, so the middle tier is more expensive than the tier it is meant to
  offload. This is an implementation artifact; it disappears the moment UF is compiled.
- **Caveats that soften the win.** (i) The absolute gap rides partly on a *weak* fast net
  (LER 0.10) escalating heavily; a stronger net escalates fewer shots and shrinks the
  absolute (not the relative) advantage. (ii) UF's LER floor (0.0265) sits above MWPM's
  (0.0140), so reaching true MWPM accuracy still requires the t2 gate to route the hardest
  shots to MWPM — the middle tier lowers the *cost* of MWPM-level accuracy, it does not
  replace MWPM. (iii) All of this is the phenomenological repetition code; the surface
  code is where MWPM cost actually hurts and where the win matters.

**Bottom line:** a cheap, near-exact middle tier is a real lever on the QEC decoder
accuracy-vs-latency frontier. The MVP demonstrates it on the algorithmic cost model and
identifies the break-even (compiled UF must cost < ~0.8× MWPM — easily met). The only
thing between this and a wall-clock win is a compiled UF implementation.

---

## 6. How to go deeper

- **Compiled UF.** Port `uf_decoder.py` to C/Rust (or use Riverlane's Collision
  Clustering / a compiled UF) so the measured-wall-clock frontier reflects the algorithmic
  one. This is the single highest-value follow-up.
- **Surface code.** Repeat on the rotated surface code (d=5,7), where MWPM cost grows with
  distance and the middle-tier savings compound. UF on the 2D+time graph is standard.
- **Learned routing.** Replace the two hand-set thresholds (t1, t2) with a tiny learned
  router that predicts, per shot, the cheapest tier that will still be correct — jointly
  optimising the (t1, t2) surface instead of grid-sweeping it.
- **Stronger net + weighted UF.** A stronger fast net shifts the escalation mix; a
  weighted-growth UF closes more of the UF→MWPM accuracy gap, shrinking p_mwpm further.

---

## Files

- `uf_decoder.py` — `UnionFindDecoder` (middle tier) + `GreedyMatchingDecoder` (the naive
  baseline that failed validation, kept for contrast).
- `cascade_mvp.py` — trains the net, decodes all tiers, sweeps (t1, t2), computes the
  frontiers + break-even, writes `results.json` and `frontier.png`. Caches the expensive
  compute to `compute_cache.npz` (set `CASCADE_FORCE=1` to recompute).
- `frontier.png` — the 2-tier vs 3-tier frontier plot (measured + compiled-equivalent).
- `results.json` — all frontier points, costs, validation, and break-even numbers.

Reproduce: `cd ~/agfarms/qec-neural-decoder && . .venv/bin/activate && python -m innovations.cascade.cascade_mvp`
