# Innovations — beyond replication

The main study (`../PAPER.md`) is an honest replication + benchmark: it reproduces the field's
known results and names the d≥7 wall. These four MVPs push past replication by attacking an
angle the large labs under-optimize — **not "build a better standalone decoder," but route
smarter and cheaper between a fast decoder and an exact one.** Each is a self-contained MVP with
honest statistics (Wilson CIs, paired bootstrap); each has a `RESULTS.md` and is built to go
deeper.

## The through-line

Two of our standalone attempts to beat MWPM failed for the same reason — the accuracy gap at
scale is not reachable by a bigger/other single net (the transformer loses at d=7, PAPER §4.8;
the residual can't beat MWPM on real hardware, below). So the leverage is in the **routing**
between a cheap fast decoder and the exact MWPM. Three MVPs map that routing problem and find
real headroom; the fourth is the honest counter-example.

| MVP | question | verdict | headline number |
|---|---|---|---|
| **hard-syndromes** | what does the fast decoder get wrong, and is it fixable? | **fixable** | **92.6%** of its errors are MWPM-decodable (only 7.4% intrinsic) |
| **referee** | can a learned "will-it-err" net escalate smarter than confidence? | **yes on budget axis; NO on honest latency** | budget: 0.0229 vs 0.0307; but charged its own compute it is *dominated* (see §2) |
| **cascade** | does a cheap approximate middle tier (Union-Find) beat the 2-tier hybrid? | **yes, on compiled cost** | MWPM-accuracy at **1.12 µs vs 2.67 µs (2.4×)** |
| **residual** | can a learned correction beat MWPM on real hardware? | **no (honest)** | Δ≈0, not significant; the signal is in the correlation matrix, not raw bits |

Read together: **93% of a fast decoder's errors are recoverable by escalation (hard-syndromes),
and a cheap approximate middle tier makes escalation cheaper (cascade).** The referee is the
honest twist — it escalates smarter than confidence on a budget axis, but under honest *latency*
accounting (charging the referee its own compute) it is *dominated* by plain confidence-gating.
The residual MVP is the other boundary: a *flat* learned decoder cannot beat MWPM on real
correlated noise. Together they say the routing angle has real headroom (cascade) but the
routing *policy* is cheap-confidence, not a heavy learned gate — and a new standalone net is not
the way. The methodology earned its keep by overturning our own MVP.

## The four MVPs

### 1. Hard-syndrome science (`hard-syndromes/`)
What makes a syndrome hard for the learned decoder is **defect load, not exotic geometry** —
wrong shots are heavier (syndrome weight 11.3 vs 7.9, Cohen's d=0.86) and more spread in
space-time. Hardness is predictable: weight alone gives AUC 0.74, the net's confidence 0.86.
**The key result:** of the fast decoder's errors, **92.6%** are fixable (MWPM gets them right)
[91.7, 93.5] and only 7.4% are intrinsic (MWPM also fails). The learned decoder's whole gap is a
fixable decoder gap, not ambiguity — which scientifically justifies the escalation approach.

### 2. Learned escalation referee (`referee/`)
A classifier trained to predict "the fast decoder will err" ranks its errors better than the
fast decoder's own confidence (AUC 0.856 vs 0.824) on an *escalation-budget* axis: past ~20%
budget it cuts hybrid LER from 0.0307 to 0.0229 (non-overlapping CIs), catching 90% of errors
vs 84%.

**Deeper (honest latency, strong fast decoder, 3 seeds — `../src/referee_frontier.py`): the win
does not survive.** With a strong Conv3d fast decoder the ranking edge collapses (AUC 0.859 conf
/ 0.854 flat / 0.864 struct — all within error bars), and once the referee is charged its own
compute (a structure-aware Conv3d referee costs 0.53 µs/shot), it is *dominated*: at a matched
1.33 µs, plain confidence reaches LER 0.023 vs the struct referee's 0.062 — the referee's compute
is better spent escalating more. The MVP win was an artifact of the budget axis + a weak fast
decoder; under honest latency, simple confidence-gating wins. An honest reversal, and a good
example of the methodology exposing an improvement that doesn't pay for itself.

### 3. Cost-optimal cascade (`cascade/`)
A 3-tier decoder **fast MLP → Union-Find → MWPM** (a real Delfosse–Nickerson UF was needed;
greedy pairing failed validation). The cheap approximate middle tier (near-linear UF, LER 0.0265 vs MWPM 0.0140 — ~1.9× worse
but 98% agreement) absorbs the medium-hard cases. **On the honest compiled-cost
frontier the 3-tier decisively beats the 2-tier hybrid — MWPM-level accuracy at 1.12 µs vs
2.67 µs (2.4×)**, dominant for any UF/MWPM cost ratio ≤ 0.82. Caveat reported straight: our UF
is pure Python (64.8 µs/shot), so it loses on *measured* wall-clock until compiled — an
implementation artifact, shown in both plot panels.

### 4. MWPM + learned residual on real hardware (`residual/`)
On real Google Sycamore d=3/d=5 syndromes (Zenodo 6804040), a small classifier trained to
correct MWPM's mistakes **does not beat MWPM** (Δ≈0 at d=5; a −0.0016 nudge at d=3, not
significant). Google's own correlated-matching (~13% rel.) and tensor-network (~29% rel.) *do*
beat MWPM there, so the gap is real — but the exploitable signal lives in the **detector-pair
correlation matrix** (`pij_*.dem`), not the raw syndrome bits a flat model sees. The honest
negative, with the mechanism and the fix (a structure-aware residual / GNN that consumes the
correlation prior).

## Status and how to go deeper

These are MVPs — small distance (d=5), small models, CPU. Each `RESULTS.md` lists its "go
deeper" path. Progress so far and next steps:
1. **Structure-aware referee on the honest latency frontier — DONE** (`../src/referee_frontier.py`,
   3 seeds): the structure-aware referee is *dominated* by cheap confidence-gating once charged
   its compute (see §2). Honest negative — the routing policy is cheap-confidence, not a heavy net.
2. **Structure-aware residual (GNN + pij prior) on real hardware — DONE** (`residual-gnn/`):
   still does not beat MWPM. Direct GNN 0.256 vs MWPM 0.150; as a residual it never fires
   (pij-reweighted MWPM nudges −0.0018, n.s. p≈0.94), while Google's correlated-matching (0.132)
   and tensor-network (0.109) win (p=1.0). Concrete negative — the compact GNN can't capture the
   correlated signal the engineered decoders do; needs AlphaQubit-scale.
3. **Compiled Union-Find, repetition + surface — DONE** (`cascade-compiled/`, `cascade-surface/`):
   on the repetition graph the cascade's win doesn't survive measurement (r≈1.1). On the surface
   code (correct 2D UF, validated) the premise is **confirmed and measured** — r = UF/MWPM falls
   1.25→1.03→0.94 at d=5/7/9, so UF is measured *faster* than MWPM at d≥9 (first UF latency win).
   But the cascade still doesn't win at d=7/9: r clears the 0.82 break-even only near d≈13–15, and
   the raw-syndrome MLP first tier is near-random on the 2D code. Needs larger d + a 2D-capable
   first tier (CNN/GNN).

Reproduce any MVP: `python innovations/<name>/<name>_mvp.py` (CPU, `.venv`).
