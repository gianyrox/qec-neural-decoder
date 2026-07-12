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
| **referee** | can a learned "will-it-err" net escalate smarter than confidence? | **yes, past ~20% budget** | 40% escalation: LER **0.0229 vs 0.0307**, error-recall **90% vs 84%** |
| **cascade** | does a cheap approximate middle tier (Union-Find) beat the 2-tier hybrid? | **yes, on compiled cost** | MWPM-accuracy at **1.12 µs vs 2.67 µs (2.4×)** |
| **residual** | can a learned correction beat MWPM on real hardware? | **no (honest)** | Δ≈0, not significant; the signal is in the correlation matrix, not raw bits |

Read together: **93% of a fast decoder's errors are recoverable by escalation (hard-syndromes),
a learned referee escalates smarter than confidence (referee), and a cheap approximate middle tier
makes escalation cheaper (cascade)** — a coherent "cost-aware routing" story with measured
gains. The residual MVP is the honest boundary: a *flat* learned decoder cannot beat MWPM on
real correlated noise, which is exactly why the routing angle (not a new standalone net) is the
productive one.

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
fast decoder's own confidence (AUC 0.856 vs 0.824). At low escalation budgets the two tie; past
~20% the referee wins, and at 40% it cuts hybrid LER from 0.0307 to **0.0229** (non-overlapping
CIs) and catches **90% of errors vs confidence's 84%**. A smarter escalation policy is a real
(if modest) improvement to the accuracy/latency frontier, and the oracle gap shows more is
available.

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

These are MVPs — small distance (d=5), small models, single-seed sweeps, CPU. Each `RESULTS.md`
lists its "go deeper" path. The highest-leverage next steps, in order:
1. **Structure-aware referee + residual** (Conv3d/GNN over the (x,y,t) lattice) — the referee's
   oracle gap and the residual's correlation-matrix signal both point at the same fix.
2. **Compiled Union-Find** — turns the cascade's compiled-cost win into a measured one.
3. **Multi-seed + latency-frontier** for the referee and cascade, to harden the claims.

Reproduce any MVP: `python innovations/<name>/<name>_mvp.py` (CPU, `.venv`).
