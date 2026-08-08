# Neural decoders for quantum error correction

Inside the trilemma.

**Can a machine-learned decoder be accurate *and* fast enough for real-time quantum error correction?** A QEC decoder has to turn each round of syndrome measurements into a correction inside the **~1 µs** the hardware takes to produce the next round, fall behind and the syndrome backlog grows without bound (Terhal's backlog problem). Minimum-weight perfect matching (MWPM) is the standard exact-graph-matching decoder: accurate, but its latency grows past the budget as the code scales. This project builds a ladder of learned decoders, measures them against MWPM with an **latency methodology**, and finds a decoder that is both accurate and inside the real-time budget.

*Python · Stim · PyMatching · PyTorch · scikit-learn. Repetition code and the rotated surface code. No hardware-deployment claims, see [limits](#limits). Development history and AI-assistance disclosure: [`AI_USE.md`](AI_USE.md).*

---

## The result

On the repetition code at distance 7 (`p=0.05`), a **confidence-gated ConvGRU-hybrid**, a small conv+recurrent net decodes every syndrome, and only the ones it is unsure about escalate to MWPM:

![The decoder trilemma: MWPM is accurate but over the 1µs budget; the ConvGRU-hybrid traces a frontier with a point inside the budget.](results/hybrid_frontier_repetition_convgru.png)

**Logical error 0.019 at 0.88 µs, inside the ~1 µs real-time budget**, approaching MWPM's 0.014 while MWPM itself needs 1.77 µs (over budget). The fast net handles ~79% of syndromes; only the hard ~21% pay MWPM's cost. **This specific number uses single-seed, phenomenological-noise, batched-MWPM-latency conditions and has not been re-run under the harder conditions (circuit-level noise, multiple seeds, single-shot MWPM latency) that overturned the similar surface-code claim below** ([FINDINGS §10 caveat](FINDINGS.md#10-the-new-headline)); treat it as unaudited rather than hardened.

| what | result |
|---|---|
| MWPM baseline (rep d=7) | LER 0.014 @ **1.77 µs** (over the 1 µs budget) |
| Best single learned decoder (ConvGRU) | LER 0.065 @ **0.50 µs** (under budget) |
| ConvGRU-hybrid (headline, repetition code), single-seed/phenomenological/batched-MWPM, not yet hardened | LER 0.019 @ 0.88 µs, under budget under those conditions, 1.7x better than a CNN-hybrid |
| Surface code (2D), Conv3d-hybrid, single-seed/phenomenological/batched-MWPM | LER 0.0063 @ 0.974 µs at d=5, inside budget under those conditions |
| **Same surface-code hybrid, hardened (circuit-level noise, 5 seeds, single-shot MWPM)** | **recovers MWPM accuracy (0.016 vs 0.014) but its operating point is 1.4-3× over budget; "inside the budget" at d≥5 does not hold** ([§18](FINDINGS.md#18-hardening-corrections-that-supersede-earlier-headline-claims)) |
| Real Sycamore hardware | our MWPM implementation matches PyMatching's decode output to the digit on Google's public d=3/d=5 Sycamore syndrome data (Zenodo 6804040): a reproduction against released data, run outside Google's live hardware-control system |
| Threshold (circuit-level noise) | surface `p_th ≈ 0.67%`, repetition `≈ 5.65%`, both textbook |
| Latency methodology | **FLOP-intrinsic** for nets, **measured compiled C++** for MWPM |

---

## The idea in three lines

1. A QEC **syndrome** is the pattern of parity-check measurements that fire when errors occur; a **decoder** infers the correction without measuring the data qubits. **MWPM** does this exactly by matching defects on a graph, accurate, but its runtime grows with code distance and crosses the real-time budget.
2. A **learned decoder** is a fixed set of matmuls: its intrinsic latency is ~tens of ns and *flat* in distance. The catch is accuracy-at-scale, a flat MLP can't match MWPM as the code grows.
3. Give the network the code's **structure**, spatial weight-sharing (a conv over the check grid) *and* temporal weight-sharing (a recurrent core over measurement rounds, the AlphaQubit shape), then run it as a **confidence-gated hybrid**: fast net on everything, MWPM only on the low-confidence tail. That buys a point that is accurate *and* real-time.

Full running log of every experiment, table, and failure: **[`FINDINGS.md`](FINDINGS.md)**. Field context (AlphaQubit, GNN decoders, the latency gap), cited: **[`docs/ml-qec-decoders-landscape.md`](docs/ml-qec-decoders-landscape.md)**.

---

## The trilemma

Real-time decoding trades off three things at once:

- **Accuracy**, logical error rate. MWPM is near-optimal; it improves with distance (the code working).
- **Latency**, time to decode one round. Must stay under the ~1 µs syndrome cadence, or the backlog explodes.
- **Bandwidth/scale**, the syndrome and the decode graph grow with distance (rep d=7 = 48 detectors; surface d=7 = 336).

MWPM sits in the accurate-but-slow corner; a small net sits in the fast-but-less-accurate corner. The **hybrid traces the curve between them**, and a strong-enough fast-path puts a usable point inside the budget.

---

## Quickstart

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt

python -m pytest tests/ -q       # core correctness tests (codes, MWPM, stats, decoders)
python -m src.benchmark          # MWPM vs learned decoders on ONE accuracy/latency chart
python -m src.breadth            # many model families (linear→trees→MLP) ranked, same data
python -m src.combine            # ensembling + the confidence-gated hybrid
python -m src.deep_bench         # MLP vs CNN vs GRU vs ConvGRU, FLOP-based latency, both codes
python -m src.hybrid_frontier    # THE HEADLINE: ConvGRU-hybrid frontier, ≤1µs point
python -m src.surface_deep       # exact (x,y,t) Conv3d-hybrid on the surface code
python -m src.threshold surface  # threshold plot (circuit-level noise): p_th ≈ 0.67%
python -m src.gnn_bench          # matching-graph GNN (the field's architecture)
python -m src.hardware <folder>  # decode REAL Google Sycamore syndromes (Zenodo 6804040)

# GPU (AMD ROCm): consumer RDNA3 needs the gfx override
HSA_OVERRIDE_GFX_VERSION=11.0.0 python -m src.gpu_conv   # full-size Conv3d at d=7/d=9
```

Every command writes JSON + a PNG to `results/`. Swap the code with one argument:

```python
from src.hybrid_frontier import run, make_plot
run(kind="repetition", fastpath="convgru")          # 1D repetition code (default)
run(kind="surface", distance=5, fastpath="convgru") # 2D rotated surface code
```

---

## What's inside

The decoder ladder, weakest to strongest structure prior (`src/`):

| module | decoder | structure prior |
|---|---|---|
| `mwpm.py` | MWPM (PyMatching) | exact, the baseline to beat |
| `lookup.py` | lookup table | pure memorization (memory explodes with distance) |
| `neural.py` | MLP + confidence-gated `HybridDecoder` | none (flat bit vector) |
| `features.py` | structured features | hand-coded space/time neighbor-XOR |
| `cnn.py` | 2D CNN | spatial weight-sharing over the grid |
| `recurrent.py` | GRU and **ConvGRU** | temporal, and spatial+temporal (AlphaQubit-lite) |
| `conv3d.py` | **Conv3d** | exact `(x,y,t)` surface-code lattice (not flattened) |
| `gnn.py` | **GNN** | message passing on the matching graph (positional enc + edge weights) |
| `hybrid_frontier.py` | **ConvGRU-hybrid** | the headline, fast net + rare MWPM escalation |
| `surface_deep.py` | **Conv3d-hybrid** | surface-code headline, matches MWPM under budget at d=5 |
| `threshold.py` | MWPM threshold | circuit-level noise, LER-vs-p crossing |
| `hardware.py` | real Sycamore | decode Google's public d=3/d=5 experiment syndromes |

Support: `code.py` (Stim circuits, repetition + surface, one dispatcher), `simulate.py` (syndrome sampling), `latency.py` (FLOP→time for nets, measured C++ for MWPM), `benchmark.py` / `breadth.py` / `combine.py` / `deep_bench.py` (comparisons).

**latency is the crux.** Neural latency is FLOP-intrinsic, a trained net's forward pass is a fixed set of matmuls, converted to time at a fixed throughput (what an FPGA/ASIC is bounded by). MWPM latency is measured on its compiled C++. Wall-clock sklearn timing is discarded, it is Python framework overhead rather than a real decoder cost. Without this, every neural-decoder comparison is apples-to-oranges.

---

## What the experiments show

- **Decoding is nonlinear.** Logistic regression and naive Bayes score no better than "always guess", only nonlinear models decode.
- **Structure is the lever.** MLP → CNN (space) → GRU (time) → ConvGRU (both). ConvGRU is the best learned decoder on *both* codes, because it combines the two weight-sharing priors the way the field's real decoders do.
- **A flat 2D-CNN loses on the surface code**, flattening the 2D lattice destroys adjacency and bloats the FC head past budget. The fix is a **Conv3d over the real `(x,y,t)` lattice**: cheap and exact, it matches MWPM as a hybrid fast-path at d=5 inside budget (0.0063 @ 0.974 µs).
- **Ensembling weak+strong models hurts.** The confidence-gated hybrid is the combination that works, and a *stronger fast-path* is what moves its accurate-and-real-time point toward MWPM.
- **d=7 surface is the frontier**, MWPM is unusable real-time (3.24 µs) and no cheap-enough fast-path yet keeps escalation low enough to recover its accuracy under budget. The frontier is named and out in the open.
- **A matching-graph GNN is the field's architecture**, it learns only after positional encodings + edge weights, and a small CPU reference does not beat the tuned Conv3d or close d=7. The real GNN decoders need scale and engineered kernels. Architecture right, toy implementation not enough.
- **Checked against real Sycamore hardware data.** Our MWPM implementation matches PyMatching's decode output to the digit on Google's public d=3/d=5 Sycamore syndrome data, and Google's correlated/tensor-network decoders beat plain matching there, confirming the real-noise advantage that motivates ML decoders. This is validation against released experimental data, run outside a live integration with Google's hardware-control stack.
- **A hardening pass (§18) supersedes the surface-code "inside the budget" headline above.** Under circuit-level noise, 5 seeds, and single-shot MWPM latency, the Conv3d-hybrid still recovers MWPM's accuracy but its operating point runs 1.4-3× over the 1 µs budget. The threshold estimate and the repetition-code hybrid result both survive the hardening pass; the surface-code "inside budget" claim does not.
- **d=7 is an architectural wall, confirmed on GPU**, scaling the Conv3d up on a real GPU (RX 7600, ROCm) makes it *worse and slower* (0.19 @ 17.7 µs vs the tiny 0.13 @ 0.4 µs). MWPM's latency grows to 5.3 µs (d=7) and 12.5 µs (d=9). Closing d≥7 under budget needs AlphaQubit-class architecture + FPGA hardware rather than more epochs.

Full tables and the reasoning in [`FINDINGS.md`](FINDINGS.md). How this sits against the published literature (AlphaQubit, GNN decoders, Riverlane, …): [`docs/comparison-to-research.md`](docs/comparison-to-research.md).

---

## limits

- **This is a study, one step short of a production decoder.** Simulated distances are small (d ≤ 7). The circuit-level noise model (`circuit_level=True`) is uniform depolarizing rather than a device-calibrated model, though the decoders are also run on **real** Sycamore syndromes (`src/hardware.py`), where MWPM matches Google's own decoder exactly.
- **The neural decoders do not beat MWPM on accuracy**, they trade a little accuracy for a large latency win, and only the *hybrid* recovers near-MWPM accuracy inside the budget.
- **The exact-lattice Conv3d wins at d=5 but not d=7**, at large distance MWPM's latency (3.24 µs) is so high that the hybrid can only afford a few percent escalation, which needs a fast-path that is both cheap and MWPM-accurate. That (a bigger net on a real accelerator, or a GNN on the matching graph) is the open next step.
- **Latency is a FLOP-based estimate at a fixed throughput** rather than a measured ASIC/FPGA implementation. It is a fair intrinsic-compute comparison and should not be read as a deployment number.
- Larger-distance sweeps want a GPU; the local ROCm build needs a py3.12 env (noted in FINDINGS).

---

## Reproducing

Everything is deterministic given the seeds. `results/*.json` holds the raw numbers behind every table; the PNGs are regenerated by the module that owns them. Run `python -m src.deep_bench` then `python -m src.hybrid_frontier` to reproduce the headline from scratch (a few minutes on CPU).
