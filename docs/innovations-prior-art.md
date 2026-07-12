# Prior-art audit for the four decoder "innovations"

Adversarially honest literature placement for the four ideas we want to present in the paper,
in the context of surface-/repetition-code decoding benchmarked against MWPM (PyMatching).

**Bottom line up front.** None of the four raw *ideas* is new to the field. Confidence-gated
escalation to MWPM, hierarchical/cascade decoding, decoder failure analysis, and learned
exploitation of correlated noise are all published, some of them many times. Our defensible
contribution is the **unified honest-accuracy/latency framing** applied consistently across all
four, plus a small number of **specific quantifications** (the learned failure-predictor as a
gate, and the fixable-vs-intrinsic split of a learned decoder's errors) that we have not found
stated in exactly our form. We should claim the framing and the numbers, not the primitives.

The base paper being positioned is our own: **arXiv:2607.05814**, "Latency-Constrained
Hardware-Aware QEC Co-Design with Adaptive Confidence-Gated Neural Decoding for the Rotated
Surface Code." It already ships the confidence-gated architecture using the fast decoder's *own*
confidence. The four items below are the extensions/reframings we want to add on top of it.

---

## 1. Learned escalation / confidence-gated hybrid with a *learned referee*

**The claim.** A fast neural decoder handles most syndromes; low-confidence ones escalate to an
exact decoder (MWPM). We add a *learned referee* — a separate classifier trained to predict
"will the fast decoder make a logical error on this syndrome" — and show it gates better than the
fast decoder's own softmax confidence.

**(a) Closest prior work.**
- **Dentelski et al. (2026), "Neural network decoder confidence as a learned proxy for the
  logical gap," arXiv:2606.08758.** This is the closest and most dangerous prior art. They take a
  GNN decoder's own logit as a confidence signal and show that post-selecting on that learned
  logit gives a *lower* logical error rate than post-selecting on the MWPM complementary gap. It
  establishes "a learned confidence signal beats the analytic gap" — the exact intuition behind a
  learned referee. It uses the decoder's own logit (not a separate model) and applies it to
  post-selection/abort, not escalation to a second decoder.
- **Overwater, Babaie, Sebastiano (2022), "Neural-Network Decoders for QEC Using Surface Codes:
  A Space Exploration of the Hardware Cost-Performance Trade-Offs," IEEE Trans. Quantum Eng.
  (arXiv:2202.05741).** Hardware cost/latency exploration of NN decoders; cited by our base paper
  as the escalation/cost precedent.
- **Toshio et al. (2025), "Decoder Switching: Breaking the Speed-Accuracy Tradeoff in Real-Time
  QEC," arXiv:2510.25222.** Dynamically switches between a fast and a slow/accurate decoder based
  on problem difficulty. Same control pattern (cheap decoder for the bulk, expensive one for the
  hard tail) with a heuristic trigger rather than a learned failure-predictor.
- **Meinerz, Park, Trebst (2022), "Scalable Neural Decoder for Topological Surface Codes," PRL
  128, 080505 (arXiv:2101.07285).** Local NN stage + separate global stage — the canonical
  "fast local, escalate the rest" two-stage template.
- Selective prediction / learning-to-reject from ML generally (Chow's rule; Geifman & El-Yaniv,
  "Selective Classification for Deep Neural Networks," NeurIPS 2017) — a *second model predicting
  the first model's failure* is a standard meta-cognition pattern outside QEC.

**(b) What is already established.**
- Confidence-gated escalation to MWPM as an architecture: established (our own 2607.05814,
  Overwater, Meinerz, Decoder Switching).
- Using a *learned* confidence signal, and showing it beats the analytic MWPM gap: established by
  Dentelski (2606.08758) — but with the decoder's own logit, for post-selection.
- The soft-output / complementary-gap machinery for identifying low-confidence syndromes:
  established (Meany/Gidney soft output; "Efficient soft-output decoders for the surface code,"
  arXiv:2405.07433).

**(c) Honest delta.** The one thing we do that we could *not* find stated exactly: use a
**separately trained failure-predictor** — a classifier whose target is "does the fast decoder
commit a logical error here," distinct from the decoder's own softmax — as the **escalation gate**
(not just post-selection). Dentelski shows a learned signal beats the gap but uses the decoder's
own logit for abort; we decouple the referee from the decoder and wire it to escalation. This is a
real but *small* delta: it is selective-classification applied to the escalation decision, and the
"learned signal > analytic gap" result is already Dentelski's. We must not present the gated-hybrid
architecture itself as new.

**(d) Verdict:** *Incremental on Dentelski (arXiv:2606.08758) + selective-classification.* The
gated-escalation architecture is established prior art; the decoupled learned referee-as-gate is a
modest, defensible increment — and only if we show it beats both the softmax confidence *and* the
MWPM gap on our data.

---

## 2. Cost-optimal cascade with a cheap "exact" middle tier (neural → Union-Find → MWPM)

**The claim.** Three-tier cascade — fast neural decoder → Union-Find (near-linear) → MWPM —
escalating only the hardest syndromes to MWPM, chosen for a favorable cost/accuracy operating
point.

**(a) Closest prior work.**
- **Delfosse (2020), "Hierarchical decoding to reduce hardware requirements for quantum
  computing," arXiv:2001.11427.** The "lazy decoder" cheap first pass + sophisticated decoder for
  the residue. The founding hierarchical/pre-decoder paper; explicitly a cheap-then-expensive
  cascade.
- **Chamberland et al. (2023), "Techniques for combining fast local decoders with global decoders
  under circuit-level noise," Quantum Sci. Technol. 8, 045011.** Local fast decoder + global
  decoder under circuit noise — the local+global cascade done carefully.
- **Chamberland et al. (2026), "Fast and accurate AI-based pre-decoders for surface codes,"
  arXiv:2604.12841.** Neural pre-decoder → PyMatching, backend-agnostic; two-stage
  neural→MWPM. Also includes a noise-learning stage that infers matching weights from syndrome
  statistics.
- **Smith et al. (2022), "A local pre-decoder to reduce the bandwidth and latency of QEC,"
  arXiv:2208.04660.** Greedy local pre-decoder filtering syndromes before a matching decoder.
- **Meinerz, Park, Trebst (2022), PRL 128, 080505.** NN-local + **Union-Find-global** — already a
  neural→UF two-tier cascade.
- **Vittal, Qureshi et al. (2024), "Promatch: Adaptive Predecoding," ASPLOS (arXiv:2404.03136);
  Ravi et al., "Better Than Worst-Case Decoding" / Clique predecoder; Riverlane's Collision
  Clustering.** The adaptive-predecoding family.
- **Delfosse & Nickerson (2021), Union-Find decoder, Quantum 5, 595.** The UF primitive itself.

**(b) What is already established.**
- Cheap-fast → expensive-exact cascades: established since Delfosse 2020.
- Neural first stage feeding a matching/UF global stage: established (Meinerz uses UF-global;
  Chamberland uses MWPM-global).
- Adaptive/selective escalation of only the hard fraction: established (Promatch, Decoder
  Switching, lazy decoder).

**(c) Honest delta.** Very little. The specific three-tier *ordering* neural→UF→MWPM is a natural
combination of published stages (neural→UF and neural→MWPM both exist) and is at most an
engineering choice, not a new mechanism. **A correctness caveat we must fix in our own framing:**
Union-Find is **not an exact/optimal middle tier** — UF is an approximate decoder with a threshold
close to but below MWPM, and MWPM itself is not optimal (maximum-likelihood/tensor-network is). So
"cheap *exact* middle tier" is a mischaracterization; the honest description is "cheap
*near-linear approximate* middle tier below a more accurate matching tier." The only thing we can
legitimately claim is the **cost-optimal operating-point analysis** — where to place the two
thresholds given a latency/accuracy budget — under our consistent honest-latency methodology.

**(d) Verdict:** *Established prior art (Delfosse 2020, Chamberland 2023/2026, Meinerz 2022,
Promatch).* Our contribution is at most the honest cost/latency operating-point quantification of
the specific three-tier stack — not the cascade idea, and not an "exact" middle tier.

---

## 3. Hard-syndrome characterization: fixable vs intrinsic

**The claim.** Quantify *which* syndromes a learned decoder fails on, and split those failures
into "fixable" (an optimal/MWPM decoder gets them right — so the learned decoder is leaving
accuracy on the table) vs "intrinsic" (undecodable even by the optimal decoder).

**(a) Closest prior work.**
- **Bravyi, Suchara, Vargo (2014), "Efficient algorithms for maximum likelihood decoding in the
  surface code," PRA 90, 032326 (arXiv:1405.4883); Chubb (2021), "General tensor network decoding
  of 2D Pauli codes," arXiv:2101.04125.** Define the optimal (maximum-likelihood) baseline that
  makes "intrinsic" well-posed: an error is intrinsically undecodable when the ML decoder itself
  fails (wrong logical class is the more probable one, i.e. degeneracy/weight beyond the code's
  reach).
- **Bravyi et al. (2016/2017), "Optimal Circuit-Level Decoding for Surface Codes,"
  arXiv:1609.06373.** Establishes the optimal circuit-level threshold — the reference for "how much
  headroom exists over MWPM."
- **Complementary/logical gap literature** (Google's gap; "Efficient soft-output decoders for the
  surface code," arXiv:2405.07433; adaptive-window complementary gap, arXiv:2605.14637). Identifies
  hard/low-confidence syndromes and is the standard difficulty metric.
- **"Efficient near-optimal decoding of the surface code through ensembling" (Harmony),
  arXiv:2401.12434.** Quantifies the fixable headroom between matching and near-optimal decoding —
  precisely the "fixable" bucket, though for matching, not for a neural decoder.
- General surface-code decoder-failure analysis: the failure mechanism (correction chain closing a
  logical operator), degeneracy, and "syndromes a decoder should/shouldn't be able to decode" are
  textbook (Riverlane Deltakit; review arXiv:2307.14989).

**(b) What is already established.**
- The optimal (ML/TN) baseline and the fact that MWPM/UF are sub-optimal: established.
- "Gap to optimal" as the measure of recoverable accuracy: established (Harmony, optimal-decoding
  papers).
- The complementary gap as a per-syndrome difficulty/confidence score: established.
- The logical-failure mechanism itself: textbook.

**(c) Honest delta.** The fixable-vs-intrinsic *decomposition* is essentially "error set of the
learned decoder = (errors the optimal decoder also fails on) ∪ (errors only the learned decoder
fails on)," which is just gap-to-optimal bookkeeping — conceptually standard. What we have not
found stated in exactly this form is the **decomposition applied as a diagnostic to a *learned*
decoder, with the split quantified** (what fraction of a neural decoder's logical errors are
fixable headroom vs intrinsic floor, per distance and physical error rate). That specific
quantification and its use to bound "how much a better decoder or an escalation tier could buy"
is a genuine, if modest, reporting contribution. We should present it as a *measurement*, using
MWPM (and, where feasible, a TN/ML reference at small d) as the "optimal-ish" oracle — and be
explicit that MWPM is only a proxy for optimal, so our "intrinsic" is really "intrinsic relative
to MWPM" unless we run a true ML decoder.

**(d) Verdict:** *Incremental — the fixable/intrinsic split is standard gap-to-optimal analysis
(Bravyi-Suchara-Vargo, Harmony); our contribution is the honest per-regime quantification for a
learned decoder.* Do not call it a new analysis framework.

---

## 4. Neural post-decoder / learned residual on top of MWPM for correlated hardware noise

**The claim.** A learned residual/post-correction on top of MWPM that captures correlated hardware
noise MWPM ignores.

**(a) Closest prior work.**
- **Fowler (2013), "Optimal complexity correction of correlated errors in the surface code,"
  arXiv:1310.0863.** Correlated matching — the original way to fold X/Z correlations into MWPM.
- **Higgott, Bohdanowicz, Kubica, Flammia, Campbell (2023), "Improved decoding of circuit noise
  and fragile boundaries of tailored surface codes," PRX 13, 031007 (arXiv:2203.04948).**
  Belief-matching (BP reweighting + MWPM) — the established high-accuracy way to exploit
  correlated noise on top of matching. Used in Google's 2023 below-threshold experiment.
- **Google Quantum AI (2023), "Suppressing quantum errors by scaling a surface code logical
  qubit," Nature 614, 676 (arXiv:2207.06431).** Ships correlated matching, belief-matching, and a
  tensor-network decoder on real Sycamore data — the reference for correlated-noise exploitation.
- **Bausch et al. (2024), "Learning high-accuracy error decoding for quantum processors"
  (AlphaQubit), Nature 634, 834.** A neural decoder that *learns* correlated/leakage noise
  end-to-end and beats MWPM and correlated matching on the same Sycamore data. This is the
  strongest "learned exploitation of correlated noise" prior art.
- **Chamberland et al. (2026), arXiv:2604.12841; Spitz et al., learning matching weights; Google
  p_ij correlation matrix.** Learn the matching-graph edge weights / correlation structure from
  syndrome statistics — a *learned reweighting* of MWPM, which is the mainstream way a network
  augments matching.

**(b) What is already established.**
- Exploiting correlated noise via correlated matching / belief-matching / TN: established and
  strong (Fowler, Higgott, Bravyi-Suchara-Vargo, Google 2023).
- Learning correlated noise with a neural network, including beating MWPM: established (AlphaQubit;
  many GNN decoders, e.g. Lange/Granath arXiv:2307.01241).
- Learning the reweighting of the matching graph from data: established (Chamberland 2026,
  Google p_ij, Spitz).

**(c) Honest delta.** The exact composition "MWPM first, then a learned network that corrects
MWPM's *residual*" (post- rather than pre-decoding) is less common than pre-decoders and
reweighting, but it is a small variant of well-trodden ideas, and the earlier residual-GNN +
matching work already covers the neighborhood. There is little conceptual room here. The only
honest contribution is a **benchmark/quantification**: on the identical real Sycamore dataset,
show how much a learned post-correction recovers over plain MWPM, and place it on the same
accuracy/latency chart as belief-matching and AlphaQubit — with the candid finding (consistent
with our repo) that we *match* MWPM rather than beat it, while AlphaQubit/belief-matching do beat
it.

**(d) Verdict:** *Established prior art (Fowler 2013; Higgott 2023; AlphaQubit 2024; learned
reweighting).* Our contribution is only the honest benchmark/quantification on shared real
hardware data, not a new decoding mechanism.

---

## How to frame these in the paper without overclaiming

State plainly that the field already has confidence-gated hybrids, hierarchical cascades,
gap-to-optimal failure analysis, and learned correlated-noise decoders — and cite the specific
papers above when we introduce each idea, in the same sentence, so no reader thinks we are
claiming the primitive. Our thesis is a **methodological** one: a single, consistent, honest
accuracy-vs-latency treatment (FLOP-intrinsic for networks, measured compiled MWPM, the 1 µs line
drawn) applied across all four decoder patterns on shared real Sycamore data, plus two concrete
measurements we did not find pre-stated in our form — a *decoupled learned failure-predictor* used
as the escalation gate (benchmarked against both softmax confidence and the MWPM gap, extending
Dentelski arXiv:2606.08758), and the *fixable-vs-intrinsic decomposition* of a learned decoder's
logical errors. Frame contributions as "honest reproduction + quantification," report that we
match rather than beat MWPM, and fix the two accuracy claims that would otherwise be wrong: Union-
Find is a near-linear *approximate* tier (not exact), and "intrinsic" failures are intrinsic only
*relative to the reference decoder we actually run* (MWPM, or TN/ML at small d) — not relative to
true optimality unless we run an ML decoder. Under-claim the ideas, over-deliver on the rigor.
