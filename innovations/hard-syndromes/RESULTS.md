# Hard syndromes: which shots does a learned QEC decoder get wrong, and why?

*Rotated surface code d=5, circuit-level noise, p=0.005, 120 detectors. Fast decoder: MLP(128, 128). Train 80,000 / test 30,000 shots. CPU, run in 1986s.*

## The question

A small MLP is fast enough for real-time decoding but less accurate than MWPM. Which syndromes does it get wrong, and is that hardness *structured* (predictable, and therefore escalatable) or noise? And critically: are its errors on syndromes MWPM **also** fails (intrinsically ambiguous, unavoidable) or on syndromes MWPM gets **right** (a fixable decoder gap)?

## Decoder accuracy on the test set

- Fast MLP logical error rate: **0.1077**
- MWPM logical error rate: **0.0157**
- Fast-decoder logical errors analysed: **3,232** shots

## Feature comparison: WRONG vs RIGHT

Effect size is Cohen's d (WRONG minus RIGHT, pooled SD). |d|>0.2 small, >0.5 medium, >0.8 large. Sorted by |d|.

| feature | mean (WRONG) | mean (RIGHT) | Cohen's d |
|---|---|---|---|
| syndrome_weight | 11.33 | 7.92 | +0.86 |
| n_bulk | 9.63 | 6.76 | +0.78 |
| n_time_layers | 4.45 | 3.67 | +0.60 |
| mwpm_wrong | 0.07 | 0.01 | +0.53 |
| max_pair_dist | 9.42 | 7.99 | +0.53 |
| n_time_boundary | 1.70 | 1.15 | +0.43 |
| spatial_spread | 3.38 | 2.98 | +0.38 |
| frac_bulk | 0.84 | 0.84 | +0.04 |

![feature histograms](feature_histograms.png)

## Predictive check: can we predict *that the fast decoder will err*?

AUC of predicting the binary `net_wrong` label. Single-feature scores are threshold-free ROC AUC; logistic models are fit on half the test shots and scored on the other half.

| predictor | AUC |
|---|---|
| syndrome_weight_only | 0.736 |
| net_confidence | 0.860 |
| logistic_features | 0.739 |
| logistic_full_syndrome | 0.823 |

Read: how close `logistic_features` (a handful of interpretable scalars) gets to `logistic_full_syndrome` (all raw bits) is how much of hardness is captured by simple structure. `net_confidence` is the net's own uncertainty as a self-report.

## Headline: how much of the fast decoder's error is fixable?

Of **3,232** fast-decoder logical errors:

- **Intrinsic (MWPM also wrong):** 239 = **7.4%** [6.5%, 8.3%] 95% Wilson CI. An exact decoder cannot help these -- the syndrome is genuinely ambiguous.
- **Fixable (MWPM right):** 2,993 = **92.6%** [91.7%, 93.5%] 95% Wilson CI. A confidence-gated hybrid that escalates these to MWPM recovers them -- this is the ceiling on what escalation can buy.

### Conditional error rates (Wilson CIs)

| condition | rate | 95% CI |
|---|---|---|
| P(net wrong | mwpm wrong) | 0.507 | [0.462, 0.552] |
| P(net wrong | mwpm right) | 0.101 | [0.098, 0.105] |

## How to go deeper

- **Escalate on the fixable tail:** confirm that gating on low `net_confidence` (or a threshold on syndrome weight / spatial spread) actually captures the MWPM-right errors, and measure the realized hybrid LER + escalation fraction.
- **2-D locality:** these features flatten (x,y); a Conv3d over the true (x,y,time) lattice may separate WRONG/RIGHT better and shrink the fixable gap.
- **Per-region analysis:** map errors to lattice location (boundary vs bulk plaquettes) to see if the net's gap is spatially concentrated.
- **Scale:** repeat at d=7 and several p to see whether the intrinsic/fixable split is stable or shifts with distance and noise strength.
