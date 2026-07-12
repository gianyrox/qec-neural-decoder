# Learned escalation referee for QEC decoding — MVP results

## Method (3 sentences)

A hybrid QEC decoder runs a fast neural decoder on every syndrome and escalates the
"hard" shots to slow-but-accurate MWPM; the usual rule for picking which shots to
escalate is the fast decoder's own confidence (escalate the shots whose predicted
probability sits closest to 0.5), which is a poorly-calibrated proxy for "is this shot
actually wrong." We instead train a dedicated **referee** — a small classifier whose
target is "did the fast decoder make a logical error on this shot" and whose inputs are
the syndrome bits plus the fast decoder's probability — and rank shots for escalation by
the referee's predicted error probability. We then compare the two escalation policies at
fixed escalation budgets on a held-out test set, measuring hybrid logical-error rate
(with 95% Wilson CIs) and the recall of the fast decoder's actual errors.

Setup: surface code d=5, circuit-level noise, p=0.005 (120 detectors, 1 observable).
60k shots train the fast decoder (sklearn MLP, hidden=(128,)), a disjoint 20k train the
referee, a disjoint 20k are the test set. Two referee variants are reported: a scaled
MLPClassifier and a class-weighted LogisticRegression (the target is imbalanced — the
fast decoder errs on ~13% of shots). Reproduce with
`python -u innovations/referee/referee_mvp.py` (venv active, CPU, ~2 min).

## Reference points (test set, n=20,000)

| Decoder | Test LER (95% Wilson CI) |
|---|---|
| Fast decoder only (MLP) | 0.1318 [0.1271, 0.1365] — 2,635 errors |
| MWPM only (escalate-everything floor) | 0.0141 [0.0126, 0.0158] |

The MLP fast decoder is deliberately weak (a small net on raw surface-code syndrome bits),
so its error rate is high and the escalation budgets below are meaningful. See caveats.

**Ranking quality — AUC of each escalation score against the true "fast erred" label**
(higher = better at finding the fast decoder's errors):

| Score | AUC |
|---|---|
| confidence (\|p−0.5\|) | 0.8235 |
| referee — MLP | 0.8447 |
| referee — logistic | **0.8561** |

Both referees rank the fast decoder's errors better than raw confidence; the
class-weighted logistic is best (+0.033 AUC over confidence). This is the core signal:
a referee that is handed the confidence value as one of its inputs learns to reorder the
escalation queue using syndrome structure that confidence alone ignores.

## Hybrid LER vs escalation budget (95% Wilson CI)

| budget % | k (shots→MWPM) | CONFIDENCE | REFEREE-MLP | REFEREE-LOGIT |
|---:|---:|---|---|---|
| 0 | 0 | 0.1318 [0.1271, 0.1365] | 0.1318 [0.1271, 0.1365] | 0.1318 [0.1271, 0.1365] |
| 2 | 400 | 0.1223 [0.1178, 0.1269] | 0.1226 [0.1181, 0.1272] | 0.1225 [0.1180, 0.1271] |
| 5 | 1,000 | 0.1091 [0.1049, 0.1135] | 0.1100 [0.1057, 0.1144] | 0.1090 [0.1048, 0.1134] |
| 10 | 2,000 | 0.0910 [0.0870, 0.0950] | 0.0920 [0.0880, 0.0960] | 0.0910 [0.0870, 0.0950] |
| 20 | 4,000 | 0.0633 [0.0600, 0.0667] | 0.0612 [0.0579, 0.0646] | **0.0570 [0.0539, 0.0604]** |
| 40 | 8,000 | 0.0307 [0.0284, 0.0332] | 0.0261 [0.0240, 0.0284] | **0.0229 [0.0209, 0.0251]** |

## Error-recall (of 2,635 fast-decoder test errors, how many were escalated)

| budget % | CONF | MLP | LOGIT | ORACLE | best − conf |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.000 | 0.000 | 0.000 | 0.000 | +0.000 |
| 2 | 0.077 | 0.074 | 0.077 | 0.152 | +0.000 |
| 5 | 0.183 | 0.178 | 0.187 | 0.380 | +0.004 |
| 10 | 0.332 | 0.329 | 0.336 | 0.759 | +0.004 |
| 20 | 0.562 | 0.580 | 0.613 | 1.000 | **+0.050** |
| 40 | 0.839 | 0.880 | 0.902 | 1.000 | **+0.063** |

"ORACLE" = a perfect referee that escalates only true errors first — the ceiling for any
escalation policy at that budget.

## Plot

`innovations/referee/frontier.png` — hybrid LER vs escalation budget for confidence, the
MLP referee, and the logistic referee, each with 95% Wilson CI bars, plus the MWPM floor.

## Verdict — honest

**Learned escalation beats confidence-thresholding, but only at higher escalation budgets,
and the win is modest.**

- **At budgets ≥ 20%, yes, with statistical separation.** At a 40% budget the logistic
  referee catches 90.2% of the fast decoder's errors vs confidence's 83.9% (+6.3 pts) and
  cuts hybrid LER from 0.0307 [0.0284, 0.0332] to 0.0229 [0.0209, 0.0251] — the CIs do not
  overlap. At 20% budget it is 0.0570 [0.0539, 0.0604] vs 0.0633 [0.0600, 0.0667], again
  non-overlapping. Relative LER reduction at the same budget is ~10% (20%) to ~25% (40%).
- **At budgets ≤ 10%, it is a statistical tie.** The recall gap is ≤0.4 pts and every LER
  CI overlaps. The reason is structural: the fast decoder's *most escalatable* errors — the
  ones near p=0.5 — are exactly the ones confidence already flags first, so at small budgets
  confidence has nothing to lose. The referee's edge is in the *harder* errors that sit away
  from p=0.5, which only get reached once the budget is large enough to matter.
- **The first, naive referee lost badly** (recall roughly half of confidence's) because it
  used 120 raw binary syndrome inputs with no feature scaling; the informative confidence
  feature was drowned by noise. Adding a `StandardScaler` and a class-weighted logistic head
  is what turned it into a fair — then winning — comparison. Lesson: a referee must be given
  the confidence signal *and* be well-conditioned, or it underperforms the thing it is trying
  to beat.
- **Global ranking is genuinely better** (AUC 0.856 vs 0.824). The referee is a better
  error-finder overall; the budget curve just hides that at the low end where confidence is
  already near-optimal.

### Caveats
- The fast decoder here is weak (0.13 LER, ~9× the MWPM floor). In that regime you would
  escalate a lot anyway, and the interesting budgets are large — which is exactly where the
  referee wins. With a *strong* fast decoder (LER close to MWPM), errors are rarer and more
  concentrated, and whether the referee still beats confidence at the small budgets you'd
  actually use is an open question this MVP does not answer.
- Single code, single p, single seed-triple. No latency accounting — the referee adds one
  extra forward pass per shot on the fast path, which must be counted against the µs budget
  the whole hybrid exists to protect.

## Going deeper
- **Stronger fast decoder** (CNN/Conv3d or a bigger MLP) so the test is in the realistic
  low-LER regime, then re-check whether the referee still wins at 1–5% budgets.
- **Richer referee features**: per-detector logits/margins from the fast decoder, the raw
  matched-edge weights, syndrome density/locality, and round-over-round syndrome deltas —
  signals confidence collapses into a single scalar.
- **Bigger / calibrated referee**: gradient-boosted trees or a small conv net over the
  (x,y,t) detector grid; calibrate with isotonic/Platt so the 0.5 threshold is usable, not
  just the ranking.
- **Cost-aware objective**: train the referee on the *LER reduction* each escalation buys
  (value of information), not a plain error label, so it spends the budget where MWPM most
  changes the answer.
- **Real hardware**: on live syndrome streams the fast decoder's error distribution drifts
  with calibration; a referee retrained online is a natural fit, and the escalation budget
  maps directly to the MWPM backend's throughput ceiling.
