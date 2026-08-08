# arXiv submission

qec-neural-decoder to quant-ph

Everything here is ready. What's in this folder:

- **`main.tex`** + **`figures/`**, the arXiv upload (source; arXiv compiles it).
- **`main.pdf`**, the compiled 14-page paper, to preview before you submit.
- **`arxiv-submission.tar.gz`**, the exact file to upload (main.tex + figures).

I built the paper-only version (no source-code appendix, that stays on GitHub). It compiles clean with `pdflatex` (TeX Live), which is what arXiv runs.

---

## The one gate: endorsement

arXiv **quant-ph requires an endorsement** for a first-time submitter without an academic affiliation. When you start a quant-ph submission, arXiv tells you if you need one. If it does:

- arXiv gives you an **endorsement code**; you send it to someone who has published **≥3 quant-ph papers** in the recent window, and they click "endorse."
- **Best options for you, in order:**
  1. **A PI you're already cold-emailing** who likes the decoder, asking them to endorse is a warm, low-cost first ask that also opens the relationship. (Terhal, König, Campbell, Gottesman all qualify.)
  2. A former Stevens professor with quant-ph / physics publications.
  3. Anyone in your network with arXiv quant-ph history.
- Registering with a **Stevens alumni `.edu` email** (if you still have one) can sometimes auto-endorse, worth trying first; it costs nothing.
- **cs.LG** (the cross-list) has a lower bar; but quant-ph is the primary and the one that needs the endorser.

I can't create your account, vouch for the endorsement, or click submit, those are the founder-gated, irreversible, public steps. Everything up to them is done.

---

## Metadata to paste into the arXiv form

**Title**
Neural decoders for quantum error correction: the accuracy/latency trilemma

**Authors**
Gianangelo Dichio

**Primary category:** `quant-ph`
**Cross-list:** `cs.LG` (optional: `cs.ET`)

**Comments**
14 pages, 3 figures. Code and full experimental log: https://github.com/gianyrox/qec-neural-decoder

**License** (recommended): CC BY 4.0 (or arXiv's default non-exclusive license if you prefer)

**Abstract** (trimmed to under arXiv's ~1920-char limit, the full abstract is in the paper):

> A quantum error-correction decoder must convert each round of syndrome measurements into a correction within the time the hardware takes to produce the next round, about one microsecond on superconducting qubits, or the syndrome backlog grows without bound. The exact algorithm, minimum-weight perfect matching (MWPM), is accurate but its latency crosses the real-time budget by surface-code distance five. We study a ladder of machine-learned decoders on the repetition and rotated surface codes, benchmarked against MWPM under a FLOP-intrinsic latency methodology, and characterise the accuracy/latency trade-off. The methodology is the contribution: applied it overturns several optimistic claims, including our own. A confidence-gated hybrid recovers MWPM accuracy at distance five (logical error rate 0.016 vs MWPM 0.014 across seeds), but under real-time accounting, circuit-level noise, multiple seeds, single-shot rather than batched MWPM latency, that accurate operating point sits 1.4-3x over the one-microsecond budget, so matching MWPM inside the budget at distance >= 5 remains open. An exact 3D convolution over the real (x,y,t) surface-code lattice beats a flattened approximation and makes an effective hybrid fast-path. At distance seven the budget becomes acute: scaling any single learned decoder up increases latency without recovering accuracy. A syndrome transformer with global self-attention decodes more accurately than a convolution at distance five (paired bootstrap P=1.000) but loses that edge at distance seven while its attention latency grows quadratically past 150x the budget. We validate the pipeline on Google's real Sycamore experimental syndromes, where our MWPM reproduces Google's own decoder to the digit. All logical-error-rate estimates carry Wilson confidence intervals and decoder comparisons use paired-bootstrap significance tests.

---

## Steps

1. **Account**, register at arxiv.org (try a Stevens `.edu` email if you have one).
2. **Start submission** → category **quant-ph**. If it asks for endorsement, get one (above).
3. **Upload** `arxiv-submission.tar.gz` (source). Let arXiv compile it; confirm arXiv's generated PDF matches `main.pdf`.
4. **Metadata**, paste the block above. Set cross-list `cs.LG`.
5. **License**, pick CC BY 4.0.
6. **Submit.** It goes on hold for moderation and is announced the next business day. You'll get an arXiv ID (e.g. `arXiv:2607.xxxxx`).
7. **After it's live:** add the arXiv link to your CV, your cold emails, and the repo README, it converts "GitHub project" to "preprint."

## If arXiv's compile errors out
The source compiles locally with pdflatex; if arXiv's TeX Live version complains, the fallback is to submit `main.pdf` and tell arXiv it was TeX-generated (attach source on request). Send me the arXiv error log and I'll fix the `.tex`.
