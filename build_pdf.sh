#!/usr/bin/env bash
# Build the paper PDF with real LaTeX math + syntax-highlighted code, via pandoc + xelatex.
# Run:  bash build_pdf.sh   ->   qec-neural-decoder.pdf
set -euo pipefail
cd "$(dirname "$0")"
TMP="$(mktemp -d)"
COMBINED="$TMP/combined.md"

cat > "$TMP/listings-setup.tex" <<'TEX'
\usepackage{listings}
\usepackage{xcolor}
\definecolor{codebg}{RGB}{246,248,250}
\definecolor{codekw}{RGB}{215,58,73}
\definecolor{codestr}{RGB}{3,47,98}
\definecolor{codecom}{RGB}{106,115,125}
\lstset{
  basicstyle=\ttfamily\footnotesize,
  backgroundcolor=\color{codebg},
  keywordstyle=\color{codekw}\bfseries,
  stringstyle=\color{codestr},
  commentstyle=\color{codecom}\itshape,
  breaklines=true, breakatwhitespace=false,
  showstringspaces=false, columns=fullflexible,
  frame=single, framesep=4pt, rulecolor=\color{gray!30},
  xleftmargin=6pt, xrightmargin=6pt, aboveskip=8pt, belowskip=8pt,
}
TEX

cat > "$COMBINED" <<'YAML'
---
title: "Neural decoders for quantum error correction"
subtitle: "Navigating the accuracy/latency trilemma — repetition & surface codes, MWPM, honest latency, and real Sycamore validation"
author: "Gianangelo Dichio"
date: "2026-07-11"
---

YAML

sep() { printf '\n\n\\newpage\n\n# %s\n\n' "$1" >> "$COMBINED"; }

# --- the paper (drop its own H1) ---
tail -n +2 PAPER.md >> "$COMBINED"

# --- the full experimental log as an appendix ---
sep "Appendix A — Full experimental findings"
tail -n +2 FINDINGS.md >> "$COMBINED"

# --- comparison to the literature ---
sep "Appendix B — Comparison to published research"
tail -n +2 docs/comparison-to-research.md >> "$COMBINED"

# --- source-code appendix ---
printf '\n\n\\newpage\n\n# Appendix C — Source code\n\n' >> "$COMBINED"
for f in src/code.py src/simulate.py src/mwpm.py src/latency.py src/stats.py \
         src/neural.py src/features.py src/cnn.py src/recurrent.py src/conv3d.py \
         src/gnn.py src/transformer.py src/hybrid_frontier.py src/surface_deep.py \
         src/threshold.py src/hardware.py; do
  [ -f "$f" ] || continue
  printf '\n## %s\n\n```python\n' "$f" >> "$COMBINED"
  cat "$f" >> "$COMBINED"
  printf '\n```\n' >> "$COMBINED"
done

pandoc "$COMBINED" -o qec-neural-decoder.pdf \
  --pdf-engine=xelatex \
  --toc --toc-depth=2 --number-sections \
  -V geometry:margin=2cm \
  -V mainfont="Liberation Serif" \
  -V monofont="Liberation Mono" \
  -V fontsize=10pt \
  -V colorlinks=true -V linkcolor=RoyalBlue -V urlcolor=RoyalBlue -V toccolor=black \
  --listings -H "$TMP/listings-setup.tex" \
  --resource-path=.

echo "wrote qec-neural-decoder.pdf"
rm -rf "$TMP"
