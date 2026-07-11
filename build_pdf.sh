#!/usr/bin/env bash
# Build the paper PDF: two-column academic layout, real LaTeX math, syntax-highlighted code.
# pandoc emits `longtable`, which refuses two-column mode, so we render to LaTeX, rewrite the
# longtables into plain `tabular` (our tables are short — no page-break spanning needed), then
# compile with xelatex. Run:  bash build_pdf.sh   ->   qec-neural-decoder.pdf
set -euo pipefail
cd "$(dirname "$0")"
TMP="$(mktemp -d)"
COMBINED="$TMP/combined.md"
TEX="$TMP/combined.tex"

cat > "$TMP/listings-setup.tex" <<'TEX'
\usepackage{listings}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{etoolbox}
\definecolor{codebg}{RGB}{246,248,250}
\definecolor{codekw}{RGB}{215,58,73}
\definecolor{codestr}{RGB}{3,47,98}
\definecolor{codecom}{RGB}{106,115,125}
\lstset{
  basicstyle=\ttfamily\scriptsize,
  backgroundcolor=\color{codebg},
  keywordstyle=\color{codekw}\bfseries,
  stringstyle=\color{codestr},
  commentstyle=\color{codecom}\itshape,
  breaklines=true, breakatwhitespace=false,
  showstringspaces=false, columns=fullflexible,
  frame=single, framesep=4pt, rulecolor=\color{gray!30},
  xleftmargin=6pt, xrightmargin=6pt, aboveskip=8pt, belowskip=8pt,
}
\AtBeginEnvironment{tabular}{\footnotesize}
\setlength{\columnsep}{18pt}
TEX

cat > "$COMBINED" <<'YAML'
---
title: "Neural decoders for quantum error correction"
subtitle: "Navigating the accuracy/latency trilemma — repetition & surface codes, MWPM, honest latency, and real Sycamore validation"
author: "Gianangelo Dichio"
date: "2026-07-11"
---

YAML

sep() { printf '\n\n# %s\n\n' "$1" >> "$COMBINED"; }

tail -n +2 PAPER.md >> "$COMBINED"
sep "Appendix A — Full experimental findings"
tail -n +2 FINDINGS.md >> "$COMBINED"
sep "Appendix B — Comparison to published research"
tail -n +2 docs/comparison-to-research.md >> "$COMBINED"

# code appendix — full width (unreadable in narrow columns)
printf '\n\n```{=latex}\n\\onecolumn\n```\n\n# Appendix C — Source code\n\n' >> "$COMBINED"
for f in src/code.py src/simulate.py src/mwpm.py src/latency.py src/stats.py \
         src/neural.py src/features.py src/cnn.py src/recurrent.py src/conv3d.py \
         src/gnn.py src/transformer.py src/hybrid_frontier.py src/surface_deep.py \
         src/threshold.py src/hardware.py; do
  [ -f "$f" ] || continue
  printf '\n## %s\n\n```python\n' "$f" >> "$COMBINED"
  cat "$f" >> "$COMBINED"
  printf '\n```\n' >> "$COMBINED"
done

# 1) render to standalone LaTeX
pandoc "$COMBINED" -s -o "$TEX" \
  --toc --toc-depth=2 --number-sections \
  -V classoption=twocolumn \
  -V geometry:margin=1.5cm \
  -V mainfont="Liberation Serif" \
  -V monofont="Liberation Mono" \
  -V fontsize=9pt \
  -V colorlinks=true -V linkcolor=RoyalBlue -V urlcolor=RoyalBlue -V toccolor=black \
  --listings -H "$TMP/listings-setup.tex"

# 2) rewrite pandoc longtables -> plain tabular (two-column safe)
python3 - "$TEX" <<'PY'
import re, sys
p = sys.argv[1]
t = open(p).read()
# header/foot longtable scaffolding -> plain booktabs rules
t = t.replace('\\bottomrule\\noalign{}\n\\endlastfoot\n', '')
t = t.replace('\\bottomrule\\noalign{}\n\\endfoot\n', '')
t = t.replace('\\midrule\\noalign{}\n\\endhead\n', '\\midrule\n')
t = t.replace('\\endfirsthead\n', '')
t = t.replace('\\toprule\\noalign{}', '\\toprule')
t = t.replace('\\noalign{}', '')
# begin: drop the {\def\LTcaptype...} wrapper + longtable -> centered tabular
t = re.sub(r'\{\\def\\LTcaptype\{none\}[^\n]*\n\\begin\{longtable\}\[\]\{([^}]*)\}',
           r'\\begin{center}\\begin{tabular}{\1}', t)
# end: close tabular, add bottom rule, drop the wrapper's closing brace
t = t.replace('\\end{longtable}\n}', '\\bottomrule\n\\end{tabular}\\end{center}')
t = t.replace('\\end{longtable}', '\\bottomrule\n\\end{tabular}\\end{center}')
open(p, 'w').write(t)
print("longtables rewritten")
PY

# 3) compile (twice for TOC + refs)
( cd "$TMP" && xelatex -interaction=nonstopmode -halt-on-error combined.tex >/dev/null 2>xe.log \
  && xelatex -interaction=nonstopmode -halt-on-error combined.tex >/dev/null 2>xe.log ) || {
  echo "xelatex failed; tail of log:"; tail -25 "$TMP/xe.log"; exit 1; }
cp "$TMP/combined.pdf" qec-neural-decoder.pdf
echo "wrote qec-neural-decoder.pdf"
rm -rf "$TMP"
