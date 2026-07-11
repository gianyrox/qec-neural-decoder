#!/usr/bin/env bash
# Reproduce every result in the paper, in order. Deterministic given the fixed seeds inside
# each module (seed=1 for training data, seed=2 for test data, unless noted). Two environments:
#   CPU  (.venv, Python 3.13)  — simulation, MWPM, sklearn/breadth, threshold, real hardware
#   GPU  (.venv-rocm, Python 3.11, ROCm) — torch decoders (CNN/ConvGRU/Conv3d/GNN/Transformer)
#
# Usage:  ./reproduce.sh            # run everything
#         ./reproduce.sh cpu        # CPU-only experiments
#         ./reproduce.sh gpu        # GPU-only experiments
set -euo pipefail
cd "$(dirname "$0")"
WHICH="${1:-all}"
GPU_ENV=". .venv-rocm/bin/activate && HSA_OVERRIDE_GFX_VERSION=11.0.0 MIOPEN_FIND_MODE=2 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True"

run_cpu () {
  echo "### CPU experiments ###"
  . .venv/bin/activate
  python -m src.benchmark          # §I  MWPM vs learned, one accuracy/latency chart
  python -m src.breadth            # §II many model families ranked
  python -m src.combine            # §III ensembling + confidence-gated hybrid
  python -m src.deep_bench         # §IV MLP/CNN/GRU/ConvGRU, honest latency
  python -m src.threshold surface  # §V  threshold plot (circuit-level), p_th ~ 0.67%
  python -m src.threshold repetition
  # real hardware — requires the Google dataset unzipped at $GOOGLE_QEC (Zenodo 6804040)
  if [ -n "${GOOGLE_QEC:-}" ]; then python -m src.hardware "$GOOGLE_QEC"; fi
}

run_gpu () {
  echo "### GPU experiments (AMD ROCm) ###"
  bash -c "$GPU_ENV && python -m src.hybrid_frontier"   # headline ConvGRU-hybrid (repetition)
  bash -c "$GPU_ENV && python -m src.surface_deep"      # Conv3d-hybrid (surface d=5)
  bash -c "$GPU_ENV && python -m src.gpu_conv"          # Conv3d scaling d=7/d=9
  bash -c "$GPU_ENV && python -m src.transformer_bench" # transformer vs Conv3d, with CIs
  bash -c "$GPU_ENV && python -m src.gnn_bench"         # matching-graph GNN
}

case "$WHICH" in
  cpu) run_cpu ;;
  gpu) run_gpu ;;
  all) run_cpu; run_gpu ;;
  *) echo "usage: ./reproduce.sh [cpu|gpu|all]"; exit 1 ;;
esac
echo "done — results in results/*.json and results/*.png"
