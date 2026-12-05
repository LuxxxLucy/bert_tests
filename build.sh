#!/usr/bin/env bash
# Latency benchmarks for the tool-call guard candidates. Synthetic inputs, so
# only the models are fetched (no datasets).
#
#   ./build.sh fetch            pre-fetch the models in manifests/models.yaml
#   ./build.sh batch [args]     model x input-composition x batch (-> results/batch_<backend>_<device>.csv)
#   ./build.sh sweep [args]     latency by input length, batch=1 (-> results/perf_<backend>.csv)
#
# GPU is the default and never falls back to CPU (it crashes). Examples:
#   ./build.sh batch                         # onnx, gpu (CUDA, else MPS/CoreML)
#   ./build.sh batch --backend torch         # torch, gpu (CUDA, else MPS)
#   ./build.sh batch --device cpu            # CPU on purpose
#   ./build.sh batch --dry-run               # quick smoke run, few iters
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

cmd="${1:-help}"; shift || true
case "$cmd" in
  fetch)  uv run python scripts/download.py ;;
  batch)  uv run python scripts/bench_batch.py "$@" ;;
  sweep)  uv run python scripts/bench.py "$@"; uv run python scripts/make_table.py ;;
  *) echo "usage: ./build.sh {fetch|batch|sweep} [extra args]"; exit 1 ;;
esac
