#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 1x DGX Spark (NVIDIA GB10, 128 GB UMA) 起動ランチャ
#   - 106.79 GiB 固定レート構成をハイブリッド RAM ロック (既定 90 GiB = 98.7%+ ヒット, Swap 0 B) または
#     専用機 Zero-SSD (LLAMA_TRELLIS_CACHE_GB=0) で安全起動する。
set -euo pipefail

SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:?Set LIB_DIR=/path/to/lib-dir}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:?Set TRELLIS_DIR=/path/to/trellis_dir}"
PORT="${PORT:-18448}"
CTX_SIZE="${CTX_SIZE:-4096}"
# 専用機 Zero-SSD なら 0、常駐サービス併用なら 84〜92 を推奨 (Swap = 0 B)
CACHE_GB="${LLAMA_TRELLIS_CACHE_GB:-90.0}"

export LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_ENGRAM_DIRECT=1
export LLAMA_ENGRAM_CACHE_MB=128
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=1
export LLAMA_UNIT_GPU_TRELLIS_DIR="${TRELLIS_DIR}"
export LLAMA_TRELLIS_CACHE_GB="${CACHE_GB}"
export LLAMA_TRELLIS_NUM_LAYERS=40

exec "${SERVER_BIN}" \
  -m "${MODEL_GGUF}" \
  -ngl 99 -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU,engram_embd=CPU \
  -c "${CTX_SIZE}" -b 512 -ub 256 -fa on -np 1 -t 2 -tb 8 \
  --no-webui --no-warmup --no-jinja --chat-template chatml \
  --host 127.0.0.1 --port "${PORT}"
