#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 4x Tesla V100 32GB (128 GiB HBM2, sm_70, PP=4 完全 Zero-SSD) 起動ランチャ
#   - 106.79 GiB 固定レート構成を 10 層/GPU で全層 HBM2 常駐 (GPU-direct zero-sync)。
#   - 各 GPU 占有 ~28.2〜29.2 / 32.0 GiB (OS 消費 0 B、生成中 MoE SSD 読込 0.00 B)。
#   ※ 8x Tesla V100 16GB の場合は CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 で 5 層/GPU 同一動作。
set -euo pipefail

SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:?Set LIB_DIR=/path/to/build/bin}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:?Set TRELLIS_DIR=/path/to/trellis_dir}"
PORT="${PORT:-18448}"
CTX_SIZE="${CTX_SIZE:-8192}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_ENGRAM_DIRECT=1
export LLAMA_ENGRAM_CACHE_MB=128
export LLAMA_UNIT_GPU=1
export LLAMA_UNIT_GPU_PREFILL=1
export LLAMA_UNIT_GPU_OVERLAP_SHEXP=1
export LLAMA_UNIT_GPU_TRELLIS_DIR="${TRELLIS_DIR}"
export LLAMA_TRELLIS_CACHE_GB="${LLAMA_TRELLIS_CACHE_GB:-0}"
export LLAMA_TRELLIS_NUM_LAYERS=40

exec "${SERVER_BIN}" \
  -m "${MODEL_GGUF}" \
  -ngl 99 --split-mode layer -lm mmap -fit off -nr --no-host \
  -ot _exps=CPU,engram_embd=CPU \
  -c "${CTX_SIZE}" -b 512 -ub 256 -fa on -np 1 -t 4 -tb 8 \
  --no-webui --no-warmup --no-jinja --chat-template chatml \
  --host 127.0.0.1 --port "${PORT}"
