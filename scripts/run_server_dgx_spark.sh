#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# 1x DGX Spark (NVIDIA GB10, 128 GB UMA, ローカル内蔵 NVMe SSD 構成) 起動ランチャ
#   - 106.79 GiB Trellis (既定: ~/ds41_1214_trellis_v2_106g) をハイブリッド RAM ロック
#     (既定 98 GiB = 337/384 ピン常駐・99.6% ヒット, Swap 0 B) で安全起動する。
#   - Engram (60.1 GiB, shards 00043/00044) は標準ローカル内蔵 NVMe フォルダ (既定: ~/engram/ds41_1214)
#     に配置し、O_DIRECT + io_uring (~0.8 ms/tok) で高速参照する。
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_BIN="${SERVER_BIN:?Set SERVER_BIN=/path/to/llama-server}"
LIB_DIR="${LIB_DIR:?Set LIB_DIR=/path/to/lib-dir}"
MODEL_GGUF="${MODEL_GGUF:?Set MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf}"
TRELLIS_DIR="${TRELLIS_DIR:-${HOME}/ds41_1214_trellis_v2_106g}"
ENGRAM_DIR="${ENGRAM_DIR:-${HOME}/engram/ds41_1214}"
CHAT_TEMPLATE_FILE="${CHAT_TEMPLATE_FILE:-${PKG_ROOT}/configs/ds41_1214.jinja}"
PORT="${PORT:-18448}"
CTX_SIZE="${CTX_SIZE:-8192}"
# 単体運用 (空き UMA ~110 GiB) なら 98.0、常駐サービス併用なら 84〜90 を推奨 (Swap = 0 B)
CACHE_GB="${LLAMA_TRELLIS_CACHE_GB:-98.0}"

# Ensure local internal-NVMe Engram shards (00043/00044) are symlinked into MODEL_GGUF dir if ENGRAM_DIR exists
MODEL_DIR="$(dirname "${MODEL_GGUF}")"
if [[ -d "${ENGRAM_DIR}" ]]; then
  shopt -s nullglob
  for f in "${ENGRAM_DIR}"/*00043*.gguf "${ENGRAM_DIR}"/*00044*.gguf; do
    base="$(basename "${f}")"
    ln -sfn "${f}" "${MODEL_DIR}/${base}"
  done
  shopt -u nullglob
fi

export LD_LIBRARY_PATH="${LIB_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_ENGRAM_DIRECT="${LLAMA_ENGRAM_DIRECT:-1}"
export LLAMA_ENGRAM_CACHE_MB="${LLAMA_ENGRAM_CACHE_MB:-1024}"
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
  --no-webui --no-warmup --jinja --chat-template-file "${CHAT_TEMPLATE_FILE}" \
  --host 127.0.0.1 --port "${PORT}"
