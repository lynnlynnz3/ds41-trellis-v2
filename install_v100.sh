#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# ============================================================================
# KISN Unified v=2 Bitshift Trellis — Tesla V100 (sm_70: 4x 32GB / 8x 16GB)
# Turnkey One-Command Installer & Gate-1 Verifier
#
# Usage:
#   ./install_v100.sh                         # Venv + Gate-1 kernel check only
#   ./install_v100.sh --llama-src /path/to/llama.cpp  # + patch & build llama-server
# ============================================================================
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-${PKG_ROOT}/.venv-v100}"
BUILD_DIR="${BUILD_DIR:-${PKG_ROOT}/build-v100}"
LLAMA_SRC=""
JOBS="$(nproc 2>/dev/null || echo 8)"
SKIP_VENV=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llama-src) LLAMA_SRC="$2"; shift 2 ;;
    --venv)      VENV_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --skip-venv) SKIP_VENV=1; shift ;;
    -j)          JOBS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--llama-src /path/to/llama-src] [--venv DIR] [--build-dir DIR] [--skip-venv] [-j N]"
      exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; exit 1 ;;
  esac
done

echo "============================================================================"
echo " KISN Unified v=2 Bitshift Trellis Installer — Tesla V100 (sm_70)"
echo "============================================================================"

NVCC_BIN="$(command -v nvcc || true)"
if [[ -z "${NVCC_BIN}" ]]; then
  echo "[ERROR] nvcc not found. Install CUDA Toolkit (12.x recommended for sm_70)." >&2
  exit 1
fi
echo "[CHECK] nvcc: ${NVCC_BIN} ($("${NVCC_BIN}" --version | tail -n 1))"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,ecc.errors.uncorrected.aggregate.device_memory --format=csv,noheader || true
fi

# 1. Setup Python virtual environment
if [[ "${SKIP_VENV}" -eq 0 ]]; then
  TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}" \
    bash "${PKG_ROOT}/scripts/setup_venv.sh" "${VENV_DIR}"
fi

# 2. Compile & run Gate-1 CUDA kernel + runtime verification on real V100
mkdir -p "${BUILD_DIR}"
echo "[BUILD] Compiling Gate-1 kernel test (-arch=sm_70)..."
"${NVCC_BIN}" -O3 -std=c++17 -arch=sm_70 --use_fast_math \
  "${PKG_ROOT}/cuda/test_kisn_trellis_v2.cu" \
  -o "${BUILD_DIR}/test_kisn_trellis_v2"

echo "[BUILD] Compiling Gate-1 runtime roundtrip test (-arch=sm_70)..."
"${NVCC_BIN}" -O3 -std=c++17 -arch=sm_70 --use_fast_math \
  -I"${PKG_ROOT}" \
  "${PKG_ROOT}/runtime/test_runtime_roundtrip.cu" \
  -o "${BUILD_DIR}/test_runtime_roundtrip"

echo "[GATE-1] Running standalone kernel verification & honest PRNG microbenchmark on GPU 0..."
CUDA_DEVICE_ORDER=PCI_BUS_ID "${BUILD_DIR}/test_kisn_trellis_v2"
echo "[GATE-1] Running full-pipeline runtime roundtrip verification..."
CUDA_DEVICE_ORDER=PCI_BUS_ID "${BUILD_DIR}/test_runtime_roundtrip"

# 3. Optional: Patch & build llama-server (sm_70, includes automatic liburing fallback stub)
if [[ -n "${LLAMA_SRC}" ]]; then
  bash "${PKG_ROOT}/scripts/build_llama_trellis.sh" \
    --src "${LLAMA_SRC}" --build "${BUILD_DIR}/llama" --arch 70 -j "${JOBS}"
  echo "[READY] Built llama-server at: ${BUILD_DIR}/llama/bin/llama-server"
else
  echo "[INFO] --llama-src not provided; skipped llama-server build."
  echo "       To build llama-server later, run:"
  echo "       ./scripts/build_llama_trellis.sh --src /path/to/llama-src --build ${BUILD_DIR}/llama --arch 70"
fi

echo ""
echo "[DONE] V100 (sm_70) installation & Gate-1 verification complete."
echo "       Launch example for 4x Tesla V100 32GB (100% Zero-SSD, 106.79 GiB resident):"
echo "       CUDA_VISIBLE_DEVICES=0,1,2,3 \\"
echo "       SERVER_BIN=${BUILD_DIR}/llama/bin/llama-server \\"
echo "       LIB_DIR=${BUILD_DIR}/llama/bin \\"
echo "       MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf \\"
echo "       TRELLIS_DIR=/path/to/trellis_v2_106g \\"
echo "       ./scripts/run_server_4x_v100_32gb.sh"
