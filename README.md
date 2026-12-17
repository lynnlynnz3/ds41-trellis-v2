# ds41-trellis-v2

Unified `v=2` Bitshift Trellis (`L=10`, `G=256`, Warp-SOA) CUDA kernel, multi-GPU `llama.cpp` runtime integration, and deterministic bitmap-driven encoder for **`DeepSeek-V4.1-Flash-1214`** (`40 layers × 384 routed experts`, total compressed MoE size **`106.79 GiB`**).

Designed and verified for two target machines:
1. **`4× Tesla V100 32GB` (`sm_70`, `128 GiB HBM2`)** — 100% Zero-SSD HBM2-resident (`~28.5 GiB / 32 GiB` per GPU, 10 layers/GPU, GPU-direct zero-sync dispatch, CUDA Graph compatible).
2. **`1× NVIDIA DGX Spark` (`GB10`, `sm_121a`, `128 GB UMA`)** — Runs in 100% Zero-SSD mode (dedicated host) or Hybrid RAM-lock + 12-slot CLOCK-LRU mode (`Swap = 0 B`, alongside other services).

> **Scope note**: This repository ships the fixed pre-built 40-layer mixed-rate map (`configs/bitmap_flagship_106g.json`), deterministic encoder, CUDA kernels, runtime hook, and turnkey install/launch scripts. Rate-allocation theory and calibration search tools are intentionally omitted.

---

## Repository Layout

```text
.
├── install_v100.sh                  # One-command setup & Gate-1 verifier for Tesla V100 (sm_70)
├── install_gb10.sh                  # One-command setup & Gate-1 verifier for NVIDIA GB10 (sm_121a)
├── configs/
│   └── bitmap_flagship_106g.json    # Fixed 40-layer mixed-rate map (106.79 GiB total MoE)
├── cuda/
│   ├── kisn_trellis_v2_l10.cuh      # Unified v=2 (k=2/3/4/5) 2-Column ILP CUDA GEMV + FWHT1024/256
│   └── test_kisn_trellis_v2.cu      # Standalone Gate-1 (vs CPU FP64) & PRNG microbenchmark
├── runtime/
│   ├── kisn_trellis_v2_runtime.cuh  # Multi-GPU runtime (GPU-direct zero-sync Zero-SSD + Hybrid LRU)
│   └── test_runtime_roundtrip.cu    # Full-pipeline Gate-1 (FWHT->W1/W3->SwiGLU->FWHT->W2 vs CPU FP64)
├── encoder/
│   ├── trellis_v2_codec.py          # Bit-identical Warp-SOA codec + CUDA Viterbi L=10 + GPU FP64 Block-LDL
│   └── encode_from_bitmap.py        # Deterministic KTR2 encoder from configs/bitmap_flagship_106g.json
└── scripts/
    ├── setup_venv.sh                # Python virtual environment setup (PyTorch + NumPy)
    ├── build_llama_trellis.sh       # Idempotent llama-server patcher & CMake builder (sm_70 / sm_121a)
    ├── run_server_4x_v100_32gb.sh   # 4x Tesla V100 32GB (100% Zero-SSD) server launcher
    └── run_server_dgx_spark.sh      # 1x DGX Spark (GB10) server launcher
```

---

## Quick Start

### 1. `4× Tesla V100 32GB` (`sm_70`)

```bash
# Install venv, compile & run Gate-1 CUDA kernel + runtime verification on real V100,
# and optionally patch & build llama-server:
./install_v100.sh --llama-src /path/to/llama-src

# (Or run Gate-1 verification without building llama-server yet:)
./install_v100.sh
```

Launch `llama-server` (100% Zero-SSD, 10 layers/GPU across 4× V100 32GB):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
SERVER_BIN=./build-v100/llama/bin/llama-server \
LIB_DIR=./build-v100/llama/bin \
MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf \
TRELLIS_DIR=/path/to/trellis_v2_106g \
./scripts/run_server_4x_v100_32gb.sh
```

> **Note for `6×` or `8× V100 16GB`**: Pass `CUDA_VISIBLE_DEVICES=...` and set `LLAMA_TRELLIS_CACHE_GB=68.0` (for 6×16GB) or `0` (for 8×16GB, `128 GiB HBM2` 100% Zero-SSD).

---

### 2. `1× NVIDIA DGX Spark` (`GB10`, `sm_121a`)

Requires CUDA Toolkit 13.x (`nvcc -arch=sm_121a`).

```bash
./install_gb10.sh --llama-src /path/to/llama-src
```

Launch `llama-server`:

```bash
SERVER_BIN=./build-gb10/llama/bin/llama-server \
LIB_DIR=./build-gb10/llama/bin \
MODEL_GGUF=/path/to/DeepSeek-V4.1-Flash-1214-...-00001-of-00044.gguf \
TRELLIS_DIR=/path/to/trellis_v2_106g \
LLAMA_TRELLIS_CACHE_GB=90.0 \
./scripts/run_server_dgx_spark.sh
```

- Set `LLAMA_TRELLIS_CACHE_GB=0` on a dedicated 128 GB machine if all `106.79 GiB` + spine fits in UMA.
- Set `LLAMA_TRELLIS_CACHE_GB=84.0`–`92.0` when sharing memory with other resident services (`Swap = 0 B`).

---

### 3. Encoding `trellis-L00..39.bin` from `configs/bitmap_flagship_106g.json`

Verify codec Gate-1 first:

```bash
source .venv-v100/bin/activate   # or .venv-gb10/bin/activate
python3 encoder/trellis_v2_codec.py --gate1
```

Encode all 40 layers deterministically (supports multi-GPU layer sharding via `--layers`):

```bash
CUDA_VISIBLE_DEVICES=0 python3 encoder/encode_from_bitmap.py \
  --bitmap configs/bitmap_flagship_106g.json \
  --pack-dir /path/to/mxfp4_pack_dir \
  --out-dir /path/to/trellis_v2_106g \
  --layers 0-39
```

*(Pass `--trace-dir /path/to/calibration_trace` to enable activation-covariance LDLQ; omitting it falls back to identity covariance.)*

---

## Verified Hardware Measurements

### A. Standalone Gate-1 Verification (Numerical Identity vs CPU FP64 & Honest SplitMix64 PRNG)

| Hardware | Kernel Gate-1 `rel_l2` | Mixed Top-6 Kernel (`2.01 GB/tok`) | Full 40L Pipeline Runtime Gate-1 (`FWHT+W1/W3+SwiGLU+FWHT+W2`) |
|---|---|---|---|
| **Tesla V100 (`sm_70`)** | `1.04e-07` | `190.8 GB/s` / `10.55 ms/tok` (`295.2 GB/s` at `2.50b`) | `2.51e-07` / **`12.37 ms/tok`** *(GPU-direct zero-sync)* |
| **NVIDIA GB10 (`sm_121a`)** | `1.05e-07` | `174.3 GB/s` / `11.54 ms/tok` (`211.2 GB/s` at `2.50b`) | `2.67e-07` / **`12.91 ms/tok`** *(GPU-direct zero-sync)* |

### B. Full 40-Layer `DeepSeek-V4.1-Flash-1214` Live `llama-server` Sanity Checks (Pure AR, `T=0`)

| Configuration | Residency Mode | Mean Decode | Mean Prefill | Swap |
|---|---|---|---|---|
| `1× DGX Spark` Lossless 4-bit MXFP4 (`271 GiB`) | 68 GiB RAM + USB SSD | `1.24 tok/s` | `0.85 tok/s` | `0 B` |
| `1× DGX Spark` Trellis `v=2` (`106.79 GiB`) | Hybrid `84–89 GiB` (`98.1–98.8%` hit, USB SSD cold) | `8.63–9.69 tok/s` | `8.0–12.0 tok/s` | `0 B` |
| `6× V100 16GB` Trellis `v=2` (`106.79 GiB`, `sm_70`) | Hybrid `68 GiB` HBM2 (`221/384`) + Host RAM | `13.31 tok/s` *(peak `14.76`)* | `13.9–20.9 tok/s` | `< 1 MiB` |
| `4× V100 32GB` Trellis `v=2` (`106.79 GiB`, `sm_70`) | **100% Zero-SSD HBM2 (`384/384`, GPU-direct zero-sync)** | *(Projected: no PCIe cold copies or host syncs)* | — | `0 B` |

*(Note: `4× V100 32GB` hardware was not physically on-site during testing; the identical `sm_70` binary and GPU-direct zero-sync path were verified on real Tesla V100 `sm_70` hardware via `6× V100 16GB` full 40-layer serving + single-V100 full-pipeline Gate-1.)*

---

## Binary Format (`KTR2`, v2)

Each `trellis-LXX.bin` file begins with a 4,096-byte fixed header:
- `magic = 0x4B545232` (`"KTR2"`), `version = 2`, `layer_idx`, `n_experts = 384`, `hidden_dim = 5120`, `ffn_dim = 2304`
- `expert_modes[384]`: `10` (`1.00b`), `15` (`1.50b`), `20` (`2.00b`), `25` (`2.50b`)
- `expert_pin_flag[384]`: `255..1` descending resident-pin priority
- `expert_offsets[385]`: 128-byte aligned payload byte offsets (`expert_offsets[384] == file_size`)

Payload per expert is contiguous `[W1 | W3 | W2]` in 128-byte aligned Warp-SOA layout (`128 rows × 2 cols` per strip, FP16 scales + 32-bit packed words).

## License

MIT License. See [LICENSE](LICENSE).
