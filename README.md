# ds41-trellis-v2

Unified `v=2` Bitshift Trellis (`L=10`, `G=256`, Warp-SOA, average stored MoE `1.6875 bpw` incl. FP16 scales) CUDA kernel, multi-GPU Expert-Parallel (`LLAMA_TRELLIS_EP=1`) `llama.cpp` runtime integration, and deterministic bitmap-driven encoder for **`DeepSeek-V4.1-Flash-1214`** (`40 layers × 384 routed experts`, total compressed MoE size **`106.79 GiB`**).

Designed and verified for two target setups:
1. **`4× Tesla V100 32GB` (`sm_70`, `128 GiB HBM2`)** *(also supports mixed V100 + RTX 3090 via `--arch "70;86"`)* — 100% Zero-SSD Multi-GPU **Expert-Parallel (`LLAMA_TRELLIS_EP=1`) + Shared-Expert overlap** (`~28.1–28.7 GiB / 32 GiB` per GPU) with **Host-DRAM Engram** (`LLAMA_ENGRAM_DIRECT=0`, `0.000 GB` SSD I/O during generation).
2. **`1× NVIDIA DGX Spark` (`GB10`, `sm_121a`, `128 GB UMA`, local internal NVMe SSD)** — Hybrid RAM-lock (`98 GiB` UMA = `337/384` pinned, `99.6%` live hit rate, `Swap = 0 B`) with local internal NVMe SSD for both Trellis cold misses and `O_DIRECT + io_uring` Engram (`~0.5 ms/tok`).

> **Scope note**: This repository ships the fixed pre-built 40-layer mixed-rate map (`configs/bitmap_flagship_106g.json`), deterministic encoder, CUDA kernels, runtime hook, and turnkey install/launch scripts. Rate-allocation theory and calibration search tools are intentionally omitted.

---

## Repository Layout

```text
.
├── install_v100.sh                  # One-command setup & Gate-1 verifier for V100 (sm_70) / mixed (70;86)
├── install_gb10.sh                  # One-command setup & Gate-1 verifier for NVIDIA GB10 (sm_121a)
├── configs/
│   ├── bitmap_flagship_106g.json    # Fixed 40-layer mixed-rate map (106.79 GiB total MoE, 1.6875 bpw)
│   └── ds41_1214.jinja              # Official DeepSeek-V4.1-Flash-1214 chat template (minja-compatible)
├── cuda/
│   ├── kisn_trellis_v2_l10.cuh      # Unified v=2 (k=2/3/4/5) 2-Column ILP CUDA GEMV + FWHT1024/256
│   └── test_kisn_trellis_v2.cu      # Standalone Gate-1 (vs CPU FP64) & PRNG microbenchmark
├── runtime/
│   ├── kisn_trellis_v2_runtime.cuh  # Multi-GPU runtime (EP + Shared-Expert overlap, GPU-direct Zero-SSD, Hybrid LRU)
│   └── test_runtime_roundtrip.cu    # Full-pipeline Gate-1 (FWHT->W1/W3->SwiGLU->FWHT->W2 vs CPU FP64)
├── encoder/
│   ├── trellis_v2_codec.py          # Bit-identical Warp-SOA codec + CUDA Viterbi L=10 + GPU FP64 Block-LDL
│   └── encode_from_bitmap.py        # Deterministic KTR2 encoder from configs/bitmap_flagship_106g.json
└── scripts/
    ├── setup_venv.sh                # Python virtual environment setup (PyTorch + NumPy)
    ├── build_llama_trellis.sh       # Idempotent llama-server patcher & CMake builder (70 / "70;86" / 121a)
    ├── run_server_4x_v100_32gb.sh   # 4x V100 32GB (100% Zero-SSD EP + Host-DRAM Engram) server launcher
    └── run_server_dgx_spark.sh      # 1x DGX Spark (GB10, local internal NVMe SSD) server launcher
```

---

## Standard Local Storage Layout (Recommended on Both Machines)

Place all model assets on local internal NVMe SSD using the same standard paths across machines:
- **GGUF shards**: `$HOME/ds41_1214_gguf/`
- **Trellis v2 (`40` files, `106.79 GiB`)**: `$HOME/ds41_1214_trellis_v2_106g/`
- **Engram shards (`00043` & `00044`, `60.1 GiB`)**: `$HOME/engram/ds41_1214/` *(both launch scripts auto-link these into the GGUF directory if present)*

---

## Quick Start

### 1. `4× Tesla V100 32GB` (`sm_70`) — Zero-SSD Multi-GPU EP + Host-DRAM Engram

```bash
# Install venv, compile & run Gate-1 CUDA kernel + runtime verification on real V100,
# and patch & build llama-server:
./install_v100.sh --llama-src /path/to/llama-src

# (For mixed Tesla V100 + RTX 3090 nodes, pass --arch "70;86":)
./install_v100.sh --arch "70;86" --llama-src /path/to/llama-src
```

Launch `llama-server` (**100% Zero-SSD Multi-GPU Expert-Parallel** + **Host-DRAM Engram** when Host RAM >= 96 GiB):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
SERVER_BIN=./build-v100/llama/bin/llama-server \
LIB_DIR=./build-v100/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_trellis_v2_106g \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_4x_v100_32gb.sh
```

- **Host-DRAM Engram (default)**: `LLAMA_ENGRAM_DIRECT=0` + `PREWARM_ENGRAM=1` pre-loads the `60.1 GiB` Engram shards (`00043/00044`) into Linux page cache (`0.000 GB` SSD I/O during decode). If Host RAM < 96 GiB, set `LLAMA_ENGRAM_DIRECT=1 PREWARM_ENGRAM=0`.
- **Multi-GPU EP (default)**: `LLAMA_TRELLIS_EP=1` keeps all 40 Dense Spine layers + fused `dsv4-hc` on GPU 0 (`--split-mode none`) and runs Top-6 experts in parallel across all visible GPUs overlapped with the Shared Expert. To switch to Pipeline Parallel (`--split-mode layer`), pass `LLAMA_TRELLIS_EP=0`.
- **Note for `6× V100 16GB`**: Pass `LLAMA_TRELLIS_EP=0 LLAMA_TRELLIS_CACHE_GB=68.0`.

---

### 2. `1× NVIDIA DGX Spark` (`GB10`, `sm_121a`) — Local Internal NVMe SSD

Requires CUDA Toolkit 13.x (`nvcc -arch=sm_121a`). Store GGUF, `trellis-L00..39.bin`, and `engram` shards (`00043/00044`) on the **local internal NVMe SSD**.

```bash
./install_gb10.sh --llama-src /path/to/llama-src
```

Launch `llama-server` (`98 GiB` UMA Hybrid = `337/384` pinned, `99.6%` hit rate, `Swap = 0 B`, local NVMe `O_DIRECT + io_uring` Engram):

```bash
SERVER_BIN=./build-gb10/llama/bin/llama-server \
LIB_DIR=./build-gb10/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_trellis_v2_106g \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_dgx_spark.sh
```

- Default `LLAMA_TRELLIS_CACHE_GB=98.0` leaves `~4.5–5.0 GiB` free UMA (`Swap = 0 B`) on a dedicated 128 GB DGX Spark.
- Set `LLAMA_TRELLIS_CACHE_GB=84.0`–`90.0` if sharing UMA with other resident services.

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
  --out-dir $HOME/ds41_1214_trellis_v2_106g \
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
| **Multi-GPU EP (`2× 3090 + 2× V100`)** | `2.59e-07` *(end-to-end)* | — | `2.59e-07` / **`8.63 ms/tok`** *(2-worker EP Gate-1)* |

### B. Full 40-Layer `DeepSeek-V4.1-Flash-1214` Live `llama-server` Benchmarks (Pure AR, `T=0`, Local NVMe / Host DRAM Only)

| Configuration | Residency & Engram Placement | Mean Decode | Peak Decode | Prefill (`pp`) | Swap |
|---|---|---|---|---|---|
| **`1× DGX Spark` (`GB10`, `106.79 GiB`)** | `98 GiB` UMA (`337/384`, `99.6%` hit) + **Local Internal NVMe** Trellis & Engram (`0.52 ms/tok`) | **`18.84 tok/s`** | **`19.47 tok/s`** | `41.5–57.3 tok/s` | `0 B` |
| **`6× V100 16GB` (`sm_70`, `106.79 GiB`)** | Hybrid `68 GiB` HBM2 (`221/384`) + Host RAM Page Cache + Local NVMe Engram | **`13.31 tok/s`** | `14.76 tok/s` | `13.9–20.9 tok/s` | `< 1 MiB` |
| **`6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM, PP=8)** | **100% Zero-SSD** (`384/384`) + **Host-DRAM Engram** (`0.000 GB` SSD) | **`26.24 tok/s`** | `26.69 tok/s` | `78.1–86.3 tok/s` | `< 4 MiB` |
| **`6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM, EP + Overlap)** | **100% Zero-SSD Multi-GPU EP + Shared-Expert Overlap** + **Host-DRAM Engram** (`0.000 GB` SSD) | **`35.54 tok/s`** | **`41.20 tok/s`** | **`111.4–263.5 tok/s`** | `< 4 MiB` |
| **`4× V100 32GB` (`128 GiB` HBM2, EP + Overlap)** | **100% Zero-SSD Multi-GPU EP** (`384/384`) + **Host-DRAM Engram** (`0.000 GB` SSD) | *(Same `sm_70` EP + DRAM Engram path; target hardware not on-site)* | — | — | `0 B` |

### C. 48-Probe Multi-Domain Accuracy vs Official 4-bit MXFP4 Lossless (`DeepSeek-V4.1-Flash-1214`, `n_probs=64`)

| Target vs Official 4-bit MXFP4 Lossless | Top-1 Match | Top-5 Containment | Top-10 Containment | Mean KL (`nats`) | Median KL (`nats`) |
|---|---:|---:|---:|---:|---:|
| **`1× DGX Spark` (`GB10`, `106.79 GiB`)** | **`40/48` (`83.3%`)** | **`48/48` (`100.0%`)** | **`48/48` (`100.0%`)** | `0.3422` | **`0.1172`** |
| **`6× V100 + 2× 3090` (8-GPU EP, `106.79 GiB`)** | **`39/48` (`81.2%`)** | **`48/48` (`100.0%`)** | **`48/48` (`100.0%`)** | `0.3358` | **`0.1150`** |

*(6 domains × 8 probes: `math` Top-1 `8/8 (100%)`, `jp_nuance` `7/8`, `jp_logic` `7/8`, `code` `7/8`, `systems` `6/8`, `clinical_sci` `5/8`; 5 of 8 Top-1 differences are Markdown bold `**`/whitespace style variants. GB10 vs 8-GPU EP cross-hardware agreement: Top-1 `47/48 (97.9%)`, Top-5 `48/48`, Mean KL `0.0086`.)*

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
