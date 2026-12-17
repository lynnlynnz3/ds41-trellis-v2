# ds41-trellis-v2 (`KTR3` / `KTR2`)

MIT-licensed CUDA kernels, `llama.cpp` runtime integration, deterministic encoders, turnkey installers, and auditable benchmark logs for running **`DeepSeek-V4.1-Flash-1214`** (`552B` total parameters, `40` MoE layers × `384` routed experts, `top_k = 6` + `1` shared expert) at ~1.5–2.2 effective bits per weight with zero SSD reads for MoE experts.

`KTR3` (**K**ISN **T**rellis **R**ate-allocated **v3**) stores all `384/384` routed experts and all `9/9` neuron blocks per expert (zero neuron pruning) using unified `v=2` Bitshift Trellis (`L=10`, `G=256`, Warp-SOA) with per-block bit widths from `1.00b` to `3.00b`. The same runtime binary natively loads both `KTR3` (`v3`) and `KTR2` (`v2`) packs.

- **Single `1× NVIDIA DGX Spark` (`128 GB` UMA, `GB10`, `sm_121a`)**:
  - **Pure AR (100% Zero-SSD MoE)**: **`97.44 GiB`** MoE pack resident in unified memory (`Swap = 0 B`, **`0.000 GB` MoE SSD reads**, **`19.95 tok/s`** mean decode, **`95.4 tok/s`** mean prefill, **`0.3097 nats`** mean KL / **`0.0854 nats`** median KL vs Official 4-bit MXFP4).
  - **All-in-One (`KTR3` + Unsloth MIT `DSpark Q8_0` `n_max=4` + Auto-Bypass + BF16 Vision `deepseek41v` + Grouped-Expert Batch)**: **`32.78 tok/s`** Code (`87.5%` accept), **`36.69 tok/s`** Sequence (`96.2%` accept), **`38.03 tok/s`** Vision Chart JSON (`100.0%` accept, `pp 81.1 tok/s`, 4/4 exact), **`18.98 tok/s`** Vision Camera Panel JA (`pp 62.0 tok/s`, exact OCR), **`105.93 tok/s`** 629-tok prefill, `13.81–16.82 tok/s` EN/JA prose (Auto-Bypass), **`Swap = 0 B`** (`4.4 GiB` free, all `384/384` experts unpruned).
- **Multi-GPU Expert-Parallel (`sm_70` / `sm_86`, `LLAMA_TRELLIS_EP=1`)**:
  - **All-in-One (`6× V100 16GB + 2× RTX 3090 24GB`, `144 GiB` VRAM, `KTR3 106.97 GiB` 100% Zero-SSD + Unsloth MIT `DSpark Q8_0` + Auto-Bypass + BF16 Vision + Grouped-Expert)**: **`52.60 tok/s`** Code (`84.5%`), **`56.11 tok/s`** Sequence (`96.2%`), **`67.44 tok/s`** Vision Chart JSON (`100.0%`, `pp 206.3 tok/s`, 4/4 exact), **`29.69 tok/s`** Vision Camera Panel JA (`pp 197.4 tok/s`, exact OCR), **`218.2 tok/s`** 629-tok prefill, **`29.74–30.43 tok/s`** EN/JA prose (Auto-Bypass).
  - **Pure AR (`KTR2` `106.79 GiB` Zero-SSD + Host-DRAM Engram)**: **`35.54 tok/s`** mean / **`41.20 tok/s`** peak. Turnkey scripts are also included for `4× V100 32GB + 2× RTX 3090 24GB` (`176 GiB` VRAM) and `4× V100 32GB` (`128 GiB` HBM2).

> **Scope**: This repository ships fixed pre-built 40-layer bitmaps (`configs/`), deterministic encoders (`encoder/`), CUDA kernels (`cuda/`), runtime hooks (`runtime/`), turnkey build/launch scripts (`scripts/`), and raw auditable benchmark JSON logs (`benchmarks/`). All routing statistics and bitmaps in this repository were independently measured on our own hardware under the MIT License. Rate-allocation search tooling is intentionally omitted.

---

## Verified Hardware Measurements

All benchmarks compare strictly against the **Official 4-bit MXFP4 Lossless** `DeepSeek-V4.1-Flash-1214` reference (`T=0`, pure autoregressive decoding, no speculative drafter).

### 1. Full 40-Layer Live `llama-server` Throughput (`DeepSeek-V4.1-Flash-1214`, `T=0`)

| Hardware Configuration | Format & Mode | Residency & Engram | Decode (`tg`) | Peak Decode | Prefill (`pp`) | MoE SSD / Prompt | Swap | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM) — All-in-One** | **`KTR3` (`106.97 GiB`, 9/9 blks) + `DSpark Q8_0` + Vision + Grouped** | **100% Zero-SSD MoE** (`384/384` EP) + NVMe Engram (`O_DIRECT`) | **`52.60`** Code / **`56.11`** Seq / **`29.7–30.4`** EN·JA | **`67.44 tok/s`** *(Vision JSON, 100%)* | **`197.4–218.2 tok/s`** *(234–629 tok)* | **`0.000 GB`** | `4 MiB` | Verified ([log](benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json)) |
| **`1× DGX Spark` (`128 GB` UMA, `GB10`) — All-in-One** | **`KTR3` (`97.44 GiB`, 9/9 blks) + `DSpark Q8_0` + Vision + Grouped** | `88.5 GiB` pinned + Grouped-Expert + Auto-Bypass (`384/384` unpruned) | **`32.78`** Code / **`36.69`** Seq / `13.8–16.8` EN·JA | **`38.03 tok/s`** *(Vision JSON, 100%)* | **`62.0–105.9 tok/s`** *(234–629 tok)* | Hybrid tail (`~9 GiB` cold) | **`0 B`** (`4.4 GiB` free) | Verified ([log](benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json)) |
| **`1× DGX Spark` (`128 GB` UMA, `GB10`) — Pure AR** | **`KTR3` (`97.44 GiB`, 9/9 blks, 2.195b weighted / 1.477b unweighted)** | **100% Zero-SSD MoE** (`384/384` resident) + local NVMe Engram (`O_DIRECT`) | **`19.95 tok/s`** | **`20.25 tok/s`** | **`86.7–101.7 tok/s`** *(Grouped 512: **`132.6`**)* | **`0.000 GB`** *(Engram `0.049–0.069 GB`)* | **`0 B`** | Verified ([log](benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json)) |
| `1× DGX Spark` (`128 GB` UMA, `GB10`) — Pure AR | `KTR2` (`106.79 GiB`, 1.6875b stored) | Hybrid `98 GiB` UMA (`337/384` pinned, 99.6% hit) + local NVMe Trellis & Engram | `18.84 tok/s` | `19.47 tok/s` | `41.5–57.3 tok/s` | `~0.4–1.0 GB` | `0 B` | Verified |
| `6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM) — Pure AR | `KTR2` (`106.79 GiB`, EP + Shared-Expert Overlap) | **100% Zero-SSD** (`384/384`) + Host-DRAM Engram | **`35.54 tok/s`** | **`41.20 tok/s`** | **`111.4–263.5 tok/s`** | **`0.000 GB`** | `< 4 MiB` | Verified |
| `6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM) — Pure AR | `KTR2` (`106.79 GiB`, Pipeline Parallel PP=8) | **100% Zero-SSD** (`384/384`) + Host-DRAM Engram | `26.24 tok/s` | `26.69 tok/s` | `78.1–86.3 tok/s` | `0.000 GB` | `< 4 MiB` | Verified |
| `6× V100 16GB` (`96 GiB` HBM2) — Pure AR | `KTR2` (`106.79 GiB`, Hybrid `68 GiB` HBM2) | `221/384` HBM2 + Host RAM Page Cache + local NVMe Engram | `13.31 tok/s` | `14.76 tok/s` | `13.9–20.9 tok/s` | Host RAM / NVMe | `< 1 MiB` | Verified |
| `4× V100 32GB + 2× RTX 3090 24GB` (`176 GiB` VRAM) | `KTR3` (`106.97 GiB`, 9/9 blks, 2.385b weighted) | Same `sm_70;sm_86` EP + Host-DRAM Engram path (`~48 GiB` VRAM headroom) | — | — | — | `0.000 GB` (design) | — | Supported target (untested on-site) |
| `4× V100 32GB` (`128 GiB` HBM2) | `KTR3` (`97.44 GiB`) or `KTR2` (`106.79 GiB`) | Same `sm_70` EP + Host-DRAM Engram path | — | — | — | `0.000 GB` (design) | — | Supported target (untested on-site) |
| `2× DGX Spark` (`256 GB` UMA, `200GbE` QSFP) | `KTR3` (`106.97 GiB` or `97.44 GiB`) | Full Zero-SSD MoE + `~130+ GB` headroom for long context / optional drafter | — | — | — | `0.000 GB` (design) | — | Architecture target (untested on-site) |

### 1b. Per-Task Breakdown: `1× DGX Spark` vs `6× V100 + 2× RTX 3090` All-in-One (`KTR3` + `DSpark Q8_0` + Auto-Bypass + BF16 Vision + Grouped-Expert)

Both systems run the identical 8-task suite (`T=0`, `--spec-type draft-dspark --spec-draft-n-max 4`, `LLAMA_DSPARK_AUTO_BYPASS=1`, `LLAMA_TRELLIS_GROUPED_BATCH=1`, causal `deepseek41v` BF16 Vision `--mmproj`, all `384/384` experts unpruned, 100% MIT assets):
- **`1× DGX Spark`**: `KTR3 97.44 GiB` (`CACHE_GB=88.5`), peak `113 / 117 GiB`, `4.4 GiB` free, **`Swap = 0 B`** ([raw log](benchmarks/bench8_ktr3_dspark_vision_grouped_gb10.json)).
- **`6× V100 16GB + 2× RTX 3090 24GB` (`144 GiB` VRAM)**: `KTR3 106.97 GiB` **100% Zero-SSD EP** (`3090 #1`: `21.7/24.6 GiB`, `3090 #2`: `19.7/24.6 GiB`, `6× V100`: `14.7/16.4 GiB`), NVMe `O_DIRECT` Engram ([raw log](benchmarks/bench8_ktr3_dspark_vision_grouped_orch_8gpu.json)).

| Task | Kind | `1× DGX Spark` `pp` / `tg` (`accept`) | `6× V100 + 2× 3090` `pp` / `tg` (`accept`) | Output Verification |
|---|---|---:|---:|---|
| `Code_Python` | Text | `38.8` / **`32.78 tok/s`** (`87.5%`) | `68.7` / **`52.60 tok/s`** (`84.5%`) | Clean Python `merge_intervals` + docstring |
| `Sequence_Math` | Text | `54.1` / **`36.69 tok/s`** (`96.2%`) | `78.9` / **`56.11 tok/s`** (`96.2%`) | Exact 25 Fibonacci numbers + recurrence |
| `Long_Prefill_512` (`629 tok`) | Text | **`105.9`** / `22.36 tok/s` (`75.0%`) | **`218.2`** / **`51.39 tok/s`** (`75.0%`) | Exact (`Six routed experts per layer...`) |
| `EN_Tech` | Text (Auto-Bypass) | `41.3` / `16.82 tok/s` (`37.5%` → AR) | `76.9` / **`29.74 tok/s`** (`41.7%` → AR) | Exact 4-sentence explanation |
| `JA_Science` | Text (Auto-Bypass) | `34.7` / `15.43 tok/s` (`2/4` → AR) | `82.3` / **`30.21 tok/s`** (`0/0` AR) | Accurate 3-sentence Rayleigh explanation |
| `JA_Chat` | Text (Auto-Bypass) | `34.1` / `13.81 tok/s` (`0/0` AR) | `89.7` / **`30.43 tok/s`** (`0/0` AR) | Natural Japanese response |
| `Vision_Camera_Panel_JA` (`234 tok`) | **BF16 Vision (PNG)** | **`62.0`** / **`18.98 tok/s`** (`53.8%`) | **`197.4`** / **`29.69 tok/s`** (`25.0%` → AR) | Exact `GATE B2 \| PLATFORM 3`, `24.5 C`, `10:45 AM`, `ALARM OFF`, `POWER ON`, `STATUS: NORMAL`, red circle & green square |
| `Vision_Chart_JSON` (`249 tok`) | **BF16 Vision (PNG)** | **`81.1`** / **`38.03 tok/s`** (`100.0%`) | **`206.3`** / **`67.44 tok/s`** (`100.0%`) | Exact `{"cpu": 42, "gpu": 88, "mem": 65, "disk": 31}` |

*Notes*:
- *Why `JA_Science` / `JA_Chat` run at `13.8–15.4 tok/s` on `1× DGX Spark` All-in-One vs `19.95 tok/s` Pure AR (and `30.2–30.4 tok/s` on Orchestra 8-GPU EP): on `1× DGX Spark`, co-residing `7.43 GiB` DSpark Q8_0 + `0.91 GiB` BF16 Vision reduces pinned KTR3 from `97.44 GiB` (`100%` Zero-SSD) to `88.5 GiB` (`~9 GiB` cold tail on NVMe). On `6× V100 + 2× 3090` (`144 GiB` VRAM), all `106.97 GiB` of KTR3 + Spine + DSpark + Vision stay 100% Zero-SSD in VRAM simultaneously, so Auto-Bypass delivers full `30.2–30.4 tok/s` Japanese Pure AR alongside `52.6–67.4 tok/s` DSpark!*
- *`LLAMA_DSPARK_AUTO_BYPASS=1` is mathematically lossless (standard rejection sampling): `common_speculative_process()` continues running at `T=1` (`<0.4 ms/tok`) so `ctx_dft`'s 128-token SWA cache stays 100% synchronized across probes and multi-turn switches. Image inputs (`batch.embd != nullptr`) are exempt from Japanese text fast-path bypass so Vision OCR / JSON stays accelerated.*
- *`LLAMA_TRELLIS_GROUPED_BATCH=1` (opt-in) groups tokens hitting the same expert into `<= 4`-token tiles (`rel_l2 = 1.0e-07` vs CPU FP64 across `sm_121a`, `sm_86`, and `sm_70`, zero register spills) across all three runtime paths (Full-Resident GPU grouper, Hybrid LRU multi-wave, Multi-GPU EP).*

---

### 2. 48-Probe Multi-Domain Accuracy vs Official 4-bit MXFP4 Lossless (`n_probs = 64`)

Evaluated across 6 domains × 8 probes (`jp_nuance`, `jp_logic`, `math`, `code`, `systems`, `clinical_sci`, all 48 probes included with zero exclusions):

| Target vs Official 4-bit MXFP4 Lossless | Top-1 Exact | Top-5 Containment | Top-10 Containment | Mean KL (`nats`) | Median KL (`nats`) | P90 KL (`nats`) | Raw Log |
|---|---:|---:|---:|---:|---:|---:|---|
| **`KTR3` `97.44 GiB` Zero-SSD (`1× DGX Spark`)** | **`38/48` (`79.2%`)** | **`47/48` (`97.9%`)** | **`47/48` (`97.9%`)** | **`0.3097`** | **`0.0854`** | **`0.7376`** | [`probes48_ktr3_mit_97g_zerossd_gb10.json`](benchmarks/probes48_ktr3_mit_97g_zerossd_gb10.json) |
| `KTR2` `106.79 GiB` (`1× DGX Spark`) | `40/48` (`83.3%`) | `48/48` (`100.0%`) | `48/48` (`100.0%`) | `0.3422` | `0.1172` | `0.7729` | [`probes48_trellis_gb10.json`](benchmarks/probes48_trellis_gb10.json) |
| `KTR2` `106.79 GiB` (`8-GPU EP`) | `39/48` (`81.2%`) | `48/48` (`100.0%`) | `48/48` (`100.0%`) | `0.3358` | `0.1150` | `0.7582` | [`probes48_trellis_8gpu_ep.json`](benchmarks/probes48_trellis_8gpu_ep.json) |
| Official 4-bit MXFP4 Lossless (Reference) | `48/48` | `48/48` | `48/48` | `0.0000` | `0.0000` | `0.0000` | [`probes48_lossless_ref.json`](benchmarks/probes48_lossless_ref.json) |

**How to read these metrics**:
- `KL(Ref || Cand)` measures full next-token distribution divergence across the top-64 probabilities (`0.0` = identical distribution). `KTR3` `97.44 GiB` reduces Mean KL (`0.3422 -> 0.3097`, `-9.5%`) and Median KL (`0.1172 -> 0.0854`, `-27.1%`) relative to `KTR2` `106.79 GiB` while using `9.35 GiB` less memory.
- `Top-1` measures exact first-token string identity. On `KTR3` `97.44 GiB`, 6 of the 10 Top-1 differences are formatting/whitespace variants where both outputs carry the same answer (e.g., `**` vs `送`/`謙`, ` **` vs ` NaCl`/` mitochondria`, `\ufeff` vs ` Paris`, `\u200b` vs ` launch`). Category breakdown: `jp_logic` `8/8 (mean KL 0.0455)`, `math` `7/8 (0.1953)`, `code` `6/8 (0.4283)`, `systems` `6/8 (0.2696)`, `jp_nuance` `6/8 (0.3630)`, `clinical_sci` `5/8 (0.5567)`.
- All 6 full-generation responses (`jp_nuance_keigo`, `jp_nuance_subtle_diff`, `jp_logic_knights`, `math_modular`, `rust_code_lru`, `en_systems_roofline`) are saved verbatim with raw token IDs and timing in [`benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json`](benchmarks/bench6_ktr3_mit_97g_zerossd_gb10.json).

**Reproduce the 48-probe audit locally in 1 second**:

```bash
python3 benchmarks/eval_kl_top1_lossless_vs_trellis.py \
  --compare benchmarks/probes48_lossless_ref.json \
            benchmarks/probes48_ktr3_mit_97g_zerossd_gb10.json
```

---

### 3. Standalone Gate-1 Numerical Verification (vs CPU FP64)

| Hardware | Kernel Gate-1 `rel_l2` | Grouped-Expert Gate-1 (`G=1..4`) | Full 40L Pipeline Runtime Gate-1 | Bus-Priority / Auto-Bypass Gate-1 |
|---|---|---|---|---|
| **NVIDIA GB10 (`sm_121a`)** | `1.05e-07` | **`1.04e-07`** (`0 B` spills; 1L `T=256: 1.81x`, `T=512: 1.97x`) | `2.67e-07` (`12.91 ms/tok` GPU-direct) | Bus-Prio 5/5 PASS (`0.0e+00`) · Auto-Bypass 6/6 PASS |
| **RTX 3090 (`sm_86`)** | `1.04e-07` | **`1.04e-07`** (`0 B` spills; 1L `T=256: 1.38x`, `T=512: 1.49x`) | Verified (8-GPU EP) | Auto-Bypass 6/6 PASS |
| **Tesla V100 (`sm_70`)** | `1.04e-07` | **`1.05e-07`** (`0 B` spills; 1L `T=256: 1.18x`, `T=512: 1.35x`) | `2.51e-07` (`12.37 ms/tok` GPU-direct) | Supported (`sm_70`) |
| **Multi-GPU EP (`6× V100 + 2× 3090`)** | `2.59e-07` | Verified Live (`67.44 tok/s` peak, `218.2 tok/s` pp) | `2.59e-07` (`8.63 ms/tok` 2-worker EP) | Auto-Bypass 6/6 PASS (Live `30.43 tok/s` JA AR) |

---

## Repository Layout

```text
.
├── install_gb10.sh                              # 1x DGX Spark (GB10, sm_121a) setup & Gate-1 verifier
├── install_ktr3_v100_32g_3090.sh                # 4x V100 32GB + 2x RTX 3090 (sm_70;sm_86) setup & Gate-1 verifier
├── install_v100.sh                              # 4x V100 (sm_70) setup & Gate-1 verifier
├── configs/
│   ├── bitmap_ktr3_97g_zerossd.json             # 100% MIT KTR3 map (97.44 GiB, 9/9 blks, 2.195b weighted)
│   ├── bitmap_ktr3_107g_ep.json                 # 100% MIT KTR3 map (106.97 GiB, 9/9 blks, 2.385b weighted)
│   ├── bitmap_flagship_106g.json                # Legacy KTR2 map (106.79 GiB, 1.6875b stored)
│   ├── ds41_1214.jinja                          # DeepSeek-V4.1-Flash-1214 chat template (minja-compatible)
│   ├── ds41_vocab_auto_lut.bin                  # Precompiled O(1) GPU vocab flags for opt-in automaton
│   └── build_ds41_vocab_auto_lut.py             # Deterministic generator for ds41_vocab_auto_lut.bin from GGUF
├── cuda/
│   ├── kisn_trellis_v3_l10.cuh                  # KTR3 per-block mixed-rate (1.00b..3.00b) CUDA GEMV + Grouped-Expert GEMM + FWHT
│   ├── kisn_universal_automaton.cuh             # Opt-in GPU-resident margin/vocab automaton (default OFF)
│   ├── kisn_trellis_v2_l10.cuh                  # Legacy KTR2 unified v=2 CUDA GEMV
│   ├── test_ktr3_gate1.cu                       # Standalone KTR3 kernel & automaton Gate-1 verifier
│   ├── test_ktr3_grouped_gate1.cu               # Standalone Grouped-Expert KTR3 (G=1..4, FullResident & HybridLRU) Gate-1 verifier
│   ├── test_bus_prio_gate1.cu                   # Standalone P0/P1 bus-priority Gate-1 verifier
│   └── test_kisn_trellis_v2.cu                  # Legacy KTR2 Gate-1 & PRNG microbenchmark
├── runtime/
│   ├── kisn_trellis_v3_runtime.cuh              # Unified KTR2/KTR3 runtime (64 MiB stream load, Grouped-Expert, EP, LRU, BUS_PRIO)
│   ├── kisn_trellis_v2_runtime.cuh              # Compatibility include forwarding to kisn_trellis_v3_runtime.cuh
│   ├── kisn_dspark_autobypass.h                 # Opt-in lossless DSpark adaptive Pure-AR Auto-Bypass controller
│   ├── test_kisn_dspark_autobypass.cpp          # Gate-1 CPU unit test (6/6 invariants) for Auto-Bypass
│   └── test_runtime_roundtrip.cu                # Full-pipeline Gate-1 verifier
├── encoder/
│   ├── ktr3_codec.py                            # KTR3 Warp-SOA codec + CUDA Viterbi L=10 + --reuse-dir support
│   ├── encode_ktr3_from_bitmap.py               # Deterministic 40-layer KTR3 encoder from configs/bitmap_ktr3_*.json
│   ├── trellis_v2_codec.py                      # Legacy KTR2 codec
│   └── encode_from_bitmap.py                    # Legacy KTR2 encoder
├── scripts/
│   ├── setup_venv.sh                            # Python venv setup (PyTorch + NumPy)
│   ├── build_llama_ktr3.sh                      # Idempotent KTR2/KTR3 llama-server patcher & CMake builder
│   ├── build_autobypass_lib_gb10.py             # Non-destructive Auto-Bypass overlay builder for libllama-common
│   ├── build_mtmd_deepseek41v_gb10.py           # ABI-safe causal deepseek41v BF16 Vision backport builder for libmtmd
│   ├── bench_ktr3_dspark_vision_autobypass.py   # End-to-end Text + Long Prefill + Camera/Vision PNG verifier
│   ├── build_llama_trellis.sh                   # Legacy build script
│   ├── run_server_dgx_spark.sh                  # 1x DGX Spark launcher (Pure AR Zero-SSD or opt-in DSpark + Vision + Grouped)
│   ├── run_server_ktr3_4xv100_32g_2x3090.sh     # 4x V100 32GB + 2x RTX 3090 (Zero-SSD EP + DRAM Engram) launcher
│   └── run_server_4x_v100_32gb.sh               # 4x V100 32GB launcher
└── benchmarks/
    ├── eval_kl_top1_lossless_vs_trellis.py      # 48-probe KL / Top-1 / Top-5 / Top-10 evaluator & JSON comparator
    ├── bench_lossless_vs_trellis.py             # 6-prompt full-generation benchmark harness
    ├── probes48_lossless_ref.json               # Official 4-bit MXFP4 Lossless reference log
    ├── probes48_ktr3_mit_97g_zerossd_gb10.json  # KTR3 97.44 GiB Zero-SSD GB10 48-probe log
    ├── bench6_ktr3_mit_97g_zerossd_gb10.json    # KTR3 97.44 GiB Zero-SSD GB10 6-prompt verbatim log
    ├── bench8_ktr3_dspark_vision_grouped_gb10.json # KTR3 + DSpark Q8_0 + Auto-Bypass + BF16 Vision + Grouped GB10 log
    ├── bench8_ktr3_dspark_vision_grouped_orch_8gpu.json # KTR3 107G Zero-SSD + DSpark + Vision + Grouped 6xV100+2x3090 log
    ├── probes48_trellis_gb10.json               # KTR2 106.79 GiB GB10 48-probe log
    ├── probes48_trellis_8gpu_ep.json            # KTR2 106.79 GiB 8-GPU EP 48-probe log
    └── ds41_self_routing_counts_100k_mit.json   # Independent 102,368-token MIT multi-domain routing counts
```

---

## Quick Start

### 1. `1× NVIDIA DGX Spark` (`128 GB` UMA, `GB10`, `sm_121a`) — `97.44 GiB` Zero-SSD

Place the official GGUF shards (`$HOME/ds41_1214_gguf/`), the `97.44 GiB` KTR3 pack (`$HOME/ds41_1214_ktr3_97g/`), and the Engram shards `00043/00044` (`$HOME/engram/ds41_1214/`) on local internal NVMe SSD.

```bash
# 1. Setup venv, run Gate-1 CUDA verifiers on GB10, and build llama-server:
./install_gb10.sh --llama-src /path/to/llama-src

# 2. Launch llama-server (100% Zero-SSD MoE, Swap = 0 B, pure AR):
SERVER_BIN=./build-gb10/llama/bin/llama-server \
LIB_DIR=./build-gb10/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_ktr3_97g \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_dgx_spark.sh
```

Set `ENABLE_WEBUI=1 HOST=0.0.0.0` to expose the built-in browser chat UI on your LAN.

### 2. `4× Tesla V100 32GB + 2× RTX 3090 24GB` (`176 GiB` VRAM, `sm_70;sm_86`)

```bash
# 1. Setup venv, check ECC/NVLink, run Gate-1 verifiers, and build llama-server for sm_70 + sm_86:
./install_ktr3_v100_32g_3090.sh --llama-src /path/to/llama-src

# 2. Launch llama-server (100% Zero-SSD Multi-GPU EP + Host-DRAM Engram):
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
SERVER_BIN=./build-ktr3-v100-3090/llama/bin/llama-server \
LIB_DIR=./build-ktr3-v100-3090/llama/bin \
MODEL_GGUF=$HOME/ds41_1214_gguf/DeepSeek-V4.1-Flash-1214-MXFP4-experts-r844-00001-of-00044.gguf \
TRELLIS_DIR=$HOME/ds41_1214_ktr3_107g \
ENGRAM_DIR=$HOME/engram/ds41_1214 \
./scripts/run_server_ktr3_4xv100_32g_2x3090.sh
```

### 3. Deterministic Encoding (`trellis-L00..39.bin`)

```bash
source .venv-gb10/bin/activate   # or .venv-ktr3/bin/activate
python3 encoder/ktr3_codec.py --gate1

# Encode 97.44 GiB Zero-SSD (for 1x DGX Spark) or 106.97 GiB EP (for Multi-GPU / 2x Spark):
CUDA_VISIBLE_DEVICES=0 python3 encoder/encode_ktr3_from_bitmap.py \
  --bitmap configs/bitmap_ktr3_97g_zerossd.json \
  --pack-dir /path/to/mxfp4_pack_dir \
  --out-dir $HOME/ds41_1214_ktr3_97g \
  --layers 0-39
```

Pass `--trace-dir /path/to/calibration_trace` for activation-covariance LDLQ, and `--reuse-dir /path/to/previous_ktr3_dir` to reuse unchanged `(layer, expert, block, mode)` payloads bit-for-bit.

---

## Binary Format (`KTR3`, v3)

Each `trellis-LXX.bin` file begins with a 32,768-byte fixed header:
- `magic = 0x4B545233` (`"KTR3"`), `version = 3`, `layer_idx`, `n_experts = 384`, `hidden_dim = 5120`, `ffn_dim = 2304`, `block_neurons = 256`, `n_blocks = 9`, `fwht_in_size = 1024`, `fwht_mid_size = 256`
- `expert_pin_flag[384]`: `255..0` descending resident-pin priority
- `block_modes[384][9]`: per-block bit-width code (`10` = 1.00b, `15` = 1.50b, `20` = 2.00b, `25` = 2.50b, `30` = 3.00b)
- `expert_offsets[385]`: 256-byte aligned payload byte offsets (`expert_offsets[384] == file_size`)

Each expert payload contains a 256-byte header (including the 256-neuron block permutation metadata) followed by 256-byte aligned Warp-SOA blocks `[W1_b | W3_b | W2_b]`.

---

## Acknowledgments

Routing-frequency-guided per-expert rate allocation was inspired by [akakeishin's DS41-1214 expert routing frequency analysis](https://gist.github.com/akakeishin/88e5bd2cf0a4a9c9d5992f53c2dac781). All routing counts (`benchmarks/ds41_self_routing_counts_100k_mit.json`) and resulting bitmaps in this repository were independently measured on our own hardware.

## License

MIT License. See [LICENSE](LICENSE). Code, configs, and benchmark logs only; no model weights are distributed.
