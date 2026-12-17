// SPDX-License-Identifier: MIT
// ============================================================================
// KISN Unified v=2 Bitshift Trellis ランタイム統合レイヤ
// (1x DGX Spark sm_121a / 4x V100 32GB sm_70 / 8x V100 16GB sm_70 共通)
//
// このファイルの責務 (Responsibility):
//   1. `LLAMA_UNIT_GPU_TRELLIS_DIR` 設定時に、`ggml_cuda_unit_moe(ctx, dst)` から
//      呼び出されて全 40 層の混合レート Bitshift Trellis 推論 (FWHT1024 -> W1/W3
//      バッチ GEMV -> SwiGLU クランプ -> FWHT256 -> W2 バッチ GEMV) を実行する。
//   2. `ctx.device` ごとに独立した GPU LUT・スクラッチ・層重みバッファを保持するため、
//      `llama.cpp` の `--split-mode layer` とそのまま組み合わせて
//      1x DGX Spark / 4x V100 32GB (PP=4) / 8x V100 16GB (PP=8) で同一動作する。
//   3. 2 つのメモリ運用モードを自動切替する:
//      - 完全 Zero-SSD 常駐モード (既定、または `LLAMA_TRELLIS_CACHE_GB=0`):
//        全 384 エキスパートを層担当 GPU へ一括常駐し、生成中 SSD 読込 0 バイトを保証。
//      - ハイブリッド RAM ロック + SSD CLOCK-LRU モード (`LLAMA_TRELLIS_CACHE_GB > 0`):
//        上位ホット群を常駐ロックし、極低頻度コールド群のみ小規模 LRU プールでオンデマンド読込。
//
// ここでは扱わないこと (Out of Scope):
//   - 既存の無劣化 MXFP4 パスの挙動変更 (環境変数未設定時は完全素通し)。
// ============================================================================

#pragma once

#include "../cuda/kisn_trellis_v2_l10.cuh"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace kisn_trellis_rt {

// ============================================================================
// バイナリフォーマット定数 (`trellis-LXX.bin`, v2, 4 KiB 固定ヘッダ)
// ============================================================================
constexpr uint32_t kTrellisFileMagic = 0x4B545232u;  // "KTR2"
constexpr uint32_t kTrellisFileVersion = 2u;
constexpr size_t kTrellisHeaderBytes = 4096u;
constexpr int kMaxLayers = 64;
constexpr int kMaxExperts = 512;
constexpr int kMaxDevices = 16;
constexpr int kMaxChunkTokens = 32;  // 32 tok x Top-6 = 192 pairs/chunk (Prefill 安全枠)
constexpr int kMaxTopK = 16;
constexpr int kMaxChunkPairs = kMaxChunkTokens * kMaxTopK;
constexpr int kHybridLruSlotsPerLayer = 12;  // 1 層あたり 12 スロット (2 tok x Top-6 = 12、1.5b コールド群で ~81 MiB/層 = 全 40 層 3.17 GiB)

struct TrellisLayerFileHeader {
    uint32_t magic;
    uint32_t version;
    int32_t layer_idx;
    int32_t n_experts;
    int32_t hidden_dim;
    int32_t ffn_dim;
    uint32_t reserved0;
    uint32_t reserved1;
    uint8_t expert_modes[384];     // 10 / 15 / 20 / 25
    uint8_t expert_pin_flag[384];  // 255..1: 降順ピン優先度 (255=最ホット, 1=最コールド, 旧1/0とも互換)
    uint64_t expert_offsets[385];  // ファイル先頭からのオフセット [bytes], [n_experts] == file_size
};
static_assert(sizeof(TrellisLayerFileHeader) <= kTrellisHeaderBytes, "Header exceeds 4 KiB");

#define KTR_CUDA_CHECK(call)                                                                     \
    do {                                                                                         \
        cudaError_t err__ = (call);                                                              \
        if (err__ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "[KISN_TRELLIS] CUDA error %s at %s:%d\n",                      \
                         cudaGetErrorString(err__), __FILE__, __LINE__);                         \
            std::abort();                                                                        \
        }                                                                                        \
    } while (0)

inline void pread_exact(int fd, void* dst, size_t n_bytes, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n_bytes) {
        const ssize_t r = ::pread(fd, p + done, n_bytes - done, offset + static_cast<off_t>(done));
        if (r <= 0) {
            std::fprintf(stderr, "[KISN_TRELLIS] pread failed at off=%lld done=%zu/%zu\n",
                         static_cast<long long>(offset), done, n_bytes);
            std::abort();
        }
        done += static_cast<size_t>(r);
    }
}

struct PerDeviceScratch {
    bool initialized = false;
    int device_id = -1;
    kisn_trellis::TrellisLutTable luts{};
    float* d_x_rot = nullptr;      // [kMaxChunkTokens, 5120]
    float* d_gu_out = nullptr;     // [kMaxChunkPairs * 2, 2304]
    float* d_act = nullptr;        // [kMaxChunkPairs, 2304]
    float* d_act_rot = nullptr;    // [kMaxChunkPairs, 2304]
    kisn_trellis::TrellisBatchItem* d_items_gu = nullptr;  // [kMaxChunkPairs * 2]
    kisn_trellis::TrellisBatchItem* d_items_dn = nullptr;  // [kMaxChunkPairs]
    int32_t* h_ids_pinned = nullptr;
    kisn_trellis::TrellisBatchItem* h_items_gu_pinned = nullptr;
    kisn_trellis::TrellisBatchItem* h_items_dn_pinned = nullptr;
    uint8_t* h_stage_pinned = nullptr;  // LRU ミス時 1 エキスパート転送用ステージング (12 MiB)
};

// ============================================================================
// 100% Zero-SSD 常駐時専用: GPU 側完結バッチ記述子構築カーネル (CPU 同期 0 回・CUDA Graph 完全対応)
// ============================================================================
__global__ void kernel_build_trellis_items_gpu(
    const int32_t* __restrict__ d_ids,
    uint8_t* const* __restrict__ d_exp_ptrs,
    const uint8_t* __restrict__ d_exp_modes,
    const float* __restrict__ d_x_rot,
    float* __restrict__ d_gu_out,
    const float* __restrict__ d_act_rot,
    float* __restrict__ d_out,
    kisn_trellis::TrellisBatchItem* __restrict__ d_items_gu,
    kisn_trellis::TrellisBatchItem* __restrict__ d_items_dn,
    int n_pairs,
    int top_k,
    int D,
    int M) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    const int tok = p / top_k;
    const int e = d_ids[p];
    uint8_t* const base_ptr = d_exp_ptrs[e];
    const uint8_t md = d_exp_modes[e];
    const uint32_t k_bits = static_cast<uint32_t>(md) / 5u;
    const uint32_t wps = (static_cast<uint32_t>(kisn_trellis::kStripRows) * k_bits) / 32u;

    const size_t rs_gu = static_cast<size_t>(M / kisn_trellis::kStripRows);
    const size_t cw_gu = static_cast<size_t>((D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize);
    const size_t sc_gu = rs_gu * cw_gu * static_cast<size_t>(kisn_trellis::kWarpSize) * 2u;
    const size_t woff_gu = (sc_gu + 127u) & ~static_cast<size_t>(127u);
    const size_t wb_gu = rs_gu * cw_gu * static_cast<size_t>(wps) * static_cast<size_t>(kisn_trellis::kWarpSize) * 4u;
    const size_t tot_gu = (woff_gu + wb_gu + 127u) & ~static_cast<size_t>(127u);

    const size_t rs_dn = static_cast<size_t>(D / kisn_trellis::kStripRows);
    const size_t cw_dn = static_cast<size_t>((M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize);
    const size_t sc_dn = rs_dn * cw_dn * static_cast<size_t>(kisn_trellis::kWarpSize) * 2u;
    const size_t woff_dn = (sc_dn + 127u) & ~static_cast<size_t>(127u);

    const float* x_ptr = d_x_rot + static_cast<size_t>(tok) * static_cast<size_t>(D);
    d_items_gu[p * 2 + 0] = {
        x_ptr, base_ptr, d_gu_out + static_cast<size_t>(p * 2 + 0) * static_cast<size_t>(M),
        static_cast<uint32_t>(woff_gu), md, static_cast<uint8_t>(wps)};
    d_items_gu[p * 2 + 1] = {
        x_ptr, base_ptr + tot_gu, d_gu_out + static_cast<size_t>(p * 2 + 1) * static_cast<size_t>(M),
        static_cast<uint32_t>(woff_gu), md, static_cast<uint8_t>(wps)};
    d_items_dn[p] = {
        d_act_rot + static_cast<size_t>(p) * static_cast<size_t>(M),
        base_ptr + 2u * tot_gu,
        d_out + static_cast<size_t>(p) * static_cast<size_t>(D),
        static_cast<uint32_t>(woff_dn), md, static_cast<uint8_t>(wps)};
}

struct LayerRuntime {
    std::atomic<bool> loaded{false};
    int device_id = -1;
    int fd = -1;
    int n_experts = 0;
    int hidden_dim = 0;
    int ffn_dim = 0;
    bool full_resident = true;

    std::vector<uint8_t> modes;
    std::vector<uint64_t> file_offsets;
    std::vector<size_t> exp_sizes;
    std::vector<uint8_t*> d_pinned_ptrs;  // nullptr の場合コールド (LRU 経由)

    // 完全常駐バッファまたはピン常駐バッファ
    uint8_t* d_resident_blob = nullptr;
    // 完全常駐モード用 GPU 上エキスパート表 (3.4 KiB/層、CPU 同期 0 回・CUDA Graph 対応)
    uint8_t** d_exp_ptrs_gpu = nullptr;
    uint8_t* d_exp_modes_gpu = nullptr;

    // コールド用 CLOCK-LRU スロットプール (full_resident == false 時のみ確保)
    uint8_t* d_lru_pool = nullptr;
    size_t lru_slot_stride = 0;
    int n_lru_slots = 0;
    int clock_hand = 0;
    std::vector<int32_t> slot_of_expert;  // -1 = miss
    std::vector<int32_t> expert_of_slot;
    std::vector<uint8_t> slot_refbit;
};

struct RuntimeState {
    std::once_flag env_once;
    bool enabled = false;
    std::string dir_path;
    double total_cache_gb = 0.0;  // 0.0 = 完全 Zero-SSD 常駐
    int expected_layers = 40;

    std::mutex mu;
    PerDeviceScratch devs[kMaxDevices];
    LayerRuntime layers[kMaxLayers];

    bool log_stats = false;
    std::atomic<uint64_t> stat_total_evals{0};
    std::atomic<uint64_t> stat_ssd_misses{0};
    std::atomic<uint64_t> stat_ssd_bytes{0};
};

inline RuntimeState& state() {
    static RuntimeState st;
    return st;
}

inline bool is_enabled() {
    auto& st = state();
    std::call_once(st.env_once, [&]() {
        const char* env_dir = std::getenv("LLAMA_UNIT_GPU_TRELLIS_DIR");
        if (env_dir != nullptr && env_dir[0] != '\0') {
            st.enabled = true;
            st.dir_path = env_dir;
            if (const char* env_gb = std::getenv("LLAMA_TRELLIS_CACHE_GB")) {
                st.total_cache_gb = std::atof(env_gb);
            }
            if (const char* env_nl = std::getenv("LLAMA_TRELLIS_NUM_LAYERS")) {
                const int nl = std::atoi(env_nl);
                if (nl > 0 && nl <= kMaxLayers) st.expected_layers = nl;
            }
            if (const char* env_log = std::getenv("LLAMA_TRELLIS_LOG_STATS")) {
                st.log_stats = (std::atoi(env_log) != 0);
            }
            std::fprintf(stderr,
                         "[KISN_TRELLIS_V2] Enabled unified v=2 Bitshift Trellis runtime | dir=%s | cache_gb=%.2f (%s)\n",
                         st.dir_path.c_str(), st.total_cache_gb,
                         (st.total_cache_gb <= 0.0) ? "100% Zero-SSD GPU-direct resident" : "Hybrid RAM-lock + CLOCK-LRU");
        }
    });
    return st.enabled;
}

inline void ensure_device_scratch_locked(int dev_id, int hidden_dim, int ffn_dim) {
    auto& st = state();
    PerDeviceScratch& ds = st.devs[dev_id];
    if (ds.initialized) return;

    KTR_CUDA_CHECK(cudaSetDevice(dev_id));
    ds.device_id = dev_id;
    const uint8_t all_modes[4] = {
        kisn_trellis::kMode1p00Bit, kisn_trellis::kMode1p50Bit,
        kisn_trellis::kMode2p00Bit, kisn_trellis::kMode2p50Bit,
    };
    for (int m = 0; m < 4; ++m) {
        auto h_lut = kisn_trellis::build_gaussian_codebook_f16(2, kisn_trellis::mode_to_rate_bits(all_modes[m]));
        KTR_CUDA_CHECK(cudaMalloc(&ds.luts.d_luts[m], h_lut.size() * sizeof(__half)));
        KTR_CUDA_CHECK(cudaMemcpy(ds.luts.d_luts[m], h_lut.data(), h_lut.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_x_rot, static_cast<size_t>(kMaxChunkTokens) * hidden_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_gu_out, static_cast<size_t>(kMaxChunkPairs) * 2 * ffn_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_act, static_cast<size_t>(kMaxChunkPairs) * ffn_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_act_rot, static_cast<size_t>(kMaxChunkPairs) * ffn_dim * sizeof(float)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_items_gu, static_cast<size_t>(kMaxChunkPairs) * 2 * sizeof(kisn_trellis::TrellisBatchItem)));
    KTR_CUDA_CHECK(cudaMalloc(&ds.d_items_dn, static_cast<size_t>(kMaxChunkPairs) * sizeof(kisn_trellis::TrellisBatchItem)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_ids_pinned, static_cast<size_t>(kMaxChunkPairs) * sizeof(int32_t)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_items_gu_pinned, static_cast<size_t>(kMaxChunkPairs) * 2 * sizeof(kisn_trellis::TrellisBatchItem)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_items_dn_pinned, static_cast<size_t>(kMaxChunkPairs) * sizeof(kisn_trellis::TrellisBatchItem)));
    KTR_CUDA_CHECK(cudaMallocHost(&ds.h_stage_pinned, 12u * 1024u * 1024u));
    ds.initialized = true;
}

inline void ensure_layer_loaded_locked(int dev_id, int il) {
    auto& st = state();
    LayerRuntime& lr = st.layers[il];
    if (lr.loaded.load(std::memory_order_acquire)) return;

    char path_buf[1024];
    std::snprintf(path_buf, sizeof(path_buf), "%s/trellis-L%02d.bin", st.dir_path.c_str(), il);
    const int fd = ::open(path_buf, O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[KISN_TRELLIS_V2] Failed to open %s\n", path_buf);
        std::abort();
    }

    TrellisLayerFileHeader hdr{};
    pread_exact(fd, &hdr, sizeof(hdr), 0);
    if (hdr.magic != kTrellisFileMagic || hdr.version != kTrellisFileVersion || hdr.layer_idx != il) {
        std::fprintf(stderr, "[KISN_TRELLIS_V2] Invalid header in %s (magic=0x%x ver=%u il=%d)\n",
                     path_buf, hdr.magic, hdr.version, hdr.layer_idx);
        std::abort();
    }

    ensure_device_scratch_locked(dev_id, hdr.hidden_dim, hdr.ffn_dim);
    KTR_CUDA_CHECK(cudaSetDevice(dev_id));

    lr.device_id = dev_id;
    lr.fd = fd;
    lr.n_experts = hdr.n_experts;
    lr.hidden_dim = hdr.hidden_dim;
    lr.ffn_dim = hdr.ffn_dim;
    lr.modes.assign(hdr.expert_modes, hdr.expert_modes + hdr.n_experts);
    lr.file_offsets.assign(hdr.expert_offsets, hdr.expert_offsets + hdr.n_experts + 1);
    lr.exp_sizes.resize(hdr.n_experts);
    lr.d_pinned_ptrs.assign(hdr.n_experts, nullptr);

    size_t max_exp_sz = 0;
    size_t total_payload = static_cast<size_t>(hdr.expert_offsets[hdr.n_experts] - hdr.expert_offsets[0]);
    for (int e = 0; e < hdr.n_experts; ++e) {
        lr.exp_sizes[e] = static_cast<size_t>(lr.file_offsets[e + 1] - lr.file_offsets[e]);
        max_exp_sz = std::max(max_exp_sz, lr.exp_sizes[e]);
    }
    const size_t per_layer_budget = (st.total_cache_gb > 0.0)
                                        ? static_cast<size_t>((st.total_cache_gb * 1024.0 * 1024.0 * 1024.0) /
                                                              static_cast<double>(st.expected_layers))
                                        : total_payload;

    if (st.total_cache_gb <= 0.0 || per_layer_budget >= total_payload) {
        // モード 1: 100% Zero-SSD 常駐 (全エキスパートを一括ロードし FD を閉じる)
        lr.full_resident = true;
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_resident_blob, total_payload));
        std::vector<uint8_t> h_tmp(total_payload);
        pread_exact(fd, h_tmp.data(), total_payload, static_cast<off_t>(hdr.expert_offsets[0]));
        KTR_CUDA_CHECK(cudaMemcpy(lr.d_resident_blob, h_tmp.data(), total_payload, cudaMemcpyHostToDevice));
        for (int e = 0; e < hdr.n_experts; ++e) {
            lr.d_pinned_ptrs[e] = lr.d_resident_blob + (lr.file_offsets[e] - lr.file_offsets[0]);
        }
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_exp_ptrs_gpu, static_cast<size_t>(hdr.n_experts) * sizeof(uint8_t*)));
        KTR_CUDA_CHECK(cudaMemcpy(lr.d_exp_ptrs_gpu, lr.d_pinned_ptrs.data(),
                                  static_cast<size_t>(hdr.n_experts) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_exp_modes_gpu, static_cast<size_t>(hdr.n_experts) * sizeof(uint8_t)));
        KTR_CUDA_CHECK(cudaMemcpy(lr.d_exp_modes_gpu, lr.modes.data(),
                                  static_cast<size_t>(hdr.n_experts) * sizeof(uint8_t), cudaMemcpyHostToDevice));
        ::close(fd);
        lr.fd = -1;
        if (il == 0 || il == st.expected_layers - 1) {
            std::fprintf(stderr, "[KISN_TRELLIS_V2] L%02d -> GPU %d | 100%% Zero-SSD GPU-direct resident (%.2f GiB)\n",
                         il, dev_id, static_cast<double>(total_payload) / (1024.0 * 1024.0 * 1024.0));
        }
    } else {
        // モード 2: ハイブリッド RAM ロック + SSD CLOCK-LRU
        // 優先度 (高ビットレート優先 -> expert_pin_flag 降順) でホット群を詰め、
        // LRU スロット幅は実際にコールド側へ残った最大エキスパート長で決定する (2.0b/2.5b を全ピンすれば 1.5b 幅=6.59 MiB になる)。
        lr.full_resident = false;
        std::vector<int> priority_order(hdr.n_experts);
        for (int e = 0; e < hdr.n_experts; ++e) priority_order[e] = e;
        std::stable_sort(priority_order.begin(), priority_order.end(), [&](int a, int b) {
            // 高ビットレート帯 (2.0b/2.5b) を最優先ピンすることで、
            // 未ピン側のコールド LRU スロット幅を常に最小の 1.5b (6.59 MiB) に収める
            const bool hi_a = (hdr.expert_modes[a] >= kisn_trellis::kMode2p00Bit);
            const bool hi_b = (hdr.expert_modes[b] >= kisn_trellis::kMode2p00Bit);
            if (hi_a != hi_b) return hi_a > hi_b;
            if (hdr.expert_pin_flag[a] != hdr.expert_pin_flag[b]) {
                return hdr.expert_pin_flag[a] > hdr.expert_pin_flag[b];
            }
            return hdr.expert_modes[a] > hdr.expert_modes[b];
        });

        const int n_lru = kHybridLruSlotsPerLayer;
        size_t min_exp_sz = max_exp_sz;
        for (int e = 0; e < hdr.n_experts; ++e) min_exp_sz = std::min(min_exp_sz, lr.exp_sizes[e]);

        // 最初は楽観的に最小サイズ幅で見積もり、残ったコールド群の実最大長で不足があれば末尾ピンを外す
        std::vector<int> pinned_ids;
        std::vector<uint8_t> is_pinned(hdr.n_experts, 0u);
        size_t pinned_bytes = 0;
        const size_t min_lru_bytes = static_cast<size_t>(n_lru) * ((min_exp_sz + 127u) & ~static_cast<size_t>(127u));
        const size_t initial_pin_cap = (per_layer_budget > min_lru_bytes) ? (per_layer_budget - min_lru_bytes) : 0u;
        for (int e : priority_order) {
            if (pinned_bytes + lr.exp_sizes[e] <= initial_pin_cap) {
                pinned_ids.push_back(e);
                is_pinned[e] = 1u;
                pinned_bytes += lr.exp_sizes[e];
            }
        }
        auto compute_cold_stride = [&]() -> size_t {
            size_t cold_max = 0;
            for (int e = 0; e < hdr.n_experts; ++e) {
                if (!is_pinned[e]) cold_max = std::max(cold_max, lr.exp_sizes[e]);
            }
            return (cold_max + 127u) & ~static_cast<size_t>(127u);
        };
        size_t cold_stride = compute_cold_stride();
        while (!pinned_ids.empty() && pinned_bytes + static_cast<size_t>(n_lru) * cold_stride > per_layer_budget) {
            const int pop_e = pinned_ids.back();
            pinned_ids.pop_back();
            is_pinned[pop_e] = 0u;
            pinned_bytes -= lr.exp_sizes[pop_e];
            cold_stride = compute_cold_stride();
        }
        if (cold_stride == 0) cold_stride = (max_exp_sz + 127u) & ~static_cast<size_t>(127u);
        lr.lru_slot_stride = cold_stride;
        const size_t lru_bytes = static_cast<size_t>(n_lru) * lr.lru_slot_stride;

        if (pinned_bytes > 0) {
            KTR_CUDA_CHECK(cudaMalloc(&lr.d_resident_blob, pinned_bytes));
            std::vector<uint8_t> h_pin(pinned_bytes);
            size_t cur = 0;
            for (int e : pinned_ids) {
                pread_exact(fd, h_pin.data() + cur, lr.exp_sizes[e], static_cast<off_t>(lr.file_offsets[e]));
                lr.d_pinned_ptrs[e] = lr.d_resident_blob + cur;
                cur += lr.exp_sizes[e];
            }
            KTR_CUDA_CHECK(cudaMemcpy(lr.d_resident_blob, h_pin.data(), pinned_bytes, cudaMemcpyHostToDevice));
        }
        KTR_CUDA_CHECK(cudaMalloc(&lr.d_lru_pool, lru_bytes));
        lr.n_lru_slots = n_lru;
        lr.slot_of_expert.assign(hdr.n_experts, -1);
        lr.expert_of_slot.assign(n_lru, -1);
        lr.slot_refbit.assign(n_lru, 0u);
        if (il == 0 || il == st.expected_layers - 1) {
            std::fprintf(stderr,
                         "[KISN_TRELLIS_V2] L%02d -> GPU %d | Hybrid pinned=%zu/%d (%.2f GiB) + LRU=%d slots x %.2f MiB (%.2f GiB)\n",
                         il, dev_id, pinned_ids.size(), hdr.n_experts,
                         static_cast<double>(pinned_bytes) / (1024.0 * 1024.0 * 1024.0),
                         n_lru, static_cast<double>(lr.lru_slot_stride) / (1024.0 * 1024.0),
                         static_cast<double>(lru_bytes) / (1024.0 * 1024.0 * 1024.0));
        }
    }
    lr.loaded.store(true, std::memory_order_release);
}

inline uint8_t* resolve_expert_ptr_locked(
    LayerRuntime& lr,
    PerDeviceScratch& ds,
    int e_id,
    const std::vector<uint8_t>& chunk_locked_slots,
    cudaStream_t st) {
    auto& gst = state();
    gst.stat_total_evals.fetch_add(1, std::memory_order_relaxed);
    if (lr.d_pinned_ptrs[e_id] != nullptr) {
        return lr.d_pinned_ptrs[e_id];
    }
    int32_t sl = lr.slot_of_expert[e_id];
    if (sl >= 0) {
        lr.slot_refbit[sl] = 1u;
        return lr.d_lru_pool + static_cast<size_t>(sl) * lr.lru_slot_stride;
    }
    // CLOCK-LRU 置換 (同一チャンクで使用中のスロットは絶対に退去させない)
    int guard = 0;
    while (true) {
        const int cand = lr.clock_hand;
        lr.clock_hand = (lr.clock_hand + 1) % lr.n_lru_slots;
        if (chunk_locked_slots[cand] != 0u) {
            if (++guard > lr.n_lru_slots * 4) {
                std::fprintf(stderr, "[KISN_TRELLIS_V2] LRU pool exhausted within single chunk (increase kHybridLruSlotsPerLayer)\n");
                std::abort();
            }
            continue;
        }
        if (lr.slot_refbit[cand] == 0u) {
            sl = cand;
            break;
        }
        lr.slot_refbit[cand] = 0u;
    }
    const int32_t old_e = lr.expert_of_slot[sl];
    if (old_e >= 0) lr.slot_of_expert[old_e] = -1;
    lr.expert_of_slot[sl] = e_id;
    lr.slot_of_expert[e_id] = sl;
    lr.slot_refbit[sl] = 1u;

    const size_t sz = lr.exp_sizes[e_id];
    pread_exact(lr.fd, ds.h_stage_pinned, sz, static_cast<off_t>(lr.file_offsets[e_id]));
    uint8_t* dst = lr.d_lru_pool + static_cast<size_t>(sl) * lr.lru_slot_stride;
    // 同一チャンク内で複数ミスが起きても h_stage_pinned が上書き競合しないようストリーム同期する
    KTR_CUDA_CHECK(cudaMemcpyAsync(dst, ds.h_stage_pinned, sz, cudaMemcpyHostToDevice, st));
    KTR_CUDA_CHECK(cudaStreamSynchronize(st));
    const uint64_t misses = gst.stat_ssd_misses.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t ssd_b = gst.stat_ssd_bytes.fetch_add(sz, std::memory_order_relaxed) + sz;
    if (gst.log_stats && (misses % 256 == 0)) {
        const uint64_t ev = gst.stat_total_evals.load(std::memory_order_relaxed);
        const double hit_pct = (ev > 0) ? (100.0 * static_cast<double>(ev - misses) / static_cast<double>(ev)) : 100.0;
        std::fprintf(stderr, "[KISN_TRELLIS_V2] stats: evals=%llu misses=%llu hit=%.3f%% ssd_read=%.2f GiB\n",
                     static_cast<unsigned long long>(ev), static_cast<unsigned long long>(misses),
                     hit_pct, static_cast<double>(ssd_b) / (1024.0 * 1024.0 * 1024.0));
    }
    return dst;
}

inline void launch_layer(
    int dev_id,
    int il,
    const float* d_x,
    const int32_t* d_ids,
    float* d_out,
    int n_tokens,
    int top_k,
    float limit,
    cudaStream_t st) {
    auto& gst = state();
    LayerRuntime& lr = gst.layers[il];
    if (!lr.loaded.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(gst.mu);
        ensure_layer_loaded_locked(dev_id, il);
    }
    KTR_CUDA_CHECK(cudaSetDevice(dev_id));
    PerDeviceScratch& ds = gst.devs[dev_id];

    const int D = lr.hidden_dim;
    const int M = lr.ffn_dim;
    const int chunk_cap = lr.full_resident ? kMaxChunkTokens : std::max(1, std::min(kMaxChunkTokens, kHybridLruSlotsPerLayer / std::max(1, top_k)));

    // 高速パス: 100% Zero-SSD 常駐モード (4x V100 32GB / 専用 DGX Spark)
    // CPU 同期 0 回・D2H/H2D コピー 0 回・CUDA Graph 完全キャプチャ対応
    if (lr.full_resident) {
        for (int t0 = 0; t0 < n_tokens; t0 += chunk_cap) {
            const int tc = std::min(chunk_cap, n_tokens - t0);
            const int n_pairs = tc * top_k;
            const float* x_chunk = d_x + static_cast<size_t>(t0) * static_cast<size_t>(D);
            const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * static_cast<size_t>(top_k);
            float* out_chunk = d_out + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * static_cast<size_t>(D);

            kisn_trellis::kernel_fwht_f32<1024><<<tc * (D / 1024), 512, 0, st>>>(x_chunk, ds.d_x_rot, D);
            kernel_build_trellis_items_gpu<<<(n_pairs + 63) / 64, 64, 0, st>>>(
                ids_chunk, lr.d_exp_ptrs_gpu, lr.d_exp_modes_gpu,
                ds.d_x_rot, ds.d_gu_out, ds.d_act_rot, out_chunk,
                ds.d_items_gu, ds.d_items_dn, n_pairs, top_k, D, M);

            const int gu_split_k = kisn_trellis::choose_trellis_split_k(
                M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs * 2);
            if (gu_split_k > 1) {
                KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_gu_out, 0, static_cast<size_t>(n_pairs * 2) * M * sizeof(float), st));
            }
            kisn_trellis::launch_trellis_batched_mixed_v2(ds.d_items_gu, n_pairs * 2, ds.luts, M, D, st);

            const int swiglu_elems = n_pairs * M;
            kisn_trellis::kernel_swiglu_clamp_f32<<<(swiglu_elems + 255) / 256, 256, 0, st>>>(
                ds.d_gu_out, ds.d_act, n_pairs, M, limit);
            kisn_trellis::kernel_fwht_f32<256><<<n_pairs * (M / 256), 128, 0, st>>>(ds.d_act, ds.d_act_rot, M);

            const int dn_split_k = kisn_trellis::choose_trellis_split_k(
                D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs);
            if (dn_split_k > 1) {
                KTR_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(n_pairs) * D * sizeof(float), st));
            }
            kisn_trellis::launch_trellis_batched_mixed_v2(ds.d_items_dn, n_pairs, ds.luts, D, M, st);
        }
        return;
    }

    for (int t0 = 0; t0 < n_tokens; t0 += chunk_cap) {
        const int tc = std::min(chunk_cap, n_tokens - t0);
        const int n_pairs = tc * top_k;
        const float* x_chunk = d_x + static_cast<size_t>(t0) * static_cast<size_t>(D);
        const int32_t* ids_chunk = d_ids + static_cast<size_t>(t0) * static_cast<size_t>(top_k);
        float* out_chunk = d_out + static_cast<size_t>(t0) * static_cast<size_t>(top_k) * static_cast<size_t>(D);

        // 1. 入力 X を FWHT1024 直交回転 (GPU 側で H2D ルータ ID 取得と重畳)
        kisn_trellis::kernel_fwht_f32<1024><<<tc * (D / 1024), 512, 0, st>>>(x_chunk, ds.d_x_rot, D);
        KTR_CUDA_CHECK(cudaMemcpyAsync(ds.h_ids_pinned, ids_chunk,
                                       static_cast<size_t>(n_pairs) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        KTR_CUDA_CHECK(cudaStreamSynchronize(st));

        // 2. チャンク内全エキスパートを解決 (LRU モード時はチャンク内スロットを先ロック)
        std::vector<uint8_t*> exp_ptrs(n_pairs);
        {
            std::lock_guard<std::mutex> lk(gst.mu);
            std::vector<uint8_t> locked_slots(static_cast<size_t>(std::max(1, lr.n_lru_slots)), 0u);
            if (!lr.full_resident) {
                for (int p = 0; p < n_pairs; ++p) {
                    const int e = ds.h_ids_pinned[p];
                    if (lr.d_pinned_ptrs[e] == nullptr && lr.slot_of_expert[e] >= 0) {
                        locked_slots[lr.slot_of_expert[e]] = 1u;
                    }
                }
            }
            for (int p = 0; p < n_pairs; ++p) {
                const int e = ds.h_ids_pinned[p];
                exp_ptrs[p] = resolve_expert_ptr_locked(lr, ds, e, locked_slots, st);
                if (!lr.full_resident && lr.d_pinned_ptrs[e] == nullptr && lr.slot_of_expert[e] >= 0) {
                    locked_slots[lr.slot_of_expert[e]] = 1u;
                }
            }
        }

        // 3. W1/W3 (2 * n_pairs 個) 異種レートバッチ GEMV
        const int gu_split_k = kisn_trellis::choose_trellis_split_k(
            M / kisn_trellis::kStripRows, (D / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs * 2);
        if (gu_split_k > 1) {
            KTR_CUDA_CHECK(cudaMemsetAsync(ds.d_gu_out, 0, static_cast<size_t>(n_pairs * 2) * M * sizeof(float), st));
        }
        for (int p = 0; p < n_pairs; ++p) {
            const int tok = p / top_k;
            const int e = ds.h_ids_pinned[p];
            const uint8_t md = lr.modes[e];
            const auto lay_gu = kisn_trellis::make_matrix_layout(M, D, md);
            const float* x_ptr = ds.d_x_rot + static_cast<size_t>(tok) * static_cast<size_t>(D);
            ds.h_items_gu_pinned[p * 2 + 0] = {
                x_ptr, exp_ptrs[p], ds.d_gu_out + static_cast<size_t>(p * 2 + 0) * static_cast<size_t>(M),
                static_cast<uint32_t>(lay_gu.words_offset), md, static_cast<uint8_t>(lay_gu.words_per_strip)};
            ds.h_items_gu_pinned[p * 2 + 1] = {
                x_ptr, exp_ptrs[p] + lay_gu.total_bytes,
                ds.d_gu_out + static_cast<size_t>(p * 2 + 1) * static_cast<size_t>(M),
                static_cast<uint32_t>(lay_gu.words_offset), md, static_cast<uint8_t>(lay_gu.words_per_strip)};
        }
        KTR_CUDA_CHECK(cudaMemcpyAsync(ds.d_items_gu, ds.h_items_gu_pinned,
                                       static_cast<size_t>(n_pairs * 2) * sizeof(kisn_trellis::TrellisBatchItem),
                                       cudaMemcpyHostToDevice, st));
        kisn_trellis::launch_trellis_batched_mixed_v2(ds.d_items_gu, n_pairs * 2, ds.luts, M, D, st);

        // 4. SwiGLU + 公式クランプ -> FWHT256 回転
        const int swiglu_elems = n_pairs * M;
        kisn_trellis::kernel_swiglu_clamp_f32<<<(swiglu_elems + 255) / 256, 256, 0, st>>>(
            ds.d_gu_out, ds.d_act, n_pairs, M, limit);
        kisn_trellis::kernel_fwht_f32<256><<<n_pairs * (M / 256), 128, 0, st>>>(ds.d_act, ds.d_act_rot, M);

        // 5. W2 (n_pairs 個) 異種レートバッチ GEMV -> out_chunk
        const int dn_split_k = kisn_trellis::choose_trellis_split_k(
            D / kisn_trellis::kStripRows, (M / kisn_trellis::kVDimUnified) / kisn_trellis::kWarpSize, n_pairs);
        if (dn_split_k > 1) {
            KTR_CUDA_CHECK(cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(n_pairs) * D * sizeof(float), st));
        }
        for (int p = 0; p < n_pairs; ++p) {
            const int e = ds.h_ids_pinned[p];
            const uint8_t md = lr.modes[e];
            const auto lay_gu = kisn_trellis::make_matrix_layout(M, D, md);
            const auto lay_dn = kisn_trellis::make_matrix_layout(D, M, md);
            ds.h_items_dn_pinned[p] = {
                ds.d_act_rot + static_cast<size_t>(p) * static_cast<size_t>(M),
                exp_ptrs[p] + 2 * lay_gu.total_bytes,
                out_chunk + static_cast<size_t>(p) * static_cast<size_t>(D),
                static_cast<uint32_t>(lay_dn.words_offset), md, static_cast<uint8_t>(lay_dn.words_per_strip)};
        }
        KTR_CUDA_CHECK(cudaMemcpyAsync(ds.d_items_dn, ds.h_items_dn_pinned,
                                       static_cast<size_t>(n_pairs) * sizeof(kisn_trellis::TrellisBatchItem),
                                       cudaMemcpyHostToDevice, st));
        kisn_trellis::launch_trellis_batched_mixed_v2(ds.d_items_dn, n_pairs, ds.luts, D, M, st);
    }
}

}  // namespace kisn_trellis_rt
