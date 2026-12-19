// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __FLM_AIE2_GEMM_HPP__
#define __FLM_AIE2_GEMM_HPP__

/// \file aie2_gemm.hpp
/// \brief Model-agnostic 16-core AIE2 (NPU1) BF16->FP32 tiled GEMM engine.
///
/// Computes Y[M, N] = bf16(X[M, K] @ B[N, K]^T) for arbitrary positive (M, K, N),
/// decomposing matrices across up to five compiled NPU1 overlays in `xclbins_aie2/` with
/// automatic tail zero-padding, valid-column output masking, double-buffered asynchronous
/// XRT execution, and FP32 K-tile accumulation.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FLM_AIE2_GEMM_HIDDEN __attribute__((visibility("hidden")))
#else
#define FLM_AIE2_GEMM_HIDDEN
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && \
    (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64)) && !defined(_WIN32)
#define FLM_AIE2_GEMM_HAS_RUNTIME_BF16 1
#else
#define FLM_AIE2_GEMM_HAS_RUNTIME_BF16 0
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if !defined(_WIN32) && !defined(FLM_USE_HRX) && !defined(FLM_AIE2_CPU_ONLY)
#define FLM_AIE2_HAS_XRT 1
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#else
#define FLM_AIE2_HAS_XRT 0
#endif

namespace flm {
namespace aie2 {

constexpr int kTileUnitK = 512;
constexpr int kTileUnitN = 512;
constexpr int kLargeTileK = 2048;
constexpr int kLargeTileN = 2048;

struct OverlayShape {
    int M = 0;
    int K = 0;
    int N = 0;
    double est_ms = 1.0;
};

struct TileJob {
    int overlay_idx = -1;
    int m0 = 0;
    int m_valid = 0;
    int k0 = 0;
    int k_valid = 0;
    int n0 = 0;
    int n_valid = 0;
    int k_len = 0;
    int n_len = 0;
};

struct GemmStats {
    uint64_t calls = 0;
    uint64_t dispatches = 0;
    uint64_t overlay_batches = 0;
    uint64_t a_uploads = 0;
    double total_flops = 0.0;
    double total_ms = 0.0;
    double wait_ms = 0.0;
    double prep_ms = 0.0;

    void reset() {
        *this = {};
    }
};

/// \brief Canonical catalog of compiled 16-core AIE2 overlays.
/// Index 0 (`128x512x512`) is the mandatory universal base tile; remaining entries are
/// opportunistic high-throughput tiles loaded in priority order as hw_context slots permit.
/// The three M=256 tiles (`256x2048x2048`, `256x2048x512`, `256x512x2048`) precede
/// `128x2048x2048` so 4-overlay chat budgets (4 GEMM + 1 Q4MV + 1 spare slot <= 6) retain both
/// N-tail and K-tail high-throughput overlays for non-2048-multiple dims (e.g. K=1024, 3072, 7680, 11008).
inline std::vector<OverlayShape> default_overlay_catalog() {
    return {
        {128, 512, 512, 0.171},
        {256, 2048, 2048, 0.971},
        {256, 2048, 512, 0.337},
        {256, 512, 2048, 0.347},
        {128, 2048, 2048, 0.616},
    };
}

/// \brief Filter the overlay catalog to tiles useful for a model's maximum projection (max_k, max_n).
/// Index 0 (`128x512x512`) is always kept. Optional overlays whose tile K exceeds max_k (when
/// max_k > 0) or tile N exceeds max_n (when max_n > 0) beyond the base tile are skipped, conserving
/// amdxdna hw_context slots (6 per device on AIE2) when multiple engines are co-loaded.
/// When `prefer_large_first` is true, large high-throughput tiles are prioritized ahead of the
/// base tile (`128x512x512`), which stays at the end as a fallback.
inline std::vector<OverlayShape> select_overlays_for_dims(int max_k, int max_n, bool prefer_large_first = false) {
    const auto catalog = default_overlay_catalog();
    std::vector<OverlayShape> selected;
    if (catalog.empty()) {
        return selected;
    }
    const auto& base = catalog[0];
    selected.push_back(base);
    for (size_t i = 1; i < catalog.size(); ++i) {
        const auto& s = catalog[i];
        const bool k_ok = (max_k <= 0) || (s.K <= max_k) || (s.K <= base.K);
        const bool n_ok = (max_n <= 0) || (s.N <= max_n) || (s.N <= base.N);
        if (k_ok && n_ok) {
            selected.push_back(s);
        }
    }
    if (prefer_large_first && selected.size() > 1) {
        std::rotate(selected.begin(), selected.begin() + 1, selected.end());
    }
    return selected;
}

inline std::string overlay_stem(const OverlayShape& s) {
    return "gemm_bf16_" + std::to_string(s.M) + "x" + std::to_string(s.K) + "x" + std::to_string(s.N);
}

/// \brief Locate the `xclbins_aie2` overlay directory relative to `exec_path`.
inline std::string resolve_overlay_dir(const std::string& exec_path) {
    std::error_code ec;
    const std::filesystem::path base(exec_path);
    const std::filesystem::path direct = base / "xclbins_aie2";
    if (!exec_path.empty() && std::filesystem::is_directory(direct, ec)) {
        return direct.string();
    }
    if (const char* env_xcl = std::getenv("FLM_XCLBIN_PATH"); env_xcl && env_xcl[0] != '\0') {
        std::string raw(env_xcl);
        while (raw.size() > 1 && (raw.back() == '/' || raw.back() == '\\')) {
            raw.pop_back();
        }
        const std::filesystem::path env_p(raw);
        if (env_p.filename() == "xclbins_aie2" && std::filesystem::is_directory(env_p, ec)) {
            return env_p.string();
        }
        const std::filesystem::path env_dir = env_p / "xclbins_aie2";
        if (std::filesystem::is_directory(env_dir, ec)) {
            return env_dir.string();
        }
    }
    const std::filesystem::path xcl_p = base / "xclbins";
    const std::filesystem::path canon_xcl = std::filesystem::weakly_canonical(xcl_p, ec);
    const std::vector<std::filesystem::path> candidates = {
        ec ? std::filesystem::path() : (canon_xcl.parent_path() / "xclbins_aie2"),
        base / ".." / "share" / "flm" / "xclbins_aie2",
        base / ".." / "xclbins_aie2",
    };
    for (const auto& c : candidates) {
        if (!c.empty() && std::filesystem::is_directory(c, ec)) {
            return c.string();
        }
    }
#if defined(__linux__)
    // Out-of-tree AIE2 builds stage xclbins_aie2 next to the binary without copying the larger
    // AIE2P xclbins tree; recover exe-relative overlays even if find_xclbin_path() returned an
    // unrelated system xclbins prefix lacking xclbins_aie2.
    const std::filesystem::path self_exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && self_exe.has_parent_path()) {
        const std::filesystem::path exe_dir = self_exe.parent_path();
        const std::filesystem::path exe_candidates[] = {
            exe_dir / "xclbins_aie2",
            exe_dir / ".." / "share" / "flm" / "xclbins_aie2",
        };
        for (const auto& c : exe_candidates) {
            if (std::filesystem::is_directory(c, ec)) {
                return c.string();
            }
        }
    }
#endif
    return direct.string();
}

inline uint16_t float_to_bf16_rne_scalar(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_float_scalar(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

FLM_AIE2_GEMM_HIDDEN inline bool gemm_has_avx512_bf16() {
    static const bool has = []() -> bool {
#if FLM_AIE2_GEMM_HAS_RUNTIME_BF16
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512bf16") != 0;
#else
        return false;
#endif
    }();
    return has;
}

#if FLM_AIE2_GEMM_HAS_RUNTIME_BF16
FLM_AIE2_GEMM_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void convert_fp32_to_bf16_row_avx512bf16(uint16_t* dst, const float* src, int count) {
    int i = 0;
    for (; i + 32 <= count; i += 32) {
        const __m512 f0 = _mm512_loadu_ps(src + i);
        const __m512 f1 = _mm512_loadu_ps(src + i + 16);
        const __m512bh b = _mm512_cvtne2ps_pbh(f1, f0);
        __m512i bi;
        std::memcpy(&bi, &b, sizeof(bi));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), bi);
    }
    for (; i + 16 <= count; i += 16) {
        const __m512 f0 = _mm512_loadu_ps(src + i);
        const __m256bh b = _mm512_cvtneps_pbh(f0);
        __m256i bi;
        std::memcpy(&bi, &b, sizeof(bi));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), bi);
    }
    for (; i < count; ++i) {
        dst[i] = float_to_bf16_rne_scalar(src[i]);
    }
}

FLM_AIE2_GEMM_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void accum_and_convert_fp32_to_bf16_row_avx512bf16(uint16_t* dst,
                                                          const float* acc,
                                                          const float* src,
                                                          int count) {
    int i = 0;
    for (; i + 32 <= count; i += 32) {
        const __m512 s0 = _mm512_add_ps(_mm512_loadu_ps(acc + i), _mm512_loadu_ps(src + i));
        const __m512 s1 = _mm512_add_ps(_mm512_loadu_ps(acc + i + 16), _mm512_loadu_ps(src + i + 16));
        const __m512bh b = _mm512_cvtne2ps_pbh(s1, s0);
        __m512i bi;
        std::memcpy(&bi, &b, sizeof(bi));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), bi);
    }
    for (; i + 16 <= count; i += 16) {
        const __m512 s0 = _mm512_add_ps(_mm512_loadu_ps(acc + i), _mm512_loadu_ps(src + i));
        const __m256bh b = _mm512_cvtneps_pbh(s0);
        __m256i bi;
        std::memcpy(&bi, &b, sizeof(bi));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), bi);
    }
    for (; i < count; ++i) {
        dst[i] = float_to_bf16_rne_scalar(acc[i] + src[i]);
    }
}
#endif

inline void convert_fp32_to_bf16_row(uint16_t* dst, const float* src, int count) {
#if FLM_AIE2_GEMM_HAS_RUNTIME_BF16
    if (gemm_has_avx512_bf16()) {
        convert_fp32_to_bf16_row_avx512bf16(dst, src, count);
        return;
    }
#endif
    int i = 0;
#if defined(__AVX512F__)
    const __m512i bias_base = _mm512_set1_epi32(0x7FFF);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000);
    const __m512i qnan_bit = _mm512_set1_epi32(0x0040);
    for (; i + 16 <= count; i += 16) {
        __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
        __mmask16 is_nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, abs_mask), inf_bits);
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
        __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(bias_base, lsb)), 16);
        __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(u, 16), qnan_bit);
        __m512i res = _mm512_mask_blend_epi32(is_nan, rounded, nan_val);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm512_cvtepi32_epi16(res));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = float_to_bf16_rne_scalar(src[i]);
    }
}

inline void accum_and_convert_fp32_to_bf16_row(uint16_t* dst, const float* acc, const float* src, int count) {
#if FLM_AIE2_GEMM_HAS_RUNTIME_BF16
    if (gemm_has_avx512_bf16()) {
        accum_and_convert_fp32_to_bf16_row_avx512bf16(dst, acc, src, count);
        return;
    }
#endif
    int i = 0;
#if defined(__AVX512F__)
    const __m512i bias_base = _mm512_set1_epi32(0x7FFF);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000);
    const __m512i qnan_bit = _mm512_set1_epi32(0x0040);
    for (; i + 16 <= count; i += 16) {
        const __m512 sum = _mm512_add_ps(_mm512_loadu_ps(acc + i), _mm512_loadu_ps(src + i));
        __m512i u = _mm512_castps_si512(sum);
        __mmask16 is_nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, abs_mask), inf_bits);
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
        __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(bias_base, lsb)), 16);
        __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(u, 16), qnan_bit);
        __m512i res = _mm512_mask_blend_epi32(is_nan, rounded, nan_val);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm512_cvtepi32_epi16(res));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = float_to_bf16_rne_scalar(acc[i] + src[i]);
    }
}

/// \brief Per-job K-reduction role for zero-memset / fused final-K BF16 conversion.
enum class KTileRole : uint8_t {
    Direct,      ///< Single K-tile covering all K: convert FP32 -> BF16 directly into Y.
    First,       ///< First K-tile of a non-overlapping (m,n) rectangle: memcpy into accum_buf_.
    Middle,      ///< Intermediate K-tile: accumulate into accum_buf_.
    Last,        ///< Final K-tile of a non-overlapping (m,n) rectangle: fused add + BF16 store into Y.
    AccumLegacy, ///< Fallback when mixed overlays split (m,n) rectangles across K: needs memset + final pass.
};

/// \brief Assign per-job K-reduction roles. Returns true when fused zero-memset mode is active
/// (no memset of accum_buf_ and no post-loop FP32->BF16 pass required).
inline bool plan_k_tile_roles(const std::vector<TileJob>& jobs, int K, std::vector<KTileRole>& roles) {
    roles.assign(jobs.size(), KTileRole::Direct);
    if (jobs.empty()) return true;
    bool needs_k_accum = false;
    for (const auto& j : jobs) {
        if (j.k_valid < K) {
            needs_k_accum = true;
            break;
        }
    }
    if (!needs_k_accum) {
        return true;
    }

    // Group jobs by exact output rectangle (m0, m_valid, n0, n_valid).
    // By plan_gemm_tiles' exact-cover invariant, if every rectangle group sums k_valid == K,
    // no two distinct rectangles can overlap on any (m, n) coordinate.
    struct RectKey {
        int m0, mv, n0, nv;
        size_t job_idx;
        bool operator<(const RectKey& o) const {
            return std::tie(m0, mv, n0, nv, job_idx) < std::tie(o.m0, o.mv, o.n0, o.nv, o.job_idx);
        }
        bool same_rect(const RectKey& o) const {
            return m0 == o.m0 && mv == o.mv && n0 == o.n0 && nv == o.nv;
        }
    };
    std::vector<RectKey> keys;
    keys.reserve(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
        keys.push_back(RectKey{jobs[i].m0, jobs[i].m_valid, jobs[i].n0, jobs[i].n_valid, i});
    }
    std::sort(keys.begin(), keys.end());

    size_t g0 = 0;
    while (g0 < keys.size()) {
        size_t g1 = g0 + 1;
        int64_t k_sum = jobs[keys[g0].job_idx].k_valid;
        while (g1 < keys.size() && keys[g0].same_rect(keys[g1])) {
            k_sum += jobs[keys[g1].job_idx].k_valid;
            ++g1;
        }
        if (k_sum != static_cast<int64_t>(K)) {
            roles.assign(jobs.size(), KTileRole::AccumLegacy);
            return false;
        }
        const size_t cnt = g1 - g0;
        if (cnt == 1) {
            roles[keys[g0].job_idx] = KTileRole::Direct;
        } else {
            roles[keys[g0].job_idx] = KTileRole::First;
            for (size_t k = g0 + 1; k + 1 < g1; ++k) {
                roles[keys[k].job_idx] = KTileRole::Middle;
            }
            roles[keys[g1 - 1].job_idx] = KTileRole::Last;
        }
        g0 = g1;
    }
    return true;
}

inline void accum_fp32_row(float* dst, const float* src, int count) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= count; i += 16) {
        __m512 a = _mm512_loadu_ps(dst + i);
        __m512 b = _mm512_loadu_ps(src + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(a, b));
    }
#endif
    for (; i < count; ++i) {
        dst[i] += src[i];
    }
}

/// \brief Pure deterministic tile planner: decomposes arbitrary positive (M, K, N) into overlay dispatches.
///
/// Guarantees every (m, k, n) coordinate in [0, M) x [0, K) x [0, N) is covered exactly once.
/// Exact non-padded tiles are preferred when estimated latency is comparable, while padded larger
/// overlays are chosen when cheaper than fragmented multi-dispatch tilings. Returns an empty vector
/// if dimensions are non-positive or no valid tiling exists.
inline std::vector<TileJob> plan_gemm_tiles(
    int M, int K, int N, const std::vector<OverlayShape>& overlays) {
    std::vector<TileJob> jobs;
    if (M <= 0 || K <= 0 || N <= 0 || overlays.empty()) {
        return jobs;
    }

    bool has_m256 = false;
    for (const auto& ov : overlays) {
        if (ov.M >= 256) {
            has_m256 = true;
            break;
        }
    }

    // Partition K and N into coarse <= 2048 blocks so intermediate dimensions like 1024
    // can be evaluated as a unit against padded 2048-wide overlays instead of fragmenting
    // into 128x512x512 tiles.
    auto partition_dim = [](int dim, int large_unit) {
        std::vector<std::pair<int, int>> blocks;
        for (int64_t pos = 0; pos < static_cast<int64_t>(dim); pos += large_unit) {
            const int cur = static_cast<int>(pos);
            blocks.emplace_back(cur, std::min(large_unit, dim - cur));
        }
        return blocks;
    };

    const auto k_blocks = partition_dim(K, kLargeTileK);
    const auto n_blocks = partition_dim(N, kLargeTileN);

    // Partition M into 256-row strips (when M > 128 and an M=256 overlay exists) and <=128-row tail.
    // When M > 256 with an M=256 overlay, keep the final partial strip (even when rem_m <= 128) on
    // the same M=256 overlay selection so multi-strip B-tile locality is preserved across the entire
    // matrix without re-dequantizing weights or switching XRT hw_contexts for the tail strip.
    const bool uniform_m256 = has_m256 && M > 256;
    for (int m0 = 0; m0 < M;) {
        const int rem_m = M - m0;
        const int strip_m = (uniform_m256 || (has_m256 && rem_m > 128))
            ? std::min(256, rem_m) : std::min(128, rem_m);
        const int cost_m = uniform_m256 ? 256 : strip_m;

        std::vector<TileJob> strip_jobs;
        int primary_oi = -1;
        for (const auto& [k0, k_blk] : k_blocks) {
            for (const auto& [n0, n_blk] : n_blocks) {
                int best_idx = -1;
                double best_cost = 0.0;
                for (int oi = 0; oi < static_cast<int>(overlays.size()); ++oi) {
                    const auto& ov = overlays[oi];
                    uint64_t est_bits = 0;
                    std::memcpy(&est_bits, &ov.est_ms, sizeof(est_bits));
                    const bool est_finite = ((est_bits >> 52) & 0x7FFull) != 0x7FFull;
                    if (ov.M <= 0 || ov.K <= 0 || ov.N <= 0 || !est_finite || !(ov.est_ms > 0.0)) {
                        continue;
                    }
                    const int64_t k_iters = (static_cast<int64_t>(k_blk) + ov.K - 1) / ov.K;
                    const int64_t n_iters = (static_cast<int64_t>(n_blk) + ov.N - 1) / ov.N;
                    const int64_t m_iters = (static_cast<int64_t>(cost_m) + ov.M - 1) / ov.M;
                    const bool kn_padded = ((k_blk % ov.K) != 0) || ((n_blk % ov.N) != 0);
                    // Account for real AIE2 host/runtime costs alongside raw NPU kernel time:
                    // 1) Mild tie-break (3%) favoring exact tiles when costs are virtually equal.
                    // 2) Extra FP32 c_bo FROM_DEVICE CLFLUSH + accum_buf_ RMW per additional K-tile
                    //    within a block (~0.10 ms per MiB of FP32 c_bo: +0.20 ms for 256x2048).
                    // 3) Amortized XRT hw_context switch cost (~0.16 ms/block) when mixing a second
                    //    overlay alongside the strip's primary overlay.
                    const double pad_factor = kn_padded ? 1.03 : 1.0;
                    const double c_bo_mb =
                        (static_cast<double>(ov.M) * static_cast<double>(ov.N) * 4.0) / (1024.0 * 1024.0);
                    const double extra_k_cbo_ms =
                        static_cast<double>(k_iters - 1) * static_cast<double>(m_iters * n_iters) * (0.10 * c_bo_mb);
                    const double ctx_switch_ms = (primary_oi >= 0 && oi != primary_oi) ? 0.16 : 0.0;
                    const double cost = static_cast<double>(m_iters) * static_cast<double>(k_iters) *
                                        static_cast<double>(n_iters) * ov.est_ms * pad_factor +
                                        extra_k_cbo_ms + ctx_switch_ms;
                    if (best_idx < 0 || cost < best_cost) {
                        best_cost = cost;
                        best_idx = oi;
                    }
                }
                if (best_idx < 0) {
                    return {};
                }
                if (primary_oi < 0) {
                    primary_oi = best_idx;
                }
                const auto& ov = overlays[best_idx];
                for (int64_t dm = 0; dm < strip_m; dm += ov.M) {
                    const int mv = static_cast<int>(std::min<int64_t>(ov.M, strip_m - dm));
                    for (int64_t dk = 0; dk < k_blk; dk += ov.K) {
                        const int kv = static_cast<int>(std::min<int64_t>(ov.K, k_blk - dk));
                        for (int64_t dn = 0; dn < n_blk; dn += ov.N) {
                            const int nv = static_cast<int>(std::min<int64_t>(ov.N, n_blk - dn));
                            strip_jobs.push_back(TileJob{
                                best_idx,
                                static_cast<int>(m0 + dm),
                                mv,
                                static_cast<int>(k0 + dk),
                                kv,
                                static_cast<int>(n0 + dn),
                                nv,
                                ov.K,
                                ov.N,
                            });
                        }
                    }
                }
            }
        }

        jobs.insert(jobs.end(), strip_jobs.begin(), strip_jobs.end());
        m0 += strip_m;
    }

    // Group jobs across M-strips by (overlay_idx, k0, n0, k_valid, n_valid) so multi-strip GEMMs
    // (e.g. Whisper M=1500, LFM3 M=1024, EmbedGemma M=2048) reuse each dequantized weight tile B
    // across all M-strips on the same overlay instead of re-dequantizing B per strip.
    std::stable_sort(jobs.begin(), jobs.end(),
                     [](const TileJob& a, const TileJob& b) {
                         return std::tie(a.overlay_idx, a.k0, a.n0, a.k_valid, a.n_valid) <
                                std::tie(b.overlay_idx, b.k0, b.n0, b.k_valid, b.n_valid);
                     });

    return jobs;
}

/// \brief Callback filling a contiguous row-major BF16 weight tile B[n_tile, k_tile]
/// corresponding to rows [n0, n0 + n_tile) and columns [k0, k0 + k_tile) (512-aligned fast path).
using TileBFiller = std::function<void(uint16_t* dst, int n0, int k0, int n_tile, int k_tile)>;

/// \brief Callback filling the valid [n_valid, k_valid] submatrix into `dst` (row stride `dst_stride`),
/// corresponding to rows [n0, n0 + n_valid) and columns [k0, k0 + k_valid).
/// GemmEngine automatically zero-pads columns [k_valid, dst_stride) and rows [n_valid, n_len).
using TileBFillerStrided = std::function<void(uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid)>;

/// \brief Resolve the OpenMP worker-thread budget for GemmEngine host prep, BO sync, and epilogue.
/// Honors `FLM_AIE2_GEMM_THREADS`, falling back to `FLM_PREFILL_THREADS`, capped to `[1, 8]`
/// (and `omp_get_max_threads()` when OpenMP is enabled) so power modes (`powersaver`/`balanced`)
/// keep host CPU fan-out bounded without altering accuracy.
FLM_AIE2_GEMM_HIDDEN inline int gemm_host_threads() noexcept {
#if defined(_OPENMP)
    int limit = std::max(1, std::min(omp_get_max_threads(), 8));
#else
    int limit = 1;
#endif
    const char* env = std::getenv("FLM_AIE2_GEMM_THREADS");
    if (!env || env[0] == '\0') {
        env = std::getenv("FLM_PREFILL_THREADS");
    }
    if (env && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v > 0) {
            limit = std::max(1, std::min(v, limit));
        }
    }
    return limit;
}

/// \brief Multi-overlay asynchronous 16-core AIE2 BF16->FP32 GEMM executor.
class GemmEngine {
public:
    GemmEngine() = default;
    ~GemmEngine() = default;

    GemmEngine(const GemmEngine&) = delete;
    GemmEngine& operator=(const GemmEngine&) = delete;

    struct Projection {
        int columns;
        uint16_t* output;
        int stride;
        TileBFillerStrided fill_weights;
        // When positive, the filler accepts concurrent slices aligned to this row group.
        int weight_row_group = 0;
        int weight_threads = 0;
    };

    /// \brief RAII scope allowing consecutive GEMM calls on the same immutable input activation
    /// matrix `X[M, K]` (row stride `ldx`) — e.g. `ffn_up`/`ffn_gate` or `q_proj`/`k_proj`/`v_proj` —
    /// to reuse already-copied & cache-flushed `A` BO slots across calls without redundant memcpy/CLFLUSH.
    class SharedAGuard {
    public:
        SharedAGuard() = default;
        SharedAGuard(const SharedAGuard&) = delete;
        SharedAGuard& operator=(const SharedAGuard&) = delete;
        SharedAGuard(SharedAGuard&& o) noexcept : eng_(o.eng_) { o.eng_ = nullptr; }
        SharedAGuard& operator=(SharedAGuard&& o) noexcept {
            if (this != &o) {
                reset();
                eng_ = o.eng_;
                o.eng_ = nullptr;
            }
            return *this;
        }
        ~SharedAGuard() noexcept { reset(); }

        void reset() noexcept {
            if (eng_) {
                eng_->end_shared_a();
                eng_ = nullptr;
            }
        }

    private:
        friend class GemmEngine;
        explicit SharedAGuard(GemmEngine* eng) noexcept : eng_(eng) {}
        GemmEngine* eng_ = nullptr;
    };

    /// \brief Open a shared-input-A reuse scope for immutable `X[M, K]` (stride `ldx`) on this thread.
    /// Returns an inert guard if another shared-A scope is already active or inputs are invalid.
    [[nodiscard]] SharedAGuard share_input_a(const uint16_t* X, int M, int K, int ldx) {
#if FLM_AIE2_HAS_XRT
        if (!X || M <= 0 || K <= 0 || ldx < K) {
            return SharedAGuard{};
        }
        std::lock_guard<std::mutex> lock(mtx_);
        if (shared_a_active_ || overlays_.empty()) {
            return SharedAGuard{};
        }
        invalidate_all_a_caches_unlocked();
        shared_a_x_ = X;
        shared_a_M_ = M;
        shared_a_K_ = K;
        shared_a_ldx_ = ldx;
        shared_a_owner_ = std::this_thread::get_id();
        shared_a_active_ = true;
        return SharedAGuard(this);
#else
        (void)X; (void)M; (void)K; (void)ldx;
        return SharedAGuard{};
#endif
    }

    bool ready() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return !shapes_.empty();
    }

    size_t overlay_count() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return shapes_.size();
    }

    std::vector<OverlayShape> loaded_shapes() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return shapes_;
    }

    bool has_m256() const {
        std::lock_guard<std::mutex> lock(mtx_);
        for (const auto& s : shapes_) {
            if (s.M >= 256) return true;
        }
        return false;
    }

    bool has_m128() const {
        std::lock_guard<std::mutex> lock(mtx_);
        for (const auto& s : shapes_) {
            if (s.M == 128) return true;
        }
        return false;
    }

    GemmStats stats() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return stats_;
    }

    GemmStats stats_snapshot() const {
        return stats();
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lock(mtx_);
        stats_.reset();
    }

    bool supports_dims(int M, int K, int N) const {
        std::lock_guard<std::mutex> lock(mtx_);
        return supports_dims_unlocked(M, K, N);
    }

#if FLM_AIE2_HAS_XRT
    /// \brief Initialize overlays from `overlay_dir` sharing an existing `xrt::device*`.
    /// Optional `max_k` / `max_n` hints skip oversized overlays and `max_overlays` caps the count
    /// loaded to conserve amdxdna hw_context slots (6 per device on AIE2).
    /// When `prefer_large_first` is false (default), index 0 (`128x512x512`) is mandatory.
    /// When `prefer_large_first` is true, large tiles are attempted first and `init()` succeeds as
    /// long as at least one overlay loads (falling back down to `128x512x512`).
    bool init(xrt::device* shared_device,
              const std::string& overlay_dir,
              bool verbose = false,
              int max_k = 0,
              int max_n = 0,
              int max_overlays = 0,
              bool prefer_large_first = false) {
        std::lock_guard<std::mutex> lock(mtx_);
        shapes_.clear();
        overlays_.clear();
        stats_.reset();
        device_ = shared_device;
        if (!device_ || overlay_dir.empty()) {
            return false;
        }

        const bool require_first = !prefer_large_first;
        const auto catalog = select_overlays_for_dims(max_k, max_n, prefer_large_first);
        for (size_t i = 0; i < catalog.size(); ++i) {
            if (max_overlays > 0 && static_cast<int>(shapes_.size()) >= max_overlays) {
                break;
            }
            const auto& shape = catalog[i];
            const std::string stem = overlay_stem(shape);
            const std::filesystem::path xclbin_p = std::filesystem::path(overlay_dir) / (stem + ".xclbin");
            const std::filesystem::path insts_p = std::filesystem::path(overlay_dir) / (stem + ".bin");
            if (!std::filesystem::exists(xclbin_p) || !std::filesystem::exists(insts_p)) {
                if (require_first && i == 0) {
                    return false;
                }
                continue;
            }
            try {
                auto rt = std::make_unique<OverlayRuntime>();
                rt->shape = shape;
                if (!load_overlay(*rt, xclbin_p, insts_p)) {
                    if (require_first && i == 0) {
                        shapes_.clear();
                        overlays_.clear();
                        return false;
                    }
                    continue;
                }
                shapes_.push_back(shape);
                overlays_.push_back(std::move(rt));
            } catch (const std::exception& e) {
                if (verbose) {
                    std::fprintf(stderr, "[aie2_gemm] skipping optional overlay %s: %s\n",
                                 stem.c_str(), e.what());
                }
                if (require_first && i == 0) {
                    shapes_.clear();
                    overlays_.clear();
                    return false;
                }
            }
        }
        return !shapes_.empty();
    }

    /// \brief Compute Y[M, N] = bf16(X[M, K] @ B[N, K]^T) for arbitrary positive (M, K, N)
    /// using a stride-aware tile filler.
    bool gemm_bf16_tiled(int M,
                         int K,
                         int N,
                         const uint16_t* X,
                         int ldx,
                         uint16_t* Y,
                         int ldy,
                         const TileBFillerStrided& fill_b,
                         int weight_row_group = 0,
                         int weight_threads = 0) {
        const Projection projection{N, Y, ldy, fill_b, weight_row_group, weight_threads};
        return gemm_bf16_tiled_batch(M, K, X, ldx, std::span(&projection, 1));
    }

    /// Execute the projections for one immutable X in one pipeline per overlay.
    /// Output matrices must be disjoint from X and from each other.
    bool gemm_bf16_tiled_batch(int M, int K, const uint16_t* X, int ldx,
                               std::span<const Projection> projections) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!X || ldx < K || projections.empty()) return false;
        const auto t_start = std::chrono::steady_clock::now();
        std::vector<ScheduledTile> schedule;
        std::vector<std::pair<const Projection*, size_t>> legacy_outputs;
        size_t total_accum = 0;
        double flops = 0;
        for (const auto& projection : projections) {
            const int N = projection.columns;
            if (!supports_dims_unlocked(M, K, N) || projection.stride < N ||
                !projection.output || !projection.fill_weights) return false;
            const auto jobs = plan_gemm_tiles(M, K, N, shapes_);
            if (jobs.empty()) return false;
            std::vector<KTileRole> roles;
            const bool fused_k_ok = plan_k_tile_roles(jobs, K, roles);
            const size_t accum_offset = total_accum;
            if (std::any_of(roles.begin(), roles.end(), [](KTileRole role) { return role != KTileRole::Direct; })) {
                const size_t elements = static_cast<size_t>(M) * N;
                if (elements > accum_buf_.max_size() - total_accum) return false;
                total_accum += elements;
            }
            if (!fused_k_ok) legacy_outputs.emplace_back(&projection, accum_offset);
            for (size_t j = 0; j < jobs.size(); ++j) {
                schedule.push_back({jobs[j], roles[j], &projection, accum_offset});
            }
            flops += 2.0 * M * K * N;
        }
        if (projections.size() > 1) {
            std::stable_sort(schedule.begin(), schedule.end(), [](const auto& a, const auto& b) {
                return a.job.overlay_idx < b.job.overlay_idx;
            });
        }
        if (accum_buf_.size() < total_accum) accum_buf_.resize(total_accum);
        for (const auto& [projection, offset] : legacy_outputs) {
            std::fill_n(accum_buf_.data() + offset, static_cast<size_t>(M) * projection->columns, 0.0f);
        }

        const bool reuse_a = shared_a_active_ && shared_a_owner_ == std::this_thread::get_id() &&
                             X == shared_a_x_ && M <= shared_a_M_ &&
                             K == shared_a_K_ && ldx == shared_a_ldx_;
        size_t i = 0;
        while (i < schedule.size()) {
            const int oi = schedule[i].job.overlay_idx;
            size_t j = i + 1;
            while (j < schedule.size() && schedule[j].job.overlay_idx == oi) ++j;
            if (!run_overlay_batch(*overlays_[oi], std::span(schedule).subspan(i, j - i), X, ldx, reuse_a)) {
                return false;
            }
            i = j;
        }

        for (const auto& [projection, offset] : legacy_outputs) {
            const int N = projection->columns;
#if defined(_OPENMP)
            const int nthr = gemm_host_threads();
            #pragma omp parallel for if(static_cast<size_t>(M) * static_cast<size_t>(N) >= 65536) num_threads(nthr) schedule(static)
#endif
            for (int r = 0; r < M; ++r) {
                convert_fp32_to_bf16_row(projection->output + static_cast<size_t>(r) * projection->stride,
                                         accum_buf_.data() + offset + static_cast<size_t>(r) * N, N);
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        stats_.calls += 1;
        stats_.dispatches += schedule.size();
        stats_.total_flops += flops;
        stats_.total_ms += std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return true;
    }

    /// \brief Backward-compatible 5-arg tiled GEMM wrapper for 512-aligned (K, N).
    bool gemm_bf16_tiled(int M,
                         int K,
                         int N,
                         const uint16_t* X,
                         int ldx,
                         uint16_t* Y,
                         int ldy,
                         const TileBFiller& fill_b) {
        if (!fill_b || (K % kTileUnitK) != 0 || (N % kTileUnitN) != 0) {
            return false;
        }
        return gemm_bf16_tiled(
            M, K, N, X, ldx, Y, ldy,
            TileBFillerStrided([&fill_b](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                fill_b(dst, n0, k0, n_valid, k_valid);
                if (dst_stride > k_valid) {
                    // Legacy 5-arg fillers write contiguous [n_valid, k_valid] rows; expand in-place
                    // bottom-to-top into row stride dst_stride before prepare_slot() zero-pads the tail.
                    for (int r = n_valid - 1; r >= 1; --r) {
                        std::memmove(dst + static_cast<size_t>(r) * dst_stride,
                                     dst + static_cast<size_t>(r) * k_valid,
                                     static_cast<size_t>(k_valid) * sizeof(uint16_t));
                    }
                }
            }));
    }

    /// \brief Dense BF16 convenience wrapper for arbitrary positive (M, K, N):
    /// Y[M, N] = bf16(X[M, K] @ B[N, K]^T).
    bool gemm_bf16(int M,
                   int K,
                   int N,
                   const uint16_t* X,
                   int ldx,
                   const uint16_t* B,
                   int ldb,
                   uint16_t* Y,
                   int ldy) {
        if (!B || ldb < K) {
            return false;
        }
        return gemm_bf16_tiled(
            M, K, N, X, ldx, Y, ldy,
            TileBFillerStrided([B, ldb](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                const size_t row_bytes = static_cast<size_t>(k_valid) * sizeof(uint16_t);
                const size_t total_elems = static_cast<size_t>(n_valid) * static_cast<size_t>(k_valid);
                const bool contiguous = (dst_stride == k_valid && ldb == k_valid && k0 == 0);
#if defined(_OPENMP)
                if (total_elems >= 131072u && n_valid >= 16) {
                    const int nthr = std::max(1, std::min(gemm_host_threads(), n_valid));
                    const bool nt = (total_elems >= 262144u);
                    #pragma omp parallel num_threads(nthr)
                    {
                        const int tid = omp_get_thread_num();
                        const int nt_thr = omp_get_num_threads();
                        const int r0 = (n_valid * tid) / nt_thr;
                        const int r1 = (n_valid * (tid + 1)) / nt_thr;
                        bool streamed = false;
                        if (r1 > r0) {
                            if (contiguous) {
                                streamed = copy_to_bo_bytes(
                                    dst + static_cast<size_t>(r0) * dst_stride,
                                    B + static_cast<size_t>(n0 + r0) * ldb,
                                    static_cast<size_t>(r1 - r0) * row_bytes, nt);
                            } else {
                                for (int r = r0; r < r1; ++r) {
                                    streamed |= copy_to_bo_bytes(
                                        dst + static_cast<size_t>(r) * dst_stride,
                                        B + static_cast<size_t>(n0 + r) * ldb + k0,
                                        row_bytes, nt);
                                }
                            }
                        }
                        if (streamed) {
                            sfence_nt();
                        }
                    }
                    return;
                }
#endif
                if (contiguous) {
                    if (copy_to_bo_bytes(dst, B + static_cast<size_t>(n0) * ldb,
                                         static_cast<size_t>(n_valid) * row_bytes, total_elems >= 262144u)) {
                        sfence_nt();
                    }
                } else {
                    bool streamed = false;
                    for (int r = 0; r < n_valid; ++r) {
                        streamed |= copy_to_bo_bytes(dst + static_cast<size_t>(r) * dst_stride,
                                                     B + static_cast<size_t>(n0 + r) * ldb + k0,
                                                     row_bytes, total_elems >= 262144u);
                    }
                    if (streamed) {
                        sfence_nt();
                    }
                }
            }));
    }

private:
    static constexpr int kMaxAPoolSlots = 16;

    struct ACache {
        int a_m0[kMaxAPoolSlots];
        int a_mv[kMaxAPoolSlots];
        int a_k0[kMaxAPoolSlots];
        int a_kv[kMaxAPoolSlots];
        int a_next_evict = 0;
        ACache() { reset(); }
        void reset() noexcept {
            for (int i = 0; i < kMaxAPoolSlots; ++i) {
                a_m0[i] = -1;
                a_mv[i] = -1;
                a_k0[i] = -1;
                a_kv[i] = -1;
            }
            a_next_evict = 0;
        }
    };

    struct ScheduledTile {
        TileJob job;
        KTileRole role;
        const Projection* projection;
        size_t accum_offset;
    };

    struct BCache {
        const Projection* projection[2]{};
        int b_k0[2] = {-1, -1};
        int b_kv[2] = {-1, -1};
        int b_n0[2] = {-1, -1};
        int b_nv[2] = {-1, -1};
    };

    struct OverlayRuntime {
        OverlayShape shape;
        xrt::hw_context hw_ctx;
        xrt::kernel kernel;
        xrt::bo instr_bo;
        uint32_t ninstr = 0;
        int a_pool_slots = 8;
        xrt::bo a_bo[kMaxAPoolSlots];
        xrt::bo b_bo[2];
        xrt::bo c_bo[2];
        uint16_t* a_map[kMaxAPoolSlots] = {};
        uint16_t* b_map[2] = {nullptr, nullptr};
        float* c_map[2] = {nullptr, nullptr};
        xrt::run run[2];
        int bound_a[2] = {0, 1};
        int bound_b[2] = {0, 1};
        ACache a_cache;
    };

    void invalidate_all_a_caches_unlocked() noexcept {
        for (auto& ov : overlays_) {
            if (ov) ov->a_cache.reset();
        }
    }

    void end_shared_a() noexcept {
        try {
            std::lock_guard<std::mutex> lock(mtx_);
            shared_a_active_ = false;
            shared_a_x_ = nullptr;
            shared_a_M_ = 0;
            shared_a_K_ = 0;
            shared_a_ldx_ = 0;
            invalidate_all_a_caches_unlocked();
        } catch (...) {
        }
    }

    bool load_overlay(OverlayRuntime& rt,
                      const std::filesystem::path& xclbin_p,
                      const std::filesystem::path& insts_p) {
        std::ifstream ifs(insts_p, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            return false;
        }
        const std::streamsize insts_bytes = ifs.tellg();
        if (insts_bytes <= 0 || (insts_bytes % 4) != 0) {
            return false;
        }
        ifs.seekg(0, std::ios::beg);
        std::vector<uint32_t> insts(static_cast<size_t>(insts_bytes / 4));
        if (!ifs.read(reinterpret_cast<char*>(insts.data()), insts_bytes)) {
            return false;
        }

        xrt::xclbin xb(xclbin_p.string());
        const auto uuid = device_->register_xclbin(xb);
        rt.hw_ctx = xrt::hw_context(*device_, uuid);
        rt.kernel = xrt::kernel(rt.hw_ctx, "MLIR_AIE");
        rt.ninstr = static_cast<uint32_t>(insts.size());

        rt.instr_bo = xrt::bo(*device_, static_cast<size_t>(insts_bytes),
                              xrt::bo::flags::cacheable, rt.kernel.group_id(1));
        std::memcpy(rt.instr_bo.map<void*>(), insts.data(), static_cast<size_t>(insts_bytes));
        rt.instr_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        const size_t a_bytes = static_cast<size_t>(rt.shape.M) * rt.shape.K * sizeof(uint16_t);
        const size_t b_bytes = static_cast<size_t>(rt.shape.N) * rt.shape.K * sizeof(uint16_t);
        const size_t c_bytes = static_cast<size_t>(rt.shape.M) * rt.shape.N * sizeof(float);

        // Use 16 A-pool slots for overlays up to 1 MiB/slot (all 5 compiled overlays: up to
        // 256x2048 BF16 = 1 MiB, max 16 MiB per overlay) so 9..16 M-strip GEMMs (Whisper M=1500,
        // EmbedGemma/Vision M=2048..2304, long LFM3 prefill M<=4096) retain 100% A-tile reuse
        // across N tiles instead of FIFO-thrashing an 8-slot pool.
        rt.a_pool_slots = (a_bytes <= 1024u * 1024u) ? kMaxAPoolSlots : 8;
        for (int as = 0; as < rt.a_pool_slots; ++as) {
            rt.a_bo[as] = xrt::bo(*device_, a_bytes, xrt::bo::flags::host_only, rt.kernel.group_id(3));
            rt.a_map[as] = rt.a_bo[as].map<uint16_t*>();
            std::memset(rt.a_map[as], 0, a_bytes);
            rt.a_bo[as].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }

        for (int s = 0; s < 2; ++s) {
            rt.b_bo[s] = xrt::bo(*device_, b_bytes, xrt::bo::flags::host_only, rt.kernel.group_id(4));
            rt.c_bo[s] = xrt::bo(*device_, c_bytes, xrt::bo::flags::host_only, rt.kernel.group_id(5));
            rt.b_map[s] = rt.b_bo[s].map<uint16_t*>();
            rt.c_map[s] = rt.c_bo[s].map<float*>();
            std::memset(rt.b_map[s], 0, b_bytes);
            std::memset(rt.c_map[s], 0, c_bytes);
            rt.b_bo[s].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            rt.c_bo[s].sync(XCL_BO_SYNC_BO_TO_DEVICE);

            rt.run[s] = xrt::run(rt.kernel);
            rt.run[s].set_arg(0, uint32_t{3});
            rt.run[s].set_arg(1, rt.instr_bo);
            rt.run[s].set_arg(2, rt.ninstr);
            rt.run[s].set_arg(3, rt.a_bo[s]);
            rt.run[s].set_arg(4, rt.b_bo[s]);
            rt.run[s].set_arg(5, rt.c_bo[s]);
            rt.bound_a[s] = s;
            rt.bound_b[s] = s;
        }
        return true;
    }

    static inline bool copy_to_bo_bytes(void* dst, const void* src, size_t bytes, bool allow_nt) noexcept {
#if defined(__AVX512F__)
        if (allow_nt && bytes >= 64u && (reinterpret_cast<uintptr_t>(dst) & 63u) == 0u) {
            auto* d = static_cast<uint8_t*>(dst);
            const auto* s = static_cast<const uint8_t*>(src);
            size_t off = 0;
            for (; off + 256u <= bytes; off += 256u) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off + 0),
                                    _mm512_loadu_si512(reinterpret_cast<const void*>(s + off + 0)));
                _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off + 64),
                                    _mm512_loadu_si512(reinterpret_cast<const void*>(s + off + 64)));
                _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off + 128),
                                    _mm512_loadu_si512(reinterpret_cast<const void*>(s + off + 128)));
                _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off + 192),
                                    _mm512_loadu_si512(reinterpret_cast<const void*>(s + off + 192)));
            }
            for (; off + 64u <= bytes; off += 64u) {
                _mm512_stream_si512(reinterpret_cast<__m512i*>(d + off),
                                    _mm512_loadu_si512(reinterpret_cast<const void*>(s + off)));
            }
            if (off < bytes) {
                std::memcpy(d + off, s + off, bytes - off);
            }
            return true;
        }
#else
        (void)allow_nt;
#endif
        std::memcpy(dst, src, bytes);
        return false;
    }

    static inline void sfence_nt() noexcept {
#if defined(__AVX512F__)
        _mm_sfence();
#endif
    }

    static void sync_bo_parallel(xrt::bo& bo, xclBOSyncDirection dir, size_t bytes) {
        if (bytes == 0) return;
#if defined(_OPENMP) && (defined(__x86_64__) || defined(_M_X64))
        if (bytes >= 262144u) {
            const int nthr = gemm_host_threads();
            const size_t chunk = (((bytes + static_cast<size_t>(nthr) - 1u) / static_cast<size_t>(nthr)) + 63u) & ~size_t{63};
            std::exception_ptr sync_err;
            std::mutex err_mtx;
            #pragma omp parallel for num_threads(nthr) schedule(static)
            for (int tid = 0; tid < nthr; ++tid) {
                const size_t off = static_cast<size_t>(tid) * chunk;
                if (off < bytes) {
                    const size_t len = std::min(chunk, bytes - off);
                    try {
                        bo.sync(dir, len, off);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (!sync_err) sync_err = std::current_exception();
                    }
                }
            }
            if (sync_err) {
                std::rethrow_exception(sync_err);
            }
            return;
        }
#endif
        bo.sync(dir, bytes, 0);
    }

    static void upload_weights(xrt::bo& bo, uint16_t* dst, const ScheduledTile& tile) {
        const auto& job = tile.job;
        const size_t row_bytes = static_cast<size_t>(job.k_len) * sizeof(uint16_t);
        const size_t pad_bytes = static_cast<size_t>(job.k_len - job.k_valid) * sizeof(uint16_t);
        const auto fill_rows = [&](int first, int count) {
            uint16_t* rows = dst + static_cast<size_t>(first) * job.k_len;
            tile.projection->fill_weights(rows, job.k_len, job.n0 + first, job.k0, count, job.k_valid);
            if (pad_bytes != 0) {
                for (int r = 0; r < count; ++r) {
                    std::memset(rows + static_cast<size_t>(r) * job.k_len + job.k_valid, 0, pad_bytes);
                }
            }
        };

#if defined(_OPENMP) && (defined(__x86_64__) || defined(_M_X64))
        const int group = tile.projection->weight_row_group;
        if (group > 0 && job.n_valid % group == 0 && row_bytes % 64 == 0) {
            const int groups = job.n_valid / group;
            const int requested = tile.projection->weight_threads;
            const int max_thr = gemm_host_threads();
            const int workers = std::max(1, std::min({requested > 0 ? requested : max_thr, max_thr, groups}));
            std::exception_ptr error;
            std::mutex error_mutex;
            #pragma omp parallel num_threads(workers)
            {
                const int tid = omp_get_thread_num();
                const int threads = omp_get_num_threads();
                const int first = (groups * tid / threads) * group;
                const int last = (groups * (tid + 1) / threads) * group;
                try {
                    fill_rows(first, last - first);
                    // The filler completes its stores before the worker flushes its own cache lines.
                    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (last - first) * row_bytes, first * row_bytes);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error) error = std::current_exception();
                }
            }
            if (error) std::rethrow_exception(error);
            return;
        }
#endif
        fill_rows(0, job.n_valid);
        // Padding past n_valid only contributes to output columns the caller never reads.
        sync_bo_parallel(bo, XCL_BO_SYNC_BO_TO_DEVICE, job.n_valid * row_bytes);
    }

    std::pair<int, int> prepare_slot(OverlayRuntime& rt,
                                     int slot,
                                     const ScheduledTile& tile,
                                     ACache& a_cache,
                                     BCache& b_cache,
                                     int in_flight_a,
                                     int in_flight_b,
                                     const uint16_t* X,
                                     int ldx) {
        const auto& job = tile.job;
        const auto t0 = std::chrono::steady_clock::now();

        const int a_slots = rt.a_pool_slots;
        int target_a = -1;
        for (int as = 0; as < a_slots; ++as) {
            if (a_cache.a_m0[as] == job.m0 && a_cache.a_mv[as] == job.m_valid &&
                a_cache.a_k0[as] == job.k0 && a_cache.a_kv[as] == job.k_valid) {
                target_a = as;
                break;
            }
        }
        if (target_a < 0) {
            target_a = a_cache.a_next_evict;
            if (target_a == in_flight_a) {
                target_a = (target_a + 1) % a_slots;
            }
            a_cache.a_next_evict = (target_a + 1) % a_slots;
            a_cache.a_m0[target_a] = -1;
            uint16_t* a_dst = rt.a_map[target_a];
            const size_t valid_a_bytes =
                static_cast<size_t>(job.m_valid) * static_cast<size_t>(job.k_len) * sizeof(uint16_t);
            const size_t a_row_bytes = static_cast<size_t>(job.k_len) * sizeof(uint16_t);
            const size_t copy_bytes = static_cast<size_t>(job.k_valid) * sizeof(uint16_t);
            const size_t pad_bytes = static_cast<size_t>(job.k_len - job.k_valid) * sizeof(uint16_t);
#if defined(_OPENMP) && (defined(__x86_64__) || defined(_M_X64))
            if (valid_a_bytes >= 262144u && job.m_valid >= 16 && (a_row_bytes & 63u) == 0u) {
                const int nthr = std::max(1, std::min(gemm_host_threads(), job.m_valid));
                const bool contiguous = (job.k_valid == job.k_len && ldx == job.k_len && job.k0 == 0);
                std::exception_ptr sync_err;
                std::mutex err_mtx;
                #pragma omp parallel num_threads(nthr)
                {
                    const int tid = omp_get_thread_num();
                    const int nt = omp_get_num_threads();
                    const int r0 = (job.m_valid * tid) / nt;
                    const int r1 = (job.m_valid * (tid + 1)) / nt;
                    if (r1 > r0) {
                        const size_t slice_off = static_cast<size_t>(r0) * a_row_bytes;
                        const size_t slice_bytes = static_cast<size_t>(r1 - r0) * a_row_bytes;
                        bool streamed = false;
                        if (contiguous) {
                            streamed = copy_to_bo_bytes(a_dst + static_cast<size_t>(r0) * job.k_len,
                                                        X + static_cast<size_t>(job.m0 + r0) * ldx,
                                                        slice_bytes, /*allow_nt=*/true);
                        } else {
                            for (int r = r0; r < r1; ++r) {
                                uint16_t* row_dst = a_dst + static_cast<size_t>(r) * job.k_len;
                                streamed |= copy_to_bo_bytes(row_dst,
                                                             X + static_cast<size_t>(job.m0 + r) * ldx + job.k0,
                                                             copy_bytes, /*allow_nt=*/true);
                                if (pad_bytes > 0) {
                                    std::memset(row_dst + job.k_valid, 0, pad_bytes);
                                }
                            }
                        }
                        if (streamed) {
                            sfence_nt();
                        }
                        try {
                            rt.a_bo[target_a].sync(XCL_BO_SYNC_BO_TO_DEVICE, slice_bytes, slice_off);
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mtx);
                            if (!sync_err) sync_err = std::current_exception();
                        }
                    }
                }
                if (sync_err) {
                    std::rethrow_exception(sync_err);
                }
            } else
#endif
            {
                if (job.k_valid == job.k_len && ldx == job.k_len && job.k0 == 0) {
                    std::memcpy(a_dst, X + static_cast<size_t>(job.m0) * ldx, valid_a_bytes);
                } else {
                    for (int r = 0; r < job.m_valid; ++r) {
                        uint16_t* row_dst = a_dst + static_cast<size_t>(r) * job.k_len;
                        std::memcpy(row_dst,
                                    X + static_cast<size_t>(job.m0 + r) * ldx + job.k0,
                                    copy_bytes);
                        if (pad_bytes > 0) {
                            std::memset(row_dst + job.k_valid, 0, pad_bytes);
                        }
                    }
                }
                // Rows [m_valid, rt.shape.M) only affect output rows >= m_valid, which are never synced or read.
                rt.a_bo[target_a].sync(XCL_BO_SYNC_BO_TO_DEVICE, valid_a_bytes, 0);
            }
            ++stats_.a_uploads;
            a_cache.a_m0[target_a] = job.m0;
            a_cache.a_mv[target_a] = job.m_valid;
            a_cache.a_k0[target_a] = job.k0;
            a_cache.a_kv[target_a] = job.k_valid;
        }
        if (rt.bound_a[slot] != target_a) {
            rt.run[slot].set_arg(3, rt.a_bo[target_a]);
            rt.bound_a[slot] = target_a;
        }

        int target_b = -1;
        for (int bs = 0; bs < 2; ++bs) {
            if (b_cache.projection[bs] == tile.projection && b_cache.b_k0[bs] == job.k0 && b_cache.b_kv[bs] == job.k_valid &&
                b_cache.b_n0[bs] == job.n0 && b_cache.b_nv[bs] == job.n_valid) {
                target_b = bs;
                break;
            }
        }
        if (target_b < 0) {
            target_b = (in_flight_b == 0) ? 1 : 0;
            upload_weights(rt.b_bo[target_b], rt.b_map[target_b], tile);
            b_cache.projection[target_b] = tile.projection;
            b_cache.b_k0[target_b] = job.k0;
            b_cache.b_kv[target_b] = job.k_valid;
            b_cache.b_n0[target_b] = job.n0;
            b_cache.b_nv[target_b] = job.n_valid;
        }
        if (rt.bound_b[slot] != target_b) {
            rt.run[slot].set_arg(4, rt.b_bo[target_b]);
            rt.bound_b[slot] = target_b;
        }

        const auto t1 = std::chrono::steady_clock::now();
        stats_.prep_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return {target_a, target_b};
    }

    bool run_overlay_batch(OverlayRuntime& rt,
                           std::span<const ScheduledTile> tiles,
                           const uint16_t* X,
                           int ldx,
                           bool reuse_a) {
        ACache local_a;
        if (!reuse_a) rt.a_cache.reset();
        auto& a_cache = reuse_a ? rt.a_cache : local_a;
        BCache b_cache;

        struct InFlightRunGuard {
            xrt::run* run = nullptr;
            void arm(xrt::run* r) noexcept { run = r; }
            void disarm() noexcept { run = nullptr; }
            ~InFlightRunGuard() noexcept {
                if (run) {
                    try {
                        (void)run->wait();
                    } catch (...) {
                    }
                }
            }
        } in_flight;

        auto [cur_a, cur_b] = prepare_slot(rt, 0, tiles.front(), a_cache, b_cache, -1, -1, X, ldx);
        rt.run[0].start();
        ++stats_.overlay_batches;
        in_flight.arm(&rt.run[0]);

        for (size_t idx = 0; idx < tiles.size(); ++idx) {
            const int cur = static_cast<int>(idx & 1u);
            const int nxt = cur ^ 1;
            const bool has_next = (idx + 1 < tiles.size());

            int next_a = -1;
            int next_b = -1;
            if (has_next) {
                const auto next_ab = prepare_slot(rt, nxt, tiles[idx + 1], a_cache, b_cache, cur_a, cur_b, X, ldx);
                next_a = next_ab.first;
                next_b = next_ab.second;
            }

            const auto tw0 = std::chrono::steady_clock::now();
            const ert_cmd_state state = rt.run[cur].wait();
            in_flight.disarm();
            const auto tw1 = std::chrono::steady_clock::now();
            stats_.wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

            if (state != ERT_CMD_STATE_COMPLETED) {
                std::fprintf(stderr, "[aie2_gemm] XRT execution failed (overlay %dx%dx%d, state=%d)\n",
                             rt.shape.M, rt.shape.K, rt.shape.N, static_cast<int>(state));
                return false;
            }

            if (has_next) {
                rt.run[nxt].start();
                in_flight.arm(&rt.run[nxt]);
                cur_a = next_a;
                cur_b = next_b;
            }

            const auto& tile = tiles[idx];
            const auto& job = tile.job;
            const auto& projection = *tile.projection;
            uint16_t* Y = projection.output;
            const int ldy = projection.stride;
            const int N_total = projection.columns;
            float* accum = tile.role == KTileRole::Direct ? nullptr : accum_buf_.data() + tile.accum_offset;
            const size_t valid_c_bytes =
                static_cast<size_t>(job.m_valid) * static_cast<size_t>(job.n_len) * sizeof(float);
            const float* c_src = rt.c_map[cur];
            const KTileRole role = tile.role;
            const size_t c_row_bytes = static_cast<size_t>(job.n_len) * sizeof(float);

#if defined(_OPENMP) && (defined(__x86_64__) || defined(_M_X64))
            // On x86-64 amdxdna, xrt::bo::sync executes lock-free user-space CLFLUSH on disjoint
            // 64-byte-aligned ranges. Fusing per-thread c_bo FROM_DEVICE cache invalidation with
            // the epilogue eliminates single-threaded CLFLUSH stalls and keeps each slice L2-local.
            if (valid_c_bytes >= 262144u && job.m_valid >= 16 && (c_row_bytes & 63u) == 0u) {
                const int nthr = std::max(1, std::min(gemm_host_threads(), job.m_valid));
                std::exception_ptr sync_err;
                std::mutex err_mtx;
                #pragma omp parallel num_threads(nthr)
                {
                    const int tid = omp_get_thread_num();
                    const int nt = omp_get_num_threads();
                    const int r0 = (job.m_valid * tid) / nt;
                    const int r1 = (job.m_valid * (tid + 1)) / nt;
                    if (r1 > r0) {
                        bool ok = true;
                        try {
                            rt.c_bo[cur].sync(XCL_BO_SYNC_BO_FROM_DEVICE,
                                              static_cast<size_t>(r1 - r0) * c_row_bytes,
                                              static_cast<size_t>(r0) * c_row_bytes);
                        } catch (...) {
                            ok = false;
                            std::lock_guard<std::mutex> lk(err_mtx);
                            if (!sync_err) sync_err = std::current_exception();
                        }
                        if (ok) {
                            if (role == KTileRole::Direct) {
                                for (int r = r0; r < r1; ++r) {
                                    convert_fp32_to_bf16_row(Y + static_cast<size_t>(job.m0 + r) * ldy + job.n0,
                                                             c_src + static_cast<size_t>(r) * job.n_len,
                                                             job.n_valid);
                                }
                            } else if (role == KTileRole::First) {
                                const size_t row_bytes = static_cast<size_t>(job.n_valid) * sizeof(float);
                                for (int r = r0; r < r1; ++r) {
                                    std::memcpy(accum + static_cast<size_t>(job.m0 + r) * N_total + job.n0,
                                                c_src + static_cast<size_t>(r) * job.n_len,
                                                row_bytes);
                                }
                            } else if (role == KTileRole::Last) {
                                for (int r = r0; r < r1; ++r) {
                                    accum_and_convert_fp32_to_bf16_row(
                                        Y + static_cast<size_t>(job.m0 + r) * ldy + job.n0,
                                        accum + static_cast<size_t>(job.m0 + r) * N_total + job.n0,
                                        c_src + static_cast<size_t>(r) * job.n_len,
                                        job.n_valid);
                                }
                            } else {
                                for (int r = r0; r < r1; ++r) {
                                    accum_fp32_row(accum + static_cast<size_t>(job.m0 + r) * N_total + job.n0,
                                                   c_src + static_cast<size_t>(r) * job.n_len,
                                                   job.n_valid);
                                }
                            }
                        }
                    }
                }
                if (sync_err) {
                    std::rethrow_exception(sync_err);
                }
                continue;
            }
#endif
            rt.c_bo[cur].sync(XCL_BO_SYNC_BO_FROM_DEVICE, valid_c_bytes, 0);

            if (role == KTileRole::Direct) {
#if defined(_OPENMP)
                const int nthr = gemm_host_threads();
                #pragma omp parallel for if(static_cast<size_t>(job.m_valid) * static_cast<size_t>(job.n_valid) >= 131072) num_threads(nthr) schedule(static)
#endif
                for (int r = 0; r < job.m_valid; ++r) {
                    convert_fp32_to_bf16_row(Y + static_cast<size_t>(job.m0 + r) * ldy + job.n0,
                                             c_src + static_cast<size_t>(r) * job.n_len,
                                             job.n_valid);
                }
            } else if (role == KTileRole::First) {
                const size_t row_bytes = static_cast<size_t>(job.n_valid) * sizeof(float);
#if defined(_OPENMP)
                const int nthr = gemm_host_threads();
                #pragma omp parallel for if(static_cast<size_t>(job.m_valid) * static_cast<size_t>(job.n_valid) >= 131072) num_threads(nthr) schedule(static)
#endif
                for (int r = 0; r < job.m_valid; ++r) {
                    std::memcpy(accum + static_cast<size_t>(job.m0 + r) * N_total + job.n0,
                                c_src + static_cast<size_t>(r) * job.n_len,
                                row_bytes);
                }
            } else if (role == KTileRole::Last) {
#if defined(_OPENMP)
                const int nthr = gemm_host_threads();
                #pragma omp parallel for if(static_cast<size_t>(job.m_valid) * static_cast<size_t>(job.n_valid) >= 131072) num_threads(nthr) schedule(static)
#endif
                for (int r = 0; r < job.m_valid; ++r) {
                    accum_and_convert_fp32_to_bf16_row(
                        Y + static_cast<size_t>(job.m0 + r) * ldy + job.n0,
                        accum + static_cast<size_t>(job.m0 + r) * N_total + job.n0,
                        c_src + static_cast<size_t>(r) * job.n_len,
                        job.n_valid);
                }
            } else {
#if defined(_OPENMP)
                const int nthr = gemm_host_threads();
                #pragma omp parallel for if(static_cast<size_t>(job.m_valid) * static_cast<size_t>(job.n_valid) >= 131072) num_threads(nthr) schedule(static)
#endif
                for (int r = 0; r < job.m_valid; ++r) {
                    accum_fp32_row(accum + static_cast<size_t>(job.m0 + r) * N_total + job.n0,
                                   c_src + static_cast<size_t>(r) * job.n_len,
                                   job.n_valid);
                }
            }
        }
        return true;
    }

    xrt::device* device_ = nullptr;
    std::vector<std::unique_ptr<OverlayRuntime>> overlays_;
    std::vector<float> accum_buf_;
    bool shared_a_active_ = false;
    const uint16_t* shared_a_x_ = nullptr;
    int shared_a_M_ = 0;
    int shared_a_K_ = 0;
    int shared_a_ldx_ = 0;
    std::thread::id shared_a_owner_{};
#else
    void end_shared_a() noexcept {}

    template <typename DeviceT>
    bool init(DeviceT*, const std::string&, bool = false, int = 0, int = 0, int = 0, bool = false) {
        return false;
    }

    bool gemm_bf16_tiled_batch(int, int, const uint16_t*, int, std::span<const Projection>) {
        return false;
    }

    bool gemm_bf16_tiled(int, int, int, const uint16_t*, int, uint16_t*, int, const TileBFillerStrided&,
                         int = 0, int = 0) {
        return false;
    }

    bool gemm_bf16_tiled(int, int, int, const uint16_t*, int, uint16_t*, int, const TileBFiller&) {
        return false;
    }

    bool gemm_bf16(int, int, int, const uint16_t*, int, const uint16_t*, int, uint16_t*, int) {
        return false;
    }
#endif

private:
    bool supports_dims_unlocked(int M, int K, int N) const {
        return !shapes_.empty() && M > 0 && K > 0 && N > 0;
    }

    mutable std::mutex mtx_;
    std::vector<OverlayShape> shapes_;
    GemmStats stats_;
};

} // namespace aie2
} // namespace flm

#endif // __FLM_AIE2_GEMM_HPP__
