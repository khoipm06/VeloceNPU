// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __FLM_AIE2_Q4MV_HPP__
#define __FLM_AIE2_Q4MV_HPP__

/// \file aie2_q4mv.hpp
/// \brief Reusable 4-column 14-core dynamic-shape AIE2 (NPU1) Q4NX L=1 matvec engine.
///
/// Executes single-token quantized matrix-vector products directly from native 5120-byte
/// `vblocks=2` Q4NX blocks stored in persistent `host_only` XRT BOs without host BF16
/// dequantization:
///     Y[N] (fp32) = dequant(W_q4nx[N, K]) @ X[K] (bf16)
///
/// One compiled overlay (`q4nx_matvec_4col.{xclbin,bin}`, 1 amdxdna hw_context slot)
/// serves arbitrary runtime `(N, K, is_signed, w_byte_offset)` via template BD patching
/// (`N >= 448, N % 64 == 0`; `256 <= K <= 8192, K % 256 == 0`). Supports both synchronous
/// multi-chunk dispatch and asynchronous non-blocking overlap with CPU threads.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "modules/aie2_gemm.hpp"

namespace flm {
namespace aie2 {

constexpr int kQ4MvStreams = 7;
constexpr int kQ4MvRps = 2;
constexpr int kQ4MvRowBlock = 32;
constexpr int kQ4MvRowGroup = kQ4MvRowBlock * kQ4MvRps; // 64
constexpr int kQ4MvMinN = kQ4MvStreams * kQ4MvRowGroup; // 448
constexpr int kQ4MvColUnit = 256;
constexpr int kQ4MvMaxK = 8192;
constexpr int kQ4MvGroupCols = 32;
constexpr int kQ4MvBlockBytes = 5120;
constexpr int kQ4MvBlockWords = kQ4MvBlockBytes / 4; // 1280
constexpr int kQ4MvXWords = 4384;                    // 4096 bf16 pairs + 256 fp32 x_gsum + 32 header
constexpr int kQ4MvXGsumWordOff = 4096;
constexpr int kQ4MvHdrWordOff = 4352;
constexpr int kQ4MvRefN = 8192;
constexpr int kQ4MvRefK = 2048;
constexpr int kQ4MvMaxChunkRows = 65536;
constexpr size_t kQ4MvMaxInstrCache = 512;

struct Q4MvStreamSlot {
    size_t len_idx = 0;
    size_t off1_idx = 0;
    size_t off2_idx = 0;
};

struct Q4MvPatchTable {
    std::array<Q4MvStreamSlot, kQ4MvStreams> y_slots{};
    std::array<Q4MvStreamSlot, kQ4MvStreams> w_slots{};
    bool valid = false;
};

struct Q4MvStats {
    uint64_t calls = 0;
    uint64_t sync_calls = 0;
    uint64_t async_calls = 0;
    uint64_t dispatches = 0;
    uint64_t total_bytes = 0;
    uint64_t sync_bytes = 0;
    uint64_t x_uploads = 0;
    uint64_t x_header_uploads = 0;
    double total_ms = 0.0;       ///< sync wall time + async host overhead (submit + wait + copy), excluding caller CPU work
    double sync_ms = 0.0;        ///< wall time across synchronous NPU-only calls
    double async_wall_ms = 0.0;  ///< start->finish wall time across async calls (includes caller concurrent CPU work)
    double wait_ms = 0.0;        ///< time spent blocked in run.wait()

    void reset() {
        *this = {};
    }
};

/// \brief Returns true if `(N, K)` satisfies the dynamic Q4NX matvec kernel contract.
inline bool q4mv_supports_shape(int N, int K) noexcept {
    return N >= kQ4MvMinN && (N % kQ4MvRowGroup) == 0 &&
           K >= kQ4MvColUnit && K <= kQ4MvMaxK && (K % kQ4MvColUnit) == 0;
}

/// \brief Exact byte length of a contiguous `[N, K]` `vblocks=2` Q4NX weight matrix.
inline uint64_t q4mv_weight_bytes(int N, int K) noexcept {
    if (N <= 0 || K <= 0 || (N % kQ4MvRowBlock) != 0 || (K % kQ4MvColUnit) != 0) {
        return 0;
    }
    return static_cast<uint64_t>(N / kQ4MvRowBlock) *
           static_cast<uint64_t>(K / kQ4MvColUnit) *
           static_cast<uint64_t>(kQ4MvBlockBytes);
}

/// \brief Balanced per-stream 64-row group counts across the 7 weight streams.
inline std::array<int, kQ4MvStreams> q4mv_stream_groups(int N) noexcept {
    std::array<int, kQ4MvStreams> grps{};
    const int total_grps = N / kQ4MvRowGroup;
    const int base_g = total_grps / kQ4MvStreams;
    const int rem_g = total_grps % kQ4MvStreams;
    for (int s = 0; s < kQ4MvStreams; ++s) {
        grps[s] = base_g + (s < rem_g ? 1 : 0);
    }
    return grps;
}

/// \brief Partition `N` output rows into valid chunks of at most `max_chunk_rows`,
/// guaranteeing every chunk has `rows >= kQ4MvMinN` and `rows % kQ4MvRowGroup == 0`.
inline std::vector<std::pair<int, int>> plan_q4mv_row_chunks(
    int N, int max_chunk_rows = kQ4MvMaxChunkRows) {
    std::vector<std::pair<int, int>> chunks;
    if (N < kQ4MvMinN || (N % kQ4MvRowGroup) != 0) {
        return chunks;
    }
    const int cap = (max_chunk_rows / kQ4MvRowGroup) * kQ4MvRowGroup;
    if (cap < 2 * kQ4MvMinN) {
        if (N <= cap && cap >= kQ4MvMinN) {
            chunks.emplace_back(0, N);
        }
        return chunks;
    }
    int pos = 0;
    while (pos < N) {
        const int rem = N - pos;
        int take = rem;
        if (rem > cap) {
            take = (rem - cap < kQ4MvMinN) ? (rem - kQ4MvMinN) : cap;
        }
        chunks.emplace_back(pos, take);
        pos += take;
    }
    return chunks;
}

/// \brief Locate and validate the 7 `(len, off1, off2)` Shim DMA BD word triples for `Y` and `W`
/// inside the compiled `q4nx_matvec_4col.bin` template instruction stream.
inline bool parse_q4mv_patch_table(const std::vector<uint32_t>& tpl_words,
                                   Q4MvPatchTable& out) noexcept {
    out = Q4MvPatchTable{};
    if (tpl_words.size() < 64) {
        return false;
    }
    const auto ref_grps = q4mv_stream_groups(kQ4MvRefN);
    const uint32_t ref_ncb = static_cast<uint32_t>(kQ4MvRefK / kQ4MvColUnit);
    uint32_t y_off_exp = 0;
    uint32_t w_off_exp = 0;
    size_t cursor = 0;

    for (int s = 0; s < kQ4MvStreams; ++s) {
        const uint32_t ylen = static_cast<uint32_t>(ref_grps[s] * kQ4MvRowGroup);
        const uint32_t wlen = static_cast<uint32_t>(ref_grps[s] * kQ4MvRps) * ref_ncb *
                              static_cast<uint32_t>(kQ4MvBlockWords);

        size_t yi = tpl_words.size();
        for (size_t i = cursor; i + 18 < tpl_words.size(); ++i) {
            if (tpl_words[i] == ylen && tpl_words[i + 1] == y_off_exp && tpl_words[i + 18] == y_off_exp) {
                yi = i;
                break;
            }
        }
        if (yi == tpl_words.size()) {
            return false;
        }
        out.y_slots[s] = Q4MvStreamSlot{yi, yi + 1, yi + 18};

        size_t wi = tpl_words.size();
        for (size_t i = yi + 1; i + 18 < tpl_words.size(); ++i) {
            if (tpl_words[i] == wlen && tpl_words[i + 1] == w_off_exp && tpl_words[i + 18] == w_off_exp) {
                wi = i;
                break;
            }
        }
        if (wi == tpl_words.size()) {
            return false;
        }
        out.w_slots[s] = Q4MvStreamSlot{wi, wi + 1, wi + 18};

        y_off_exp += ylen * 4u;
        w_off_exp += wlen * 4u;
        cursor = wi + 19;
    }

    out.valid = true;
    return true;
}

/// \brief Patch a copy of the template instruction stream for runtime `(N, K, w_base_off, y_base_off)`.
inline bool patch_q4mv_insts(const std::vector<uint32_t>& tpl_words,
                             const Q4MvPatchTable& table,
                             int N,
                             int K,
                             uint64_t w_base_off,
                             uint64_t y_base_off,
                             std::vector<uint32_t>& out_words) {
    if (!table.valid || !q4mv_supports_shape(N, K)) {
        return false;
    }
    if ((w_base_off % 64ull) != 0 || (y_base_off % 4ull) != 0) {
        return false;
    }
    const uint64_t w_total_bytes = q4mv_weight_bytes(N, K);
    const uint64_t y_total_bytes = static_cast<uint64_t>(N) * sizeof(float);
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (w_base_off > kMaxU32 || y_base_off > kMaxU32 ||
        w_total_bytes > kMaxU32 - w_base_off || y_total_bytes > kMaxU32 - y_base_off) {
        return false;
    }

    out_words = tpl_words;
    const auto grps = q4mv_stream_groups(N);
    const uint32_t n_cb = static_cast<uint32_t>(K / kQ4MvColUnit);
    uint64_t y_off = y_base_off;
    uint64_t w_off = w_base_off;

    for (int s = 0; s < kQ4MvStreams; ++s) {
        const uint32_t ylen = static_cast<uint32_t>(grps[s] * kQ4MvRowGroup);
        const uint32_t wlen = static_cast<uint32_t>(grps[s] * kQ4MvRps) * n_cb *
                              static_cast<uint32_t>(kQ4MvBlockWords);
        const auto& ys = table.y_slots[s];
        const auto& ws = table.w_slots[s];
        if (ys.len_idx >= out_words.size() || ys.off1_idx >= out_words.size() || ys.off2_idx >= out_words.size() ||
            ws.len_idx >= out_words.size() || ws.off1_idx >= out_words.size() || ws.off2_idx >= out_words.size()) {
            return false;
        }
        out_words[ys.len_idx] = ylen;
        out_words[ys.off1_idx] = static_cast<uint32_t>(y_off);
        out_words[ys.off2_idx] = static_cast<uint32_t>(y_off);

        out_words[ws.len_idx] = wlen;
        out_words[ws.off1_idx] = static_cast<uint32_t>(w_off);
        out_words[ws.off2_idx] = static_cast<uint32_t>(w_off);

        y_off += static_cast<uint64_t>(ylen) * 4ull;
        w_off += static_cast<uint64_t>(wlen) * 4ull;
    }
    return true;
}

inline void pack_q4mv_x_sums(int32_t* x_words_out, const uint16_t* x_bf16, int K) noexcept {
    float* gsum_out = reinterpret_cast<float*>(x_words_out + kQ4MvXGsumWordOff);
    const int n_groups = K / kQ4MvGroupCols;
    for (int g = 0; g < n_groups; ++g) {
        const uint16_t* xg = x_bf16 + g * kQ4MvGroupCols;
#if defined(__AVX512F__)
        __m512 lo = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg))), 16));
        __m512 hi = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg + 16))), 16));
        gsum_out[g] = _mm512_reduce_add_ps(_mm512_add_ps(lo, hi));
#else
        float sum = 0.0f;
        for (int j = 0; j < kQ4MvGroupCols; ++j) {
            sum += bf16_to_float_scalar(xg[j]);
        }
        gsum_out[g] = sum;
#endif
    }
}

inline void update_q4mv_x_stream_groups(int32_t* x_words_out, int N) noexcept {
    const auto grps = q4mv_stream_groups(N);
    for (int s = 0; s < kQ4MvStreams; ++s) {
        x_words_out[kQ4MvHdrWordOff + 2 + s] = grps[s];
    }
}

/// Pack the activation, Q4_1 group sums and dynamic dispatch header.
inline bool pack_q4mv_x_header(int32_t* x_words_out,
                               const uint16_t* x_bf16,
                               int N,
                               int K,
                               bool is_signed) noexcept {
    if (!x_words_out || !x_bf16 || !q4mv_supports_shape(N, K)) {
        return false;
    }
    std::memcpy(x_words_out, x_bf16, static_cast<size_t>(K) * sizeof(uint16_t));
    if (!is_signed) {
        pack_q4mv_x_sums(x_words_out, x_bf16, K);
    }
    x_words_out[kQ4MvHdrWordOff] = K / kQ4MvColUnit;
    x_words_out[kQ4MvHdrWordOff + 1] = is_signed ? 1 : 0;
    update_q4mv_x_stream_groups(x_words_out, N);
    return true;
}

/// \brief Bitwise IEEE-754 finiteness check immune to `-ffast-math` / `-ffinite-math-only`.
inline bool q4mv_is_finite_f64(double x) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFull) != 0x7FFull;
}

/// \brief Compute the number of output rows assigned to the NPU for hybrid CPU+NPU `L = 1` decode.
///
/// Returns `0` when the projection is below `min_mb` or incompatible with the NPU kernel.
/// For `row_align == 64` (standard projections), snaps hybrid splits to `kQ4MvMinN` (448) when
/// feasible so all 7 Shim weight streams / 14 AIE2 cores stay evenly balanced.
/// For larger alignments (e.g., `row_align = 1024` for 512-row interleaved `[up, gate]` slices),
/// snaps strictly to `row_align` boundaries.
inline int compute_hybrid_npu_rows(int total_rows,
                                   int K,
                                   double npu_ratio,
                                   double min_mb,
                                   int row_align = kQ4MvRowGroup,
                                   int max_npu_rows = kQ4MvMaxChunkRows) noexcept {
    if (total_rows < kQ4MvMinN || K < kQ4MvColUnit || K > kQ4MvMaxK ||
        (K % kQ4MvColUnit) != 0 || (total_rows % kQ4MvRowGroup) != 0 ||
        !q4mv_is_finite_f64(npu_ratio) || !q4mv_is_finite_f64(min_mb) ||
        npu_ratio <= 0.0) {
        return 0;
    }
    int64_t align = std::max<int64_t>(row_align, kQ4MvRowGroup);
    if ((align % kQ4MvRowGroup) != 0) {
        align = ((align + kQ4MvRowGroup - 1) / kQ4MvRowGroup) * kQ4MvRowGroup;
    }
    if (align > static_cast<int64_t>(total_rows)) {
        return 0;
    }
    const int align_i = static_cast<int>(align);
    const double total_mb = static_cast<double>(q4mv_weight_bytes(total_rows, K)) / (1024.0 * 1024.0);
    if (total_mb < min_mb) {
        return 0;
    }
    const int64_t min_valid_64 = ((static_cast<int64_t>(kQ4MvMinN) + align - 1) / align) * align;
    const int64_t max_valid_64 = (static_cast<int64_t>(total_rows) / align) * align;
    if (max_valid_64 < min_valid_64) {
        return 0;
    }
    const int min_valid = static_cast<int>(min_valid_64);
    const int max_valid = static_cast<int>(max_valid_64);
    int effective_max = max_valid;
    if (max_npu_rows > 0 && max_npu_rows < effective_max) {
        effective_max = (max_npu_rows / align_i) * align_i;
        if (effective_max < min_valid) {
            return 0;
        }
    }

    if (npu_ratio >= 1.0) {
        // Full-matrix dispatch is only valid when row_align evenly divides total_rows (so the
        // caller routes through chunked matvec_bf16/matvec_f32); otherwise clamp to effective_max
        // so single-chunk start_async() stays within max_npu_rows.
        return (max_valid == total_rows) ? total_rows : effective_max;
    }

    const int snap = (align_i == kQ4MvRowGroup && total_rows >= 2 * kQ4MvMinN) ? kQ4MvMinN : align_i;
    const int64_t target = std::llround(static_cast<double>(total_rows) * npu_ratio);
    int64_t npu_rows_64 = ((target + snap / 2) / snap) * snap;
    if (npu_rows_64 < min_valid) {
        npu_rows_64 = min_valid;
    }
    // Keep at least one alignment unit on CPU in hybrid mode when the matrix is larger than min_valid.
    if (npu_rows_64 >= total_rows && total_rows - align_i >= min_valid) {
        npu_rows_64 = ((total_rows - align_i) / snap) * snap;
        if (npu_rows_64 < min_valid) {
            npu_rows_64 = min_valid;
        }
    }
    if (npu_rows_64 > effective_max) {
        npu_rows_64 = (effective_max / snap) * snap;
        if (npu_rows_64 < min_valid) {
            npu_rows_64 = effective_max;
        }
    }
    const int npu_rows = static_cast<int>(npu_rows_64);
    return (npu_rows >= kQ4MvMinN && (npu_rows % align_i) == 0) ? npu_rows : 0;
}

/// Balance an overlapped split using the host slice and the residual device wait.
class HybridSplitTuner {
public:
    static constexpr double initial_ratio = 0.42;

    double ratio() const noexcept { return ratio_; }

    void observe(double cpu_ms, double wait_ms) noexcept {
        if (cpu_ms <= 0.0) return;
        // A completed run only bounds device time from above. Explore upwards slowly;
        // time blocked past the CPU slice directly measures an overshoot.
        // Allow short wait overhead and keep the CPU slice close to the device deadline.
        const double error = std::clamp((wait_ms - 0.008) / cpu_ms - 0.025, -0.04, 0.20);
        filtered_error_ += 0.125 * (error - filtered_error_);
        ratio_ = std::clamp(ratio_ - 0.10 * filtered_error_, 0.20, 0.70);
    }

private:
    double ratio_ = initial_ratio;
    double filtered_error_ = 0.0;
};

/// \brief Repack one 4736-byte `32x256` Q4_K block (`s8[8][32], m8[8][32], qs[256][16], bf16 S[32], bf16 M[32]`)
/// into one 5120-byte `32x256` Q4_1 block consumed by `Q4MatvecEngine` (`scales[8][32], mins[8][32], strip0[256][8], strip1[256][8]`).
inline void repack_q4k_4736_block_to_q4mv_5120(uint8_t* dst_blk, const uint8_t* src_blk) noexcept {
    const uint8_t* s8 = src_blk;
    const uint8_t* m8 = src_blk + 256;
    const uint8_t* qs = src_blk + 512;
    const auto* S = reinterpret_cast<const uint16_t*>(qs + 4096);
    const auto* M = S + 32;

    auto* dst_sc = reinterpret_cast<uint16_t*>(dst_blk);
    auto* dst_mn = dst_sc + 256;
    uint8_t* dst_strip0 = dst_blk + 1024;
    uint8_t* dst_strip1 = dst_blk + 3072;

    float sr[32];
    float mr[32];
    for (int r = 0; r < 32; ++r) {
        sr[r] = bf16_to_float_scalar(S[r]);
        mr[r] = bf16_to_float_scalar(M[r]);
    }
    for (int g = 0; g < 8; ++g) {
        const uint8_t* sg = s8 + g * 32;
        const uint8_t* mg = m8 + g * 32;
        uint16_t* sc_out = dst_sc + g * 32;
        uint16_t* mn_out = dst_mn + g * 32;
        for (int r = 0; r < 32; ++r) {
            sc_out[r] = float_to_bf16_rne_scalar(sr[r] * static_cast<float>(sg[r]));
            mn_out[r] = float_to_bf16_rne_scalar(mr[r] * static_cast<float>(mg[r]));
        }
    }
    for (int c = 0; c < 256; ++c) {
        std::memcpy(dst_strip0 + c * 8, qs + c * 16, 8);
        std::memcpy(dst_strip1 + c * 8, qs + c * 16 + 8, 8);
    }
}

/// \brief Repack a full `[N, K]` Q4_K (`4736 B/block`) matrix stored in `(src_vblocks, src_streams)` layout
/// into native `vblocks=2` 5120-byte Q4_1 layout ready for `Q4MatvecEngine` (`is_signed = false`).
inline bool repack_q4k_4736_to_q4mv_5120(uint8_t* dst_vblocks2,
                                         const uint8_t* src_q4k,
                                         int N,
                                         int K,
                                         int src_vblocks = 1,
                                         int src_streams = 1) noexcept {
    if (!dst_vblocks2 || !src_q4k || N <= 0 || K <= 0 ||
        (N % kQ4MvRowGroup) != 0 || (K % kQ4MvColUnit) != 0 ||
        src_vblocks <= 0 || src_streams <= 0 || (src_vblocks % src_streams) != 0) {
        return false;
    }
    constexpr size_t kQ4kChunkBytes = 4736u;
    const int n_pairs = N / kQ4MvRowGroup;
    const int n_cb = K / kQ4MvColUnit;
    const int src_rps = src_vblocks / src_streams;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_pairs >= 4)
#endif
    for (int pair = 0; pair < n_pairs; ++pair) {
        for (int cb = 0; cb < n_cb; ++cb) {
            for (int half = 0; half < 2; ++half) {
                const int rb = pair * 2 + half;
                const size_t src_idx =
                    static_cast<size_t>(rb / src_vblocks) * static_cast<size_t>(src_vblocks) * static_cast<size_t>(n_cb) +
                    static_cast<size_t>((rb % src_vblocks) / src_rps) * static_cast<size_t>(src_rps) * static_cast<size_t>(n_cb) +
                    static_cast<size_t>(cb) * static_cast<size_t>(src_rps) +
                    static_cast<size_t>(rb % src_rps);
                const size_t dst_idx = (static_cast<size_t>(pair) * static_cast<size_t>(n_cb) +
                                        static_cast<size_t>(cb)) * 2u +
                                       static_cast<size_t>(half);
                repack_q4k_4736_block_to_q4mv_5120(
                    dst_vblocks2 + dst_idx * static_cast<size_t>(kQ4MvBlockBytes),
                    src_q4k + src_idx * kQ4kChunkBytes);
            }
        }
    }
    return true;
}

/// \brief Bit-exact lossless repack of `[N, K]` Q4_0 `16x256` (`2304 B/block`, `vblocks=2`, e.g. Gemma4-12B)
/// into native `vblocks=2` 5120-byte Q4_0 layout ready for `Q4MatvecEngine` (`is_signed = true`).
inline bool repack_q40_16x256_v2_to_q4mv_5120(uint8_t* dst_vblocks2,
                                              const uint8_t* src_q40,
                                              int N,
                                              int K) noexcept {
    if (!dst_vblocks2 || !src_q40 || N <= 0 || K <= 0 ||
        (N % kQ4MvRowGroup) != 0 || (K % kQ4MvColUnit) != 0) {
        return false;
    }
    constexpr size_t kQ40_16x256_Bytes = 2304u;
    const int n_pairs = N / kQ4MvRowGroup;
    const int n_cb = K / kQ4MvColUnit;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_pairs >= 4)
#endif
    for (int pair = 0; pair < n_pairs; ++pair) {
        for (int cb = 0; cb < n_cb; ++cb) {
            for (int half = 0; half < 2; ++half) {
                const int rb32 = pair * 2 + half;
                const size_t src_pair_idx =
                    (static_cast<size_t>(rb32) * static_cast<size_t>(n_cb) + static_cast<size_t>(cb)) * 2u;
                const uint8_t* blk0 = src_q40 + src_pair_idx * kQ40_16x256_Bytes;
                const uint8_t* blk1 = blk0 + kQ40_16x256_Bytes;

                const size_t dst_idx = (static_cast<size_t>(pair) * static_cast<size_t>(n_cb) +
                                        static_cast<size_t>(cb)) * 2u +
                                       static_cast<size_t>(half);
                uint8_t* dst_blk = dst_vblocks2 + dst_idx * static_cast<size_t>(kQ4MvBlockBytes);

                for (int g = 0; g < 8; ++g) {
                    std::memcpy(dst_blk + static_cast<size_t>(g) * 64u, blk0 + static_cast<size_t>(g) * 32u, 32u);
                    std::memcpy(dst_blk + static_cast<size_t>(g) * 64u + 32u, blk1 + static_cast<size_t>(g) * 32u, 32u);
                }
                std::memset(dst_blk + 512u, 0, 512u);
                std::memcpy(dst_blk + 1024u, blk0 + 256u, 2048u);
                std::memcpy(dst_blk + 3072u, blk1 + 256u, 2048u);
            }
        }
    }
    return true;
}

/// \brief Persistent `host_only` XRT weight buffer handle (CPU-safe stub when XRT is disabled).
struct Q4MvWeightBo {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    uint64_t bo_id = 0;
#if FLM_AIE2_HAS_XRT
    xrt::bo bo;
#endif

    Q4MvWeightBo() = default;
    Q4MvWeightBo(const Q4MvWeightBo&) = delete;
    Q4MvWeightBo& operator=(const Q4MvWeightBo&) = delete;

    Q4MvWeightBo(Q4MvWeightBo&& other) noexcept
        : ptr(other.ptr), bytes(other.bytes), bo_id(other.bo_id)
#if FLM_AIE2_HAS_XRT
          , bo(std::move(other.bo))
#endif
    {
        other.ptr = nullptr;
        other.bytes = 0;
        other.bo_id = 0;
    }

    Q4MvWeightBo& operator=(Q4MvWeightBo&& other) noexcept {
        if (this != &other) {
            ptr = other.ptr;
            bytes = other.bytes;
            bo_id = other.bo_id;
#if FLM_AIE2_HAS_XRT
            bo = std::move(other.bo);
#endif
            other.ptr = nullptr;
            other.bytes = 0;
            other.bo_id = 0;
        }
        return *this;
    }

    bool valid() const noexcept { return ptr != nullptr && bytes > 0; }

    void sync_to_device(size_t offset = 0, size_t len = 0) {
#if FLM_AIE2_HAS_XRT
        if (!valid()) {
            return;
        }
        if (len == 0 && offset == 0) {
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        } else {
            const size_t sync_len = (len == 0 && offset < bytes) ? (bytes - offset) : len;
            if (offset < bytes && sync_len > 0 && sync_len <= bytes - offset) {
                bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, sync_len, offset);
            }
        }
#else
        (void)offset;
        (void)len;
#endif
    }
};

/// \brief Dynamic-shape 4-column 14-core AIE2 Q4NX `L = 1` matvec executor.
class Q4MatvecEngine {
public:
    /// \brief RAII handle for an in-flight asynchronous NPU matvec dispatch.
    /// Holds the engine mutex while active and safely waits on teardown if abandoned.
    class AsyncOp {
    public:
        AsyncOp() = default;
        AsyncOp(const AsyncOp&) = delete;
        AsyncOp& operator=(const AsyncOp&) = delete;

        ~AsyncOp() noexcept { abort_if_inflight(); }

        bool active() const noexcept { return active_; }
        int rows() const noexcept { return n_rows_; }
        double wait_ms() const noexcept { return wait_ms_; }

    private:
        friend class Q4MatvecEngine;

        void abort_if_inflight() noexcept {
#if FLM_AIE2_HAS_XRT
            if (active_ && run_) {
                try {
                    (void)run_->wait();
                } catch (...) {
                }
            }
#endif
            active_ = false;
            n_rows_ = 0;
            w_bytes_ = 0;
            submit_ms_ = 0.0;
            wait_ms_ = 0.0;
#if FLM_AIE2_HAS_XRT
            run_ = nullptr;
#endif
            if (lock_.owns_lock()) {
                lock_.unlock();
            }
        }

        std::unique_lock<std::mutex> lock_;
        bool active_ = false;
        int n_rows_ = 0;
        uint64_t w_bytes_ = 0;
        double submit_ms_ = 0.0;
        double wait_ms_ = 0.0;
        std::chrono::steady_clock::time_point t_start_{};
#if FLM_AIE2_HAS_XRT
        xrt::run* run_ = nullptr;
#endif
    };

    class SharedXGuard {
    public:
        SharedXGuard() = default;
        SharedXGuard(const SharedXGuard&) = delete;
        SharedXGuard& operator=(const SharedXGuard&) = delete;
        SharedXGuard(SharedXGuard&& other) noexcept : active_(std::exchange(other.active_, nullptr)) {}
        ~SharedXGuard() {
            if (active_) active_->store(false, std::memory_order_release);
        }

    private:
        friend class Q4MatvecEngine;
        explicit SharedXGuard(std::atomic<bool>& active) noexcept : active_(&active) {}
        std::atomic<bool>* active_ = nullptr;
    };

    /// Keep X immutable until this scope ends. Reuse is confined to the opening thread.
    [[nodiscard]] SharedXGuard share_input_x(const uint16_t* x, int K) {
#if FLM_AIE2_HAS_XRT
        std::lock_guard<std::mutex> lock(mtx_);
        if (!ready_ || !x || K <= 0 || shared_x_active_.load(std::memory_order_acquire)) return {};
        shared_x_ = x;
        shared_x_k_ = K;
        shared_x_owner_ = std::this_thread::get_id();
        packed_x_ = {};
        shared_x_active_.store(true, std::memory_order_release);
        return SharedXGuard(shared_x_active_);
#else
        (void)x;
        (void)K;
        return {};
#endif
    }

    Q4MatvecEngine() = default;
    ~Q4MatvecEngine() = default;

    Q4MatvecEngine(const Q4MatvecEngine&) = delete;
    Q4MatvecEngine& operator=(const Q4MatvecEngine&) = delete;

    bool ready() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return ready_;
    }

    Q4MvStats stats() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return stats_;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lock(mtx_);
        stats_.reset();
    }

#if FLM_AIE2_HAS_XRT
    /// \brief Opportunistically load `q4nx_matvec_4col.{xclbin,bin}` on `shared_device`.
    /// Returns false cleanly if files are missing or the 6-hw_context budget is exhausted.
    bool init(xrt::device* shared_device,
              const std::string& overlay_dir,
              bool verbose = false) {
        std::lock_guard<std::mutex> lock(mtx_);
        reset_unlocked();
        device_ = shared_device;
        if (!device_ || overlay_dir.empty()) {
            return false;
        }
        const std::filesystem::path xclbin_p = std::filesystem::path(overlay_dir) / "q4nx_matvec_4col.xclbin";
        const std::filesystem::path insts_p = std::filesystem::path(overlay_dir) / "q4nx_matvec_4col.bin";
        if (!std::filesystem::exists(xclbin_p) || !std::filesystem::exists(insts_p)) {
            return false;
        }

        std::ifstream ifs(insts_p, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            return false;
        }
        const std::streamsize insts_bytes = ifs.tellg();
        if (insts_bytes <= 0 || (insts_bytes % 4) != 0) {
            return false;
        }
        ifs.seekg(0, std::ios::beg);
        tpl_words_.resize(static_cast<size_t>(insts_bytes / 4));
        if (!ifs.read(reinterpret_cast<char*>(tpl_words_.data()), insts_bytes)) {
            reset_unlocked();
            return false;
        }
        if (!parse_q4mv_patch_table(tpl_words_, patch_table_)) {
            if (verbose) {
                std::fprintf(stderr, "[aie2_q4mv] failed to parse BD patch slots from %s\n",
                             insts_p.string().c_str());
            }
            reset_unlocked();
            return false;
        }

        try {
            xrt::xclbin xb(xclbin_p.string());
            const auto uuid = device_->register_xclbin(xb);
            hw_ctx_ = xrt::hw_context(*device_, uuid);
            kernel_ = xrt::kernel(hw_ctx_, "MLIR_AIE");
            ninstr_ = static_cast<uint32_t>(tpl_words_.size());

            x_bo_ = xrt::bo(*device_, static_cast<size_t>(kQ4MvXWords) * sizeof(int32_t),
                            xrt::bo::flags::host_only, kernel_.group_id(4));
            y_bo_ = xrt::bo(*device_, static_cast<size_t>(kQ4MvMaxChunkRows) * sizeof(float),
                            xrt::bo::flags::host_only, kernel_.group_id(5));
            x_map_ = x_bo_.map<int32_t*>();
            y_map_ = y_bo_.map<float*>();
            std::memset(x_map_, 0, static_cast<size_t>(kQ4MvXWords) * sizeof(int32_t));
            std::memset(y_map_, 0, static_cast<size_t>(kQ4MvMaxChunkRows) * sizeof(float));
            x_bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            y_bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE);

            run_ = xrt::run(kernel_);
            run_.set_arg(0, uint32_t{3});
            run_.set_arg(2, ninstr_);
            run_.set_arg(4, x_bo_);
            run_.set_arg(5, y_bo_);

            ready_ = true;
            return true;
        } catch (const std::exception& e) {
            if (verbose) {
                std::fprintf(stderr, "[aie2_q4mv] skipping Q4NX L=1 matvec overlay: %s\n", e.what());
            }
            reset_unlocked();
            return false;
        }
    }

    /// \brief Allocate a persistent `host_only` XRT BO suitable for direct NPU weight streaming.
    Q4MvWeightBo alloc_weight_bo(size_t bytes) {
        Q4MvWeightBo out;
        std::lock_guard<std::mutex> lock(mtx_);
        if (!ready_ || !device_ || bytes == 0 || bytes > std::numeric_limits<size_t>::max() - 63ull) {
            return out;
        }
        // Round up to 64-byte DMA alignment.
        const size_t aligned = (bytes + 63ull) & ~size_t{63};
        try {
            out.bo = xrt::bo(*device_, aligned, xrt::bo::flags::host_only, kernel_.group_id(3));
            out.ptr = out.bo.map<uint8_t*>();
            if (!out.ptr) {
                out = Q4MvWeightBo{};
            } else {
                out.bytes = aligned;
                out.bo_id = ++next_bo_id_;
            }
        } catch (const std::exception&) {
            out = Q4MvWeightBo{};
        }
        return out;
    }

    /// \brief Launch a single non-blocking NPU matvec (`N <= kQ4MvMaxChunkRows`).
    bool start_async(AsyncOp& op,
                     const Q4MvWeightBo& w_bo,
                     uint64_t w_byte_offset,
                     int N,
                     int K,
                     bool is_signed,
                     const uint16_t* x_bf16) {
        op.abort_if_inflight();
        std::unique_lock<std::mutex> lock(mtx_);
        if (!ready_ || !w_bo.valid() || !x_bf16 || N > kQ4MvMaxChunkRows || !q4mv_supports_shape(N, K)) {
            return false;
        }
        const uint64_t w_bytes = q4mv_weight_bytes(N, K);
        if ((w_byte_offset % 64ull) != 0 || w_byte_offset > w_bo.bytes || w_bytes > w_bo.bytes - w_byte_offset) {
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        xrt::bo* instr_bo = get_or_create_instr_bo_unlocked(N, K, w_byte_offset, 0);
        if (!instr_bo) {
            return false;
        }
        const bool shared = matches_shared_x_unlocked(x_bf16, K);
        if (!shared) packed_x_ = {};
        PackedX local_x;
        prepare_x_unlocked(shared ? packed_x_ : local_x, x_bf16, N, K, is_signed, shared);

        if (instr_bo != last_instr_bo_) {
            run_.set_arg(1, *instr_bo);
            last_instr_bo_ = instr_bo;
        }
        if (w_bo.bo_id == 0 || w_bo.bo_id != last_w_bo_id_) {
            run_.set_arg(3, w_bo.bo);
            last_w_bo_id_ = w_bo.bo_id;
        }
        run_.start();
        const auto t_sub1 = std::chrono::steady_clock::now();

        op.lock_ = std::move(lock);
        op.active_ = true;
        op.n_rows_ = N;
        op.w_bytes_ = w_bytes;
        op.submit_ms_ = std::chrono::duration<double, std::milli>(t_sub1 - t0).count();
        op.t_start_ = t0;
        op.run_ = &run_;
        return true;
    }

    /// \brief Wait for an in-flight asynchronous dispatch and write FP32 results to `y_f32_out`.
    bool finish_async(AsyncOp& op, float* y_f32_out) {
        return finish_async_impl(op, y_f32_out, nullptr);
    }

    /// \brief Wait for an in-flight asynchronous dispatch and write BF16 results to `y_bf16_out`.
    bool finish_async_bf16(AsyncOp& op, uint16_t* y_bf16_out) {
        return finish_async_impl(op, nullptr, y_bf16_out);
    }

    /// \brief Wait for an in-flight asynchronous dispatch and invoke `consumer(y_map, n_rows)`
    /// directly on the synced FP32 output BO without an intermediate host copy.
    template <typename ConsumerFn>
    bool finish_async_view(AsyncOp& op, ConsumerFn&& consumer) {
        if (!op.active_ || !op.run_) {
            return false;
        }
        std::unique_lock<std::mutex> lock_guard(std::move(op.lock_));
        xrt::run* run_ptr = op.run_;
        const int n_rows = op.n_rows_;
        const uint64_t w_bytes = op.w_bytes_;
        const double submit_ms = op.submit_ms_;
        const auto t_start = op.t_start_;

        op.active_ = false;
        op.run_ = nullptr;
        op.n_rows_ = 0;
        op.w_bytes_ = 0;
        op.submit_ms_ = 0.0;

        const auto tw0 = std::chrono::steady_clock::now();
        const ert_cmd_state state = run_ptr->wait();
        const auto tw1 = std::chrono::steady_clock::now();
        op.wait_ms_ = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        const bool ok = (state == ERT_CMD_STATE_COMPLETED);
        if (ok) {
            const size_t y_bytes = static_cast<size_t>(n_rows) * sizeof(float);
            y_bo_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_bytes, 0);
            consumer(const_cast<const float*>(y_map_), n_rows);
            const auto t1 = std::chrono::steady_clock::now();
            const double finish_ms = std::chrono::duration<double, std::milli>(t1 - tw0).count();
            stats_.calls += 1;
            stats_.async_calls += 1;
            stats_.dispatches += 1;
            stats_.total_bytes += w_bytes;
            stats_.wait_ms += op.wait_ms_;
            stats_.total_ms += submit_ms + finish_ms;
            stats_.async_wall_ms += std::chrono::duration<double, std::milli>(t1 - t_start).count();
        }
        return ok;
    }

    /// \brief Synchronous matvec supporting arbitrarily large `N` via automatic chunking (FP32 output).
    bool matvec_f32(const Q4MvWeightBo& w_bo,
                    uint64_t w_byte_offset,
                    int N,
                    int K,
                    bool is_signed,
                    const uint16_t* x_bf16,
                    float* y_f32_out) {
        if (!y_f32_out) {
            return false;
        }
        return matvec_sync_impl(w_bo, w_byte_offset, N, K, is_signed, x_bf16, y_f32_out, nullptr);
    }

    /// \brief Synchronous matvec supporting arbitrarily large `N` via automatic chunking (BF16 output).
    bool matvec_bf16(const Q4MvWeightBo& w_bo,
                     uint64_t w_byte_offset,
                     int N,
                     int K,
                     bool is_signed,
                     const uint16_t* x_bf16,
                     uint16_t* y_bf16_out) {
        if (!y_bf16_out) {
            return false;
        }
        return matvec_sync_impl(w_bo, w_byte_offset, N, K, is_signed, x_bf16, nullptr, y_bf16_out);
    }

private:
    bool matches_shared_x_unlocked(const uint16_t* x, int K) const {
        return shared_x_active_.load(std::memory_order_acquire) &&
               x == shared_x_ && K == shared_x_k_ && shared_x_owner_ == std::this_thread::get_id();
    }

    struct PackedX {
        int rows = 0;
        bool is_signed = false;
    };

    void prepare_x_unlocked(PackedX& packed, const uint16_t* x, int N, int K, bool is_signed,
                            bool shared) {
        if (packed.rows == 0) {
            pack_q4mv_x_header(x_map_, x, N, K, is_signed);
            // A later projection in the scope can switch from symmetric to affine weights.
            if (is_signed && shared) pack_q4mv_x_sums(x_map_, x, K);
            x_bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            ++stats_.x_uploads;
        } else if (N != packed.rows || is_signed != packed.is_signed) {
            packed = {};
            x_map_[kQ4MvHdrWordOff + 1] = is_signed ? 1 : 0;
            update_q4mv_x_stream_groups(x_map_, N);
            constexpr size_t header_offset = kQ4MvHdrWordOff * sizeof(int32_t);
            constexpr size_t header_size = (2 + kQ4MvStreams) * sizeof(int32_t);
            x_bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE, header_size, header_offset);
            ++stats_.x_header_uploads;
        }
        packed = {N, is_signed};
    }

    bool finish_async_impl(AsyncOp& op, float* y_f32_out, uint16_t* y_bf16_out) {
        if (!op.active_ || !op.run_) {
            return false;
        }
        std::unique_lock<std::mutex> lock_guard(std::move(op.lock_));
        xrt::run* run_ptr = op.run_;
        const int n_rows = op.n_rows_;
        const uint64_t w_bytes = op.w_bytes_;
        const double submit_ms = op.submit_ms_;
        const auto t_start = op.t_start_;

        op.active_ = false;
        op.run_ = nullptr;
        op.n_rows_ = 0;
        op.w_bytes_ = 0;
        op.submit_ms_ = 0.0;

        const auto tw0 = std::chrono::steady_clock::now();
        const ert_cmd_state state = run_ptr->wait();
        const auto tw1 = std::chrono::steady_clock::now();
        op.wait_ms_ = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        const bool ok = (state == ERT_CMD_STATE_COMPLETED);
        if (ok && (y_f32_out || y_bf16_out)) {
            const size_t y_bytes = static_cast<size_t>(n_rows) * sizeof(float);
            y_bo_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_bytes, 0);
            if (y_f32_out) {
                std::memcpy(y_f32_out, y_map_, y_bytes);
            } else {
                convert_fp32_to_bf16_row(y_bf16_out, y_map_, n_rows);
            }
        }
        if (ok) {
            const auto t1 = std::chrono::steady_clock::now();
            const double finish_ms = std::chrono::duration<double, std::milli>(t1 - tw0).count();
            stats_.calls += 1;
            stats_.async_calls += 1;
            stats_.dispatches += 1;
            stats_.total_bytes += w_bytes;
            stats_.wait_ms += op.wait_ms_;
            stats_.total_ms += submit_ms + finish_ms;
            stats_.async_wall_ms += std::chrono::duration<double, std::milli>(t1 - t_start).count();
        }
        return ok;
    }

    bool matvec_sync_impl(const Q4MvWeightBo& w_bo,
                          uint64_t w_byte_offset,
                          int N,
                          int K,
                          bool is_signed,
                          const uint16_t* x_bf16,
                          float* y_f32_out,
                          uint16_t* y_bf16_out) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!ready_ || !w_bo.valid() || !x_bf16 || !q4mv_supports_shape(N, K)) {
            return false;
        }
        const uint64_t total_w_bytes = q4mv_weight_bytes(N, K);
        if ((w_byte_offset % 64ull) != 0 || w_byte_offset > w_bo.bytes ||
            total_w_bytes > w_bo.bytes - w_byte_offset) {
            return false;
        }
        const auto chunks = plan_q4mv_row_chunks(N, kQ4MvMaxChunkRows);
        if (chunks.empty()) {
            return false;
        }

        const auto t_start = std::chrono::steady_clock::now();
        const uint64_t bytes_per_64_rows = q4mv_weight_bytes(kQ4MvRowGroup, K);
        double wait_accum_ms = 0.0;
        if (w_bo.bo_id == 0 || w_bo.bo_id != last_w_bo_id_) {
            run_.set_arg(3, w_bo.bo);
            last_w_bo_id_ = w_bo.bo_id;
        }
        const bool shared = matches_shared_x_unlocked(x_bf16, K);
        if (!shared) packed_x_ = {};
        PackedX local_x;
        auto& packed = shared ? packed_x_ : local_x;

        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const int row0 = chunks[ci].first;
            const int rows = chunks[ci].second;
            const uint64_t chunk_off = w_byte_offset +
                                       static_cast<uint64_t>(row0 / kQ4MvRowGroup) * bytes_per_64_rows;
            xrt::bo* instr_bo = get_or_create_instr_bo_unlocked(rows, K, chunk_off, 0);
            if (!instr_bo) {
                return false;
            }
            prepare_x_unlocked(packed, x_bf16, rows, K, is_signed, shared);

            if (instr_bo != last_instr_bo_) {
                run_.set_arg(1, *instr_bo);
                last_instr_bo_ = instr_bo;
            }
            run_.start();
            const auto tw0 = std::chrono::steady_clock::now();
            const ert_cmd_state state = run_.wait();
            const auto tw1 = std::chrono::steady_clock::now();
            wait_accum_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            if (state != ERT_CMD_STATE_COMPLETED) {
                return false;
            }

            const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);
            y_bo_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, y_bytes, 0);
            if (y_f32_out) {
                std::memcpy(y_f32_out + row0, y_map_, y_bytes);
            } else {
                convert_fp32_to_bf16_row(y_bf16_out + row0, y_map_, rows);
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        stats_.calls += 1;
        stats_.sync_calls += 1;
        stats_.dispatches += chunks.size();
        stats_.total_bytes += total_w_bytes;
        stats_.sync_bytes += total_w_bytes;
        stats_.wait_ms += wait_accum_ms;
        stats_.sync_ms += wall_ms;
        stats_.total_ms += wall_ms;
        return true;
    }
    struct InstrKey {
        int N = 0;
        int K = 0;
        uint64_t w_off = 0;
        uint64_t y_off = 0;
        bool operator==(const InstrKey& o) const noexcept {
            return N == o.N && K == o.K && w_off == o.w_off && y_off == o.y_off;
        }
    };

    struct InstrKeyHash {
        size_t operator()(const InstrKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.N) * 0x9E3779B97F4A7C15ull;
            h ^= static_cast<uint64_t>(k.K) * 0xBF58476D1CE4E5B9ull;
            h ^= k.w_off * 0x94D049BB133111EBull;
            h ^= (k.y_off + 1ull) * 0xD6E8FEB86659FD93ull;
            h ^= (h >> 30);
            return static_cast<size_t>(h);
        }
    };

    xrt::bo* get_or_create_instr_bo_unlocked(int N, int K, uint64_t w_off, uint64_t y_off) {
        const InstrKey key{N, K, w_off, y_off};
        auto it = instr_cache_.find(key);
        if (it != instr_cache_.end()) {
            return &it->second;
        }
        if (instr_cache_.size() >= kQ4MvMaxInstrCache) {
            instr_cache_.clear();
            last_instr_bo_ = nullptr;
        }
        std::vector<uint32_t> patched;
        if (!patch_q4mv_insts(tpl_words_, patch_table_, N, K, w_off, y_off, patched)) {
            return nullptr;
        }
        try {
            const size_t bytes = patched.size() * sizeof(uint32_t);
            xrt::bo bo(*device_, bytes, xrt::bo::flags::cacheable, kernel_.group_id(1));
            std::memcpy(bo.map<void*>(), patched.data(), bytes);
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            auto [ins_it, inserted] = instr_cache_.emplace(key, std::move(bo));
            return &ins_it->second;
        } catch (const std::exception&) {
            return nullptr;
        }
    }

    void reset_unlocked() {
        ready_ = false;
        device_ = nullptr;
        ninstr_ = 0;
        x_map_ = nullptr;
        packed_x_ = {};
        y_map_ = nullptr;
        tpl_words_.clear();
        patch_table_ = Q4MvPatchTable{};
        run_ = xrt::run{};
        instr_cache_.clear();
        last_instr_bo_ = nullptr;
        last_w_bo_id_ = 0;
        x_bo_ = xrt::bo{};
        y_bo_ = xrt::bo{};
        kernel_ = xrt::kernel{};
        hw_ctx_ = xrt::hw_context{};
        stats_.reset();
    }

    xrt::device* device_ = nullptr;
    xrt::hw_context hw_ctx_;
    xrt::kernel kernel_;
    xrt::bo x_bo_;
    xrt::bo y_bo_;
    std::unordered_map<InstrKey, xrt::bo, InstrKeyHash> instr_cache_;
    // Declared after BOs and instr_cache_ so run_ is destroyed before the BOs it references.
    xrt::run run_;
    xrt::bo* last_instr_bo_ = nullptr;
    uint64_t last_w_bo_id_ = 0;
    uint64_t next_bo_id_ = 0;
    int32_t* x_map_ = nullptr;
    float* y_map_ = nullptr;
    std::atomic<bool> shared_x_active_{false};
    const uint16_t* shared_x_ = nullptr;
    int shared_x_k_ = 0;
    std::thread::id shared_x_owner_{};
    PackedX packed_x_;
    uint32_t ninstr_ = 0;
    std::vector<uint32_t> tpl_words_;
    Q4MvPatchTable patch_table_;
#else
    template <typename DeviceT>
    bool init(DeviceT*, const std::string&, bool = false) {
        return false;
    }

    Q4MvWeightBo alloc_weight_bo(size_t) { return Q4MvWeightBo{}; }

    bool start_async(AsyncOp&, const Q4MvWeightBo&, uint64_t, int, int, bool, const uint16_t*) {
        return false;
    }

    bool finish_async(AsyncOp&, float*) { return false; }

    bool finish_async_bf16(AsyncOp&, uint16_t*) { return false; }

    template <typename ConsumerFn>
    bool finish_async_view(AsyncOp&, ConsumerFn&&) {
        return false;
    }

    bool matvec_f32(const Q4MvWeightBo&, uint64_t, int, int, bool, const uint16_t*, float*) {
        return false;
    }

    bool matvec_bf16(const Q4MvWeightBo&, uint64_t, int, int, bool, const uint16_t*, uint16_t*) {
        return false;
    }
#endif

private:
    mutable std::mutex mtx_;
    bool ready_ = false;
    Q4MvStats stats_;
};

} // namespace aie2
} // namespace flm

#endif // __FLM_AIE2_Q4MV_HPP__
