// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for qwen3_asr_npu (Qwen3-ASR / Confucius4-R2T2 1.7B).

#ifndef __QWEN3_ASR_NPU_AIE2_HPP__
#define __QWEN3_ASR_NPU_AIE2_HPP__

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace flm::qwen3_asr_aie2 {

constexpr int kQ8RowsPerBlock = 32;
constexpr int kQ8ColsPerBlock = 256;
constexpr int kQ8Group = 32;
constexpr int kQ8ScaleBytes = (kQ8ColsPerBlock / kQ8Group) * kQ8RowsPerBlock * 2;  // 512
constexpr int kQ8BlockBytes = kQ8ScaleBytes + kQ8RowsPerBlock * kQ8ColsPerBlock;   // 8704

inline uint16_t f32_to_bf16_rne(float v) {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t v) {
    return std::bit_cast<float>(static_cast<uint32_t>(v) << 16);
}

/// \brief Dequantize a [n_valid, k_valid] submatrix from Qwen3-ASR's Q8_0 32x256 block layout
///        (`scales[8][32]` bf16 + `q[256][32]` int8) into row-major BF16 with stride `dst_stride`.
inline void dequant_q8_0_submatrix_bf16(uint16_t* dst,
                                        int dst_stride,
                                        const uint8_t* blocks,
                                        int total_cols,
                                        int n0,
                                        int k0,
                                        int n_valid,
                                        int k_valid) {
    const int col_blocks = total_cols / kQ8ColsPerBlock;
    const int rb_begin = n0 / kQ8RowsPerBlock;
    const int rb_end = (n0 + n_valid + kQ8RowsPerBlock - 1) / kQ8RowsPerBlock;
    const int cb_begin = k0 / kQ8ColsPerBlock;
    const int cb_end = (k0 + k_valid + kQ8ColsPerBlock - 1) / kQ8ColsPerBlock;

    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQ8RowsPerBlock);
        const int r_hi = std::min(kQ8RowsPerBlock, n0 + n_valid - rb * kQ8RowsPerBlock);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = blocks + (static_cast<size_t>(rb) * col_blocks + cb) * kQ8BlockBytes;
            const auto* scales = reinterpret_cast<const uint16_t*>(blk);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + kQ8ScaleBytes);
            const int c_lo = std::max(0, k0 - cb * kQ8ColsPerBlock);
            const int c_hi = std::min(kQ8ColsPerBlock, k0 + k_valid - cb * kQ8ColsPerBlock);

            const int g_lo = c_lo / kQ8Group;
            const int g_hi = (c_hi + kQ8Group - 1) / kQ8Group;
            for (int g = g_lo; g < g_hi; ++g) {
                const int cc_lo = std::max(c_lo, g * kQ8Group);
                const int cc_hi = std::min(c_hi, (g + 1) * kQ8Group);
                const uint16_t* sc_row = scales + g * kQ8RowsPerBlock;
                for (int r = r_lo; r < r_hi; ++r) {
                    const float sc = bf16_to_f32(sc_row[r]);
                    uint16_t* out_row = dst + static_cast<size_t>(rb * kQ8RowsPerBlock + r - n0) * dst_stride;
                    for (int c = cc_lo; c < cc_hi; ++c) {
                        const int8_t q = qs[static_cast<size_t>(c) * kQ8RowsPerBlock + r];
                        out_row[cb * kQ8ColsPerBlock + c - k0] = f32_to_bf16_rne(sc * static_cast<float>(q));
                    }
                }
            }
        }
    }
}

}  // namespace flm::qwen3_asr_aie2

#ifndef FLM_QWEN3_ASR_AIE2_HELPERS_ONLY
#include "qwen3_asr_npu_detail.hpp"

namespace flm::aie2 {
class GemmEngine;
}

class qwen3_asr_audio_gemm_aie2;
class qwen3_asr_prefill_aie2;

struct qwen3_asr_npu::Impl::aie2_state {
    aie2_state();
    ~aie2_state();
    std::shared_ptr<flm::aie2::GemmEngine> engine;
    std::unique_ptr<qwen3_asr_audio_gemm_aie2> audio_gemm;
    std::unique_ptr<qwen3_asr_prefill_aie2> prefill_proj;
    bool profile = false;
    bool verify = false;
    int min_rows = 64;
};

#endif

#endif
