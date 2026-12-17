// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4_K/Q8_0 adapter for hunyuan_npu (Hy-MT2 / Hy-MT3 1.8B).

#ifndef __HUNYUAN_NPU_AIE2_HPP__
#define __HUNYUAN_NPU_AIE2_HPP__

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace flm::hunyuan_aie2 {

constexpr int kQ4kRows = 32;
constexpr int kQ4kCols = 256;
constexpr int kQ4kGroup = 32;
constexpr int kQ4kGroups = kQ4kCols / kQ4kGroup;               // 8
constexpr int kQ4kScaleBytes = kQ4kGroups * kQ4kRows;         // 256 (s8)
constexpr int kQ4kMinBytes = kQ4kGroups * kQ4kRows;           // 256 (m8)
constexpr int kQ4kNibbleBytes = (kQ4kCols * kQ4kRows) / 2;    // 4096
constexpr int kQ4kSuperBytes = kQ4kRows * 2;                  // 64 (S or M)
constexpr int kQ4kChunkBytes = kQ4kScaleBytes + kQ4kMinBytes + kQ4kNibbleBytes + 2 * kQ4kSuperBytes;  // 4736

constexpr int kQ80Rows = 32;
constexpr int kQ80Cols = 256;
constexpr int kQ80Group = 32;
constexpr int kQ80Groups = kQ80Cols / kQ80Group;              // 8
constexpr int kQ80ScaleBytes = kQ80Groups * kQ80Rows * 2;     // 512
constexpr int kQ80ChunkBytes = kQ80ScaleBytes + kQ80Rows * kQ80Cols;  // 8704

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

/// \brief Dequantize a [n_valid, k_valid] submatrix from raw row-band-major Hunyuan Q4_K blocks
///        (32x256, 4736 B per chunk: s8[8][32], m8[8][32], nibbles[256][16], bf16 S[32], bf16 M[32])
///        into row-major BF16 with row stride `dst_stride`.
inline void dequant_q4k_submatrix_bf16(uint16_t* dst,
                                       int dst_stride,
                                       const uint8_t* blocks,
                                       int total_cols,
                                       int n0,
                                       int k0,
                                       int n_valid,
                                       int k_valid) {
    const int col_blocks = total_cols / kQ4kCols;
    const int rb_begin = n0 / kQ4kRows;
    const int rb_end = (n0 + n_valid + kQ4kRows - 1) / kQ4kRows;
    const int cb_begin = k0 / kQ4kCols;
    const int cb_end = (k0 + k_valid + kQ4kCols - 1) / kQ4kCols;

    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQ4kRows);
        const int r_hi = std::min(kQ4kRows, n0 + n_valid - rb * kQ4kRows);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* chunk = blocks + (static_cast<size_t>(rb) * col_blocks + cb) * kQ4kChunkBytes;
            const uint8_t* s8 = chunk;
            const uint8_t* m8 = chunk + kQ4kScaleBytes;
            const uint8_t* quants = m8 + kQ4kMinBytes;
            const auto* S = reinterpret_cast<const uint16_t*>(quants + kQ4kNibbleBytes);
            const auto* M = S + kQ4kRows;

            const int c_lo = std::max(0, k0 - cb * kQ4kCols);
            const int c_hi = std::min(kQ4kCols, k0 + k_valid - cb * kQ4kCols);
            const int g_lo = c_lo / kQ4kGroup;
            const int g_hi = (c_hi + kQ4kGroup - 1) / kQ4kGroup;

            for (int g = g_lo; g < g_hi; ++g) {
                const int cc_lo = std::max(c_lo, g * kQ4kGroup);
                const int cc_hi = std::min(c_hi, (g + 1) * kQ4kGroup);
                const uint8_t* sg = s8 + g * kQ4kRows;
                const uint8_t* mg = m8 + g * kQ4kRows;
                for (int r = r_lo; r < r_hi; ++r) {
                    const float sc = bf16_to_f32(S[r]) * static_cast<float>(sg[r]);
                    const float mv = bf16_to_f32(M[r]) * static_cast<float>(mg[r]);
                    uint16_t* out_row = dst + static_cast<size_t>(rb * kQ4kRows + r - n0) * dst_stride;
                    const int byte_off = r >> 1;
                    const bool high_nib = (r & 1) != 0;
                    for (int c = cc_lo; c < cc_hi; ++c) {
                        const uint8_t b = quants[static_cast<size_t>(c) * (kQ4kRows / 2) + byte_off];
                        const uint8_t q = high_nib ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
                        out_row[cb * kQ4kCols + c - k0] = f32_to_bf16_rne(sc * static_cast<float>(q) + mv);
                    }
                }
            }
        }
    }
}

/// \brief Dequantize a [n_valid, k_valid] submatrix from raw row-band-major Q8_0 blocks
///        (32x256, 8704 B per chunk: bf16 scales[8][32], int8 q[256][32]) into row-major BF16.
inline void dequant_q80_submatrix_bf16(uint16_t* dst,
                                       int dst_stride,
                                       const uint8_t* blocks,
                                       int total_cols,
                                       int n0,
                                       int k0,
                                       int n_valid,
                                       int k_valid) {
    const int col_blocks = total_cols / kQ80Cols;
    const int rb_begin = n0 / kQ80Rows;
    const int rb_end = (n0 + n_valid + kQ80Rows - 1) / kQ80Rows;
    const int cb_begin = k0 / kQ80Cols;
    const int cb_end = (k0 + k_valid + kQ80Cols - 1) / kQ80Cols;

    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQ80Rows);
        const int r_hi = std::min(kQ80Rows, n0 + n_valid - rb * kQ80Rows);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = blocks + (static_cast<size_t>(rb) * col_blocks + cb) * kQ80ChunkBytes;
            const auto* scales = reinterpret_cast<const uint16_t*>(blk);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + kQ80ScaleBytes);
            const int c_lo = std::max(0, k0 - cb * kQ80Cols);
            const int c_hi = std::min(kQ80Cols, k0 + k_valid - cb * kQ80Cols);
            const int g_lo = c_lo / kQ80Group;
            const int g_hi = (c_hi + kQ80Group - 1) / kQ80Group;
            for (int g = g_lo; g < g_hi; ++g) {
                const int cc_lo = std::max(c_lo, g * kQ80Group);
                const int cc_hi = std::min(c_hi, (g + 1) * kQ80Group);
                const uint16_t* sc_row = scales + g * kQ80Rows;
                for (int r = r_lo; r < r_hi; ++r) {
                    const float sc = bf16_to_f32(sc_row[r]);
                    uint16_t* out_row = dst + static_cast<size_t>(rb * kQ80Rows + r - n0) * dst_stride;
                    for (int c = cc_lo; c < cc_hi; ++c) {
                        const int8_t q = qs[static_cast<size_t>(c) * kQ80Rows + r];
                        out_row[cb * kQ80Cols + c - k0] = f32_to_bf16_rne(sc * static_cast<float>(q));
                    }
                }
            }
        }
    }
}

/// \brief HunYuanRMSNorm: rounds (x * inv_rms) to BF16 *before* multiplying by weight `w`.
inline void hunyuan_rms_norm_scalar(uint16_t* y, const uint16_t* x, const uint16_t* w, int D, float eps) {
    float sum_sq = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float v = bf16_to_f32(x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + eps);
    for (int i = 0; i < D; ++i) {
        const float normed = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(x[i]) * inv_rms));
        y[i] = f32_to_bf16_rne(bf16_to_f32(w[i]) * normed);
    }
}

/// \brief HunYuanAttention Q/K post-projection transform: full-head RoPE first, then per-head HunYuanRMSNorm.
inline void rope_then_qk_rms_head_scalar(uint16_t* head,
                                         const uint16_t* norm_w,
                                         int DH,
                                         int pos,
                                         const float* inv_freq,
                                         float eps) {
    const int half = DH / 2;
    const float pf = static_cast<float>(pos);
    for (int i = 0; i < half; ++i) {
        const float ang = inv_freq[i] * pf;
        const float c = std::cos(ang);
        const float s = std::sin(ang);
        const float lv = bf16_to_f32(head[i]);
        const float rv = bf16_to_f32(head[i + half]);
        head[i] = f32_to_bf16_rne(lv * c - rv * s);
        head[i + half] = f32_to_bf16_rne(lv * s + rv * c);
    }
    hunyuan_rms_norm_scalar(head, head, norm_w, DH, eps);
}

}  // namespace flm::hunyuan_aie2

#ifndef FLM_HUNYUAN_AIE2_HELPERS_ONLY
#include "hunyuan_npu_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

struct hunyuan_npu::Impl::aie2_state {
    static constexpr uint64_t kNoBo = static_cast<uint64_t>(-1);

    aie2_state();
    ~aie2_state();

    struct q4k_mat {
        int K = 0;
        int N = 0;
        buffer<u8> raw;
        uint64_t bo_off = kNoBo;
    };
    struct q80_mat {
        int K = 0;
        int N = 0;
        buffer<u8> raw;
    };
    struct layer_weights {
        flm::aie2::Q4MvWeightBo bo;
        q4k_mat q, k, v, o, up, gate, down;
        buffer<bf16> input_norm;
        buffer<bf16> post_norm;
        buffer<bf16> q_norm;
        buffer<bf16> k_norm;
    };

    // runner MUST precede layers so Q4MvWeightBo handles destroy before XRT hw_context.
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    std::unique_ptr<flm::q4nx::MappedEmbedding> mapped_embedding;
    std::vector<layer_weights> layers;
    q80_mat lm_head;
    buffer<bf16> final_norm;

    // Scratch buffers reused across calls.
    std::vector<bf16> h, x_norm, q_buf, k_buf, v_buf, attn_out, o_buf, up_buf, gate_buf, ffn_out;

    bool profile = false;
    bool verify = false;
    int prefill_min = 32;
    size_t verify_count = 0;
    double verify_worst_cos = 1.0;
};

#endif

#endif
