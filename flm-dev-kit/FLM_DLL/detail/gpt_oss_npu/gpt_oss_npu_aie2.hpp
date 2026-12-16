// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4_1/MXFP4 hybrid adapter for gpt_oss_npu.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef FLM_GPT_OSS_AIE2_HELPERS_ONLY
#include "buffer.hpp"
#include "typedef.hpp"
class npu_xclbin_manager;
#endif

namespace flm::gpt_oss_aie2 {

constexpr int    kQRows             = 32;
constexpr int    kQCols             = 128;
constexpr int    kQRowTile          = 16;
constexpr int    kQGroups           = 4;     // 128 / 32
constexpr size_t kQBlockBytes       = 2560;  // 512 B metadata + 2048 B packed 4-bit nibbles
constexpr float  kMlpAlpha          = 1.702f;
constexpr float  kMlpLimit          = 7.0f;

/// \brief Exact 2x E2M1 MXFP4 nibble LUT matching flm-dev-kit/FLM_Xclbin/GPTOSS/gpt_npu_bin/kernel/MXFP4.h.
///        Combined with mxfp4_scale_half_f32() (which divides the UE8M0 power of two by 2), this equals
///        standard E2M1 * 2^(s - 127) and matches AIE2P silicon bit-for-bit including subnormal s = 0, 1.
constexpr float kMxfp4Lut2x[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

inline float bf16_to_f32_scalar(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

/// \brief Exact UE8M0 half-scale conversion matching mxfp4_scalar_to_bf16() in MXFP4.h.
inline float mxfp4_scale_half_f32(uint8_t s) {
    const uint32_t bits = (s >= 2)
                              ? (static_cast<uint32_t>(s - 1) << 23)
                              : (static_cast<uint32_t>(s + 1) * 0x00200000u);
    return bf16_to_f32_scalar(static_cast<uint16_t>(bits >> 16));
}

/// \brief Exact GPT-OSS clamped QuickGELU-GLU activation:
///        g = min(gate, 7.0); u = clamp(up, -7.0, 7.0) + 1.0; return (g * sigmoid(1.702 * g)) * u.
inline float gpt_oss_swiglu_scalar(float gate, float up) {
    const float g = std::min(gate, kMlpLimit);
    const float u = std::clamp(up, -kMlpLimit, kMlpLimit) + 1.0f;
    const float a = std::clamp(g * kMlpAlpha, -80.0f, 80.0f);
    return (g / (1.0f + std::exp(-a))) * u;
}

/// \brief Byte offset of Q4_1 32x128 block (rb, cb) rearranged with vertical blocks (vblocks = 4 for Q/K/V/O, 2 for lm_head).
inline size_t q41_block_offset(int rb, int cb, int blocks_per_row, int vblocks) {
    const size_t vb  = static_cast<size_t>(vblocks);
    const size_t bpr = static_cast<size_t>(blocks_per_row);
    const size_t idx =
        (static_cast<size_t>(rb / vblocks) * bpr + static_cast<size_t>(cb)) * vb +
        static_cast<size_t>(rb % vblocks);
    return idx * kQBlockBytes;
}

/// \brief Byte offset of MXFP4 32x128 block (rb, cb) inside ffn_gate_up_down_exps.weight for a given expert.
///        proj_kind: 0 = gate (interleaved even row-group), 1 = up (interleaved odd row-group), 2 = down.
inline size_t mxfp4_expert_block_offset(int expert_id,
                                        int proj_kind,
                                        int rb,
                                        int cb,
                                        int blocks_per_row,
                                        int n_row_blocks) {
    const size_t bpr          = static_cast<size_t>(blocks_per_row);
    const size_t nrb          = static_cast<size_t>(n_row_blocks);
    const size_t per_mat_blks = nrb * bpr;
    const size_t exp_base     = static_cast<size_t>(expert_id) * (3 * per_mat_blks);
    const size_t rg           = static_cast<size_t>(rb / 4);
    const size_t rr           = static_cast<size_t>(rb % 4);
    if (proj_kind == 2) {
        const size_t idx = (rg * bpr + static_cast<size_t>(cb)) * 4 + rr;
        return (exp_base + 2 * per_mat_blks + idx) * kQBlockBytes;
    }
    const size_t s   = (proj_kind == 1) ? 1u : 0u;
    const size_t idx = ((rg * 2 + s) * bpr + static_cast<size_t>(cb)) * 4 + rr;
    return (exp_base + idx) * kQBlockBytes;
}

/// \brief Pure-scalar GPT-OSS Q4_1 (32x128, parallel_size=16) submatrix dequantizer into row-major BF16.
inline void dequant_q41_32x128_submatrix_bf16(const uint8_t* base,
                                              int K,
                                              int N,
                                              int vblocks,
                                              uint16_t* dst,
                                              int dst_stride,
                                              int n0,
                                              int k0,
                                              int n_valid,
                                              int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) return;
    if (!base || K <= 0 || N <= 0 || (K % kQCols) != 0 || (N % kQRows) != 0 ||
        (vblocks != 1 && vblocks != 2 && vblocks != 4)) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    if (n0 < 0 || k0 < 0 || n0 + n_valid > N || k0 + k_valid > K) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
    }

    const int n_lo = std::max(0, n0);
    const int n_hi = std::min(N, n0 + n_valid);
    const int k_lo = std::max(0, k0);
    const int k_hi = std::min(K, k0 + k_valid);
    if (n_lo >= n_hi || k_lo >= k_hi) return;

    const int bpr      = K / kQCols;
    const int rb_begin = n_lo / kQRows;
    const int rb_end   = (n_hi - 1) / kQRows;
    const int cb_begin = k_lo / kQCols;
    const int cb_end   = (k_hi - 1) / kQCols;

    float d_f[kQGroups][kQRows];
    float m_f[kQGroups][kQRows];

    for (int rb = rb_begin; rb <= rb_end; ++rb) {
        const int r_base = rb * kQRows;
        const int r_beg  = std::max(n_lo, r_base) - r_base;
        const int r_end  = std::min(n_hi, r_base + kQRows) - r_base;

        for (int cb = cb_begin; cb <= cb_end; ++cb) {
            const int c_base   = cb * kQCols;
            const int c_beg    = std::max(k_lo, c_base) - c_base;
            const int c_end    = std::min(k_hi, c_base + kQCols) - c_base;
            const uint8_t* blk = base + q41_block_offset(rb, cb, bpr, vblocks);

            const int g_beg = c_beg >> 5;
            const int g_end = (c_end - 1) >> 5;
            for (int g = g_beg; g <= g_end; ++g) {
                uint16_t dg[kQRows], mg[kQRows];
                std::memcpy(dg, blk + g * kQRows * sizeof(uint16_t), sizeof(dg));
                std::memcpy(mg, blk + 256 + g * kQRows * sizeof(uint16_t), sizeof(mg));
                for (int r = r_beg; r < r_end; ++r) {
                    d_f[g][r] = bf16_to_f32_scalar(dg[r]);
                    m_f[g][r] = bf16_to_f32_scalar(mg[r]);
                }
            }

            const uint8_t* qs = blk + 512;
            for (int c = c_beg; c < c_end; ++c) {
                const int g  = c >> 5;
                const int dk = (c_base + c) - k0;
                for (int r = r_beg; r < r_end; ++r) {
                    const int plane = r >> 4;
                    const int ri    = r & 15;
                    const uint8_t byte = qs[(plane * kQCols + c) * 8 + (ri >> 1)];
                    const uint8_t nib  = (ri & 1) ? static_cast<uint8_t>(byte >> 4)
                                                  : static_cast<uint8_t>(byte & 0x0F);
                    const int dn = (r_base + r) - n0;
                    dst[static_cast<size_t>(dn) * dst_stride + dk] =
                        f32_to_bf16_rne(d_f[g][r] * static_cast<float>(nib) + m_f[g][r]);
                }
            }
        }
    }
}

/// \brief Pure-scalar GPT-OSS MXFP4 (32x128, parallel_size=16, even/odd nibble split) expert submatrix
///        dequantizer into row-major BF16.
inline void dequant_mxfp4_32x128_submatrix_bf16(const uint8_t* layer_base,
                                                int expert_id,
                                                int proj_kind,
                                                int K,
                                                int N,
                                                uint16_t* dst,
                                                int dst_stride,
                                                int n0,
                                                int k0,
                                                int n_valid,
                                                int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) return;
    if (!layer_base || expert_id < 0 || proj_kind < 0 || proj_kind > 2 ||
        K <= 0 || N <= 0 || (K % kQCols) != 0 || (N % (4 * kQRows)) != 0) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    if (n0 < 0 || k0 < 0 || n0 + n_valid > N || k0 + k_valid > K) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
    }

    const int n_lo = std::max(0, n0);
    const int n_hi = std::min(N, n0 + n_valid);
    const int k_lo = std::max(0, k0);
    const int k_hi = std::min(K, k0 + k_valid);
    if (n_lo >= n_hi || k_lo >= k_hi) return;

    const int bpr      = K / kQCols;
    const int nrb      = N / kQRows;
    const int rb_begin = n_lo / kQRows;
    const int rb_end   = (n_hi - 1) / kQRows;
    const int cb_begin = k_lo / kQCols;
    const int cb_end   = (k_hi - 1) / kQCols;

    float sc_f[kQGroups][kQRows];

    for (int rb = rb_begin; rb <= rb_end; ++rb) {
        const int r_base = rb * kQRows;
        const int r_beg  = std::max(n_lo, r_base) - r_base;
        const int r_end  = std::min(n_hi, r_base + kQRows) - r_base;

        for (int cb = cb_begin; cb <= cb_end; ++cb) {
            const int c_base   = cb * kQCols;
            const int c_beg    = std::max(k_lo, c_base) - c_base;
            const int c_end    = std::min(k_hi, c_base + kQCols) - c_base;
            const uint8_t* blk = layer_base +
                mxfp4_expert_block_offset(expert_id, proj_kind, rb, cb, bpr, nrb);

            const int g_beg = c_beg >> 5;
            const int g_end = (c_end - 1) >> 5;
            for (int g = g_beg; g <= g_end; ++g) {
                for (int r = r_beg; r < r_end; ++r) {
                    sc_f[g][r] = mxfp4_scale_half_f32(blk[g * kQRows + r]);
                }
            }

            const uint8_t* qs = blk + 512;
            for (int c = c_beg; c < c_end; ++c) {
                const int g      = c >> 5;
                const int bc     = c >> 1;   // byte column in 0..63
                const int is_odd = c & 1;    // 0 -> part1 (bytes 0..7), 1 -> part2 (bytes 8..15)
                const int dk     = (c_base + c) - k0;
                for (int r = r_beg; r < r_end; ++r) {
                    const int plane    = r >> 4;
                    const int ri       = r & 15;
                    const uint8_t* p16 = qs + (plane * 64 + bc) * 16;
                    const uint8_t byte = p16[is_odd * 8 + (ri >> 1)];
                    const uint8_t nib  = (ri & 1) ? static_cast<uint8_t>(byte >> 4)
                                                  : static_cast<uint8_t>(byte & 0x0F);
                    const int dn = (r_base + r) - n0;
                    dst[static_cast<size_t>(dn) * dst_stride + dk] =
                        f32_to_bf16_rne(kMxfp4Lut2x[nib] * sc_f[g][r]);
                }
            }
        }
    }
}

#ifndef FLM_GPT_OSS_AIE2_HELPERS_ONLY

struct LayerWeightsView {
    const uint8_t* proj_weights       = nullptr;  // MXFP4 ffn_gate_up_down_exps
    const uint8_t* rms_o_bias_weights = nullptr;  // packed q/k/v bias, sink, router, rms, o_bias, q/k/v/o Q4_1
    const bf16*    host_sink          = nullptr;
    const bf16*    host_router_weight = nullptr;  // [32, router_D_padded]
    const bf16*    host_router_bias   = nullptr;  // [32]
    const bf16*    host_up_bias       = nullptr;  // [32, 2944]
    const bf16*    host_gate_bias     = nullptr;  // [32, 2944]
    const bf16*    host_down_bias     = nullptr;  // [32, 2944]
    bf16*          kv_cache           = nullptr;  // striped K03/K47/V03/V47
    bool           is_sliding         = false;
};

class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    /// \brief Run all transformer layers for L tokens starting at position L_begin.
    ///        x_seq holds [L, D_real] BF16 hidden states in-place (updated with final hidden states).
    void forward_layers(bf16* x_seq,
                        int L,
                        int L_begin,
                        const std::vector<LayerWeightsView>& layers,
                        int router_D_padded,
                        size_t K03_off,
                        size_t K47_off,
                        size_t V03_off,
                        size_t V47_off,
                        size_t s_K03_off,
                        size_t s_K47_off,
                        size_t s_V03_off,
                        size_t s_V47_off,
                        const float* inv_freq);

    /// \brief Final RMSNorm + Q4_1 (vblocks=2) lm_head projection for one hidden vector x_last[D_real].
    void compute_logits(bf16* logits_out,
                        const bf16* x_last,
                        const bf16* final_rms_weight,
                        const uint8_t* w_lm_head);

    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // FLM_GPT_OSS_AIE2_HELPERS_ONLY

}  // namespace flm::gpt_oss_aie2
