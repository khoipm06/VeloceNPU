// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + 4-col Q4NX VLM adapter for qwen3vl_flash (Qwen3-VL-4B-Flash).

#ifndef __QWEN3VL_FLASH_AIE2_HPP__
#define __QWEN3VL_FLASH_AIE2_HPP__

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace flm::qwen3vl_flash_aie2 {

constexpr int kVisBlockN = 64;
constexpr int kVisBlockK = 512;

/// \brief Unpack a [n_valid, k_valid] submatrix from Qwen3-VL's block-col-major vision linear weight
///        layout `[N_pad/64][K_pad/512][64][512]` into row-major BF16 with stride `dst_stride`.
inline void unpack_vision_blocked_bf16_tile(const uint16_t* blocked,
                                            int K_pad,
                                            uint16_t* dst,
                                            int dst_stride,
                                            int n0,
                                            int k0,
                                            int n_valid,
                                            int k_valid) {
    const int k_blocks = K_pad / kVisBlockK;
    const int nb_begin = n0 / kVisBlockN;
    const int nb_end = (n0 + n_valid + kVisBlockN - 1) / kVisBlockN;
    const int kb_begin = k0 / kVisBlockK;
    const int kb_end = (k0 + k_valid + kVisBlockK - 1) / kVisBlockK;

    for (int nb = nb_begin; nb < nb_end; ++nb) {
        const int r_lo = std::max(0, n0 - nb * kVisBlockN);
        const int r_hi = std::min(kVisBlockN, n0 + n_valid - nb * kVisBlockN);
        for (int kb = kb_begin; kb < kb_end; ++kb) {
            const uint16_t* blk = blocked + (static_cast<size_t>(nb) * k_blocks + kb) * (kVisBlockN * kVisBlockK);
            const int c_lo = std::max(0, k0 - kb * kVisBlockK);
            const int c_hi = std::min(kVisBlockK, k0 + k_valid - kb * kVisBlockK);
            const int c_len = c_hi - c_lo;
            for (int r = r_lo; r < r_hi; ++r) {
                const uint16_t* src_row = blk + static_cast<size_t>(r) * kVisBlockK + c_lo;
                uint16_t* dst_row = dst + static_cast<size_t>(nb * kVisBlockN + r - n0) * dst_stride +
                                    (kb * kVisBlockK + c_lo - k0);
                std::memcpy(dst_row, src_row, static_cast<size_t>(c_len) * sizeof(uint16_t));
            }
        }
    }
}

/// \brief Fill Qwen3-VL interleaved 3-axis M-RoPE cos/sin table (`t, h, w` interleaved across
///        the first 60 frequency bins in groups of 3; bins >= 60 use temporal `t_idx`).
inline void fill_interleaved_mrope_cos_sin(float* cos_out,
                                           float* sin_out,
                                           int t_idx,
                                           int h_idx,
                                           int w_idx,
                                           int half_dh,
                                           const float* inv_freq) {
    const int interleaved_end = std::min(60, (half_dh / 3) * 3);
    int j = 0;
    for (; j < interleaved_end; j += 3) {
        const float a0 = inv_freq[j + 0] * static_cast<float>(t_idx);
        const float a1 = inv_freq[j + 1] * static_cast<float>(h_idx);
        const float a2 = inv_freq[j + 2] * static_cast<float>(w_idx);
        cos_out[j + 0] = std::cos(a0);
        sin_out[j + 0] = std::sin(a0);
        cos_out[j + 1] = std::cos(a1);
        sin_out[j + 1] = std::sin(a1);
        cos_out[j + 2] = std::cos(a2);
        sin_out[j + 2] = std::sin(a2);
    }
    for (; j < half_dh; ++j) {
        const float a = inv_freq[j] * static_cast<float>(t_idx);
        cos_out[j] = std::cos(a);
        sin_out[j] = std::sin(a);
    }
}

/// \brief Add deepstack vision residuals into `x_buf` rows marked by `vision_mask` using BF16 RNE.
/// \return Number of vision tokens consumed from `deepstack_feat`.
inline size_t apply_deepstack_residual_bf16(uint16_t* x_buf,
                                            const std::vector<bool>& vision_mask,
                                            const uint16_t* deepstack_feat,
                                            size_t deepstack_elems,
                                            int D) {
    auto bf_to_f = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        return std::bit_cast<float>(u);
    };
    auto f_to_bf = [](float f) -> uint16_t {
        uint32_t u = std::bit_cast<uint32_t>(f);
        if ((u & 0x7fffffffU) > 0x7f800000U) {
            return static_cast<uint16_t>((u >> 16) | 0x0040U);
        }
        const uint32_t lsb = (u >> 16) & 1U;
        u += 0x7fffU + lsb;
        return static_cast<uint16_t>(u >> 16);
    };

    size_t consumed = 0;
    const size_t n = vision_mask.size();
    const size_t stride = static_cast<size_t>(D);
    for (size_t t = 0; t < n; ++t) {
        if (!vision_mask[t]) continue;
        if ((consumed + 1) * stride > deepstack_elems) {
            throw std::runtime_error("qwen3vl_flash(aie2): deepstack vision feature pointer out of bounds");
        }
        uint16_t* row = x_buf + t * stride;
        const uint16_t* ds = deepstack_feat + consumed * stride;
        for (int d = 0; d < D; ++d) {
            row[d] = f_to_bf(bf_to_f(row[d]) + bf_to_f(ds[d]));
        }
        ++consumed;
    }
    return consumed;
}

}  // namespace flm::qwen3vl_flash_aie2

#ifndef FLM_QWEN3VL_FLASH_AIE2_HELPERS_ONLY
#include "qwen3vl_flash_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

struct qwen3vl_flash::Impl::aie2_state {
    struct layer_views {
        flm::q4nx::qmat q_proj;
        flm::q4nx::qmat k_proj;
        flm::q4nx::qmat v_proj;
        flm::q4nx::qmat o_proj;
        flm::q4nx::qmat ffn_up;
        flm::q4nx::qmat ffn_gate;
        flm::q4nx::qmat ffn_down;
    };

    struct vision_linear {
        int K_pad = 0;
        int N_pad = 0;
        int N_real = 0;
        buffer<bf16> weight;  // [N_pad/64][K_pad/512][64][512]
        buffer<bf16> bias;    // [N_pad]
    };

    struct vision_layer {
        buffer<bf16> norm1_w;
        buffer<bf16> norm1_b;
        buffer<bf16> norm2_w;
        buffer<bf16> norm2_b;
        vision_linear qkv;
        vision_linear proj;
        vision_linear fc1;
        vision_linear fc2;
    };

    struct vision_merger {
        buffer<bf16> norm_w;
        buffer<bf16> norm_b;
        vision_linear fc1;
        vision_linear fc2;
    };

    struct vision_weights {
        bool loaded = false;
        int output_dim = 0;
        buffer<bf16> patch_embed_w;
        buffer<bf16> patch_embed_b;
        buffer<bf16> pos_embed_w;
        std::vector<vision_layer> layers;
        std::vector<vision_merger> mergers;  // [0..2] deepstack (layers 5,11,17), [3] final merger
    };

    struct scratch_bufs {
        std::vector<uint16_t> x_buf;
        std::vector<uint16_t> h_buf;
        std::vector<uint16_t> mix_buf;
        std::vector<uint16_t> q;
        std::vector<uint16_t> k;
        std::vector<uint16_t> v;
        std::vector<uint16_t> attn_o;
        std::vector<uint16_t> up_buf;
        std::vector<uint16_t> gate_buf;
    };

    // runner MUST precede weight BOs so BOs destroy before the XRT device/context.
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    std::vector<flm::aie2::Q4MvWeightBo> proj_bos;
    flm::aie2::Q4MvWeightBo lm_head_bo;
    flm::q4nx::MappedEmbedding mapped_embedding;
    std::vector<layer_views> layers;
    flm::q4nx::qmat lm_head;
    vision_weights vision;
    scratch_bufs scratch;
    float rms_eps = 1e-6f;
    size_t dirty_rows = 0;
};

#endif

#endif
