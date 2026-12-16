// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + 4-col Q4NX VLM adapter for qwen2vl_npu (Qwen2.5-VL-3B-Instruct).

#ifndef __QWEN2VL_NPU_AIE2_HPP__
#define __QWEN2VL_NPU_AIE2_HPP__

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace flm::qwen2vl_aie2 {

constexpr int kVisBlockN = 64;
constexpr int kVisBlockK = 256;

/// \brief Unpack a [n_valid, k_valid] submatrix from Qwen2.5-VL's block-col-major vision linear weight
///        layout `[N_pad/64][K_pad/256][64][256]` into row-major BF16 with stride `dst_stride`.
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

/// \brief Build Qwen2.5-VL vision window permutation indices, per-window cumulative boundaries
///        (`cu_window_seqlens`), per-image full boundaries (`cu_full_seqlens`), and 2D RoPE cos/sin tables.
inline void build_vision_window_and_rope(const std::vector<std::pair<int, int>>& image_hw,
                                         int spatial_merge_size,
                                         int patch_size,
                                         int window_pixel_size,
                                         int head_dim,
                                         std::vector<int>& window_index,
                                         std::vector<int>& cu_window_seqlens,
                                         std::vector<int>& cu_full_seqlens,
                                         std::vector<float>& cos_emb,
                                         std::vector<float>& sin_emb) {
    int seq_len = 0;
    for (const auto& [h, w] : image_hw) {
        seq_len += h * w;
    }
    window_index.clear();
    window_index.reserve(static_cast<size_t>(seq_len));
    cu_window_seqlens.clear();
    cu_window_seqlens.push_back(0);
    cu_full_seqlens.clear();
    cu_full_seqlens.push_back(0);

    std::vector<std::pair<int, int>> pos_ids;
    pos_ids.reserve(static_cast<size_t>(seq_len));

    const int vit_merger_window_size = window_pixel_size / spatial_merge_size / patch_size;
    const int merge_sq = spatial_merge_size * spatial_merge_size;
    int current_seq_offset = 0;

    for (const auto& [h, w] : image_hw) {
        const int h_blocks = h / spatial_merge_size;
        const int w_blocks = w / spatial_merge_size;
        for (int hb = 0; hb < h_blocks; ++hb) {
            for (int wb = 0; wb < w_blocks; ++wb) {
                for (int hi = 0; hi < spatial_merge_size; ++hi) {
                    for (int wi = 0; wi < spatial_merge_size; ++wi) {
                        pos_ids.emplace_back(hb * spatial_merge_size + hi, wb * spatial_merge_size + wi);
                    }
                }
            }
        }
        const int pad_h = (vit_merger_window_size - h_blocks % vit_merger_window_size) % vit_merger_window_size;
        const int pad_w = (vit_merger_window_size - w_blocks % vit_merger_window_size) % vit_merger_window_size;
        const int num_wh = (h_blocks + pad_h) / vit_merger_window_size;
        const int num_ww = (w_blocks + pad_w) / vit_merger_window_size;
        for (int wh = 0; wh < num_wh; ++wh) {
            for (int ww = 0; ww < num_ww; ++ww) {
                int win_tokens = 0;
                for (int i = 0; i < vit_merger_window_size; ++i) {
                    for (int j = 0; j < vit_merger_window_size; ++j) {
                        const int gh = wh * vit_merger_window_size + i;
                        const int gw = ww * vit_merger_window_size + j;
                        if (gh < h_blocks && gw < w_blocks) {
                            const int rel_block = gh * w_blocks + gw;
                            const int base_tok = current_seq_offset + rel_block * merge_sq;
                            for (int k = 0; k < merge_sq; ++k) {
                                window_index.push_back(base_tok + k);
                            }
                            win_tokens += merge_sq;
                        }
                    }
                }
                if (win_tokens > 0) {
                    cu_window_seqlens.push_back(cu_window_seqlens.back() + win_tokens);
                }
            }
        }
        current_seq_offset += h * w;
        cu_full_seqlens.push_back(current_seq_offset);
    }

    const int dim = head_dim / 2;
    const int half_dim = dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half_dim));
    for (int i = 0; i < half_dim; ++i) {
        inv_freq[static_cast<size_t>(i)] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(dim));
    }

    cos_emb.assign(static_cast<size_t>(seq_len) * head_dim, 0.0f);
    sin_emb.assign(static_cast<size_t>(seq_len) * head_dim, 0.0f);
    for (int i = 0; i < seq_len; ++i) {
        const auto [ph, pw] = pos_ids[static_cast<size_t>(window_index[static_cast<size_t>(i)])];
        float* cp = cos_emb.data() + static_cast<size_t>(i) * head_dim;
        float* sp = sin_emb.data() + static_cast<size_t>(i) * head_dim;
        for (int k = 0; k < half_dim; ++k) {
            const float ah = static_cast<float>(ph) * inv_freq[static_cast<size_t>(k)];
            const float ch = std::cos(ah), sh = std::sin(ah);
            cp[k] = cp[dim + k] = ch;
            sp[k] = sp[dim + k] = sh;

            const float aw = static_cast<float>(pw) * inv_freq[static_cast<size_t>(k)];
            const float cw = std::cos(aw), sw = std::sin(aw);
            cp[half_dim + k] = cp[dim + half_dim + k] = cw;
            sp[half_dim + k] = sp[dim + half_dim + k] = sw;
        }
    }
}

/// \brief Fill Qwen2.5-VL 3-axis M-RoPE cos/sin table (`mrope_section = [16, 24, 24]` for DH=128).
inline void fill_mrope_cos_sin(float* cos_out,
                               float* sin_out,
                               int t_idx,
                               int h_idx,
                               int w_idx,
                               int half_dh,
                               const float* inv_freq) {
    const int s0 = std::min(16, half_dh);
    const int s1 = std::min(40, half_dh);
    for (int j = 0; j < s0; ++j) {
        const float a = inv_freq[j] * static_cast<float>(t_idx);
        cos_out[j] = std::cos(a);
        sin_out[j] = std::sin(a);
    }
    for (int j = s0; j < s1; ++j) {
        const float a = inv_freq[j] * static_cast<float>(h_idx);
        cos_out[j] = std::cos(a);
        sin_out[j] = std::sin(a);
    }
    for (int j = s1; j < half_dh; ++j) {
        const float a = inv_freq[j] * static_cast<float>(w_idx);
        cos_out[j] = std::cos(a);
        sin_out[j] = std::sin(a);
    }
}

}  // namespace flm::qwen2vl_aie2

#ifndef FLM_QWEN2VL_AIE2_HELPERS_ONLY
#include "qwen2vl_npu_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

struct qwen2vl_npu::Impl::aie2_state {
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
        buffer<bf16> weight;  // [N_pad/64][K_pad/256][64][256]
        buffer<bf16> bias;    // [N_pad]
    };

    struct vision_layer {
        buffer<bf16> norm1;
        buffer<bf16> norm2;
        vision_linear q, k, v, o;
        vision_linear gate, up, down;
    };

    struct vision_weights {
        bool loaded = false;
        buffer<bf16> patch_embed;
        buffer<bf16> post_norm;
        std::vector<vision_layer> layers;
        vision_linear merger_fc1;
        vision_linear merger_fc2;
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
};

#endif

#endif
