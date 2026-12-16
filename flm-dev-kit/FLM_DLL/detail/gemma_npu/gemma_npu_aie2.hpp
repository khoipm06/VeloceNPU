// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for gemma_npu (Gemma 3 4B / MedGemma / TranslateGemma VLM).

#ifndef __GEMMA_NPU_AIE2_HPP__
#define __GEMMA_NPU_AIE2_HPP__

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace flm::gemma_aie2 {

/// \brief Unpack a [n_valid, k_valid] BF16 submatrix from Gemma3's block-column-major
///        SigLIP vision weight layout `[N_pad / 64][K_pad / 256][64][256]` into row-major
///        BF16 with row stride `dst_stride` (for GemmEngine::gemm_bf16_tiled).
inline void unpack_vision_blocked_bf16_tile(const uint16_t* B_blocked,
                                            int K_pad,
                                            uint16_t* dst,
                                            int dst_stride,
                                            int n0,
                                            int k0,
                                            int n_valid,
                                            int k_valid) {
    constexpr int kBlockN = 64;
    constexpr int kBlockK = 256;
    const int k_blocks = K_pad / kBlockK;
    for (int r = 0; r < n_valid; ++r) {
        const int n = n0 + r;
        const int nb = n / kBlockN;
        const int dn = n % kBlockN;
        uint16_t* out_row = dst + static_cast<size_t>(r) * dst_stride;
        int c = 0;
        while (c < k_valid) {
            const int k = k0 + c;
            const int kb = k / kBlockK;
            const int dk = k % kBlockK;
            const int take = std::min(kBlockK - dk, k_valid - c);
            const uint16_t* src = B_blocked
                + ((static_cast<size_t>(nb) * k_blocks + kb) * kBlockN + dn) * kBlockK + dk;
            std::memcpy(out_row + c, src, static_cast<size_t>(take) * sizeof(uint16_t));
            c += take;
        }
    }
}

}  // namespace flm::gemma_aie2

#ifndef FLM_GEMMA_AIE2_HELPERS_ONLY
#include "gemma_npu_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

struct gemma_npu::Impl::aie2_state {
    struct layer_offsets {
        size_t q_off = 0;
        size_t k_off = 0;
        size_t v_off = 0;
        size_t o_off = 0;
        size_t upgate_off = 0;
        size_t down_off = 0;
        size_t total_bytes = 0;
    };
    struct layer_views {
        flm::q4nx::qmat q_proj;
        flm::q4nx::qmat k_proj;
        flm::q4nx::qmat v_proj;
        flm::q4nx::qmat o_proj;
        flm::q4nx::qmat ffn_up;
        flm::q4nx::qmat ffn_gate;
        flm::q4nx::qmat ffn_down;
    };
    struct scratch_buffers {
        std::vector<uint16_t> x_buf;
        std::vector<uint16_t> h_pad;
        std::vector<uint16_t> mix_buf;
        std::vector<uint16_t> q;
        std::vector<uint16_t> k;
        std::vector<uint16_t> v;
        std::vector<uint16_t> attn_o;
        std::vector<uint16_t> up_buf;
        std::vector<uint16_t> gate_buf;
        std::vector<uint16_t> last_pad;
    };
    struct vision_state {
        int hidden_padded = 0;
        int inter_padded = 0;
        int seq_per_image = 0;
        bool loaded = false;

        buffer<bf16> conv2d_w;
        buffer<bf16> conv2d_b;
        buffer<bf16> pos_emb;

        std::vector<buffer<bf16>> ln1_w, ln1_b;
        std::vector<buffer<bf16>> ln2_w, ln2_b;
        std::vector<buffer<bf16>> q_w, q_b;
        std::vector<buffer<bf16>> k_w, k_b;
        std::vector<buffer<bf16>> v_w, v_b;
        std::vector<buffer<bf16>> o_w, o_b;
        std::vector<buffer<bf16>> fc1_w, fc1_b;
        std::vector<buffer<bf16>> fc2_w, fc2_b;

        buffer<bf16> post_ln_w, post_ln_b;
        buffer<bf16> mm_rms_w;
        buffer<bf16> mm_proj_w;
    };

    uint32_t padded_d = 0;
    uint32_t padded_d_rows = 0;
    uint32_t vocab_size = 0;
    uint32_t vocab_padded = 0;
    int up_gate_slice = 512;
    float rms_eps = 1e-6f;
    float attn_scale = 0.0625f;
    layer_offsets offsets;

    // runner MUST precede weight BOs so BOs destroy before the XRT device/context.
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    std::vector<flm::aie2::Q4MvWeightBo> proj_bos;
    flm::aie2::Q4MvWeightBo lm_head_bo;
    buffer<u8> lm_head_weights_aie2;
    buffer<bf16> logits_buf;
    flm::q4nx::MappedEmbedding mapped_embedding;
    std::vector<layer_views> layers;
    flm::q4nx::qmat lm_head{};
    scratch_buffers scratch;
    std::unique_ptr<vision_state> vision;
};
#endif

#endif
