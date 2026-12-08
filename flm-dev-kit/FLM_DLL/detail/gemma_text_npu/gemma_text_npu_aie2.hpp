// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for gemma_text_npu.

#ifndef __GEMMA_TEXT_NPU_AIE2_HPP__
#define __GEMMA_TEXT_NPU_AIE2_HPP__

#include "gemma_text_npu_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct gemma_text_npu::Impl::aie2_state {
    static constexpr int UP_GATE_SLICE = 256;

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

    uint32_t padded_d = 0;
    uint32_t padded_d_rows = 0;
    uint32_t vocab_size = 0;
    uint32_t vocab_padded = 0;
    float rms_eps = 1e-6f;
    float attn_scale = 0.0625f;
    layer_offsets offsets;

    // runner MUST precede weight BOs so BOs destroy before the XRT device/context.
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    std::vector<flm::aie2::Q4MvWeightBo> proj_bos;
    flm::aie2::Q4MvWeightBo lm_head_bo;
    buffer<u8> lm_head_weights;
    buffer<bf16> logits_buf;
    flm::q4nx::MappedEmbedding mapped_embedding;
    std::vector<layer_views> layers;
    flm::q4nx::qmat lm_head{};
    scratch_buffers scratch;
};

#endif
