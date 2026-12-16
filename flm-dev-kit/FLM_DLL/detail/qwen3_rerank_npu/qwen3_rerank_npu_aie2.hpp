// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for qwen3_rerank_npu.

#ifndef __QWEN3_RERANK_NPU_AIE2_HPP__
#define __QWEN3_RERANK_NPU_AIE2_HPP__

#include "qwen3_rerank_npu_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

#include <memory>
#include <vector>

struct qwen3_rerank_npu::Impl::aie2_state {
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
        std::vector<uint16_t> h_buf;
        std::vector<uint16_t> mix_buf;
        std::vector<uint16_t> q;
        std::vector<uint16_t> k;
        std::vector<uint16_t> v;
        std::vector<uint16_t> attn_o;
        std::vector<uint16_t> up_buf;
        std::vector<uint16_t> gate_buf;
        std::vector<uint16_t> last;
    };

    float rms_eps = qwen3_rerank_desc::rms_eps;
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    flm::q4nx::MappedEmbedding mapped_embedding;
    std::vector<layer_views> layers;
    flm::q4nx::qmat lm_head;
    scratch_buffers scratch;
};

#endif
