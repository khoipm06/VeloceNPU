// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for nanbeige_npu.

#ifndef __NANBEIGE_NPU_AIE2_HPP__
#define __NANBEIGE_NPU_AIE2_HPP__

#include "nanbeige_npu_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

#include <memory>
#include <vector>

struct nanbeige_npu::Impl::aie2_state {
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

    float rms_eps = 1e-5f;
    // runner MUST precede weight BOs so BOs destroy before the XRT device/context.
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    std::vector<flm::aie2::Q4MvWeightBo> proj_bos;
    flm::aie2::Q4MvWeightBo lm_head_bo;
    flm::q4nx::MappedEmbedding mapped_embedding;
    std::vector<layer_views> layers;
    flm::q4nx::qmat lm_head;
    scratch_buffers scratch;
};

#endif
