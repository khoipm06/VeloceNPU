// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for lfm2_npu.

#ifndef __LFM2_NPU_AIE2_HPP__
#define __LFM2_NPU_AIE2_HPP__

#include "lfm2_npu_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

#include <memory>
#include <vector>

struct lfm2_npu::Impl::aie2_state {
    struct layer_qmats {
        flm::q4nx::qmat q_proj, k_proj, v_proj, o_proj;
        flm::q4nx::qmat conv_in, conv_out;
        flm::q4nx::qmat ffn_up, ffn_gate, ffn_down;
    };
    struct scratch_buffers {
        std::vector<uint16_t> x_buf;
        std::vector<uint16_t> h_buf;
        std::vector<uint16_t> mix_buf;
        std::vector<uint16_t> up_buf;
        std::vector<uint16_t> gate_buf;
        std::vector<uint16_t> q;
        std::vector<uint16_t> k;
        std::vector<uint16_t> v;
        std::vector<uint16_t> attn_o;
        std::vector<uint16_t> bcx;
        std::vector<uint16_t> conv_y;
        std::vector<uint16_t> conv_all;
        std::vector<uint16_t> last;
    };

    float rms_eps = 1e-5f;
    // runner MUST precede weight BOs so BOs destroy before the XRT device/context.
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    std::vector<flm::aie2::Q4MvWeightBo> proj_bos;
    flm::aie2::Q4MvWeightBo lm_head_bo;
    flm::q4nx::MappedEmbedding mapped_embedding;
    std::vector<layer_qmats> layers;
    flm::q4nx::qmat lm_head{};
    scratch_buffers scratch;
};

#endif
