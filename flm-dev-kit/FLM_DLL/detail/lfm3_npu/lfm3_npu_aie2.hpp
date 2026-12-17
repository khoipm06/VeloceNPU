// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __LFM3_NPU_AIE2_HPP__
#define __LFM3_NPU_AIE2_HPP__

#include "lfm3_npu_detail.hpp"
#include "models/lfm3/lfm3_multimodal_payload.hpp"
#include "lfm3_vision.hpp"
#include "lfm3_audio.hpp"
#include "modules/aie2_gemm.hpp"
#include "modules/aie2_q4mv.hpp"

#include <memory>
#include <vector>

struct lfm3_npu::Impl::aie2_state {
    // Runner must be declared before BO fields so XRT BOs destroy while device context is alive.
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    std::vector<flm::aie2::Q4MvWeightBo> layer_proj_bo;
    flm::aie2::Q4MvWeightBo lm_head_bo;

    flm::q4nx::MappedEmbedding mapped_embedding;
    flm::lfm3::Lfm3VisionEncoder vision_encoder;
    flm::lfm3::Lfm3AudioEncoder audio_encoder;

    // Reusable per-pass host scratch buffers to avoid per-token heap allocations during decode.
    struct HostScratch {
        std::vector<uint16_t> emb_x, x, h, mix, last;
        std::vector<uint16_t> ffn_a, ffn_b;
        std::vector<uint16_t> conv_bcx, conv_y, conv_all;
        std::vector<uint16_t> attn_q, attn_k, attn_v, attn_g, attn_o;
        std::vector<uint16_t> attn_k_pack, attn_v_pair;
    } scratch;

    static const flm::aie2::Q4MvWeightBo& layer_bo(const Impl& self, size_t layer);
    static void linear_proj(Impl& self, uint16_t* y, int ldy, const lfm3_cpu::qmat& W,
                            const uint16_t* x, int ldx, int n, const char* tag);
    static void linear_proj_min(Impl& self, uint16_t* y, int ldy, const lfm3_cpu::qmat& W,
                                const uint16_t* x, int ldx, int n, const char* tag, int min_tokens);
    static void linear_proj_bo(Impl& self, uint16_t* y, int ldy, const lfm3_cpu::qmat& W,
                               const flm::aie2::Q4MvWeightBo& bo, uint64_t w_off,
                               const uint16_t* x, int ldx, int n, const char* tag);
    static void dense_bf16_proj(Impl& self, uint16_t* y, int ldy, const uint16_t* W, int out_dim, int in_dim,
                                const uint16_t* x, int ldx, int n, const char* tag, int min_tokens);
    static void ffn_block(Impl& self, uint32_t layer, const lfm3_layer_weights& w,
                          const uint16_t* h, uint16_t* out, int n);
    static void conv_core(Impl& self, int layer, const lfm3_layer_weights& w,
                          const uint16_t* bcx, uint16_t* y, int n);
    static void conv_block(Impl& self, int layer, const lfm3_layer_weights& w,
                           const uint16_t* h, uint16_t* out, int n);
    static void attn_norm_rope_cache(Impl& self, int layer, const lfm3_layer_weights& w,
                                     uint16_t* q, uint16_t* k, const uint16_t* v, int n, int pos0);
    static void attn_host_core(Impl& self, int layer, const lfm3_layer_weights& w,
                               const uint16_t* q, const uint16_t* gate, uint16_t* o, int n, int pos0);
    static void attention_block(Impl& self, int layer, const lfm3_layer_weights& w,
                                const uint16_t* h, uint16_t* out, int n, int pos0);
    static void host_layer(Impl& self, uint32_t li, uint16_t* x, uint16_t* h, uint16_t* mix, int n, int pos0);
    static buffer<bf16> run_embeds(Impl& self, const uint16_t* embeds, int n, bool want_logits);
};

#endif
