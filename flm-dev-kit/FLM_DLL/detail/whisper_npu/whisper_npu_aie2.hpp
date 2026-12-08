// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for whisper_npu.

#ifndef __WHISPER_NPU_AIE2_HPP__
#define __WHISPER_NPU_AIE2_HPP__

#include "whisper_encoder.hpp"
#include "whisper_decoder.hpp"

#include <cstdint>
#include <memory>
#include <vector>

struct WhisperEncoder::aie2_state {
    struct EncLayer {
        std::vector<uint8_t> storage;
        flm::q4nx::qmat w_q, w_k, w_v, w_o, w_fc1, w_fc2;
    };
    struct XAttnLayer {
        std::vector<uint8_t> storage;
        flm::q4nx::qmat w_k, w_v;
    };

    flm::q4nx::Aie2LinearRunner* runner = nullptr;
    std::vector<EncLayer> layers;
    std::vector<XAttnLayer> xattn;
    std::vector<uint16_t> conv1_w; // [1280, 384] dense BF16
    std::vector<uint16_t> conv2_w; // [1280, 3840] dense BF16
};

struct WhisperDecoder::aie2_state {
    struct DecLayer {
        flm::aie2::Q4MvWeightBo bo;
        std::vector<uint8_t> storage;
        uint64_t off_sq = 0, off_sk = 0, off_sv = 0, off_so = 0;
        uint64_t off_cq = 0, off_co = 0, off_fc1 = 0, off_fc2 = 0;
        flm::q4nx::qmat w_sq, w_sk, w_sv, w_so, w_cq, w_co, w_fc1, w_fc2;
    };

    flm::q4nx::Aie2LinearRunner* runner = nullptr;
    flm::q4nx::MappedEmbedding mapped_embedding;
    std::vector<DecLayer> layers;
};

struct WhisperLMHeadAie2 {
    flm::q4nx::Aie2LinearRunner* runner = nullptr;
    uint32_t vocab_size = 0;
    uint32_t vocab_padded = 0;
    uint32_t hidden_size = 0;
    flm::aie2::Q4MvWeightBo lm_bo;
    std::vector<uint8_t> lm_storage;
    flm::q4nx::qmat lm_w{};
    std::vector<uint16_t> logits_padded;

    WhisperLMHeadAie2(uint32_t vocab_size, uint32_t hidden_size, flm::q4nx::Aie2LinearRunner* runner);
    void load_weights(Q4NX& q4nx, const flm::q4nx::MappedQ4nxReader* mapped);
    void execute(const buffer<bf16>& lm_head_x, buffer<bf16>& logits);
};

namespace flm::whisper_aie2 {

std::unique_ptr<flm::q4nx::Aie2LinearRunner> try_create_runner(
    const Whisper_Config& config, npu_xclbin_manager* npu_instance);

void load_all_weights(
    const Whisper_Config& config,
    Q4NX& q4nx,
    WhisperEncoder& encoder,
    WhisperDecoder& decoder,
    WhisperLMHeadAie2& lm_head,
    buffer<bf16>& final_layer_norm_weights,
    buffer<bf16>& final_layer_norm_biases);

void register_flusher(const void* engine, flm::q4nx::Aie2LinearRunner* runner);
void unregister_flusher(const void* engine);

} // namespace flm::whisper_aie2

#endif
