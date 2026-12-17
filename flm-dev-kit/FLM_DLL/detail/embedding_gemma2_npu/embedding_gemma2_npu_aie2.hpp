// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for embedding_gemma2_npu (text, vision, and audio).
#pragma once

#include <memory>
#include <vector>

#include "lm_config.hpp"
#include "models/embedding_gemma2/embedding_gemma2_npu.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

namespace eg2_aie2 {

class Aie2Engine {
public:
    Aie2Engine(LM_Config config, npu_xclbin_manager* npu);
    ~Aie2Engine();

    Aie2Engine(const Aie2Engine&) = delete;
    Aie2Engine& operator=(const Aie2Engine&) = delete;

    void load_weights(Q4NX& q4nx);
    std::vector<float> run(const std::vector<int>& ids,
                           const std::vector<eg2_embed_span>& spans,
                           std::vector<std::vector<float>>* hidden);
    std::vector<float> encode_images(const eg2_image_payload_t& images);
    std::vector<float> encode_audios(const eg2_audio_payload_t& audios);

    bool has_vision() const noexcept;
    bool has_audio() const noexcept;

private:
    struct State;
    std::unique_ptr<State> st_;
};

} // namespace eg2_aie2
