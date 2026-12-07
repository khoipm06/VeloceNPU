/// \file lfm3_multimodal_payload.hpp
/// \brief ABI-safe multimodal payload passed from the LFM3 AutoModel frontend into
///        `lfm3_npu::prefill(ids, void* payload)`.
/// \note Keep `src/include/models/lfm3/lfm3_multimodal_payload.hpp` and
///       `flm-dev-kit/FLM_DLL/include/models/lfm3/lfm3_multimodal_payload.hpp` identical.

#pragma once

#include <cstdint>
#include <vector>

namespace flm {
namespace lfm3 {

/// \brief One preprocessed image in LFM3-VL merge-block patch layout.
struct VisionImageInput {
    int grid_h = 0;                   ///< Patch grid height (multiple of spatial_merge_size = 2)
    int grid_w = 0;                   ///< Patch grid width  (multiple of spatial_merge_size = 2)
    int num_soft_tokens = 0;          ///< (grid_h * grid_w) / (merge_size * merge_size)
    std::vector<uint16_t> patches;    ///< BF16 [grid_h * grid_w, patch_dim], patch_dim = 3 * 2 * 16 * 16 = 1536
};

/// \brief One preprocessed audio clip in LFM3-Audio / LFM3-Omni log-mel layout.
struct AudioClipInput {
    int num_mel_bins = 128;           ///< Mel bins (128)
    int num_frames = 0;               ///< Number of STFT frames
    int num_soft_tokens = 0;          ///< ceil(num_frames / 8)
    std::vector<float> mel_features;  ///< FP32 [num_mel_bins, num_frames], mel-major (C-contiguous)
};

/// \brief Multimodal prefill payload for `lfm3_npu::prefill(ids, &payload)`.
struct MultimodalPayload {
    static constexpr uint64_t kMagic = 0x4C464D334D4D3031ULL; // "LFM3MM01"
    uint64_t magic = kMagic;
    int image_token_id = 125030;
    int audio_token_id = 125031;
    std::vector<VisionImageInput> images;
    std::vector<AudioClipInput> audios;
};

}  // namespace lfm3
}  // namespace flm
