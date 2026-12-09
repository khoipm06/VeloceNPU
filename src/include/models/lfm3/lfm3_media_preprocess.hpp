/// \file lfm3_media_preprocess.hpp
/// \brief Pure, CPU-testable media preprocessing helpers for LiquidAI LFM3-VL,
///        LFM3-Audio, and LFM3-Omni checkpoints.
/// \note Matches upstream HuggingFace `Lfm3VlImageProcessor` and
///       `Lfm3OmniFeatureExtractor` math and tensor layouts exactly.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flm {
namespace lfm3 {

inline uint16_t media_f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline bool media_is_finite_f32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return ((u >> 23) & 0xFFu) != 0xFFu;
}

/// \brief Exact port of `image_processing_lfm3_vl.py::smart_resize`.
/// \return `{resized_height, resized_width}` both positive multiples of `factor`.
inline std::pair<int, int> lfm3_smart_resize(int height, int width,
                                             int factor = 32,
                                             int min_pixels = 65536,
                                             int max_pixels = 1048576) {
    if (height <= 0 || width <= 0 || factor <= 0 || min_pixels <= 0 || max_pixels < min_pixels) {
        throw std::invalid_argument("lfm3_smart_resize: invalid dimensions or pixel bounds");
    }
    const double hi = static_cast<double>(std::max(height, width));
    const double lo = static_cast<double>(std::min(height, width));
    if (hi / lo > 200.0) {
        throw std::invalid_argument("lfm3_smart_resize: aspect ratio exceeds 200");
    }

    const int64_t f64 = static_cast<int64_t>(factor);
    int64_t h_bar = std::max(f64, static_cast<int64_t>(std::llround(static_cast<double>(height) / factor)) * f64);
    int64_t w_bar = std::max(f64, static_cast<int64_t>(std::llround(static_cast<double>(width) / factor)) * f64);
    const double area_d = static_cast<double>(h_bar) * static_cast<double>(w_bar);
    if (area_d > static_cast<double>(max_pixels)) {
        const double beta = std::sqrt((static_cast<double>(height) * static_cast<double>(width)) /
                                      static_cast<double>(max_pixels));
        h_bar = std::max(f64, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / factor)) * f64);
        w_bar = std::max(f64, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / factor)) * f64);
    } else if (area_d < static_cast<double>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(height) * static_cast<double>(width)));
        h_bar = std::max(f64, static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / factor)) * f64);
        w_bar = std::max(f64, static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / factor)) * f64);
    }
    if (h_bar <= 0 || w_bar <= 0 ||
        h_bar > std::numeric_limits<int>::max() || w_bar > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("lfm3_smart_resize: resized dimensions exceed int range");
    }
    return {static_cast<int>(h_bar), static_cast<int>(w_bar)};
}

/// \brief Exact port of `Lfm3VlImageProcessor::patchify` for a single still image.
/// \param norm_chw Normalized planar RGB `[C=3, H, W]` FP32.
/// \param out_patches BF16 `[grid_h * grid_w, C * temporal_patch_size * patch_size * patch_size]`.
/// \note Still images repeat the frame across `temporal_patch_size` INSIDE `C` and OUTSIDE `(p_h, p_w)`,
///       producing flattened per-patch layout `[C=3, T=2, p_h=16, p_w=16]` in merge-block order
///       `[grid_h/merge, grid_w/merge, merge, merge]`.
inline void lfm3_patchify_chw(const float* norm_chw,
                              int height,
                              int width,
                              int patch_size,
                              int merge_size,
                              int temporal_patch_size,
                              std::vector<uint16_t>& out_patches,
                              int& grid_h,
                              int& grid_w,
                              int& num_soft_tokens) {
    if (!norm_chw || height <= 0 || width <= 0 || patch_size <= 0 || merge_size <= 0 ||
        temporal_patch_size <= 0) {
        throw std::invalid_argument("lfm3_patchify_chw: invalid image or patch geometry");
    }
    const int64_t factor = static_cast<int64_t>(patch_size) * static_cast<int64_t>(merge_size);
    if (factor <= 0 || (static_cast<int64_t>(height) % factor) != 0 ||
        (static_cast<int64_t>(width) % factor) != 0) {
        throw std::invalid_argument("lfm3_patchify_chw: invalid image or patch geometry");
    }
    grid_h = height / patch_size;
    grid_w = width / patch_size;
    const int mh_blocks = grid_h / merge_size;
    const int mw_blocks = grid_w / merge_size;
    const int64_t soft64 = static_cast<int64_t>(mh_blocks) * static_cast<int64_t>(mw_blocks);
    if (soft64 <= 0 || soft64 > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("lfm3_patchify_chw: soft token count overflow");
    }
    num_soft_tokens = static_cast<int>(soft64);

    constexpr int C = 3;
    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (static_cast<size_t>(patch_size) > max_sz / static_cast<size_t>(patch_size)) {
        throw std::invalid_argument("lfm3_patchify_chw: patch area overflow");
    }
    const size_t patch_area = static_cast<size_t>(patch_size) * static_cast<size_t>(patch_size);
    if (static_cast<size_t>(temporal_patch_size) > max_sz / static_cast<size_t>(C) ||
        static_cast<size_t>(C) * static_cast<size_t>(temporal_patch_size) > max_sz / patch_area) {
        throw std::invalid_argument("lfm3_patchify_chw: patch dimension overflow");
    }
    const size_t patch_dim = static_cast<size_t>(C) * static_cast<size_t>(temporal_patch_size) * patch_area;
    if (static_cast<size_t>(grid_h) > max_sz / static_cast<size_t>(grid_w) ||
        static_cast<size_t>(height) > max_sz / static_cast<size_t>(width)) {
        throw std::invalid_argument("lfm3_patchify_chw: image grid overflow");
    }
    const size_t n_patches = static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w);
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    if (hw > max_sz / static_cast<size_t>(C) || n_patches > max_sz / patch_dim) {
        throw std::invalid_argument("lfm3_patchify_chw: output buffer size overflow");
    }

    out_patches.resize(n_patches * patch_dim);
    size_t p_idx = 0;
    for (int bh = 0; bh < mh_blocks; ++bh) {
        for (int bw = 0; bw < mw_blocks; ++bw) {
            for (int ih = 0; ih < merge_size; ++ih) {
                const int r0 = (bh * merge_size + ih) * patch_size;
                for (int iw = 0; iw < merge_size; ++iw) {
                    const int c0 = (bw * merge_size + iw) * patch_size;
                    uint16_t* dst = out_patches.data() + p_idx * patch_dim;
                    for (int ch = 0; ch < C; ++ch) {
                        const float* plane = norm_chw + static_cast<size_t>(ch) * hw;
                        // Pack one [patch_size, patch_size] tile, then duplicate across temporal_patch_size.
                        uint16_t* ch_dst = dst + static_cast<size_t>(ch) * static_cast<size_t>(temporal_patch_size) * patch_area;
                        for (int ph = 0; ph < patch_size; ++ph) {
                            const float* src_row = plane + static_cast<size_t>(r0 + ph) * static_cast<size_t>(width) + c0;
                            uint16_t* t0_row = ch_dst + static_cast<size_t>(ph) * static_cast<size_t>(patch_size);
                            for (int pw = 0; pw < patch_size; ++pw) {
                                t0_row[pw] = media_f2bf(src_row[pw]);
                            }
                        }
                        for (int tp = 1; tp < temporal_patch_size; ++tp) {
                            std::memcpy(ch_dst + static_cast<size_t>(tp) * patch_area,
                                        ch_dst, patch_area * sizeof(uint16_t));
                        }
                    }
                    ++p_idx;
                }
            }
        }
    }
}

/// \brief Exact port of `Lfm3OmniFeatureExtractor::pad_length`.
inline int lfm3_audio_pad_length(int num_samples, int n_fft = 400, int hop_length = 160) {
    if (n_fft <= 0 || hop_length <= 0) {
        throw std::invalid_argument("lfm3_audio_pad_length: n_fft and hop_length must be positive");
    }
    if (num_samples <= 0) return n_fft;
    if (num_samples < n_fft) return n_fft;
    const int64_t rem = static_cast<int64_t>(num_samples - n_fft) % static_cast<int64_t>(hop_length);
    const int64_t padded = (rem == 0)
        ? static_cast<int64_t>(num_samples)
        : (static_cast<int64_t>(num_samples) + (static_cast<int64_t>(hop_length) - rem));
    if (padded > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("lfm3_audio_pad_length: padded length exceeds int range");
    }
    return static_cast<int>(padded);
}

/// \brief Exact port of `Lfm3OmniFeatureExtractor::num_frames`.
inline int lfm3_audio_num_frames(int num_samples, int n_fft = 400, int hop_length = 160) {
    const int padded = lfm3_audio_pad_length(num_samples, n_fft, hop_length);
    return 1 + (padded - n_fft) / hop_length;
}

/// \brief Exact port of `Lfm3OmniFeatureExtractor::num_encoder_tokens` (`ceil(num_frames / stride)`).
inline int lfm3_audio_num_tokens(int num_frames, int encoder_stride = 8) {
    if (num_frames <= 0 || encoder_stride <= 0) return 0;
    return 1 + (num_frames - 1) / encoder_stride;
}

/// \brief Convert time-major power mel `[num_frames, num_mel_bins]` into mel-major normalized log10 mel `[num_mel_bins, num_frames]`.
inline void lfm3_finalize_log_mel_transposed(const float* mel_t_major,
                                             int num_frames,
                                             int num_mel_bins,
                                             float log_floor,
                                             float norm_offset,
                                             float norm_divisor,
                                             std::vector<float>& out_mel_major) {
    if (!mel_t_major || num_frames <= 0 || num_mel_bins <= 0 ||
        !media_is_finite_f32(norm_divisor) || norm_divisor == 0.0f) {
        throw std::invalid_argument("lfm3_finalize_log_mel_transposed: invalid arguments");
    }
    out_mel_major.resize(static_cast<size_t>(num_mel_bins) * static_cast<size_t>(num_frames));
    const float inv_div = 1.0f / norm_divisor;
    for (int m = 0; m < num_mel_bins; ++m) {
        float* dst_row = out_mel_major.data() + static_cast<size_t>(m) * static_cast<size_t>(num_frames);
        for (int t = 0; t < num_frames; ++t) {
            const float p = mel_t_major[static_cast<size_t>(t) * static_cast<size_t>(num_mel_bins) + static_cast<size_t>(m)];
            const float lm = (p > 0.0f) ? std::max(std::log10(p), log_floor) : log_floor;
            dst_row[t] = (lm + norm_offset) * inv_div;
        }
    }
}

/// \brief Expand single `<|image|>` and `<|audio|>` placeholder tokens into `img_counts[i]` / `aud_counts[j]` copies.
inline std::vector<int> lfm3_expand_media_tokens(const std::vector<int>& raw_tokens,
                                                 int image_token_id,
                                                 const std::vector<int>& img_counts,
                                                 int audio_token_id,
                                                 const std::vector<int>& aud_counts) {
    size_t extra = 0;
    for (int c : img_counts) extra += static_cast<size_t>(std::max(0, c));
    for (int c : aud_counts) extra += static_cast<size_t>(std::max(0, c));

    std::vector<int> out;
    out.reserve(raw_tokens.size() + extra);

    size_t img_i = 0;
    size_t aud_i = 0;
    for (int tok : raw_tokens) {
        if (!img_counts.empty() && tok == image_token_id) {
            if (img_i >= img_counts.size()) {
                throw std::runtime_error("lfm3_expand_media_tokens: more <|image|> placeholders in prompt than images");
            }
            const int cnt = img_counts[img_i++];
            if (cnt < 0) {
                throw std::invalid_argument("lfm3_expand_media_tokens: negative image token count");
            }
            out.insert(out.end(), static_cast<size_t>(cnt), image_token_id);
        } else if (!aud_counts.empty() && tok == audio_token_id) {
            if (aud_i >= aud_counts.size()) {
                throw std::runtime_error("lfm3_expand_media_tokens: more <|audio|> placeholders in prompt than audio clips");
            }
            const int cnt = aud_counts[aud_i++];
            if (cnt < 0) {
                throw std::invalid_argument("lfm3_expand_media_tokens: negative audio token count");
            }
            out.insert(out.end(), static_cast<size_t>(cnt), audio_token_id);
        } else {
            out.push_back(tok);
        }
    }
    if (img_i != img_counts.size()) {
        throw std::runtime_error("lfm3_expand_media_tokens: fewer <|image|> placeholders in prompt (" +
                                 std::to_string(img_i) + ") than images (" + std::to_string(img_counts.size()) + ")");
    }
    if (aud_i != aud_counts.size()) {
        throw std::runtime_error("lfm3_expand_media_tokens: fewer <|audio|> placeholders in prompt (" +
                                 std::to_string(aud_i) + ") than audio clips (" + std::to_string(aud_counts.size()) + ")");
    }
    return out;
}

/// \brief Dimension-aware non-zero 64-bit FNV-1a content hash for multimodal prefix caching.
/// \note Mixes `(dim0, dim1)` (e.g. `(grid_h, grid_w)` for images or `(num_mel_bins, num_frames)` for audio)
///       before the payload bytes so transposed images with identical solid pixel values never collide.
inline uint64_t lfm3_media_content_hash(uint64_t domain_seed,
                                        int dim0,
                                        int dim1,
                                        const void* data,
                                        size_t bytes) {
    constexpr uint64_t kFnvPrime = 1099511628211ull;
    uint64_t h = domain_seed;
    const uint64_t dims = (static_cast<uint64_t>(static_cast<uint32_t>(dim0)) << 32) |
                          static_cast<uint64_t>(static_cast<uint32_t>(dim1));
    for (int i = 0; i < 8; ++i) {
        h ^= (dims >> (i * 8)) & 0xFFu;
        h *= kFnvPrime;
    }
    if (bytes > 0 && data == nullptr) {
        throw std::invalid_argument("lfm3_media_content_hash: null data with non-zero byte count");
    }
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h != 0 ? h : 1ull;
}

}  // namespace lfm3
}  // namespace flm
