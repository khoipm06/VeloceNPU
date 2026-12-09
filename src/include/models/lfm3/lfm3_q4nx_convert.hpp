/// \file lfm3_q4nx_convert.hpp
/// \brief Streaming C++20 safetensors-to-Q4NX converter for LFM3 text and multimodal
///        (LFM3-VL-2B, LFM3-Audio-2B, LFM3-Omni-2B) checkpoints.
/// \note Zero Python/PyTorch/XRT dependencies; safe to invoke both in-band on first model
///       load and from the standalone CLI converter.

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace flm {
namespace lfm3 {

constexpr int kQ4nxRowChunk = 32;
constexpr int kQ4nxColChunk = 256;
constexpr int kQ4nxGroupSize = 32;
constexpr int kQ4nxRowParallel = 16;
constexpr int kQ4nxGroupsPerRow = kQ4nxColChunk / kQ4nxGroupSize; // 8
constexpr size_t kQ4nxBlockBytes = 5120;

inline float q4nx_bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t q4nx_f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float q4nx_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

struct ConvertOptions {
    /// Keep vision/audio encoder & projector projections in BF16 instead of Q4_0 Q4NX.
    bool multimodal_bf16 = false;
    /// Optional progress callback: (completed_tensors, total_tensors, canonical_name).
    std::function<void(size_t, size_t, const std::string&)> progress;
};

struct ConvertStats {
    size_t tensors_written = 0;
    size_t q4_0_tensors = 0;
    size_t q4_1_tensors = 0;
    size_t bf16_tensors = 0;
    size_t skipped_tensors = 0;
    bool has_vision = false;
    bool has_audio = false;
    uint64_t output_bytes = 0;
};

enum class TensorEncodeKind {
    Skip,
    BF16,
    Q4_0,
    Q4_1,
};

struct MappedTensor {
    std::string canonical_name;
    TensorEncodeKind kind = TensorEncodeKind::Skip;
};

/// \brief Map an upstream LiquidAI LFM3 (text, VL, Audio, Omni) safetensors tensor key
///        to VeloceNPU's canonical Q4NX schema and encoding.
inline MappedTensor map_lfm3_tensor_name(std::string_view src_name,
                                         const std::vector<size_t>& shape,
                                         bool multimodal_bf16 = false) {
    auto starts_with = [](std::string_view s, std::string_view p) {
        return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
    };
    auto ends_with = [](std::string_view s, std::string_view suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    auto q4_aligned_2d = [&](const std::vector<size_t>& sh) {
        return sh.size() == 2 &&
               sh[0] > 0 && sh[1] > 0 &&
               (sh[0] % static_cast<size_t>(kQ4nxRowChunk)) == 0 &&
               (sh[1] % static_cast<size_t>(kQ4nxColChunk)) == 0;
    };

    // Audio-output speech synthesis tensors (depthformer / codec codebooks) are not used for
    // text/VLM/ASR inference; skip cleanly so converted packages stay compact.
    if (starts_with(src_name, "depthformer.") ||
        starts_with(src_name, "depth_embeddings.") ||
        starts_with(src_name, "depth_linear.") ||
        starts_with(src_name, "codebook_embedding.") ||
        src_name == "mask_embedding" ||
        starts_with(src_name, "model.depth_decoder.") ||
        starts_with(src_name, "model.codebook_embedding.")) {
        return {"", TensorEncodeKind::Skip};
    }

    // ---- 1. Language model backbone ----
    std::string_view lm_rel;
    bool is_lm = false;
    if (starts_with(src_name, "model.language_model.")) {
        lm_rel = src_name.substr(std::string_view("model.language_model.").size());
        is_lm = true;
    } else if (starts_with(src_name, "lfm.model.")) {
        lm_rel = src_name.substr(std::string_view("lfm.model.").size());
        is_lm = true;
    } else if (starts_with(src_name, "model.layers.") ||
               src_name == "model.embed_tokens.weight" ||
               src_name == "model.token_embd.weight" ||
               src_name == "model.embedding_norm.weight") {
        lm_rel = src_name.substr(std::string_view("model.").size());
        is_lm = true;
    } else if (src_name == "lm_head.weight") {
        return {"lm_head.weight", q4_aligned_2d(shape) ? TensorEncodeKind::Q4_1 : TensorEncodeKind::BF16};
    }

    if (is_lm) {
        if (lm_rel == "embed_tokens.weight" || lm_rel == "token_embd.weight") {
            return {"model.token_embd.weight", TensorEncodeKind::BF16};
        }
        if (lm_rel == "embedding_norm.weight") {
            return {"model.embedding_norm.weight", TensorEncodeKind::BF16};
        }
        std::string canon = std::string("model.") + std::string(lm_rel);
        const bool is_proj =
            ends_with(lm_rel, ".conv.in_proj.weight") ||
            ends_with(lm_rel, ".conv.out_proj.weight") ||
            ends_with(lm_rel, ".self_attn.q_proj.weight") ||
            ends_with(lm_rel, ".self_attn.k_proj.weight") ||
            ends_with(lm_rel, ".self_attn.v_proj.weight") ||
            ends_with(lm_rel, ".self_attn.o_proj.weight") ||
            ends_with(lm_rel, ".feed_forward.w1.weight") ||
            ends_with(lm_rel, ".feed_forward.w2.weight") ||
            ends_with(lm_rel, ".feed_forward.w3.weight");
        if (is_proj && q4_aligned_2d(shape)) {
            return {std::move(canon), TensorEncodeKind::Q4_0};
        }
        return {std::move(canon), TensorEncodeKind::BF16};
    }

    // ---- 2. Vision tower (LFM3-VL-2B & LFM3-Omni-2B) ----
    std::string_view vis_rel;
    bool is_vis = false;
    if (starts_with(src_name, "model.vision_tower.")) {
        vis_rel = src_name.substr(std::string_view("model.vision_tower.").size());
        is_vis = true;
    } else if (starts_with(src_name, "vision_tower.")) {
        vis_rel = src_name.substr(std::string_view("vision_tower.").size());
        is_vis = true;
    }
    if (is_vis) {
        std::string canon = std::string("vision_tower.") + std::string(vis_rel);
        // Keep patchifier in BF16 (~3 MB) for pixel-boundary precision; quantize layer projections to Q4_0.
        const bool is_proj =
            ends_with(vis_rel, ".conv.in_proj.weight") ||
            ends_with(vis_rel, ".conv.out_proj.weight") ||
            ends_with(vis_rel, ".self_attn.q_proj.weight") ||
            ends_with(vis_rel, ".self_attn.k_proj.weight") ||
            ends_with(vis_rel, ".self_attn.v_proj.weight") ||
            ends_with(vis_rel, ".self_attn.out_proj.weight") ||
            ends_with(vis_rel, ".feed_forward.w1.weight") ||
            ends_with(vis_rel, ".feed_forward.w2.weight") ||
            ends_with(vis_rel, ".feed_forward.w3.weight");
        if (is_proj && !multimodal_bf16 && q4_aligned_2d(shape)) {
            return {std::move(canon), TensorEncodeKind::Q4_0};
        }
        return {std::move(canon), TensorEncodeKind::BF16};
    }

    // ---- 3. Vision multimodal projector (LFM3-VL-2B & LFM3-Omni-2B) ----
    std::string_view vp_rel;
    bool is_vp = false;
    if (starts_with(src_name, "model.multi_modal_projector.")) {
        vp_rel = src_name.substr(std::string_view("model.multi_modal_projector.").size());
        is_vp = true;
    } else if (starts_with(src_name, "multi_modal_projector.")) {
        vp_rel = src_name.substr(std::string_view("multi_modal_projector.").size());
        is_vp = true;
    }
    if (is_vp) {
        std::string canon = std::string("multi_modal_projector.") + std::string(vp_rel);
        const bool is_proj = (vp_rel == "linear_1.weight" || vp_rel == "linear_2.weight");
        if (is_proj && !multimodal_bf16 && q4_aligned_2d(shape)) {
            return {std::move(canon), TensorEncodeKind::Q4_0};
        }
        return {std::move(canon), TensorEncodeKind::BF16};
    }

    // ---- 4. Audio encoder (LFM3-Audio-2B & LFM3-Omni-2B) ----
    std::string_view aud_rel;
    bool is_aud = false;
    if (starts_with(src_name, "model.audio_encoder.")) {
        aud_rel = src_name.substr(std::string_view("model.audio_encoder.").size());
        is_aud = true;
    } else if (starts_with(src_name, "audio_encoder.")) {
        aud_rel = src_name.substr(std::string_view("audio_encoder.").size());
        is_aud = true;
    } else if (starts_with(src_name, "encoder.downsample.")) {
        aud_rel = src_name.substr(std::string_view("encoder.").size());
        is_aud = true;
    } else if (starts_with(src_name, "encoder.lfm.lfm.")) {
        // Legacy LFM3-Audio-2B naming: encoder.lfm.lfm.* -> audio_encoder.lfm.*
        std::string normalized = std::string("lfm.") + std::string(src_name.substr(std::string_view("encoder.lfm.lfm.").size()));
        const bool is_proj =
            ends_with(normalized, ".conv.in_proj.weight") ||
            ends_with(normalized, ".conv.out_proj.weight") ||
            ends_with(normalized, ".self_attn.q_proj.weight") ||
            ends_with(normalized, ".self_attn.k_proj.weight") ||
            ends_with(normalized, ".self_attn.v_proj.weight") ||
            ends_with(normalized, ".self_attn.out_proj.weight") ||
            ends_with(normalized, ".feed_forward.w1.weight") ||
            ends_with(normalized, ".feed_forward.w2.weight") ||
            ends_with(normalized, ".feed_forward.w3.weight");
        std::string canon = std::string("audio_encoder.") + normalized;
        if (is_proj && !multimodal_bf16 && q4_aligned_2d(shape)) {
            return {std::move(canon), TensorEncodeKind::Q4_0};
        }
        return {std::move(canon), TensorEncodeKind::BF16};
    }
    if (is_aud) {
        std::string canon = std::string("audio_encoder.") + std::string(aud_rel);
        const bool is_proj =
            starts_with(aud_rel, "lfm.") && (
                ends_with(aud_rel, ".conv.in_proj.weight") ||
                ends_with(aud_rel, ".conv.out_proj.weight") ||
                ends_with(aud_rel, ".self_attn.q_proj.weight") ||
                ends_with(aud_rel, ".self_attn.k_proj.weight") ||
                ends_with(aud_rel, ".self_attn.v_proj.weight") ||
                ends_with(aud_rel, ".self_attn.out_proj.weight") ||
                ends_with(aud_rel, ".feed_forward.w1.weight") ||
                ends_with(aud_rel, ".feed_forward.w2.weight") ||
                ends_with(aud_rel, ".feed_forward.w3.weight"));
        if (is_proj && !multimodal_bf16 && q4_aligned_2d(shape)) {
            return {std::move(canon), TensorEncodeKind::Q4_0};
        }
        return {std::move(canon), TensorEncodeKind::BF16};
    }

    // ---- 5. Audio projector (LFM3-Audio-2B & LFM3-Omni-2B) ----
    std::string ap_rel;
    bool is_ap = false;
    if (starts_with(src_name, "model.audio_projector.")) {
        ap_rel = std::string(src_name.substr(std::string_view("model.audio_projector.").size()));
        is_ap = true;
    } else if (starts_with(src_name, "audio_projector.")) {
        ap_rel = std::string(src_name.substr(std::string_view("audio_projector.").size()));
        is_ap = true;
    } else if (starts_with(src_name, "mlp.model.0.")) {
        ap_rel = std::string("layer_norm.") + std::string(src_name.substr(std::string_view("mlp.model.0.").size()));
        is_ap = true;
    } else if (starts_with(src_name, "mlp.model.1.")) {
        ap_rel = std::string("linear_1.") + std::string(src_name.substr(std::string_view("mlp.model.1.").size()));
        is_ap = true;
    } else if (starts_with(src_name, "mlp.model.3.")) {
        ap_rel = std::string("linear_2.") + std::string(src_name.substr(std::string_view("mlp.model.3.").size()));
        is_ap = true;
    }
    if (is_ap) {
        std::string canon = std::string("audio_projector.") + ap_rel;
        const bool is_proj = (ap_rel == "linear_1.weight" || ap_rel == "linear_2.weight");
        if (is_proj && !multimodal_bf16 && q4_aligned_2d(shape)) {
            return {std::move(canon), TensorEncodeKind::Q4_0};
        }
        return {std::move(canon), TensorEncodeKind::BF16};
    }

    return {"", TensorEncodeKind::Skip};
}

inline bool q4nx_is_finite_f32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return ((u >> 23) & 0xFFu) != 0xFFu;
}

inline int q4nx_clamp_round_int(float v, int lo, int hi) noexcept {
    if (!q4nx_is_finite_f32(v)) {
        return (v < 0.0f) ? lo : (v > 0.0f ? hi : 0);
    }
    if (v <= static_cast<float>(lo)) return lo;
    if (v >= static_cast<float>(hi)) return hi;
    return std::clamp(static_cast<int>(std::nearbyint(v)), lo, hi);
}

/// \brief Quantize a row-major FP32 matrix `[rows, cols]` into plain-block-order Q4NX
///        (Q4_0 signed when `is_signed == true`, Q4_1 unsigned when `is_signed == false`).
/// \note `rows` must be a positive multiple of 32 and `cols` a positive multiple of 256.
inline void quantize_matrix_q4nx(const float* src, int rows, int cols, bool is_signed, std::vector<uint8_t>& dst) {
    if (!src || rows <= 0 || cols <= 0 || (rows % kQ4nxRowChunk) != 0 || (cols % kQ4nxColChunk) != 0) {
        throw std::runtime_error("lfm3_q4nx_convert: matrix shape not aligned to 32x256");
    }
    const int rbs = rows / kQ4nxRowChunk;
    const int cbs = cols / kQ4nxColChunk;
    dst.assign(static_cast<size_t>(rbs) * static_cast<size_t>(cbs) * kQ4nxBlockBytes, 0);

    #pragma omp parallel for schedule(static) if (static_cast<size_t>(rbs) * static_cast<size_t>(cbs) >= 16)
    for (int rb = 0; rb < rbs; ++rb) {
        for (int cb = 0; cb < cbs; ++cb) {
            uint8_t* blk = dst.data() + (static_cast<size_t>(rb) * cbs + cb) * kQ4nxBlockBytes;
            uint16_t* scales = reinterpret_cast<uint16_t*>(blk);
            uint16_t* mins = scales + kQ4nxGroupsPerRow * kQ4nxRowChunk;
            uint8_t* qs = blk + 1024;

            for (int g = 0; g < kQ4nxGroupsPerRow; ++g) {
                const int col0 = cb * kQ4nxColChunk + g * kQ4nxGroupSize;
                uint8_t qbuf[kQ4nxRowChunk][kQ4nxGroupSize];

                for (int r = 0; r < kQ4nxRowChunk; ++r) {
                    const float* row = src + static_cast<size_t>(rb * kQ4nxRowChunk + r) * cols + col0;
                    // Bound finite inputs so Q4_1 span (<= 2*kMaxQ4Input) keeps 15*d_eff + min_eff finite in FP32/BF16.
                    constexpr float kMaxQ4Input = 1.6e38f;
                    float vals[kQ4nxGroupSize];
                    for (int k = 0; k < kQ4nxGroupSize; ++k) {
                        const float v = row[k];
                        vals[k] = q4nx_is_finite_f32(v) ? std::clamp(v, -kMaxQ4Input, kMaxQ4Input) : 0.0f;
                    }
                    if (is_signed) {
                        float max_abs = 0.0f;
                        float signed_max = 0.0f;
                        for (int k = 0; k < kQ4nxGroupSize; ++k) {
                            const float v = vals[k];
                            const float a = std::fabs(v);
                            if (a > max_abs) {
                                max_abs = a;
                                signed_max = v;
                            }
                        }
                        const float d = signed_max / -8.0f;
                        const uint16_t d_bf = q4nx_f2bf(d);
                        const float d_eff = q4nx_bf2f(d_bf);
                        scales[g * kQ4nxRowChunk + r] = d_bf;
                        mins[g * kQ4nxRowChunk + r] = 0;
                        const float inv_d = (d_eff != 0.0f && q4nx_is_finite_f32(d_eff)) ? (1.0f / d_eff) : 0.0f;
                        for (int k = 0; k < kQ4nxGroupSize; ++k) {
                            const int q = q4nx_clamp_round_int(vals[k] * inv_d, -8, 7);
                            // Two's complement 4-bit nibble: ((nibble ^ 8) - 8) == q.
                            qbuf[r][k] = static_cast<uint8_t>(q & 0x0F);
                        }
                    } else {
                        float vmin = vals[0];
                        float vmax = vals[0];
                        for (int k = 1; k < kQ4nxGroupSize; ++k) {
                            if (vals[k] < vmin) vmin = vals[k];
                            if (vals[k] > vmax) vmax = vals[k];
                        }
                        const uint16_t min_bf = q4nx_f2bf(vmin);
                        const float min_eff = q4nx_bf2f(min_bf);
                        const double span = static_cast<double>(vmax) - static_cast<double>(min_eff);
                        const float d = static_cast<float>(span / 15.0);
                        const uint16_t d_bf = q4nx_f2bf(q4nx_is_finite_f32(d) ? d : 0.0f);
                        const float d_eff = q4nx_bf2f(d_bf);
                        scales[g * kQ4nxRowChunk + r] = d_bf;
                        mins[g * kQ4nxRowChunk + r] = min_bf;
                        const double inv_d = (d_eff > 0.0f && q4nx_is_finite_f32(d_eff)) ? (1.0 / static_cast<double>(d_eff)) : 0.0;
                        for (int k = 0; k < kQ4nxGroupSize; ++k) {
                            const double qf = (static_cast<double>(vals[k]) - static_cast<double>(min_eff)) * inv_d;
                            const int q = q4nx_clamp_round_int(static_cast<float>(qf), 0, 15);
                            qbuf[r][k] = static_cast<uint8_t>(q);
                        }
                    }
                }

                // Pack qs[p][c][j]: p in [0, 2), c in [g*32, (g+1)*32), j in [0, 8)
                for (int k = 0; k < kQ4nxGroupSize; ++k) {
                    const int c = g * kQ4nxGroupSize + k;
                    for (int p = 0; p < 2; ++p) {
                        uint8_t* dst8 = qs + (static_cast<size_t>(p) * kQ4nxColChunk + c) * 8;
                        for (int j = 0; j < 8; ++j) {
                            const int r0 = p * 16 + 2 * j;
                            const int r1 = r0 + 1;
                            dst8[j] = static_cast<uint8_t>((qbuf[r0][k] & 0x0F) | ((qbuf[r1][k] & 0x0F) << 4));
                        }
                    }
                }
            }
        }
    }
}

/// \brief Quantize a row-major BF16 matrix `[rows, cols]` into plain-block-order Q4NX.
inline void quantize_bf16_matrix_q4nx(const uint16_t* src_bf16, int rows, int cols, bool is_signed, std::vector<uint8_t>& dst) {
    if (!src_bf16 || rows <= 0 || cols <= 0 || (rows % kQ4nxRowChunk) != 0 || (cols % kQ4nxColChunk) != 0) {
        throw std::runtime_error("lfm3_q4nx_convert: matrix shape not aligned to 32x256");
    }
    const int rbs = rows / kQ4nxRowChunk;
    const int cbs = cols / kQ4nxColChunk;
    dst.assign(static_cast<size_t>(rbs) * static_cast<size_t>(cbs) * kQ4nxBlockBytes, 0);

    #pragma omp parallel for schedule(static) if (static_cast<size_t>(rbs) * static_cast<size_t>(cbs) >= 16)
    for (int rb = 0; rb < rbs; ++rb) {
        for (int cb = 0; cb < cbs; ++cb) {
            uint8_t* blk = dst.data() + (static_cast<size_t>(rb) * cbs + cb) * kQ4nxBlockBytes;
            uint16_t* scales = reinterpret_cast<uint16_t*>(blk);
            uint16_t* mins = scales + kQ4nxGroupsPerRow * kQ4nxRowChunk;
            uint8_t* qs = blk + 1024;

            for (int g = 0; g < kQ4nxGroupsPerRow; ++g) {
                const int col0 = cb * kQ4nxColChunk + g * kQ4nxGroupSize;
                uint8_t qbuf[kQ4nxRowChunk][kQ4nxGroupSize];

                for (int r = 0; r < kQ4nxRowChunk; ++r) {
                    const uint16_t* row = src_bf16 + static_cast<size_t>(rb * kQ4nxRowChunk + r) * cols + col0;
                    constexpr float kMaxQ4Input = 1.6e38f;
                    float vals[kQ4nxGroupSize];
                    for (int k = 0; k < kQ4nxGroupSize; ++k) {
                        const float v = q4nx_bf2f(row[k]);
                        vals[k] = q4nx_is_finite_f32(v) ? std::clamp(v, -kMaxQ4Input, kMaxQ4Input) : 0.0f;
                    }

                    if (is_signed) {
                        float max_abs = 0.0f;
                        float signed_max = 0.0f;
                        for (int k = 0; k < kQ4nxGroupSize; ++k) {
                            const float a = std::fabs(vals[k]);
                            if (a > max_abs) {
                                max_abs = a;
                                signed_max = vals[k];
                            }
                        }
                        const float d = signed_max / -8.0f;
                        const uint16_t d_bf = q4nx_f2bf(d);
                        const float d_eff = q4nx_bf2f(d_bf);
                        scales[g * kQ4nxRowChunk + r] = d_bf;
                        mins[g * kQ4nxRowChunk + r] = 0;
                        const float inv_d = (d_eff != 0.0f && q4nx_is_finite_f32(d_eff)) ? (1.0f / d_eff) : 0.0f;
                        for (int k = 0; k < kQ4nxGroupSize; ++k) {
                            const int q = q4nx_clamp_round_int(vals[k] * inv_d, -8, 7);
                            qbuf[r][k] = static_cast<uint8_t>(q & 0x0F);
                        }
                    } else {
                        float vmin = vals[0];
                        float vmax = vals[0];
                        for (int k = 1; k < kQ4nxGroupSize; ++k) {
                            if (vals[k] < vmin) vmin = vals[k];
                            if (vals[k] > vmax) vmax = vals[k];
                        }
                        const uint16_t min_bf = q4nx_f2bf(vmin);
                        const float min_eff = q4nx_bf2f(min_bf);
                        const double span = static_cast<double>(vmax) - static_cast<double>(min_eff);
                        const float d = static_cast<float>(span / 15.0);
                        const uint16_t d_bf = q4nx_f2bf(q4nx_is_finite_f32(d) ? d : 0.0f);
                        const float d_eff = q4nx_bf2f(d_bf);
                        scales[g * kQ4nxRowChunk + r] = d_bf;
                        mins[g * kQ4nxRowChunk + r] = min_bf;
                        const double inv_d = (d_eff > 0.0f && q4nx_is_finite_f32(d_eff)) ? (1.0 / static_cast<double>(d_eff)) : 0.0;
                        for (int k = 0; k < kQ4nxGroupSize; ++k) {
                            const double qf = (static_cast<double>(vals[k]) - static_cast<double>(min_eff)) * inv_d;
                            const int q = q4nx_clamp_round_int(static_cast<float>(qf), 0, 15);
                            qbuf[r][k] = static_cast<uint8_t>(q);
                        }
                    }
                }

                for (int k = 0; k < kQ4nxGroupSize; ++k) {
                    const int c = g * kQ4nxGroupSize + k;
                    for (int p = 0; p < 2; ++p) {
                        uint8_t* dst8 = qs + (static_cast<size_t>(p) * kQ4nxColChunk + c) * 8;
                        for (int j = 0; j < 8; ++j) {
                            const int r0 = p * 16 + 2 * j;
                            const int r1 = r0 + 1;
                            dst8[j] = static_cast<uint8_t>((qbuf[r0][k] & 0x0F) | ((qbuf[r1][k] & 0x0F) << 4));
                        }
                    }
                }
            }
        }
    }
}

/// \brief Convert a HuggingFace LFM3 (text / VL / Audio / Omni) safetensors file into a
///        canonical Q4NX file atomically, streaming one tensor at a time.
inline ConvertStats convert_safetensors_to_q4nx(const std::string& input_safetensors,
                                                const std::string& output_q4nx,
                                                const ConvertOptions& opts = {}) {
    std::ifstream in(input_safetensors, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("lfm3_q4nx_convert: cannot open input safetensors: " + input_safetensors);
    }
    in.seekg(0, std::ios::end);
    const std::streamoff file_size_off = in.tellg();
    if (!in || file_size_off < 8) {
        throw std::runtime_error("lfm3_q4nx_convert: invalid or truncated safetensors file");
    }
    const uint64_t file_size = static_cast<uint64_t>(file_size_off);
    in.seekg(0, std::ios::beg);

    uint64_t hdr_len = 0;
    in.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
    if (!in || hdr_len == 0 || hdr_len > (256ull * 1024ull * 1024ull) || hdr_len > file_size - 8ull) {
        throw std::runtime_error("lfm3_q4nx_convert: invalid safetensors header length");
    }
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    in.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!in) {
        throw std::runtime_error("lfm3_q4nx_convert: truncated safetensors header");
    }
    const uint64_t data_base = 8ull + hdr_len;
    const uint64_t payload_size = file_size - data_base;
    const nlohmann::json src_hdr = nlohmann::json::parse(hdr_str);
    if (!src_hdr.is_object()) {
        throw std::runtime_error("lfm3_q4nx_convert: safetensors header must be a JSON object");
    }

    auto tensor_num_elems = [](const std::vector<size_t>& sh, const std::string& name) -> size_t {
        size_t nelems = 1;
        for (size_t d : sh) {
            if (d == 0) {
                throw std::runtime_error("lfm3_q4nx_convert: zero-sized dimension on tensor " + name);
            }
            if (nelems > (std::numeric_limits<size_t>::max() / d)) {
                throw std::runtime_error("lfm3_q4nx_convert: tensor element count overflow on " + name);
            }
            nelems *= d;
        }
        return nelems;
    };

    struct PlanItem {
        std::string src_name;
        std::string dst_name;
        std::string src_dtype;
        std::vector<size_t> shape;
        uint64_t src_begin = 0;
        uint64_t src_end = 0;
        TensorEncodeKind kind = TensorEncodeKind::BF16;
        uint64_t dst_begin = 0;
        uint64_t dst_end = 0;
    };

    std::vector<PlanItem> plan;
    std::unordered_set<std::string> seen_dst_names;
    ConvertStats stats;
    bool saw_explicit_lm_head = false;
    PlanItem embed_item{};
    bool saw_embed = false;

    std::vector<std::string> sorted_keys;
    sorted_keys.reserve(src_hdr.size());
    for (auto it = src_hdr.begin(); it != src_hdr.end(); ++it) {
        if (it.key() != "__metadata__") sorted_keys.push_back(it.key());
    }
    std::sort(sorted_keys.begin(), sorted_keys.end());

    for (const std::string& key : sorted_keys) {
        const auto& entry = src_hdr.at(key);
        if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") || !entry.contains("data_offsets")) {
            continue;
        }
        const auto& shape_j = entry.at("shape");
        const auto& dtype_j = entry.at("dtype");
        const auto& offsets_j = entry.at("data_offsets");
        if (!dtype_j.is_string() || !shape_j.is_array() || !offsets_j.is_array() || offsets_j.size() != 2) {
            throw std::runtime_error("lfm3_q4nx_convert: malformed tensor metadata for " + key);
        }
        std::vector<size_t> shape;
        shape.reserve(shape_j.size());
        for (const auto& dim_j : shape_j) {
            if (!dim_j.is_number_unsigned()) {
                throw std::runtime_error("lfm3_q4nx_convert: non-unsigned shape dimension for " + key);
            }
            const uint64_t dv = dim_j.get<uint64_t>();
            if (dv > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                throw std::runtime_error("lfm3_q4nx_convert: shape dimension exceeds size_t for " + key);
            }
            shape.push_back(static_cast<size_t>(dv));
        }
        const auto mapped = map_lfm3_tensor_name(key, shape, opts.multimodal_bf16);
        if (mapped.kind == TensorEncodeKind::Skip) {
            stats.skipped_tensors++;
            continue;
        }
        if (!seen_dst_names.insert(mapped.canonical_name).second) {
            throw std::runtime_error("lfm3_q4nx_convert: duplicate canonical tensor name " + mapped.canonical_name +
                                     " from " + key);
        }
        const size_t nelems = tensor_num_elems(shape, key);
        PlanItem item;
        item.src_name = key;
        item.dst_name = mapped.canonical_name;
        item.src_dtype = dtype_j.get<std::string>();
        item.shape = shape;
        if (!offsets_j[0].is_number_unsigned() || !offsets_j[1].is_number_unsigned()) {
            throw std::runtime_error("lfm3_q4nx_convert: non-unsigned data_offsets for " + key);
        }
        const uint64_t off0 = offsets_j[0].get<uint64_t>();
        const uint64_t off1 = offsets_j[1].get<uint64_t>();
        if (off1 < off0 || off1 > payload_size) {
            throw std::runtime_error("lfm3_q4nx_convert: invalid or out-of-bounds data_offsets for " + key);
        }
        uint64_t elem_bytes = 0;
        if (item.src_dtype == "BF16" || item.src_dtype == "F16") {
            elem_bytes = 2ull;
        } else if (item.src_dtype == "F32") {
            elem_bytes = 4ull;
        } else {
            throw std::runtime_error("lfm3_q4nx_convert: unsupported dtype " + item.src_dtype + " for " + key);
        }
        if (static_cast<uint64_t>(nelems) > std::numeric_limits<uint64_t>::max() / elem_bytes ||
            (off1 - off0) != static_cast<uint64_t>(nelems) * elem_bytes) {
            throw std::runtime_error("lfm3_q4nx_convert: " + item.src_dtype + " size mismatch on " + key);
        }
        item.src_begin = off0;
        item.src_end = off1;
        item.kind = mapped.kind;

        if (item.dst_name == "lm_head.weight") saw_explicit_lm_head = true;
        if (item.dst_name == "model.token_embd.weight") {
            embed_item = item;
            saw_embed = true;
        }
        if (item.dst_name.rfind("vision_tower.", 0) == 0) stats.has_vision = true;
        if (item.dst_name.rfind("audio_encoder.", 0) == 0) stats.has_audio = true;
        plan.push_back(std::move(item));
    }

    if (!saw_embed) {
        throw std::runtime_error("lfm3_q4nx_convert: input checkpoint has no LFM3 embed_tokens/token_embd tensor");
    }

    // Tied embeddings: materialize quantized Q4_1 lm_head.weight from embed_tokens.weight when absent.
    if (!saw_explicit_lm_head) {
        PlanItem lm = embed_item;
        lm.dst_name = "lm_head.weight";
        const bool aligned = lm.shape.size() == 2 &&
                             (lm.shape[0] % kQ4nxRowChunk) == 0 &&
                             (lm.shape[1] % kQ4nxColChunk) == 0;
        lm.kind = aligned ? TensorEncodeKind::Q4_1 : TensorEncodeKind::BF16;
        plan.push_back(std::move(lm));
    }

    // Compute exact destination offsets and construct output JSON header.
    nlohmann::json dst_hdr;
    dst_hdr["__metadata__"] = {
        {"row_parallel_size", kQ4nxRowParallel},
        {"row_chunk_size", kQ4nxRowChunk},
        {"col_chunk_size", kQ4nxColChunk},
        {"group_size", kQ4nxGroupSize},
        {"scale_type", "bf16"},
        {"zero_point_type", "bf16"},
        {"converter", "flm_lfm3_q4nx_v1"},
        {"has_vision", stats.has_vision ? "true" : "false"},
        {"has_audio", stats.has_audio ? "true" : "false"},
    };

    uint64_t cur_off = 0;
    for (auto& item : plan) {
        const size_t nelems = tensor_num_elems(item.shape, item.src_name);
        uint64_t out_bytes = 0;
        std::string out_dtype = "BF16";
        if (item.kind == TensorEncodeKind::Q4_0 || item.kind == TensorEncodeKind::Q4_1) {
            if (item.shape.size() != 2 ||
                item.shape[0] > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                item.shape[1] > static_cast<size_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error("lfm3_q4nx_convert: Q4NX matrix dimensions out of int range on " + item.src_name);
            }
            out_dtype = "Q4NX";
            const uint64_t blocks8 = static_cast<uint64_t>(nelems) / 8ull;
            if (blocks8 > std::numeric_limits<uint64_t>::max() / 5ull) {
                throw std::runtime_error("lfm3_q4nx_convert: Q4NX output size overflow on " + item.src_name);
            }
            out_bytes = blocks8 * 5ull;
            if (item.kind == TensorEncodeKind::Q4_0) stats.q4_0_tensors++;
            else stats.q4_1_tensors++;
        } else {
            out_dtype = "BF16";
            if (static_cast<uint64_t>(nelems) > std::numeric_limits<uint64_t>::max() / 2ull) {
                throw std::runtime_error("lfm3_q4nx_convert: BF16 output size overflow on " + item.src_name);
            }
            out_bytes = static_cast<uint64_t>(nelems) * 2ull;
            stats.bf16_tensors++;
        }
        if (cur_off > std::numeric_limits<uint64_t>::max() - out_bytes) {
            throw std::runtime_error("lfm3_q4nx_convert: total output byte offset overflow");
        }
        item.dst_begin = cur_off;
        item.dst_end = cur_off + out_bytes;
        cur_off += out_bytes;

        dst_hdr[item.dst_name] = {
            {"shape", item.shape},
            {"dtype", out_dtype},
            {"data_offsets", {item.dst_begin, item.dst_end}},
        };
    }

    const std::string out_hdr_str = dst_hdr.dump();
    const uint64_t out_hdr_len = static_cast<uint64_t>(out_hdr_str.size());

#ifdef _WIN32
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(getpid());
#endif
    static std::atomic<uint64_t> g_tmp_seq{0};
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path = output_q4nx + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    if (const auto parent = std::filesystem::path(tmp_path).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    auto cleanup_tmp = [&]() {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
    };

    try {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            throw std::runtime_error("lfm3_q4nx_convert: cannot open temporary output: " + tmp_path);
        }
        out.write(reinterpret_cast<const char*>(&out_hdr_len), sizeof(out_hdr_len));
        out.write(out_hdr_str.data(), static_cast<std::streamsize>(out_hdr_str.size()));
        if (!out) {
            throw std::runtime_error("lfm3_q4nx_convert: write error on header for " + tmp_path);
        }

        std::vector<uint8_t> raw_buf;
        std::vector<uint16_t> bf16_buf;
        std::vector<uint8_t> q4_buf;

        for (size_t idx = 0; idx < plan.size(); ++idx) {
            const auto& item = plan[idx];
            const uint64_t raw_bytes = item.src_end - item.src_begin;
            const size_t nelems = tensor_num_elems(item.shape, item.src_name);

            raw_buf.resize(static_cast<size_t>(raw_bytes));
            in.seekg(static_cast<std::streamoff>(data_base + item.src_begin), std::ios::beg);
            in.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(raw_bytes));
            if (!in) {
                throw std::runtime_error("lfm3_q4nx_convert: read error on tensor " + item.src_name);
            }

            if (item.kind == TensorEncodeKind::BF16) {
                if (item.src_dtype == "BF16") {
                    if (raw_bytes != nelems * 2ull) {
                        throw std::runtime_error("lfm3_q4nx_convert: BF16 size mismatch on " + item.src_name);
                    }
                    out.write(reinterpret_cast<const char*>(raw_buf.data()), static_cast<std::streamsize>(raw_bytes));
                } else if (item.src_dtype == "F32") {
                    if (raw_bytes != nelems * 4ull) {
                        throw std::runtime_error("lfm3_q4nx_convert: F32 size mismatch on " + item.src_name);
                    }
                    bf16_buf.resize(nelems);
                    const float* fsrc = reinterpret_cast<const float*>(raw_buf.data());
                    for (size_t i = 0; i < nelems; ++i) bf16_buf[i] = q4nx_f2bf(fsrc[i]);
                    out.write(reinterpret_cast<const char*>(bf16_buf.data()),
                              static_cast<std::streamsize>(nelems * sizeof(uint16_t)));
                } else if (item.src_dtype == "F16") {
                    if (raw_bytes != nelems * 2ull) {
                        throw std::runtime_error("lfm3_q4nx_convert: F16 size mismatch on " + item.src_name);
                    }
                    bf16_buf.resize(nelems);
                    const uint16_t* hsrc = reinterpret_cast<const uint16_t*>(raw_buf.data());
                    for (size_t i = 0; i < nelems; ++i) bf16_buf[i] = q4nx_f2bf(q4nx_f16_to_f32(hsrc[i]));
                    out.write(reinterpret_cast<const char*>(bf16_buf.data()),
                              static_cast<std::streamsize>(nelems * sizeof(uint16_t)));
                } else {
                    throw std::runtime_error("lfm3_q4nx_convert: unsupported dtype " + item.src_dtype + " for " + item.src_name);
                }
            } else {
                const int rows = static_cast<int>(item.shape[0]);
                const int cols = static_cast<int>(item.shape[1]);
                const bool is_signed = (item.kind == TensorEncodeKind::Q4_0);
                if (item.src_dtype == "BF16") {
                    if (raw_bytes != nelems * 2ull) {
                        throw std::runtime_error("lfm3_q4nx_convert: BF16 size mismatch on " + item.src_name);
                    }
                    quantize_bf16_matrix_q4nx(reinterpret_cast<const uint16_t*>(raw_buf.data()),
                                              rows, cols, is_signed, q4_buf);
                } else if (item.src_dtype == "F32") {
                    if (raw_bytes != nelems * 4ull) {
                        throw std::runtime_error("lfm3_q4nx_convert: F32 size mismatch on " + item.src_name);
                    }
                    quantize_matrix_q4nx(reinterpret_cast<const float*>(raw_buf.data()),
                                         rows, cols, is_signed, q4_buf);
                } else if (item.src_dtype == "F16") {
                    if (raw_bytes != nelems * 2ull) {
                        throw std::runtime_error("lfm3_q4nx_convert: F16 size mismatch on " + item.src_name);
                    }
                    std::vector<float> ftmp(nelems);
                    const uint16_t* hsrc = reinterpret_cast<const uint16_t*>(raw_buf.data());
                    for (size_t i = 0; i < nelems; ++i) ftmp[i] = q4nx_f16_to_f32(hsrc[i]);
                    quantize_matrix_q4nx(ftmp.data(), rows, cols, is_signed, q4_buf);
                } else {
                    throw std::runtime_error("lfm3_q4nx_convert: unsupported dtype " + item.src_dtype + " for " + item.src_name);
                }
                if (q4_buf.size() != (item.dst_end - item.dst_begin)) {
                    throw std::runtime_error("lfm3_q4nx_convert: quantized byte size mismatch on " + item.dst_name);
                }
                out.write(reinterpret_cast<const char*>(q4_buf.data()), static_cast<std::streamsize>(q4_buf.size()));
            }

            if (!out) {
                throw std::runtime_error("lfm3_q4nx_convert: write error on tensor " + item.dst_name);
            }
            if (opts.progress) {
                opts.progress(idx + 1, plan.size(), item.dst_name);
            }
        }

        out.flush();
        if (!out) {
            throw std::runtime_error("lfm3_q4nx_convert: flush failed on " + tmp_path);
        }
        out.close();

        std::filesystem::rename(tmp_path, output_q4nx);
        stats.tensors_written = plan.size();
        stats.output_bytes = 8ull + out_hdr_len + cur_off;
        return stats;
    } catch (...) {
        cleanup_tmp();
        throw;
    }
}

/// \brief Ensure `model_dir/model.q4nx` exists and is up to date with `model_dir/model.safetensors`,
///        converting atomically when missing, truncated, or older than `model.safetensors`.
///        Returns true if conversion was performed.
inline bool ensure_lfm3_q4nx_ready(const std::string& model_dir,
                                   const ConvertOptions& opts = {},
                                   ConvertStats* out_stats = nullptr) {
    namespace fs = std::filesystem;
    const fs::path q4nx_path = fs::path(model_dir) / "model.q4nx";
    const fs::path st_path = fs::path(model_dir) / "model.safetensors";
    std::error_code ec_st_file, ec_q4_file, ec_q4_sz;
    const bool has_st = fs::is_regular_file(st_path, ec_st_file) && !ec_st_file;
    const bool has_q4 = fs::is_regular_file(q4nx_path, ec_q4_file) && !ec_q4_file &&
                        (fs::file_size(q4nx_path, ec_q4_sz) > 8 && !ec_q4_sz);
    if (!has_st) {
        return false;
    }
    if (has_q4) {
        std::error_code ec_st, ec_q4;
        const auto st_time = fs::last_write_time(st_path, ec_st);
        const auto q4_time = fs::last_write_time(q4nx_path, ec_q4);
        if (ec_st || ec_q4 || q4_time >= st_time) {
            return false;
        }
    }
    const ConvertStats st = convert_safetensors_to_q4nx(st_path.string(), q4nx_path.string(), opts);
    {
        // Guard against clock skew / future mtime on model.safetensors so the next load does not reconvert.
        std::error_code ec_st, ec_q4, ec_set;
        const auto st_time = fs::last_write_time(st_path, ec_st);
        const auto q4_time = fs::last_write_time(q4nx_path, ec_q4);
        if (!ec_st && !ec_q4 && q4_time < st_time) {
            fs::last_write_time(q4nx_path, st_time, ec_set);
        }
    }
    if (out_stats) *out_stats = st;
    return true;
}

}  // namespace lfm3
}  // namespace flm
