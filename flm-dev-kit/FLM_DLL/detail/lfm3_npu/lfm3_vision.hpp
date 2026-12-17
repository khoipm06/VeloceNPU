/// \file lfm3_vision.hpp
/// \brief Genuine LFM3-VL / LFM3-Omni Vision Encoder (`Lfm3VlVisionModel`) and
///        spatial-merge Multimodal Projector (`Lfm3VlMultiModalProjector`).
/// \note Supports both Q4_0 Q4NX and BF16 linear projections with pluggable AIE2 GEMM dispatch.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "modules/aie2_q4nx_host.hpp"
#include "models/lfm3/lfm3_multimodal_payload.hpp"
#include "nlohmann/json.hpp"

#ifndef FLM_Q4NX_HOST_STANDALONE
#include "tensor_utils/q4_npu_eXpress.hpp"
#endif

namespace flm {
namespace lfm3 {

/// \brief Callback dispatching a Q4NX linear projection `Y[n, W.rows] = X[n, W.cols] @ W^T`.
using Q4LinearFn = std::function<void(uint16_t* y, int ldy, const flm::q4nx::qmat& W,
                                      const uint16_t* x, int ldx, int n, const char* tag)>;

/// \brief Callback dispatching a dense BF16 linear projection `Y[n, out_dim] = X[n, in_dim] @ W[out_dim, in_dim]^T`.
using Bf16LinearFn = std::function<void(uint16_t* y, int ldy, const uint16_t* W, int out_dim, int in_dim,
                                        const uint16_t* x, int ldx, int n, const char* tag)>;

/// \brief Optional RAII scope factory allowing consecutive projections on immutable `X[M, K]` (stride `ldx`)
/// to reuse cached NPU A-BO tiles across calls (returns an owning handle whose destruction ends the scope).
using ShareAFn = std::function<std::shared_ptr<void>(const uint16_t* x, int M, int K, int ldx)>;

/// \brief Owned linear projection matrix stored either as Q4NX (plain vblocks=1) or dense BF16.
struct FlexWeight {
    int rows = 0;
    int cols = 0;
    bool is_q4nx = false;
    std::vector<uint8_t> q4_storage;
    std::vector<uint16_t> bf16_storage;
    flm::q4nx::qmat q4_view{};

    void set_bf16(int r, int c, std::vector<uint16_t> data) {
        if (r <= 0 || c <= 0 ||
            static_cast<size_t>(r) > std::numeric_limits<size_t>::max() / static_cast<size_t>(c) ||
            data.size() != static_cast<size_t>(r) * static_cast<size_t>(c)) {
            throw std::runtime_error("lfm3_mm: BF16 weight size mismatch");
        }
        rows = r;
        cols = c;
        is_q4nx = false;
        q4_storage.clear();
        bf16_storage = std::move(data);
        q4_view = {};
    }

    void set_q4nx(int r, int c, std::vector<uint8_t> data, bool is_signed = true) {
        if (r <= 0 || c <= 0 ||
            (r % flm::q4nx::QB_ROWS) != 0 || (c % flm::q4nx::QB_COLS) != 0) {
            throw std::runtime_error("lfm3_mm: Q4NX weight shape invalid or unaligned");
        }
        flm::q4nx::qmat candidate{};
        candidate.base = data.data();
        candidate.rows = r;
        candidate.cols = c;
        candidate.vblocks = 1;
        if (data.size() != candidate.bytes()) {
            throw std::runtime_error("lfm3_mm: Q4NX weight size mismatch");
        }
        candidate.is_signed = flm::q4nx::detect_q4_signed(candidate, is_signed);
        rows = r;
        cols = c;
        is_q4nx = true;
        bf16_storage.clear();
        q4_storage = std::move(data);
        q4_view = candidate;
        q4_view.base = q4_storage.data();
    }

    void project(uint16_t* y, int ldy, const uint16_t* x, int ldx, int n,
                 const Q4LinearFn& q4_fn, const Bf16LinearFn& bf16_fn, const char* tag) const {
        if (is_q4nx) {
            q4_fn(y, ldy, q4_view, x, ldx, n, tag);
        } else {
            bf16_fn(y, ldy, bf16_storage.data(), rows, cols, x, ldx, n, tag);
        }
    }
};

/// \brief Exact PyTorch `nn.LayerNorm` on one BF16 row of length `D` (mean + variance in FP32).
inline void layer_norm_vec(uint16_t* out, const uint16_t* in, const uint16_t* weight,
                           const uint16_t* bias, int D, float eps) {
    using namespace flm::q4nx;
    if (!out || !in || !weight || D <= 0) return;
    int d = 0;
    float sum_f = 0.0f;
#if FLM_Q4NX_HAS_AVX512
    __m512 sv0 = _mm512_setzero_ps();
    __m512 sv1 = _mm512_setzero_ps();
    for (; d + 32 <= D; d += 32) {
        sv0 = _mm512_add_ps(sv0, bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + d))));
        sv1 = _mm512_add_ps(sv1, bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + d + 16))));
    }
    for (; d + 16 <= D; d += 16) {
        sv0 = _mm512_add_ps(sv0, bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + d))));
    }
    sum_f = _mm512_reduce_add_ps(_mm512_add_ps(sv0, sv1));
#endif
    double sum = static_cast<double>(sum_f);
    for (; d < D; ++d) sum += static_cast<double>(bf2f(in[d]));
    const float mean = static_cast<float>(sum / static_cast<double>(D));

    d = 0;
    float var_f = 0.0f;
#if FLM_Q4NX_HAS_AVX512
    const __m512 mv = _mm512_set1_ps(mean);
    __m512 vv0 = _mm512_setzero_ps();
    __m512 vv1 = _mm512_setzero_ps();
    for (; d + 32 <= D; d += 32) {
        const __m512 df0 = _mm512_sub_ps(bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + d))), mv);
        const __m512 df1 = _mm512_sub_ps(bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + d + 16))), mv);
        vv0 = _mm512_fmadd_ps(df0, df0, vv0);
        vv1 = _mm512_fmadd_ps(df1, df1, vv1);
    }
    for (; d + 16 <= D; d += 16) {
        const __m512 df = _mm512_sub_ps(bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + d))), mv);
        vv0 = _mm512_fmadd_ps(df, df, vv0);
    }
    var_f = _mm512_reduce_add_ps(_mm512_add_ps(vv0, vv1));
#endif
    double var_sum = static_cast<double>(var_f);
    for (; d < D; ++d) {
        const float diff = bf2f(in[d]) - mean;
        var_sum += static_cast<double>(diff) * static_cast<double>(diff);
    }
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(D)) + eps);

    d = 0;
#if FLM_Q4NX_HAS_AVX512
    const __m512 isv = _mm512_set1_ps(inv_std);
    for (; d + 16 <= D; d += 16) {
        const __m512 x = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + d)));
        const __m512 w = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(weight + d)));
        __m512 val = _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(x, mv), isv), w);
        if (bias) {
            val = _mm512_add_ps(val, bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + d))));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + d), f2bf_512(val));
    }
#endif
    for (; d < D; ++d) {
        const float normed = (bf2f(in[d]) - mean) * inv_std;
        const float val = normed * bf2f(weight[d]) + (bias ? bf2f(bias[d]) : 0.0f);
        out[d] = f2bf(val);
    }
}

/// \brief Exact `nn.GELU()` (erf-based): `0.5 * x * (1 + erf(x / sqrt(2)))`.
inline float exact_gelu_f32(float x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float lfm3_silu_f32(float x) {
    if (x > 80.0f) return x;
    if (x < -80.0f) return 0.0f;
    return x / (1.0f + std::exp(-x));
}

inline void add_bias_bf16(uint16_t* y, int n, int cols, const uint16_t* bias) {
    if (!bias || !y || n <= 0 || cols <= 0) return;
    flm::q4nx::add_bias_rows_bf16(y, cols, bias, n, cols);
}

struct VisionConfig {
    int hidden_size = 1024;
    int intermediate_size = 2560;
    int num_hidden_layers = 14;
    int num_attention_heads = 16;
    int num_key_value_heads = 8;
    int patch_size = 16;
    int temporal_patch_size = 2;
    int in_channels = 3;
    int spatial_merge_size = 2;
    int conv_kernel_size = 3;
    float norm_eps = 1e-5f;
    double rope_theta = 1000000.0;
    std::vector<bool> is_attention_layer;

    int downsample_factor = 2;
    int projector_hidden_size = 4096;
    int text_hidden_size = 2048;
    float projector_layer_norm_eps = 1e-6f;

    int head_dim() const { return hidden_size / num_attention_heads; }
    int patch_dim() const { return in_channels * temporal_patch_size * patch_size * patch_size; }
};

struct VisionLayerWeights {
    bool is_attention = false;
    std::vector<uint16_t> operator_norm; // [D]
    std::vector<uint16_t> ffn_norm;      // [D]
    // Conv layer
    FlexWeight conv_in;                  // [3D, D]
    FlexWeight conv_out;                 // [D, D]
    std::vector<uint16_t> spatial_conv;    // [D, K, K]
    std::vector<uint16_t> spatial_conv_kd; // [K*K, D] contiguous in D for AVX-512 depthwise conv
    // Attention layer
    FlexWeight q_proj;                   // [D, D]
    FlexWeight k_proj;                   // [DK, D]
    FlexWeight v_proj;                   // [DK, D]
    FlexWeight out_proj;                 // [D, D]
    std::vector<uint16_t> q_layernorm;   // [DH]
    std::vector<uint16_t> k_layernorm;   // [DH]
    // FFN (SwiGLU)
    FlexWeight w1;                       // [I, D]
    FlexWeight w3;                       // [I, D]
    FlexWeight w2;                       // [D, I]
};

class Lfm3VisionEncoder {
public:
    VisionConfig cfg;
    bool loaded = false;

    FlexWeight patchifier;                    // [D, patch_dim]
    std::vector<uint16_t> embedding_norm;     // [D]
    std::vector<VisionLayerWeights> layers;

    // Multimodal projector
    std::vector<uint16_t> proj_ln_weight;     // [D]
    std::vector<uint16_t> proj_ln_bias;       // [D]
    FlexWeight proj_linear_1;                 // [proj_H, D * merge^2]
    std::vector<uint16_t> proj_linear_1_bias; // [proj_H]
    FlexWeight proj_linear_2;                 // [text_D, proj_H]
    std::vector<uint16_t> proj_linear_2_bias; // [text_D]

#ifndef FLM_Q4NX_HOST_STANDALONE
    static void load_bf16_vec(Q4NX& q4nx, std::vector<uint16_t>& dst, const std::string& name, size_t expected,
                              const flm::q4nx::MappedQ4nxReader* mmap_reader = nullptr) {
        if (mmap_reader && mmap_reader->valid()) {
            const auto* s = mmap_reader->view(name);
            if (!s || s->dtype != "BF16" || s->byte_size != expected * sizeof(uint16_t)) {
                throw std::runtime_error("lfm3_vision: tensor " + name + " dtype/size mismatch");
            }
            dst.resize(expected);
            std::memcpy(dst.data(), s->data, s->byte_size);
            return;
        }
        bytes raw;
        const std::string dt = q4nx.load_weights(raw, name);
        if (dt != "BF16" || raw.size() != expected * sizeof(uint16_t)) {
            throw std::runtime_error("lfm3_vision: tensor " + name + " dtype/size mismatch");
        }
        dst.resize(expected);
        std::memcpy(dst.data(), raw.data(), raw.size());
    }

    static void load_flex(Q4NX& q4nx, FlexWeight& dst, const std::string& name, int rows, int cols,
                          const flm::q4nx::MappedQ4nxReader* mmap_reader = nullptr) {
        if (mmap_reader && mmap_reader->valid()) {
            const auto* s = mmap_reader->view(name);
            if (!s) {
                throw std::runtime_error("lfm3_vision: missing tensor " + name);
            }
            if (s->dtype == "Q4NX") {
                std::vector<uint8_t> data(s->byte_size);
                std::memcpy(data.data(), s->data, s->byte_size);
                dst.set_q4nx(rows, cols, std::move(data), true);
            } else if (s->dtype == "BF16") {
                if (s->byte_size != static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(uint16_t)) {
                    throw std::runtime_error("lfm3_vision: BF16 size mismatch for " + name);
                }
                std::vector<uint16_t> data(static_cast<size_t>(rows) * static_cast<size_t>(cols));
                std::memcpy(data.data(), s->data, s->byte_size);
                dst.set_bf16(rows, cols, std::move(data));
            } else {
                throw std::runtime_error("lfm3_vision: unsupported dtype " + s->dtype + " for " + name);
            }
            return;
        }
        bytes raw;
        const std::string dt = q4nx.load_weights(raw, name);
        if (dt == "Q4NX") {
            std::vector<uint8_t> data(raw.size());
            std::memcpy(data.data(), raw.data(), raw.size());
            dst.set_q4nx(rows, cols, std::move(data), true);
        } else if (dt == "BF16") {
            if (raw.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(uint16_t)) {
                throw std::runtime_error("lfm3_vision: BF16 size mismatch for " + name);
            }
            std::vector<uint16_t> data(static_cast<size_t>(rows) * static_cast<size_t>(cols));
            std::memcpy(data.data(), raw.data(), raw.size());
            dst.set_bf16(rows, cols, std::move(data));
        } else {
            throw std::runtime_error("lfm3_vision: unsupported dtype " + dt + " for " + name);
        }
    }
#endif

    void parse_config(const nlohmann::json& root_cfg, int text_hidden_size) {
        cfg = VisionConfig{};
        cfg.text_hidden_size = text_hidden_size;
        if (root_cfg.contains("vision_config") && root_cfg["vision_config"].is_object()) {
            const auto& vc = root_cfg["vision_config"];
            cfg.hidden_size = vc.value("hidden_size", cfg.hidden_size);
            cfg.intermediate_size = vc.value("intermediate_size", cfg.intermediate_size);
            cfg.num_hidden_layers = vc.value("num_hidden_layers", cfg.num_hidden_layers);
            cfg.num_attention_heads = vc.value("num_attention_heads", cfg.num_attention_heads);
            cfg.num_key_value_heads = vc.value("num_key_value_heads", cfg.num_key_value_heads);
            cfg.patch_size = vc.value("patch_size", cfg.patch_size);
            cfg.temporal_patch_size = vc.value("temporal_patch_size", cfg.temporal_patch_size);
            cfg.in_channels = vc.value("in_channels", cfg.in_channels);
            cfg.spatial_merge_size = vc.value("spatial_merge_size", cfg.spatial_merge_size);
            cfg.conv_kernel_size = vc.value("conv_kernel_size", cfg.conv_kernel_size);
            cfg.norm_eps = vc.value("norm_eps", cfg.norm_eps);
            if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object()) {
                cfg.rope_theta = vc["rope_parameters"].value("rope_theta", cfg.rope_theta);
            }
            cfg.is_attention_layer.clear();
            if (vc.contains("layer_types") && vc["layer_types"].is_array()) {
                for (const auto& lt : vc["layer_types"]) {
                    if (!lt.is_string()) {
                        throw std::runtime_error("lfm3_vision: vision_config.layer_types entries must be strings");
                    }
                    cfg.is_attention_layer.push_back(lt.get<std::string>() == "full_attention");
                }
            }
        }
        cfg.downsample_factor = root_cfg.value("downsample_factor", cfg.spatial_merge_size);
        cfg.projector_hidden_size = root_cfg.value("projector_hidden_size", cfg.projector_hidden_size);
        cfg.projector_layer_norm_eps = root_cfg.value("projector_layer_norm_eps", cfg.projector_layer_norm_eps);

        if (cfg.text_hidden_size <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
            cfg.num_hidden_layers <= 0 || cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
            cfg.num_attention_heads < cfg.num_key_value_heads ||
            (cfg.num_attention_heads % cfg.num_key_value_heads) != 0 ||
            (cfg.hidden_size % cfg.num_attention_heads) != 0 ||
            cfg.head_dim() < 4 || (cfg.head_dim() % 4) != 0 ||
            cfg.patch_size <= 0 || cfg.temporal_patch_size <= 0 || cfg.in_channels <= 0 ||
            cfg.spatial_merge_size <= 0 || cfg.downsample_factor <= 0 ||
            cfg.conv_kernel_size <= 0 || cfg.projector_hidden_size <= 0 ||
            !flm::q4nx::host_is_finite_f64(cfg.rope_theta) || !(cfg.rope_theta > 0.0) ||
            !flm::q4nx::host_is_finite_f64(static_cast<double>(cfg.norm_eps)) || !(cfg.norm_eps > 0.0f) ||
            !flm::q4nx::host_is_finite_f64(static_cast<double>(cfg.projector_layer_norm_eps)) ||
            !(cfg.projector_layer_norm_eps > 0.0f)) {
            throw std::runtime_error("lfm3_vision: invalid vision encoder configuration");
        }

        if (static_cast<int>(cfg.is_attention_layer.size()) != cfg.num_hidden_layers) {
            // Default LFM3-VL 14-layer layout: conv at 0,1,3,5,7,9,11,13; full_attention at 2,4,6,8,10,12
            cfg.is_attention_layer.assign(static_cast<size_t>(cfg.num_hidden_layers), false);
            for (int i = 2; i < cfg.num_hidden_layers - 1; i += 2) {
                cfg.is_attention_layer[static_cast<size_t>(i)] = true;
            }
        }
    }

#ifndef FLM_Q4NX_HOST_STANDALONE
    bool try_load(Q4NX& q4nx, const nlohmann::json& root_cfg, int text_hidden_size,
                  const flm::q4nx::MappedQ4nxReader* mmap_reader = nullptr) {
        loaded = false;
        const bool has_root = (mmap_reader && mmap_reader->valid())
                                  ? mmap_reader->has_tensor("vision_tower.patchifier.weight")
                                  : q4nx.has_tensor("vision_tower.patchifier.weight");
        if (!has_root) {
            return false;
        }
        parse_config(root_cfg, text_hidden_size);

        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int DH = cfg.head_dim();
        const int DK = cfg.num_key_value_heads * DH;
        const int K = cfg.conv_kernel_size;

        load_flex(q4nx, patchifier, "vision_tower.patchifier.weight", D, cfg.patch_dim(), mmap_reader);
        load_bf16_vec(q4nx, embedding_norm, "vision_tower.embedding_norm.weight", static_cast<size_t>(D), mmap_reader);

        layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            auto& lw = layers[static_cast<size_t>(i)];
            const std::string p = "vision_tower.layers." + std::to_string(i) + ".";
            lw.is_attention = cfg.is_attention_layer[static_cast<size_t>(i)];
            load_bf16_vec(q4nx, lw.operator_norm, p + "operator_norm.weight", static_cast<size_t>(D), mmap_reader);
            load_bf16_vec(q4nx, lw.ffn_norm, p + "ffn_norm.weight", static_cast<size_t>(D), mmap_reader);
            load_flex(q4nx, lw.w1, p + "feed_forward.w1.weight", I, D, mmap_reader);
            load_flex(q4nx, lw.w3, p + "feed_forward.w3.weight", I, D, mmap_reader);
            load_flex(q4nx, lw.w2, p + "feed_forward.w2.weight", D, I, mmap_reader);
            if (lw.is_attention) {
                load_flex(q4nx, lw.q_proj, p + "self_attn.q_proj.weight", D, D, mmap_reader);
                load_flex(q4nx, lw.k_proj, p + "self_attn.k_proj.weight", DK, D, mmap_reader);
                load_flex(q4nx, lw.v_proj, p + "self_attn.v_proj.weight", DK, D, mmap_reader);
                load_flex(q4nx, lw.out_proj, p + "self_attn.out_proj.weight", D, D, mmap_reader);
                load_bf16_vec(q4nx, lw.q_layernorm, p + "self_attn.q_layernorm.weight", static_cast<size_t>(DH), mmap_reader);
                load_bf16_vec(q4nx, lw.k_layernorm, p + "self_attn.k_layernorm.weight", static_cast<size_t>(DH), mmap_reader);
            } else {
                load_flex(q4nx, lw.conv_in, p + "conv.in_proj.weight", 3 * D, D, mmap_reader);
                load_flex(q4nx, lw.conv_out, p + "conv.out_proj.weight", D, D, mmap_reader);
                load_bf16_vec(q4nx, lw.spatial_conv, p + "conv.spatial_conv.weight",
                              static_cast<size_t>(D) * static_cast<size_t>(K) * static_cast<size_t>(K), mmap_reader);
                const int kk_area = K * K;
                lw.spatial_conv_kd.resize(static_cast<size_t>(kk_area) * static_cast<size_t>(D));
                for (int d = 0; d < D; ++d) {
                    for (int idx = 0; idx < kk_area; ++idx) {
                        lw.spatial_conv_kd[static_cast<size_t>(idx) * D + d] =
                            lw.spatial_conv[static_cast<size_t>(d) * kk_area + idx];
                    }
                }
            }
        }

        const int merge_in = D * cfg.downsample_factor * cfg.downsample_factor;
        load_bf16_vec(q4nx, proj_ln_weight, "multi_modal_projector.layer_norm.weight", static_cast<size_t>(D), mmap_reader);
        load_bf16_vec(q4nx, proj_ln_bias, "multi_modal_projector.layer_norm.bias", static_cast<size_t>(D), mmap_reader);
        load_flex(q4nx, proj_linear_1, "multi_modal_projector.linear_1.weight", cfg.projector_hidden_size, merge_in, mmap_reader);
        load_bf16_vec(q4nx, proj_linear_1_bias, "multi_modal_projector.linear_1.bias", static_cast<size_t>(cfg.projector_hidden_size), mmap_reader);
        load_flex(q4nx, proj_linear_2, "multi_modal_projector.linear_2.weight", cfg.text_hidden_size, cfg.projector_hidden_size, mmap_reader);
        load_bf16_vec(q4nx, proj_linear_2_bias, "multi_modal_projector.linear_2.bias", static_cast<size_t>(cfg.text_hidden_size), mmap_reader);

        loaded = true;
        return true;
    }
#endif

    /// \brief Build 2D axial RoPE cos/sin tables `[N_patches, DH/2]` for merge-block patch order.
    static void compute_axial_rope(int grid_h, int grid_w, int merge, int head_dim, double theta,
                                   std::vector<float>& cos_tbl, std::vector<float>& sin_tbl) {
        if (grid_h <= 0 || grid_w <= 0 || merge <= 0 ||
            (grid_h % merge) != 0 || (grid_w % merge) != 0 ||
            head_dim < 4 || (head_dim % 4) != 0 ||
            static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w) > std::numeric_limits<int>::max()) {
            throw std::runtime_error("lfm3_vision: invalid axial RoPE geometry");
        }
        const int half_dh = head_dim / 2;       // spatial_dim = 32
        const int axis_freqs = half_dh / 2;     // 16
        std::vector<float> inv_freq(static_cast<size_t>(axis_freqs));
        for (int i = 0; i < axis_freqs; ++i) {
            inv_freq[static_cast<size_t>(i)] = static_cast<float>(
                1.0 / std::pow(theta, static_cast<double>(2 * i) / static_cast<double>(half_dh)));
        }
        const int N = grid_h * grid_w;
        cos_tbl.resize(static_cast<size_t>(N) * static_cast<size_t>(half_dh));
        sin_tbl.resize(static_cast<size_t>(N) * static_cast<size_t>(half_dh));

        const int mh_blocks = grid_h / merge;
        const int mw_blocks = grid_w / merge;
        int p = 0;
        for (int bh = 0; bh < mh_blocks; ++bh) {
            for (int bw = 0; bw < mw_blocks; ++bw) {
                for (int ih = 0; ih < merge; ++ih) {
                    const float h = static_cast<float>(bh * merge + ih);
                    for (int iw = 0; iw < merge; ++iw) {
                        const float w = static_cast<float>(bw * merge + iw);
                        float* c_row = cos_tbl.data() + static_cast<size_t>(p) * half_dh;
                        float* s_row = sin_tbl.data() + static_cast<size_t>(p) * half_dh;
                        for (int i = 0; i < axis_freqs; ++i) {
                            const float ah = h * inv_freq[static_cast<size_t>(i)];
                            const float aw = w * inv_freq[static_cast<size_t>(i)];
                            c_row[i] = std::cos(ah);
                            s_row[i] = std::sin(ah);
                            c_row[axis_freqs + i] = std::cos(aw);
                            s_row[axis_freqs + i] = std::sin(aw);
                        }
                        ++p;
                    }
                }
            }
        }
    }

    /// \brief Encode one image into projected language-model embeddings `[num_soft_tokens, text_hidden_size]`.
    std::vector<uint16_t> encode_image(const VisionImageInput& img,
                                       const Q4LinearFn& q4_fn,
                                       const Bf16LinearFn& bf16_fn,
                                       const ShareAFn& share_a_fn = {}) const {
        using namespace flm::q4nx;
        if (!loaded) {
            throw std::runtime_error("lfm3_vision: vision weights are not loaded");
        }
        const int merge = cfg.spatial_merge_size;
        if (merge <= 0 || img.grid_h <= 0 || img.grid_w <= 0 ||
            (img.grid_h % merge) != 0 || (img.grid_w % merge) != 0) {
            throw std::runtime_error("lfm3_vision: invalid grid_h/grid_w");
        }
        const int64_t N64 = static_cast<int64_t>(img.grid_h) * static_cast<int64_t>(img.grid_w);
        if (N64 <= 0 || N64 > std::numeric_limits<int>::max()) {
            throw std::runtime_error("lfm3_vision: patch count overflow");
        }
        const int N = static_cast<int>(N64);
        const int patch_dim = cfg.patch_dim();
        if (patch_dim <= 0 ||
            static_cast<size_t>(N) > std::numeric_limits<size_t>::max() / static_cast<size_t>(patch_dim) ||
            img.patches.size() != static_cast<size_t>(N) * static_cast<size_t>(patch_dim)) {
            throw std::runtime_error("lfm3_vision: patches buffer size mismatch");
        }

        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int nh = cfg.num_attention_heads;
        const int nkv = cfg.num_key_value_heads;
        if (D <= 0 || I <= 0 || nh <= 0 || nkv <= 0 || nh < nkv || (nh % nkv) != 0 || (D % nh) != 0) {
            throw std::runtime_error("lfm3_vision: invalid vision encoder head/dimension config");
        }
        const int DH = cfg.head_dim();
        if (DH < 4 || (DH % 4) != 0) {
            throw std::runtime_error("lfm3_vision: invalid vision head_dim");
        }
        const int DK = nkv * DH;
        const int K = cfg.conv_kernel_size;
        if (K <= 0 || cfg.text_hidden_size <= 0 || cfg.projector_hidden_size <= 0) {
            throw std::runtime_error("lfm3_vision: invalid kernel/projector configuration");
        }
        const int K_pad = K / 2;
        const float eps = cfg.norm_eps;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(DH));

        // 1. Patchifier + embedding_norm
        std::vector<uint16_t> x(static_cast<size_t>(N) * D);
        patchifier.project(x.data(), D, img.patches.data(), patch_dim, N, q4_fn, bf16_fn, "vis_patchifier");
        #pragma omp parallel for if (N >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < N; ++t) {
            rms_norm_vec(&x[static_cast<size_t>(t) * D], &x[static_cast<size_t>(t) * D],
                         embedding_norm.data(), D, eps);
        }

        // 2. 2D Axial RoPE table
        std::vector<float> cos_tbl, sin_tbl;
        compute_axial_rope(img.grid_h, img.grid_w, merge, DH, cfg.rope_theta, cos_tbl, sin_tbl);
        const int half_dh = DH / 2;

        // Precompute merge-block <-> raster index map for 2D depthwise conv
        std::vector<int> raster_to_merge(static_cast<size_t>(N));
        {
            const int mh_blocks = img.grid_h / merge;
            const int mw_blocks = img.grid_w / merge;
            int p = 0;
            for (int bh = 0; bh < mh_blocks; ++bh) {
                for (int bw = 0; bw < mw_blocks; ++bw) {
                    for (int ih = 0; ih < merge; ++ih) {
                        const int r = bh * merge + ih;
                        for (int iw = 0; iw < merge; ++iw) {
                            const int c = bw * merge + iw;
                            raster_to_merge[static_cast<size_t>(r) * img.grid_w + c] = p++;
                        }
                    }
                }
            }
        }

        // Scratch buffers reused across layers
        std::vector<uint16_t> h(static_cast<size_t>(N) * D);
        std::vector<uint16_t> mix(static_cast<size_t>(N) * D);
        std::vector<uint16_t> bcx(static_cast<size_t>(N) * 3 * D);
        std::vector<uint16_t> gated_raster(static_cast<size_t>(N) * D);
        std::vector<uint16_t> conv_y(static_cast<size_t>(N) * D);
        std::vector<uint16_t> q(static_cast<size_t>(N) * D);
        std::vector<uint16_t> k(static_cast<size_t>(N) * DK);
        std::vector<uint16_t> v(static_cast<size_t>(N) * DK);
        std::vector<uint16_t> attn_o(static_cast<size_t>(N) * D);
        std::vector<uint16_t> ffn_a(static_cast<size_t>(N) * I);
        std::vector<uint16_t> ffn_b(static_cast<size_t>(N) * I);

        // 3. 14 hybrid Conv2d + Bidirectional-GQA layers
        for (int li = 0; li < cfg.num_hidden_layers; ++li) {
            const auto& lw = layers[static_cast<size_t>(li)];

            #pragma omp parallel for if (N >= 16) num_threads(host_threads()) schedule(static)
            for (int t = 0; t < N; ++t) {
                rms_norm_vec(&h[static_cast<size_t>(t) * D], &x[static_cast<size_t>(t) * D],
                             lw.operator_norm.data(), D, eps);
            }

            if (lw.is_attention) {
                {
                    auto shared_a = share_a_fn ? share_a_fn(h.data(), N, D, D) : std::shared_ptr<void>{};
                    lw.q_proj.project(q.data(), D, h.data(), D, N, q4_fn, bf16_fn, "vis_q_proj");
                    lw.k_proj.project(k.data(), DK, h.data(), D, N, q4_fn, bf16_fn, "vis_k_proj");
                    lw.v_proj.project(v.data(), DK, h.data(), D, N, q4_fn, bf16_fn, "vis_v_proj");
                }

                #pragma omp parallel for if (N >= 8) num_threads(host_threads()) schedule(static)
                for (int t = 0; t < N; ++t) {
                    const float* cosv = cos_tbl.data() + static_cast<size_t>(t) * half_dh;
                    const float* sinv = sin_tbl.data() + static_cast<size_t>(t) * half_dh;
                    for (int hd = 0; hd < nh; ++hd) {
                        uint16_t* qh = &q[static_cast<size_t>(t) * D + static_cast<size_t>(hd) * DH];
                        rms_norm_vec(qh, qh, lw.q_layernorm.data(), DH, eps);
                        rope_head(qh, cosv, sinv, DH);
                    }
                    for (int kh = 0; kh < nkv; ++kh) {
                        uint16_t* kk = &k[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH];
                        rms_norm_vec(kk, kk, lw.k_layernorm.data(), DH, eps);
                        rope_head(kk, cosv, sinv, DH);
                    }
                }

                gqa_bidirectional_attention_host(attn_o.data(), q.data(), k.data(), v.data(),
                                                 N, static_cast<uint32_t>(nh), static_cast<uint32_t>(nkv),
                                                 static_cast<uint32_t>(DH), attn_scale, /*window_radius=*/0);
                lw.out_proj.project(mix.data(), D, attn_o.data(), D, N, q4_fn, bf16_fn, "vis_out_proj");
            } else {
                lw.conv_in.project(bcx.data(), 3 * D, h.data(), D, N, q4_fn, bf16_fn, "vis_conv_in");

                // B * x arranged into raster [grid_h, grid_w, D]
                #pragma omp parallel for if (N >= 16) num_threads(host_threads()) schedule(static)
                for (int r = 0; r < img.grid_h; ++r) {
                    for (int c = 0; c < img.grid_w; ++c) {
                        const int p = raster_to_merge[static_cast<size_t>(r) * img.grid_w + c];
                        const uint16_t* row = &bcx[static_cast<size_t>(p) * 3 * D];
                        uint16_t* dst = &gated_raster[(static_cast<size_t>(r) * img.grid_w + c) * D];
                        int d = 0;
#if FLM_Q4NX_HAS_AVX512
                        for (; d + 16 <= D; d += 16) {
                            const __m512 bv = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + d)));
                            const __m512 xv = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 2 * D + d)));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + d), f2bf_512(_mm512_mul_ps(bv, xv)));
                        }
#endif
                        for (; d < D; ++d) {
                            dst[d] = f2bf(bf2f(row[d]) * bf2f(row[2 * D + d]));
                        }
                    }
                }

                // Depthwise KxK 2D conv over raster, then multiply by C back into merge-block order
                const int kk_area = K * K;
                std::vector<uint16_t> kd_tmp;
                const uint16_t* kw_kd = nullptr;
                if (lw.spatial_conv_kd.size() == static_cast<size_t>(kk_area) * static_cast<size_t>(D)) {
                    kw_kd = lw.spatial_conv_kd.data();
                } else {
                    kd_tmp.resize(static_cast<size_t>(kk_area) * static_cast<size_t>(D));
                    for (int d = 0; d < D; ++d) {
                        for (int idx = 0; idx < kk_area; ++idx) {
                            kd_tmp[static_cast<size_t>(idx) * D + d] =
                                lw.spatial_conv[static_cast<size_t>(d) * kk_area + idx];
                        }
                    }
                    kw_kd = kd_tmp.data();
                }
                #pragma omp parallel for if (N >= 16) num_threads(host_threads()) schedule(static)
                for (int r = 0; r < img.grid_h; ++r) {
                    for (int c = 0; c < img.grid_w; ++c) {
                        const int p = raster_to_merge[static_cast<size_t>(r) * img.grid_w + c];
                        const uint16_t* c_gate = &bcx[static_cast<size_t>(p) * 3 * D + D];
                        uint16_t* out_row = &conv_y[static_cast<size_t>(p) * D];
                        int d = 0;
#if FLM_Q4NX_HAS_AVX512
                        for (; d + 16 <= D; d += 16) {
                            __m512 acc = _mm512_setzero_ps();
                            for (int kh = 0; kh < K; ++kh) {
                                const int rr = r + kh - K_pad;
                                if (rr < 0 || rr >= img.grid_h) continue;
                                for (int kw = 0; kw < K; ++kw) {
                                    const int cc = c + kw - K_pad;
                                    if (cc < 0 || cc >= img.grid_w) continue;
                                    const uint16_t* w_row = kw_kd + static_cast<size_t>(kh * K + kw) * D + d;
                                    const uint16_t* g_row = &gated_raster[(static_cast<size_t>(rr) * img.grid_w + cc) * D + d];
                                    acc = _mm512_fmadd_ps(
                                        bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row))),
                                        bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_row))),
                                        acc);
                                }
                            }
                            const __m512 conv_bf = bf16_to_f32_512(f2bf_512(acc));
                            const __m512 cv = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_gate + d)));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_row + d), f2bf_512(_mm512_mul_ps(cv, conv_bf)));
                        }
#endif
                        for (; d < D; ++d) {
                            float acc = 0.0f;
                            for (int kh = 0; kh < K; ++kh) {
                                const int rr = r + kh - K_pad;
                                if (rr < 0 || rr >= img.grid_h) continue;
                                for (int kw = 0; kw < K; ++kw) {
                                    const int cc = c + kw - K_pad;
                                    if (cc < 0 || cc >= img.grid_w) continue;
                                    acc += bf2f(kw_kd[static_cast<size_t>(kh * K + kw) * D + d]) *
                                           bf2f(gated_raster[(static_cast<size_t>(rr) * img.grid_w + cc) * D + d]);
                                }
                            }
                            out_row[d] = f2bf(bf2f(c_gate[d]) * bf2f(f2bf(acc)));
                        }
                    }
                }

                lw.conv_out.project(mix.data(), D, conv_y.data(), D, N, q4_fn, bf16_fn, "vis_conv_out");
            }

            residual_add(x.data(), mix.data(), static_cast<size_t>(N) * D);

            // SwiGLU FFN
            #pragma omp parallel for if (N >= 16) num_threads(host_threads()) schedule(static)
            for (int t = 0; t < N; ++t) {
                rms_norm_vec(&h[static_cast<size_t>(t) * D], &x[static_cast<size_t>(t) * D],
                             lw.ffn_norm.data(), D, eps);
            }
            {
                auto shared_a = share_a_fn ? share_a_fn(h.data(), N, D, D) : std::shared_ptr<void>{};
                lw.w1.project(ffn_a.data(), I, h.data(), D, N, q4_fn, bf16_fn, "vis_w1");
                lw.w3.project(ffn_b.data(), I, h.data(), D, N, q4_fn, bf16_fn, "vis_w3");
            }
            swiglu_bf16(ffn_a.data(), ffn_a.data(), ffn_b.data(), static_cast<size_t>(N) * static_cast<size_t>(I));
            lw.w2.project(mix.data(), D, ffn_a.data(), I, N, q4_fn, bf16_fn, "vis_w2");
            residual_add(x.data(), mix.data(), static_cast<size_t>(N) * D);
        }

        // 4. Spatial-merge Multimodal Projector: LayerNorm(D) -> reshape(N/m^2, D*m^2) -> Linear1 -> GELU -> Linear2
        const int ds = cfg.downsample_factor;
        if (ds <= 0 || (img.grid_h % ds) != 0 || (img.grid_w % ds) != 0 ||
            static_cast<int64_t>(ds) * ds > N64 || (N % (ds * ds)) != 0) {
            throw std::runtime_error("lfm3_vision: invalid downsample_factor for patch count");
        }
        const int num_tokens = N / (ds * ds);
        const int64_t merge_in64 = static_cast<int64_t>(D) * static_cast<int64_t>(ds) * static_cast<int64_t>(ds);
        if (merge_in64 <= 0 || merge_in64 > std::numeric_limits<int>::max()) {
            throw std::runtime_error("lfm3_vision: merged projector input dimension overflow");
        }
        const int merge_in = static_cast<int>(merge_in64);
        const int proj_h = cfg.projector_hidden_size;
        if (proj_linear_1.cols != merge_in || proj_linear_1.rows != proj_h ||
            proj_linear_2.cols != proj_h || proj_linear_2.rows != cfg.text_hidden_size) {
            throw std::runtime_error("lfm3_vision: projector weight dimensions do not match config");
        }

        #pragma omp parallel for if (N >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < N; ++t) {
            layer_norm_vec(&h[static_cast<size_t>(t) * D], &x[static_cast<size_t>(t) * D],
                           proj_ln_weight.data(), proj_ln_bias.data(), D, cfg.projector_layer_norm_eps);
        }

        std::vector<uint16_t> p1(static_cast<size_t>(num_tokens) * proj_h);
        proj_linear_1.project(p1.data(), proj_h, h.data(), merge_in, num_tokens, q4_fn, bf16_fn, "vis_proj_1");
        add_bias_bf16(p1.data(), num_tokens, proj_h, proj_linear_1_bias.data());
        #pragma omp parallel for if (static_cast<size_t>(num_tokens) * proj_h >= 1024) num_threads(host_threads()) schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(num_tokens) * proj_h; ++i) {
            p1[i] = f2bf(exact_gelu_f32(bf2f(p1[i])));
        }

        std::vector<uint16_t> out(static_cast<size_t>(num_tokens) * cfg.text_hidden_size);
        proj_linear_2.project(out.data(), cfg.text_hidden_size, p1.data(), proj_h, num_tokens,
                              q4_fn, bf16_fn, "vis_proj_2");
        add_bias_bf16(out.data(), num_tokens, cfg.text_hidden_size, proj_linear_2_bias.data());
        return out;
    }
};

}  // namespace lfm3
}  // namespace flm
