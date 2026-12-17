/// \file lfm3_audio.hpp
/// \brief Genuine LFM3-Audio / LFM3-Omni Audio Input Encoder (`Lfm3OmniDownsampler` +
///        17-layer LFM2 backbone with causal sliding-window-32 GQA + `Lfm3OmniProjector`).
/// \note Supports both Q4_0 Q4NX and BF16 linear projections with pluggable AIE2 GEMM dispatch.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "lfm3_vision.hpp"

namespace flm {
namespace lfm3 {

struct AudioConfig {
    int num_mel_bins = 128;
    int conv_channels = 256;
    int hidden_size = 768;
    int intermediate_size = 1792;
    int num_hidden_layers = 17;
    int num_attention_heads = 8;
    int num_key_value_heads = 4;
    int conv_kernel_size = 3;
    int sliding_window = 32;
    float norm_eps = 1e-5f;
    double rope_theta = 1000000.0;
    std::vector<bool> is_attention_layer;

    int text_hidden_size = 2048;
    float projector_layer_norm_eps = 1e-5f;

    int head_dim() const { return hidden_size / num_attention_heads; }
};

struct AudioLayerWeights {
    bool is_attention = false;
    std::vector<uint16_t> operator_norm; // [D]
    std::vector<uint16_t> ffn_norm;      // [D]
    // Conv layer
    FlexWeight conv_in;                  // [3D, D]
    FlexWeight conv_out;                 // [D, D]
    std::vector<uint16_t> conv_taps;     // [D, K]
    std::vector<uint16_t> conv_taps_kd;  // [K, D] contiguous in D for AVX-512 depthwise conv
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

class Lfm3AudioEncoder {
public:
    AudioConfig cfg;
    bool loaded = false;

    // 3x stride-2 downsampler
    std::vector<uint16_t> ds_conv_in_w, ds_conv_in_b;     // [C, 1, 3, 3], [C]
    std::vector<uint16_t> ds_conv_mid_w, ds_conv_mid_b;   // [C, 1, 3, 3], [C]
    std::vector<uint16_t> ds_lin_mid_w, ds_lin_mid_b;     // [C, C], [C]
    std::vector<uint16_t> ds_conv_end_w, ds_conv_end_b;   // [C, 1, 3, 3], [C]
    std::vector<uint16_t> ds_lin_end_w, ds_lin_end_b;     // [C, C], [C]
    std::vector<uint16_t> ds_conv_in_w_9c;                // [9, C] pre-transposed for AVX-512
    std::vector<uint16_t> ds_conv_mid_w_9c;               // [9, C] pre-transposed for AVX-512
    std::vector<uint16_t> ds_conv_end_w_9c;               // [9, C] pre-transposed for AVX-512
    FlexWeight ds_lin_out_w;                              // [D, (M/8)*C]
    std::vector<uint16_t> ds_lin_out_b;                   // [D]

    static std::vector<uint16_t> transpose_c9_to_9c(const std::vector<uint16_t>& w_c9, int C) {
        std::vector<uint16_t> w_9c(static_cast<size_t>(9) * static_cast<size_t>(C));
        for (int c = 0; c < C; ++c) {
            for (int k = 0; k < 9; ++k) {
                w_9c[static_cast<size_t>(k) * C + c] = w_c9[static_cast<size_t>(c) * 9 + k];
            }
        }
        return w_9c;
    }

    // 17-layer LFM2 backbone
    std::vector<AudioLayerWeights> layers;
    std::vector<uint16_t> final_norm;                     // [D]

    // Audio projector
    std::vector<uint16_t> proj_ln_weight;                 // [D]
    std::vector<uint16_t> proj_ln_bias;                   // [D]
    FlexWeight proj_linear_1;                             // [text_D, D]
    std::vector<uint16_t> proj_linear_1_bias;             // [text_D]
    FlexWeight proj_linear_2;                             // [text_D, text_D]
    std::vector<uint16_t> proj_linear_2_bias;             // [text_D]

    static int compute_lfm2_ffn_dim(const nlohmann::json& lfm_cfg) {
        int raw = lfm_cfg.value("intermediate_size", 2560);
        if (lfm_cfg.value("block_auto_adjust_ff_dim", false)) {
            const double mult = lfm_cfg.value("block_ffn_dim_multiplier", 1.0);
            const int multiple_of = lfm_cfg.value("block_multiple_of", 256);
            if (raw <= 0 || multiple_of <= 0 || !flm::q4nx::host_is_finite_f64(mult) || !(mult > 0.0)) {
                throw std::runtime_error("lfm3_audio: invalid FFN auto-adjust parameters");
            }
            const int64_t base_ff = (2ll * raw) / 3ll;
            const double scaled = mult * static_cast<double>(base_ff);
            if (!flm::q4nx::host_is_finite_f64(scaled) || scaled <= 0.0 ||
                scaled > static_cast<double>(std::numeric_limits<int>::max())) {
                throw std::runtime_error("lfm3_audio: computed FFN dimension out of range");
            }
            int64_t ff = static_cast<int64_t>(scaled);
            if (ff > std::numeric_limits<int64_t>::max() - (multiple_of - 1)) {
                throw std::runtime_error("lfm3_audio: computed FFN dimension out of range");
            }
            ff = static_cast<int64_t>(multiple_of) * ((ff + multiple_of - 1) / multiple_of);
            if (ff <= 0 || ff > std::numeric_limits<int>::max()) {
                throw std::runtime_error("lfm3_audio: computed FFN dimension out of range");
            }
            return static_cast<int>(ff);
        }
        return raw;
    }

    void parse_config(const nlohmann::json& root_cfg, int text_hidden_size) {
        cfg = AudioConfig{};
        cfg.text_hidden_size = text_hidden_size;

        const nlohmann::json* enc = nullptr;
        const nlohmann::json* lfm = nullptr;
        if (root_cfg.contains("audio_encoder_config") && root_cfg["audio_encoder_config"].is_object()) {
            enc = &root_cfg["audio_encoder_config"];
            cfg.num_mel_bins = enc->value("num_mel_bins", cfg.num_mel_bins);
            cfg.conv_channels = enc->value("conv_channels", cfg.conv_channels);
            cfg.hidden_size = enc->value("hidden_size", cfg.hidden_size);
            cfg.sliding_window = enc->value("sliding_window", cfg.sliding_window);
            if (enc->contains("text_config") && (*enc)["text_config"].is_object()) {
                lfm = &(*enc)["text_config"];
            }
        } else if (root_cfg.contains("encoder") && root_cfg["encoder"].is_object()) {
            enc = &root_cfg["encoder"];
            cfg.num_mel_bins = enc->value("dim_in", cfg.num_mel_bins);
            cfg.conv_channels = enc->value("dim_conv", cfg.conv_channels);
            cfg.hidden_size = enc->value("dim_out", cfg.hidden_size);
            cfg.sliding_window = enc->value("sliding_window", cfg.sliding_window);
            if (enc->contains("lfm") && (*enc)["lfm"].is_object()) {
                lfm = &(*enc)["lfm"];
            }
        }

        if (lfm) {
            cfg.hidden_size = lfm->value("hidden_size", cfg.hidden_size);
            cfg.intermediate_size = compute_lfm2_ffn_dim(*lfm);
            cfg.num_hidden_layers = lfm->value("num_hidden_layers", cfg.num_hidden_layers);
            cfg.num_attention_heads = lfm->value("num_attention_heads", cfg.num_attention_heads);
            cfg.num_key_value_heads = lfm->value("num_key_value_heads", cfg.num_key_value_heads);
            cfg.conv_kernel_size = lfm->value("conv_L_cache", cfg.conv_kernel_size);
            cfg.norm_eps = lfm->value("norm_eps", cfg.norm_eps);
            if (lfm->contains("rope_parameters") && (*lfm)["rope_parameters"].is_object()) {
                cfg.rope_theta = (*lfm)["rope_parameters"].value("rope_theta", cfg.rope_theta);
            }
            cfg.is_attention_layer.clear();
            if (lfm->contains("layer_types") && (*lfm)["layer_types"].is_array()) {
                for (const auto& lt : (*lfm)["layer_types"]) {
                    if (!lt.is_string()) {
                        throw std::runtime_error("lfm3_audio: layer_types entries must be strings");
                    }
                    cfg.is_attention_layer.push_back(lt.get<std::string>() != "conv");
                }
            }
        }

        if (cfg.text_hidden_size <= 0 || cfg.num_mel_bins <= 0 || (cfg.num_mel_bins % 8) != 0 ||
            cfg.conv_channels <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
            cfg.num_hidden_layers <= 0 || cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
            cfg.num_attention_heads < cfg.num_key_value_heads ||
            (cfg.num_attention_heads % cfg.num_key_value_heads) != 0 ||
            (cfg.hidden_size % cfg.num_attention_heads) != 0 ||
            cfg.head_dim() < 2 || (cfg.head_dim() % 2) != 0 ||
            cfg.conv_kernel_size <= 0 || cfg.sliding_window <= 0 ||
            !flm::q4nx::host_is_finite_f64(cfg.rope_theta) || !(cfg.rope_theta > 0.0) ||
            !flm::q4nx::host_is_finite_f64(static_cast<double>(cfg.norm_eps)) || !(cfg.norm_eps > 0.0f)) {
            throw std::runtime_error("lfm3_audio: invalid audio encoder configuration");
        }

        if (static_cast<int>(cfg.is_attention_layer.size()) != cfg.num_hidden_layers) {
            cfg.is_attention_layer.assign(static_cast<size_t>(cfg.num_hidden_layers), false);
            for (int i : {2, 5, 8, 11, 14, 15, 16}) {
                if (i < cfg.num_hidden_layers) cfg.is_attention_layer[static_cast<size_t>(i)] = true;
            }
        }
    }

#ifndef FLM_Q4NX_HOST_STANDALONE
    bool try_load(Q4NX& q4nx, const nlohmann::json& root_cfg, int text_hidden_size,
                  const flm::q4nx::MappedQ4nxReader* mmap_reader = nullptr) {
        loaded = false;
        const bool has_root = (mmap_reader && mmap_reader->valid())
                                  ? mmap_reader->has_tensor("audio_encoder.downsample.conv_in.weight")
                                  : q4nx.has_tensor("audio_encoder.downsample.conv_in.weight");
        if (!has_root) {
            return false;
        }
        parse_config(root_cfg, text_hidden_size);

        // Read actual intermediate_size from tensor shape if present (guards against config mismatches).
        if (mmap_reader && mmap_reader->valid()) {
            if (const auto* s = mmap_reader->view("audio_encoder.lfm.layers.0.feed_forward.w1.weight")) {
                if (s->shape.size() == 2 && s->shape[0] > 0) {
                    cfg.intermediate_size = static_cast<int>(s->shape[0]);
                }
            }
        } else if (q4nx.has_tensor("audio_encoder.lfm.layers.0.feed_forward.w1.weight")) {
            const auto meta = q4nx.get_tensor_metadata("audio_encoder.lfm.layers.0.feed_forward.w1.weight");
            if (meta.shape.size() == 2 && meta.shape[0] > 0) {
                cfg.intermediate_size = static_cast<int>(meta.shape[0]);
            }
        }

        const int C = cfg.conv_channels;
        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int DH = cfg.head_dim();
        const int DK = cfg.num_key_value_heads * DH;
        const int K = cfg.conv_kernel_size;
        const int lin_out_in = (cfg.num_mel_bins / 8) * C;

        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_conv_in_w, "audio_encoder.downsample.conv_in.weight", static_cast<size_t>(C) * 9, mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_conv_in_b, "audio_encoder.downsample.conv_in.bias", static_cast<size_t>(C), mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_conv_mid_w, "audio_encoder.downsample.conv_mid.weight", static_cast<size_t>(C) * 9, mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_conv_mid_b, "audio_encoder.downsample.conv_mid.bias", static_cast<size_t>(C), mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_lin_mid_w, "audio_encoder.downsample.lin_mid.weight", static_cast<size_t>(C) * C, mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_lin_mid_b, "audio_encoder.downsample.lin_mid.bias", static_cast<size_t>(C), mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_conv_end_w, "audio_encoder.downsample.conv_end.weight", static_cast<size_t>(C) * 9, mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_conv_end_b, "audio_encoder.downsample.conv_end.bias", static_cast<size_t>(C), mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_lin_end_w, "audio_encoder.downsample.lin_end.weight", static_cast<size_t>(C) * C, mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_lin_end_b, "audio_encoder.downsample.lin_end.bias", static_cast<size_t>(C), mmap_reader);
        ds_conv_in_w_9c = transpose_c9_to_9c(ds_conv_in_w, C);
        ds_conv_mid_w_9c = transpose_c9_to_9c(ds_conv_mid_w, C);
        ds_conv_end_w_9c = transpose_c9_to_9c(ds_conv_end_w, C);
        Lfm3VisionEncoder::load_flex(q4nx, ds_lin_out_w, "audio_encoder.downsample.lin_out.weight", D, lin_out_in, mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, ds_lin_out_b, "audio_encoder.downsample.lin_out.bias", static_cast<size_t>(D), mmap_reader);

        layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            auto& lw = layers[static_cast<size_t>(i)];
            const std::string p = "audio_encoder.lfm.layers." + std::to_string(i) + ".";
            lw.is_attention = cfg.is_attention_layer[static_cast<size_t>(i)];
            Lfm3VisionEncoder::load_bf16_vec(q4nx, lw.operator_norm, p + "operator_norm.weight", static_cast<size_t>(D), mmap_reader);
            Lfm3VisionEncoder::load_bf16_vec(q4nx, lw.ffn_norm, p + "ffn_norm.weight", static_cast<size_t>(D), mmap_reader);
            Lfm3VisionEncoder::load_flex(q4nx, lw.w1, p + "feed_forward.w1.weight", I, D, mmap_reader);
            Lfm3VisionEncoder::load_flex(q4nx, lw.w3, p + "feed_forward.w3.weight", I, D, mmap_reader);
            Lfm3VisionEncoder::load_flex(q4nx, lw.w2, p + "feed_forward.w2.weight", D, I, mmap_reader);
            if (lw.is_attention) {
                Lfm3VisionEncoder::load_flex(q4nx, lw.q_proj, p + "self_attn.q_proj.weight", D, D, mmap_reader);
                Lfm3VisionEncoder::load_flex(q4nx, lw.k_proj, p + "self_attn.k_proj.weight", DK, D, mmap_reader);
                Lfm3VisionEncoder::load_flex(q4nx, lw.v_proj, p + "self_attn.v_proj.weight", DK, D, mmap_reader);
                Lfm3VisionEncoder::load_flex(q4nx, lw.out_proj, p + "self_attn.out_proj.weight", D, D, mmap_reader);
                Lfm3VisionEncoder::load_bf16_vec(q4nx, lw.q_layernorm, p + "self_attn.q_layernorm.weight", static_cast<size_t>(DH), mmap_reader);
                Lfm3VisionEncoder::load_bf16_vec(q4nx, lw.k_layernorm, p + "self_attn.k_layernorm.weight", static_cast<size_t>(DH), mmap_reader);
            } else {
                Lfm3VisionEncoder::load_flex(q4nx, lw.conv_in, p + "conv.in_proj.weight", 3 * D, D, mmap_reader);
                Lfm3VisionEncoder::load_flex(q4nx, lw.conv_out, p + "conv.out_proj.weight", D, D, mmap_reader);
                Lfm3VisionEncoder::load_bf16_vec(q4nx, lw.conv_taps, p + "conv.conv.weight", static_cast<size_t>(D) * K, mmap_reader);
                lw.conv_taps_kd.resize(static_cast<size_t>(K) * static_cast<size_t>(D));
                for (int d = 0; d < D; ++d) {
                    for (int k_idx = 0; k_idx < K; ++k_idx) {
                        lw.conv_taps_kd[static_cast<size_t>(k_idx) * D + d] =
                            lw.conv_taps[static_cast<size_t>(d) * K + k_idx];
                    }
                }
            }
        }
        Lfm3VisionEncoder::load_bf16_vec(q4nx, final_norm, "audio_encoder.lfm.embedding_norm.weight", static_cast<size_t>(D), mmap_reader);

        Lfm3VisionEncoder::load_bf16_vec(q4nx, proj_ln_weight, "audio_projector.layer_norm.weight", static_cast<size_t>(D), mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, proj_ln_bias, "audio_projector.layer_norm.bias", static_cast<size_t>(D), mmap_reader);
        Lfm3VisionEncoder::load_flex(q4nx, proj_linear_1, "audio_projector.linear_1.weight", cfg.text_hidden_size, D, mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, proj_linear_1_bias, "audio_projector.linear_1.bias", static_cast<size_t>(cfg.text_hidden_size), mmap_reader);
        Lfm3VisionEncoder::load_flex(q4nx, proj_linear_2, "audio_projector.linear_2.weight", cfg.text_hidden_size, cfg.text_hidden_size, mmap_reader);
        Lfm3VisionEncoder::load_bf16_vec(q4nx, proj_linear_2_bias, "audio_projector.linear_2.bias", static_cast<size_t>(cfg.text_hidden_size), mmap_reader);

        loaded = true;
        return true;
    }
#endif

    /// \brief Run the 3-stage stride-2 Conv2d downsampler: `[M=128, T]` -> `[ceil(T/8), D]`.
    std::vector<uint16_t> run_downsampler(const float* mel, int M0, int T0,
                                          const Q4LinearFn& q4_fn,
                                          const Bf16LinearFn& bf16_fn) const {
        using namespace flm::q4nx;
        const int C = cfg.conv_channels;
        if (!mel || M0 <= 0 || T0 <= 0 || C <= 0 || (M0 % 8) != 0) {
            throw std::runtime_error("lfm3_audio: invalid downsampler input shape (M0 must be a positive multiple of 8)");
        }
        const int M1 = static_cast<int>((static_cast<int64_t>(M0) + 1) / 2);
        const int T1 = static_cast<int>((static_cast<int64_t>(T0) + 1) / 2);
        const int M2 = (M1 + 1) / 2;
        const int T2 = (T1 + 1) / 2;
        const int M3 = (M2 + 1) / 2;
        const int T3 = (T2 + 1) / 2;
        const int64_t flat_dim64 = static_cast<int64_t>(C) * static_cast<int64_t>(M3);
        if (flat_dim64 <= 0 || flat_dim64 > std::numeric_limits<int>::max() ||
            static_cast<int>(flat_dim64) != ds_lin_out_w.cols) {
            throw std::runtime_error("lfm3_audio: downsampler output dimension mismatch against ds_lin_out_w");
        }

        // Stage 1: conv_in(1 -> C, k=3, s=2, p=1) + SiLU -> layout [M1, T1, C] BF16
        // Convert input mel to BF16 first (matching HF `input_features.to(conv_in.weight.dtype)`).
        const size_t mel_cnt = static_cast<size_t>(M0) * static_cast<size_t>(T0);
        std::vector<float> mel_bf(mel_cnt);
        {
            size_t i = 0;
#if FLM_Q4NX_HAS_AVX512
            for (; i + 16 <= mel_cnt; i += 16) {
                const __m512 v = _mm512_loadu_ps(mel + i);
                _mm512_storeu_ps(mel_bf.data() + i, bf16_to_f32_512(f2bf_512(v)));
            }
#endif
            for (; i < mel_cnt; ++i) mel_bf[i] = bf2f(f2bf(mel[i]));
        }

        if (static_cast<int64_t>(M1) * static_cast<int64_t>(T1) > std::numeric_limits<int>::max()) {
            throw std::runtime_error("lfm3_audio: downsampler spatial-temporal dimensions overflow");
        }
#if FLM_Q4NX_HAS_AVX512
        std::vector<uint16_t> conv_in_9c_tmp;
        const uint16_t* conv_in_9c_ptr = nullptr;
        if (ds_conv_in_w_9c.size() == static_cast<size_t>(9) * static_cast<size_t>(C)) {
            conv_in_9c_ptr = ds_conv_in_w_9c.data();
        } else {
            conv_in_9c_tmp = transpose_c9_to_9c(ds_conv_in_w, C);
            conv_in_9c_ptr = conv_in_9c_tmp.data();
        }
#endif
        std::vector<uint16_t> s1(static_cast<size_t>(M1) * T1 * C);
        #pragma omp parallel for collapse(2) if (static_cast<int64_t>(M1) * T1 >= 32) num_threads(host_threads()) schedule(static)
        for (int m = 0; m < M1; ++m) {
            for (int t = 0; t < T1; ++t) {
                uint16_t* dst = &s1[(static_cast<size_t>(m) * T1 + t) * C];
                float patch[9];
                for (int km = 0; km < 3; ++km) {
                    const int mi = m * 2 + km - 1;
                    for (int kt = 0; kt < 3; ++kt) {
                        const int ti = t * 2 + kt - 1;
                        patch[km * 3 + kt] = (mi >= 0 && mi < M0 && ti >= 0 && ti < T0)
                                                 ? mel_bf[static_cast<size_t>(mi) * T0 + ti]
                                                 : 0.0f;
                    }
                }
                int c = 0;
#if FLM_Q4NX_HAS_AVX512
                for (; c + 16 <= C; c += 16) {
                    __m512 acc = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ds_conv_in_b.data() + c)));
                    for (int k = 0; k < 9; ++k) {
                        const __m512 wv = bf16_to_f32_512(_mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(conv_in_9c_ptr + static_cast<size_t>(k) * C + c)));
                        acc = _mm512_fmadd_ps(wv, _mm512_set1_ps(patch[k]), acc);
                    }
                    const __m512 rounded = bf16_to_f32_512(f2bf_512(acc));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), f2bf_512(silu_ps_avx512(rounded)));
                }
#endif
                for (; c < C; ++c) {
                    const uint16_t* wc = ds_conv_in_w.data() + static_cast<size_t>(c) * 9;
                    float acc = bf2f(ds_conv_in_b[static_cast<size_t>(c)]);
                    for (int k = 0; k < 9; ++k) acc += bf2f(wc[k]) * patch[k];
                    dst[c] = f2bf(lfm3_silu_f32(bf2f(f2bf(acc))));
                }
            }
        }

        // Helper for depthwise k=3 s=2 p=1 + 1x1 pointwise + SiLU on [M_in, T_in, C] -> [M_out, T_out, C]
        auto dw_pw_silu = [&](const std::vector<uint16_t>& in, int Mi, int Ti, int Mo, int To,
                              const std::vector<uint16_t>& dw_w, const std::vector<uint16_t>& dw_w_9c_cached,
                              const std::vector<uint16_t>& dw_b,
                              const std::vector<uint16_t>& pw_w, const std::vector<uint16_t>& pw_b,
                              const char* tag) {
            const int64_t N_pos64 = static_cast<int64_t>(Mo) * static_cast<int64_t>(To);
            if (N_pos64 <= 0 || N_pos64 > std::numeric_limits<int>::max()) {
                throw std::runtime_error("lfm3_audio: downsampler stage position count overflow");
            }
#if FLM_Q4NX_HAS_AVX512
            std::vector<uint16_t> dw_w_9c_tmp;
            const uint16_t* dw_w_9c_ptr = nullptr;
            if (dw_w_9c_cached.size() == static_cast<size_t>(9) * static_cast<size_t>(C)) {
                dw_w_9c_ptr = dw_w_9c_cached.data();
            } else {
                dw_w_9c_tmp = transpose_c9_to_9c(dw_w, C);
                dw_w_9c_ptr = dw_w_9c_tmp.data();
            }
#else
            (void)dw_w_9c_cached;
#endif
            std::vector<uint16_t> dw_out(static_cast<size_t>(N_pos64) * C);
            #pragma omp parallel for collapse(2) if (N_pos64 >= 16) num_threads(host_threads()) schedule(static)
            for (int m = 0; m < Mo; ++m) {
                for (int t = 0; t < To; ++t) {
                    uint16_t* dst = &dw_out[(static_cast<size_t>(m) * To + t) * C];
                    int c = 0;
#if FLM_Q4NX_HAS_AVX512
                    for (; c + 16 <= C; c += 16) {
                        __m512 acc = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dw_b.data() + c)));
                        for (int km = 0; km < 3; ++km) {
                            const int mi = m * 2 + km - 1;
                            if (mi < 0 || mi >= Mi) continue;
                            for (int kt = 0; kt < 3; ++kt) {
                                const int ti = t * 2 + kt - 1;
                                if (ti < 0 || ti >= Ti) continue;
                                const uint16_t* wp = dw_w_9c_ptr + static_cast<size_t>(km * 3 + kt) * C + c;
                                const uint16_t* ip = &in[(static_cast<size_t>(mi) * Ti + ti) * C + c];
                                acc = _mm512_fmadd_ps(
                                    bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp))),
                                    bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ip))),
                                    acc);
                            }
                        }
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), f2bf_512(acc));
                    }
#endif
                    for (; c < C; ++c) {
                        const uint16_t* wc = dw_w.data() + static_cast<size_t>(c) * 9;
                        float acc = bf2f(dw_b[static_cast<size_t>(c)]);
                        for (int km = 0; km < 3; ++km) {
                            const int mi = m * 2 + km - 1;
                            if (mi < 0 || mi >= Mi) continue;
                            for (int kt = 0; kt < 3; ++kt) {
                                const int ti = t * 2 + kt - 1;
                                if (ti < 0 || ti >= Ti) continue;
                                acc += bf2f(wc[km * 3 + kt]) *
                                       bf2f(in[(static_cast<size_t>(mi) * Ti + ti) * C + c]);
                            }
                        }
                        dst[c] = f2bf(acc);
                    }
                }
            }
            const int N_pos = static_cast<int>(N_pos64);
            std::vector<uint16_t> pw_out(static_cast<size_t>(N_pos) * C);
            bf16_fn(pw_out.data(), C, pw_w.data(), C, C, dw_out.data(), C, N_pos, tag);
            add_bias_rows_bf16(pw_out.data(), C, pw_b.data(), N_pos, C);
            silu_inplace_bf16(pw_out.data(), static_cast<size_t>(N_pos) * static_cast<size_t>(C));
            return pw_out;
        };

        // Stage 2 & 3
        auto s2 = dw_pw_silu(s1, M1, T1, M2, T2, ds_conv_mid_w, ds_conv_mid_w_9c, ds_conv_mid_b, ds_lin_mid_w, ds_lin_mid_b, "aud_ds_mid");
        auto s3 = dw_pw_silu(s2, M2, T2, M3, T3, ds_conv_end_w, ds_conv_end_w_9c, ds_conv_end_b, ds_lin_end_w, ds_lin_end_b, "aud_ds_end");

        // Stage 4: flatten(C, M3) per time step -> [T3, C * M3] (c outer, m inner, matching PyTorch flatten(1, 2))
        const int flat_dim = C * M3;
        std::vector<uint16_t> flat(static_cast<size_t>(T3) * flat_dim);
        #pragma omp parallel for if (T3 >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < T3; ++t) {
            uint16_t* dst = &flat[static_cast<size_t>(t) * flat_dim];
            for (int c = 0; c < C; ++c) {
                for (int m = 0; m < M3; ++m) {
                    dst[c * M3 + m] = s3[(static_cast<size_t>(m) * T3 + t) * C + c];
                }
            }
        }

        std::vector<uint16_t> out(static_cast<size_t>(T3) * cfg.hidden_size);
        ds_lin_out_w.project(out.data(), cfg.hidden_size, flat.data(), flat_dim, T3, q4_fn, bf16_fn, "aud_ds_out");
        add_bias_bf16(out.data(), T3, cfg.hidden_size, ds_lin_out_b.data());
        return out;
    }

    /// \brief Causal sliding-window GQA attention over contiguous `[T, DQ]` / `[T, DK]` BF16 buffers.
    static void causal_swa_gqa(uint16_t* out, const uint16_t* q, const uint16_t* k, const uint16_t* v,
                               int T, int nh, int nkv, int DH, int sliding_window) {
        using namespace flm::q4nx;
        if (!out || !q || !k || !v || T <= 0 || nh <= 0 || nkv <= 0 || DH <= 0 ||
            nh < nkv || (nh % nkv) != 0) {
            return;
        }
        const int DQ = nh * DH;
        const int DK = nkv * DH;
        const int rep = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
        const int chunk = (T <= 4) ? 1 : 8;
        #pragma omp parallel if (static_cast<size_t>(T) * nh >= 8) num_threads(host_threads())
        {
            static thread_local std::vector<float> scores;
            static thread_local std::vector<float> acc;
            if (scores.size() < static_cast<size_t>(T)) scores.resize(static_cast<size_t>(T));
            if (acc.size() < static_cast<size_t>(DH)) acc.resize(static_cast<size_t>(DH));
            #pragma omp for schedule(dynamic, chunk) collapse(2)
            for (int hd = 0; hd < nh; ++hd) {
                for (int t = 0; t < T; ++t) {
                    const int kh = hd / rep;
                    const int lo = (sliding_window > 0) ? std::max(0, t - sliding_window + 1) : 0;
                    const int count = t - lo + 1;
                    const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                    const uint16_t* k_base = k + static_cast<size_t>(lo) * DK + static_cast<size_t>(kh) * DH;
                    const uint16_t* v_base = v + static_cast<size_t>(lo) * DK + static_cast<size_t>(kh) * DH;

                    float mx = -3.4e38f;
                    gqa_scores_strided_run(scores.data(), qh, k_base, static_cast<size_t>(DK),
                                           count, static_cast<uint32_t>(DH), scale, mx, true);
                    gqa_softmax_inplace(scores.data(), count, mx);
                    std::fill_n(acc.data(), static_cast<size_t>(DH), 0.0f);
                    gqa_v_accum_strided_run(acc.data(), scores.data(), v_base, static_cast<size_t>(DK),
                                            count, static_cast<uint32_t>(DH));
                    gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH,
                                   acc.data(), static_cast<uint32_t>(DH));
                }
            }
        }
    }

    /// \brief Encode one audio clip into projected language-model embeddings `[T_enc, text_hidden_size]`.
    std::vector<uint16_t> encode_audio(const AudioClipInput& clip,
                                       const Q4LinearFn& q4_fn,
                                       const Bf16LinearFn& bf16_fn,
                                       const ShareAFn& share_a_fn = {}) const {
        using namespace flm::q4nx;
        if (!loaded) {
            throw std::runtime_error("lfm3_audio: audio encoder weights are not loaded");
        }
        if (clip.num_mel_bins <= 0 || clip.num_mel_bins != cfg.num_mel_bins || clip.num_frames <= 0 ||
            static_cast<size_t>(clip.num_mel_bins) > std::numeric_limits<size_t>::max() / static_cast<size_t>(clip.num_frames) ||
            clip.mel_features.size() != static_cast<size_t>(clip.num_mel_bins) * static_cast<size_t>(clip.num_frames)) {
            throw std::runtime_error("lfm3_audio: invalid mel_features shape");
        }
        if (cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
            cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 ||
            cfg.num_attention_heads < cfg.num_key_value_heads ||
            (cfg.num_attention_heads % cfg.num_key_value_heads) != 0 ||
            (cfg.hidden_size % cfg.num_attention_heads) != 0 ||
            cfg.head_dim() < 2 || (cfg.head_dim() % 2) != 0 ||
            cfg.conv_kernel_size <= 0 || cfg.sliding_window <= 0 ||
            cfg.text_hidden_size <= 0) {
            throw std::runtime_error("lfm3_audio: invalid audio encoder head/dimension config");
        }

        // 1. Stride-8 Conv2d downsampler -> [T, D]
        std::vector<uint16_t> x = run_downsampler(clip.mel_features.data(), clip.num_mel_bins, clip.num_frames,
                                                  q4_fn, bf16_fn);
        const int T = static_cast<int>((static_cast<int64_t>(clip.num_frames) + 7) / 8);
        const int D = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int nh = cfg.num_attention_heads;
        const int nkv = cfg.num_key_value_heads;
        const int DH = cfg.head_dim();
        const int DK = nkv * DH;
        const int K = cfg.conv_kernel_size;
        const float eps = cfg.norm_eps;

        // Precompute 1D RoPE table for positions 0..T-1
        const int half_dh = DH / 2;
        std::vector<float> inv_freq(static_cast<size_t>(half_dh));
        for (int i = 0; i < half_dh; ++i) {
            inv_freq[static_cast<size_t>(i)] = static_cast<float>(
                1.0 / std::pow(cfg.rope_theta, static_cast<double>(2 * i) / static_cast<double>(DH)));
        }
        std::vector<float> cos_tbl, sin_tbl;
        fill_rope_tables(cos_tbl, sin_tbl, inv_freq.data(), half_dh, 0, T);

        // Scratch buffers
        std::vector<uint16_t> h(static_cast<size_t>(T) * D);
        std::vector<uint16_t> mix(static_cast<size_t>(T) * D);
        std::vector<uint16_t> bcx(static_cast<size_t>(T) * 3 * D);
        std::vector<uint16_t> bx(static_cast<size_t>(T) * D);
        std::vector<uint16_t> conv_y(static_cast<size_t>(T) * D);
        std::vector<uint16_t> q(static_cast<size_t>(T) * D);
        std::vector<uint16_t> k(static_cast<size_t>(T) * DK);
        std::vector<uint16_t> v(static_cast<size_t>(T) * DK);
        std::vector<uint16_t> attn_o(static_cast<size_t>(T) * D);
        std::vector<uint16_t> ffn_a(static_cast<size_t>(T) * I);
        std::vector<uint16_t> ffn_b(static_cast<size_t>(T) * I);

        // 2. 17-layer LFM2 backbone
        for (int li = 0; li < cfg.num_hidden_layers; ++li) {
            const auto& lw = layers[static_cast<size_t>(li)];

            #pragma omp parallel for if (T >= 16) num_threads(host_threads()) schedule(static)
            for (int t = 0; t < T; ++t) {
                rms_norm_vec(&h[static_cast<size_t>(t) * D], &x[static_cast<size_t>(t) * D],
                             lw.operator_norm.data(), D, eps);
            }

            if (lw.is_attention) {
                {
                    auto shared_a = share_a_fn ? share_a_fn(h.data(), T, D, D) : std::shared_ptr<void>{};
                    lw.q_proj.project(q.data(), D, h.data(), D, T, q4_fn, bf16_fn, "aud_q_proj");
                    lw.k_proj.project(k.data(), DK, h.data(), D, T, q4_fn, bf16_fn, "aud_k_proj");
                    lw.v_proj.project(v.data(), DK, h.data(), D, T, q4_fn, bf16_fn, "aud_v_proj");
                }

                #pragma omp parallel for if (T >= 8) num_threads(host_threads()) schedule(static)
                for (int t = 0; t < T; ++t) {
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

                causal_swa_gqa(attn_o.data(), q.data(), k.data(), v.data(), T, nh, nkv, DH, cfg.sliding_window);
                lw.out_proj.project(mix.data(), D, attn_o.data(), D, T, q4_fn, bf16_fn, "aud_out_proj");
            } else {
                lw.conv_in.project(bcx.data(), 3 * D, h.data(), D, T, q4_fn, bf16_fn, "aud_conv_in");

                #pragma omp parallel for if (T >= 16) num_threads(host_threads()) schedule(static)
                for (int t = 0; t < T; ++t) {
                    const uint16_t* row = &bcx[static_cast<size_t>(t) * 3 * D];
                    uint16_t* dst = &bx[static_cast<size_t>(t) * D];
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

                std::vector<uint16_t> kd_tmp;
                const uint16_t* taps_kd = nullptr;
                if (lw.conv_taps_kd.size() == static_cast<size_t>(K) * static_cast<size_t>(D)) {
                    taps_kd = lw.conv_taps_kd.data();
                } else {
                    kd_tmp.resize(static_cast<size_t>(K) * static_cast<size_t>(D));
                    for (int d = 0; d < D; ++d) {
                        for (int k_idx = 0; k_idx < K; ++k_idx) {
                            kd_tmp[static_cast<size_t>(k_idx) * D + d] =
                                lw.conv_taps[static_cast<size_t>(d) * K + k_idx];
                        }
                    }
                    taps_kd = kd_tmp.data();
                }
                #pragma omp parallel for if (T >= 16) num_threads(host_threads()) schedule(static)
                for (int t = 0; t < T; ++t) {
                    const uint16_t* c_gate = &bcx[static_cast<size_t>(t) * 3 * D + D];
                    uint16_t* out_row = &conv_y[static_cast<size_t>(t) * D];
                    int d = 0;
#if FLM_Q4NX_HAS_AVX512
                    for (; d + 16 <= D; d += 16) {
                        __m512 acc = _mm512_setzero_ps();
                        for (int k_idx = 0; k_idx < K; ++k_idx) {
                            const int src_t = t + k_idx - (K - 1);
                            if (src_t >= 0) {
                                acc = _mm512_fmadd_ps(
                                    bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(taps_kd + static_cast<size_t>(k_idx) * D + d))),
                                    bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&bx[static_cast<size_t>(src_t) * D + d]))),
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
                        for (int k_idx = 0; k_idx < K; ++k_idx) {
                            const int src_t = t + k_idx - (K - 1);
                            if (src_t >= 0) {
                                acc += bf2f(taps_kd[static_cast<size_t>(k_idx) * D + d]) *
                                       bf2f(bx[static_cast<size_t>(src_t) * D + d]);
                            }
                        }
                        out_row[d] = f2bf(bf2f(c_gate[d]) * bf2f(f2bf(acc)));
                    }
                }

                lw.conv_out.project(mix.data(), D, conv_y.data(), D, T, q4_fn, bf16_fn, "aud_conv_out");
            }

            residual_add(x.data(), mix.data(), static_cast<size_t>(T) * D);

            #pragma omp parallel for if (T >= 16) num_threads(host_threads()) schedule(static)
            for (int t = 0; t < T; ++t) {
                rms_norm_vec(&h[static_cast<size_t>(t) * D], &x[static_cast<size_t>(t) * D],
                             lw.ffn_norm.data(), D, eps);
            }
            {
                auto shared_a = share_a_fn ? share_a_fn(h.data(), T, D, D) : std::shared_ptr<void>{};
                lw.w1.project(ffn_a.data(), I, h.data(), D, T, q4_fn, bf16_fn, "aud_w1");
                lw.w3.project(ffn_b.data(), I, h.data(), D, T, q4_fn, bf16_fn, "aud_w3");
            }
            swiglu_bf16(ffn_a.data(), ffn_a.data(), ffn_b.data(), static_cast<size_t>(T) * static_cast<size_t>(I));
            lw.w2.project(mix.data(), D, ffn_a.data(), I, T, q4_fn, bf16_fn, "aud_w2");
            residual_add(x.data(), mix.data(), static_cast<size_t>(T) * D);
        }

        // Final LFM2 embedding_norm
        #pragma omp parallel for if (T >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < T; ++t) {
            rms_norm_vec(&x[static_cast<size_t>(t) * D], &x[static_cast<size_t>(t) * D],
                         final_norm.data(), D, eps);
        }

        // 3. Audio Projector: LayerNorm(D) -> Linear1(D -> text_D) -> GELU -> Linear2(text_D -> text_D)
        #pragma omp parallel for if (T >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < T; ++t) {
            layer_norm_vec(&h[static_cast<size_t>(t) * D], &x[static_cast<size_t>(t) * D],
                           proj_ln_weight.data(), proj_ln_bias.data(), D, cfg.projector_layer_norm_eps);
        }

        const int TD = cfg.text_hidden_size;
        std::vector<uint16_t> p1(static_cast<size_t>(T) * TD);
        proj_linear_1.project(p1.data(), TD, h.data(), D, T, q4_fn, bf16_fn, "aud_proj_1");
        add_bias_bf16(p1.data(), T, TD, proj_linear_1_bias.data());
        #pragma omp parallel for if (static_cast<size_t>(T) * TD >= 1024) num_threads(host_threads()) schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(T) * TD; ++i) {
            p1[i] = f2bf(exact_gelu_f32(bf2f(p1[i])));
        }

        std::vector<uint16_t> out(static_cast<size_t>(T) * TD);
        proj_linear_2.project(out.data(), TD, p1.data(), TD, T, q4_fn, bf16_fn, "aud_proj_2");
        add_bias_bf16(out.data(), T, TD, proj_linear_2_bias.data());
        return out;
    }
};

}  // namespace lfm3
}  // namespace flm
