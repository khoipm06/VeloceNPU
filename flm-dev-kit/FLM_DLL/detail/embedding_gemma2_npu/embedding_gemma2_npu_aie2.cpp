// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for embedding_gemma2_npu:
//   - 24-layer bidirectional Gemma text backbone with per-layer embeddings (PLE),
//   - 16-layer Gemma-4 vision tower + spatial pooler + embed_vision (768 -> 512),
//   - 12-layer Gemma-4 conformer audio tower + subsample conv2d + embed_audio (1536 -> 512).
// All linear projections share a single 16-core AIE2 GemmEngine (max 2 overlays so
// embedding_gemma2_npu co-loads cleanly alongside LLM and ASR engines on XDNA 1).

#include "embedding_gemma2_npu_aie2.hpp"

#include "eg2_acc16.hpp"
#include "eg2_audio_attention.hpp"
#include "eg2_avx512.hpp"
#include "eg2_host.hpp"
#include "eg2_rot_pos_emb.hpp"
#include "eg2_tower_config.hpp"
#include "eg2_tower_mm.hpp"
#include "eg2_tower_ops.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "tensor_utils/safe_tensors.hpp"
#include "utils/debug_utils.hpp"
#include "utils/utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace eg2_aie2 {
namespace {

constexpr int kMaxTokens = 8192;
constexpr uint32_t kD = 512;
constexpr uint32_t kI = 2048;
constexpr uint32_t kDP = 512;
constexpr uint32_t kOutDim = 768;
constexpr uint32_t kNH = 4;
constexpr uint32_t kDH_S = 256;
constexpr uint32_t kNKV_S = 2;
constexpr uint32_t kDH_G = 512;
constexpr uint32_t kNKV_G = 1;
constexpr int kWindow = 512;
constexpr int kMinNpuTokens = 512;

inline uint32_t round_up_u32(uint32_t x, uint32_t m) {
    return ((x + m - 1) / m) * m;
}

/// Decode package bfp16 matrix `[rows, cols/8, 9]` into contiguous row-major BF16 `[rows, cols]`.
void decode_bfp16_to_bf16(std::vector<uint16_t>& dst,
                          const buffer<uint8_t>& src,
                          uint32_t rows,
                          uint32_t cols,
                          int nt) {
    dst.resize(static_cast<size_t>(rows) * cols);
    const size_t row_bytes = static_cast<size_t>(cols / 8) * 9;
    #pragma omp parallel for if(rows >= 64) num_threads(nt) schedule(static)
    for (int r = 0; r < static_cast<int>(rows); ++r) {
        const uint8_t* rp = src.data() + static_cast<size_t>(r) * row_bytes;
        uint16_t* out = dst.data() + static_cast<size_t>(r) * cols;
        for (uint32_t cb = 0; cb < cols / 8; ++cb) {
            const uint8_t* blk = rp + static_cast<size_t>(cb) * 9;
            for (int k = 0; k < 8; ++k) {
                out[cb * 8 + k] = eg2_host::f2bf(eg2_acc16::block_value(blk, k));
            }
        }
    }
}

/// Untile a converter `[N / tn][K / tk][tn x tk]` BF16 matrix into contiguous row-major `[N, K]`.
std::vector<uint16_t> untile_bf16(const bf16* src, uint32_t N, uint32_t K, uint32_t tk, uint32_t tn, int nt) {
    std::vector<uint16_t> dst(static_cast<size_t>(N) * K);
    #pragma omp parallel for if(N >= 64) num_threads(nt) schedule(static)
    for (int r = 0; r < static_cast<int>(N); ++r) {
        eg2_tower::tiled_row(dst.data() + static_cast<size_t>(r) * K, src, K, static_cast<uint32_t>(r), tk, tn);
    }
    return dst;
}

/// Exact match to eg2_host::norm_rope_head, writing BF16 directly for L2-packed AVX-512 BF16 attention.
inline void norm_rope_head_bf(uint16_t* y, const uint16_t* x, const float* w,
                              const float* cs, const float* sn, int dh, float eps) {
    using namespace eg2_host;
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(x, dh) / static_cast<float>(dh) + eps));
    const int h = dh / 2;
    for (int i = 0; i < h; i += 16) {
        __m512 a = _mm512_mul_ps(ld_bf(x + i), r);
        __m512 b = _mm512_mul_ps(ld_bf(x + h + i), r);
        if (w) {
            a = _mm512_mul_ps(a, _mm512_loadu_ps(w + i));
            b = _mm512_mul_ps(b, _mm512_loadu_ps(w + h + i));
        }
        if (cs) {
            const __m512 c = _mm512_loadu_ps(cs + i);
            const __m512 s = _mm512_loadu_ps(sn + i);
            st_bf(y + i, _mm512_fnmadd_ps(b, s, _mm512_mul_ps(a, c)));
            st_bf(y + h + i, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
        } else {
            st_bf(y + i, a);
            st_bf(y + h + i, b);
        }
    }
}

/// Exact match to eg2_vision.cpp head64: RMSNorm (optional weight) rounded to BF16, then 2D RoPE.
inline void vision_head64(uint16_t* x, const uint16_t* w, const uint16_t* cs, const uint16_t* sn) {
    using namespace eg2_host;
    using namespace eg2_tower;
    if (w) {
        rms_bf(x, x, w, 64);
    } else {
        const __m512 r = _mm512_set1_ps(rms_scale(x, 64));
        for (int i = 0; i < 64; i += 16) st_hu(x + i, _mm512_mul_ps(ld_bf(x + i), r));
    }
    if (!cs) return;
    for (int i = 0; i < 64; i += 32) {
        const __m512 c = ld_bf(cs + i), s = ld_bf(sn + i), lo = ld_bf(x + i), hi = ld_bf(x + i + 16);
        st_hu(x + i, _mm512_fmsub_ps(lo, c, _mm512_mul_ps(hi, s)));
        st_hu(x + i + 16, _mm512_fmadd_ps(hi, c, _mm512_mul_ps(lo, s)));
    }
}

/// Round float vector to BF16 (+0x7FFF / ties away from zero, matching eg2_audio.cpp).
inline __m512 round_hu(__m512 v) {
    const __m512i b = _mm512_add_epi32(_mm512_castps_si512(v), _mm512_set1_epi32(0x7FFF));
    return _mm512_castsi512_ps(_mm512_and_si512(b, _mm512_set1_epi32(static_cast<int>(0xFFFF0000u))));
}

inline __m512 round_ne(__m512 v) {
    __m512i b = _mm512_castps_si512(v);
    b = _mm512_add_epi32(b, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF),
                                             _mm512_and_si512(_mm512_srli_epi32(b, 16), _mm512_set1_epi32(1))));
    return _mm512_castsi512_ps(_mm512_and_si512(b, _mm512_set1_epi32(static_cast<int>(0xFFFF0000u))));
}

inline void layernorm_relu(float* x, const float* w, int C, float eps) {
    __m512 s = _mm512_setzero_ps();
    for (int c = 0; c < C; c += 16) s = _mm512_add_ps(s, _mm512_loadu_ps(x + c));
    const float mean = _mm512_reduce_add_ps(s) / static_cast<float>(C);
    const __m512 m = _mm512_set1_ps(mean);
    s = _mm512_setzero_ps();
    for (int c = 0; c < C; c += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(x + c), m);
        s = _mm512_fmadd_ps(d, d, s);
    }
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(s) / static_cast<float>(C) + eps));
    for (int c = 0; c < C; c += 16) {
        const __m512 y = _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + c), m), inv), _mm512_loadu_ps(w + c));
        _mm512_storeu_ps(x + c, round_ne(_mm512_max_ps(y, _mm512_setzero_ps())));
    }
}

inline void clip_bf(uint16_t* x, uint32_t m, float lo, float hi) {
    const __m512 l = _mm512_set1_ps(lo), h = _mm512_set1_ps(hi);
    for (uint32_t i = 0; i < m; i += 16) {
        eg2_tower::st_hu(x + i, _mm512_min_ps(_mm512_max_ps(eg2_host::ld_bf(x + i), l), h));
    }
}

inline void rms_clip(uint16_t* y, const uint16_t* x, const uint16_t* w, uint32_t m, float lo, float hi) {
    const __m512 r = _mm512_set1_ps(eg2_tower::rms_scale(x, m));
    const __m512 l = _mm512_set1_ps(lo), h = _mm512_set1_ps(hi);
    for (uint32_t i = 0; i < m; i += 16) {
        eg2_tower::st_hu(y + i, _mm512_min_ps(_mm512_max_ps(
            _mm512_mul_ps(_mm512_mul_ps(eg2_host::ld_bf(x + i), r), eg2_host::ld_bf(w + i)), l), h));
    }
}

struct ClipRange {
    float in_lo = 0.0f, in_hi = 0.0f, out_lo = 0.0f, out_hi = 0.0f;
};

struct TextLayer {
    bool global = false;
    float scalar = 1.0f;
    std::vector<uint16_t> w_qkv;      // [DQ + 2*DK, D]
    std::vector<uint16_t> w_o;        // [D, DQ]
    std::vector<uint16_t> w_gate_mlp; // [I, D]
    std::vector<uint16_t> w_up_mlp;   // [I, D]
    std::vector<uint16_t> w_down;     // [D, I]
    std::vector<uint16_t> w_ple_gate; // [DP, D]
    std::vector<uint16_t> w_ple_proj; // [D, DP]
    std::vector<float> in_norm, post_attn_norm, pre_ff_norm, post_ff_norm, post_ple_norm, q_norm, k_norm;
};

struct VisionLayer {
    std::vector<uint16_t> w_qkv;   // [3*H, H]
    std::vector<uint16_t> w_o;     // [H, H]
    std::vector<uint16_t> w_gate;  // [I, H]
    std::vector<uint16_t> w_up;    // [I, H]
    std::vector<uint16_t> w_down;  // [H, I]
    std::vector<uint16_t> q_norm, k_norm, post_o_norm, post_ffn_norm, norm1, norm2;
};

struct VisionState {
    bool loaded = false;
    uint32_t H = 0, I = 0, Padded_H = 0, Out_H = 0, POS = 0, L = 0, NHD = 0, DH = 0;
    std::vector<uint16_t> pos_table;    // [2 * POS * Padded_H]
    std::vector<uint16_t> patch_embd_w; // [Padded_H, Padded_H]
    std::vector<uint16_t> proj_w;       // [Out_H, Padded_H]
    std::vector<VisionLayer> layers;
};

struct AudioLayer {
    std::vector<uint16_t> qkv;      // [3*H, H]
    std::vector<uint16_t> o;        // [H, H]
    std::vector<uint16_t> pw1;      // [2*H, H]
    std::vector<uint16_t> pw2;      // [H, H]
    std::vector<uint16_t> up[2];    // [I, H]
    std::vector<uint16_t> down[2];  // [H, I]
    ClipRange c_q, c_k, c_v, c_o, c_pw1, c_pw2, c_up[2], c_down[2];
    std::vector<uint16_t> ffn_norm[2], ffn_post_norm[2];
    std::vector<uint16_t> attn_pre_norm, attn_post_norm, conv_norm, norm_conv, norm2;
    std::vector<uint16_t> per_dim_scale;
    buffer<bf16> conv_dw;
    std::vector<bf16> rel_keys;
};

struct AudioState {
    bool loaded = false;
    uint32_t H = 0, I = 0, OUT_DIM = 0, LANG_DIM = 0;
    int NL = 0, DH = 0, PAD = 0, num_positions = 0;
    float q_scale = 0.0f, k_scale = 0.0f, residual_weight = 0.5f;
    std::vector<float> ss_w0, ss_w1, ss_n0, ss_n1;
    std::vector<uint16_t> w_ss;      // [H, H]
    std::vector<uint16_t> w_pre;     // [OUT_DIM, H]
    std::vector<uint16_t> pre_bias;  // [OUT_DIM]
    std::vector<uint16_t> w_lang;    // [LANG_DIM, OUT_DIM]
    std::vector<AudioLayer> layers;
};

} // namespace

struct Aie2Engine::State {
    LM_Config config;
    npu_xclbin_manager* npu = nullptr;
    uint32_t L = 0;
    float eps = 1e-6f;
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;

    // Text weights
    buffer<bf16> emb;                 // [vocab][D]
    std::vector<uint16_t> w_ple;      // [L * DP, D]
    std::vector<float> ple_norm, final_norm;
    std::vector<float> w_out;         // [OUT_DIM, D]
    std::vector<TextLayer> layers;
    eg2_host::rope_table rope_s, rope_g;

    // Media towers
    eg2_tower::eg2_tower_cfg tower_cfg;
    VisionState vision;
    AudioState audio;

    void linear(uint16_t* y, int ldy, const std::vector<uint16_t>& W, int out_dim, int in_dim,
                const uint16_t* x, int ldx, int n, const char* tag) {
        if (runner) {
            runner->linear_bf16(y, ldy, W.data(), in_dim, x, ldx, n, in_dim, out_dim, tag, -1);
        } else {
            flm::q4nx::dense_bf16_matmul(y, ldy, W.data(), in_dim, x, ldx, n, in_dim, out_dim);
        }
    }

    std::string tower_weight_path(const char* key) const {
        const std::string rel = config.get<std::string>(key, "");
        if (rel.empty()) return "";
        if (std::filesystem::path(rel).is_absolute() || std::filesystem::exists(rel)) return rel;
        return utils::path_join(config.model_path, rel);
    }

    void load_vision(const std::string& path, int nt) {
        SafeTensors st(path);
        if (st.has_tensor("model.vision.0.vision_attn.q_input_min")) {
            throw std::runtime_error("embedding_gemma2(aie2): vision linears with clip ranges are not supported");
        }
        auto& v = vision;
        const uint32_t tk = tower_cfg.MM_tile_K;
        const uint32_t tn = tower_cfg.MM_tile_N;
        v.H = tower_cfg.GEMMA4E_VISION_HIDDEN_SIZE;
        v.I = tower_cfg.GEMMA4E_VISION_INTERMEDIATE_SIZE;
        v.Padded_H = round_up_u32(v.H, tk);
        v.Out_H = tower_cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE;
        v.POS = tower_cfg.GEMMA4E_POSITION_EMBEDDING_SIZE;
        v.L = tower_cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS;
        v.NHD = tower_cfg.GEMMA4E_VISION_NUM_ATTENTION_HEADS;
        v.DH = tower_cfg.GEMMA4E_VISION_HEAD_DIM;
        if (v.DH != 64 || v.NHD * v.DH != v.H) {
            throw std::runtime_error("embedding_gemma2(aie2): unsupported vision head geometry");
        }

        auto load_u16 = [&](const std::string& name) {
            buffer<bf16> b;
            st.load_weights(b, name);
            std::vector<uint16_t> out(b.size());
            std::memcpy(out.data(), b.data(), b.size() * sizeof(uint16_t));
            return out;
        };

        // Untile 2D position embedding table: 2 halves each [Padded_H, POS] -> transpose to [2][POS][Padded_H].
        {
            buffer<bf16> raw;
            st.load_weights(raw, "model.vision.patch_embedder.position_embedding_table");
            if (raw.size() != static_cast<size_t>(2) * v.POS * v.Padded_H) {
                throw std::runtime_error("embedding_gemma2(aie2): unexpected vision position_embedding_table size");
            }
            v.pos_table.resize(static_cast<size_t>(2) * v.POS * v.Padded_H);
            for (uint32_t dim = 0; dim < 2; ++dim) {
                auto w_dim = untile_bf16(raw.data() + static_cast<size_t>(dim) * v.POS * v.Padded_H,
                                         v.Padded_H, v.POS, tk, tn, nt);
                uint16_t* dst_dim = v.pos_table.data() + static_cast<size_t>(dim) * v.POS * v.Padded_H;
                for (uint32_t p = 0; p < v.POS; ++p) {
                    for (uint32_t d = 0; d < v.Padded_H; ++d) {
                        dst_dim[static_cast<size_t>(p) * v.Padded_H + d] = w_dim[static_cast<size_t>(d) * v.POS + p];
                    }
                }
            }
        }
        {
            buffer<bf16> raw;
            st.load_weights(raw, "model.vision.patch_embd.weight");
            v.patch_embd_w = untile_bf16(raw.data(), v.Padded_H, v.Padded_H, tk, tn, nt);
        }
        {
            buffer<bf16> raw;
            st.load_weights(raw, "model.vision.embedding_projection.weight");
            v.proj_w = untile_bf16(raw.data(), v.Out_H, v.Padded_H, tk, tn, nt);
        }

        v.layers.resize(v.L);
        for (uint32_t li = 0; li < v.L; ++li) {
            auto& ly = v.layers[li];
            const std::string p = "model.vision." + std::to_string(li) + ".";
            buffer<bf16> q, k, val, o, gate, up, down;
            st.load_weights(q, p + "vision_attn.q_proj.weight");
            st.load_weights(k, p + "vision_attn.k_proj.weight");
            st.load_weights(val, p + "vision_attn.v_proj.weight");
            st.load_weights(o, p + "vision_attn.out_proj.weight");
            st.load_weights(gate, p + "ffn.gate_proj.weight");
            st.load_weights(up, p + "ffn.up_proj.weight");
            st.load_weights(down, p + "ffn.down_proj.weight");

            ly.w_qkv.resize(static_cast<size_t>(3) * v.H * v.H);
            const bf16* qkv[3] = {q.data(), k.data(), val.data()};
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int r = 0; r < static_cast<int>(3 * v.H); ++r) {
                eg2_tower::tiled_row(ly.w_qkv.data() + static_cast<size_t>(r) * v.H,
                                     qkv[static_cast<uint32_t>(r) / v.H], v.H,
                                     static_cast<uint32_t>(r) % v.H, tk, tn);
            }
            ly.w_o = untile_bf16(o.data(), v.H, v.H, tk, tn, nt);
            ly.w_gate = untile_bf16(gate.data(), v.I, v.H, tk, tn, nt);
            ly.w_up = untile_bf16(up.data(), v.I, v.H, tk, tn, nt);
            ly.w_down = untile_bf16(down.data(), v.H, v.I, tk, tn, nt);

            ly.q_norm = load_u16(p + "vision_attn.q_norm.weight");
            ly.k_norm = load_u16(p + "vision_attn.k_norm.weight");
            ly.post_o_norm = load_u16(p + "post_attn_norm.weight");
            ly.post_ffn_norm = load_u16(p + "ffn_post_norm.weight");
            ly.norm1 = load_u16(p + "norm1.weight");
            ly.norm2 = load_u16(p + "norm2.weight");
        }
        v.loaded = true;
    }

    void load_audio(const std::string& path, int nt) {
        SafeTensors st(path);
        auto& a = audio;
        const uint32_t tk = tower_cfg.MM_tile_K;
        const uint32_t tn = tower_cfg.MM_tile_N;
        a.H = tower_cfg.Gemma4E_Audio_HIDDEN_SIZE;
        a.I = tower_cfg.Gemma4E_Audio_INTERMEDIATE_SIZE;
        a.OUT_DIM = tower_cfg.Gemma4E_Audio_Multimodal_Output_SIZE;
        a.LANG_DIM = tower_cfg.Gemma4E_Audio_language_projection_output_size;
        a.NL = tower_cfg.Gemma4E_Audio_num_attention_layers;
        a.DH = static_cast<int>(a.H) / tower_cfg.Gemma4E_Audio_num_attention_heads;
        a.PAD = tower_cfg.Gemma4E_Audio_conv1d_kernel_size - tower_cfg.Gemma4E_Audio_conv1d_stride;
        a.residual_weight = tower_cfg.Gemma4E_Audio_residual_weight;
        a.q_scale = (1.0f / std::sqrt(static_cast<float>(a.DH))) / std::log(2.0f);
        a.k_scale = static_cast<float>(std::log(1.0 + std::numbers::e) / std::log(2.0));

        auto scalar = [&](const std::string& name) {
            buffer<bf16> b;
            st.load_weights(b, name);
            if (b.size() != 1) throw std::runtime_error("embedding_gemma2(aie2): audio clip bound not scalar: " + name);
            return static_cast<float>(b[0]);
        };
        auto clip_of = [&](const std::string& p) {
            return ClipRange{scalar(p + ".input_min"), scalar(p + ".input_max"),
                             scalar(p + ".output_min"), scalar(p + ".output_max")};
        };
        auto load_u16 = [&](const std::string& name) {
            buffer<bf16> b;
            st.load_weights(b, name);
            std::vector<uint16_t> out(b.size());
            std::memcpy(out.data(), b.data(), b.size() * sizeof(uint16_t));
            return out;
        };
        auto load_tiled = [&](const std::string& name, uint32_t Din, uint32_t Dout) {
            buffer<bf16> w;
            st.load_weights(w, name);
            if (w.size() != static_cast<size_t>(Din) * Dout) {
                throw std::runtime_error("embedding_gemma2(aie2): audio weight size mismatch: " + name);
            }
            return untile_bf16(w.data(), Dout, Din, tk, tn, nt);
        };

        a.w_ss = load_tiled("model.audio.encode_input_projection.weight", a.H, a.H);
        a.w_pre = load_tiled("model.audio.pre_encoder.weight", a.H, a.OUT_DIM);
        a.pre_bias = load_u16("model.audio.pre_encoder.bias");
        if (a.pre_bias.size() != a.OUT_DIM) {
            throw std::runtime_error("embedding_gemma2(aie2): audio pre_encoder bias size mismatch");
        }
        a.w_lang = load_tiled("model.audio.embedding_projection.weight", a.OUT_DIM, a.LANG_DIM);

        std::vector<bf16> pos_emb(13 * a.H);
        eg2_tower::generate_gemma4_audio_rotary_pos_emb(
            static_cast<int>(a.H),
            tower_cfg.Gemma4E_Audio_attention_chunk_size,
            tower_cfg.Gemma4E_Audio_attention_context_left,
            tower_cfg.Gemma4E_Audio_attention_context_right,
            pos_emb);
        a.num_positions = static_cast<int>(pos_emb.size() / a.H);

        a.layers.resize(static_cast<size_t>(a.NL));
        for (int li = 0; li < a.NL; ++li) {
            auto& ly = a.layers[static_cast<size_t>(li)];
            const std::string p = "model.audio." + std::to_string(li) + ".";
            {
                buffer<bf16> q, k, val;
                st.load_weights(q, p + "attn_q_proj.weight");
                st.load_weights(k, p + "attn_k_proj.weight");
                st.load_weights(val, p + "attn_v_proj.weight");
                const bf16* qkv[3] = {q.data(), k.data(), val.data()};
                ly.qkv.resize(static_cast<size_t>(3) * a.H * a.H);
                #pragma omp parallel for num_threads(nt) schedule(static)
                for (int r = 0; r < static_cast<int>(3 * a.H); ++r) {
                    eg2_tower::tiled_row(ly.qkv.data() + static_cast<size_t>(r) * a.H,
                                         qkv[static_cast<uint32_t>(r) / a.H], a.H,
                                         static_cast<uint32_t>(r) % a.H, tk, tn);
                }
            }
            ly.c_q = clip_of(p + "attn_q_proj");
            ly.c_k = clip_of(p + "attn_k_proj");
            ly.c_v = clip_of(p + "attn_v_proj");
            if (ly.c_k.in_lo != ly.c_q.in_lo || ly.c_k.in_hi != ly.c_q.in_hi ||
                ly.c_v.in_lo != ly.c_q.in_lo || ly.c_v.in_hi != ly.c_q.in_hi) {
                throw std::runtime_error("embedding_gemma2(aie2): audio q/k/v input clip ranges differ");
            }
            ly.o = load_tiled(p + "attn_out_proj.weight", a.H, a.H);
            ly.c_o = clip_of(p + "attn_out_proj");
            ly.pw1 = load_tiled(p + "conv_pw_1.weight", a.H, 2 * a.H);
            ly.c_pw1 = clip_of(p + "conv_pw_1");
            ly.pw2 = load_tiled(p + "conv_pw_2.weight", a.H, a.H);
            ly.c_pw2 = clip_of(p + "conv_pw_2");

            for (int f = 0; f < 2; ++f) {
                const std::string s = f ? "_1" : "";
                ly.up[f] = load_tiled(p + "ffn.up_proj" + s + ".weight", a.H, a.I);
                ly.c_up[f] = clip_of(p + "ffn.up_proj" + s);
                ly.down[f] = load_tiled(p + "ffn.down_proj" + s + ".weight", a.I, a.H);
                ly.c_down[f] = clip_of(p + "ffn.down_proj" + s);
                ly.ffn_norm[f] = load_u16(p + "ffn_norm" + s + ".weight");
                buffer<bf16> post;
                st.load_weights(post, p + "ffn_post_norm" + s + ".weight");
                ly.ffn_post_norm[f].resize(post.size());
                for (size_t i = 0; i < post.size(); ++i) {
                    const bf16 scaled = post[i] * a.residual_weight;
                    std::memcpy(&ly.ffn_post_norm[f][i], &scaled, sizeof(uint16_t));
                }
            }
            {
                buffer<bf16> k_rel;
                st.load_weights(k_rel, p + "attn_k_proj.rel_weight");
                if (k_rel.size() != static_cast<size_t>(a.H) * a.H) {
                    throw std::runtime_error("embedding_gemma2(aie2): audio rel_weight size mismatch");
                }
                ly.rel_keys.assign(static_cast<size_t>(a.num_positions) * a.H, bf16(0));
                eg2_tower::simd_gemm_abt_bf16(pos_emb.data(), k_rel.data(), ly.rel_keys.data(),
                                              a.num_positions, static_cast<int>(a.H), static_cast<int>(a.H),
                                              static_cast<int>(a.H), static_cast<int>(a.H), static_cast<int>(a.H));
            }
            ly.attn_post_norm = load_u16(p + "attn_post_norm.weight");
            ly.attn_pre_norm = load_u16(p + "attn_pre_norm.weight");
            st.load_weights(ly.conv_dw, p + "conv_dw.weight");
            ly.conv_norm = load_u16(p + "conv_norm.weight");
            ly.norm_conv = load_u16(p + "norm_conv.weight");
            ly.norm2 = load_u16(p + "ln2.weight");

            buffer<bf16> pds;
            st.load_weights(pds, p + "pre_dim_scale.weight");
            ly.per_dim_scale.resize(pds.size());
            for (size_t i = 0; i < pds.size(); ++i) {
                const bf16 scaled = pds[i] * a.q_scale;
                std::memcpy(&ly.per_dim_scale[i], &scaled, sizeof(uint16_t));
            }
            if (ly.per_dim_scale.size() != static_cast<size_t>(a.DH) ||
                ly.conv_dw.size() != static_cast<size_t>(tower_cfg.Gemma4E_Audio_conv1d_kernel_size) * a.H) {
                throw std::runtime_error("embedding_gemma2(aie2): audio per-dim scale or conv_dw size mismatch");
            }
        }

        // Subsample conv2d weights
        {
            buffer<bf16> w0, n0, w1, n1;
            st.load_weights(w0, "model.audio.subsample.conv_layer0.weight");
            st.load_weights(n0, "model.audio.subsample.conv_layer0.norm.weight");
            st.load_weights(w1, "model.audio.subsample.conv_layer1.weight");
            st.load_weights(n1, "model.audio.subsample.conv_layer1.norm.weight");
            const int K = tower_cfg.Gemma4E_Audio_conv2d_kernel_size;
            const int C0 = tower_cfg.Gemma4E_Audio_subsampling_conv_channels_0;
            const int C1 = tower_cfg.Gemma4E_Audio_subsampling_conv_channels_1;
            if (w0.size() != static_cast<size_t>(C0) * K * K ||
                w1.size() != static_cast<size_t>(C1) * C0 * K * K ||
                n0.size() != static_cast<size_t>(C0) || n1.size() != static_cast<size_t>(C1)) {
                throw std::runtime_error("embedding_gemma2(aie2): audio subsample weight size mismatch");
            }
            a.ss_w0.resize(static_cast<size_t>(K) * K * C0);
            for (int c = 0; c < C0; ++c)
                for (int k = 0; k < K * K; ++k)
                    a.ss_w0[static_cast<size_t>(k) * C0 + c] = static_cast<float>(w0[static_cast<size_t>(c) * K * K + k]);
            a.ss_w1.resize(static_cast<size_t>(C0) * K * K * C1);
            for (int oc = 0; oc < C1; ++oc)
                for (int ic = 0; ic < C0; ++ic)
                    for (int k = 0; k < K * K; ++k)
                        a.ss_w1[(static_cast<size_t>(ic * K * K + k)) * C1 + oc] =
                            static_cast<float>(w1[(static_cast<size_t>(oc * C0 + ic)) * K * K + k]);
            a.ss_n0.resize(static_cast<size_t>(C0));
            a.ss_n1.resize(static_cast<size_t>(C1));
            for (int c = 0; c < C0; ++c) a.ss_n0[c] = static_cast<float>(n0[c]);
            for (int c = 0; c < C1; ++c) a.ss_n1[c] = static_cast<float>(n1[c]);
        }
        a.loaded = true;
    }

    void subsample_audio(const eg2_audio_payload_t& p, const std::vector<int>& start, bf16* out, int nt) const {
        const auto& a = audio;
        const int K = tower_cfg.Gemma4E_Audio_conv2d_kernel_size;
        const int pad = tower_cfg.Gemma4e_Audio_conv2d_Padding;
        const int st = tower_cfg.Gemma4E_Audio_conv2d_Stride;
        const int C0 = tower_cfg.Gemma4E_Audio_subsampling_conv_channels_0;
        const int C1 = tower_cfg.Gemma4E_Audio_subsampling_conv_channels_1;
        const int W = p.mel_spectrogram_bins_per_audio[0];
        auto co = [&](int x) { return (x + 2 * pad - K) / st + 1; };
        const int W0 = co(W), W1 = co(W0);
        if (C0 % 16 || C1 % 16 || C0 > 256 || C1 > 64 || static_cast<size_t>(W1) * C1 != a.H) {
            throw std::runtime_error("embedding_gemma2(aie2): unsupported audio subsample shape");
        }
        constexpr int BAND = 4;
        constexpr int OW = 4;
        const int R0 = (BAND - 1) * st + K;
        const int WP = W0 + 2 * pad + K;
        std::vector<int> task0(p.num_audios + 1, 0);
        for (unsigned int i = 0; i < p.num_audios; ++i) {
            task0[i + 1] = task0[i] + (co(co(p.mel_spectrogram_frames_per_audio[i])) + BAND - 1) / BAND;
        }
        const float eps_ln = 1e-6f;
        #pragma omp parallel num_threads(nt)
        {
            std::vector<float> b0(static_cast<size_t>(R0) * WP * C0, 0.0f);
            std::vector<float> y(static_cast<size_t>(OW) * C1);
            #pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < task0.back(); ++t) {
                const int i = static_cast<int>(std::upper_bound(task0.begin(), task0.end(), t) - task0.begin()) - 1;
                const int T = p.mel_spectrogram_frames_per_audio[i], H0 = co(T), H1 = co(H0);
                const bf16* mel = p.mel_spectrograms[i].data();
                const int oh0 = (t - task0[i]) * BAND, oh1 = std::min(H1, oh0 + BAND);
                const int r0 = oh0 * st - pad, nr = (oh1 - oh0 - 1) * st + K;

                for (int r = 0; r < nr; ++r) {
                    const int h0 = r0 + r;
                    if (h0 < 0 || h0 >= H0) continue;
                    for (int w = 0; w < W0; ++w) {
                        __m512 acc[16];
                        for (int v = 0; v < C0 / 16; ++v) acc[v] = _mm512_setzero_ps();
                        for (int kh = 0; kh < K; ++kh) {
                            const int ih = h0 * st - pad + kh;
                            if (ih < 0 || ih >= T) continue;
                            for (int kw = 0; kw < K; ++kw) {
                                const int iw = w * st - pad + kw;
                                const __m512 x = _mm512_set1_ps(iw >= 0 && iw < W ? static_cast<float>(mel[static_cast<size_t>(ih) * W + iw]) : 0.0f);
                                const float* wk = &a.ss_w0[static_cast<size_t>(kh * K + kw) * C0];
                                for (int v = 0; v < C0 / 16; ++v) acc[v] = _mm512_fmadd_ps(x, _mm512_loadu_ps(wk + 16 * v), acc[v]);
                            }
                        }
                        float* o = &b0[(static_cast<size_t>(r) * WP + pad + w) * C0];
                        for (int v = 0; v < C0 / 16; ++v) _mm512_storeu_ps(o + 16 * v, round_hu(acc[v]));
                        layernorm_relu(o, a.ss_n0.data(), C0, eps_ln);
                    }
                }
                for (int oh = oh0; oh < oh1; ++oh) {
                    for (int ow = 0; ow < W1; ow += OW) {
                        const int nb = std::min(OW, W1 - ow);
                        __m512 acc[OW][4];
                        for (int j = 0; j < OW; ++j)
                            for (int v = 0; v < C1 / 16; ++v) acc[j][v] = _mm512_setzero_ps();
                        for (int ic = 0; ic < C0; ++ic) {
                            for (int kh = 0; kh < K; ++kh) {
                                const int h0 = oh * st - pad + kh;
                                if (h0 < 0 || h0 >= H0) continue;
                                const float* row = &b0[static_cast<size_t>(h0 - r0) * WP * C0 + ic];
                                for (int kw = 0; kw < K; ++kw) {
                                    const float* wk = &a.ss_w1[(static_cast<size_t>(ic * K + kh) * K + kw) * C1];
                                    const __m512 w_0 = _mm512_loadu_ps(wk);
                                    const __m512 w_1 = C1 > 16 ? _mm512_loadu_ps(wk + 16) : w_0;
                                    for (int j = 0; j < nb; ++j) {
                                        const __m512 x = _mm512_set1_ps(row[static_cast<size_t>((ow + j) * st + kw) * C0]);
                                        acc[j][0] = _mm512_fmadd_ps(x, w_0, acc[j][0]);
                                        if (C1 > 16) acc[j][1] = _mm512_fmadd_ps(x, w_1, acc[j][1]);
                                        for (int v = 2; v < C1 / 16; ++v) acc[j][v] = _mm512_fmadd_ps(x, _mm512_loadu_ps(wk + 16 * v), acc[j][v]);
                                    }
                                }
                            }
                        }
                        bf16* dst = out + static_cast<size_t>(start[i] + oh) * a.H + static_cast<size_t>(ow) * C1;
                        for (int j = 0; j < nb; ++j) {
                            float* yj = &y[static_cast<size_t>(j) * C1];
                            for (int v = 0; v < C1 / 16; ++v) _mm512_storeu_ps(yj + 16 * v, round_hu(acc[j][v]));
                            layernorm_relu(yj, a.ss_n1.data(), C1, eps_ln);
                            for (int v = 0; v < C1 / 16; ++v) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(j) * C1 + 16 * v),
                                                    _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(_mm512_loadu_ps(yj + 16 * v)), 16)));
                            }
                        }
                    }
                }
            }
        }
    }
};

Aie2Engine::Aie2Engine(LM_Config config, npu_xclbin_manager* npu) : st_(std::make_unique<State>()) {
    st_->config = config;
    st_->npu = npu;

    const nlohmann::json& tc = config.sub("text_config");
    st_->L = cfg_get<uint32_t>(tc, "num_hidden_layers", 0);
    st_->eps = cfg_get<float>(tc, "rms_norm_eps", 1e-6f);
    if (cfg_get<uint32_t>(tc, "hidden_size", 0) != kD ||
        cfg_get<uint32_t>(tc, "intermediate_size", 0) != kI ||
        cfg_get<uint32_t>(tc, "num_attention_heads", 0) != kNH ||
        cfg_get<uint32_t>(tc, "num_key_value_heads", 0) != kNKV_S ||
        cfg_get<uint32_t>(tc, "head_dim", 0) != kDH_S ||
        cfg_get<uint32_t>(tc, "hidden_size_per_layer_input", 0) != kDP ||
        cfg_get<uint32_t>(tc, "embedding_dim", 0) != kOutDim ||
        cfg_get<int>(tc, "sliding_window", 0) != kWindow) {
        throw std::runtime_error("embedding_gemma2(aie2): unsupported text_config shape");
    }
    const nlohmann::json& types = tc.at("layer_types");
    if (types.size() != st_->L) {
        throw std::runtime_error("embedding_gemma2(aie2): layer_types count mismatch");
    }
    st_->layers.resize(st_->L);
    for (uint32_t i = 0; i < st_->L; ++i) {
        st_->layers[i].global = (types[i].get<std::string>() == "full_attention");
    }
    const nlohmann::json& rp = cfg_sub(tc, "rope_parameters");
    st_->rope_s.dh = kDH_S;
    st_->rope_s.theta = cfg_get<float>(cfg_sub(rp, "sliding_attention"), "rope_theta", 10000.0f);
    st_->rope_g.dh = kDH_G;
    st_->rope_g.theta = cfg_get<float>(cfg_sub(rp, "full_attention"), "rope_theta", 1000000.0f);

    st_->runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    // Cap at 2 overlays (128x512x512 + 256x2048x2048) to conserve amdxdna hw_context slots
    // when co-loaded with a chat LLM and/or ASR engine on AIE2.
    st_->runner->init(
        npu,
        config.exec_path,
        "embedding_gemma2",
        kMinNpuTokens,
        2048,
        3072,
        "host fallback: AIE2 (NPU1) detected, using AVX-512 BF16 matmul below min_tokens",
        /*enable_decode_npu=*/false,
        /*force_host_prefill=*/false,
        /*force_profile=*/false,
        /*force_verify=*/false,
        /*max_gemm_overlays_override=*/2,
        /*prefer_large_gemm=*/false);
}

Aie2Engine::~Aie2Engine() = default;

bool Aie2Engine::has_vision() const noexcept { return st_->vision.loaded; }
bool Aie2Engine::has_audio() const noexcept { return st_->audio.loaded; }

void Aie2Engine::load_weights(Q4NX& q4nx) {
    using namespace eg2_host;
    auto& s = *st_;
    const int nt = host_threads();

    const uint32_t vocab = cfg_get<uint32_t>(s.config.sub("text_config"), "vocab_size", 0);
    check_tensor(q4nx, "model.embed_tokens.weight", "BF16", static_cast<size_t>(vocab) * kD * 2);
    q4nx.load_weights(s.emb, "model.embed_tokens.weight");
    s.final_norm = load_f32(q4nx, "model.norm.weight", kD);
    s.ple_norm = load_f32(q4nx, "model.ple.per_layer_projection_norm.weight", kDP);

    {
        buffer<uint8_t> w;
        load_bfp16(q4nx, w, "model.ple.per_layer_model_projection.weight", static_cast<size_t>(s.L) * kDP, kD);
        decode_bfp16_to_bf16(s.w_ple, w, s.L * kDP, kD, nt);

        load_bfp16(q4nx, w, "model.embedding_projection.weight", kOutDim, kD);
        s.w_out.resize(static_cast<size_t>(kOutDim) * kD);
        for (uint32_t r = 0; r < kOutDim; ++r) {
            for (uint32_t k = 0; k < kD; ++k) {
                s.w_out[static_cast<size_t>(r) * kD + k] =
                    eg2_acc16::block_value(w.data() + ((static_cast<size_t>(r) * kD + k) / 8) * 9, k % 8);
            }
        }
    }

    for (uint32_t l = 0; l < s.L; ++l) {
        auto& ly = s.layers[l];
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const uint32_t dh = ly.global ? kDH_G : kDH_S;
        const uint32_t nkv = ly.global ? kNKV_G : kNKV_S;
        const uint32_t DQ = kNH * dh, DK = nkv * dh;

        ly.in_norm = load_f32(q4nx, p + "input_layernorm.weight", kD);
        ly.post_attn_norm = load_f32(q4nx, p + "post_attention_layernorm.weight", kD);
        ly.pre_ff_norm = load_f32(q4nx, p + "pre_feedforward_layernorm.weight", kD);
        ly.post_ff_norm = load_f32(q4nx, p + "post_feedforward_layernorm.weight", kD);
        ly.post_ple_norm = load_f32(q4nx, p + "ple_block.post_per_layer_input_norm.weight", kD);
        ly.q_norm = load_f32(q4nx, p + "self_attn.q_norm.weight", dh);
        ly.k_norm = load_f32(q4nx, p + "self_attn.k_norm.weight", dh);
        ly.scalar = load_f32(q4nx, p + "layer_scalar", 1)[0];

        buffer<uint8_t> wq, wk, wv, w;
        load_bfp16(q4nx, wq, p + "self_attn.q_proj.weight", DQ, kD);
        load_bfp16(q4nx, wk, p + "self_attn.k_proj.weight", DK, kD);
        load_bfp16(q4nx, wv, p + "self_attn.v_proj.weight", DK, kD);
        std::vector<uint16_t> q_bf, k_bf, v_bf;
        decode_bfp16_to_bf16(q_bf, wq, DQ, kD, nt);
        decode_bfp16_to_bf16(k_bf, wk, DK, kD, nt);
        decode_bfp16_to_bf16(v_bf, wv, DK, kD, nt);
        ly.w_qkv.resize(static_cast<size_t>(DQ + 2 * DK) * kD);
        std::memcpy(ly.w_qkv.data(), q_bf.data(), q_bf.size() * sizeof(uint16_t));
        std::memcpy(ly.w_qkv.data() + q_bf.size(), k_bf.data(), k_bf.size() * sizeof(uint16_t));
        std::memcpy(ly.w_qkv.data() + q_bf.size() + k_bf.size(), v_bf.data(), v_bf.size() * sizeof(uint16_t));

        load_bfp16(q4nx, w, p + "self_attn.o_proj.weight", kD, DQ);
        decode_bfp16_to_bf16(ly.w_o, w, kD, DQ, nt);

        load_bfp16(q4nx, w, p + "mlp.gate_proj.weight", kI, kD);
        decode_bfp16_to_bf16(ly.w_gate_mlp, w, kI, kD, nt);
        load_bfp16(q4nx, w, p + "mlp.up_proj.weight", kI, kD);
        decode_bfp16_to_bf16(ly.w_up_mlp, w, kI, kD, nt);
        load_bfp16(q4nx, w, p + "mlp.down_proj.weight", kD, kI);
        decode_bfp16_to_bf16(ly.w_down, w, kD, kI, nt);

        load_bfp16(q4nx, w, p + "ple_block.per_layer_input_gate.weight", kDP, kD);
        decode_bfp16_to_bf16(ly.w_ple_gate, w, kDP, kD, nt);
        load_bfp16(q4nx, w, p + "ple_block.per_layer_projection.weight", kD, kDP);
        decode_bfp16_to_bf16(ly.w_ple_proj, w, kD, kDP, nt);
    }

    const std::string vp = s.tower_weight_path("vision_model_weight");
    const std::string ap = s.tower_weight_path("audio_model_weight");
    if (!vp.empty() || !ap.empty()) {
        s.tower_cfg = eg2_tower::eg2_tower_cfg::from(s.config);
        if (!vp.empty()) {
            if (!std::filesystem::exists(vp)) {
                throw std::runtime_error("embedding_gemma2(aie2): missing vision weights " + vp);
            }
            s.load_vision(vp, nt);
        }
        if (!ap.empty()) {
            if (!std::filesystem::exists(ap)) {
                throw std::runtime_error("embedding_gemma2(aie2): missing audio weights " + ap);
            }
            s.load_audio(ap, nt);
        }
    }
}

std::vector<float> Aie2Engine::run(const std::vector<int>& ids,
                                   const std::vector<eg2_embed_span>& spans,
                                   std::vector<std::vector<float>>* hidden) {
    using namespace eg2_host;
    auto& s = *st_;
    const int n = static_cast<int>(ids.size());
    if (n < 1 || n > kMaxTokens) {
        throw std::invalid_argument("embedding_gemma2: input length out of range");
    }
    const uint32_t vocab = static_cast<uint32_t>(s.emb.size() / kD);
    for (int id : ids) {
        if (id < 0 || static_cast<uint32_t>(id) >= vocab) {
            throw std::invalid_argument("embedding_gemma2: token id out of range");
        }
    }
    for (const eg2_embed_span& e : spans) {
        if (!e.data || e.pos < 0 || e.rows < 0 || e.pos + e.rows > n) {
            throw std::invalid_argument("embedding_gemma2: embedding rows out of range");
        }
    }

    const int nt = host_threads();
    pin_threads pin(nt);
    stage_timer T;
    T.start();
    if (s.runner) s.runner->begin_prefill();
    s.rope_s.ensure(n);
    s.rope_g.ensure(n);
    if (hidden) hidden->clear();

    std::vector<float> X(static_cast<size_t>(n) * kD, 0.0f);
    std::vector<const float*> media(static_cast<size_t>(n), nullptr);
    for (const eg2_embed_span& e : spans) {
        for (int p = 0; p < e.rows; ++p) media[static_cast<size_t>(e.pos + p)] = e.data + static_cast<size_t>(p) * kD;
    }
    const float emb_scale = std::sqrt(static_cast<float>(kD));
    #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
    for (int r = 0; r < n; ++r) {
        float* x = &X[static_cast<size_t>(r) * kD];
        if (media[static_cast<size_t>(r)]) {
            std::memcpy(x, media[static_cast<size_t>(r)], kD * sizeof(float));
            continue;
        }
        const uint16_t* e = u16p(s.emb.data()) + static_cast<size_t>(ids[static_cast<size_t>(r)]) * kD;
        for (uint32_t i = 0; i < kD; ++i) x[i] = bf2f(e[i]) * emb_scale;
    }
    if (hidden) hidden->emplace_back(X.begin(), X.end());
    T.tick("embed");

    // Per-layer inputs: norm(reshape(bf16(X) @ W_ple^T / sqrt(512), [L][512]))
    std::vector<uint16_t> H_d(static_cast<size_t>(n) * kD);
    #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
    for (int r = 0; r < n; ++r) {
        const float* x = &X[static_cast<size_t>(r) * kD];
        uint16_t* h = &H_d[static_cast<size_t>(r) * kD];
        for (uint32_t i = 0; i < kD; i += 16) st_bf(h + i, _mm512_loadu_ps(x + i));
    }
    const uint32_t ple_cols = s.L * kDP;
    std::vector<uint16_t> Y_ple(static_cast<size_t>(n) * ple_cols);
    s.linear(Y_ple.data(), static_cast<int>(ple_cols), s.w_ple, static_cast<int>(ple_cols), static_cast<int>(kD),
             H_d.data(), static_cast<int>(kD), n, "eg2_ple_model");

    std::vector<uint16_t> P(static_cast<size_t>(s.L) * n * kDP);
    const float ple_scale = 1.0f / std::sqrt(static_cast<float>(kD));
    #pragma omp parallel for if(n >= 4) num_threads(nt) schedule(static)
    for (int r = 0; r < n; ++r) {
        const uint16_t* yr = &Y_ple[static_cast<size_t>(r) * ple_cols];
        for (uint32_t l = 0; l < s.L; ++l) {
            norm_bf_to_bf(&P[(static_cast<size_t>(l) * n + r) * kDP], yr + static_cast<size_t>(l) * kDP,
                          ple_scale, s.ple_norm.data(), static_cast<int>(kDP), s.eps);
        }
    }
    T.tick("ple_model");

    // Reusable layer buffers
    const uint32_t max_dq = kNH * kDH_G;
    const uint32_t max_qkv = max_dq + 2 * kNKV_G * kDH_G;
    std::vector<uint16_t> Y_qkv(static_cast<size_t>(n) * max_qkv);
    std::vector<uint16_t> H_o(static_cast<size_t>(n) * max_dq);
    std::vector<uint16_t> Y_d(static_cast<size_t>(n) * kD);
    std::vector<uint16_t> Y_gate_mlp(static_cast<size_t>(n) * kI);
    std::vector<uint16_t> Y_up_mlp(static_cast<size_t>(n) * kI);
    std::vector<uint16_t> Y_ple_gate(static_cast<size_t>(n) * kDP);
    std::vector<uint16_t> Q_bf, K_bf, V_bf;

    for (uint32_t l = 0; l < s.L; ++l) {
        const auto& ly = s.layers[l];
        const uint32_t dh = ly.global ? kDH_G : kDH_S;
        const uint32_t nkv = ly.global ? kNKV_G : kNKV_S;
        const uint32_t DQ = kNH * dh, DK = nkv * dh, W = DQ + 2 * DK;
        const rope_table& rt = ly.global ? s.rope_g : s.rope_s;

        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            norm_f32_to_bf(&H_d[static_cast<size_t>(r) * kD], &X[static_cast<size_t>(r) * kD],
                           ly.in_norm.data(), static_cast<int>(kD), s.eps);
        }
        s.linear(Y_qkv.data(), static_cast<int>(W), ly.w_qkv, static_cast<int>(W), static_cast<int>(kD),
                 H_d.data(), static_cast<int>(kD), n, "eg2_qkv");
        T.tick("qkv");

        Q_bf.resize(static_cast<size_t>(n) * DQ);
        K_bf.resize(static_cast<size_t>(n) * DK);
        V_bf.resize(static_cast<size_t>(n) * DK);
        #pragma omp parallel for if(n >= 8) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            const uint16_t* y = &Y_qkv[static_cast<size_t>(r) * W];
            const float* cs = &rt.cs[static_cast<size_t>(r) * dh / 2];
            const float* sn = &rt.sn[static_cast<size_t>(r) * dh / 2];
            for (uint32_t h = 0; h < kNH; ++h) {
                norm_rope_head_bf(&Q_bf[static_cast<size_t>(r) * DQ + h * dh], y + h * dh,
                                  ly.q_norm.data(), cs, sn, static_cast<int>(dh), s.eps);
            }
            for (uint32_t h = 0; h < nkv; ++h) {
                norm_rope_head_bf(&K_bf[static_cast<size_t>(r) * DK + h * dh], y + DQ + h * dh,
                                  ly.k_norm.data(), cs, sn, static_cast<int>(dh), s.eps);
                norm_rope_head_bf(&V_bf[static_cast<size_t>(r) * DK + h * dh], y + DQ + DK + h * dh,
                                  nullptr, nullptr, nullptr, static_cast<int>(dh), s.eps);
            }
        }
        T.tick("qkv_norm_rope");

        flm::q4nx::gqa_bidirectional_attention_host(
            H_o.data(), Q_bf.data(), K_bf.data(), V_bf.data(), n,
            kNH, nkv, dh, /*scale=*/1.0f, ly.global ? 0 : kWindow);
        T.tick(ly.global ? "attn_global" : "attn_sliding");

        s.linear(Y_d.data(), static_cast<int>(kD), ly.w_o, static_cast<int>(kD), static_cast<int>(DQ),
                 H_o.data(), static_cast<int>(DQ), n, "eg2_o");
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            float* x = &X[static_cast<size_t>(r) * kD];
            add_norm_bf(x, &Y_d[static_cast<size_t>(r) * kD], ly.post_attn_norm.data(), static_cast<int>(kD), s.eps);
            norm_f32_to_bf(&H_d[static_cast<size_t>(r) * kD], x, ly.pre_ff_norm.data(), static_cast<int>(kD), s.eps);
        }
        T.tick("o");

        // GeGLU MLP: gelu_tanh(gate) * up -> down
        {
            auto shared_a = s.runner ? s.runner->share_input_a(H_d.data(), n, static_cast<int>(kD), static_cast<int>(kD))
                                     : flm::aie2::GemmEngine::SharedAGuard{};
            s.linear(Y_gate_mlp.data(), static_cast<int>(kI), ly.w_gate_mlp, static_cast<int>(kI), static_cast<int>(kD),
                     H_d.data(), static_cast<int>(kD), n, "eg2_gate");
            s.linear(Y_up_mlp.data(), static_cast<int>(kI), ly.w_up_mlp, static_cast<int>(kI), static_cast<int>(kD),
                     H_d.data(), static_cast<int>(kD), n, "eg2_up");
        }
        flm::q4nx::geglu_bf16(Y_gate_mlp.data(), Y_gate_mlp.data(), Y_up_mlp.data(),
                                   static_cast<size_t>(n) * kI);
        s.linear(Y_d.data(), static_cast<int>(kD), ly.w_down, static_cast<int>(kD), static_cast<int>(kI),
                 Y_gate_mlp.data(), static_cast<int>(kI), n, "eg2_down");
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            float* x = &X[static_cast<size_t>(r) * kD];
            add_norm_bf(x, &Y_d[static_cast<size_t>(r) * kD], ly.post_ff_norm.data(), static_cast<int>(kD), s.eps);
            uint16_t* h = &H_d[static_cast<size_t>(r) * kD];
            for (uint32_t i = 0; i < kD; i += 16) st_bf(h + i, _mm512_loadu_ps(x + i));
        }
        T.tick("mlp");

        // Per-layer input gate (with tanh GELU) * P[l] -> projection -> post_ple_norm -> residual * scalar
        s.linear(Y_ple_gate.data(), static_cast<int>(kDP), ly.w_ple_gate, static_cast<int>(kDP), static_cast<int>(kD),
                 H_d.data(), static_cast<int>(kD), n, "eg2_ple_gate");
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            uint16_t* g = &Y_ple_gate[static_cast<size_t>(r) * kDP];
            const uint16_t* p = &P[(static_cast<size_t>(l) * n + r) * kDP];
            for (uint32_t i = 0; i < kDP; i += 16) {
                const __m512 gv = flm::q4nx::gelu_tanh_ps_avx512(ld_bf(g + i));
                const __m512 g_bf = flm::q4nx::bf16_to_f32_512(flm::q4nx::f2bf_512(gv));
                st_bf(g + i, _mm512_mul_ps(g_bf, ld_bf(p + i)));
            }
        }
        s.linear(Y_d.data(), static_cast<int>(kD), ly.w_ple_proj, static_cast<int>(kD), static_cast<int>(kDP),
                 Y_ple_gate.data(), static_cast<int>(kDP), n, "eg2_ple_proj");
        const __m512 sc = _mm512_set1_ps(ly.scalar);
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            float* x = &X[static_cast<size_t>(r) * kD];
            add_norm_bf(x, &Y_d[static_cast<size_t>(r) * kD], ly.post_ple_norm.data(), static_cast<int>(kD), s.eps);
            if (ly.scalar != 1.0f) {
                for (uint32_t i = 0; i < kD; i += 16) {
                    _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), sc));
                }
            }
        }
        if (hidden) hidden->emplace_back(X.begin(), X.end());
        T.tick("ple_proj");
    }

    // Mean over tokens of norm(X), then 512 -> 768 projection, L2-normalised
    std::vector<double> mean(kD, 0.0);
    std::vector<float> t(kD);
    for (int r = 0; r < n; ++r) {
        const float* x = &X[static_cast<size_t>(r) * kD];
        const float rs = 1.0f / std::sqrt(sum_sq_f32(x, static_cast<int>(kD)) / static_cast<float>(kD) + s.eps);
        for (uint32_t i = 0; i < kD; ++i) mean[i] += static_cast<double>(x[i] * rs * s.final_norm[i]);
    }
    for (uint32_t i = 0; i < kD; ++i) t[i] = static_cast<float>(mean[i] / static_cast<double>(n));

    std::vector<float> out(kOutDim);
    double ss = 0.0;
    for (uint32_t o = 0; o < kOutDim; ++o) {
        out[o] = dot_f32(&s.w_out[static_cast<size_t>(o) * kD], t.data(), static_cast<int>(kD));
        ss += static_cast<double>(out[o]) * out[o];
    }
    const float inv = ss > 0.0 ? static_cast<float>(1.0 / std::sqrt(ss)) : 0.0f;
    for (float& v : out) v *= inv;
    T.tick("pool");
    T.print(n, n);
    if (s.runner) s.runner->end_prefill(n, "embedding_gemma2");
    return out;
}

std::vector<float> Aie2Engine::encode_images(const eg2_image_payload_t& p) {
    using namespace eg2_host;
    using namespace eg2_tower;
    auto& s = *st_;
    if (!s.vision.loaded) {
        throw std::runtime_error("embedding_gemma2(aie2): the package has no vision tower");
    }
    if (p.num_images == 0) return {};
    if (p.pixel_values.size() != p.num_images || p.valid_patch_size_per_image.size() != p.num_images ||
        p.image_grid_pairs_per_image.size() != p.num_images || p.num_soft_tokens_per_image.size() != p.num_images ||
        p.image_patch__element_per_patch.size() != p.num_images) {
        throw std::runtime_error("embedding_gemma2(aie2): image payload sizes mismatch");
    }

    const auto& v = s.vision;
    const int nt = host_threads();
    pin_threads pin(nt);
    stage_timer prof;
    prof.start();
    if (s.runner) s.runner->begin_prefill();

    std::vector<int> seq_len_per_image;
    std::vector<int> start_per_image;
    int seq_len = 0;
    for (unsigned int i = 0; i < p.num_images; ++i) {
        const int valid = static_cast<int>(p.valid_patch_size_per_image[i]);
        start_per_image.push_back(seq_len);
        seq_len_per_image.push_back(valid);
        seq_len += valid;
    }
    if (seq_len == 0) return {};

    // 1. Scale pixel values: 2 * (x - 0.5) into [seq_len, Padded_H]
    std::vector<uint16_t> patch_in(static_cast<size_t>(seq_len) * v.Padded_H, 0);
    for (unsigned int i = 0; i < p.num_images; ++i) {
        const bf16* raw = p.pixel_values[i].data();
        uint16_t* dst = patch_in.data() + static_cast<size_t>(start_per_image[i]) * v.Padded_H;
        const int valid = seq_len_per_image[i];
        #pragma omp parallel for if(valid >= 16) num_threads(nt) schedule(static)
        for (int l = 0; l < valid; ++l) {
            const uint16_t* src = u16p(raw) + static_cast<size_t>(l) * v.H;
            uint16_t* row = dst + static_cast<size_t>(l) * v.Padded_H;
            const __m512 two = _mm512_set1_ps(2.0f);
            const __m512 half = _mm512_set1_ps(0.5f);
            uint32_t d = 0;
            for (; d + 16 <= v.H; d += 16) {
                st_bf(row + d, _mm512_mul_ps(two, _mm512_sub_ps(ld_bf(src + d), half)));
            }
            for (; d < v.H; ++d) {
                row[d] = f2bf(2.0f * (bf2f(src[d]) - 0.5f));
            }
        }
    }

    // 2. Patch embedding + 2D learned position embeddings
    std::vector<uint16_t> patch_out(static_cast<size_t>(seq_len) * v.Padded_H);
    s.linear(patch_out.data(), static_cast<int>(v.Padded_H), v.patch_embd_w,
             static_cast<int>(v.Padded_H), static_cast<int>(v.Padded_H),
             patch_in.data(), static_cast<int>(v.Padded_H), seq_len, "eg2_vis_patch");
    prof.tick("patch");

    std::vector<uint16_t> hs(static_cast<size_t>(seq_len) * v.H, 0);
    const uint16_t* tbl_x = v.pos_table.data();
    const uint16_t* tbl_y = v.pos_table.data() + static_cast<size_t>(v.POS) * v.Padded_H;
    for (unsigned int im = 0; im < p.num_images; ++im) {
        const int first = start_per_image[im];
        const auto& grid = p.image_grid_pairs_per_image[im];
        const int valid = seq_len_per_image[im];
        #pragma omp parallel for if(valid >= 16) num_threads(nt) schedule(static)
        for (int t = 0; t < valid; ++t) {
            const uint16_t* px = tbl_x + static_cast<size_t>(grid[static_cast<size_t>(t) * 2]) * v.Padded_H;
            const uint16_t* py = tbl_y + static_cast<size_t>(grid[static_cast<size_t>(t) * 2 + 1]) * v.Padded_H;
            const uint16_t* pe = patch_out.data() + static_cast<size_t>(first + t) * v.Padded_H;
            uint16_t* dst = hs.data() + static_cast<size_t>(first + t) * v.H;
            uint32_t d = 0;
            for (; d + 16 <= v.H; d += 16) {
                const __m512 xy = ld_bf(px + d);
                const __m512 sum_xy = _mm512_add_ps(xy, ld_bf(py + d));
                st_bf(dst + d, _mm512_add_ps(sum_xy, ld_bf(pe + d)));
            }
            for (; d < v.H; ++d) {
                dst[d] = f2bf(bf2f(px[d]) + bf2f(py[d]) + bf2f(pe[d]));
            }
        }
    }

    // 3. 2D rotary embeddings
    std::vector<bf16> cos_emb, sin_emb;
    generate_gemma4_vision_rotary_pos_emb(
        p.image_grid_pairs_per_image, seq_len_per_image, start_per_image,
        seq_len, static_cast<int>(v.DH), s.tower_cfg.GEMMA4E_ROPE_THETA, 1.0f, cos_emb, sin_emb);
    const uint16_t* cs_ptr = u16p(cos_emb.data());
    const uint16_t* sn_ptr = u16p(sin_emb.data());
    prof.tick("pos_rope");

    // 4. Vision transformer layers
    std::vector<uint16_t> x_norm(static_cast<size_t>(seq_len) * v.H);
    std::vector<uint16_t> qkv(static_cast<size_t>(seq_len) * 3 * v.H);
    std::vector<uint16_t> q_buf(static_cast<size_t>(seq_len) * v.H);
    std::vector<uint16_t> k_buf(static_cast<size_t>(seq_len) * v.H);
    std::vector<uint16_t> v_buf(static_cast<size_t>(seq_len) * v.H);
    std::vector<uint16_t> attn_out(static_cast<size_t>(seq_len) * v.H);
    std::vector<uint16_t> o_out(static_cast<size_t>(seq_len) * v.H);
    std::vector<uint16_t> gate_buf(static_cast<size_t>(seq_len) * v.I);
    std::vector<uint16_t> up_buf(static_cast<size_t>(seq_len) * v.I);

    for (uint32_t li = 0; li < v.L; ++li) {
        const auto& ly = v.layers[li];
        #pragma omp parallel for if(seq_len >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < seq_len; ++r) {
            rms_bf(&x_norm[static_cast<size_t>(r) * v.H], &hs[static_cast<size_t>(r) * v.H], ly.norm1.data(), v.H);
        }
        s.linear(qkv.data(), static_cast<int>(3 * v.H), ly.w_qkv, static_cast<int>(3 * v.H), static_cast<int>(v.H),
                 x_norm.data(), static_cast<int>(v.H), seq_len, "eg2_vis_qkv");

        #pragma omp parallel for if(seq_len >= 8) num_threads(nt) schedule(static)
        for (int r = 0; r < seq_len; ++r) {
            const uint16_t* row = &qkv[static_cast<size_t>(r) * 3 * v.H];
            uint16_t* qr = &q_buf[static_cast<size_t>(r) * v.H];
            uint16_t* kr = &k_buf[static_cast<size_t>(r) * v.H];
            uint16_t* vr = &v_buf[static_cast<size_t>(r) * v.H];
            std::memcpy(qr, row, v.H * sizeof(uint16_t));
            std::memcpy(kr, row + v.H, v.H * sizeof(uint16_t));
            std::memcpy(vr, row + 2 * v.H, v.H * sizeof(uint16_t));
            const uint16_t* c = cs_ptr + static_cast<size_t>(r) * v.DH;
            const uint16_t* sn = sn_ptr + static_cast<size_t>(r) * v.DH;
            for (uint32_t h = 0; h < v.NHD; ++h) {
                vision_head64(qr + h * v.DH, ly.q_norm.data(), c, sn);
                vision_head64(kr + h * v.DH, ly.k_norm.data(), c, sn);
                vision_head64(vr + h * v.DH, nullptr, nullptr, nullptr);
            }
        }

        // Per-image bidirectional attention (scale = 1.0, matching eg2_vattn.hpp)
        for (unsigned int im = 0; im < p.num_images; ++im) {
            const size_t off = static_cast<size_t>(start_per_image[im]) * v.H;
            flm::q4nx::gqa_bidirectional_attention_host(
                attn_out.data() + off, q_buf.data() + off, k_buf.data() + off, v_buf.data() + off,
                seq_len_per_image[im], v.NHD, v.NHD, v.DH, /*scale=*/1.0f, /*window_radius=*/0);
        }

        s.linear(o_out.data(), static_cast<int>(v.H), ly.w_o, static_cast<int>(v.H), static_cast<int>(v.H),
                 attn_out.data(), static_cast<int>(v.H), seq_len, "eg2_vis_o");
        #pragma omp parallel for if(seq_len >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < seq_len; ++r) {
            uint16_t* orow = &o_out[static_cast<size_t>(r) * v.H];
            uint16_t* hrow = &hs[static_cast<size_t>(r) * v.H];
            rms_bf(orow, orow, ly.post_o_norm.data(), v.H);
            add_bf(hrow, orow, v.H);
            rms_bf(&x_norm[static_cast<size_t>(r) * v.H], hrow, ly.norm2.data(), v.H);
        }

        {
            auto shared_a = s.runner ? s.runner->share_input_a(x_norm.data(), seq_len, static_cast<int>(v.H), static_cast<int>(v.H))
                                     : flm::aie2::GemmEngine::SharedAGuard{};
            s.linear(gate_buf.data(), static_cast<int>(v.I), ly.w_gate, static_cast<int>(v.I), static_cast<int>(v.H),
                     x_norm.data(), static_cast<int>(v.H), seq_len, "eg2_vis_gate");
            s.linear(up_buf.data(), static_cast<int>(v.I), ly.w_up, static_cast<int>(v.I), static_cast<int>(v.H),
                     x_norm.data(), static_cast<int>(v.H), seq_len, "eg2_vis_up");
        }
        flm::q4nx::geglu_bf16(gate_buf.data(), gate_buf.data(), up_buf.data(),
                                   static_cast<size_t>(seq_len) * v.I);
        s.linear(o_out.data(), static_cast<int>(v.H), ly.w_down, static_cast<int>(v.H), static_cast<int>(v.I),
                 gate_buf.data(), static_cast<int>(v.I), seq_len, "eg2_vis_down");
        #pragma omp parallel for if(seq_len >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < seq_len; ++r) {
            uint16_t* orow = &o_out[static_cast<size_t>(r) * v.H];
            rms_bf(orow, orow, ly.post_ffn_norm.data(), v.H);
            add_bf(&hs[static_cast<size_t>(r) * v.H], orow, v.H);
        }
    }
    prof.tick("vis_layers");

    // 5. Spatial pooler -> no-weight RMSNorm -> embed_vision (Padded_H -> 512)
    size_t total_soft = 0;
    for (unsigned int n_soft : p.num_soft_tokens_per_image) total_soft += n_soft;
    std::vector<uint16_t> pooled(total_soft * v.Padded_H, 0);
    const float root_h = std::sqrt(static_cast<float>(v.H));
    size_t soft_off = 0;
    for (unsigned int im = 0; im < p.num_images; ++im) {
        const int cur_seq = seq_len_per_image[im];
        const int cur_soft = static_cast<int>(p.num_soft_tokens_per_image[im]);
        const int k = static_cast<int>(std::sqrt(static_cast<double>(cur_seq) / static_cast<double>(cur_soft)));
        const int k2 = k * k;
        int cur_max_x = -1;
        for (int j = 0; j < cur_seq; ++j) {
            cur_max_x = std::max(cur_max_x, p.image_grid_pairs_per_image[im][static_cast<size_t>(j) * 2]);
        }
        const int max_x = cur_max_x + 1;
        const float scale = 1.0f / static_cast<float>(k2);
        std::vector<float> accum(static_cast<size_t>(cur_soft) * v.H, 0.0f);
        const uint16_t* hbase = hs.data() + static_cast<size_t>(start_per_image[im]) * v.H;
        for (int l = 0; l < cur_seq; ++l) {
            const int gx = p.image_grid_pairs_per_image[im][static_cast<size_t>(l) * 2] / k;
            const int gy = p.image_grid_pairs_per_image[im][static_cast<size_t>(l) * 2 + 1] / k;
            const int tk_idx = gx + (max_x / k) * gy;
            const uint16_t* src = hbase + static_cast<size_t>(l) * v.H;
            float* dst = accum.data() + static_cast<size_t>(tk_idx) * v.H;
            for (uint32_t d = 0; d < v.H; ++d) dst[d] += bf2f(src[d]) * scale;
        }
        for (int t_idx = 0; t_idx < cur_soft; ++t_idx) {
            uint16_t* dst = pooled.data() + (soft_off + static_cast<size_t>(t_idx)) * v.Padded_H;
            for (uint32_t d = 0; d < v.H; ++d) {
                dst[d] = f2bf(accum[static_cast<size_t>(t_idx) * v.H + d] * root_h);
            }
            // No-weight RMSNorm (matching simd_rms_norm)
            const __m512 r = _mm512_set1_ps(rms_scale(dst, v.H));
            for (uint32_t d = 0; d < v.H; d += 16) st_hu(dst + d, _mm512_mul_ps(ld_bf(dst + d), r));
        }
        soft_off += static_cast<size_t>(cur_soft);
    }

    std::vector<uint16_t> lang_bf(total_soft * v.Out_H);
    s.linear(lang_bf.data(), static_cast<int>(v.Out_H), v.proj_w,
             static_cast<int>(v.Out_H), static_cast<int>(v.Padded_H),
             pooled.data(), static_cast<int>(v.Padded_H), static_cast<int>(total_soft), "eg2_vis_proj");
    prof.tick("pool_proj");
    prof.print(static_cast<int>(p.num_images), seq_len);
    if (s.runner) s.runner->end_prefill(seq_len, "embedding_gemma2_vision");

    std::vector<float> out(total_soft * v.Out_H);
    for (size_t i = 0; i < out.size(); ++i) out[i] = bf2f(lang_bf[i]);
    return out;
}

std::vector<float> Aie2Engine::encode_audios(const eg2_audio_payload_t& p) {
    using namespace eg2_host;
    using namespace eg2_tower;
    auto& s = *st_;
    if (!s.audio.loaded) {
        throw std::runtime_error("embedding_gemma2(aie2): the package has no audio tower");
    }
    if (p.num_audios == 0) return {};
    if (p.mel_spectrograms.size() != p.num_audios || p.mel_spectrogram_frames_per_audio.size() != p.num_audios ||
        p.mel_spectrogram_bins_per_audio.size() != p.num_audios || p.num_soft_tokens_per_audio.size() != p.num_audios) {
        throw std::runtime_error("embedding_gemma2(aie2): audio payload sizes mismatch");
    }

    const auto& a = s.audio;
    const int nt = host_threads();
    pin_threads pin(nt);
    stage_timer prof;
    prof.start();
    if (s.runner) s.runner->begin_prefill();

    auto calc_conv2d_out = [](int h_in, int padding, int k, int stride) {
        return (h_in + 2 * padding - k) / stride + 1;
    };
    const int NA = static_cast<int>(p.num_audios);
    std::vector<int> seq_len_per_audio(static_cast<size_t>(NA));
    std::vector<int> start_per_audio(static_cast<size_t>(NA));
    int n = 0;
    for (int i = 0; i < NA; ++i) {
        const int f0 = calc_conv2d_out(p.mel_spectrogram_frames_per_audio[static_cast<size_t>(i)],
                                       s.tower_cfg.Gemma4e_Audio_conv2d_Padding,
                                       s.tower_cfg.Gemma4E_Audio_conv2d_kernel_size,
                                       s.tower_cfg.Gemma4E_Audio_conv2d_Stride);
        seq_len_per_audio[static_cast<size_t>(i)] = calc_conv2d_out(
            f0, s.tower_cfg.Gemma4e_Audio_conv2d_Padding,
            s.tower_cfg.Gemma4E_Audio_conv2d_kernel_size,
            s.tower_cfg.Gemma4E_Audio_conv2d_Stride);
        start_per_audio[static_cast<size_t>(i)] = n;
        n += seq_len_per_audio[static_cast<size_t>(i)];
    }
    if (n == 0) return {};

    // 1. Subsample Conv2d -> projection into residual stream
    std::vector<bf16> ss_in(static_cast<size_t>(n) * a.H, bf16(0));
    s.subsample_audio(p, start_per_audio, ss_in.data(), nt);
    prof.tick("ss_conv");

    std::vector<uint16_t> hs(static_cast<size_t>(n) * a.H);
    s.linear(hs.data(), static_cast<int>(a.H), a.w_ss, static_cast<int>(a.H), static_cast<int>(a.H),
             u16p(ss_in.data()), static_cast<int>(a.H), n, "eg2_aud_ss");

    // 2. Build blocked sliding-window attention masks
    std::vector<std::vector<int>> swa_mask(static_cast<size_t>(NA));
    std::vector<std::vector<int>> blk_mask(static_cast<size_t>(NA));
    std::vector<int> num_blocks(static_cast<size_t>(NA));
    std::vector<int> ctx_size(static_cast<size_t>(NA));
    for (int i = 0; i < NA; ++i) {
        create_sliding_window_attention_mask(
            seq_len_per_audio[static_cast<size_t>(i)],
            s.tower_cfg.Gemma4E_Audio_attention_context_left - 1,
            s.tower_cfg.Gemma4E_Audio_attention_context_right,
            swa_mask[static_cast<size_t>(i)]);
        convert_mask_to_blocked(
            swa_mask[static_cast<size_t>(i)],
            s.tower_cfg.Gemma4E_Audio_attention_chunk_size,
            s.tower_cfg.Gemma4E_Audio_attention_context_left,
            s.tower_cfg.Gemma4E_Audio_attention_context_right,
            blk_mask[static_cast<size_t>(i)],
            num_blocks[static_cast<size_t>(i)],
            ctx_size[static_cast<size_t>(i)]);
    }
    std::vector<int> audio_of(static_cast<size_t>(n));
    for (int i = 0; i < NA; ++i) {
        std::fill_n(audio_of.begin() + start_per_audio[static_cast<size_t>(i)],
                    seq_len_per_audio[static_cast<size_t>(i)], i);
    }

    // Reusable scratch
    std::vector<uint16_t> x_buf(static_cast<size_t>(n) * a.H);
    std::vector<uint16_t> hid_buf(static_cast<size_t>(n) * a.I);
    std::vector<uint16_t> y_h(static_cast<size_t>(n) * a.H);
    std::vector<uint16_t> qkv_buf(static_cast<size_t>(n) * 3 * a.H);
    std::vector<uint16_t> pw1_buf(static_cast<size_t>(n) * 2 * a.H);
    std::vector<bf16> qb(static_cast<size_t>(n) * a.H);
    std::vector<bf16> kb(static_cast<size_t>(n) * a.H);
    std::vector<bf16> vb(static_cast<size_t>(n) * a.H);
    std::vector<bf16> ob(static_cast<size_t>(n) * a.H);
    std::vector<bf16> conv_in(static_cast<size_t>(n + NA * a.PAD) * a.H, bf16(0));
    std::vector<bf16> conv_out(static_cast<size_t>(n) * a.H);

    const float k_scale_bf = static_cast<float>(bf16(a.k_scale));

    auto run_ffn = [&](const AudioLayer& ly, int f) {
        const auto& cu = ly.c_up[f];
        const auto& cd = ly.c_down[f];
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            rms_clip(&x_buf[static_cast<size_t>(r) * a.H], &hs[static_cast<size_t>(r) * a.H],
                     ly.ffn_norm[f].data(), a.H, cu.in_lo, cu.in_hi);
        }
        s.linear(hid_buf.data(), static_cast<int>(a.I), ly.up[f], static_cast<int>(a.I), static_cast<int>(a.H),
                 x_buf.data(), static_cast<int>(a.H), n, "eg2_aud_ffn_up");
        // act 7: clip(up_out) -> SiLU -> clip(down_in)
        const __m512 ulo = _mm512_set1_ps(cu.out_lo), uhi = _mm512_set1_ps(cu.out_hi);
        const __m512 dlo = _mm512_set1_ps(cd.in_lo), dhi = _mm512_set1_ps(cd.in_hi);
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            uint16_t* row = &hid_buf[static_cast<size_t>(r) * a.I];
            for (uint32_t i = 0; i < a.I; i += 16) {
                const __m512 v = _mm512_min_ps(_mm512_max_ps(ld_bf(row + i), ulo), uhi);
                const __m512 act = silu_avx512(v);
                st_hu(row + i, _mm512_min_ps(_mm512_max_ps(act, dlo), dhi));
            }
        }
        s.linear(y_h.data(), static_cast<int>(a.H), ly.down[f], static_cast<int>(a.H), static_cast<int>(a.I),
                 hid_buf.data(), static_cast<int>(a.I), n, "eg2_aud_ffn_down");
        const uint16_t* wp = ly.ffn_post_norm[f].data();
        const uint16_t* w2 = f ? ly.norm2.data() : nullptr;
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            uint16_t* tr = &y_h[static_cast<size_t>(r) * a.H];
            uint16_t* hr = &hs[static_cast<size_t>(r) * a.H];
            clip_bf(tr, a.H, cd.out_lo, cd.out_hi);
            rms_bf(tr, tr, wp, a.H);
            add_bf(hr, tr, a.H);
            if (w2) rms_bf(hr, hr, w2, a.H);
        }
    };

    // 3. 12 Conformer layers
    for (int li = 0; li < a.NL; ++li) {
        const auto& ly = a.layers[static_cast<size_t>(li)];

        // Half-step FFN 0
        run_ffn(ly, 0);

        // Attention
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            rms_clip(&x_buf[static_cast<size_t>(r) * a.H], &hs[static_cast<size_t>(r) * a.H],
                     ly.attn_pre_norm.data(), a.H, ly.c_q.in_lo, ly.c_q.in_hi);
        }
        s.linear(qkv_buf.data(), static_cast<int>(3 * a.H), ly.qkv, static_cast<int>(3 * a.H), static_cast<int>(a.H),
                 x_buf.data(), static_cast<int>(a.H), n, "eg2_aud_qkv");
        {
            const uint16_t* pds = ly.per_dim_scale.data();
            const __m512 qlo = _mm512_set1_ps(ly.c_q.out_lo), qhi = _mm512_set1_ps(ly.c_q.out_hi);
            const __m512 klo = _mm512_set1_ps(ly.c_k.out_lo), khi = _mm512_set1_ps(ly.c_k.out_hi);
            const __m512 ks = _mm512_set1_ps(k_scale_bf);
            uint16_t* q_u = u16p(qb.data());
            uint16_t* k_u = u16p(kb.data());
            uint16_t* v_u = u16p(vb.data());
            #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
            for (int r = 0; r < n; ++r) {
                const uint16_t* row = &qkv_buf[static_cast<size_t>(r) * 3 * a.H];
                uint16_t* qr = q_u + static_cast<size_t>(r) * a.H;
                uint16_t* kr = k_u + static_cast<size_t>(r) * a.H;
                uint16_t* vr = v_u + static_cast<size_t>(r) * a.H;
                for (uint32_t i = 0; i < a.H; i += 16) {
                    st_hu(qr + i, _mm512_mul_ps(_mm512_min_ps(_mm512_max_ps(ld_bf(row + i), qlo), qhi),
                                                ld_bf(pds + (i % static_cast<uint32_t>(a.DH)))));
                    st_hu(kr + i, _mm512_mul_ps(_mm512_min_ps(_mm512_max_ps(ld_bf(row + a.H + i), klo), khi), ks));
                }
                std::memcpy(vr, row + 2 * a.H, a.H * sizeof(uint16_t));
                clip_bf(vr, a.H, ly.c_v.out_lo, ly.c_v.out_hi);
            }
        }
        audio_attention(qb.data(), kb.data(), vb.data(), ly.rel_keys.data(),
                        blk_mask, num_blocks, seq_len_per_audio, start_per_audio,
                        ob.data(), s.tower_cfg.Gemma4E_Audio_attention_chunk_size,
                        s.tower_cfg.Gemma4E_Audio_attention_context_left,
                        s.tower_cfg.Gemma4E_Audio_attention_context_right,
                        s.tower_cfg.Gemma4E_Audio_num_attention_heads,
                        a.DH, static_cast<int>(a.H), a.num_positions,
                        s.tower_cfg.Gemma4E_Audio_attention_softcap, -1e9f, nt, 0, n);
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            uint16_t* dst = &x_buf[static_cast<size_t>(r) * a.H];
            std::memcpy(dst, u16p(ob.data()) + static_cast<size_t>(r) * a.H, a.H * sizeof(uint16_t));
            clip_bf(dst, a.H, ly.c_o.in_lo, ly.c_o.in_hi);
        }
        s.linear(y_h.data(), static_cast<int>(a.H), ly.o, static_cast<int>(a.H), static_cast<int>(a.H),
                 x_buf.data(), static_cast<int>(a.H), n, "eg2_aud_o");
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            uint16_t* tr = &y_h[static_cast<size_t>(r) * a.H];
            uint16_t* hr = &hs[static_cast<size_t>(r) * a.H];
            clip_bf(tr, a.H, ly.c_o.out_lo, ly.c_o.out_hi);
            rms_bf(tr, tr, ly.attn_post_norm.data(), a.H);
            add_bf(hr, tr, a.H);
            rms_clip(&x_buf[static_cast<size_t>(r) * a.H], hr, ly.conv_norm.data(), a.H,
                     ly.c_pw1.in_lo, ly.c_pw1.in_hi);
        }

        // Conformer depthwise Conv module
        s.linear(pw1_buf.data(), static_cast<int>(2 * a.H), ly.pw1, static_cast<int>(2 * a.H), static_cast<int>(a.H),
                 x_buf.data(), static_cast<int>(a.H), n, "eg2_aud_pw1");
        for (int i = 0; i < NA; ++i) {
            std::memset(conv_in.data() + static_cast<size_t>(i * a.PAD + start_per_audio[static_cast<size_t>(i)]) * a.H,
                        0, static_cast<size_t>(a.PAD) * a.H * sizeof(bf16));
        }
        {
            const __m512 lo = _mm512_set1_ps(ly.c_pw1.out_lo), hi = _mm512_set1_ps(ly.c_pw1.out_hi);
            uint16_t* ci = u16p(conv_in.data());
            #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
            for (int r = 0; r < n; ++r) {
                const uint16_t* ra = &pw1_buf[static_cast<size_t>(r) * 2 * a.H];
                const uint16_t* rb = ra + a.H;
                uint16_t* dst = ci + static_cast<size_t>((audio_of[static_cast<size_t>(r)] + 1) * a.PAD + r) * a.H;
                for (uint32_t i = 0; i < a.H; i += 16) {
                    const __m512 va = _mm512_min_ps(_mm512_max_ps(ld_bf(ra + i), lo), hi);
                    const __m512 vb = _mm512_min_ps(_mm512_max_ps(ld_bf(rb + i), lo), hi);
                    st_hu(dst + i, _mm512_mul_ps(va, sigmoid_avx512(vb)));
                }
            }
        }
        for (int i = 0; i < NA; ++i) {
            const int st_r = start_per_audio[static_cast<size_t>(i)];
            const int len_r = seq_len_per_audio[static_cast<size_t>(i)];
            if (len_r <= 0) continue;
            conv1d_depthwise(s.tower_cfg.Gemma4E_Audio_conv1d_kernel_size, 1,
                             conv_in.data() + static_cast<size_t>(i * a.PAD + st_r) * a.H,
                             ly.conv_dw.data(),
                             conv_out.data() + static_cast<size_t>(st_r) * a.H,
                             len_r, static_cast<int>(a.H), 0);
        }
        {
            const __m512 plo = _mm512_set1_ps(ly.c_pw2.in_lo), phi = _mm512_set1_ps(ly.c_pw2.in_hi);
            const uint16_t* co = u16p(conv_out.data());
            #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
            for (int r = 0; r < n; ++r) {
                uint16_t* tr = &x_buf[static_cast<size_t>(r) * a.H];
                rms_bf(tr, co + static_cast<size_t>(r) * a.H, ly.norm_conv.data(), a.H);
                for (uint32_t i = 0; i < a.H; i += 16) {
                    st_hu(tr + i, _mm512_min_ps(_mm512_max_ps(silu_avx512(ld_bf(tr + i)), plo), phi));
                }
            }
        }
        s.linear(y_h.data(), static_cast<int>(a.H), ly.pw2, static_cast<int>(a.H), static_cast<int>(a.H),
                 x_buf.data(), static_cast<int>(a.H), n, "eg2_aud_pw2");
        #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
        for (int r = 0; r < n; ++r) {
            uint16_t* tr = &y_h[static_cast<size_t>(r) * a.H];
            clip_bf(tr, a.H, ly.c_pw2.out_lo, ly.c_pw2.out_hi);
            add_bf(&hs[static_cast<size_t>(r) * a.H], tr, a.H);
        }

        // Half-step FFN 1 + final layer norm2
        run_ffn(ly, 1);
    }
    prof.tick("aud_layers");

    // 4. pre_encode (+ bias) -> no-weight RMSNorm -> embed_audio (OUT_DIM -> LANG_DIM)
    std::vector<uint16_t> pre_out(static_cast<size_t>(n) * a.OUT_DIM);
    s.linear(pre_out.data(), static_cast<int>(a.OUT_DIM), a.w_pre,
             static_cast<int>(a.OUT_DIM), static_cast<int>(a.H),
             hs.data(), static_cast<int>(a.H), n, "eg2_aud_pre");
    flm::q4nx::add_bias_rows_bf16(pre_out.data(), static_cast<int>(a.OUT_DIM), a.pre_bias.data(), n, static_cast<int>(a.OUT_DIM));
    #pragma omp parallel for if(n >= 16) num_threads(nt) schedule(static)
    for (int r = 0; r < n; ++r) {
        uint16_t* yr = &pre_out[static_cast<size_t>(r) * a.OUT_DIM];
        const __m512 sc = _mm512_set1_ps(rms_scale(yr, a.OUT_DIM));
        for (uint32_t i = 0; i < a.OUT_DIM; i += 16) st_hu(yr + i, _mm512_mul_ps(ld_bf(yr + i), sc));
    }

    std::vector<uint16_t> lang_bf(static_cast<size_t>(n) * a.LANG_DIM);
    s.linear(lang_bf.data(), static_cast<int>(a.LANG_DIM), a.w_lang,
             static_cast<int>(a.LANG_DIM), static_cast<int>(a.OUT_DIM),
             pre_out.data(), static_cast<int>(a.OUT_DIM), n, "eg2_aud_lang");
    prof.tick("aud_proj");
    prof.print(NA, n);
    if (s.runner) s.runner->end_prefill(n, "embedding_gemma2_audio");

    size_t total_rows = 0;
    for (unsigned int ns : p.num_soft_tokens_per_audio) total_rows += ns;
    std::vector<float> out(total_rows * a.LANG_DIM, 0.0f);
    float* o = out.data();
    for (int i = 0; i < NA; ++i) {
        const int have = seq_len_per_audio[static_cast<size_t>(i)];
        const int want = static_cast<int>(p.num_soft_tokens_per_audio[static_cast<size_t>(i)]);
        const int take = std::min(have, want);
        const size_t src_off = static_cast<size_t>(start_per_audio[static_cast<size_t>(i)]) * a.LANG_DIM;
        for (size_t k = 0; k < static_cast<size_t>(take) * a.LANG_DIM; ++k) {
            o[k] = bf2f(lang_bf[src_off + k]);
        }
        o += static_cast<size_t>(want) * a.LANG_DIM;
    }
    return out;
}

} // namespace eg2_aie2
