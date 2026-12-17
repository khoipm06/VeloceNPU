// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + 4-column Q4NX hybrid decode & speculative verify adapter for gemma4e_dflash.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if !defined(FLM_GEMMA4E_DFLASH_AIE2_HELPERS_ONLY)
#include <memory>
#include <string>

class npu_xclbin_manager;
#endif

namespace flm::gemma4e_dflash_aie2 {

enum class BlockedAct : int {
    None = 0,
    GeluTanh = 1,
    Silu = 2,
};

inline float scalar_bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t scalar_f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

/// \brief Map logical KV position `pos` to physical KV row index for either
///        global attention (`sliding_window <= 0`), linear SWA window buffers (`swa_base >= 0`),
///        or ring SWA buffers (`swa_base < 0`).
inline size_t swa_kv_row_index(int pos, int sliding_window, int swa_base) {
    if (sliding_window <= 0) {
        return static_cast<size_t>(std::max(0, pos));
    }
    if (swa_base >= 0) {
        return static_cast<size_t>(std::max(0, pos - swa_base));
    }
    return static_cast<size_t>(std::max(0, pos) % sliding_window);
}

/// \brief Unpack a [n_valid, k_valid] submatrix from Gemma4e vision_mm blocked BF16 weights
///        laid out as [N/tile_n, K/tile_k, tile_n, tile_k] into [n_valid, dst_stride] row-major BF16.
inline void unpack_blocked_bf16_tile(const uint16_t* blocked_w,
                                     int K_pad,
                                     int tile_k,
                                     int tile_n,
                                     uint16_t* dst,
                                     int dst_stride,
                                     int n0,
                                     int k0,
                                     int n_valid,
                                     int k_valid) {
    if (!blocked_w || !dst || K_pad <= 0 || tile_k <= 0 || tile_n <= 0 || n_valid <= 0 || k_valid <= 0) {
        return;
    }
    const int k_blocks = K_pad / tile_k;
    const size_t tile_elems = static_cast<size_t>(tile_n) * static_cast<size_t>(tile_k);
    for (int r = 0; r < n_valid; ++r) {
        const int n = n0 + r;
        const int nb = n / tile_n;
        const int rn = n % tile_n;
        uint16_t* dst_row = dst + static_cast<size_t>(r) * dst_stride;
        int c = 0;
        while (c < k_valid) {
            const int k = k0 + c;
            const int kb = k / tile_k;
            const int ck = k % tile_k;
            const int run = std::min(k_valid - c, tile_k - ck);
            const uint16_t* src = blocked_w +
                                  (static_cast<size_t>(nb) * k_blocks + static_cast<size_t>(kb)) * tile_elems +
                                  static_cast<size_t>(rn) * tile_k + ck;
            for (int i = 0; i < run; ++i) {
                dst_row[c + i] = src[i];
            }
            c += run;
        }
    }
}

/// \brief Unpack Gemma4e 2D vision position_embedding_table [2][H/tile_n, POS/tile_k, tile_n, tile_k]
///        directly into row-major [2][POS][H] table (transposing each [H, POS] axis to [POS, H]).
inline void unpack_position_table_2d(const uint16_t* blocked_2x,
                                     int pos_size,
                                     int hidden_pad,
                                     int tile_k,
                                     int tile_n,
                                     uint16_t* out_2x_pos_h) {
    if (!blocked_2x || !out_2x_pos_h || pos_size <= 0 || hidden_pad <= 0 || tile_k <= 0 || tile_n <= 0) {
        return;
    }
    const int k_blocks = pos_size / tile_k;
    const size_t tile_elems = static_cast<size_t>(tile_n) * static_cast<size_t>(tile_k);
    const size_t axis_elems = static_cast<size_t>(pos_size) * static_cast<size_t>(hidden_pad);
    for (int axis = 0; axis < 2; ++axis) {
        const uint16_t* src_axis = blocked_2x + static_cast<size_t>(axis) * axis_elems;
        uint16_t* dst_axis = out_2x_pos_h + static_cast<size_t>(axis) * axis_elems;
        for (int h = 0; h < hidden_pad; ++h) {
            const int nb = h / tile_n;
            const int rn = h % tile_n;
            for (int kb = 0; kb < k_blocks; ++kb) {
                const uint16_t* src = src_axis +
                                      (static_cast<size_t>(nb) * k_blocks + static_cast<size_t>(kb)) * tile_elems +
                                      static_cast<size_t>(rn) * tile_k;
                const int p0 = kb * tile_k;
                for (int ck = 0; ck < tile_k; ++ck) {
                    dst_axis[static_cast<size_t>(p0 + ck) * hidden_pad + h] = src[ck];
                }
            }
        }
    }
}

/// \brief Apply optional vision_mm output activation (None / GeluTanh / Silu) and output clamp.
inline float apply_blocked_postop(float v, BlockedAct act, bool clamp_en, float clamp_min, float clamp_max) {
    if (act == BlockedAct::GeluTanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kGeluCoeff = 0.044715f;
        const float z = kSqrt2OverPi * (v + kGeluCoeff * v * v * v);
        v = 0.5f * v * (1.0f + std::tanh(z));
    } else if (act == BlockedAct::Silu) {
        v = v / (1.0f + std::exp(-v));
    }
    if (clamp_en) {
        if (v < clamp_min) v = clamp_min;
        if (v > clamp_max) v = clamp_max;
    }
    return v;
}

/// \brief Gemma4 final logit softcapping: cap * tanh(v / cap) when cap > 0.
inline float apply_logit_softcap(float v, float cap) {
    if (cap > 0.0f) {
        return cap * std::tanh(v / cap);
    }
    return v;
}

/// \brief Pure-scalar Gemma4-E4B MTP `base_head_norm`: RMSNorm(residual_hidden, eps=1e-6) * final_norm.
inline void mtp_base_head_norm_scalar(const uint16_t* residual_hidden,
                                      const uint16_t* final_norm,
                                      uint16_t* out,
                                      uint32_t dim) {
    if (!residual_hidden || !final_norm || !out || dim == 0) {
        return;
    }
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(scalar_bf16_to_f32(residual_hidden[i]));
        sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + 1e-6));
    for (uint32_t i = 0; i < dim; ++i) {
        const float v = scalar_bf16_to_f32(residual_hidden[i]) * inv_rms * scalar_bf16_to_f32(final_norm[i]);
        out[i] = scalar_f32_to_bf16(v);
    }
}

/// \brief Pure-scalar Gemma4-E4B MTP half-split RoPE over `length / head_dim` heads.
///        `cos_sin` holds `cos[0..half-1]` followed by `sin[0..half-1]`.
inline void mtp_apply_rope_scalar(const uint16_t* q_in,
                                  const uint16_t* cos_sin,
                                  uint16_t* q_out,
                                  uint32_t length,
                                  uint32_t head_dim) {
    if (!q_in || !cos_sin || !q_out || head_dim < 2 || (head_dim & 1U) != 0 || (length % head_dim) != 0) {
        return;
    }
    const uint32_t half = head_dim / 2;
    for (uint32_t start = 0; start < length; start += head_dim) {
        for (uint32_t i = 0; i < half; ++i) {
            const float x0 = scalar_bf16_to_f32(q_in[start + i]);
            const float x1 = scalar_bf16_to_f32(q_in[start + half + i]);
            const float c = scalar_bf16_to_f32(cos_sin[i]);
            const float s = scalar_bf16_to_f32(cos_sin[half + i]);
            q_out[start + i] = scalar_f32_to_bf16(x0 * c - x1 * s);
            q_out[start + half + i] = scalar_f32_to_bf16(x0 * s + x1 * c);
        }
    }
}

/// \brief Pure-scalar Gemma4-E4B MTP `gelu_mul`: gelu_tanh(gate[i]) * up[i].
inline void mtp_gelu_mul_scalar(const uint16_t* gate, const uint16_t* up, uint16_t* out, uint32_t length) {
    if (!gate || !up || !out || length == 0) {
        return;
    }
    for (uint32_t i = 0; i < length; ++i) {
        const float g = apply_blocked_postop(
            scalar_bf16_to_f32(gate[i]), BlockedAct::GeluTanh, false, 0.0f, 0.0f);
        const float u = scalar_bf16_to_f32(up[i]);
        out[i] = scalar_f32_to_bf16(g * u);
    }
}

/// \brief Pure-scalar Gemma4-E4B MTP 4-head GQA 2:1 attention (scale = 1.0) over a `shared_kv_view` buffer.
inline void mtp_attention_scalar(const uint16_t* query,
                                 const uint16_t* kv_storage,
                                 uint64_t v_offset_elems,
                                 uint32_t capacity,
                                 uint32_t valid_length,
                                 uint32_t head_dim,
                                 uint32_t first_slot,
                                 uint16_t* out) {
    if (!query || !out || head_dim == 0) {
        return;
    }
    if (!kv_storage || capacity == 0 || valid_length == 0) {
        for (uint32_t i = 0; i < 4 * head_dim; ++i) {
            out[i] = 0;
        }
        return;
    }
    const uint32_t max_len = valid_length;
    std::vector<float> scores(static_cast<size_t>(max_len));
    std::vector<float> acc(static_cast<size_t>(head_dim));
    for (uint32_t head = 0; head < 4; ++head) {
        const uint32_t kvhead = head / 2;
        const uint16_t* qh = query + static_cast<size_t>(head) * head_dim;
        float max_s = -3.4e38f;
        for (uint32_t tok = 0; tok < max_len; ++tok) {
            const uint32_t kv_slot = (first_slot + tok) % capacity;
            const uint16_t* kh = kv_storage + (static_cast<size_t>(kv_slot) * 2 + kvhead) * head_dim;
            float s = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) {
                s += scalar_bf16_to_f32(qh[d]) * scalar_bf16_to_f32(kh[d]);
            }
            scores[static_cast<size_t>(tok)] = s;
            if (tok == 0 || s > max_s) {
                max_s = s;
            }
        }
        float sum_e = 0.0f;
        for (uint32_t tok = 0; tok < max_len; ++tok) {
            const float e = std::exp(scores[static_cast<size_t>(tok)] - max_s);
            scores[static_cast<size_t>(tok)] = e;
            sum_e += e;
        }
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (uint32_t tok = 0; tok < max_len; ++tok) {
            const float w = scores[static_cast<size_t>(tok)] * inv_sum;
            if (w == 0.0f) continue;
            const uint32_t kv_slot = (first_slot + tok) % capacity;
            const uint16_t* vh = kv_storage + v_offset_elems + (static_cast<size_t>(kv_slot) * 2 + kvhead) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                acc[static_cast<size_t>(d)] += w * scalar_bf16_to_f32(vh[d]);
            }
        }
        uint16_t* oh = out + static_cast<size_t>(head) * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) {
            oh[d] = scalar_f32_to_bf16(acc[static_cast<size_t>(d)]);
        }
    }
}

#if !defined(FLM_GEMMA4E_DFLASH_AIE2_HELPERS_ONLY)

/// \brief Shared AIE2 16-core BF16 GEMM + 4-column Q4NX hybrid decode bridge for gemma4e_dflash.
class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    /// \brief Allocate a persistent host_only XRT weight BO for layer `layer_idx` so L=1 decode
    ///        streams native vblocks=2 Q4NX weights directly into the 4-col 14-core AIE2 Q4MatvecEngine.
    uint8_t* alloc_layer_weight_bo(int layer_idx, size_t bytes);

    /// \brief Sync a layer's persistent weight BO to the AIE2 NPU after weights are loaded.
    void sync_layer_weight_bo(int layer_idx);

    /// \brief Open a shared-input-A reuse scope for consecutive prefill GEMMs (e.g. Q/K/V) on `x_bf16`.
    [[nodiscard]] std::shared_ptr<void> share_input_a(const void* x_bf16, int M, int K, int ldx);

    /// \brief y[M, N] = x[M, K] * W_q41[N, K]^T via shared Aie2LinearRunner.
    void q41_linear(void* y_bf16,
                    int ldy,
                    const uint8_t* w_base,
                    int rows_n,
                    int cols_k,
                    int vblocks,
                    int slice_rb,
                    size_t slice_stride,
                    const void* x_bf16,
                    int ldx,
                    int M);

    /// \brief Layer-BO-backed Q4_1 projection routing L=1 through persistent-BO Q4MatvecEngine.
    void q41_linear_layer(int layer_idx,
                          void* y_bf16,
                          int ldy,
                          const uint8_t* w_layer_base,
                          uint64_t w_off,
                          int rows_n,
                          int cols_k,
                          int vblocks,
                          int slice_rb,
                          size_t slice_stride,
                          const void* x_bf16,
                          int ldx,
                          int M);

    /// \brief Layer-BO-backed interleaved GeGLU MLP projection (`out = bf16(gelu_tanh(gate) * up)`):
    ///        routes L=1 through persistent-BO Q4MatvecEngine (`linear_geglu_bo`) and L>1 through
    ///        16-core AIE2 GemmEngine with shared input A.
    void q41_geglu_layer(int layer_idx,
                         void* out_bf16,
                         void* up_scratch_bf16,
                         const uint8_t* w_layer_base,
                         uint64_t upgate_off,
                         int slice_rows,
                         size_t slice_bytes,
                         int rows_i,
                         int cols_d,
                         const void* x_bf16,
                         int M);

    /// \brief y[M, N] = postop(x[M, K] * W_blocked[N, K]^T + optional_bias) for PLI, Vision, Audio.
    void blocked_bf16_mm(void* y_bf16,
                         int ldy,
                         const void* x_bf16,
                         int ldx,
                         const void* w_bf16,
                         int M,
                         int K,
                         int N,
                         int tile_k,
                         int tile_n,
                         bool has_bias,
                         BlockedAct act,
                         bool clamp_en,
                         float clamp_min,
                         float clamp_max);

    /// \brief Bidirectional multi-head attention for Gemma4e Vision encoder (scale = 1.0).
    void vision_mha(void* out_bf16,
                    const void* q_bf16,
                    const void* k_bf16,
                    const void* v_bf16,
                    const std::vector<int>& seq_len_per_image,
                    const std::vector<int>& start_idx_per_image,
                    int padded_hidden,
                    int num_heads,
                    int head_dim);

    /// \brief Causal / sliding-window GQA attention for Gemma4e LLM backbone (scale = 1.0).
    ///        Pass `swa_base >= 0` for linear SWA window buffers (gemma4e_dflash), or `< 0` for ring SWA.
    void llm_attention(void* out_bf16,
                       int ldo,
                       const void* q_bf16,
                       int ldq,
                       const void* k_cache,
                       const void* v_cache,
                       int L_q,
                       int q_pos_begin,
                       int num_heads,
                       int num_kv_heads,
                       int DH,
                       int DK,
                       int DV,
                       int sliding_window,
                       int swa_base = -1);

    /// \brief Single-row Final RMSNorm (eps=1e-6, weight at x_and_norm + D) -> Q4_1 lm_head (vblocks=4) -> softcap.
    void lm_head_q41(void* logits_bf16,
                     const void* x_and_norm_bf16,
                     const uint8_t* w_q41,
                     int D,
                     int vocab_size,
                     int vocab_size_padded,
                     float softcap);

    /// \brief Batched Final RMSNorm (eps=1e-6) -> Q4_1 lm_head (vblocks=4) -> optional softcap across M rows.
    void lm_head_q41_batch(void* logits_bf16,
                           int ldy,
                           const void* x_rows_bf16,
                           const void* norm_w_bf16,
                           const uint8_t* w_q41,
                           int M,
                           int D,
                           int vocab_size,
                           int vocab_size_padded,
                           float softcap);

    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // !FLM_GEMMA4E_DFLASH_AIE2_HELPERS_ONLY

}  // namespace flm::gemma4e_dflash_aie2

#if !defined(FLM_GEMMA4E_DFLASH_AIE2_HELPERS_ONLY)
extern "C" void gemma4e_dflash_flush_profile();
#endif
