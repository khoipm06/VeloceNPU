// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + 4-column Q4NX hybrid decode adapter for gemma4e_npu.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if !defined(FLM_GEMMA4E_AIE2_HELPERS_ONLY)
#include <memory>
#include <string>
#include <vector>

class npu_xclbin_manager;
#endif

namespace flm::gemma4e_aie2 {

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

#if !defined(FLM_GEMMA4E_AIE2_HELPERS_ONLY)

/// \brief Shared AIE2 16-core BF16 GEMM + 4-column Q4NX hybrid decode bridge for gemma4e_npu.
///        One Aie2LinearRunner owns both the 16-core GemmEngine (shared across LLM prefill, PLI,
///        Vision encoder, and Audio Conformer encoder) and the 4-column Q4MatvecEngine for L=1 decode.
class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    /// \brief Allocate a persistent host_only XRT weight BO for layer `layer_idx` so L=1 decode
    ///        streams native vblocks=2 Q4NX weights directly into the 4-col 14-core AIE2 Q4MatvecEngine.
    /// \return Mapped host pointer of at least `bytes`, or nullptr when Q4MV decode is inactive.
    uint8_t* alloc_layer_weight_bo(int layer_idx, size_t bytes);

    /// \brief Sync a layer's persistent weight BO to the AIE2 NPU after weights are loaded.
    void sync_layer_weight_bo(int layer_idx);

    /// \brief Open a shared-input-A reuse scope for consecutive prefill GEMMs (e.g. Q/K/V) on `x_bf16`.
    [[nodiscard]] std::shared_ptr<void> share_input_a(const void* x_bf16, int M, int K, int ldx);

    /// \brief y[M, N] = x[M, K] * W_q41[N, K]^T via shared Aie2LinearRunner (16-core GEMM prefill /
    ///        4-column Q4NX hybrid CPU+NPU L=1 decode).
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
                       int sliding_window);

    /// \brief Final RMSNorm (eps=1e-6, weight at x_and_norm + D) -> Q4_1 lm_head (vblocks=4) -> softcap.
    void lm_head_q41(void* logits_bf16,
                     const void* x_and_norm_bf16,
                     const uint8_t* w_q41,
                     int D,
                     int vocab_size,
                     int vocab_size_padded,
                     float softcap);

    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // !FLM_GEMMA4E_AIE2_HELPERS_ONLY

}  // namespace flm::gemma4e_aie2

#if !defined(FLM_GEMMA4E_AIE2_HELPERS_ONLY)
extern "C" void gemma4e_npu_flush_profile();
#endif
