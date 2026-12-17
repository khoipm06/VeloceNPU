// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM & fused Q4_0/Q8_0 decode adapter for gemma4_12b_npu.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if !defined(FLM_GEMMA4_12B_AIE2_HELPERS_ONLY)
#include <memory>
#include <string>
#include <tuple>
#include <vector>

class npu_xclbin_manager;
#endif

namespace flm::gemma4_12b_aie2 {

// Q4_0 16x256 block geometry (body projections, reorder_cpy vertical_blocks=2).
inline constexpr int kQ40Rows = 16;
inline constexpr int kQ40Cols = 256;
inline constexpr int kQ40Group = 32;
inline constexpr int kQ40Groups = kQ40Cols / kQ40Group;
inline constexpr int kQ40ScaleBytes = kQ40Rows * kQ40Groups * 2;  // 256 B
inline constexpr int kQ40BlockBytes = kQ40ScaleBytes + (kQ40Rows * kQ40Cols) / 2;  // 2304 B
inline constexpr int kQ40VBlocks = 2;

// Q8_0 16x256 block geometry (lm_head, reorder_cpy_lm_head vertical_blocks=4, 2 streams).
inline constexpr int kQ80Rows = 16;
inline constexpr int kQ80Cols = 256;
inline constexpr int kQ80Group = 32;
inline constexpr int kQ80Groups = kQ80Cols / kQ80Group;
inline constexpr int kQ80ScaleBytes = kQ80Rows * kQ80Groups * 2;  // 256 B
inline constexpr int kQ80BlockBytes = kQ80ScaleBytes + (kQ80Rows * kQ80Cols);  // 4352 B
inline constexpr int kQ80VBlocks = 4;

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

/// \brief Byte offset of Q4_0 block (rb, cb) inside reorder_cpy(..., vertical_blocks=2).
inline size_t q40_block_offset(int rb, int cb, int blocks_per_row) {
    const size_t pair = static_cast<size_t>(rb / kQ40VBlocks);
    const size_t half = static_cast<size_t>(rb % kQ40VBlocks);
    return ((pair * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(cb)) * kQ40VBlocks + half) *
           static_cast<size_t>(kQ40BlockBytes);
}

/// \brief Byte offset of Q8_0 block (rb, cb) inside reorder_cpy_lm_head(..., vertical_blocks=4).
///
/// Each group of 4 16-row bands is laid out as two 2-band stream halves:
///   half 0 -> bands {r+0, r+1} across all column blocks (cb outer, sub inner)
///   half 1 -> bands {r+2, r+3} across all column blocks (cb outer, sub inner)
inline size_t q80_lm_head_block_offset(int rb, int cb, int blocks_per_row) {
    const size_t group = static_cast<size_t>(rb / kQ80VBlocks);
    const size_t within = static_cast<size_t>(rb % kQ80VBlocks);
    const size_t half = within / 2u;
    const size_t sub = within % 2u;
    const size_t block_idx =
        ((group * 2u + half) * static_cast<size_t>(blocks_per_row) + static_cast<size_t>(cb)) * 2u + sub;
    return block_idx * static_cast<size_t>(kQ80BlockBytes);
}

/// \brief Pure-scalar reference dequantizer for a reordered Q4_0 [n0:n0+n_valid, k0:k0+k_valid] tile
///        into [n_valid, dst_stride] row-major BF16 (exact layout expected by TileBFillerStrided).
inline void dequant_q40_16x256_submatrix_bf16(const uint8_t* w_q40,
                                              int K,
                                              uint16_t* dst,
                                              int dst_stride,
                                              int n0,
                                              int k0,
                                              int n_valid,
                                              int k_valid) {
    if (!w_q40 || !dst || K <= 0 || n_valid <= 0 || k_valid <= 0) {
        return;
    }
    const int blocks_per_row = K / kQ40Cols;
    const int rb_begin = n0 / kQ40Rows;
    const int rb_end = (n0 + n_valid + kQ40Rows - 1) / kQ40Rows;
    const int cb_begin = k0 / kQ40Cols;
    const int cb_end = (k0 + k_valid + kQ40Cols - 1) / kQ40Cols;

    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQ40Rows);
        const int r_hi = std::min(kQ40Rows, n0 + n_valid - rb * kQ40Rows);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = w_q40 + q40_block_offset(rb, cb, blocks_per_row);
            const auto* sc = reinterpret_cast<const uint16_t*>(blk);
            const uint8_t* qs = blk + kQ40ScaleBytes;
            const int c_lo = std::max(0, k0 - cb * kQ40Cols);
            const int c_hi = std::min(kQ40Cols, k0 + k_valid - cb * kQ40Cols);

            for (int r = r_lo; r < r_hi; ++r) {
                uint16_t* dst_row = dst + static_cast<size_t>(rb * kQ40Rows + r - n0) * dst_stride;
                const int rr = r >> 1;
                const bool high_nibble = (r & 1) != 0;
                for (int c = c_lo; c < c_hi; ++c) {
                    const int g = c >> 5;
                    const float s = scalar_bf16_to_f32(sc[g * kQ40Rows + r]);
                    const uint8_t byte_val = qs[static_cast<size_t>(c) * (kQ40Rows / 2) + rr];
                    const int nib = high_nibble
                                        ? (static_cast<int>(byte_val >> 4) - ((byte_val & 0x80U) ? 16 : 0))
                                        : (static_cast<int>(byte_val & 0x0FU) - ((byte_val & 0x08U) ? 16 : 0));
                    dst_row[cb * kQ40Cols + c - k0] = scalar_f32_to_bf16(static_cast<float>(nib) * s);
                }
            }
        }
    }
}

/// \brief Pure-scalar reference dequantizer for a reordered Q8_0 lm_head submatrix
///        [n0:n0+n_valid, k0:k0+k_valid] into [n_valid, dst_stride] row-major BF16.
inline void dequant_q80_16x256_submatrix_bf16(const uint8_t* w_q80,
                                              int K,
                                              uint16_t* dst,
                                              int dst_stride,
                                              int n0,
                                              int k0,
                                              int n_valid,
                                              int k_valid) {
    if (!w_q80 || !dst || K <= 0 || n_valid <= 0 || k_valid <= 0) {
        return;
    }
    const int blocks_per_row = K / kQ80Cols;
    const int rb_begin = n0 / kQ80Rows;
    const int rb_end = (n0 + n_valid + kQ80Rows - 1) / kQ80Rows;
    const int cb_begin = k0 / kQ80Cols;
    const int cb_end = (k0 + k_valid + kQ80Cols - 1) / kQ80Cols;

    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQ80Rows);
        const int r_hi = std::min(kQ80Rows, n0 + n_valid - rb * kQ80Rows);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = w_q80 + q80_lm_head_block_offset(rb, cb, blocks_per_row);
            const auto* sc = reinterpret_cast<const uint16_t*>(blk);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + kQ80ScaleBytes);
            const int c_lo = std::max(0, k0 - cb * kQ80Cols);
            const int c_hi = std::min(kQ80Cols, k0 + k_valid - cb * kQ80Cols);

            for (int r = r_lo; r < r_hi; ++r) {
                uint16_t* dst_row = dst + static_cast<size_t>(rb * kQ80Rows + r - n0) * dst_stride;
                for (int c = c_lo; c < c_hi; ++c) {
                    const int g = c >> 5;
                    const float s = scalar_bf16_to_f32(sc[g * kQ80Rows + r]);
                    const int8_t q = qs[static_cast<size_t>(c) * kQ80Rows + r];
                    dst_row[cb * kQ80Cols + c - k0] = scalar_f32_to_bf16(static_cast<float>(q) * s);
                }
            }
        }
    }
}

/// \brief Gemma4 final logit softcapping: cap * tanh(v / cap) when cap > 0.
inline float apply_logit_softcap(float v, float cap) {
    if (cap > 0.0f) {
        return cap * std::tanh(v / cap);
    }
    return v;
}

#if !defined(FLM_GEMMA4_12B_AIE2_HELPERS_ONLY)

/// \brief Shared AIE2 16-core BF16 GEMM + fused AVX-512 Q4_0/Q8_0 decode bridge for gemma4_12b_npu.
///        One GemmEngine instance is shared across prefill Q4_0 projections and multimodal
///        dense BF16 projector matmuls (zero extra XRT hw_context slots).
class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    /// \brief Bit-exact lossless repack of layer `layer_idx`'s Q4_0 (`16x256` 2304 B `vblocks=2`)
    ///        projections `(src_offset, K, N)` into one persistent `Q4MvWeightBo` (`5120 B` Q4_0 `vblocks=2`)
    ///        for 4-col 14-core NPU1 decode and 16-core GemmEngine prefill. Returns true when every
    ///        supplied projection packed cleanly so the caller can release `proj_weights[layer_idx]`.
    bool register_layer_q40(int layer_idx,
                            const uint8_t* proj_weights_base,
                            const std::vector<std::tuple<size_t, int, int>>& projs);

    /// \brief Layer-aware Q4_0 linear projection using persistent `Q4MvWeightBo` when registered,
    ///        falling back to `q40_gemm(..., fallback_base + w_offset, ...)` otherwise.
    void q40_gemm_layer(int layer_idx,
                        size_t w_offset,
                        void* y_bf16,
                        const uint8_t* fallback_base,
                        const void* x_bf16,
                        int M,
                        int K,
                        int N);

    /// \brief y[M, N] = x[M, K] * W_q40[N, K]^T. Uses 16-core AIE2 NPU for M >= prefill_min,
    ///        and fused AVX-512 Q4_0 matvec/small-M host path otherwise.
    void q40_gemm(void* y_bf16,
                  const uint8_t* w_q40,
                  const void* x_bf16,
                  int M,
                  int K,
                  int N);

    /// \brief y[M, N] = x[M, K] * W_bf16[N, K]^T (+ bias[N]). Used by gemma4_12b_mm_projector.
    void dense_bf16_gemm(void* y_bf16,
                         const void* x_bf16,
                         const void* w_bf16,
                         const void* bias_bf16,
                         int M,
                         int K,
                         int N);

    /// \brief Final RMSNorm (eps=1e-6, weight at x_and_norm + D) -> Q8_0 lm_head -> logit softcap.
    void lm_head_q80(void* logits_bf16,
                     const void* x_and_norm_bf16,
                     const uint8_t* w_q80,
                     int D,
                     int vocab_size,
                     float softcap);

    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // !FLM_GEMMA4_12B_AIE2_HELPERS_ONLY

}  // namespace flm::gemma4_12b_aie2

#if !defined(FLM_GEMMA4_12B_AIE2_HELPERS_ONLY)
extern "C" void gemma4_12b_npu_flush_profile();
#endif
