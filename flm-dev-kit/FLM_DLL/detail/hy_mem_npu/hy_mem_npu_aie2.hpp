// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4_K/Q8_0 hybrid adapter for hy_mem_npu.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#ifndef FLM_HY_MEM_AIE2_HELPERS_ONLY
class npu_xclbin_manager;
#endif

namespace flm::hy_mem_aie2 {

constexpr int    kQ4kRows       = 32;
constexpr int    kQ4kCols       = 256;
constexpr int    kQ4kGroups     = 8;
constexpr size_t kQ4kBlockBytes = 4736;
constexpr size_t kQ80BlockBytes = 8704;

inline float bf16_to_f32_scalar(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

/// \brief Pure-scalar inverse of hy_mem_model_def.cpp's q4k_relayout_for_mmul.
inline void unrelayout_q4k_block(uint8_t* plain, const uint8_t* relaid) {
    std::memcpy(plain + 256, relaid + 256, 256);
    std::memcpy(plain + 4608, relaid + 4608, kQ4kBlockBytes - 4608);
    for (int k = 0; k < 16; ++k) {
        for (int t = 0; t < 2; ++t) {
            for (int c = 0; c < 16; ++c) {
                std::memcpy(plain + 512 + (k * 16 + c) * 16 + t * 8,
                            relaid + 512 + (k * 2 + t) * 128 + c * 8,
                            8);
            }
        }
    }
    for (int h = 0; h < 2; ++h) {
        for (int t = 0; t < 2; ++t) {
            for (int a = 0; a < 4; ++a) {
                std::memcpy(plain + (4 * h + a) * 32 + 16 * t,
                            relaid + ((h * 2 + t) * 4 + a) * 16,
                            16);
            }
        }
    }
}

/// \brief Byte offset of block (rb, cb) inside a hy_mem Q4_K matrix (pairs or expert_channels).
inline size_t hy_mem_q4k_block_offset(int rb,
                                      int cb,
                                      int blocks_per_row,
                                      bool is_expert_channels,
                                      size_t channel_bytes,
                                      size_t part_offset) {
    const size_t bpr = static_cast<size_t>(blocks_per_row);
    if (!is_expert_channels) {
        return (((static_cast<size_t>(rb / 2) * bpr) + static_cast<size_t>(cb)) * 2 + static_cast<size_t>(rb % 2)) *
               kQ4kBlockBytes;
    }
    const size_t group = static_cast<size_t>(rb / 4) * bpr + static_cast<size_t>(cb);
    const int i = rb % 4;
    return static_cast<size_t>(i / 2) * channel_bytes + part_offset +
           (group * 2 + static_cast<size_t>(i % 2)) * kQ4kBlockBytes;
}

/// \brief Pure-scalar Q4_K submatrix dequantizer for hy_mem_npu (pairs / expert_channels, plain / relaid)
///        into row-major BF16 dst[n_valid, dst_stride].
inline void dequant_hy_mem_q4k_submatrix_bf16(const uint8_t* base,
                                              int K,
                                              int N,
                                              bool is_expert_channels,
                                              bool relaid,
                                              size_t channel_bytes,
                                              size_t part_offset,
                                              uint16_t* dst,
                                              int dst_stride,
                                              int n0,
                                              int k0,
                                              int n_valid,
                                              int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) {
        return;
    }
    if (!base || K <= 0 || N <= 0 || (K % kQ4kCols) != 0 || (N % kQ4kRows) != 0) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    if (n0 < 0 || k0 < 0 || n0 + n_valid > N || k0 + k_valid > K) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
    }

    const int n_lo = std::max(0, n0);
    const int n_hi = std::min(N, n0 + n_valid);
    const int k_lo = std::max(0, k0);
    const int k_hi = std::min(K, k0 + k_valid);
    if (n_lo >= n_hi || k_lo >= k_hi) {
        return;
    }

    const int bpr      = K / kQ4kCols;
    const int rb_begin = n_lo / kQ4kRows;
    const int rb_end   = (n_hi - 1) / kQ4kRows;
    const int cb_begin = k_lo / kQ4kCols;
    const int cb_end   = (k_hi - 1) / kQ4kCols;

    uint8_t plain[kQ4kBlockBytes];
    float sc[kQ4kGroups][kQ4kRows];
    float mn[kQ4kGroups][kQ4kRows];

    for (int rb = rb_begin; rb <= rb_end; ++rb) {
        const int r_base = rb * kQ4kRows;
        const int r_beg  = std::max(n_lo, r_base) - r_base;
        const int r_end  = std::min(n_hi, r_base + kQ4kRows) - r_base;

        for (int cb = cb_begin; cb <= cb_end; ++cb) {
            const int c_base = cb * kQ4kCols;
            const int c_beg  = std::max(k_lo, c_base) - c_base;
            const int c_end  = std::min(k_hi, c_base + kQ4kCols) - c_base;

            const uint8_t* blk = base + hy_mem_q4k_block_offset(rb, cb, bpr, is_expert_channels, channel_bytes, part_offset);
            if (relaid) {
                unrelayout_q4k_block(plain, blk);
                blk = plain;
            }

            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + 256;
            const uint8_t* qs = blk + 512;
            uint16_t S[kQ4kRows];
            uint16_t M[kQ4kRows];
            std::memcpy(S, blk + 4608, sizeof(S));
            std::memcpy(M, blk + 4672, sizeof(M));

            const int g_beg = c_beg >> 5;
            const int g_end = (c_end - 1) >> 5;
            for (int g = g_beg; g <= g_end; ++g) {
                for (int r = r_beg; r < r_end; ++r) {
                    sc[g][r] = bf16_to_f32_scalar(S[r]) * static_cast<float>(s8[g * 32 + r]);
                    mn[g][r] = bf16_to_f32_scalar(M[r]) * static_cast<float>(m8[g * 32 + r]);
                }
            }

            for (int c = c_beg; c < c_end; ++c) {
                const int g = c >> 5;
                const int dk = (c_base + c) - k0;
                const uint8_t* qc = qs + c * 16;
                for (int r = r_beg; r < r_end; ++r) {
                    const uint8_t byte = qc[r >> 1];
                    const uint8_t nib = (r & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0F);
                    const int dn = (r_base + r) - n0;
                    dst[static_cast<size_t>(dn) * dst_stride + dk] =
                        f32_to_bf16_rne(sc[g][r] * static_cast<float>(nib) + mn[g][r]);
                }
            }
        }
    }
}

/// \brief Byte offset of Q8_0 block (rb, cb) in hy_mem_desc::load_lm_head's 2-stream layout.
inline size_t hy_mem_lm_head_block_offset(int rb, int cb, int blocks_per_row) {
    const size_t grp  = static_cast<size_t>(rb / 4);
    const size_t half = static_cast<size_t>((rb % 4) / 2);
    const size_t i    = static_cast<size_t>(rb % 2);
    const size_t bpr  = static_cast<size_t>(blocks_per_row);
    return (grp * 4 * bpr + half * 2 * bpr + static_cast<size_t>(cb) * 2 + i) * kQ80BlockBytes;
}

/// \brief Pure-scalar Q8_0 lm_head submatrix dequantizer matching hy_mem_desc::load_lm_head.
inline void dequant_hy_mem_lm_head_submatrix_bf16(const uint8_t* lm_head_w,
                                                  int D,
                                                  int vocab_rows_padded,
                                                  uint16_t* dst,
                                                  int dst_stride,
                                                  int n0,
                                                  int k0,
                                                  int n_valid,
                                                  int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) {
        return;
    }
    if (!lm_head_w || D <= 0 || vocab_rows_padded <= 0 || (D % kQ4kCols) != 0 || (vocab_rows_padded % kQ4kRows) != 0) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    if (n0 < 0 || k0 < 0 || n0 + n_valid > vocab_rows_padded || k0 + k_valid > D) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
    }

    const int n_lo = std::max(0, n0);
    const int n_hi = std::min(vocab_rows_padded, n0 + n_valid);
    const int k_lo = std::max(0, k0);
    const int k_hi = std::min(D, k0 + k_valid);
    if (n_lo >= n_hi || k_lo >= k_hi) {
        return;
    }

    const int bpr      = D / kQ4kCols;
    const int rb_begin = n_lo / kQ4kRows;
    const int rb_end   = (n_hi - 1) / kQ4kRows;
    const int cb_begin = k_lo / kQ4kCols;
    const int cb_end   = (k_hi - 1) / kQ4kCols;

    uint16_t d_raw[kQ4kGroups * kQ4kRows];
    for (int rb = rb_begin; rb <= rb_end; ++rb) {
        const int r_base = rb * kQ4kRows;
        const int r_beg  = std::max(n_lo, r_base) - r_base;
        const int r_end  = std::min(n_hi, r_base + kQ4kRows) - r_base;
        for (int cb = cb_begin; cb <= cb_end; ++cb) {
            const int c_base = cb * kQ4kCols;
            const int c_beg  = std::max(k_lo, c_base) - c_base;
            const int c_end  = std::min(k_hi, c_base + kQ4kCols) - c_base;

            const uint8_t* blk = lm_head_w + hy_mem_lm_head_block_offset(rb, cb, bpr);
            std::memcpy(d_raw, blk, sizeof(d_raw));
            const auto* q8 = reinterpret_cast<const int8_t*>(blk + 512);
            for (int c = c_beg; c < c_end; ++c) {
                const int g = c >> 5;
                const int dk = (c_base + c) - k0;
                const int8_t* qc = q8 + c * kQ4kRows;
                for (int r = r_beg; r < r_end; ++r) {
                    const int dn = (r_base + r) - n0;
                    dst[static_cast<size_t>(dn) * dst_stride + dk] =
                        f32_to_bf16_rne(bf16_to_f32_scalar(d_raw[g * 32 + r]) * static_cast<float>(qc[r]));
                }
            }
        }
    }
}

#ifndef FLM_HY_MEM_AIE2_HELPERS_ONLY

class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    /// \brief Runs y[L][N] = x[L][K] W^T on 16-core AIE2 GemmEngine when L >= 16, or returns false
    ///        to let the caller's AVX-512 host path run (or runs AVX-512 fast path directly).
    void q4k_mm(void* y_bf16,
                const uint8_t* base,
                int K,
                int N,
                bool is_expert_channels,
                bool relaid,
                size_t channel_bytes,
                size_t part_offset,
                const void* x_bf16,
                int L);

    /// \brief Final RMSNorm + Q8_0 lm_head for L = 1 row.
    void lm_head_q80(void* logits_bf16,
                     const uint8_t* lm_head_w,
                     const void* x_bf16,
                     const void* final_norm_bf16,
                     int D,
                     int vocab_size,
                     int vocab_padded,
                     float rms_eps);

    void clear_decode_weights();
    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // FLM_HY_MEM_AIE2_HELPERS_ONLY

}  // namespace flm::hy_mem_aie2

#ifndef FLM_HY_MEM_AIE2_HELPERS_ONLY
extern "C" void hy_mem_npu_flush_profile();
#endif
