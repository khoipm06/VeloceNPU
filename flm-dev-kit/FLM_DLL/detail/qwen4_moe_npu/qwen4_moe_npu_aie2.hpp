// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512/VNNI hybrid adapter for qwen4_moe_npu.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef FLM_QWEN4_MOE_AIE2_HELPERS_ONLY
#include "qwen4_moe_host.hpp"
#include "typedef.hpp"
class npu_xclbin_manager;
#endif

namespace flm::qwen4_moe_aie2 {

constexpr int    kQRows         = 32;
constexpr int    kQCols         = 256;
constexpr int    kQGroups       = 8;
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

/// \brief Byte offset of row-major [rb][cb] block inside a Qwen4 qmat (Q4_K or Q8_0).
inline size_t q4m_block_offset(int rb, int cb, int blocks_per_row, bool is_q4k) {
    const size_t idx = static_cast<size_t>(rb) * static_cast<size_t>(blocks_per_row) +
                       static_cast<size_t>(cb);
    return idx * (is_q4k ? kQ4kBlockBytes : kQ80BlockBytes);
}

/// \brief Pure-scalar Qwen4 qmat (Q4_K or Q8_0, plain row-major [rb][cb]) submatrix dequantizer
///        into row-major BF16 dst[n_valid, dst_stride].
inline void dequant_q4m_qmat_submatrix_bf16(const uint8_t* base,
                                            int K,
                                            int N,
                                            bool is_q4k,
                                            uint16_t* dst,
                                            int dst_stride,
                                            int n0,
                                            int k0,
                                            int n_valid,
                                            int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) {
        return;
    }
    if (!base || K <= 0 || N <= 0 || (K % kQCols) != 0 || (N % kQRows) != 0) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    if (n0 < 0 || k0 < 0 || n0 + n_valid > N || k0 + k_valid > K) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
    }

    const int n_lo = std::max(0, n0);
    const int n_hi = std::min(N, n0 + n_valid);
    const int k_lo = std::max(0, k0);
    const int k_hi = std::min(K, k0 + k_valid);
    if (n_lo >= n_hi || k_lo >= k_hi) {
        return;
    }

    const int bpr      = K / kQCols;
    const int rb_begin = n_lo / kQRows;
    const int rb_end   = (n_hi - 1) / kQRows;
    const int cb_begin = k_lo / kQCols;
    const int cb_end   = (k_hi - 1) / kQCols;

    float sc[kQGroups][kQRows];
    float mn[kQGroups][kQRows];

    for (int rb = rb_begin; rb <= rb_end; ++rb) {
        const int r_base = rb * kQRows;
        const int r_beg  = std::max(n_lo, r_base) - r_base;
        const int r_end  = std::min(n_hi, r_base + kQRows) - r_base;

        for (int cb = cb_begin; cb <= cb_end; ++cb) {
            const int c_base = cb * kQCols;
            const int c_beg  = std::max(k_lo, c_base) - c_base;
            const int c_end  = std::min(k_hi, c_base + kQCols) - c_base;
            const uint8_t* blk = base + q4m_block_offset(rb, cb, bpr, is_q4k);

            const int g_beg = c_beg >> 5;
            const int g_end = (c_end - 1) >> 5;

            if (is_q4k) {
                const uint8_t* s8 = blk;
                const uint8_t* m8 = blk + 256;
                const uint8_t* qs = blk + 512;
                uint16_t S[kQRows];
                uint16_t M[kQRows];
                std::memcpy(S, blk + 4608, sizeof(S));
                std::memcpy(M, blk + 4672, sizeof(M));

                for (int g = g_beg; g <= g_end; ++g) {
                    for (int r = r_beg; r < r_end; ++r) {
                        sc[g][r] = bf16_to_f32_scalar(S[r]) * static_cast<float>(s8[g * 32 + r]);
                        mn[g][r] = bf16_to_f32_scalar(M[r]) * static_cast<float>(m8[g * 32 + r]);
                    }
                }
                for (int c = c_beg; c < c_end; ++c) {
                    const int g       = c >> 5;
                    const int dk      = (c_base + c) - k0;
                    const uint8_t* qc = qs + c * 16;
                    for (int r = r_beg; r < r_end; ++r) {
                        const uint8_t byte = qc[r >> 1];
                        const uint8_t nib  = (r & 1) ? static_cast<uint8_t>(byte >> 4)
                                                     : static_cast<uint8_t>(byte & 0x0F);
                        const int dn = (r_base + r) - n0;
                        dst[static_cast<size_t>(dn) * dst_stride + dk] =
                            f32_to_bf16_rne(sc[g][r] * static_cast<float>(nib) + mn[g][r]);
                    }
                }
            } else {
                // Q8_0: bf16 d[8][32] at offset 0, int8_t qs[256][32] at offset 512
                const uint8_t* d_bytes = blk;
                const auto* qs         = reinterpret_cast<const int8_t*>(blk + 512);
                for (int g = g_beg; g <= g_end; ++g) {
                    uint16_t dg[kQRows];
                    std::memcpy(dg, d_bytes + g * kQRows * sizeof(uint16_t), sizeof(dg));
                    for (int r = r_beg; r < r_end; ++r) {
                        sc[g][r] = bf16_to_f32_scalar(dg[r]);
                    }
                }
                for (int c = c_beg; c < c_end; ++c) {
                    const int g      = c >> 5;
                    const int dk     = (c_base + c) - k0;
                    const int8_t* qc = qs + c * 32;
                    for (int r = r_beg; r < r_end; ++r) {
                        const int dn = (r_base + r) - n0;
                        dst[static_cast<size_t>(dn) * dst_stride + dk] =
                            f32_to_bf16_rne(sc[g][r] * static_cast<float>(qc[r]));
                    }
                }
            }
        }
    }
}

/// \brief Pure-scalar unpacker from Qwen4 ViT's (tile_n, tile_k) blocked BF16 weight
///        `[N_pad / tile_n, K_pad / tile_k, tile_n, tile_k]` into row-major BF16.
inline void unpack_vision_blocked_bf16_tile(const uint16_t* w_blocked,
                                            int N_pad,
                                            int K_pad,
                                            int tile_n,
                                            int tile_k,
                                            uint16_t* dst,
                                            int dst_stride,
                                            int n0,
                                            int k0,
                                            int n_valid,
                                            int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) return;
    if (!w_blocked || N_pad <= 0 || K_pad <= 0 || tile_n <= 0 || tile_k <= 0) {
        for (int r = 0; r < n_valid; ++r) {
            std::memset(dst + static_cast<size_t>(r) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    const int k_blocks = K_pad / tile_k;
    for (int r = 0; r < n_valid; ++r) {
        uint16_t* out_row = dst + static_cast<size_t>(r) * dst_stride;
        const int row     = n0 + r;
        if (row < 0 || row >= N_pad) {
            std::memset(out_row, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
            continue;
        }
        const int rb = row / tile_n;
        const int rr = row % tile_n;
        int c = 0;
        while (c < k_valid) {
            const int col = k0 + c;
            if (col < 0 || col >= K_pad) {
                out_row[c++] = 0;
                continue;
            }
            const int cb   = col / tile_k;
            const int cc   = col % tile_k;
            const int take = std::min(k_valid - c, std::min(tile_k - cc, K_pad - col));
            const uint16_t* src =
                w_blocked + (static_cast<size_t>(rb) * k_blocks + cb) * tile_n * tile_k +
                static_cast<size_t>(rr) * tile_k + cc;
            std::memcpy(out_row + c, src, static_cast<size_t>(take) * sizeof(uint16_t));
            c += take;
        }
    }
}

#ifndef FLM_QWEN4_MOE_AIE2_HELPERS_ONLY

class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    /// \brief Compute y[T, ldy] (w.N cols) = x[T, w.K] @ W^T using 16-core AIE2 GemmEngine
    ///        when T >= prefill_min and NPU is ready, otherwise host AVX-512 q4m::qmm_host.
    void qmat_mm(const q4m::qmat& w, const float* x, int T, float* y, int ldy, bool decode = true);

    /// \brief Vision encoder blocked BF16 GEMM + bias + optional tanh-GELU.
    void vision_mm(bf16* y,
                   const bf16* x,
                   const bf16* w_with_bias,
                   int M,
                   int K_pad,
                   int N_pad,
                   int N_real,
                   int tile_n,
                   int tile_k,
                   bool do_gelu);

    /// \brief Vision encoder bidirectional per-image multi-head attention.
    void vision_mha(bf16* out,
                    const bf16* qkv,
                    const std::vector<int>& cu_seqlens,
                    int num_heads,
                    int head_dim,
                    int H_real,
                    int H_pad);

    void clear_decode_weights();
    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// \brief q4m::mm_backend implementation backed by Aie2Bridge (16-core AIE2 GEMM for dense/MoE
///        prefill matrices + native VNNI Host-MoE for qwen4-lowmem + AVX-512 host fallback for small T).
class Aie2MmBackend final : public q4m::mm_backend {
public:
    Aie2MmBackend(Aie2Bridge& bridge, const q4m::weights& w);

    void hc(int il, int mixer, const float* xn, int T, float* gate) override;
    void in_proj(int il, const float* x, int T, float* y) override;
    void out_proj(int il, const float* o, int T, float* out) override;
    void moe(int il, const float* x, int T, const int* top, const float* topw, const float* sgate, float* out) override;

private:
    Aie2Bridge& bridge_;
    const q4m::weights& w_;
};

#endif  // FLM_QWEN4_MOE_AIE2_HELPERS_ONLY

}  // namespace flm::qwen4_moe_aie2
