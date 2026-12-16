// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 hybrid adapter for inkling2_npu.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#ifndef FLM_INKLING2_AIE2_HELPERS_ONLY
class npu_xclbin_manager;
namespace inkling2_host {
class mm_offload;
struct weights;
}  // namespace inkling2_host
namespace inkling2_vision {
struct accel;
}  // namespace inkling2_vision
#endif

namespace flm::inkling2_aie2 {

enum class Q4nxFmt : int {
    Q4K = 0,
    Q41 = 1,
    Q80 = 2,
};

constexpr int    kQRows       = 32;
constexpr int    kQCols       = 256;
constexpr int    kQGroups     = 8;
constexpr size_t kQ4kBytes    = 4736;
constexpr size_t kQ41Bytes    = 5120;
constexpr size_t kQ80Bytes    = 8704;
constexpr int    kVisTileN    = 64;
constexpr int    kVisTileK    = 512;
constexpr int    kVisTileElem = kVisTileN * kVisTileK;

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

inline size_t fmt_block_bytes(Q4nxFmt fmt) {
    switch (fmt) {
        case Q4nxFmt::Q4K: return kQ4kBytes;
        case Q4nxFmt::Q41: return kQ41Bytes;
        case Q4nxFmt::Q80:
        default:           return kQ80Bytes;
    }
}

/// \brief Pure-scalar Inkling-2 plain [nrb][ncb][block_bytes] Q4NX submatrix dequantizer to row-major BF16.
inline void dequant_inkling2_qmat_submatrix_bf16(const uint8_t* data,
                                                 Q4nxFmt fmt,
                                                 int N,
                                                 int K,
                                                 uint16_t* dst,
                                                 int dst_stride,
                                                 int n0,
                                                 int k0,
                                                 int n_valid,
                                                 int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) {
        return;
    }
    if (!data || N <= 0 || K <= 0 || (N % kQRows) != 0 || (K % kQCols) != 0) {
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

    const int ncb        = K / kQCols;
    const size_t bbytes  = fmt_block_bytes(fmt);
    const int rb_begin   = n_lo / kQRows;
    const int rb_end     = (n_hi - 1) / kQRows;
    const int cb_begin   = k_lo / kQCols;
    const int cb_end     = (k_hi - 1) / kQCols;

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

            const uint8_t* b = data + (static_cast<size_t>(rb) * static_cast<size_t>(ncb) + static_cast<size_t>(cb)) * bbytes;
            const uint8_t* qs = nullptr;
            const int g_beg = c_beg >> 5;
            const int g_end = (c_end - 1) >> 5;

            if (fmt == Q4nxFmt::Q4K) {
                const uint8_t* s8 = b;
                const uint8_t* m8 = b + 256;
                uint16_t S[kQRows], M[kQRows];
                std::memcpy(S, b + 512 + 4096, sizeof(S));
                std::memcpy(M, b + 512 + 4096 + 64, sizeof(M));
                qs = b + 512;
                for (int g = g_beg; g <= g_end; ++g) {
                    for (int r = r_beg; r < r_end; ++r) {
                        sc[g][r] = bf16_to_f32_scalar(S[r]) * static_cast<float>(s8[g * 32 + r]);
                        mn[g][r] = bf16_to_f32_scalar(M[r]) * static_cast<float>(m8[g * 32 + r]);
                    }
                }
            } else if (fmt == Q4nxFmt::Q41) {
                uint16_t d_raw[kQGroups * kQRows], m_raw[kQGroups * kQRows];
                std::memcpy(d_raw, b, sizeof(d_raw));
                std::memcpy(m_raw, b + 512, sizeof(m_raw));
                qs = b + 1024;
                for (int g = g_beg; g <= g_end; ++g) {
                    for (int r = r_beg; r < r_end; ++r) {
                        sc[g][r] = bf16_to_f32_scalar(d_raw[g * 32 + r]);
                        mn[g][r] = bf16_to_f32_scalar(m_raw[g * 32 + r]);
                    }
                }
            } else {
                uint16_t d_raw[kQGroups * kQRows];
                std::memcpy(d_raw, b, sizeof(d_raw));
                qs = b + 512;
                for (int g = g_beg; g <= g_end; ++g) {
                    for (int r = r_beg; r < r_end; ++r) {
                        sc[g][r] = bf16_to_f32_scalar(d_raw[g * 32 + r]);
                        mn[g][r] = 0.0f;
                    }
                }
            }

            if (fmt == Q4nxFmt::Q80) {
                const auto* q8 = reinterpret_cast<const int8_t*>(qs);
                for (int c = c_beg; c < c_end; ++c) {
                    const int g = c >> 5;
                    const int dk = (c_base + c) - k0;
                    const int8_t* qc = q8 + c * kQRows;
                    for (int r = r_beg; r < r_end; ++r) {
                        const int dn = (r_base + r) - n0;
                        dst[static_cast<size_t>(dn) * dst_stride + dk] =
                            f32_to_bf16_rne(sc[g][r] * static_cast<float>(qc[r]));
                    }
                }
            } else {
                for (int c = c_beg; c < c_end; ++c) {
                    const int g = c >> 5;
                    const int dk = (c_base + c) - k0;
                    const uint8_t* qc = qs + c * (kQRows / 2);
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
}

/// \brief Pure-scalar unpacker for Inkling-2 vision 64x512 BF16 tiled weights into row-major BF16 [n_valid, dst_stride].
///        W[n][k] = tiles[((n / 64) * kb + k / 512) * 32768 + (n % 64) * 512 + k % 512], kb = ceil(K / 512).
inline void unpack_inkling2_vision_tile_bf16(const uint16_t* tiles,
                                             int N,
                                             int K,
                                             uint16_t* dst,
                                             int dst_stride,
                                             int n0,
                                             int k0,
                                             int n_valid,
                                             int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) {
        return;
    }
    if (!tiles || N <= 0 || K <= 0) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    const int kb = (K + kVisTileK - 1) / kVisTileK;
    for (int rn = 0; rn < n_valid; ++rn) {
        const int n = n0 + rn;
        uint16_t* out_row = dst + static_cast<size_t>(rn) * dst_stride;
        if (n < 0 || n >= N) {
            std::memset(out_row, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
            continue;
        }
        const int nb = n / kVisTileN;
        const int nr = n % kVisTileN;
        int rk = 0;
        while (rk < k_valid) {
            const int k = k0 + rk;
            if (k < 0 || k >= K) {
                out_row[rk++] = 0;
                continue;
            }
            const int cb   = k / kVisTileK;
            const int cr   = k % kVisTileK;
            const int span = std::min({k_valid - rk, K - k, kVisTileK - cr});
            const uint16_t* src =
                tiles + (static_cast<size_t>(nb) * static_cast<size_t>(kb) + static_cast<size_t>(cb)) * kVisTileElem +
                static_cast<size_t>(nr) * kVisTileK + static_cast<size_t>(cr);
            std::memcpy(out_row + rk, src, static_cast<size_t>(span) * sizeof(uint16_t));
            rk += span;
        }
    }
}

/// \brief Exact Inkling-2 MoE SiTU activation: 4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25).
inline float situ_scalar(float g, float u) {
    constexpr float kBeta = 4.0f;
    constexpr float kLin  = 25.0f;
    return kBeta * std::tanh(g / kBeta) / (1.0f + std::exp(-g)) * kLin * std::tanh(u / kLin);
}

/// \brief Exact erf GELU used by the Inkling-2 vision tower.
inline float gelu_erf_scalar(float x) {
    return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
}

#ifndef FLM_INKLING2_AIE2_HELPERS_ONLY

class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    /// \brief Runs y_bf16[M][N] = x_bf16[M][K] W^T on 16-core AIE2 GemmEngine when M >= 16.
    bool qmat_gemm_bf16(const uint8_t* data,
                        Q4nxFmt fmt,
                        int N,
                        int K,
                        const uint16_t* x_bf16,
                        int M,
                        uint16_t* y_bf16);

    /// \brief Runs y_f32[M][N] = x_f32[M][K] W_tiled^T + bias on 16-core AIE2 GemmEngine (M >= 16) or AVX-512 host.
    void vision_tile_gemm_f32(const uint16_t* tiles,
                              const float* bias,
                              int N,
                              int K,
                              const float* x_f32,
                              int M,
                              float* y_f32);

    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::unique_ptr<inkling2_host::mm_offload> make_aie2_mm_offload(Aie2Bridge* bridge, const inkling2_host::weights* w);
std::unique_ptr<inkling2_vision::accel> make_aie2_vision_accel(Aie2Bridge* bridge);

#endif  // FLM_INKLING2_AIE2_HELPERS_ONLY

}  // namespace flm::inkling2_aie2

#ifndef FLM_INKLING2_AIE2_HELPERS_ONLY
extern "C" void inkling2_npu_flush_profile();
#endif
