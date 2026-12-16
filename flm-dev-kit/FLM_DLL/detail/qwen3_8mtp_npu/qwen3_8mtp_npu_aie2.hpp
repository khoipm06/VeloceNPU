// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4NX hybrid adapter for qwen3_8mtp_npu.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#ifndef FLM_QWEN3_8MTP_AIE2_HELPERS_ONLY
class npu_xclbin_manager;
struct qwen3_8mtp_desc;
namespace cpu_ref {
class safetensors;
struct delta_net_geometry;
}  // namespace cpu_ref
namespace qwen38 {
class decoder_layer;
class layer_stack;
class prefill_module;
namespace vision {
class op_factory;
}  // namespace vision
}  // namespace qwen38
#endif

namespace flm::qwen3_8mtp_aie2 {

enum class Q4nxFmt : int {
    Q4K = 0,
    Q41 = 1,
    Q80 = 2,
};

enum class VisionAct : int {
    None     = 0,
    Silu     = 1,
    GeluTanh = 2,
    GeluErf  = 3,
};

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

/// \brief Pure-scalar Q4NX [nrb][ncb][block_bytes] (32x256 chunk) submatrix dequantizer to row-major BF16.
///        Matches cpu_ref::q4nx_tensor::dequant_block for Q4_K (4736 B), Q4_1 (5120 B), and Q8_0 (8704 B).
///        Writes dst[rn * dst_stride + rk] = bf16(W[n0 + rn, k0 + rk]) for 0 <= rn < n_valid, 0 <= rk < k_valid.
inline void dequant_q4nx_submatrix_bf16(const uint8_t* blocks,
                                        Q4nxFmt fmt,
                                        int nrb,
                                        int ncb,
                                        int block_bytes,
                                        uint16_t* dst,
                                        int dst_stride,
                                        int n0,
                                        int k0,
                                        int n_valid,
                                        int k_valid) {
    constexpr int kRowBlock = 32;
    constexpr int kColBlock = 256;
    constexpr int kGroups   = 8;

    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) {
        return;
    }
    if (!blocks || nrb <= 0 || ncb <= 0 || block_bytes <= 0) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }

    const int total_rows = nrb * kRowBlock;
    const int total_cols = ncb * kColBlock;

    // Zero any out-of-bounds suffix if requested slice extends past tensor extents.
    if (n0 < 0 || k0 < 0 || n0 + n_valid > total_rows || k0 + k_valid > total_cols) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
    }

    const int n_lo = std::max(0, n0);
    const int n_hi = std::min(total_rows, n0 + n_valid);
    const int k_lo = std::max(0, k0);
    const int k_hi = std::min(total_cols, k0 + k_valid);
    if (n_lo >= n_hi || k_lo >= k_hi) {
        return;
    }

    const int rb_begin = n_lo / kRowBlock;
    const int rb_end   = (n_hi - 1) / kRowBlock;
    const int cb_begin = k_lo / kColBlock;
    const int cb_end   = (k_hi - 1) / kColBlock;

    float sc[kGroups][kRowBlock];
    float mn[kGroups][kRowBlock];

    for (int rb = rb_begin; rb <= rb_end; ++rb) {
        const int r_base = rb * kRowBlock;
        const int r_beg  = std::max(n_lo, r_base) - r_base;
        const int r_end  = std::min(n_hi, r_base + kRowBlock) - r_base;

        for (int cb = cb_begin; cb <= cb_end; ++cb) {
            const int c_base = cb * kColBlock;
            const int c_beg  = std::max(k_lo, c_base) - c_base;
            const int c_end  = std::min(k_hi, c_base + kColBlock) - c_base;

            const uint8_t* b = blocks + (static_cast<size_t>(rb) * static_cast<size_t>(ncb) + static_cast<size_t>(cb)) *
                                            static_cast<size_t>(block_bytes);
            const uint8_t* qs = nullptr;

            const int g_beg = c_beg >> 5;
            const int g_end = (c_end - 1) >> 5;

            if (fmt == Q4nxFmt::Q4K) {
                const uint8_t* s8 = b;
                const uint8_t* m8 = b + 256;
                uint16_t S[kRowBlock];
                uint16_t M[kRowBlock];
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
                uint16_t d_raw[kGroups * kRowBlock];
                uint16_t m_raw[kGroups * kRowBlock];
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
                uint16_t d_raw[kGroups * kRowBlock];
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
                    const int8_t* qc = q8 + c * kRowBlock;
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
                    const uint8_t* qc = qs + c * (kRowBlock / 2);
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

/// \brief Exact vision epilogue matching image/vision_ops.hpp (silu, gelu_pytorch_tanh, exact erf gelu).
inline float apply_vision_postop(float x, VisionAct act) {
    switch (act) {
        case VisionAct::Silu:
            return x / (1.0f + std::exp(-x));
        case VisionAct::GeluTanh: {
            constexpr float kSqrt2OverPi = 0.79788456080286535588f;
            constexpr float kBeta        = 0.044715f;
            return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kBeta * x * x * x)));
        }
        case VisionAct::GeluErf: {
            constexpr float kInvSqrt2 = 0.70710678118654752440f;
            return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
        }
        case VisionAct::None:
        default:
            return x;
    }
}

#ifndef FLM_QWEN3_8MTP_AIE2_HELPERS_ONLY

class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    void q4nx_mm_f32(const uint8_t* blocks,
                     Q4nxFmt fmt,
                     int nrb,
                     int ncb,
                     int block_bytes,
                     const float* x,
                     int L,
                     float* out);

    void vision_mm_f32(const uint16_t* w,
                       const uint16_t* bias,
                       int K,
                       int N,
                       VisionAct act,
                       const float* x,
                       int M,
                       float* y);

    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::unique_ptr<qwen38::decoder_layer> make_aie2_attn_layer(const cpu_ref::safetensors& w, int layer_idx, int max_len);
std::unique_ptr<qwen38::decoder_layer> make_aie2_delta_layer(const cpu_ref::safetensors& w,
                                                             const cpu_ref::delta_net_geometry& geo,
                                                             int layer_idx);
std::unique_ptr<qwen38::prefill_module> make_aie2_prefill_module(const qwen3_8mtp_desc* desc, qwen38::layer_stack* stack);
std::unique_ptr<qwen38::vision::op_factory> make_aie2_vision_factory(Aie2Bridge* bridge);

#endif  // FLM_QWEN3_8MTP_AIE2_HELPERS_ONLY

}  // namespace flm::qwen3_8mtp_aie2

#ifndef FLM_QWEN3_8MTP_AIE2_HELPERS_ONLY
extern "C" void qwen3_8mtp_npu_flush_profile();
#endif
