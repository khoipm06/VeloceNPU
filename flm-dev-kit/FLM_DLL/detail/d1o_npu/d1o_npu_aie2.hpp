// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for d1o_npu (D1-Omni-600M).

#ifndef __D1O_NPU_AIE2_HPP__
#define __D1O_NPU_AIE2_HPP__

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace flm::d1o_aie2 {

constexpr int kBfp16BlockElems = 8;
constexpr int kBfp16BlockBytes = 9;

/// \brief Round FP32 to BF16 (round-to-nearest-even, NaN-safe, pure scalar).
inline uint16_t f32_to_bf16_scalar(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

/// \brief Convert BF16 bit pattern to FP32 (pure scalar).
inline float bf16_to_f32_scalar(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

/// \brief Decode one 9-byte BFP16 (bfp16ebs8) block into 8 FP32 values.
/// Exact inverse of d1o_gemm_seq::encode_block: value = int8(mantissa) * 2^(exp - 133).
inline void decode_bfp16_block_f32(const uint8_t* blk, float* out8) {
    const int exp = static_cast<int>(blk[0]) - 133;
    for (int i = 0; i < kBfp16BlockElems; ++i) {
        const int8_t q = static_cast<int8_t>(blk[1 + i]);
        out8[i] = (q == 0) ? 0.0f : std::ldexp(static_cast<float>(q), exp);
    }
}

/// \brief Decode a pre-encoded BFP16 weight row of K elements (K/8 blocks of 9 bytes)
///        into canonical channel-ordered BF16[K]. When `perm` is non-null, encoded
///        position `k` corresponds to input channel `perm[k]`, so it is unscrambled
///        directly into `dst[perm[k]]`.
inline void decode_bfp16_row_to_bf16(const uint8_t* src_bfp16,
                                     int K,
                                     const int32_t* perm,
                                     uint16_t* dst_bf16) {
    if (!src_bfp16 || !dst_bf16 || K <= 0) {
        return;
    }
    if (perm) {
        std::memset(dst_bf16, 0, static_cast<size_t>(K) * sizeof(uint16_t));
    }
    float vals[kBfp16BlockElems];
    const int blocks = K / kBfp16BlockElems;
    for (int b = 0; b < blocks; ++b) {
        decode_bfp16_block_f32(src_bfp16 + static_cast<size_t>(b) * kBfp16BlockBytes, vals);
        const int k0 = b * kBfp16BlockElems;
        for (int i = 0; i < kBfp16BlockElems; ++i) {
            const int k = k0 + i;
            const int dst_idx = perm ? static_cast<int>(perm[k]) : k;
            if (dst_idx >= 0 && dst_idx < K) {
                dst_bf16[dst_idx] = f32_to_bf16_scalar(vals[i]);
            }
        }
    }
}

/// \brief Split an FP32 row of K elements into primary BF16 (`hi`) plus residual BF16 (`lo`)
///        such that bf16_to_f32(hi) + bf16_to_f32(lo) retains ~16 bits of mantissa precision.
inline void split_exact_f32_row_bf16(const float* src_f32,
                                     int K,
                                     uint16_t* dst_hi_bf16,
                                     uint16_t* dst_lo_bf16) {
    if (!src_f32 || !dst_hi_bf16 || !dst_lo_bf16 || K <= 0) {
        return;
    }
    for (int k = 0; k < K; ++k) {
        const float v = src_f32[k];
        const uint16_t hi = f32_to_bf16_scalar(v);
        const float rem = v - bf16_to_f32_scalar(hi);
        dst_hi_bf16[k] = hi;
        dst_lo_bf16[k] = f32_to_bf16_scalar(rem);
    }
}

/// \brief Decode a dual-strip exact BFP16 weight row (2*K/8 blocks of 9 bytes: primary
///        K/8 blocks followed by residual K/8 blocks) and re-split into BF16 hi + BF16 lo.
inline void decode_exact_bfp16_row_split_bf16(const uint8_t* src_bfp16_2k,
                                              int K,
                                              uint16_t* dst_hi_bf16,
                                              uint16_t* dst_lo_bf16) {
    if (!src_bfp16_2k || !dst_hi_bf16 || !dst_lo_bf16 || K <= 0) {
        return;
    }
    const int blocks = K / kBfp16BlockElems;
    const size_t half_bytes = static_cast<size_t>(blocks) * kBfp16BlockBytes;
    const uint8_t* src_lo = src_bfp16_2k + half_bytes;
    float hi_vals[kBfp16BlockElems];
    float lo_vals[kBfp16BlockElems];
    for (int b = 0; b < blocks; ++b) {
        decode_bfp16_block_f32(src_bfp16_2k + static_cast<size_t>(b) * kBfp16BlockBytes, hi_vals);
        decode_bfp16_block_f32(src_lo + static_cast<size_t>(b) * kBfp16BlockBytes, lo_vals);
        const int k0 = b * kBfp16BlockElems;
        for (int i = 0; i < kBfp16BlockElems; ++i) {
            const float v = hi_vals[i] + lo_vals[i];
            const uint16_t hi = f32_to_bf16_scalar(v);
            dst_hi_bf16[k0 + i] = hi;
            dst_lo_bf16[k0 + i] = f32_to_bf16_scalar(v - bf16_to_f32_scalar(hi));
        }
    }
}

/// \brief Extract hidden slice [n0, n1) of SwiGLU weights (W1 gate, W3 up) into
///        contiguous canonical-order BF16[n1 - n0][K] matrices.
inline void unpack_swiglu_rows_bf16(const void* W1,
                                    const void* W3,
                                    bool encoded,
                                    int n0,
                                    int n1,
                                    int K,
                                    const int32_t* perm,
                                    uint16_t* dst_w1,
                                    uint16_t* dst_w3) {
    if (!W1 || !W3 || !dst_w1 || !dst_w3 || n1 <= n0 || K <= 0) {
        return;
    }
    const int rows = n1 - n0;
    const size_t pitch = encoded ? static_cast<size_t>(K / kBfp16BlockElems) * kBfp16BlockBytes
                                 : static_cast<size_t>(K) * sizeof(uint16_t);
    for (int r = 0; r < rows; ++r) {
        const size_t src_off = static_cast<size_t>(n0 + r) * pitch;
        const size_t dst_off = static_cast<size_t>(r) * static_cast<size_t>(K);
        if (encoded) {
            decode_bfp16_row_to_bf16(static_cast<const uint8_t*>(W1) + src_off, K, perm, dst_w1 + dst_off);
            decode_bfp16_row_to_bf16(static_cast<const uint8_t*>(W3) + src_off, K, perm, dst_w3 + dst_off);
        } else {
            std::memcpy(dst_w1 + dst_off, static_cast<const uint8_t*>(W1) + src_off, pitch);
            std::memcpy(dst_w3 + dst_off, static_cast<const uint8_t*>(W3) + src_off, pitch);
        }
    }
}

#ifndef FLM_D1O_AIE2_HELPERS_ONLY

}  // namespace flm::d1o_aie2

class npu_xclbin_manager;

namespace flm::d1o_aie2 {

/// \brief Opaque PIMPL bridge owning the shared 16-core AIE2 BF16 GEMM engine for d1o_npu.
class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* mgr, const std::string& xclbin_dir);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;
    bool gemm_bf16(int M,
                   int K,
                   int N,
                   const uint16_t* X,
                   int ldx,
                   const uint16_t* B,
                   int ldb,
                   uint16_t* Y,
                   int ldy);
    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // FLM_D1O_AIE2_HELPERS_ONLY

}  // namespace flm::d1o_aie2

#endif  // __D1O_NPU_AIE2_HPP__
