// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + exact set/tree/sliding attention adapter
// for d1_npu (d1-omni:2b, d1:2b) and d1_lfm2 (d1:3b).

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

#ifndef FLM_D1_AIE2_HELPERS_ONLY
#include "npu_utils/npu_utils.hpp"
#endif

namespace flm::d1_aie2 {

constexpr uint32_t kBfpTileBytes = 72;
constexpr uint32_t kW16HalfBytes = 4 * 16 * 4 * kBfpTileBytes + 128 * 2;  // 18688
constexpr uint32_t kW16KSlice = 256;

constexpr int kQ4kRows = 32;
constexpr int kQ4kCols = 256;
constexpr int kQ4kGroups = 8;
constexpr size_t kQ4kBlockBytes = 4736;

struct AttnMask {
    int n = 0;          ///< Real token count in the sequence / image
    bool sliding = false;
    int window = 0;
    bool has_set = false;
    bool tree = false;
    int ng = 0;
    int e[17] = {0};
};

inline float bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline bool d1_is_finite_f32(float f) noexcept {
    return (std::bit_cast<uint32_t>(f) & 0x7F800000U) != 0x7F800000U;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

/// \brief Exact inverse of d1_acc16::pack16 for one 9-byte BFP16 block (1 exp byte + 8 int8 mantissas).
inline float bfp16_scale(uint8_t exp_byte) {
    if (exp_byte < 6U) {
        return 0.0f;
    }
    if (exp_byte == 6U) {
        // 2^(6 - 133) = 2^(-127), exact float32 subnormal
        return std::bit_cast<float>(0x00400000U);
    }
    return std::bit_cast<float>(static_cast<uint32_t>(exp_byte - 6U) << 23);
}

inline void unpack_bfp16_block8(const uint8_t* blk, float* out8) {
    const float sc = bfp16_scale(blk[0]);
    if (sc == 0.0f) {
        for (int i = 0; i < 8; ++i) out8[i] = 0.0f;
        return;
    }
    for (int i = 0; i < 8; ++i) {
        out8[i] = static_cast<float>(static_cast<int8_t>(blk[1 + i])) * sc;
    }
}

/// \brief Unpack BFP16 activation rows (packed by d1_acc16::pack_group) into row-major bf16 [rows][Din].
inline void unpack_x_bfp16_rows_bf16(const uint8_t* x_bfp16,
                                     uint32_t rows,
                                     uint32_t Din,
                                     uint16_t* dst) {
    const uint32_t kt_n = Din / 8U;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t g = r / 8U;
        const uint32_t rr = r % 8U;
        const uint8_t* gbase = x_bfp16 + static_cast<size_t>(g) * kt_n * kBfpTileBytes;
        uint16_t* row_dst = dst + static_cast<size_t>(r) * Din;
        for (uint32_t kt = 0; kt < kt_n; ++kt) {
            const uint8_t* blk = gbase + static_cast<size_t>(kt) * kBfpTileBytes + static_cast<size_t>(rr) * 9U;
            float vals[8];
            unpack_bfp16_block8(blk, vals);
            for (int c = 0; c < 8; ++c) {
                row_dst[kt * 8U + static_cast<uint32_t>(c)] = f32_to_bf16(vals[c]);
            }
        }
    }
}

/// \brief Exact inverse of d1_acc16::glu_row: maps (channel, is_gate) -> packed row index in w_glu.
inline uint32_t w16_glu_packed_row(uint32_t channel, bool is_gate) {
    const uint32_t s = channel / 512U;
    const uint32_t c = (channel % 512U) / 64U;
    const uint32_t off = channel % 64U;
    const uint32_t g = 8U * s + c;
    return 128U * g + (is_gate ? 64U : 0U) + off;
}

/// \brief Exact row index in d1_lfm2's Q4_K GLU weight (slabs of 512 up + 512 gate).
inline uint32_t q4k_glu_raw_row(uint32_t channel, bool is_gate) {
    const uint32_t s = channel / 512U;
    const uint32_t local = channel % 512U;
    return s * 1024U + (is_gate ? 512U : 0U) + local;
}

/// \brief Unpack a [n_valid x k_valid] submatrix from a d1_acc16::pack_w16 buffer into bf16.
/// glu_mode: 0 = plain row n0+r; 1 = GLU up channel n0+r; 2 = GLU gate channel n0+r.
inline void unpack_w16_submatrix_bf16(const uint8_t* w16,
                                      uint32_t Din,
                                      uint16_t* dst,
                                      int dst_stride,
                                      int n0,
                                      int k0,
                                      int n_valid,
                                      int k_valid,
                                      int glu_mode = 0) {
    const uint32_t slices = Din / kW16KSlice;
    const uint32_t k_begin = static_cast<uint32_t>(k0);
    const uint32_t k_end = static_cast<uint32_t>(k0 + k_valid);
    const uint32_t kb_begin = k_begin / 8U;
    const uint32_t kb_end = (k_end + 7U) / 8U;

    for (int rr = 0; rr < n_valid; ++rr) {
        const uint32_t logical_row = static_cast<uint32_t>(n0 + rr);
        const uint32_t packed_row =
            (glu_mode == 0) ? logical_row : w16_glu_packed_row(logical_row, glu_mode == 2);
        const uint32_t p = packed_row / 128U;
        const uint32_t rem = packed_row % 128U;
        const uint32_t b = rem / 32U;
        const uint32_t j = (rem % 32U) / 8U;
        const uint32_t r = rem % 8U;
        uint16_t* row_dst = dst + static_cast<size_t>(rr) * static_cast<size_t>(dst_stride);

        for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
            const uint32_t col0 = kb * 8U;
            const uint32_t s = col0 / kW16KSlice;
            const uint32_t kh = (col0 % kW16KSlice) / 128U;
            const uint32_t kt = (col0 % 128U) / 8U;
            const uint8_t* h = w16 + ((static_cast<size_t>(p) * slices + s) * 2U + kh) * kW16HalfBytes;
            const uint8_t* blk =
                h + (static_cast<size_t>(b * 16U + kt) * 4U + j) * kBfpTileBytes + static_cast<size_t>(r) * 9U;
            float vals[8];
            unpack_bfp16_block8(blk, vals);
            const uint32_t c_lo = (col0 < k_begin) ? (k_begin - col0) : 0U;
            const uint32_t c_hi = (col0 + 8U > k_end) ? (k_end - col0) : 8U;
            for (uint32_t c = c_lo; c < c_hi; ++c) {
                row_dst[col0 + c - k_begin] = f32_to_bf16(vals[c]);
            }
        }
    }
}

/// \brief Unpack one row `packed_row` of a d1_acc16::pack_w16 buffer into bf16 [Din].
inline void unpack_w16_row_bf16(const uint8_t* w16,
                                uint32_t Din,
                                uint32_t packed_row,
                                uint16_t* dst_row) {
    unpack_w16_submatrix_bf16(w16, Din, dst_row, static_cast<int>(Din),
                              static_cast<int>(packed_row), 0, 1, static_cast<int>(Din), 0);
}

/// \brief Extract the 128-row-grouped bf16 biases embedded inside a w16 buffer.
/// Returns true if any bias element is non-zero.
inline bool extract_w16_bias_f32(const uint8_t* w16,
                                 uint32_t Din,
                                 uint32_t Dout,
                                 float* bias_out) {
    const uint32_t slices = Din / kW16KSlice;
    const uint32_t groups = Dout / 128U;
    bool any_nonzero = false;
    for (uint32_t p = 0; p < groups; ++p) {
        const uint8_t* h = w16 + (static_cast<size_t>(p) * slices * 2U) * kW16HalfBytes;
        const uint16_t* bh = reinterpret_cast<const uint16_t*>(h + 4U * 16U * 4U * kBfpTileBytes);
        for (uint32_t i = 0; i < 128U; ++i) {
            const float v = bf16_to_f32(bh[i]);
            bias_out[p * 128U + i] = v;
            if (v != 0.0f) any_nonzero = true;
        }
    }
    return any_nonzero;
}

/// \brief Exact byte offset of FLM Q4_K block (rb, cb) after d1_acc16q::reorder (vblocks=2, streams=1).
inline size_t q4k_reordered_block_offset(int rb, int cb, int slices) {
    const size_t p = static_cast<size_t>(rb / 2);
    const size_t v = static_cast<size_t>(rb % 2);
    return ((p * static_cast<size_t>(slices) + static_cast<size_t>(cb)) * 2U + v) * kQ4kBlockBytes;
}

/// \brief Pure-scalar dequantizer for a [n_valid x k_valid] submatrix of a d1_acc16q::reorder Q4_K tensor.
/// glu_mode: 0 = plain row n0+r; 1 = GLU up channel n0+r; 2 = GLU gate channel n0+r.
inline void dequant_q4k_reordered_submatrix_bf16(const uint8_t* w_q4k,
                                                 uint32_t Din,
                                                 uint16_t* dst,
                                                 int dst_stride,
                                                 int n0,
                                                 int k0,
                                                 int n_valid,
                                                 int k_valid,
                                                 int glu_mode = 0) {
    const int slices = static_cast<int>(Din / static_cast<uint32_t>(kQ4kCols));
    const int cb_begin = k0 / kQ4kCols;
    const int cb_end = (k0 + k_valid + kQ4kCols - 1) / kQ4kCols;

    for (int rr = 0; rr < n_valid; ++rr) {
        const uint32_t logical_row = static_cast<uint32_t>(n0 + rr);
        const uint32_t raw_row =
            (glu_mode == 0) ? logical_row : q4k_glu_raw_row(logical_row, glu_mode == 2);
        const int rb = static_cast<int>(raw_row / static_cast<uint32_t>(kQ4kRows));
        const int r = static_cast<int>(raw_row % static_cast<uint32_t>(kQ4kRows));
        const int byte_idx = r >> 1;
        const int shift = (r & 1) << 2;
        uint16_t* dst_row = dst + static_cast<size_t>(rr) * static_cast<size_t>(dst_stride);

        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = w_q4k + q4k_reordered_block_offset(rb, cb, slices);
            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + kQ4kGroups * kQ4kRows;
            const uint8_t* qs = blk + 2 * kQ4kGroups * kQ4kRows;
            const uint16_t* S = reinterpret_cast<const uint16_t*>(qs + kQ4kCols * (kQ4kRows / 2));
            const uint16_t* negM = S + kQ4kRows;
            const float sr = bf16_to_f32(S[r]);
            const float mr = bf16_to_f32(negM[r]);
            const int c_lo = std::max(0, k0 - cb * kQ4kCols);
            const int c_hi = std::min(kQ4kCols, k0 + k_valid - cb * kQ4kCols);
            for (int c = c_lo; c < c_hi; ++c) {
                const int g = c >> 5;
                const float sc = sr * static_cast<float>(s8[g * kQ4kRows + r]);
                const float mn = mr * static_cast<float>(m8[g * kQ4kRows + r]);
                const uint8_t q = (qs[static_cast<size_t>(c) * (kQ4kRows / 2) + byte_idx] >> shift) & 0x0FU;
                dst_row[cb * kQ4kCols + c - k0] = f32_to_bf16(static_cast<float>(q) * sc + mn);
            }
        }
    }
}

/// \brief Pure-scalar dequantizer for one row `raw_row` of a d1_acc16q::reorder Q4_K tensor into bf16 [Din].
inline void dequant_q4k_reordered_row_bf16(const uint8_t* w_q4k,
                                           uint32_t Din,
                                           uint32_t raw_row,
                                           uint16_t* dst_row) {
    dequant_q4k_reordered_submatrix_bf16(w_q4k, Din, dst_row, static_cast<int>(Din),
                                         static_cast<int>(raw_row), 0, 1, static_cast<int>(Din), 0);
}

/// \brief Exact d1 attention mask predicate covering sliding causal, bidirectional (ng=0),
/// set mask (tree=false), and tree mask (tree=true).
inline bool d1_attn_allows(int q, int k, const AttnMask& m) {
    if (k < 0 || k >= m.n) return false;
    if (m.sliding) {
        return q < m.n && k <= q && (q - k) < m.window;
    }
    if (!m.has_set) {
        return q < m.n && k <= q;
    }
    if (m.ng == 0) {
        // Vision bidirectional mode: every query slot sees all real keys [0, m.n).
        return true;
    }
    if (q < 0 || q >= m.n) return false;
    const int S = m.e[0];
    if (m.tree) {
        if (q < S) return k <= q;
        for (int g = 1; g <= m.ng; ++g) {
            if (q >= m.e[g - 1] && q < m.e[g]) {
                return k < S || (k >= m.e[g - 1] && k <= q);
            }
        }
        return k <= q;
    }
    // Set mask: state sees all real tokens; every token sees state; question sees itself.
    if (q < S || k < S) return true;
    for (int g = 1; g <= m.ng; ++g) {
        if (q >= m.e[g - 1] && q < m.e[g]) {
            return k >= m.e[g - 1] && k < m.e[g];
        }
    }
    return k >= m.e[m.ng];
}

/// \brief Pure-scalar reference attention for 16Q / 4KV / DH=128 (scale = 1/sqrt(128)).
inline void d1_attention_scalar(uint16_t* o,
                                const uint16_t* q,
                                const uint16_t* k,
                                const uint16_t* v,
                                int Lq,
                                int Lk,
                                const AttnMask& mask) {
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 4;
    constexpr int kDH = 128;
    constexpr int kGroup = kHeads / kKvHeads;
    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

    const int active_k = std::min(Lk, mask.n);
    const int active_q = (mask.has_set && mask.ng == 0) ? Lq : std::min(Lq, mask.n);
    std::vector<float> scores(static_cast<size_t>(std::max(1, active_k)));

    for (int qi = 0; qi < Lq; ++qi) {
        uint16_t* orow = o + static_cast<size_t>(qi) * kHeads * kDH;
        if (qi >= active_q) {
            std::memset(orow, 0, static_cast<size_t>(kHeads * kDH) * sizeof(uint16_t));
            continue;
        }
        const uint16_t* qrow = q + static_cast<size_t>(qi) * kHeads * kDH;
        for (int h = 0; h < kHeads; ++h) {
            const int kv_h = h / kGroup;
            const uint16_t* qh = qrow + static_cast<size_t>(h) * kDH;
            float mx = -3.4e38f;
            int count = 0;
            bool nonfinite = false;
            for (int ki = 0; ki < active_k; ++ki) {
                if (!d1_attn_allows(qi, ki, mask)) {
                    scores[static_cast<size_t>(ki)] = 0.0f;
                    continue;
                }
                const uint16_t* kh = k + (static_cast<size_t>(ki) * kKvHeads + static_cast<size_t>(kv_h)) * kDH;
                float dot = 0.0f;
                for (int d = 0; d < kDH; ++d) {
                    dot += bf16_to_f32(qh[d]) * bf16_to_f32(kh[d]);
                }
                const float s = dot * kScale;
                if (!d1_is_finite_f32(s)) {
                    nonfinite = true;
                    break;
                }
                scores[static_cast<size_t>(ki)] = s;
                if (count == 0 || s > mx) mx = s;
                ++count;
            }
            uint16_t* oh = orow + static_cast<size_t>(h) * kDH;
            if (count == 0 || nonfinite || !d1_is_finite_f32(mx)) {
                std::memset(oh, 0, static_cast<size_t>(kDH) * sizeof(uint16_t));
                continue;
            }
            float sum = 0.0f;
            for (int ki = 0; ki < active_k; ++ki) {
                if (!d1_attn_allows(qi, ki, mask)) {
                    scores[static_cast<size_t>(ki)] = 0.0f;
                } else {
                    const float p = std::exp(scores[static_cast<size_t>(ki)] - mx);
                    scores[static_cast<size_t>(ki)] = p;
                    sum += p;
                }
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            float acc[kDH] = {};
            for (int ki = 0; ki < active_k; ++ki) {
                const float p = scores[static_cast<size_t>(ki)] * inv_sum;
                if (p == 0.0f) continue;
                const uint16_t* vh = v + (static_cast<size_t>(ki) * kKvHeads + static_cast<size_t>(kv_h)) * kDH;
                for (int d = 0; d < kDH; ++d) {
                    acc[d] += p * bf16_to_f32(vh[d]);
                }
            }
            for (int d = 0; d < kDH; ++d) {
                oh[d] = f32_to_bf16(acc[d]);
            }
        }
    }
}

#ifndef FLM_D1_AIE2_HELPERS_ONLY

class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, uint32_t max_k = 10752, uint32_t max_n = 21504);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    /// \brief Execute a d1_acc16 BFP16-tiled matmul on AIE2 (act: 0=none, 2=tanh-GELU, 5=GLU->bf16 hid).
    void mm_w16(void* y_dst,
                const uint8_t* x_src,
                const uint8_t* w_w16,
                uint32_t rows,
                uint32_t Din,
                uint32_t Dout,
                int act,
                bool x_hid);

    /// \brief Execute a d1_acc16q Q4_K matmul on AIE2 (act: 0=none, 5=GLU->bf16 hid).
    void mm_q4k(void* y_dst,
                const uint8_t* x_src,
                const uint8_t* w_q4k,
                uint32_t rows,
                uint32_t Din,
                uint32_t Dout,
                int act,
                bool x_hid);

    /// \brief Execute exact d1 16Q/4KV DH=128 attention (sliding / bidirectional / set / tree).
    void attention(uint16_t* o,
                   const uint16_t* q,
                   const uint16_t* k,
                   const uint16_t* v,
                   int Lq,
                   int Lk,
                   const AttnMask& mask);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // FLM_D1_AIE2_HELPERS_ONLY

}  // namespace flm::d1_aie2
