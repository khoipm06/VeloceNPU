// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __FLM_AIE2_Q4NX_HOST_HPP__
#define __FLM_AIE2_Q4NX_HOST_HPP__

/// \file aie2_q4nx_host.hpp
/// \brief Reusable Q4NX AVX-512 host kernels, GQA/norm/RoPE helpers, host-backed KV state,
///        and 16-core AIE2 linear-projection runner shared across Q4NX-based engines.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifndef FLM_Q4NX_HOST_STANDALONE
#include "typedef.hpp"
#include "buffer.hpp"
#include "utils/kv_rows_state.hpp"
#include "npu_utils/npu_utils.hpp"
#include "modules/aie2_gemm.hpp"
#endif

namespace flm {
namespace q4nx {

inline float bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/// Round FP32 to BF16 (round-to-nearest-even, IEEE NaN-preserving).
inline uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

#ifndef FLM_Q4NX_HOST_STANDALONE
inline uint16_t* u16p(bf16* p) { return reinterpret_cast<uint16_t*>(p); }
inline const uint16_t* u16p(const bf16* p) { return reinterpret_cast<const uint16_t*>(p); }
#endif

/// Physical core count for host kernels (override with FLM_PREFILL_THREADS).
inline int host_threads() {
    static const int nt = [] {
#ifdef _OPENMP
        int n = omp_get_max_threads();
#else
        int n = 1;
#endif
        const int cores = static_cast<int>(std::thread::hardware_concurrency()) / 2;
        if (cores > 0 && n > cores) n = cores;
        if (const char* env = std::getenv("FLM_PREFILL_THREADS")) {
            const int v = std::atoi(env);
            if (v > 0) n = v;
        }
        return n < 1 ? 1 : n;
    }();
    return nt;
}

constexpr int QB_ROWS = 32;
constexpr int QB_COLS = 256;
constexpr int QB_GROUP = 32;
constexpr int QB_BYTES = 5120;

/// \brief Read-only view over a 5120-byte Q4NX block matrix (Q4_0 signed or Q4_1 unsigned).
struct qmat {
    const uint8_t* base = nullptr;
    int rows = 0;          ///< output features N
    int cols = 0;          ///< input features K
    bool is_signed = true; ///< true = Q4_0 signed nibbles (zero mins), false = Q4_1 unsigned nibbles
    int vblocks = 2;       ///< vertical row-block interleave per column block
    int slice_rb = 0;      ///< row blocks per slice (0 = contiguous single slice)
    size_t slice_stride = 0;

    int row_blocks() const { return rows / QB_ROWS; }
    int col_blocks() const { return cols / QB_COLS; }

    const uint8_t* block(int rb, int cb) const {
        const int per_slice = slice_rb ? slice_rb : row_blocks();
        const int s = rb / per_slice;
        const int r = rb % per_slice;
        const size_t idx = static_cast<size_t>(r / vblocks) * vblocks * col_blocks()
                         + static_cast<size_t>(cb) * vblocks
                         + static_cast<size_t>(r % vblocks);
        return base + static_cast<size_t>(s) * slice_stride + idx * QB_BYTES;
    }

    size_t bytes() const {
        return static_cast<size_t>(row_blocks()) * static_cast<size_t>(col_blocks()) * QB_BYTES;
    }
};

/// \brief Infer whether a loaded Q4NX matrix uses signed Q4_0 or unsigned Q4_1 nibbles.
/// Q4_1 stores non-zero min planes and non-negative scales; legacy Q4_0-in-Q4_1 stores an
/// all-zero min plane and signed scales.
inline bool detect_q4_signed(const qmat& m, bool fallback_signed) {
    if (!m.base || m.rows < QB_ROWS || m.cols < QB_COLS) {
        return fallback_signed;
    }
    const int rbs = m.row_blocks();
    const int cbs = m.col_blocks();
    int checked = 0;
    bool saw_neg_scale = false;
    for (int rb = 0; rb < rbs && checked < 64; ++rb) {
        for (int cb = 0; cb < cbs && checked < 64; ++cb, ++checked) {
            const uint8_t* blk = m.block(rb, cb);
            const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* mins = scale + 8 * 32;
            for (int i = 0; i < 8 * 32; ++i) {
                if ((mins[i] & 0x7FFFu) != 0u) {
                    return false; // non-zero min plane => Q4_1 unsigned
                }
                if ((scale[i] & 0x8000u) != 0u && (scale[i] & 0x7FFFu) != 0u) {
                    saw_neg_scale = true;
                }
            }
        }
    }
    if (saw_neg_scale) {
        return true; // all-zero mins + negative scales => Q4_0 signed
    }
    return fallback_signed;
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
inline __m256i f2bf_512(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __mmask16 is_nan = _mm512_cmpgt_epu32_mask(
        _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF)),
        _mm512_set1_epi32(0x7F800000));
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_srli_epi32(
        _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb)), 16);
    const __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x0040));
    return _mm512_cvtepi32_epi16(_mm512_mask_blend_epi32(is_nan, rounded, nan_val));
}

inline void transpose_16x16_u16_store(uint16_t* dst, size_t stride, const __m256i in[16]) {
    __m256i t0[16], t1[16], t2[16];
    for (int k = 0; k < 8; k++) {
        t0[2 * k]     = _mm256_unpacklo_epi16(in[2 * k], in[2 * k + 1]);
        t0[2 * k + 1] = _mm256_unpackhi_epi16(in[2 * k], in[2 * k + 1]);
    }
    for (int q = 0; q < 4; q++) {
        t1[4 * q + 0] = _mm256_unpacklo_epi32(t0[4 * q + 0], t0[4 * q + 2]);
        t1[4 * q + 1] = _mm256_unpackhi_epi32(t0[4 * q + 0], t0[4 * q + 2]);
        t1[4 * q + 2] = _mm256_unpacklo_epi32(t0[4 * q + 1], t0[4 * q + 3]);
        t1[4 * q + 3] = _mm256_unpackhi_epi32(t0[4 * q + 1], t0[4 * q + 3]);
    }
    for (int h = 0; h < 2; h++) {
        for (int b = 0; b < 4; b++) {
            t2[8 * h + 2 * b + 0] = _mm256_unpacklo_epi64(t1[8 * h + b], t1[8 * h + 4 + b]);
            t2[8 * h + 2 * b + 1] = _mm256_unpackhi_epi64(t1[8 * h + b], t1[8 * h + 4 + b]);
        }
    }
    for (int r = 0; r < 8; r++) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(r) * stride),
                            _mm256_permute2x128_si256(t2[r], t2[8 + r], 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(r + 8) * stride),
                            _mm256_permute2x128_si256(t2[r], t2[8 + r], 0x31));
    }
}

inline void dequant_block_row(float* dst, const qmat& m, int rb) {
    const int cbs = m.cols / QB_COLS;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m512i eight = _mm512_set1_epi32(8);
    for (int cb = 0; cb < cbs; cb++) {
        const uint8_t* blk = m.block(rb, cb);
        const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
        const uint16_t* mins = scale + 8 * 32;
        const uint8_t* qs = blk + 1024;
        for (int g = 0; g < 8; g++) {
            __m512 s[2], z[2];
            for (int p = 0; p < 2; p++) {
                __m256i sb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + p * 16));
                __m256i zb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32 + p * 16));
                s[p] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb), 16));
                z[p] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb), 16));
            }
            for (int c = g * QB_GROUP; c < (g + 1) * QB_GROUP; c++) {
                float* out = dst + static_cast<size_t>(cb * QB_COLS + c) * QB_ROWS;
                for (int p = 0; p < 2; p++) {
                    __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + (static_cast<size_t>(p) * QB_COLS + c) * 8));
                    __m128i lo = _mm_and_si128(b8, nib);
                    __m128i hi = _mm_and_si128(_mm_srli_epi16(b8, 4), nib);
                    __m128i rows16 = _mm_unpacklo_epi8(lo, hi);
                    __m512i q = _mm512_cvtepu8_epi32(rows16);
                    if (m.is_signed) {
                        q = _mm512_sub_epi32(_mm512_xor_si512(q, eight), eight);
                    }
                    __m512 w = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q), s[p], z[p]);
                    _mm512_storeu_ps(out + p * 16, w);
                }
            }
        }
    }
}

inline void dequant_submatrix_bf16(uint16_t* dst, const qmat& m, int n0, int k0, int n_tile, int k_tile, int dst_stride = -1) {
    assert(n0 % QB_ROWS == 0 && n_tile % QB_ROWS == 0);
    assert(k0 % QB_COLS == 0 && k_tile % QB_COLS == 0);
    const size_t row_stride = static_cast<size_t>(dst_stride > 0 ? dst_stride : k_tile);
    assert(row_stride >= static_cast<size_t>(k_tile));
    const int rb0 = n0 / QB_ROWS;
    const int rb_cnt = n_tile / QB_ROWS;
    const int cb0 = k0 / QB_COLS;
    const int cb_cnt = k_tile / QB_COLS;

    #pragma omp parallel for num_threads(host_threads()) schedule(static)
    for (int rbi = 0; rbi < rb_cnt; rbi++) {
        const int rb = rb0 + rbi;
        const __m128i nib = _mm_set1_epi8(0x0F);
        const __m512i eight = _mm512_set1_epi32(8);
        __m256i cols_p0[16];
        __m256i cols_p1[16];
        for (int cbi = 0; cbi < cb_cnt; cbi++) {
            const uint8_t* blk = m.block(rb, cb0 + cbi);
            const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* mins = scale + 8 * 32;
            const uint8_t* qs = blk + 1024;
            for (int g = 0; g < 8; g++) {
                __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32));
                __m256i sb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16));
                __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb0), 16));
                __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb1), 16));
                __m256i zb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32));
                __m256i zb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32 + 16));
                __m512 z0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb0), 16));
                __m512 z1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb1), 16));
                for (int half = 0; half < 2; half++) {
                    const int c_base = g * QB_GROUP + half * 16;
                    const uint8_t* qp0 = qs + static_cast<size_t>(c_base) * 8;
                    const uint8_t* qp1 = qp0 + static_cast<size_t>(QB_COLS) * 8;
                    if (m.is_signed) {
                        for (int j = 0; j < 16; j++) {
                            __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp0 + j * 8));
                            __m128i r0 = _mm_unpacklo_epi8(_mm_and_si128(b0, nib), _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
                            __m512i q0 = _mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(r0), eight), eight);
                            cols_p0[j] = f2bf_512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(q0), s0, z0));

                            __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp1 + j * 8));
                            __m128i r1 = _mm_unpacklo_epi8(_mm_and_si128(b1, nib), _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
                            __m512i q1 = _mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(r1), eight), eight);
                            cols_p1[j] = f2bf_512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(q1), s1, z1));
                        }
                    } else {
                        for (int j = 0; j < 16; j++) {
                            __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp0 + j * 8));
                            __m128i r0 = _mm_unpacklo_epi8(_mm_and_si128(b0, nib), _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
                            cols_p0[j] = f2bf_512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0)), s0, z0));

                            __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp1 + j * 8));
                            __m128i r1 = _mm_unpacklo_epi8(_mm_and_si128(b1, nib), _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
                            cols_p1[j] = f2bf_512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1)), s1, z1));
                        }
                    }
                    const size_t col_off = static_cast<size_t>(cbi) * QB_COLS + static_cast<size_t>(c_base);
                    uint16_t* block_dst = dst + static_cast<size_t>(rbi) * QB_ROWS * row_stride + col_off;
                    transpose_16x16_u16_store(block_dst, row_stride, cols_p0);
                    transpose_16x16_u16_store(block_dst + static_cast<size_t>(16) * row_stride, row_stride, cols_p1);
                }
            }
        }
    }
}

inline void matmul_vec_fused(uint16_t* y, const qmat& W, const uint16_t* x) {
    const int K = W.cols;
    const int cbs = K / QB_COLS;
    const int row_blocks = W.rows / QB_ROWS;
    static thread_local std::vector<float> xf;
    if (static_cast<int>(xf.size()) < K) xf.resize(static_cast<size_t>(K));
    for (int k = 0; k < K; k++) xf[k] = bf2f(x[k]);
    const float* xr = xf.data();

    #pragma omp parallel for num_threads(host_threads()) schedule(static)
    for (int rb = 0; rb < row_blocks; rb++) {
        const __m128i nib = _mm_set1_epi8(0x0F);
        const __m512i eight = _mm512_set1_epi32(8);
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        for (int cb = 0; cb < cbs; cb++) {
            const uint8_t* blk = W.block(rb, cb);
            const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* mins = scale + 8 * 32;
            const uint8_t* qs = blk + 1024;
            const float* xb = xr + static_cast<size_t>(cb) * QB_COLS;
            for (int g = 0; g < 8; g++) {
                __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32));
                __m256i sb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16));
                __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb0), 16));
                __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb1), 16));
                __m256i zb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32));
                __m256i zb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32 + 16));
                __m512 z0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb0), 16));
                __m512 z1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb1), 16));

                __m512 ga0 = _mm512_setzero_ps();
                __m512 ga1 = _mm512_setzero_ps();
                float x_gsum = 0.0f;
                const float* xg = xb + g * QB_GROUP;
                const uint8_t* q0 = qs + static_cast<size_t>(g) * QB_GROUP * 8;
                const uint8_t* q1 = q0 + static_cast<size_t>(QB_COLS) * 8;

                if (W.is_signed) {
                    for (int c = 0; c < QB_GROUP; c++) {
                        const float xval = xg[c];
                        x_gsum += xval;
                        const __m512 xv = _mm512_set1_ps(xval);

                        __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + c * 8));
                        __m128i r0 = _mm_unpacklo_epi8(_mm_and_si128(b0, nib), _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
                        __m512i i0 = _mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(r0), eight), eight);
                        ga0 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(i0), ga0);

                        __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + c * 8));
                        __m128i r1 = _mm_unpacklo_epi8(_mm_and_si128(b1, nib), _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
                        __m512i i1 = _mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(r1), eight), eight);
                        ga1 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(i1), ga1);
                    }
                } else {
                    for (int c = 0; c < QB_GROUP; c++) {
                        const float xval = xg[c];
                        x_gsum += xval;
                        const __m512 xv = _mm512_set1_ps(xval);

                        __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + c * 8));
                        __m128i r0 = _mm_unpacklo_epi8(_mm_and_si128(b0, nib), _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
                        ga0 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0)), ga0);

                        __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + c * 8));
                        __m128i r1 = _mm_unpacklo_epi8(_mm_and_si128(b1, nib), _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
                        ga1 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1)), ga1);
                    }
                }

                a0 = _mm512_fmadd_ps(ga0, s0, a0);
                a1 = _mm512_fmadd_ps(ga1, s1, a1);
                const __m512 xgv = _mm512_set1_ps(x_gsum);
                a0 = _mm512_fmadd_ps(xgv, z0, a0);
                a1 = _mm512_fmadd_ps(xgv, z1, a1);
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb) * 32), f2bf_512(a0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb) * 32 + 16), f2bf_512(a1));
    }
}

inline void matmul(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int L) {
    if (L == 1) {
        (void)ldy;
        (void)ldx;
        matmul_vec_fused(y, W, x);
        return;
    }
    const int K = W.cols;
    const int row_blocks = W.rows / QB_ROWS;
    static thread_local std::vector<float> xf;
    const size_t x_need = static_cast<size_t>(L) * static_cast<size_t>(K);
    if (xf.size() < x_need) xf.resize(x_need);
    for (int l = 0; l < L; l++) {
        for (int k = 0; k < K; k++) {
            xf[static_cast<size_t>(l) * K + k] = bf2f(x[static_cast<size_t>(l) * ldx + k]);
        }
    }
    const float* xf_ptr = xf.data();

    #pragma omp parallel num_threads(host_threads())
    {
        static thread_local std::vector<float> dst;
        const size_t dst_need = static_cast<size_t>(K) * QB_ROWS + 16;
        if (dst.size() < dst_need) dst.resize(dst_need);
        #pragma omp for schedule(static)
        for (int rb = 0; rb < row_blocks; rb++) {
            dequant_block_row(dst.data(), W, rb);
            int l = 0;
            for (; l + 4 <= L; l += 4) {
                __m512 a0[4], a1[4];
                for (int j = 0; j < 4; j++) {
                    a0[j] = _mm512_setzero_ps();
                    a1[j] = _mm512_setzero_ps();
                }
                const float* xr[4];
                for (int j = 0; j < 4; j++) xr[j] = &xf_ptr[static_cast<size_t>(l + j) * K];
                for (int k = 0; k < K; k++) {
                    const __m512 w0 = _mm512_loadu_ps(&dst[static_cast<size_t>(k) * QB_ROWS]);
                    const __m512 w1 = _mm512_loadu_ps(&dst[static_cast<size_t>(k) * QB_ROWS + 16]);
                    for (int j = 0; j < 4; j++) {
                        const __m512 xv = _mm512_set1_ps(xr[j][k]);
                        a0[j] = _mm512_fmadd_ps(xv, w0, a0[j]);
                        a1[j] = _mm512_fmadd_ps(xv, w1, a1[j]);
                    }
                }
                for (int j = 0; j < 4; j++) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(l + j) * ldy + rb * 32), f2bf_512(a0[j]));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(l + j) * ldy + rb * 32 + 16), f2bf_512(a1[j]));
                }
            }
            for (; l < L; l++) {
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                const float* xr = &xf_ptr[static_cast<size_t>(l) * K];
                for (int k = 0; k < K; k++) {
                    const __m512 xv = _mm512_set1_ps(xr[k]);
                    a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(&dst[static_cast<size_t>(k) * QB_ROWS]), a0);
                    a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(&dst[static_cast<size_t>(k) * QB_ROWS + 16]), a1);
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(l) * ldy + rb * 32), f2bf_512(a0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(l) * ldy + rb * 32 + 16), f2bf_512(a1));
            }
        }
    }
}
#else
inline void dequant_block_row(float* dst, const qmat& m, int rb) {
    const int cbs = m.cols / QB_COLS;
    for (int cb = 0; cb < cbs; cb++) {
        const uint8_t* blk = m.block(rb, cb);
        const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
        const uint16_t* mins = scale + 8 * 32;
        const uint8_t* qs = blk + 1024;
        for (int g = 0; g < 8; g++) {
            for (int c = g * QB_GROUP; c < (g + 1) * QB_GROUP; c++) {
                float* out = dst + static_cast<size_t>(cb * QB_COLS + c) * QB_ROWS;
                for (int p = 0; p < 2; p++) {
                    const uint8_t* b8 = qs + (static_cast<size_t>(p) * QB_COLS + c) * 8;
                    for (int j = 0; j < 8; j++) {
                        int qlo = b8[j] & 0x0F;
                        int qhi = (b8[j] >> 4) & 0x0F;
                        if (m.is_signed) {
                            qlo = (qlo ^ 8) - 8;
                            qhi = (qhi ^ 8) - 8;
                        }
                        const int r0 = p * 16 + 2 * j;
                        const int r1 = r0 + 1;
                        out[r0] = bf2f(scale[g * 32 + r0]) * static_cast<float>(qlo) + bf2f(mins[g * 32 + r0]);
                        out[r1] = bf2f(scale[g * 32 + r1]) * static_cast<float>(qhi) + bf2f(mins[g * 32 + r1]);
                    }
                }
            }
        }
    }
}

inline void dequant_submatrix_bf16(uint16_t* dst, const qmat& m, int n0, int k0, int n_tile, int k_tile, int dst_stride = -1) {
    assert(n0 % QB_ROWS == 0 && n_tile % QB_ROWS == 0);
    assert(k0 % QB_COLS == 0 && k_tile % QB_COLS == 0);
    const size_t row_stride = static_cast<size_t>(dst_stride > 0 ? dst_stride : k_tile);
    assert(row_stride >= static_cast<size_t>(k_tile));
    const int rb0 = n0 / QB_ROWS;
    const int rb_cnt = n_tile / QB_ROWS;
    const int cb0 = k0 / QB_COLS;
    const int cb_cnt = k_tile / QB_COLS;
    for (int rbi = 0; rbi < rb_cnt; rbi++) {
        for (int cbi = 0; cbi < cb_cnt; cbi++) {
            const uint8_t* blk = m.block(rb0 + rbi, cb0 + cbi);
            const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* mins = scale + 8 * 32;
            const uint8_t* qs = blk + 1024;
            for (int g = 0; g < 8; g++) {
                for (int c = g * QB_GROUP; c < (g + 1) * QB_GROUP; c++) {
                    const size_t col = static_cast<size_t>(cbi) * QB_COLS + static_cast<size_t>(c);
                    for (int p = 0; p < 2; p++) {
                        const uint8_t* b8 = qs + (static_cast<size_t>(p) * QB_COLS + c) * 8;
                        for (int j = 0; j < 8; j++) {
                            int qlo = b8[j] & 0x0F;
                            int qhi = (b8[j] >> 4) & 0x0F;
                            if (m.is_signed) {
                                qlo = (qlo ^ 8) - 8;
                                qhi = (qhi ^ 8) - 8;
                            }
                            const int r0 = p * 16 + 2 * j;
                            const int r1 = r0 + 1;
                            dst[(static_cast<size_t>(rbi) * QB_ROWS + r0) * row_stride + col] =
                                f2bf(bf2f(scale[g * 32 + r0]) * static_cast<float>(qlo) + bf2f(mins[g * 32 + r0]));
                            dst[(static_cast<size_t>(rbi) * QB_ROWS + r1) * row_stride + col] =
                                f2bf(bf2f(scale[g * 32 + r1]) * static_cast<float>(qhi) + bf2f(mins[g * 32 + r1]));
                        }
                    }
                }
            }
        }
    }
}

inline void matmul_vec_fused(uint16_t* y, const qmat& W, const uint16_t* x) {
    const int K = W.cols;
    const int row_blocks = W.rows / QB_ROWS;
    std::vector<float> xf(static_cast<size_t>(K));
    for (int k = 0; k < K; k++) xf[k] = bf2f(x[k]);
    std::vector<float> dst(static_cast<size_t>(K) * QB_ROWS);
    for (int rb = 0; rb < row_blocks; rb++) {
        dequant_block_row(dst.data(), W, rb);
        for (int r = 0; r < QB_ROWS; r++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += xf[k] * dst[static_cast<size_t>(k) * QB_ROWS + r];
            y[static_cast<size_t>(rb) * QB_ROWS + r] = f2bf(acc);
        }
    }
}

inline void matmul(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int L) {
    if (L == 1) {
        matmul_vec_fused(y, W, x);
        return;
    }
    const int K = W.cols;
    const int row_blocks = W.rows / QB_ROWS;
    std::vector<float> dst(static_cast<size_t>(K) * QB_ROWS);
    for (int rb = 0; rb < row_blocks; rb++) {
        dequant_block_row(dst.data(), W, rb);
        for (int l = 0; l < L; l++) {
            for (int r = 0; r < QB_ROWS; r++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) {
                    acc += bf2f(x[static_cast<size_t>(l) * ldx + k]) * dst[static_cast<size_t>(k) * QB_ROWS + r];
                }
                y[static_cast<size_t>(l) * ldy + rb * QB_ROWS + r] = f2bf(acc);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Element-wise, RoPE, and GQA Attention primitives
// ---------------------------------------------------------------------------------------------------------------

inline void rms_norm_vec(uint16_t* y, const uint16_t* x, const uint16_t* w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) {
        const float v = bf2f(x[i]);
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; i++) {
        y[i] = f2bf(bf2f(w[i]) * (bf2f(x[i]) * inv_rms));
    }
}

inline void residual_add(uint16_t* x, const uint16_t* y, size_t count) {
    for (size_t i = 0; i < count; i++) {
        x[i] = f2bf(bf2f(x[i]) + bf2f(y[i]));
    }
}

inline float sigmoidf(float v) {
    if (v <= -88.0f) return 0.0f;
    if (v >= 88.0f) return 1.0f;
    return 1.0f / (1.0f + std::exp(-v));
}
inline float siluf(float v) {
    if (v <= -88.0f) return 0.0f;
    if (v >= 88.0f) return v;
    return v / (1.0f + std::exp(-v));
}

inline void swiglu_bf16(uint16_t* out, const uint16_t* gate, const uint16_t* up, size_t count) {
    #pragma omp parallel for if(count >= 4096) num_threads(host_threads()) schedule(static)
    for (long i = 0; i < static_cast<long>(count); i++) {
        const uint16_t s = f2bf(siluf(bf2f(gate[i])));
        out[i] = f2bf(bf2f(s) * bf2f(up[i]));
    }
}

inline void rope_head(uint16_t* h, const float* cosv, const float* sinv, int dh) {
    const int half = dh / 2;
    for (int i = 0; i < half; i++) {
        const float a = bf2f(h[i]);
        const float b = bf2f(h[i + half]);
        h[i]        = f2bf(a * cosv[i] - b * sinv[i]);
        h[i + half] = f2bf(b * cosv[i] + a * sinv[i]);
    }
}

/// Striped 4-band KV cache element index matching upstream [K03 | K47 | V03 | V47] layout.
inline size_t striped_kv_index(bool is_v,
                               uint32_t kh,
                               uint32_t pos,
                               uint32_t d,
                               uint32_t num_kv_heads,
                               uint32_t DH,
                               size_t K03_off,
                               size_t K47_off,
                               size_t V03_off,
                               size_t V47_off) {
    const uint32_t per_band = num_kv_heads / 2;
    const uint32_t band = kh / per_band;
    const size_t base = is_v ? (band ? V47_off : V03_off) : (band ? K47_off : K03_off);
    return base
         + static_cast<size_t>(pos) * (static_cast<size_t>(per_band) * DH)
         + static_cast<size_t>(kh % per_band) * DH
         + d;
}

/// Causal GQA attention on host reading K/V from a striped 4-band KV cache.
inline void gqa_attention_host(uint16_t* out,
                               const uint16_t* q,
                               const uint16_t* kv,
                               int n,
                               int pos0,
                               uint32_t num_heads,
                               uint32_t num_kv_heads,
                               uint32_t DH,
                               size_t K03_off,
                               size_t K47_off,
                               size_t V03_off,
                               size_t V47_off) {
    const uint32_t DQ = num_heads * DH;
    const uint32_t rep = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    #pragma omp parallel num_threads(host_threads())
    {
        std::vector<float> scores(static_cast<size_t>(pos0 + n));
        std::vector<float> qf(DH);
        std::vector<float> acc(DH);
        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int t = 0; t < n; t++) {
            for (uint32_t hd = 0; hd < num_heads; hd++) {
                const int pos = pos0 + t;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                for (uint32_t d = 0; d < DH; d++) qf[d] = bf2f(qh[d]);

                float mx = -3.4e38f;
                for (int j = 0; j <= pos; j++) {
                    const uint16_t* kj = kv + striped_kv_index(false, kh, static_cast<uint32_t>(j), 0,
                                                               num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    float sc = 0.0f;
                    for (uint32_t d = 0; d < DH; d++) sc += qf[d] * bf2f(kj[d]);
                    sc *= scale;
                    scores[static_cast<size_t>(j)] = sc;
                    if (sc > mx) mx = sc;
                }

                float sum = 0.0f;
                for (int j = 0; j <= pos; j++) {
                    const float e = std::exp(scores[static_cast<size_t>(j)] - mx);
                    scores[static_cast<size_t>(j)] = e;
                    sum += e;
                }
                const float inv_sum = 1.0f / sum;
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int j = 0; j <= pos; j++) {
                    const float p = bf2f(f2bf(scores[static_cast<size_t>(j)] * inv_sum));
                    const uint16_t* vj = kv + striped_kv_index(true, kh, static_cast<uint32_t>(j), 0,
                                                               num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    for (uint32_t d = 0; d < DH; d++) acc[d] += p * bf2f(vj[d]);
                }
                uint16_t* oh = out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                for (uint32_t d = 0; d < DH; d++) oh[d] = f2bf(acc[d]);
            }
        }
    }
}

#ifndef FLM_Q4NX_HOST_STANDALONE
// ---------------------------------------------------------------------------------------------------------------
// Host-backed KV state helpers (for flm_state_api when KV caches live in host RAM on AIE2)
// ---------------------------------------------------------------------------------------------------------------

template <class Caches>
inline void host_kv_zero(Caches& kv_caches, const kv_row_layout& l, size_t from, size_t to,
                         const std::vector<bool>* attn = nullptr) {
    if (!l.valid() || to <= from) return;
    const size_t rows = to - from;
    for (size_t i = 0; i < kv_caches.size(); i++) {
        if (!kv_rows_layer(attn, i)) continue;
        bf16* kv = kv_caches[i].data();
        if (l.striped) {
            const size_t stride = l.stride();
            for (size_t plane : {size_t(0), l.k47, l.v03, l.v47}) {
                std::memset(kv + plane + from * stride, 0, rows * stride * sizeof(bf16));
            }
        } else {
            std::memset(kv + from * l.DK, 0, rows * l.DK * sizeof(bf16));
            std::memset(kv + l.v_offset + from * l.DV, 0, rows * l.DV * sizeof(bf16));
        }
    }
}

template <class Caches>
inline int host_kv_read(hybrid_engine_state& st, Caches& kv_caches, const kv_row_layout& l, int length, int kv_from,
                        int general_token_idx = -1, const std::vector<bool>* attn = nullptr) {
    if (!l.valid()) return -1;
    kv_from = std::clamp(kv_from, 0, length);
    const size_t rows = static_cast<size_t>(length - kv_from);
    const size_t layers = kv_caches.size();
    st.state.assign(layers, buffer<bf16>());
    st.kv_k.resize(layers);
    st.kv_v.resize(layers);
    for (size_t i = 0; i < layers; i++) {
        if (rows == 0 || !kv_rows_layer(attn, i)) {
            st.kv_k[i] = buffer<bf16>();
            st.kv_v[i] = buffer<bf16>();
            continue;
        }
        if (st.kv_k[i].size() != rows * l.DK) st.kv_k[i] = buffer<bf16>(rows * l.DK);
        if (st.kv_v[i].size() != rows * l.DV) st.kv_v[i] = buffer<bf16>(rows * l.DV);
        kv_rows_copy(kv_caches[i].data(), l, static_cast<size_t>(kv_from), rows,
                     st.kv_k[i].data(), st.kv_v[i].data(), true);
    }
    st.filled = true;
    st.context_length = length;
    st.kv_from = kv_from;
    st.general_token_idx = general_token_idx >= 0 ? general_token_idx : length;
    return length;
}

template <class Caches>
inline int host_kv_write(const hybrid_engine_state& st, Caches& kv_caches, const kv_row_layout& l, size_t max_length,
                         const std::vector<bool>* attn = nullptr) {
    if (!kv_rows_fits(st, kv_caches, l, max_length, attn)) return -1;
    const size_t rows = static_cast<size_t>(st.context_length - st.kv_from);
    if (rows == 0) return st.context_length;
    for (size_t i = 0; i < kv_caches.size(); i++) {
        if (!kv_rows_layer(attn, i)) continue;
        kv_rows_copy(kv_caches[i].data(), l, static_cast<size_t>(st.kv_from), rows,
                     const_cast<bf16*>(st.kv_k[i].data()), const_cast<bf16*>(st.kv_v[i].data()), false);
    }
    return st.context_length;
}

// ---------------------------------------------------------------------------------------------------------------
// Unified 16-core AIE2 linear-projection runner for Q4NX engines
// ---------------------------------------------------------------------------------------------------------------

class Aie2LinearRunner {
public:
    bool init(npu_xclbin_manager* npu, const std::string& exec_path, const char* engine_name) {
        std::string mode = "aie2";
        if (const char* e = std::getenv("FLM_AIE2_PREFILL")) mode = e;
        if (const char* e = std::getenv("FLM_AIE2_PREFILL_MIN")) {
            prefill_min_ = std::max(1, std::atoi(e));
        }
        if (const char* e = std::getenv("FLM_AIE2_VERIFY")) verify_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("FLM_AIE2_PROFILE")) profile_ = (std::atoi(e) != 0);

        if (mode == "host" || !npu) {
            header_print("FLM", std::string(engine_name) + ": running prefill and decode on host CPU (FLM_AIE2_PREFILL=host)");
            return false;
        }
        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(exec_path);
        auto eng = std::make_unique<flm::aie2::GemmEngine>();
        if (eng->init(npu->get_device(), overlay_dir, profile_)) {
            engine_ = std::move(eng);
            header_print("FLM", std::string(engine_name) + " prefill: AIE2 16-core BF16->FP32 GEMM ("
                         + std::to_string(engine_->overlay_count()) + " overlays, min_tokens="
                         + std::to_string(prefill_min_) + ")");
            header_print("FLM", std::string(engine_name) + " decode: AIE2 (NPU1) detected, running fused AVX-512 Q4NX host decode");
            return true;
        }
        header_print("FLM", std::string(engine_name) + ": xclbins_aie2 overlays not available in "
                     + overlay_dir + ", running prefill on host");
        return false;
    }

    bool ready() const { return engine_ && engine_->ready(); }

    void begin_prefill() {
        prefill_t0_ = std::chrono::steady_clock::now();
        worst_cosine_ = 1.0;
        verified_count_ = 0;
        if (engine_ && engine_->ready()) {
            engine_->reset_stats();
        }
    }

    void end_prefill(int total_tokens, const char* engine_name) {
        if (!engine_ || !engine_->ready()) return;
        const auto st = engine_->stats_snapshot();
        if (verify_ && verified_count_ > 0) {
            std::fprintf(stderr, "[%s-aie2-verify] summary: projections=%llu worst_cosine=%.8f\n",
                         engine_name,
                         static_cast<unsigned long long>(verified_count_),
                         worst_cosine_);
        }
        if (profile_ && st.calls > 0) {
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - prefill_t0_).count();
            const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
            std::fprintf(stderr,
                         "[%s-aie2-profile] tokens=%d prefill_ms=%.1f npu_calls=%llu dispatches=%llu "
                         "npu_ms=%.1f (wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                         engine_name, total_tokens, wall_ms,
                         static_cast<unsigned long long>(st.calls),
                         static_cast<unsigned long long>(st.dispatches),
                         st.total_ms, st.wait_ms, st.prep_ms, gflops);
        }
    }

    void linear(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int n, const char* tag) {
        if (engine_ && engine_->ready() && n >= prefill_min_ &&
            (W.rows % QB_ROWS) == 0 && (W.cols % QB_COLS) == 0 &&
            engine_->supports_dims(n, W.cols, W.rows)) {
            const bool ok = engine_->gemm_bf16_tiled(
                n, W.cols, W.rows, x, ldx, y, ldy,
                flm::aie2::TileBFillerStrided([&W](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_submatrix_bf16(dst, W, n0, k0, n_valid, k_valid, dst_stride);
                }));
            if (ok) {
                if (verify_) {
                    std::vector<uint16_t> ref(static_cast<size_t>(n) * static_cast<size_t>(W.rows));
                    matmul(ref.data(), W.rows, W, x, ldx, n);
                    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
                    int nf_y = 0, nf_ref = 0, nf_x = 0;
                    for (int r = 0; r < n; r++) {
                        for (int c = 0; c < W.cols; c++) {
                            const uint16_t raw_x = x[static_cast<size_t>(r) * ldx + c];
                            if ((raw_x & 0x7F80u) == 0x7F80u) ++nf_x;
                        }
                        for (int c = 0; c < W.rows; c++) {
                            const uint16_t raw_y = y[static_cast<size_t>(r) * ldy + c];
                            const uint16_t raw_r = ref[static_cast<size_t>(r) * W.rows + c];
                            if ((raw_y & 0x7F80u) == 0x7F80u) ++nf_y;
                            if ((raw_r & 0x7F80u) == 0x7F80u) ++nf_ref;
                            const double a = static_cast<double>(bf2f(raw_y));
                            const double b = static_cast<double>(bf2f(raw_r));
                            dot += a * b;
                            na += a * a;
                            nb += b * b;
                            max_abs = std::max(max_abs, std::fabs(a - b));
                        }
                    }
                    const double denom = std::sqrt(na) * std::sqrt(nb) + 1e-30;
                    const double cos = (nf_y > 0 || nf_ref > 0) ? -1.0 : (dot / denom);
                    worst_cosine_ = std::min(worst_cosine_, cos);
                    verified_count_++;
                    if (cos < 0.9999 || profile_) {
                        std::fprintf(stderr, "[aie2-verify] %s %dx%dx%d: cosine=%.8f max_abs=%.6f",
                                     tag, n, W.cols, W.rows, cos, max_abs);
                        if (nf_x || nf_y || nf_ref || !(cos >= 0.9999)) {
                            std::fprintf(stderr, " (nf_x=%d nf_y=%d nf_ref=%d dot=%g na=%g nb=%g)",
                                         nf_x, nf_y, nf_ref, dot, na, nb);
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
                return;
            }
        }
        matmul(y, ldy, W, x, ldx, n);
    }

private:
    std::unique_ptr<flm::aie2::GemmEngine> engine_;
    int prefill_min_ = 96;
    bool verify_ = false;
    bool profile_ = false;
    double worst_cosine_ = 1.0;
    uint64_t verified_count_ = 0;
    std::chrono::steady_clock::time_point prefill_t0_{};
};
#endif

} // namespace q4nx
} // namespace flm

#endif // __FLM_AIE2_Q4NX_HOST_HPP__
