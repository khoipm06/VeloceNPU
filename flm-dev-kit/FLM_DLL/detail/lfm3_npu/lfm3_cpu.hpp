// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __LFM3_CPU_HPP__
#define __LFM3_CPU_HPP__
/// \file lfm3_cpu.hpp
/// \brief Host (CPU) primitives for LFM3, delegating shared Q4NX AVX-512 kernels to modules/aie2_q4nx_host.hpp.
///
/// Keeps LFM3-specific rounding (two-step bf16 RMSNorm, fused residual post-norm, and dense attention-gate
/// projection) while sharing all Q4NX block dequantization, fused matvec, fused SwiGLU, RoPE, and SIMD vector
/// helpers with the other AIE2 engines.
#ifdef FLM_LFM3_CPU_STANDALONE
#ifndef FLM_Q4NX_HOST_STANDALONE
#define FLM_Q4NX_HOST_STANDALONE 1
#endif
#endif

#include "modules/aie2_q4nx_host.hpp"

namespace lfm3_cpu {

using flm::q4nx::bf2f;
using flm::q4nx::f2bf;
#ifndef FLM_LFM3_CPU_STANDALONE
using flm::q4nx::u16p;
#endif
using flm::q4nx::host_threads;
using flm::q4nx::QB_ROWS;
using flm::q4nx::QB_COLS;
using flm::q4nx::QB_GROUP;
using flm::q4nx::QB_BYTES;
using flm::q4nx::qmat;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
using flm::q4nx::f2bf_512;
using flm::q4nx::transpose_16x16_u16_store;

/// Load 16 bf16 values as fp32.
inline __m512 bf16_to_f32_16(const uint16_t* p) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

/// Round-to-nearest-even 16 fp32 values to bf16, preserving NaN payloads (matches f2bf on normals/infs/NaNs;
/// VCVTNEPS2BF16 flushes denormals to zero).
inline void f32_to_bf16_16(uint16_t* p, __m512 v) {
#ifdef __AVX512BF16__
    __m256bh bh = _mm512_cvtneps_pbh(v);
    std::memcpy(p, &bh, sizeof(bh));
#else
    __m512i u = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
    __mmask16 nan_m = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    __m512i nan_v = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x40));
    rounded = _mm512_mask_mov_epi32(rounded, nan_m, nan_v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm512_cvtepi32_epi16(rounded));
#endif
}

inline __m512 round_bf16_f32_16(__m512 v) {
#ifdef __AVX512BF16__
    __m256bh bh = _mm512_cvtneps_pbh(v);
    __m256i b16;
    std::memcpy(&b16, &bh, sizeof(b16));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16));
#else
    __m512i u = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i rounded = _mm512_and_si512(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb)),
                                       _mm512_set1_epi32(0xFFFF0000u));
    __mmask16 nan_m = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    __m512i nan_v = _mm512_or_si512(_mm512_and_si512(u, _mm512_set1_epi32(0xFFFF0000u)), _mm512_set1_epi32(0x00400000u));
    rounded = _mm512_mask_mov_epi32(rounded, nan_m, nan_v);
    return _mm512_castsi512_ps(rounded);
#endif
}
#endif
using flm::q4nx::dequant_block_row;
using flm::q4nx::dequant_submatrix_bf16;
using flm::q4nx::matmul_vec_fused;
using flm::q4nx::matmul_vec_swiglu_fused;
using flm::q4nx::matmul;
using flm::q4nx::bf16_dot_f32;
using flm::q4nx::bf16_axpy_f32;
using flm::q4nx::residual_add;
using flm::q4nx::sigmoidf;
using flm::q4nx::siluf;
using flm::q4nx::rope_head;

/// y[l][n] = bf16(sum_k x[l][k] * W[n][k]) for a small dense bf16 matrix W[N][K] (the 16-row attention gate)
inline void matmul_dense(uint16_t* y, int ldy, const uint16_t* W, int N, int K, const uint16_t* x, int ldx, int L) {
    flm::q4nx::dense_bf16_matmul(y, ldy, W, K, x, ldx, L, K, N);
}

/// y = bf16(weight * bf16(rmsnorm(x))) over one vector of n elements (y may alias x).
/// Preserves LFM3's two-step bf16 intermediate rounding to match the PyTorch reference.
inline void rms_norm_vec(uint16_t* y, const uint16_t* x, const uint16_t* w, int n, float eps) {
    if (!y || !x || !w || n <= 0) return;
    float ss = 0.0f;
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    __m512 ss0 = _mm512_setzero_ps(), ss1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        __m512 v0 = bf16_to_f32_16(x + i);
        __m512 v1 = bf16_to_f32_16(x + i + 16);
        ss0 = _mm512_fmadd_ps(v0, v0, ss0);
        ss1 = _mm512_fmadd_ps(v1, v1, ss1);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 v0 = bf16_to_f32_16(x + i);
        ss0 = _mm512_fmadd_ps(v0, v0, ss0);
    }
    ss = _mm512_reduce_add_ps(_mm512_add_ps(ss0, ss1));
#endif
    for (; i < n; i++) { const float v = bf2f(x[i]); ss += v * v; }
    const float r = 1.0f / std::sqrt(ss / (float)n + eps);
    i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512 vr = _mm512_set1_ps(r);
    for (; i + 32 <= n; i += 32) {
        __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(x + i), vr));
        __m512 n1 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(x + i + 16), vr));
        f32_to_bf16_16(y + i, _mm512_mul_ps(bf16_to_f32_16(w + i), n0));
        f32_to_bf16_16(y + i + 16, _mm512_mul_ps(bf16_to_f32_16(w + i + 16), n1));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(x + i), vr));
        f32_to_bf16_16(y + i, _mm512_mul_ps(bf16_to_f32_16(w + i), n0));
    }
#endif
    for (; i < n; i++) {
        const uint16_t normed = f2bf(bf2f(x[i]) * r);
        y[i] = f2bf(bf2f(w[i]) * bf2f(normed));
    }
}

/// Parallel RMSNorm across `rows` contiguous rows of width `n`.
inline void rms_norm_rows(uint16_t* y, const uint16_t* x, const uint16_t* w, int rows, int n, float eps) {
    if (!y || !x || !w || rows <= 0 || n <= 0) return;
    #pragma omp parallel for num_threads(host_threads()) schedule(static) if(rows >= 16)
    for (int t = 0; t < rows; t++)
        rms_norm_vec(y + (size_t)t * n, x + (size_t)t * n, w, n, eps);
}

/// Fused post-norm + residual add: res[t] = bf16(res[t] + bf16(w * bf16(rmsnorm(x[t])))) without a temp buffer.
inline void rms_norm_residual_rows(uint16_t* res, const uint16_t* x, const uint16_t* w, int rows, int n, float eps) {
    if (!res || !x || !w || rows <= 0 || n <= 0) return;
    #pragma omp parallel for num_threads(host_threads()) schedule(static) if(rows >= 16)
    for (int t = 0; t < rows; t++) {
        const uint16_t* xr = x + (size_t)t * n;
        uint16_t* rr = res + (size_t)t * n;
        float ss = 0.0f;
        int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        __m512 ss0 = _mm512_setzero_ps(), ss1 = _mm512_setzero_ps();
        for (; i + 32 <= n; i += 32) {
            __m512 v0 = bf16_to_f32_16(xr + i);
            __m512 v1 = bf16_to_f32_16(xr + i + 16);
            ss0 = _mm512_fmadd_ps(v0, v0, ss0);
            ss1 = _mm512_fmadd_ps(v1, v1, ss1);
        }
        for (; i + 16 <= n; i += 16) {
            __m512 v0 = bf16_to_f32_16(xr + i);
            ss0 = _mm512_fmadd_ps(v0, v0, ss0);
        }
        ss = _mm512_reduce_add_ps(_mm512_add_ps(ss0, ss1));
#endif
        for (; i < n; i++) { const float v = bf2f(xr[i]); ss += v * v; }
        const float r = 1.0f / std::sqrt(ss / (float)n + eps);
        i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m512 vr = _mm512_set1_ps(r);
        for (; i + 32 <= n; i += 32) {
            __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(xr + i), vr));
            __m512 n1 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(xr + i + 16), vr));
            __m512 p0 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(w + i), n0));
            __m512 p1 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(w + i + 16), n1));
            f32_to_bf16_16(rr + i, _mm512_add_ps(bf16_to_f32_16(rr + i), p0));
            f32_to_bf16_16(rr + i + 16, _mm512_add_ps(bf16_to_f32_16(rr + i + 16), p1));
        }
        for (; i + 16 <= n; i += 16) {
            __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(xr + i), vr));
            __m512 p0 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(w + i), n0));
            f32_to_bf16_16(rr + i, _mm512_add_ps(bf16_to_f32_16(rr + i), p0));
        }
#endif
        for (; i < n; i++) {
            const uint16_t normed = f2bf(bf2f(xr[i]) * r);
            const uint16_t post = f2bf(bf2f(w[i]) * bf2f(normed));
            rr[i] = f2bf(bf2f(rr[i]) + bf2f(post));
        }
    }
}

/// out[i] = bf16(a[i] * b[i]) over count bf16 elements.
inline void mul_bf16_array(uint16_t* out, const uint16_t* a, const uint16_t* b, size_t count) {
    if (!out || !a || !b || count == 0) return;
    size_t vec_end = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    vec_end = count & ~(size_t)15;
    #pragma omp parallel for num_threads(host_threads()) schedule(static) if(vec_end >= 65536)
    for (long i = 0; i < (long)vec_end; i += 16)
        f32_to_bf16_16(out + i, _mm512_mul_ps(bf16_to_f32_16(a + i), bf16_to_f32_16(b + i)));
#endif
    for (size_t i = vec_end; i < count; i++) out[i] = f2bf(bf2f(a[i]) * bf2f(b[i]));
}

} // namespace lfm3_cpu

#endif
