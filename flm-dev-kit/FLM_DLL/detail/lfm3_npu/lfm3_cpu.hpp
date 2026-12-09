// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __LFM3_CPU_HPP__
#define __LFM3_CPU_HPP__
/// \file lfm3_cpu.hpp
/// \brief Host (CPU) primitives for LFM3, delegating shared Q4NX AVX-512 kernels to modules/aie2_q4nx_host.hpp.
///
/// Keeps LFM3-specific rounding (two-step bf16 RMSNorm and dense attention-gate projection) while sharing
/// all Q4NX block dequantization, fused matvec, fused SwiGLU, RoPE, and SIMD vector helpers with the other
/// AIE2 engines.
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
    __m512 svec = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16));
        svec = _mm512_fmadd_ps(xf, xf, svec);
    }
    ss = _mm512_reduce_add_ps(svec);
#endif
    for (; i < n; i++) {
        const float v = bf2f(x[i]);
        ss += v * v;
    }
    const float r = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512 rv = _mm512_set1_ps(r);
    for (; i + 16 <= n; i += 16) {
        __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16));
        __m256i nb = f2bf_512(_mm512_mul_ps(xf, rv));
        __m512 nf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(nb), 16));
        __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wb), 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), f2bf_512(_mm512_mul_ps(wf, nf)));
    }
#endif
    for (; i < n; i++) {
        const uint16_t normed = f2bf(bf2f(x[i]) * r);
        y[i] = f2bf(bf2f(w[i]) * bf2f(normed));
    }
}

} // namespace lfm3_cpu

#endif
