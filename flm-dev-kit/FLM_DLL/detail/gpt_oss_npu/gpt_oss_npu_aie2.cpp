// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4_1/MXFP4 hybrid adapter for gpt_oss_npu.

#include "gpt_oss_npu_aie2.hpp"
#include "gpt_oss_params.hpp"

#include "modules/aie2_gemm.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "npu_utils/npu_utils.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace flm::gpt_oss_aie2 {

namespace {

std::mutex g_registry_mtx;
std::vector<Aie2Bridge*> g_live_bridges;

int parse_env_int(const char* name, int fallback, int lo, int hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s) return fallback;
    return static_cast<int>(std::clamp<long>(v, lo, hi));
}

inline __m512 load_bf16_as_f32_512(const uint16_t* p) {
    const __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m512i v32 = _mm512_cvtepu16_epi32(v16);
    return _mm512_castsi512_ps(_mm512_slli_epi32(v32, 16));
}

inline __m256i f32_to_bf16_rne_512(__m512 v) {
#if defined(__AVX512BF16__)
    return reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(v));
#else
    const __m512i u   = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rnd = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    const __m512i shr = _mm512_srli_epi32(rnd, 16);
    const __mmask16 nan_mask = _mm512_cmpgt_epu32_mask(
        _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF)),
        _mm512_set1_epi32(0x7F800000));
    const __m512i nan_q = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x0040));
    const __m512i res   = _mm512_mask_blend_epi32(nan_mask, shr, nan_q);
    return _mm512_cvtepi32_epi16(res);
#endif
}

inline float bf16_dot_bf16(const uint16_t* a, const uint16_t* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(load_bf16_as_f32_512(a + i), load_bf16_as_f32_512(b + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += bf16_to_f32_scalar(a[i]) * bf16_to_f32_scalar(b[i]);
    return s;
}

void rms_norm_rows_padded(uint16_t* dst,
                          int dst_stride,
                          const uint16_t* src,
                          int src_stride,
                          const uint16_t* w,
                          int L,
                          int D_real,
                          float eps) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const uint16_t* sr = src + static_cast<size_t>(l) * src_stride;
        uint16_t* dr       = dst + static_cast<size_t>(l) * dst_stride;
        const float inv    = 1.0f / std::sqrt(bf16_dot_bf16(sr, sr, D_real) / static_cast<float>(D_real) + eps);
        const __m512 inv_v = _mm512_set1_ps(inv);
        int i = 0;
        for (; i + 16 <= D_real; i += 16) {
            const __m512 y = _mm512_mul_ps(_mm512_mul_ps(load_bf16_as_f32_512(w + i), load_bf16_as_f32_512(sr + i)), inv_v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + i), f32_to_bf16_rne_512(y));
        }
        for (; i < D_real; ++i) {
            dr[i] = f32_to_bf16_rne(bf16_to_f32_scalar(w[i]) * bf16_to_f32_scalar(sr[i]) * inv);
        }
        if (dst_stride > D_real) {
            std::memset(dr + D_real, 0, static_cast<size_t>(dst_stride - D_real) * sizeof(uint16_t));
        }
    }
}

void add_bias_rows_bf16(uint16_t* y, int ldy, const uint16_t* bias, int L, int N) {
    if (!bias) return;
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        uint16_t* row = y + static_cast<size_t>(l) * ldy;
        int n = 0;
        for (; n + 16 <= N; n += 16) {
            const __m512 v = _mm512_add_ps(load_bf16_as_f32_512(row + n), load_bf16_as_f32_512(bias + n));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + n), f32_to_bf16_rne_512(v));
        }
        for (; n < N; ++n) {
            row[n] = f32_to_bf16_rne(bf16_to_f32_scalar(row[n]) + bf16_to_f32_scalar(bias[n]));
        }
    }
}

/// \brief AVX-512 host Q4_1 (32x128, parallel_size=16) matmul: y[L, ldy] (N_real cols) = x[L, ldx] @ W^T + bias.
void q41_host_matmul(uint16_t* y,
                     int ldy,
                     const uint16_t* x,
                     int ldx,
                     const uint8_t* w_base,
                     const uint16_t* bias,
                     int L,
                     int K_pad,
                     int N_pad,
                     int N_real,
                     int vblocks) {
    const int bpr      = K_pad / kQCols;
    const int row_blks = (N_real + kQRows - 1) / kQRows;
    const int threads  = flm::q4nx::host_threads();

    // Pre-convert x[L, K_pad] to FP32 once for clean FMA inner loops
    static thread_local std::vector<float> xf;
    const size_t xf_need = static_cast<size_t>(L) * K_pad;
    if (xf.size() < xf_need) xf.resize(xf_need);
    float* const xf_ptr = xf.data();
    for (int l = 0; l < L; ++l) {
        const uint16_t* xr = x + static_cast<size_t>(l) * ldx;
        float* xf_row      = xf_ptr + static_cast<size_t>(l) * K_pad;
        int k = 0;
        for (; k + 16 <= K_pad; k += 16) {
            _mm512_storeu_ps(xf_row + k, load_bf16_as_f32_512(xr + k));
        }
        for (; k < K_pad; ++k) xf_row[k] = bf16_to_f32_scalar(xr[k]);
    }

    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    #pragma omp parallel num_threads(threads)
    {
        static thread_local std::vector<float> acc;
        const size_t acc_need = static_cast<size_t>(L) * kQRows;
        if (acc.size() < acc_need) acc.resize(acc_need);
        #pragma omp for schedule(static)
        for (int rb = 0; rb < row_blks; ++rb) {
            const int n0 = rb * kQRows;
            const int nr = std::min(kQRows, N_real - n0);
            std::fill_n(acc.data(), acc_need, 0.0f);
            if (bias) {
                for (int l = 0; l < L; ++l) {
                    for (int r = 0; r < nr; ++r) {
                        acc[static_cast<size_t>(l) * kQRows + r] = bf16_to_f32_scalar(bias[n0 + r]);
                    }
                }
            }

            for (int cb = 0; cb < bpr; ++cb) {
                const uint8_t* blk = w_base + q41_block_offset(rb, cb, bpr, vblocks);
                const auto* d_u16  = reinterpret_cast<const uint16_t*>(blk);
                const auto* m_u16  = reinterpret_cast<const uint16_t*>(blk + 256);
                const uint8_t* qs  = blk + 512;

                for (int g = 0; g < kQGroups; ++g) {
                    const __m512 d0 = load_bf16_as_f32_512(d_u16 + g * kQRows);
                    const __m512 d1 = load_bf16_as_f32_512(d_u16 + g * kQRows + 16);
                    const __m512 m0 = load_bf16_as_f32_512(m_u16 + g * kQRows);
                    const __m512 m1 = load_bf16_as_f32_512(m_u16 + g * kQRows + 16);

                    for (int l = 0; l < L; ++l) {
                        const float* x_grp = xf_ptr + static_cast<size_t>(l) * K_pad + cb * kQCols + g * 32;
                        __m512 g0 = _mm512_setzero_ps();
                        __m512 g1 = _mm512_setzero_ps();
                        float x_sum = 0.0f;

                        for (int ci = 0; ci < 32; ++ci) {
                            const float xv = x_grp[ci];
                            x_sum += xv;
                            const __m512 vxv = _mm512_set1_ps(xv);
                            const int c      = g * 32 + ci;

                            // Plane 0 (rows 0..15): 8 bytes at qs[c * 8]
                            const __m128i b0  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + c * 8));
                            const __m128i lo0 = _mm_and_si128(b0, mask_lo);
                            const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), mask_lo);
                            const __m512  q0  = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo0, hi0)));
                            g0 = _mm512_fmadd_ps(vxv, q0, g0);

                            // Plane 1 (rows 16..31): 8 bytes at qs[(128 + c) * 8]
                            const __m128i b1  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + (kQCols + c) * 8));
                            const __m128i lo1 = _mm_and_si128(b1, mask_lo);
                            const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), mask_lo);
                            const __m512  q1  = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo1, hi1)));
                            g1 = _mm512_fmadd_ps(vxv, q1, g1);
                        }

                        const __m512 vxs = _mm512_set1_ps(x_sum);
                        float* ar        = acc.data() + static_cast<size_t>(l) * kQRows;
                        __m512 a0        = _mm512_loadu_ps(ar);
                        __m512 a1        = _mm512_loadu_ps(ar + 16);
                        a0 = _mm512_fmadd_ps(d0, g0, _mm512_fmadd_ps(m0, vxs, a0));
                        a1 = _mm512_fmadd_ps(d1, g1, _mm512_fmadd_ps(m1, vxs, a1));
                        _mm512_storeu_ps(ar, a0);
                        _mm512_storeu_ps(ar + 16, a1);
                    }
                }
            }

            for (int l = 0; l < L; ++l) {
                const float* ar = acc.data() + static_cast<size_t>(l) * kQRows;
                uint16_t* yr    = y + static_cast<size_t>(l) * ldy + n0;
                if (nr == kQRows) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr),      f32_to_bf16_rne_512(_mm512_loadu_ps(ar)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + 16), f32_to_bf16_rne_512(_mm512_loadu_ps(ar + 16)));
                } else {
                    for (int r = 0; r < nr; ++r) yr[r] = f32_to_bf16_rne(ar[r]);
                }
            }
        }
    }
    (void)N_pad;
}

/// \brief AVX-512 host MXFP4 (32x128, parallel_size=16, even/odd split) expert matmul.
void mxfp4_host_matmul(uint16_t* y,
                       int ldy,
                       const uint16_t* x,
                       int ldx,
                       const uint8_t* layer_base,
                       int expert_id,
                       int proj_kind,
                       const uint16_t* bias,
                       int L,
                       int K_pad,
                       int N_pad,
                       int N_real) {
    const int bpr      = K_pad / kQCols;
    const int nrb      = N_pad / kQRows;
    const int row_blks = (N_real + kQRows - 1) / kQRows;
    const int threads  = flm::q4nx::host_threads();

    static thread_local std::vector<float> xf;
    const size_t xf_need = static_cast<size_t>(L) * K_pad;
    if (xf.size() < xf_need) xf.resize(xf_need);
    float* const xf_ptr = xf.data();
    for (int l = 0; l < L; ++l) {
        const uint16_t* xr = x + static_cast<size_t>(l) * ldx;
        float* xf_row      = xf_ptr + static_cast<size_t>(l) * K_pad;
        int k = 0;
        for (; k + 16 <= K_pad; k += 16) {
            _mm512_storeu_ps(xf_row + k, load_bf16_as_f32_512(xr + k));
        }
        for (; k < K_pad; ++k) xf_row[k] = bf16_to_f32_scalar(xr[k]);
    }

    const __m512 lut = _mm512_loadu_ps(kMxfp4Lut2x);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    #pragma omp parallel num_threads(threads)
    {
        static thread_local std::vector<float> acc;
        const size_t acc_need = static_cast<size_t>(L) * kQRows;
        if (acc.size() < acc_need) acc.resize(acc_need);
        #pragma omp for schedule(static)
        for (int rb = 0; rb < row_blks; ++rb) {
            const int n0 = rb * kQRows;
            const int nr = std::min(kQRows, N_real - n0);
            std::fill_n(acc.data(), acc_need, 0.0f);
            if (bias) {
                for (int l = 0; l < L; ++l) {
                    for (int r = 0; r < nr; ++r) {
                        acc[static_cast<size_t>(l) * kQRows + r] = bf16_to_f32_scalar(bias[n0 + r]);
                    }
                }
            }

            for (int cb = 0; cb < bpr; ++cb) {
                const uint8_t* blk = layer_base +
                    mxfp4_expert_block_offset(expert_id, proj_kind, rb, cb, bpr, nrb);
                const uint8_t* qs = blk + 512;

                for (int g = 0; g < kQGroups; ++g) {
                    alignas(64) float sc[kQRows];
                    for (int r = 0; r < kQRows; ++r) {
                        sc[r] = mxfp4_scale_half_f32(blk[g * kQRows + r]);
                    }
                    const __m512 sc0 = _mm512_load_ps(sc);
                    const __m512 sc1 = _mm512_load_ps(sc + 16);

                    for (int l = 0; l < L; ++l) {
                        const float* x_grp = xf_ptr + static_cast<size_t>(l) * K_pad + cb * kQCols + g * 32;
                    __m512 g0 = _mm512_setzero_ps();
                    __m512 g1 = _mm512_setzero_ps();

                    for (int k_pair = 0; k_pair < 16; ++k_pair) {
                        const int bc       = g * 16 + k_pair;
                        const __m512 xa    = _mm512_set1_ps(x_grp[2 * k_pair]);
                        const __m512 xb    = _mm512_set1_ps(x_grp[2 * k_pair + 1]);

                        // Plane 0 (rows 0..15): 16 bytes -> bytes 0..7 = even col, bytes 8..15 = odd col
                        const uint8_t* p0  = qs + bc * 16;
                        const __m128i b0a  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0));
                        const __m128i b0b  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0 + 8));
                        const __m512i i0a  = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(b0a, mask_lo),
                                                                                    _mm_and_si128(_mm_srli_epi16(b0a, 4), mask_lo)));
                        const __m512i i0b  = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(b0b, mask_lo),
                                                                                    _mm_and_si128(_mm_srli_epi16(b0b, 4), mask_lo)));
                        g0 = _mm512_fmadd_ps(xa, _mm512_permutexvar_ps(i0a, lut), g0);
                        g0 = _mm512_fmadd_ps(xb, _mm512_permutexvar_ps(i0b, lut), g0);

                        // Plane 1 (rows 16..31)
                        const uint8_t* p1  = qs + (64 + bc) * 16;
                        const __m128i b1a  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1));
                        const __m128i b1b  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1 + 8));
                        const __m512i i1a  = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(b1a, mask_lo),
                                                                                    _mm_and_si128(_mm_srli_epi16(b1a, 4), mask_lo)));
                        const __m512i i1b  = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(b1b, mask_lo),
                                                                                    _mm_and_si128(_mm_srli_epi16(b1b, 4), mask_lo)));
                        g1 = _mm512_fmadd_ps(xa, _mm512_permutexvar_ps(i1a, lut), g1);
                        g1 = _mm512_fmadd_ps(xb, _mm512_permutexvar_ps(i1b, lut), g1);
                    }

                    float* ar = acc.data() + static_cast<size_t>(l) * kQRows;
                    _mm512_storeu_ps(ar,      _mm512_fmadd_ps(sc0, g0, _mm512_loadu_ps(ar)));
                    _mm512_storeu_ps(ar + 16, _mm512_fmadd_ps(sc1, g1, _mm512_loadu_ps(ar + 16)));
                }
            }
        }

            for (int l = 0; l < L; ++l) {
                const float* ar = acc.data() + static_cast<size_t>(l) * kQRows;
                uint16_t* yr    = y + static_cast<size_t>(l) * ldy + n0;
                if (nr == kQRows) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr),      f32_to_bf16_rne_512(_mm512_loadu_ps(ar)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + 16), f32_to_bf16_rne_512(_mm512_loadu_ps(ar + 16)));
                } else {
                    for (int r = 0; r < nr; ++r) yr[r] = f32_to_bf16_rne(ar[r]);
                }
            }
        }
    }
}

void apply_yarn_rope(uint16_t* x, int L, int num_heads, int head_dim,
                     const float* rope_cos_ptr, const float* rope_sin_ptr) {
    const int half    = head_dim / 2;
    const int stride  = num_heads * head_dim;
    const int threads = flm::q4nx::host_threads();

    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const float* cos_v = rope_cos_ptr + static_cast<size_t>(l) * half;
        const float* sin_v = rope_sin_ptr + static_cast<size_t>(l) * half;
        uint16_t* row = x + static_cast<size_t>(l) * stride;
        for (int h = 0; h < num_heads; ++h) {
            uint16_t* xl = row + h * head_dim;
            uint16_t* xr = xl + half;
            for (int i = 0; i < half; i += 16) {
                const __m512 L_v  = load_bf16_as_f32_512(xl + i);
                const __m512 R_v  = load_bf16_as_f32_512(xr + i);
                const __m512 C_v  = _mm512_loadu_ps(cos_v + i);
                const __m512 S_v  = _mm512_loadu_ps(sin_v + i);
                const __m512 newL = _mm512_fmsub_ps(L_v, C_v, _mm512_mul_ps(R_v, S_v));
                const __m512 newR = _mm512_fmadd_ps(L_v, S_v, _mm512_mul_ps(R_v, C_v));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xl + i), f32_to_bf16_rne_512(newL));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xr + i), f32_to_bf16_rne_512(newR));
            }
        }
    }
}

void gqa_with_sinks_and_window(uint16_t* attn_out,
                               const uint16_t* q_buf,
                               const uint16_t* k_buf,
                               const uint16_t* v_buf,
                               const uint16_t* sinks,
                               int L,
                               int L_begin,
                               int key_base_pos,
                               int num_q_heads,
                               int num_kv_heads,
                               int head_dim,
                               int window_size,
                               const uint16_t* k03_global,
                               const uint16_t* k47_global,
                               const uint16_t* v03_global,
                               const uint16_t* v47_global,
                               bool use_linear_kv) {
    const int groups  = num_q_heads / num_kv_heads;
    const int dq      = num_q_heads * head_dim;
    const int dk      = num_kv_heads * head_dim;
    const int half_dk = dk / 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int threads = flm::q4nx::host_threads();

    #pragma omp parallel num_threads(threads)
    {
        static thread_local std::vector<float> scores;
        alignas(64) float acc[64];

        #pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < L * num_q_heads; ++task) {
            const int l   = task / num_q_heads;
            const int h   = task % num_q_heads;
            const int kvh = h / groups;
            const int pos = L_begin + l;
            const int k_start = (window_size > 0) ? std::max(0, pos - window_size + 1) : 0;
            const int k_len   = pos - k_start + 1;
            if (static_cast<int>(scores.size()) < k_len) scores.resize(static_cast<size_t>(k_len));

            const uint16_t* qh = q_buf + static_cast<size_t>(l) * dq + h * head_dim;
            const float sink_v = bf16_to_f32_scalar(sinks[h]);
            float mx           = sink_v;

            for (int ki = 0; ki < k_len; ++ki) {
                const int kpos = k_start + ki;
                const uint16_t* kh;
                if (use_linear_kv) {
                    kh = k_buf + static_cast<size_t>(kpos - key_base_pos) * dk + kvh * head_dim;
                } else {
                    kh = (kvh < 4)
                             ? (k03_global + static_cast<size_t>(kpos) * half_dk + kvh * head_dim)
                             : (k47_global + static_cast<size_t>(kpos) * half_dk + (kvh - 4) * head_dim);
                }
                const float sc = bf16_dot_bf16(qh, kh, head_dim) * scale;
                scores[static_cast<size_t>(ki)] = sc;
                if (sc > mx) mx = sc;
            }

            float sum = std::exp(sink_v - mx);
            int ki = 0;
#if FLM_Q4NX_HAS_AVX512
            const __m512 mx_v = _mm512_set1_ps(mx);
            __m512 sv = _mm512_setzero_ps();
            for (; ki + 16 <= k_len; ki += 16) {
                const __m512 ev = flm::q4nx::exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores.data() + ki), mx_v));
                _mm512_storeu_ps(scores.data() + ki, ev);
                sv = _mm512_add_ps(sv, ev);
            }
            sum += _mm512_reduce_add_ps(sv);
#endif
            for (; ki < k_len; ++ki) {
                const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
                scores[static_cast<size_t>(ki)] = e;
                sum += e;
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

            std::memset(acc, 0, sizeof(float) * head_dim);
            for (int ki = 0; ki < k_len; ++ki) {
                const float p = scores[static_cast<size_t>(ki)] * inv;
                if (p == 0.0f) continue;
                const int kpos = k_start + ki;
                const uint16_t* vh;
                if (use_linear_kv) {
                    vh = v_buf + static_cast<size_t>(kpos - key_base_pos) * dk + kvh * head_dim;
                } else {
                    vh = (kvh < 4)
                             ? (v03_global + static_cast<size_t>(kpos) * half_dk + kvh * head_dim)
                             : (v47_global + static_cast<size_t>(kpos) * half_dk + (kvh - 4) * head_dim);
                }
                const __m512 vp = _mm512_set1_ps(p);
                for (int d = 0; d < head_dim; d += 16) {
                    _mm512_store_ps(acc + d, _mm512_fmadd_ps(vp, load_bf16_as_f32_512(vh + d), _mm512_load_ps(acc + d)));
                }
            }

            uint16_t* oh = attn_out + static_cast<size_t>(l) * dq + h * head_dim;
            for (int d = 0; d < head_dim; d += 16) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d), f32_to_bf16_rne_512(_mm512_load_ps(acc + d)));
            }
        }
    }
}

}  // namespace

struct Aie2Bridge::Impl {
    std::unique_ptr<flm::aie2::GemmEngine> gemm;
    int prefill_min = 16;
    bool profile    = false;

    void q41_mm(uint16_t* y,
                int ldy,
                const uint16_t* x,
                int ldx,
                const uint8_t* w_base,
                const uint16_t* bias,
                int L,
                int K_pad,
                int N_pad,
                int N_real,
                int vblocks) {
        if (L <= 0 || K_pad <= 0 || N_real <= 0) return;
        if (gemm && gemm->ready() && L >= prefill_min) {
            const flm::aie2::TileBFillerStrided filler =
                [w_base, K_pad, N_pad, vblocks](
                    uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_q41_32x128_submatrix_bf16(
                        w_base, K_pad, N_pad, vblocks, dst, dst_stride, n0, k0, n_valid, k_valid);
                };
            if (gemm->gemm_bf16_tiled(L, K_pad, N_real, x, ldx, y, ldy, filler)) {
                if (bias) add_bias_rows_bf16(y, ldy, bias, L, N_real);
                return;
            }
        }
        q41_host_matmul(y, ldy, x, ldx, w_base, bias, L, K_pad, N_pad, N_real, vblocks);
    }

    void mxfp4_mm(uint16_t* y,
                  int ldy,
                  const uint16_t* x,
                  int ldx,
                  const uint8_t* layer_base,
                  int expert_id,
                  int proj_kind,
                  const uint16_t* bias,
                  int L,
                  int K_pad,
                  int N_pad,
                  int N_real) {
        if (L <= 0 || K_pad <= 0 || N_real <= 0) return;
        if (gemm && gemm->ready() && L >= prefill_min) {
            const flm::aie2::TileBFillerStrided filler =
                [layer_base, expert_id, proj_kind, K_pad, N_pad](
                    uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_mxfp4_32x128_submatrix_bf16(
                        layer_base, expert_id, proj_kind, K_pad, N_pad, dst, dst_stride, n0, k0, n_valid, k_valid);
                };
            if (gemm->gemm_bf16_tiled(L, K_pad, N_real, x, ldx, y, ldy, filler)) {
                if (bias) add_bias_rows_bf16(y, ldy, bias, L, N_real);
                return;
            }
        }
        mxfp4_host_matmul(y, ldy, x, ldx, layer_base, expert_id, proj_kind, bias, L, K_pad, N_pad, N_real);
    }
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path)
    : impl_(std::make_unique<Impl>()) {
    impl_->prefill_min = parse_env_int("VELOCE_GPT_OSS_AIE2_PREFILL_MIN", 16, 1, 65536);
    impl_->profile     = (std::getenv("VELOCE_AIE2_PROFILE") != nullptr) ||
                         (std::getenv("VELOCE_GPT_OSS_AIE2_PROFILE") != nullptr);

    if (npu && npu->get_device()) {
        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(exec_path);
        auto engine                   = std::make_unique<flm::aie2::GemmEngine>();
        if (engine->init(npu->get_device(), overlay_dir, /*verbose=*/false, 4096, 4096)) {
            impl_->gemm = std::move(engine);
        }
    }

    std::lock_guard<std::mutex> lock(g_registry_mtx);
    g_live_bridges.push_back(this);
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lock(g_registry_mtx);
    auto it = std::find(g_live_bridges.begin(), g_live_bridges.end(), this);
    if (it != g_live_bridges.end()) {
        g_live_bridges.erase(it);
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->gemm && impl_->gemm->ready();
}

void Aie2Bridge::forward_layers(bf16* x_seq,
                                int L,
                                int L_begin,
                                const std::vector<LayerWeightsView>& layers,
                                int router_D_padded,
                                size_t K03_off,
                                size_t K47_off,
                                size_t V03_off,
                                size_t V47_off,
                                size_t s_K03_off,
                                size_t s_K47_off,
                                size_t s_V03_off,
                                size_t s_V47_off,
                                const float* inv_freq) {
    if (L <= 0 || layers.empty()) return;

    constexpr int D_real   = static_cast<int>(GPTOSS_HIDDEN_SIZE);              // 2880
    constexpr int D_pad    = static_cast<int>(D_PADDED_Q4NX_COL);               // 2944
    constexpr int O_pad    = static_cast<int>(D_ATTEN_O_PADDED_MVM_SIZE);       // 3072
    constexpr int I_pad    = static_cast<int>(INTERMEDIATE_PADDED_FOUR_Q4NX_ROW); // 2944
    constexpr int dq       = static_cast<int>(GPTOSS_DQ);                       // 4096
    constexpr int dk       = static_cast<int>(GPTOSS_DK);                       // 512
    constexpr int dv       = static_cast<int>(GPTOSS_DV);                       // 512
    constexpr int half_dk  = dk / 2;                                            // 256
    constexpr int half_dv  = dv / 2;                                            // 256
    constexpr int n_exp    = static_cast<int>(NUM_OF_EXPERT);                   // 32
    constexpr int top_k    = static_cast<int>(TOP_K);                           // 4

    auto* x_u16 = reinterpret_cast<uint16_t*>(x_seq);

    static thread_local std::vector<uint16_t> x_norm, q_buf, k_buf, v_buf, attn_out, o_buf;
    static thread_local std::vector<float>    mlp_acc;
    static thread_local std::vector<uint16_t> slide_k, slide_v, exp_x, exp_g, exp_u, exp_d;
    auto ensure_u16 = [](std::vector<uint16_t>& b, size_t n) { if (b.size() < n) b.resize(n); };
    ensure_u16(x_norm, static_cast<size_t>(L) * D_pad);
    ensure_u16(q_buf, static_cast<size_t>(L) * dq);
    ensure_u16(k_buf, static_cast<size_t>(L) * dk);
    ensure_u16(v_buf, static_cast<size_t>(L) * dv);
    ensure_u16(attn_out, static_cast<size_t>(L) * dq);
    ensure_u16(o_buf, static_cast<size_t>(L) * D_real);
    if (mlp_acc.size() < static_cast<size_t>(L) * D_real) mlp_acc.resize(static_cast<size_t>(L) * D_real);

    static thread_local std::vector<float> rope_cos, rope_sin;
    flm::q4nx::fill_rope_tables(rope_cos, rope_sin, inv_freq, static_cast<int>(GPTOSS_HEAD_DIM) / 2,
                                L_begin, L, GPTOSS_ROPE_SCALING);

    const int threads = flm::q4nx::host_threads();

    for (size_t li = 0; li < layers.size(); ++li) {
        const LayerWeightsView& lw = layers[li];
        const uint8_t* rb          = lw.rms_o_bias_weights;

        const auto* q_bias      = reinterpret_cast<const uint16_t*>(rb);
        const auto* k_bias      = reinterpret_cast<const uint16_t*>(rb + dq * sizeof(uint16_t));
        const auto* v_bias      = reinterpret_cast<const uint16_t*>(rb + (dq + dk) * sizeof(uint16_t));
        const auto* pre_rms     = reinterpret_cast<const uint16_t*>(rb + rms_o_bias_offset_in_byte);
        const auto* o_bias      = pre_rms + D_real;
        const auto* post_rms    = pre_rms + 2 * D_real;
        const uint8_t* w_q      = rb + qkv_weight_offset_in_byte;
        const uint8_t* w_k      = w_q + Q_WEIGHT_BYTE;
        const uint8_t* w_v      = w_k + K_WEIGHT_BYTE;
        const uint8_t* w_o      = w_v + V_WEIGHT_BYTE;

        // 1. Pre-attention RMSNorm + zero pad to D_pad (2944)
        rms_norm_rows_padded(x_norm.data(), D_pad, x_u16, D_real, pre_rms, L, D_real, GPTOSS_RMS_NORM_EP);

        // 2. Q, K, V Q4_1 projections (vblocks=4) + bias
        impl_->q41_mm(q_buf.data(), dq, x_norm.data(), D_pad, w_q, q_bias, L, D_pad, dq, dq, 4);
        impl_->q41_mm(k_buf.data(), dk, x_norm.data(), D_pad, w_k, k_bias, L, D_pad, dk, dk, 4);
        impl_->q41_mm(v_buf.data(), dv, x_norm.data(), D_pad, w_v, v_bias, L, D_pad, dv, dv, 4);

        // 3. YaRN RoPE on Q and K (using precomputed per-chunk tables)
        apply_yarn_rope(q_buf.data(), L, NUM_ATTN_HEADS, static_cast<int>(GPTOSS_HEAD_DIM), rope_cos.data(), rope_sin.data());
        apply_yarn_rope(k_buf.data(), L, NUM_KV_HEADS,   static_cast<int>(GPTOSS_HEAD_DIM), rope_cos.data(), rope_sin.data());

        // 4. KV cache update + Causal GQA with Attention Sinks & Sliding Window
        auto* kv_u16 = reinterpret_cast<uint16_t*>(lw.kv_cache);
        if (lw.is_sliding) {
            const int hist_start = std::max(0, L_begin - SLIDING_WINDOW);
            const int hist_len   = L_begin - hist_start;
            const int total_keys = hist_len + L;
            const size_t need_sk = static_cast<size_t>(total_keys) * dk;
            const size_t need_sv = static_cast<size_t>(total_keys) * dv;
            if (slide_k.size() < need_sk) slide_k.resize(need_sk);
            if (slide_v.size() < need_sv) slide_v.resize(need_sv);

            const uint16_t* sk03 = kv_u16 + s_K03_off;
            const uint16_t* sk47 = kv_u16 + s_K47_off;
            const uint16_t* sv03 = kv_u16 + s_V03_off;
            const uint16_t* sv47 = kv_u16 + s_V47_off;

            for (int i = 0; i < hist_len; ++i) {
                const int ring = (hist_start + i) % SLIDING_WINDOW;
                uint16_t* kd   = slide_k.data() + static_cast<size_t>(i) * dk;
                uint16_t* vd   = slide_v.data() + static_cast<size_t>(i) * dv;
                std::memcpy(kd,           sk03 + static_cast<size_t>(ring) * half_dk, half_dk * sizeof(uint16_t));
                std::memcpy(kd + half_dk, sk47 + static_cast<size_t>(ring) * half_dk, half_dk * sizeof(uint16_t));
                std::memcpy(vd,           sv03 + static_cast<size_t>(ring) * half_dv, half_dv * sizeof(uint16_t));
                std::memcpy(vd + half_dv, sv47 + static_cast<size_t>(ring) * half_dv, half_dv * sizeof(uint16_t));
            }
            std::memcpy(slide_k.data() + static_cast<size_t>(hist_len) * dk, k_buf.data(), static_cast<size_t>(L) * dk * sizeof(uint16_t));
            std::memcpy(slide_v.data() + static_cast<size_t>(hist_len) * dv, v_buf.data(), static_cast<size_t>(L) * dv * sizeof(uint16_t));

            // Update persistent 128-slot ring buffer with new tokens
            uint16_t* dk03 = kv_u16 + s_K03_off;
            uint16_t* dk47 = kv_u16 + s_K47_off;
            uint16_t* dv03 = kv_u16 + s_V03_off;
            uint16_t* dv47 = kv_u16 + s_V47_off;
            const int write_start = std::max(0, L - SLIDING_WINDOW);
            for (int t = write_start; t < L; ++t) {
                const int ring     = (L_begin + t) % SLIDING_WINDOW;
                const uint16_t* ks = k_buf.data() + static_cast<size_t>(t) * dk;
                const uint16_t* vs = v_buf.data() + static_cast<size_t>(t) * dv;
                std::memcpy(dk03 + static_cast<size_t>(ring) * half_dk, ks,           half_dk * sizeof(uint16_t));
                std::memcpy(dk47 + static_cast<size_t>(ring) * half_dk, ks + half_dk, half_dk * sizeof(uint16_t));
                std::memcpy(dv03 + static_cast<size_t>(ring) * half_dv, vs,           half_dv * sizeof(uint16_t));
                std::memcpy(dv47 + static_cast<size_t>(ring) * half_dv, vs + half_dv, half_dv * sizeof(uint16_t));
            }

            gqa_with_sinks_and_window(
                attn_out.data(), q_buf.data(), slide_k.data(), slide_v.data(),
                reinterpret_cast<const uint16_t*>(lw.host_sink),
                L, L_begin, hist_start, NUM_ATTN_HEADS, NUM_KV_HEADS,
                static_cast<int>(GPTOSS_HEAD_DIM), SLIDING_WINDOW,
                nullptr, nullptr, nullptr, nullptr, /*use_linear_kv=*/true);
        } else {
            uint16_t* dk03 = kv_u16 + K03_off;
            uint16_t* dk47 = kv_u16 + K47_off;
            uint16_t* dv03 = kv_u16 + V03_off;
            uint16_t* dv47 = kv_u16 + V47_off;
            for (int t = 0; t < L; ++t) {
                const size_t pos   = static_cast<size_t>(L_begin + t);
                const uint16_t* ks = k_buf.data() + static_cast<size_t>(t) * dk;
                const uint16_t* vs = v_buf.data() + static_cast<size_t>(t) * dv;
                std::memcpy(dk03 + pos * half_dk, ks,           half_dk * sizeof(uint16_t));
                std::memcpy(dk47 + pos * half_dk, ks + half_dk, half_dk * sizeof(uint16_t));
                std::memcpy(dv03 + pos * half_dv, vs,           half_dv * sizeof(uint16_t));
                std::memcpy(dv47 + pos * half_dv, vs + half_dv, half_dv * sizeof(uint16_t));
            }

            gqa_with_sinks_and_window(
                attn_out.data(), q_buf.data(), nullptr, nullptr,
                reinterpret_cast<const uint16_t*>(lw.host_sink),
                L, L_begin, 0, NUM_ATTN_HEADS, NUM_KV_HEADS,
                static_cast<int>(GPTOSS_HEAD_DIM), /*window_size=*/0,
                dk03, dk47, dv03, dv47, /*use_linear_kv=*/false);
        }

        // 5. O projection (Q4_1, vblocks=4) + bias + residual add
        impl_->q41_mm(o_buf.data(), D_real, attn_out.data(), dq, w_o, o_bias, L, dq, O_pad, D_real, 4);
        #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
        for (int l = 0; l < L; ++l) {
            uint16_t* xr       = x_u16 + static_cast<size_t>(l) * D_real;
            const uint16_t* or_ = o_buf.data() + static_cast<size_t>(l) * D_real;
            int d = 0;
            for (; d + 16 <= D_real; d += 16) {
                const __m512 s = _mm512_add_ps(load_bf16_as_f32_512(xr + d), load_bf16_as_f32_512(or_ + d));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xr + d), f32_to_bf16_rne_512(s));
            }
            for (; d < D_real; ++d) xr[d] = f32_to_bf16_rne(bf16_to_f32_scalar(xr[d]) + bf16_to_f32_scalar(or_[d]));
        }

        // 6. Post-attention RMSNorm + zero pad to D_pad (2944)
        rms_norm_rows_padded(x_norm.data(), D_pad, x_u16, D_real, post_rms, L, D_real, GPTOSS_RMS_NORM_EP);

        // 7. Router: top-4 of 32 experts with softmax over top-4 logits
        const auto* rw = reinterpret_cast<const uint16_t*>(lw.host_router_weight);
        const auto* rbi = reinterpret_cast<const uint16_t*>(lw.host_router_bias);
        std::array<std::vector<std::pair<int, float>>, n_exp> expert_tokens;
        for (int l = 0; l < L; ++l) {
            const uint16_t* xn = x_norm.data() + static_cast<size_t>(l) * D_pad;
            std::array<std::pair<float, int>, n_exp> scores;
            for (int e = 0; e < n_exp; ++e) {
                const float s = bf16_dot_bf16(xn, rw + static_cast<size_t>(e) * router_D_padded, D_real) +
                                bf16_to_f32_scalar(rbi[e]);
                scores[static_cast<size_t>(e)] = {s, e};
            }
            std::partial_sort(scores.begin(), scores.begin() + top_k, scores.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            const float mx = scores[0].first;
            float w_top[top_k];
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                w_top[k] = std::exp(scores[static_cast<size_t>(k)].first - mx);
                sum += w_top[k];
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int k = 0; k < top_k; ++k) {
                expert_tokens[static_cast<size_t>(scores[static_cast<size_t>(k)].second)]
                    .emplace_back(l, w_top[k] * inv);
            }
        }

        // 8. MXFP4 MoE experts + GPT-OSS QuickGELU-GLU + weighted accumulation
        std::memset(mlp_acc.data(), 0, static_cast<size_t>(L) * D_real * sizeof(float));
        const auto* gate_b_all = reinterpret_cast<const uint16_t*>(lw.host_gate_bias);
        const auto* up_b_all   = reinterpret_cast<const uint16_t*>(lw.host_up_bias);
        const auto* down_b_all = reinterpret_cast<const uint16_t*>(lw.host_down_bias);

        for (int e = 0; e < n_exp; ++e) {
            const auto& toks = expert_tokens[static_cast<size_t>(e)];
            const int le     = static_cast<int>(toks.size());
            if (le == 0) continue;

            const size_t need_x = static_cast<size_t>(le) * D_pad;
            const size_t need_d = static_cast<size_t>(le) * D_real;
            if (exp_x.size() < need_x) exp_x.resize(need_x);
            if (exp_g.size() < need_x) exp_g.resize(need_x);
            if (exp_u.size() < need_x) exp_u.resize(need_x);
            if (exp_d.size() < need_d) exp_d.resize(need_d);

            for (int i = 0; i < le; ++i) {
                const int tok_idx = toks[static_cast<size_t>(i)].first;
                std::memcpy(exp_x.data() + static_cast<size_t>(i) * D_pad,
                            x_norm.data() + static_cast<size_t>(tok_idx) * D_pad,
                            D_pad * sizeof(uint16_t));
            }

            const uint16_t* gb = gate_b_all + static_cast<size_t>(e) * I_pad;
            const uint16_t* ub = up_b_all   + static_cast<size_t>(e) * I_pad;
            const uint16_t* db = down_b_all + static_cast<size_t>(e) * I_pad;

            impl_->mxfp4_mm(exp_g.data(), D_pad, exp_x.data(), D_pad, lw.proj_weights, e, /*gate=*/0, gb, le, D_pad, I_pad, D_real);
            impl_->mxfp4_mm(exp_u.data(), D_pad, exp_x.data(), D_pad, lw.proj_weights, e, /*up=*/1,   ub, le, D_pad, I_pad, D_real);

            #pragma omp parallel for num_threads(threads) schedule(static) if (le >= 4)
            for (int i = 0; i < le; ++i) {
                uint16_t* gr       = exp_g.data() + static_cast<size_t>(i) * D_pad;
                const uint16_t* ur = exp_u.data() + static_cast<size_t>(i) * D_pad;
                for (int d = 0; d < D_real; ++d) {
                    gr[d] = f32_to_bf16_rne(gpt_oss_swiglu_scalar(bf16_to_f32_scalar(gr[d]),
                                                                  bf16_to_f32_scalar(ur[d])));
                }
                if (D_pad > D_real) {
                    std::memset(gr + D_real, 0, static_cast<size_t>(D_pad - D_real) * sizeof(uint16_t));
                }
            }

            impl_->mxfp4_mm(exp_d.data(), D_real, exp_g.data(), D_pad, lw.proj_weights, e, /*down=*/2, db, le, I_pad, D_pad, D_real);

            for (int i = 0; i < le; ++i) {
                const int tok_idx  = toks[static_cast<size_t>(i)].first;
                const float w_tok  = toks[static_cast<size_t>(i)].second;
                const __m512 vw    = _mm512_set1_ps(w_tok);
                float* acc_row     = mlp_acc.data() + static_cast<size_t>(tok_idx) * D_real;
                const uint16_t* dr = exp_d.data() + static_cast<size_t>(i) * D_real;
                int d = 0;
                for (; d + 16 <= D_real; d += 16) {
                    _mm512_storeu_ps(acc_row + d, _mm512_fmadd_ps(vw, load_bf16_as_f32_512(dr + d), _mm512_loadu_ps(acc_row + d)));
                }
                for (; d < D_real; ++d) acc_row[d] += w_tok * bf16_to_f32_scalar(dr[d]);
            }
        }

        // Residual add of MoE output into x_u16
        #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
        for (int l = 0; l < L; ++l) {
            uint16_t* xr    = x_u16 + static_cast<size_t>(l) * D_real;
            const float* ar = mlp_acc.data() + static_cast<size_t>(l) * D_real;
            int d = 0;
            for (; d + 16 <= D_real; d += 16) {
                const __m512 s = _mm512_add_ps(load_bf16_as_f32_512(xr + d), _mm512_loadu_ps(ar + d));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xr + d), f32_to_bf16_rne_512(s));
            }
            for (; d < D_real; ++d) xr[d] = f32_to_bf16_rne(bf16_to_f32_scalar(xr[d]) + ar[d]);
        }
    }
}

void Aie2Bridge::compute_logits(bf16* logits_out,
                                const bf16* x_last,
                                const bf16* final_rms_weight,
                                const uint8_t* w_lm_head) {
    constexpr int D_real    = static_cast<int>(GPTOSS_HIDDEN_SIZE);
    constexpr int D_pad     = static_cast<int>(D_PADDED_Q4NX_COL);
    constexpr int V_real    = static_cast<int>(VOCAB_SIZE);
    constexpr int V_pad     = static_cast<int>(VOCAB_SIZE_PADDED);

    std::vector<uint16_t> x_norm(static_cast<size_t>(D_pad), 0);
    rms_norm_rows_padded(x_norm.data(), D_pad,
                         reinterpret_cast<const uint16_t*>(x_last), D_real,
                         reinterpret_cast<const uint16_t*>(final_rms_weight),
                         1, D_real, GPTOSS_RMS_NORM_EP);

    q41_host_matmul(reinterpret_cast<uint16_t*>(logits_out), V_pad,
                    x_norm.data(), D_pad, w_lm_head, /*bias=*/nullptr,
                    1, D_pad, V_pad, V_real, /*vblocks=*/2);
}

void Aie2Bridge::flush_profile() {
    if (!impl_ || !impl_->profile || !impl_->gemm) return;
    const auto st = impl_->gemm->stats_snapshot();
    if (st.calls == 0) return;
    const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
    std::fprintf(stderr,
                 "[gpt-oss-aie2-profile] npu_calls=%llu dispatches=%llu npu_ms=%.1f "
                 "(wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                 static_cast<unsigned long long>(st.calls),
                 static_cast<unsigned long long>(st.dispatches),
                 st.total_ms, st.wait_ms, st.prep_ms, gflops);
    std::fflush(stderr);
    impl_->gemm->reset_stats();
}

}  // namespace flm::gpt_oss_aie2

extern "C" void gpt_oss_npu_flush_profile() {
    std::lock_guard<std::mutex> lock(flm::gpt_oss_aie2::g_registry_mtx);
    for (auto* bridge : flm::gpt_oss_aie2::g_live_bridges) {
        if (bridge) bridge->flush_profile();
    }
}
