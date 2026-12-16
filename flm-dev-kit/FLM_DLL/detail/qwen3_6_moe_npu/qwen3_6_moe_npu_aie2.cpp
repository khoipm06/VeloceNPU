// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4_K/Q8_0 hybrid adapter for qwen3_6_moe_npu.

#include "qwen3_6_moe_npu_aie2.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "qwen3_6_moe_model_def.hpp"

#include "modules/aie2_gemm.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/debug_utils.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace flm::qwen3_6_moe_aie2 {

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
    for (; i < n; ++i) s += flm::q4nx::bf2f(a[i]) * flm::q4nx::bf2f(b[i]);
    return s;
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

void silu_inplace_bf16(uint16_t* p, size_t n) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (n >= 8192)
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        const float v = flm::q4nx::bf2f(p[i]);
        p[i] = flm::q4nx::f2bf(v / (1.0f + std::exp(-v)));
    }
}

void rms_norm_rows_bf16(uint16_t* y, const uint16_t* x, const uint16_t* w, int D, int L, float eps = 1e-6f) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const uint16_t* xr = x + static_cast<size_t>(l) * D;
        uint16_t* yr       = y + static_cast<size_t>(l) * D;
        const float inv    = 1.0f / std::sqrt(bf16_dot_bf16(xr, xr, D) / static_cast<float>(D) + eps);
        const __m512 inv_v = _mm512_set1_ps(inv);
        int i = 0;
        for (; i + 16 <= D; i += 16) {
            const __m512 res = _mm512_mul_ps(_mm512_mul_ps(load_bf16_as_f32_512(w + i), load_bf16_as_f32_512(xr + i)), inv_v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + i), f32_to_bf16_rne_512(res));
        }
        for (; i < D; ++i) yr[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(w[i]) * flm::q4nx::bf2f(xr[i]) * inv);
    }
}

void residual_add_bf16(uint16_t* dst, const uint16_t* src, size_t n) {
    const int threads     = flm::q4nx::host_threads();
    const size_t simd_end = n - (n % 16);
    #pragma omp parallel for num_threads(threads) schedule(static) if (n >= 16384)
    for (int64_t i = 0; i < static_cast<int64_t>(simd_end); i += 16) {
        const __m512 s = _mm512_add_ps(load_bf16_as_f32_512(dst + i), load_bf16_as_f32_512(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32_to_bf16_rne_512(s));
    }
    for (size_t i = simd_end; i < n; ++i) {
        dst[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(dst[i]) + flm::q4nx::bf2f(src[i]));
    }
}

void elem_mul_bf16(uint16_t* dst, const uint16_t* a, const uint16_t* b, size_t n) {
    const size_t simd_end = n - (n % 16);
    for (size_t i = 0; i < simd_end; i += 16) {
        const __m512 r = _mm512_mul_ps(load_bf16_as_f32_512(a + i), load_bf16_as_f32_512(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32_to_bf16_rne_512(r));
    }
    for (size_t i = simd_end; i < n; ++i) {
        dst[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(a[i]) * flm::q4nx::bf2f(b[i]));
    }
}

void sigmoid_bf16(uint16_t* dst, const uint16_t* src, size_t n) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (n >= 8192)
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        const float v = flm::q4nx::bf2f(src[i]);
        dst[i] = flm::q4nx::f2bf(1.0f / (1.0f + std::exp(-v)));
    }
}

void mm_col_bf16_to_f32(float* y, const uint16_t* w_col, const uint16_t* x, int M, int K, int N) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (M >= 4)
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = x + static_cast<size_t>(m) * K;
        float* yr          = y + static_cast<size_t>(m) * N;
        std::memset(yr, 0, static_cast<size_t>(N) * sizeof(float));
        for (int k = 0; k < K; ++k) {
            const float xk     = flm::q4nx::bf2f(xr[k]);
            const __m512 vxk   = _mm512_set1_ps(xk);
            const uint16_t* wk = w_col + static_cast<size_t>(k) * N;
            int n = 0;
            for (; n + 16 <= N; n += 16) {
                const __m512 acc = _mm512_fmadd_ps(vxk, load_bf16_as_f32_512(wk + n), _mm512_loadu_ps(yr + n));
                _mm512_storeu_ps(yr + n, acc);
            }
            for (; n < N; ++n) yr[n] += xk * flm::q4nx::bf2f(wk[n]);
        }
    }
}

void gated_norm_head_bf16(uint16_t* x_head, const uint16_t* g_head, const uint16_t* w, int D, float eps = 1e-6f) {
    const float inv    = 1.0f / std::sqrt(bf16_dot_bf16(x_head, x_head, D) / static_cast<float>(D) + eps);
    const __m512 inv_v = _mm512_set1_ps(inv);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const __m512 y = _mm512_mul_ps(_mm512_mul_ps(load_bf16_as_f32_512(x_head + i), load_bf16_as_f32_512(w + i)), inv_v);
        const __m512 r = _mm512_mul_ps(y, load_bf16_as_f32_512(g_head + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_head + i), f32_to_bf16_rne_512(r));
    }
    for (; i < D; ++i) {
        x_head[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(x_head[i]) * flm::q4nx::bf2f(w[i]) * inv * flm::q4nx::bf2f(g_head[i]));
    }
}

void rope_rms_batch_bf16(uint16_t* tensor, int D, const std::vector<int>& input_idx, int L, int num_heads,
                         const uint16_t* rms_w, int RoPE_DIM, int DH, const float* inv_freq) {
    const int half_rope = RoPE_DIM / 2;
    const int threads   = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int ll = 0; ll < L; ++ll) {
        std::vector<float> lc(half_rope), ls(half_rope);
        const int idxs[3] = {input_idx[ll * 3 + 0], input_idx[ll * 3 + 1], input_idx[ll * 3 + 2]};
        int r3 = 0;
        for (int j = 0; j < half_rope; ++j) {
            const float ang = inv_freq[j] * static_cast<float>(idxs[r3]);
            lc[j] = std::cos(ang);
            ls[j] = std::sin(ang);
            r3 = (r3 + 1) % 3;
        }
        uint16_t* xt = tensor + static_cast<size_t>(ll) * D;
        for (int h = 0; h < num_heads; ++h) {
            uint16_t* xh = xt + static_cast<size_t>(h) * DH;
            const float inv    = 1.0f / std::sqrt(bf16_dot_bf16(xh, xh, DH) / static_cast<float>(DH) + 1e-6f);
            const __m512 inv_v = _mm512_set1_ps(inv);
            int i = 0;
            for (; i + 16 <= DH; i += 16) {
                const __m512 y = _mm512_mul_ps(_mm512_mul_ps(load_bf16_as_f32_512(xh + i), load_bf16_as_f32_512(rms_w + i)), inv_v);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xh + i), f32_to_bf16_rne_512(y));
            }
            for (; i < DH; ++i) xh[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(xh[i]) * flm::q4nx::bf2f(rms_w[i]) * inv);
            uint16_t* xl = xh;
            uint16_t* xr = xh + half_rope;
            int j = 0;
            for (; j + 16 <= half_rope; j += 16) {
                const __m512 lv = load_bf16_as_f32_512(xl + j);
                const __m512 rv = load_bf16_as_f32_512(xr + j);
                const __m512 cv = _mm512_loadu_ps(lc.data() + j);
                const __m512 sv = _mm512_loadu_ps(ls.data() + j);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xl + j), f32_to_bf16_rne_512(_mm512_sub_ps(_mm512_mul_ps(lv, cv), _mm512_mul_ps(rv, sv))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xr + j), f32_to_bf16_rne_512(_mm512_add_ps(_mm512_mul_ps(lv, sv), _mm512_mul_ps(rv, cv))));
            }
            for (; j < half_rope; ++j) {
                const float lv = flm::q4nx::bf2f(xl[j]);
                const float rv = flm::q4nx::bf2f(xr[j]);
                xl[j] = flm::q4nx::f2bf(lv * lc[j] - rv * ls[j]);
                xr[j] = flm::q4nx::f2bf(lv * ls[j] + rv * lc[j]);
            }
        }
    }
}

void exp_glu_bf16(uint16_t* dst, const uint16_t* up_gate, int L, int W, int slice_size) {
    const int num_slices   = W / slice_size;
    const int slice_stride = 2 * slice_size;
    const int threads      = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const uint16_t* ugr = up_gate + static_cast<size_t>(l) * W * 2;
        uint16_t* dr        = dst + static_cast<size_t>(l) * W;
        for (int s = 0; s < num_slices; ++s) {
            const uint16_t* up   = ugr + static_cast<size_t>(s) * slice_stride;
            const uint16_t* gate = up + slice_size;
            uint16_t* out        = dr + static_cast<size_t>(s) * slice_size;
            for (int i = 0; i < slice_size; ++i) {
                const float u = flm::q4nx::bf2f(up[i]);
                const float g = flm::q4nx::bf2f(gate[i]);
                out[i] = flm::q4nx::f2bf(u * silu_f32(g));
            }
        }
    }
}

struct MoeTask {
    int expert_id = 0;
    std::vector<int> token_ids;
    std::vector<float> weights;
};

std::vector<MoeTask> route_moe_tasks(const float* scores, int L, int num_experts, int topk) {
    std::vector<std::vector<int>> exp_toks(num_experts);
    std::vector<std::vector<float>> exp_wts(num_experts);
    std::vector<int> idx(num_experts);
    std::vector<float> sel_w(topk);
    for (int l = 0; l < L; ++l) {
        const float* row = scores + static_cast<size_t>(l) * num_experts;
        float smax = row[0];
        for (int e = 1; e < num_experts; ++e) smax = std::max(smax, row[e]);
        float denom = 0.0f;
        for (int e = 0; e < num_experts; ++e) denom += std::exp(row[e] - smax);
        const float inv_d = 1.0f / denom;
        for (int e = 0; e < num_experts; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&](int a, int b) { return row[a] > row[b]; });
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            sel_w[k] = std::exp(row[idx[k]] - smax) * inv_d;
            sum += sel_w[k];
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            const int e = idx[k];
            exp_toks[e].push_back(l);
            exp_wts[e].push_back(flm::q4nx::bf2f(flm::q4nx::f2bf(sel_w[k] * inv)));
        }
    }
    std::vector<MoeTask> tasks;
    for (int e = 0; e < num_experts; ++e) {
        if (exp_toks[e].empty()) continue;
        MoeTask t;
        t.expert_id = e;
        t.token_ids = std::move(exp_toks[e]);
        t.weights   = std::move(exp_wts[e]);
        tasks.push_back(std::move(t));
    }
    return tasks;
}

void q4k_mm_host_avx512(uint16_t* y_bf16,
                        const uint8_t* base,
                        int K,
                        int N,
                        int vblocks,
                        int interleaved_slice_rows,
                        bool is_gate,
                        const uint16_t* x_bf16,
                        int L,
                        bool apply_silu) {
    if (L <= 0 || K <= 0 || N <= 0) return;
    const int bpr      = K / kQ4kCols;
    const int row_blks = N / kQ4kRows;
    const int threads  = flm::q4nx::host_threads();

    std::vector<float> xf(static_cast<size_t>(L) * K);
    for (int l = 0; l < L; ++l) {
        const uint16_t* xr = x_bf16 + static_cast<size_t>(l) * K;
        float* xo          = xf.data() + static_cast<size_t>(l) * K;
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            _mm512_storeu_ps(xo + k, load_bf16_as_f32_512(xr + k));
        }
        for (; k < K; ++k) xo[k] = flm::q4nx::bf2f(xr[k]);
    }

    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    #pragma omp parallel for num_threads(threads) schedule(static) if (row_blks >= 4)
    for (int rb = 0; rb < row_blks; ++rb) {
        for (int l0 = 0; l0 < L; l0 += 4) {
            const int nl = std::min(4, L - l0);
            __m512 acc[4][2];
            for (int t = 0; t < nl; ++t) {
                acc[t][0] = _mm512_setzero_ps();
                acc[t][1] = _mm512_setzero_ps();
            }

            for (int cb = 0; cb < bpr; ++cb) {
                const size_t off = (interleaved_slice_rows > 0)
                                       ? q4k_shexp_interleaved_block_offset(
                                             rb, cb, bpr, interleaved_slice_rows, is_gate, vblocks)
                                       : q4k_block_offset(rb, cb, bpr, vblocks);
                const uint8_t* blk = base + off;
                const uint8_t* s8  = blk;
                const uint8_t* m8  = blk + 256;
                const uint8_t* qs  = blk + 512;
                const uint16_t* S  = reinterpret_cast<const uint16_t*>(blk + 4608);
                const uint16_t* M  = reinterpret_cast<const uint16_t*>(blk + 4672);

                const __m512 vS0 = load_bf16_as_f32_512(S);
                const __m512 vS1 = load_bf16_as_f32_512(S + 16);
                const __m512 vM0 = load_bf16_as_f32_512(M);
                const __m512 vM1 = load_bf16_as_f32_512(M + 16);

                for (int g = 0; g < kQ4kGroups; ++g) {
                    const __m512 sc0 = _mm512_mul_ps(vS0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s8 + g * 32)))));
                    const __m512 sc1 = _mm512_mul_ps(vS1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s8 + g * 32 + 16)))));
                    const __m512 mn0 = _mm512_mul_ps(vM0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(m8 + g * 32)))));
                    const __m512 mn1 = _mm512_mul_ps(vM1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(m8 + g * 32 + 16)))));

                    const int c_base = cb * kQ4kCols + g * 32;
                    __m512 gsum[4][2];
                    float xsum[4] = {};
                    for (int t = 0; t < nl; ++t) {
                        gsum[t][0] = _mm512_setzero_ps();
                        gsum[t][1] = _mm512_setzero_ps();
                    }

                    for (int ci = 0; ci < 32; ++ci) {
                        const uint8_t* qc = qs + (g * 32 + ci) * 16;
                        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc));
                        const __m128i lo  = _mm_and_si128(raw, mask_lo);
                        const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
                        const __m128i q0  = _mm_unpacklo_epi8(lo, hi);
                        const __m128i q1  = _mm_unpackhi_epi8(lo, hi);
                        const __m512 fq0  = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q0));
                        const __m512 fq1  = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q1));

                        const int k = c_base + ci;
                        for (int t = 0; t < nl; ++t) {
                            const float xv = xf[static_cast<size_t>(l0 + t) * K + k];
                            xsum[t] += xv;
                            const __m512 vx = _mm512_set1_ps(xv);
                            gsum[t][0] = _mm512_fmadd_ps(vx, fq0, gsum[t][0]);
                            gsum[t][1] = _mm512_fmadd_ps(vx, fq1, gsum[t][1]);
                        }
                    }

                    for (int t = 0; t < nl; ++t) {
                        const __m512 vxs = _mm512_set1_ps(xsum[t]);
                        acc[t][0] = _mm512_fmadd_ps(sc0, gsum[t][0], _mm512_fmadd_ps(mn0, vxs, acc[t][0]));
                        acc[t][1] = _mm512_fmadd_ps(sc1, gsum[t][1], _mm512_fmadd_ps(mn1, vxs, acc[t][1]));
                    }
                }
            }

            const int n0 = rb * kQ4kRows;
            for (int t = 0; t < nl; ++t) {
                uint16_t* yr = y_bf16 + static_cast<size_t>(l0 + t) * N + n0;
                if (!apply_silu) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr),      f32_to_bf16_rne_512(acc[t][0]));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + 16), f32_to_bf16_rne_512(acc[t][1]));
                } else {
                    alignas(64) float tmp[32];
                    _mm512_store_ps(tmp, acc[t][0]);
                    _mm512_store_ps(tmp + 16, acc[t][1]);
                    for (int r = 0; r < 32; ++r) {
                        yr[r] = flm::q4nx::f2bf(silu_f32(tmp[r]));
                    }
                }
            }
        }
    }
}

void conv1d_silu_l2norm(uint16_t* y,
                        const uint16_t* x,
                        const uint16_t* w,
                        int L,
                        int C,
                        int KS,
                        int qk_heads_total,
                        int qk_dh,
                        float eps = 1e-6f) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        uint16_t* yr = y + static_cast<size_t>(l) * C;
        int c = 0;
        for (; c + 16 <= C; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int t = 0; t < KS; ++t) {
                const __m512 xv = load_bf16_as_f32_512(x + static_cast<size_t>(l + t) * C + c);
                const __m512 wv = load_bf16_as_f32_512(w + static_cast<size_t>(t) * C + c);
                acc = _mm512_fmadd_ps(xv, wv, acc);
            }
            alignas(64) float tmp[16];
            _mm512_store_ps(tmp, acc);
            for (int j = 0; j < 16; ++j) {
                yr[c + j] = flm::q4nx::f2bf(silu_f32(tmp[j]));
            }
        }
        for (; c < C; ++c) {
            float acc = 0.0f;
            for (int t = 0; t < KS; ++t) {
                acc += flm::q4nx::bf2f(x[static_cast<size_t>(l + t) * C + c]) *
                       flm::q4nx::bf2f(w[static_cast<size_t>(t) * C + c]);
            }
            yr[c] = flm::q4nx::f2bf(silu_f32(acc));
        }
        for (int h = 0; h < qk_heads_total; ++h) {
            uint16_t* ph       = yr + static_cast<size_t>(h) * qk_dh;
            const float inv    = 1.0f / std::sqrt(bf16_dot_bf16(ph, ph, qk_dh) + eps);
            const __m512 inv_v = _mm512_set1_ps(inv);
            int d = 0;
            for (; d + 16 <= qk_dh; d += 16) {
                const __m512 v = _mm512_mul_ps(load_bf16_as_f32_512(ph + d), inv_v);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ph + d), f32_to_bf16_rne_512(v));
            }
            for (; d < qk_dh; ++d) {
                ph[d] = flm::q4nx::f2bf(flm::q4nx::bf2f(ph[d]) * inv);
            }
        }
    }
}

void gated_delta_net_host(uint16_t* out,
                          float* S,
                          const uint16_t* qkv,
                          int ld,
                          int q_off,
                          int k_off,
                          int v_off,
                          const float* alpha,
                          const float* beta,
                          int L,
                          int Hqk,
                          int Hv,
                          int DK,
                          int DV) {
    if (L <= 0) return;
    const int groups  = Hv / Hqk;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DK));
    const int threads = flm::q4nx::host_threads();

    if (DV % 16 == 0) {
        const int slabs = DV / 16;
        const int sg    = (slabs % 4 == 0) ? 4 : 1;
        const int units = Hv * (slabs / sg);
        #pragma omp parallel num_threads(threads)
        {
            std::vector<float> qf(static_cast<size_t>(DK));
            std::vector<float> kf(static_cast<size_t>(DK));
            std::vector<float> kf2(static_cast<size_t>(DK));
            #pragma omp for schedule(static)
            for (int u = 0; u < units; ++u) {
                const int hv  = u / (slabs / sg);
                const int vs0 = (u % (slabs / sg)) * sg;
                const int hq  = hv / groups;
                float* Sh     = S + static_cast<size_t>(hv) * DK * DV + static_cast<size_t>(vs0) * 16;

                auto load_qk = [&](int l, float* qdst, float* kdst) {
                    const uint16_t* row = qkv + static_cast<size_t>(l) * ld;
                    const uint16_t* qp  = row + q_off + static_cast<size_t>(hq) * DK;
                    const uint16_t* kp  = row + k_off + static_cast<size_t>(hq) * DK;
                    const __m512 sc     = _mm512_set1_ps(scale);
                    int i = 0;
                    for (; i + 16 <= DK; i += 16) {
                        if (qdst) _mm512_storeu_ps(qdst + i, _mm512_mul_ps(load_bf16_as_f32_512(qp + i), sc));
                        _mm512_storeu_ps(kdst + i, load_bf16_as_f32_512(kp + i));
                    }
                    for (; i < DK; ++i) {
                        if (qdst) qdst[i] = flm::q4nx::bf2f(qp[i]) * scale;
                        kdst[i] = flm::q4nx::bf2f(kp[i]);
                    }
                };

                load_qk(0, qf.data(), kf.data());
                __m512 mem[4];
                {
                    const __m512 a = _mm512_set1_ps(alpha[hv]);
                    for (int j = 0; j < sg; ++j) mem[j] = _mm512_setzero_ps();
                    for (int i = 0; i < DK; ++i) {
                        const __m512 kk = _mm512_set1_ps(kf[i]);
                        float* sp       = Sh + static_cast<size_t>(i) * DV;
                        for (int j = 0; j < sg; ++j) {
                            const __m512 s = _mm512_mul_ps(_mm512_loadu_ps(sp + 16 * j), a);
                            _mm512_storeu_ps(sp + 16 * j, s);
                            mem[j] = _mm512_fmadd_ps(s, kk, mem[j]);
                        }
                    }
                }
                for (int l = 0; l < L; ++l) {
                    const uint16_t* row = qkv + static_cast<size_t>(l) * ld;
                    const uint16_t* vp  = row + v_off + static_cast<size_t>(hv) * DV + static_cast<size_t>(vs0) * 16;
                    const bool more     = (l + 1 < L);
                    const __m512 b      = _mm512_set1_ps(beta[static_cast<size_t>(l) * Hv + hv]);
                    const __m512 a_next = _mm512_set1_ps(more ? alpha[static_cast<size_t>(l + 1) * Hv + hv] : 1.0f);
                    __m512 delta[4];
                    for (int j = 0; j < sg; ++j) {
                        const __m512 vv = load_bf16_as_f32_512(vp + 16 * j);
                        delta[j] = _mm512_mul_ps(b, _mm512_sub_ps(vv, mem[j]));
                    }
                    if (more) load_qk(l + 1, nullptr, kf2.data());
                    __m512 ov[4], next_mem[4];
                    for (int j = 0; j < sg; ++j) {
                        ov[j]       = _mm512_setzero_ps();
                        next_mem[j] = _mm512_setzero_ps();
                    }
                    for (int i = 0; i < DK; ++i) {
                        const __m512 kk  = _mm512_set1_ps(kf[i]);
                        const __m512 qq  = _mm512_set1_ps(qf[i]);
                        const __m512 kk2 = more ? _mm512_set1_ps(kf2[i]) : _mm512_setzero_ps();
                        float* sp        = Sh + static_cast<size_t>(i) * DV;
                        for (int j = 0; j < sg; ++j) {
                            __m512 s = _mm512_fmadd_ps(kk, delta[j], _mm512_loadu_ps(sp + 16 * j));
                            ov[j]    = _mm512_fmadd_ps(qq, s, ov[j]);
                            if (more) {
                                s = _mm512_mul_ps(s, a_next);
                                next_mem[j] = _mm512_fmadd_ps(s, kk2, next_mem[j]);
                            }
                            _mm512_storeu_ps(sp + 16 * j, s);
                        }
                    }
                    uint16_t* op = out + static_cast<size_t>(l) * (Hv * DV) + static_cast<size_t>(hv) * DV +
                                   static_cast<size_t>(vs0) * 16;
                    for (int j = 0; j < sg; ++j) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(op + 16 * j), f32_to_bf16_rne_512(ov[j]));
                    }
                    if (more) {
                        load_qk(l + 1, qf.data(), kf.data());
                        for (int j = 0; j < sg; ++j) mem[j] = next_mem[j];
                    }
                }
            }
        }
        return;
    }

    for (int hv = 0; hv < Hv; ++hv) {
        const int hq = hv / groups;
        float* Sh    = S + static_cast<size_t>(hv) * DK * DV;
        for (int l = 0; l < L; ++l) {
            const uint16_t* row = qkv + static_cast<size_t>(l) * ld;
            const uint16_t* qp  = row + q_off + static_cast<size_t>(hq) * DK;
            const uint16_t* kp  = row + k_off + static_cast<size_t>(hq) * DK;
            const uint16_t* vp  = row + v_off + static_cast<size_t>(hv) * DV;
            const float a       = alpha[static_cast<size_t>(l) * Hv + hv];
            const float b       = beta[static_cast<size_t>(l) * Hv + hv];
            for (int i = 0; i < DK * DV; ++i) Sh[i] *= a;
            std::vector<float> mem(DV, 0.0f);
            for (int i = 0; i < DK; ++i) {
                const float ki = flm::q4nx::bf2f(kp[i]);
                for (int j = 0; j < DV; ++j) mem[j] += Sh[i * DV + j] * ki;
            }
            for (int i = 0; i < DK; ++i) {
                const float ki = flm::q4nx::bf2f(kp[i]);
                for (int j = 0; j < DV; ++j) {
                    Sh[i * DV + j] += ki * b * (flm::q4nx::bf2f(vp[j]) - mem[j]);
                }
            }
            uint16_t* op = out + static_cast<size_t>(l) * (Hv * DV) + static_cast<size_t>(hv) * DV;
            for (int j = 0; j < DV; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < DK; ++i) acc += flm::q4nx::bf2f(qp[i]) * scale * Sh[i * DV + j];
                op[j] = flm::q4nx::f2bf(acc);
            }
        }
    }
}

void causal_gqa_host(uint16_t* out,
                     const uint16_t* q,
                     const uint16_t* k_base,
                     const uint16_t* v_base,
                     int L,
                     int L_begin,
                     int num_heads,
                     int num_kv_heads,
                     int DH) {
    const int DQ       = num_heads * DH;
    const int DK       = num_kv_heads * DH;
    const int kv_group = num_heads / num_kv_heads;
    const float scale  = 1.0f / std::sqrt(static_cast<float>(DH));
    const int threads  = flm::q4nx::host_threads();

    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> scores(static_cast<size_t>(L_begin + L));
        std::vector<float> acc(static_cast<size_t>(DH));
        #pragma omp for schedule(dynamic, 1) collapse(2)
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < num_heads; ++h) {
                const int kvh      = h / kv_group;
                const int kv_len   = L_begin + l + 1;
                const uint16_t* qh = q + static_cast<size_t>(l) * DQ + static_cast<size_t>(h) * DH;
                float smax = -1e30f;
                for (int t = 0; t < kv_len; ++t) {
                    const uint16_t* kh = k_base + static_cast<size_t>(t) * DK + static_cast<size_t>(kvh) * DH;
                    const float s = bf16_dot_bf16(qh, kh, DH) * scale;
                    scores[t] = s;
                    if (s > smax) smax = s;
                }
                float denom = 0.0f;
                for (int t = 0; t < kv_len; ++t) {
                    const float p = std::exp(scores[t] - smax);
                    scores[t] = p;
                    denom += p;
                }
                const float inv = 1.0f / denom;
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int t = 0; t < kv_len; ++t) {
                    const float p = scores[t] * inv;
                    const uint16_t* vh = v_base + static_cast<size_t>(t) * DK + static_cast<size_t>(kvh) * DH;
                    const __m512 vp = _mm512_set1_ps(p);
                    int d = 0;
                    for (; d + 16 <= DH; d += 16) {
                        const __m512 a = _mm512_loadu_ps(acc.data() + d);
                        _mm512_storeu_ps(acc.data() + d, _mm512_fmadd_ps(vp, load_bf16_as_f32_512(vh + d), a));
                    }
                    for (; d < DH; ++d) acc[d] += p * flm::q4nx::bf2f(vh[d]);
                }
                uint16_t* oh = out + static_cast<size_t>(l) * DQ + static_cast<size_t>(h) * DH;
                int d = 0;
                for (; d + 16 <= DH; d += 16) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d),
                                        f32_to_bf16_rne_512(_mm512_loadu_ps(acc.data() + d)));
                }
                for (; d < DH; ++d) oh[d] = flm::q4nx::f2bf(acc[d]);
            }
        }
    }
}

void vision_host_blocked_matmul(uint16_t* y,
                                const uint16_t* x,
                                const uint16_t* w_blocked,
                                int M,
                                int K_pad,
                                int N_pad,
                                int tile_n,
                                int tile_k) {
    const int k_blocks = K_pad / tile_k;
    const int n_blocks = N_pad / tile_n;
    const int threads  = flm::q4nx::host_threads();

    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint16_t> w_row(static_cast<size_t>(K_pad));
        #pragma omp for schedule(static)
        for (int n = 0; n < N_pad; ++n) {
            const int nb = n / tile_n;
            const int rr = n % tile_n;
            for (int kb = 0; kb < k_blocks; ++kb) {
                const uint16_t* src =
                    w_blocked + (static_cast<size_t>(nb) * k_blocks + kb) * tile_n * tile_k +
                    static_cast<size_t>(rr) * tile_k;
                std::memcpy(w_row.data() + static_cast<size_t>(kb) * tile_k, src,
                            static_cast<size_t>(tile_k) * sizeof(uint16_t));
            }
            (void)n_blocks;
            for (int m = 0; m < M; ++m) {
                y[static_cast<size_t>(m) * N_pad + n] =
                    flm::q4nx::f2bf(bf16_dot_bf16(x + static_cast<size_t>(m) * K_pad, w_row.data(), K_pad));
            }
        }
    }
}

void apply_vision_bias_gelu(uint16_t* y, const uint16_t* bias, int M, int N_pad, int N_real, bool do_gelu) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (M >= 4)
    for (int m = 0; m < M; ++m) {
        uint16_t* row = y + static_cast<size_t>(m) * N_pad;
        for (int n = 0; n < N_real; ++n) {
            float v = flm::q4nx::bf2f(row[n]) + flm::q4nx::bf2f(bias[n]);
            if (do_gelu) v = gelu_tanh_f32(v);
            row[n] = flm::q4nx::f2bf(v);
        }
        if (N_pad > N_real) {
            std::memset(row + N_real, 0, static_cast<size_t>(N_pad - N_real) * sizeof(uint16_t));
        }
    }
}

}  // namespace

struct Aie2Bridge::Impl {
    std::unique_ptr<flm::aie2::GemmEngine> gemm;
    int prefill_min = 16;
    int vision_min  = 16;
    bool profile    = false;

    void q4k_mm(uint16_t* y_bf16,
                const uint8_t* base,
                int K,
                int N,
                int vblocks,
                int interleaved_slice_rows,
                bool is_gate,
                const uint16_t* x_bf16,
                int L,
                bool apply_silu) {
        if (L <= 0 || K <= 0 || N <= 0) return;
        if (gemm && gemm->ready() && L >= prefill_min) {
            const flm::aie2::TileBFillerStrided filler =
                [base, K, N, vblocks, interleaved_slice_rows, is_gate](
                    uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_q4k_submatrix_bf16(
                        base, K, N, vblocks, interleaved_slice_rows, is_gate,
                        dst, dst_stride, n0, k0, n_valid, k_valid);
                };
            if (gemm->gemm_bf16_tiled(L, K, N, x_bf16, K, y_bf16, N, filler)) {
                if (apply_silu) silu_inplace_bf16(y_bf16, static_cast<size_t>(L) * N);
                return;
            }
        }
        q4k_mm_host_avx512(y_bf16, base, K, N, vblocks, interleaved_slice_rows, is_gate, x_bf16, L, apply_silu);
    }
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n)
    : impl_(std::make_unique<Impl>()) {
    if (const char* e = std::getenv("FLM_AIE2_PROFILE")) {
        impl_->profile = (std::atoi(e) != 0);
    }
    impl_->prefill_min = parse_env_int("FLM_AIE2_QWEN3_6_MOE_PREFILL_MIN", 16, 1, 4096);
    impl_->vision_min  = parse_env_int("FLM_AIE2_QWEN3_6_MOE_VISION_MIN", 16, 1, 4096);
    const int max_overlays = parse_env_int("FLM_AIE2_QWEN3_6_MOE_MAX_OVERLAYS", 4, 1, 4);

    const bool host_only = [] {
        const char* e = std::getenv("FLM_AIE2_PREFILL");
        return e && std::strcmp(e, "host") == 0;
    }();
    if (!host_only && npu != nullptr) {
        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(exec_path);
        auto eng = std::make_unique<flm::aie2::GemmEngine>();
        if (eng->init(npu->get_device(), overlay_dir, impl_->profile,
                      max_k, max_n, max_overlays, /*prefer_large_first=*/true)) {
            impl_->gemm = std::move(eng);
            header_print("FLM", "qwen3_6_moe_npu: AIE2 16-core BF16->FP32 GEMM ("
                         << impl_->gemm->overlay_count() << " overlays, prefill_min=" << impl_->prefill_min
                         << ", vision_min=" << impl_->vision_min << ")");
        } else {
            header_print("FLM", "qwen3_6_moe_npu: AIE2 overlays unavailable in "
                         << overlay_dir << ", using AVX-512 host");
        }
    }

    std::lock_guard<std::mutex> lock(g_registry_mtx);
    g_live_bridges.push_back(this);
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lock(g_registry_mtx);
    g_live_bridges.erase(std::remove(g_live_bridges.begin(), g_live_bridges.end(), this), g_live_bridges.end());
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->gemm && impl_->gemm->ready();
}

void Aie2Bridge::load_linear_weights_host(qwen3_6_moe_desc& desc,
                                          int layer_idx,
                                          Q4NX& q4nx,
                                          buffer<u8>& proj_weights,
                                          buffer<bf16>& rms_weights,
                                          buffer<bf16>& ssm_weights) {
    constexpr int UP_GATE_OUTDIM_REORDER     = 512;
    constexpr int EXP_UP_GATE_OUTDIM_REORDER = 128;
    auto& wd = static_cast<qwen3_6_moe_linear_layer&>(*desc.weight_desc[desc.lin_idx]);
    u8* w_ptr_begin = proj_weights.data();
    {
        buffer<u8> w;
        q4nx.load_weights(w, wd.linear_attn_qkv.format_name(layer_idx));
        desc.qwen3_6_reorder_cpy(w_ptr_begin + wd.linear_attn_qkv.offset, w, desc.D, wd.linear_attn_qkv.dtype);
        wd.linear_attn_qkv.load();
    }
    {
        buffer<u8> w;
        q4nx.load_weights(w, wd.attn_gate.format_name(layer_idx));
        desc.qwen3_6_reorder_cpy(w_ptr_begin + wd.attn_gate.offset, w, desc.D, wd.attn_gate.dtype);
        wd.attn_gate.load();
    }
    {
        buffer<u8> w_up_shexp, w_gate_shexp;
        q4nx.load_weights(w_up_shexp, wd.ffn_up_shexp.format_name(layer_idx));
        q4nx.load_weights(w_gate_shexp, wd.ffn_gate_shexp.format_name(layer_idx));
        u8* w_ptr = w_ptr_begin + wd.ffn_up_shexp.offset;
        const int slices = static_cast<int>(wd.ffn_up_shexp.shape[1]) / UP_GATE_OUTDIM_REORDER;
        const size_t slice_size = wd.ffn_up_shexp.get_size() / slices;
        for (int i = 0; i < slices; ++i) {
            buffer<u8> up_slice(w_up_shexp.data() + i * slice_size, slice_size);
            buffer<u8> gate_slice(w_gate_shexp.data() + i * slice_size, slice_size);
            desc.qwen3_6_reorder_cpy(w_ptr, up_slice, desc.D, wd.ffn_up_shexp.dtype);
            w_ptr += slice_size;
            desc.qwen3_6_reorder_cpy(w_ptr, gate_slice, desc.D, wd.ffn_gate_shexp.dtype);
            w_ptr += slice_size;
        }
        wd.ffn_up_shexp.load();
        wd.ffn_gate_shexp.load();
    }
    {
        buffer<u8> w;
        q4nx.load_weights(w, wd.ffn_down_shexp.format_name(layer_idx));
        desc.qwen3_6_reorder_cpy(w_ptr_begin + wd.ffn_down_shexp.offset, w, desc.intermediate_size, wd.ffn_down_shexp.dtype);
        wd.ffn_down_shexp.load();
    }
    {
        buffer<u8> w_up_exps, w_gate_exps;
        q4nx.load_weights(w_up_exps, wd.ffn_up_exps.format_name(layer_idx));
        q4nx.load_weights(w_gate_exps, wd.ffn_gate_exps.format_name(layer_idx));
        u8* w_ptr = w_ptr_begin + wd.ffn_up_exps.offset;
        const size_t size_per_expert = wd.ffn_up_exps.get_size() / desc.num_experts;
        const int slices = static_cast<int>(wd.ffn_up_exps.shape[1]) / EXP_UP_GATE_OUTDIM_REORDER;
        const size_t slice_size = size_per_expert / slices;
        for (int e = 0; e < desc.num_experts; ++e) {
            buffer<u8> w_up_exp(w_up_exps.data() + e * size_per_expert, size_per_expert);
            buffer<u8> w_gate_exp(w_gate_exps.data() + e * size_per_expert, size_per_expert);
            for (int i = 0; i < slices; ++i) {
                buffer<u8> up_slice(w_up_exp.data() + i * slice_size, slice_size);
                buffer<u8> gate_slice(w_gate_exp.data() + i * slice_size, slice_size);
                desc.qwen3_6_reorder_cpy(w_ptr, up_slice, desc.D, wd.ffn_up_exps.dtype, 4);
                w_ptr += slice_size;
                desc.qwen3_6_reorder_cpy(w_ptr, gate_slice, desc.D, wd.ffn_gate_exps.dtype, 4);
                w_ptr += slice_size;
            }
        }
        wd.ffn_up_exps.load();
        wd.ffn_gate_exps.load();
    }
    {
        buffer<u8> w_down_exps;
        q4nx.load_weights(w_down_exps, wd.ffn_down_exps.format_name(layer_idx));
        desc.qwen3_6_reorder_cpy(w_ptr_begin + wd.ffn_down_exps.offset, w_down_exps, desc.intermediate_size, wd.ffn_down_exps.dtype, 4);
        wd.ffn_down_exps.load();
    }
    {
        u8* rms_begin = reinterpret_cast<u8*>(rms_weights.data());
        buffer<bf16> w_rms_pre, w_rms_post, w_gate_inp, w_gate_inp_shexp;
        q4nx.load_weights(w_rms_pre, wd.input_layer_norm.format_name(layer_idx));
        q4nx.load_weights(w_rms_post, wd.post_attntion_norm.format_name(layer_idx));
        q4nx.load_weights(w_gate_inp, wd.ffn_gate_inp.format_name(layer_idx));
        q4nx.load_weights(w_gate_inp_shexp, wd.ffn_gate_inp_shexp.format_name(layer_idx));
        std::memcpy(rms_begin + wd.input_layer_norm.offset, w_rms_pre.data(), desc.D * sizeof(bf16));
        std::memcpy(rms_begin + wd.post_attntion_norm.offset, w_rms_post.data(), desc.D * sizeof(bf16));
        std::memcpy(rms_begin + wd.ffn_gate_inp_shexp.offset, w_gate_inp_shexp.data(), wd.ffn_gate_inp_shexp.get_size());
        std::memcpy(rms_begin + wd.ffn_gate_inp.offset, w_gate_inp.data(), wd.ffn_gate_inp.get_size());
        wd.input_layer_norm.load();
        wd.post_attntion_norm.load();
        wd.ffn_gate_inp.load();
        wd.ffn_gate_inp_shexp.load();
    }
    {
        u8* ssm_begin = reinterpret_cast<u8*>(ssm_weights.data());
        buffer<bf16> conv_w, norm_w, alpha_w, beta_w;
        buffer<float> a_w, dt_w;
        buffer<u8> out_w;
        q4nx.load_weights(conv_w, wd.ssm_conv1d.format_name(layer_idx));
        std::memcpy(ssm_begin + wd.ssm_conv1d.offset, conv_w.data(), conv_w.size() * sizeof(bf16));
        wd.ssm_conv1d.load();

        q4nx.load_weights(norm_w, wd.ssm_norm.format_name(layer_idx));
        std::memcpy(ssm_begin + wd.ssm_norm.offset, norm_w.data(), desc.linear_v_head_dim * sizeof(bf16));
        wd.ssm_norm.load();

        q4nx.load_weights(a_w, wd.ssm_a.format_name(layer_idx));
        q4nx.load_weights(dt_w, wd.ssm_dt.format_name(layer_idx));
        std::memcpy(ssm_begin + wd.ssm_a.offset, a_w.data(), desc.linear_num_v_heads * sizeof(float));
        std::memcpy(ssm_begin + wd.ssm_dt.offset, dt_w.data(), desc.linear_num_v_heads * sizeof(float));
        wd.ssm_a.load();
        wd.ssm_dt.load();

        q4nx.load_weights(alpha_w, wd.ssm_alpha.format_name(layer_idx));
        q4nx.load_weights(beta_w, wd.ssm_beta.format_name(layer_idx));
        std::memcpy(ssm_begin + wd.ssm_alpha.offset, alpha_w.data(), wd.ssm_alpha.get_size());
        std::memcpy(ssm_begin + wd.ssm_beta.offset, beta_w.data(), wd.ssm_beta.get_size());
        wd.ssm_alpha.load();
        wd.ssm_beta.load();

        q4nx.load_weights(out_w, wd.ssm_out.format_name(layer_idx));
        desc.qwen3_6_reorder_cpy(ssm_begin + wd.ssm_out.offset, out_w, desc.Linear_DV, wd.ssm_out.dtype);
        wd.ssm_out.load();
    }
}

void Aie2Bridge::load_attn_weights_host(qwen3_6_moe_desc& desc,
                                        int layer_idx,
                                        Q4NX& q4nx,
                                        buffer<u8>& proj_weights,
                                        buffer<bf16>& rms_weights,
                                        buffer<bf16>& rope_weights) {
    constexpr int UP_GATE_OUTDIM_REORDER     = 512;
    constexpr int EXP_UP_GATE_OUTDIM_REORDER = 128;
    auto& wd = static_cast<qwen3_6_moe_attn_layer&>(*desc.weight_desc[desc.attn_idx]);
    u8* w_ptr_begin = proj_weights.data();
    {
        buffer<u8> w_q, w_k, w_v;
        q4nx.load_weights(w_q, wd.attn_q.format_name(layer_idx));
        q4nx.load_weights(w_k, wd.attn_k.format_name(layer_idx));
        q4nx.load_weights(w_v, wd.attn_v.format_name(layer_idx));
        const size_t half = w_q.size() / 2;
        buffer<u8> w_q_q(w_q.data(), half);
        buffer<u8> w_gate(w_q.data() + half, half);
        u8* w_ptr = w_ptr_begin + wd.attn_q.offset;
        desc.qwen3_6_reorder_cpy(w_ptr, w_q_q, desc.D, wd.attn_q.dtype);
        w_ptr += wd.attn_q.get_size();
        desc.qwen3_6_reorder_cpy(w_ptr, w_k, desc.D, wd.attn_k.dtype);
        w_ptr += wd.attn_k.get_size();
        desc.qwen3_6_reorder_cpy(w_ptr, w_v, desc.D, wd.attn_v.dtype);
        w_ptr += wd.attn_v.get_size();
        desc.qwen3_6_reorder_cpy(w_ptr, w_gate, desc.D, wd.attn_gate.dtype);
        wd.attn_q.load();
        wd.attn_k.load();
        wd.attn_v.load();
        wd.attn_gate.load();
    }
    {
        buffer<u8> w_o;
        q4nx.load_weights(w_o, wd.attn_output.format_name(layer_idx));
        desc.qwen3_6_reorder_cpy(w_ptr_begin + wd.attn_output.offset, w_o, desc.DQ, wd.attn_output.dtype);
        wd.attn_output.load();
    }
    {
        buffer<u8> w_up_shexp, w_gate_shexp;
        q4nx.load_weights(w_up_shexp, wd.ffn_up_shexp.format_name(layer_idx));
        q4nx.load_weights(w_gate_shexp, wd.ffn_gate_shexp.format_name(layer_idx));
        u8* w_ptr = w_ptr_begin + wd.ffn_up_shexp.offset;
        const int slices = static_cast<int>(wd.ffn_up_shexp.shape[1]) / UP_GATE_OUTDIM_REORDER;
        const size_t slice_size = wd.ffn_up_shexp.get_size() / slices;
        for (int i = 0; i < slices; ++i) {
            buffer<u8> up_slice(w_up_shexp.data() + i * slice_size, slice_size);
            buffer<u8> gate_slice(w_gate_shexp.data() + i * slice_size, slice_size);
            desc.qwen3_6_reorder_cpy(w_ptr, up_slice, desc.D, wd.ffn_up_shexp.dtype);
            w_ptr += slice_size;
            desc.qwen3_6_reorder_cpy(w_ptr, gate_slice, desc.D, wd.ffn_gate_shexp.dtype);
            w_ptr += slice_size;
        }
        wd.ffn_up_shexp.load();
        wd.ffn_gate_shexp.load();
    }
    {
        buffer<u8> w_down_shexp;
        q4nx.load_weights(w_down_shexp, wd.ffn_down_shexp.format_name(layer_idx));
        desc.qwen3_6_reorder_cpy(w_ptr_begin + wd.ffn_down_shexp.offset, w_down_shexp, desc.intermediate_size, wd.ffn_down_shexp.dtype);
        wd.ffn_down_shexp.load();
    }
    {
        buffer<u8> w_up_exps, w_gate_exps;
        q4nx.load_weights(w_up_exps, wd.ffn_up_exps.format_name(layer_idx));
        q4nx.load_weights(w_gate_exps, wd.ffn_gate_exps.format_name(layer_idx));
        u8* w_ptr = w_ptr_begin + wd.ffn_up_exps.offset;
        const size_t size_per_expert = wd.ffn_up_exps.get_size() / desc.num_experts;
        const int slices = static_cast<int>(wd.ffn_up_exps.shape[1]) / EXP_UP_GATE_OUTDIM_REORDER;
        const size_t slice_size = size_per_expert / slices;
        for (int e = 0; e < desc.num_experts; ++e) {
            buffer<u8> w_up_exp(w_up_exps.data() + e * size_per_expert, size_per_expert);
            buffer<u8> w_gate_exp(w_gate_exps.data() + e * size_per_expert, size_per_expert);
            for (int i = 0; i < slices; ++i) {
                buffer<u8> up_slice(w_up_exp.data() + i * slice_size, slice_size);
                buffer<u8> gate_slice(w_gate_exp.data() + i * slice_size, slice_size);
                desc.qwen3_6_reorder_cpy(w_ptr, up_slice, desc.D, wd.ffn_up_exps.dtype, 4);
                w_ptr += slice_size;
                desc.qwen3_6_reorder_cpy(w_ptr, gate_slice, desc.D, wd.ffn_gate_exps.dtype, 4);
                w_ptr += slice_size;
            }
        }
        wd.ffn_up_exps.load();
        wd.ffn_gate_exps.load();
    }
    {
        buffer<u8> w_down_exps;
        q4nx.load_weights(w_down_exps, wd.ffn_down_exps.format_name(layer_idx));
        u8* w_ptr = w_ptr_begin + wd.ffn_down_exps.offset;
        const size_t size_per_expert = wd.ffn_down_exps.get_size() / desc.num_experts;
        const int slices = static_cast<int>(wd.ffn_down_exps.shape[1]) / EXP_UP_GATE_OUTDIM_REORDER;
        const size_t slice_size = size_per_expert / slices;
        for (int e = 0; e < desc.num_experts; ++e) {
            buffer<u8> w_down_exp(w_down_exps.data() + e * size_per_expert, size_per_expert);
            for (int i = 0; i < slices; ++i) {
                buffer<u8> down_slice(w_down_exp.data() + i * slice_size, slice_size);
                desc.qwen3_6_reorder_cpy(w_ptr, down_slice, desc.intermediate_size, wd.ffn_down_exps.dtype, 4);
                w_ptr += slice_size;
            }
        }
        wd.ffn_down_exps.load();
    }
    {
        u8* rms_begin = reinterpret_cast<u8*>(rms_weights.data());
        buffer<bf16> w_rms_pre, w_rms_post, w_gate_inp, w_gate_inp_shexp;
        q4nx.load_weights(w_rms_pre, wd.input_layer_norm.format_name(layer_idx));
        q4nx.load_weights(w_rms_post, wd.post_attntion_norm.format_name(layer_idx));
        q4nx.load_weights(w_gate_inp, wd.ffn_gate_inp.format_name(layer_idx));
        q4nx.load_weights(w_gate_inp_shexp, wd.ffn_gate_inp_shexp.format_name(layer_idx));
        std::memcpy(rms_begin + wd.input_layer_norm.offset, w_rms_pre.data(), desc.D * sizeof(bf16));
        std::memcpy(rms_begin + wd.post_attntion_norm.offset, w_rms_post.data(), desc.D * sizeof(bf16));
        std::memcpy(rms_begin + wd.ffn_gate_inp_shexp.offset, w_gate_inp_shexp.data(), wd.ffn_gate_inp_shexp.get_size());
        std::memcpy(rms_begin + wd.ffn_gate_inp.offset, w_gate_inp.data(), wd.ffn_gate_inp.get_size());
        wd.input_layer_norm.load();
        wd.post_attntion_norm.load();
        wd.ffn_gate_inp.load();
        wd.ffn_gate_inp_shexp.load();
    }
    {
        buffer<bf16> q_norm, k_norm;
        q4nx.load_weights(q_norm, wd.attn_q_norm.format_name(layer_idx));
        q4nx.load_weights(k_norm, wd.attn_k_norm.format_name(layer_idx));
        std::memcpy(rope_weights.data() + desc.RoPE_DIM, q_norm.data(), desc.DH * sizeof(bf16));
        std::memcpy(rope_weights.data() + desc.RoPE_DIM + desc.DH, k_norm.data(), desc.DH * sizeof(bf16));
        wd.attn_q_norm.load();
        wd.attn_k_norm.load();
    }
}

void Aie2Bridge::forward_layer(qwen3_6_moe_desc& desc,
                               int layer_idx,
                               buffer<bf16>& residual,
                               int L,
                               const buffer<u8>& proj_weights,
                               const buffer<bf16>& rms_weights,
                               const buffer<bf16>& rope_ssm_weights,
                               buffer<bf16>& kv_cache,
                               std::vector<int>& input_idx,
                               int L_begin) {
    const int D = static_cast<int>(desc.D);
    buffer<bf16> xn(static_cast<size_t>(L) * D);
    buffer<bf16> block_out(static_cast<size_t>(L) * D);

    rms_norm_rows_bf16(reinterpret_cast<uint16_t*>(xn.data()),
                       reinterpret_cast<const uint16_t*>(residual.data()),
                       reinterpret_cast<const uint16_t*>(rms_weights.data()), D, L);

    if (desc.is_attn_layer(layer_idx)) {
        const int DQ = static_cast<int>(desc.DQ);
        const int DK = static_cast<int>(desc.DK);
        const int DV = static_cast<int>(desc.DV);
        buffer<bf16> q(static_cast<size_t>(L) * DQ);
        buffer<bf16> k(static_cast<size_t>(L) * DK);
        buffer<bf16> v(static_cast<size_t>(L) * DV);
        buffer<bf16> g(static_cast<size_t>(L) * DQ);
        buffer<bf16> g_sig(static_cast<size_t>(L) * DQ);
        buffer<bf16> attn_out(static_cast<size_t>(L) * DQ);

        impl_->q4k_mm(reinterpret_cast<uint16_t*>(q.data()), proj_weights.data() + desc.get_attn_q_offset(),
                      D, DQ, 2, 0, false, reinterpret_cast<const uint16_t*>(xn.data()), L, false);
        impl_->q4k_mm(reinterpret_cast<uint16_t*>(k.data()), proj_weights.data() + desc.get_attn_k_offset(),
                      D, DK, 2, 0, false, reinterpret_cast<const uint16_t*>(xn.data()), L, false);
        impl_->q4k_mm(reinterpret_cast<uint16_t*>(v.data()), proj_weights.data() + desc.get_attn_v_offset(),
                      D, DV, 2, 0, false, reinterpret_cast<const uint16_t*>(xn.data()), L, false);
        impl_->q4k_mm(reinterpret_cast<uint16_t*>(g.data()), proj_weights.data() + desc.get_attn_g_offset(),
                      D, DQ, 2, 0, false, reinterpret_cast<const uint16_t*>(xn.data()), L, false);

        const uint16_t* q_norm_w = reinterpret_cast<const uint16_t*>(rope_ssm_weights.data() + desc.RoPE_DIM);
        const uint16_t* k_norm_w = reinterpret_cast<const uint16_t*>(rope_ssm_weights.data() + desc.RoPE_DIM + desc.DH);
        rope_rms_batch_bf16(reinterpret_cast<uint16_t*>(q.data()), DQ, input_idx, L, desc.num_heads, q_norm_w, desc.RoPE_DIM, desc.DH, desc.inv_freq);
        rope_rms_batch_bf16(reinterpret_cast<uint16_t*>(k.data()), DK, input_idx, L, desc.num_kv_heads, k_norm_w, desc.RoPE_DIM, desc.DH, desc.inv_freq);
        sigmoid_bf16(reinterpret_cast<uint16_t*>(g_sig.data()), reinterpret_cast<const uint16_t*>(g.data()), static_cast<size_t>(L) * DQ);

        const size_t half = kv_cache.size() / 2;
        std::memcpy(kv_cache.data() + static_cast<size_t>(L_begin) * DK, k.data(), static_cast<size_t>(L) * DK * sizeof(bf16));
        std::memcpy(kv_cache.data() + half + static_cast<size_t>(L_begin) * DV, v.data(), static_cast<size_t>(L) * DV * sizeof(bf16));

        causal_gqa_host(reinterpret_cast<uint16_t*>(attn_out.data()),
                        reinterpret_cast<const uint16_t*>(q.data()),
                        reinterpret_cast<const uint16_t*>(kv_cache.data()),
                        reinterpret_cast<const uint16_t*>(kv_cache.data() + half),
                        L, L_begin, desc.num_heads, desc.num_kv_heads, desc.DH);

        elem_mul_bf16(reinterpret_cast<uint16_t*>(g.data()),
                      reinterpret_cast<const uint16_t*>(g_sig.data()),
                      reinterpret_cast<const uint16_t*>(attn_out.data()),
                      static_cast<size_t>(L) * DQ);
        impl_->q4k_mm(reinterpret_cast<uint16_t*>(block_out.data()), proj_weights.data() + desc.get_attn_o_offset(),
                      DQ, D, 2, 0, false, reinterpret_cast<const uint16_t*>(g.data()), L, false);
    } else {
        const int KS   = static_cast<int>(desc.conv_kernel_size);
        const int DQKV = static_cast<int>(desc.Linear_DQKV);
        const int LDV  = static_cast<int>(desc.Linear_DV);
        const int Hv   = static_cast<int>(desc.linear_num_v_heads);
        const int Hqk  = static_cast<int>(desc.linear_num_qk_heads);
        const int LDK  = static_cast<int>(desc.linear_qk_head_dim);
        const int LVD  = static_cast<int>(desc.linear_v_head_dim);

        std::vector<uint16_t> qkv(static_cast<size_t>(L + KS - 1) * DQKV);
        std::vector<uint16_t> conv_qkv(static_cast<size_t>(L) * DQKV);
        std::vector<uint16_t> gate(static_cast<size_t>(L) * LDV);
        std::vector<uint16_t> after_mix(static_cast<size_t>(L) * LDV);
        std::vector<float> alpha(static_cast<size_t>(L) * Hv);
        std::vector<float> beta(static_cast<size_t>(L) * Hv);

        impl_->q4k_mm(qkv.data() + static_cast<size_t>(KS - 1) * DQKV,
                      proj_weights.data() + desc.get_linear_qkv_offset(),
                      D, DQKV, 2, 0, false,
                      reinterpret_cast<const uint16_t*>(xn.data()), L, false);
        impl_->q4k_mm(gate.data(),
                      proj_weights.data() + desc.get_linear_g_offset(),
                      D, LDV, 2, 0, false,
                      reinterpret_cast<const uint16_t*>(xn.data()), L, /*apply_silu=*/true);

        const size_t hist_bytes = static_cast<size_t>(KS - 1) * DQKV * sizeof(uint16_t);
        std::memcpy(qkv.data(), kv_cache.data(), hist_bytes);
        std::memcpy(static_cast<void*>(kv_cache.data()), qkv.data() + static_cast<size_t>(L) * DQKV, hist_bytes);

        conv1d_silu_l2norm(conv_qkv.data(), qkv.data(),
                           reinterpret_cast<const uint16_t*>(rope_ssm_weights.data()),
                           L, DQKV, KS, 2 * Hqk, LDK);

        const u8* ssm_u8 = reinterpret_cast<const u8*>(rope_ssm_weights.data());
        mm_col_bf16_to_f32(alpha.data(),
                           reinterpret_cast<const uint16_t*>(ssm_u8 + desc.get_linear_alpha_offset()),
                           reinterpret_cast<const uint16_t*>(xn.data()), L, D, Hv);
        mm_col_bf16_to_f32(beta.data(),
                           reinterpret_cast<const uint16_t*>(ssm_u8 + desc.get_linear_beta_offset()),
                           reinterpret_cast<const uint16_t*>(xn.data()), L, D, Hv);
        const float* a_ptr  = reinterpret_cast<const float*>(ssm_u8 + desc.get_linear_A_offset());
        const float* dt_ptr = reinterpret_cast<const float*>(ssm_u8 + desc.get_linear_dt_offset());
        for (int l = 0; l < L; ++l) {
            for (int h = 0; h < Hv; ++h) {
                const float raw_a = alpha[static_cast<size_t>(l) * Hv + h] + dt_ptr[h];
                const float sp    = (raw_a > 20.0f) ? raw_a : std::log1p(std::exp(raw_a));
                alpha[static_cast<size_t>(l) * Hv + h] = std::exp(a_ptr[h] * sp);
                const float raw_b = beta[static_cast<size_t>(l) * Hv + h];
                beta[static_cast<size_t>(l) * Hv + h]  = 1.0f / (1.0f + std::exp(-raw_b));
            }
        }

        float* S_ptr = reinterpret_cast<float*>(kv_cache.data() + desc.get_s_offset());
        gated_delta_net_host(after_mix.data(), S_ptr, conv_qkv.data(), DQKV,
                             0, static_cast<int>(desc.Linear_DQ), static_cast<int>(desc.Linear_DQ + desc.Linear_DK),
                             alpha.data(), beta.data(), L, Hqk, Hv, LDK, LVD);

        const uint16_t* norm_w = reinterpret_cast<const uint16_t*>(ssm_u8 + desc.get_linear_ssm_norm_offset());
        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static) if (L >= 4)
        for (int ll = 0; ll < L; ++ll) {
            for (int h = 0; h < Hv; ++h) {
                const size_t off = static_cast<size_t>(ll) * LDV + static_cast<size_t>(h) * LVD;
                gated_norm_head_bf16(after_mix.data() + off, gate.data() + off, norm_w, LVD);
            }
        }

        impl_->q4k_mm(reinterpret_cast<uint16_t*>(block_out.data()),
                      ssm_u8 + desc.get_linear_o_offset(),
                      LDV, D, 2, 0, false, after_mix.data(), L, false);
    }

    residual_add_bf16(reinterpret_cast<uint16_t*>(residual.data()),
                      reinterpret_cast<const uint16_t*>(block_out.data()),
                      residual.size());

    // Post-attention RMSNorm + MoE (shared expert + routed top-k experts)
    rms_norm_rows_bf16(reinterpret_cast<uint16_t*>(xn.data()),
                       reinterpret_cast<const uint16_t*>(residual.data()),
                       reinterpret_cast<const uint16_t*>(rms_weights.data() + D), D, L);

    const int W = static_cast<int>(desc.intermediate_size);
    std::vector<uint16_t> sh_up(static_cast<size_t>(L) * W);
    std::vector<uint16_t> sh_gate(static_cast<size_t>(L) * W);
    std::vector<uint16_t> sh_down(static_cast<size_t>(L) * D);
    std::vector<float> experts_score(static_cast<size_t>(L) * desc.num_experts);
    std::vector<float> shared_score(static_cast<size_t>(L));
    std::vector<float> expert_output(static_cast<size_t>(L) * D, 0.0f);

    const uint8_t* shexp_ug_base = proj_weights.data() + desc.get_shexp_upgate_offset();
    impl_->q4k_mm(sh_up.data(), shexp_ug_base, D, W, 2, 512, /*is_gate=*/false,
                  reinterpret_cast<const uint16_t*>(xn.data()), L, /*apply_silu=*/false);
    impl_->q4k_mm(sh_gate.data(), shexp_ug_base, D, W, 2, 512, /*is_gate=*/true,
                  reinterpret_cast<const uint16_t*>(xn.data()), L, /*apply_silu=*/true);
    elem_mul_bf16(sh_up.data(), sh_up.data(), sh_gate.data(), static_cast<size_t>(L) * W);
    impl_->q4k_mm(sh_down.data(), proj_weights.data() + desc.get_shexp_down_offset(),
                  W, D, 2, 0, false, sh_up.data(), L, false);

    const u8* rms_u8 = reinterpret_cast<const u8*>(rms_weights.data());
    mm_col_bf16_to_f32(experts_score.data(),
                       reinterpret_cast<const uint16_t*>(rms_u8 + desc.get_exp_score_offset()),
                       reinterpret_cast<const uint16_t*>(xn.data()), L, D, desc.num_experts);
    const uint16_t* sh_gate_w = reinterpret_cast<const uint16_t*>(rms_u8 + desc.get_shexp_score_offset());
    for (int i = 0; i < L; ++i) {
        const float dot = bf16_dot_bf16(reinterpret_cast<const uint16_t*>(xn.data()) + static_cast<size_t>(i) * D, sh_gate_w, D);
        shared_score[i] = 1.0f / (1.0f + std::exp(-dot));
    }

    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static) if (L >= 4)
    for (int i = 0; i < L; ++i) {
        const float sc     = shared_score[i];
        const __m512 vsc   = _mm512_set1_ps(sc);
        float* eo          = expert_output.data() + static_cast<size_t>(i) * D;
        const uint16_t* sd = sh_down.data() + static_cast<size_t>(i) * D;
        int d = 0;
        for (; d + 16 <= D; d += 16) {
            _mm512_storeu_ps(eo + d, _mm512_mul_ps(load_bf16_as_f32_512(sd + d), vsc));
        }
        for (; d < D; ++d) eo[d] = flm::q4nx::bf2f(sd[d]) * sc;
    }

    auto tasks = route_moe_tasks(experts_score.data(), L, desc.num_experts, desc.num_activate_experts);

    int max_tok = 0;
    for (const auto& t : tasks) max_tok = std::max(max_tok, static_cast<int>(t.token_ids.size()));
    if (max_tok > 0) {
        std::vector<uint16_t> exp_x(static_cast<size_t>(max_tok) * D);
        std::vector<uint16_t> exp_ug(static_cast<size_t>(max_tok) * 2 * W);
        std::vector<uint16_t> exp_hid(static_cast<size_t>(max_tok) * W);
        std::vector<uint16_t> exp_down(static_cast<size_t>(max_tok) * D);

        for (const auto& task : tasks) {
            const int lt = static_cast<int>(task.token_ids.size());
            for (int i = 0; i < lt; ++i) {
                std::memcpy(exp_x.data() + static_cast<size_t>(i) * D,
                            xn.data() + static_cast<size_t>(task.token_ids[i]) * D,
                            static_cast<size_t>(D) * sizeof(uint16_t));
            }
            impl_->q4k_mm(exp_ug.data(), proj_weights.data() + desc.get_upgate_exp_offset(task.expert_id),
                          D, 2 * W, 4, 0, false, exp_x.data(), lt, false);
            exp_glu_bf16(exp_hid.data(), exp_ug.data(), lt, W, 128);
            impl_->q4k_mm(exp_down.data(), proj_weights.data() + desc.get_down_exp_offset(task.expert_id),
                          W, D, 4, 0, false, exp_hid.data(), lt, false);
            for (int i = 0; i < lt; ++i) {
                const float wt     = task.weights[i];
                const __m512 vwt   = _mm512_set1_ps(wt);
                float* eo          = expert_output.data() + static_cast<size_t>(task.token_ids[i]) * D;
                const uint16_t* ed = exp_down.data() + static_cast<size_t>(i) * D;
                int d = 0;
                for (; d + 16 <= D; d += 16) {
                    _mm512_storeu_ps(eo + d, _mm512_fmadd_ps(load_bf16_as_f32_512(ed + d), vwt, _mm512_loadu_ps(eo + d)));
                }
                for (; d < D; ++d) eo[d] += flm::q4nx::bf2f(ed[d]) * wt;
            }
        }
    }

    uint16_t* bo = reinterpret_cast<uint16_t*>(block_out.data());
    const size_t total_elems = static_cast<size_t>(L) * D;
    size_t i = 0;
    for (; i + 16 <= total_elems; i += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(bo + i), f32_to_bf16_rne_512(_mm512_loadu_ps(expert_output.data() + i)));
    }
    for (; i < total_elems; ++i) bo[i] = flm::q4nx::f2bf(expert_output[i]);
    residual_add_bf16(reinterpret_cast<uint16_t*>(residual.data()), bo, residual.size());
}

void Aie2Bridge::lm_head_q80(bf16* logits_out,
                             const uint8_t* lm_head_w,
                             const bf16* x_last,
                             const bf16* final_norm,
                             int D,
                             int vocab_size,
                             int vocab_padded,
                             float rms_eps) {
    if (!logits_out || !lm_head_w || !x_last || !final_norm || D <= 0 || vocab_size <= 0) return;

    const auto* x_u16 = reinterpret_cast<const uint16_t*>(x_last);
    const auto* w_u16 = reinterpret_cast<const uint16_t*>(final_norm);
    std::vector<float> xf(static_cast<size_t>(D));
    float sum_sq = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float v = flm::q4nx::bf2f(x_u16[i]);
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + rms_eps);
    for (int i = 0; i < D; ++i) {
        xf[i] = flm::q4nx::bf2f(x_u16[i]) * inv_rms * flm::q4nx::bf2f(w_u16[i]);
    }

    const int bpr      = D / kQ4kCols;
    const int row_blks = vocab_padded / kQ4kRows;
    const int threads  = flm::q4nx::host_threads();
    auto* out_u16      = reinterpret_cast<uint16_t*>(logits_out);

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int rb = 0; rb < row_blks; ++rb) {
        const int n0 = rb * kQ4kRows;
        if (n0 >= vocab_size) continue;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int cb = 0; cb < bpr; ++cb) {
            const uint8_t* blk     = lm_head_w + q80_lm_head_block_offset(rb, cb, bpr);
            const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(blk);
            const int8_t* qs       = reinterpret_cast<const int8_t*>(blk + kQ4kGroups * kQ4kRows * sizeof(uint16_t));
            for (int g = 0; g < kQ4kGroups; ++g) {
                const __m512 sc0 = load_bf16_as_f32_512(sc_ptr + g * 32);
                const __m512 sc1 = load_bf16_as_f32_512(sc_ptr + g * 32 + 16);
                __m512 g0 = _mm512_setzero_ps();
                __m512 g1 = _mm512_setzero_ps();
                const int c_base = cb * kQ4kCols + g * 32;
                for (int ci = 0; ci < 32; ++ci) {
                    const __m512 vx = _mm512_set1_ps(xf[c_base + ci]);
                    const int8_t* qc = qs + (g * 32 + ci) * 32;
                    const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc))));
                    const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc + 16))));
                    g0 = _mm512_fmadd_ps(vx, q0, g0);
                    g1 = _mm512_fmadd_ps(vx, q1, g1);
                }
                acc0 = _mm512_fmadd_ps(sc0, g0, acc0);
                acc1 = _mm512_fmadd_ps(sc1, g1, acc1);
            }
        }
        if (n0 + 32 <= vocab_size) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_u16 + n0),      f32_to_bf16_rne_512(acc0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_u16 + n0 + 16), f32_to_bf16_rne_512(acc1));
        } else {
            alignas(64) float tmp[32];
            _mm512_store_ps(tmp, acc0);
            _mm512_store_ps(tmp + 16, acc1);
            for (int r = 0; r < vocab_size - n0; ++r) {
                out_u16[n0 + r] = flm::q4nx::f2bf(tmp[r]);
            }
        }
    }
}

void Aie2Bridge::vision_mm(bf16* y,
                           const bf16* x,
                           const bf16* w_with_bias,
                           int M,
                           int K_pad,
                           int N_pad,
                           int N_real,
                           int tile_n,
                           int tile_k,
                           bool do_gelu) {
    if (M <= 0 || K_pad <= 0 || N_pad <= 0) return;
    auto* y_u16          = reinterpret_cast<uint16_t*>(y);
    const auto* x_u16    = reinterpret_cast<const uint16_t*>(x);
    const auto* bias     = reinterpret_cast<const uint16_t*>(w_with_bias);
    const auto* w_blocked = bias + N_pad;

    bool ok = false;
    if (impl_ && impl_->gemm && impl_->gemm->ready() && M >= impl_->vision_min) {
        const flm::aie2::TileBFillerStrided filler =
            [w_blocked, N_pad, K_pad, tile_n, tile_k](
                uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                unpack_vision_blocked_bf16_tile(
                    w_blocked, N_pad, K_pad, tile_n, tile_k, dst, dst_stride, n0, k0, n_valid, k_valid);
            };
        ok = impl_->gemm->gemm_bf16_tiled(M, K_pad, N_pad, x_u16, K_pad, y_u16, N_pad, filler);
    }
    if (!ok) {
        vision_host_blocked_matmul(y_u16, x_u16, w_blocked, M, K_pad, N_pad, tile_n, tile_k);
    }
    apply_vision_bias_gelu(y_u16, bias, M, N_pad, N_real, do_gelu);
}

void Aie2Bridge::vision_mha(bf16* out,
                            const bf16* qkv,
                            const std::vector<int>& cu_seqlens,
                            int num_heads,
                            int head_dim,
                            int H_real,
                            int H_pad) {
    const int stride_qkv = 3 * H_pad;
    const float scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int num_segs   = static_cast<int>(cu_seqlens.size()) - 1;
    if (num_segs <= 0) return;

    struct Task { int s0, s1, h; };
    std::vector<Task> tasks;
    tasks.reserve(static_cast<size_t>(num_segs) * num_heads);
    for (int seg = 0; seg < num_segs; ++seg) {
        const int s0 = cu_seqlens[static_cast<size_t>(seg)];
        const int s1 = cu_seqlens[static_cast<size_t>(seg + 1)];
        if (s1 <= s0) continue;
        for (int h = 0; h < num_heads; ++h) {
            tasks.push_back(Task{s0, s1, h});
        }
    }

    auto* out_u16       = reinterpret_cast<uint16_t*>(out);
    const auto* qkv_u16 = reinterpret_cast<const uint16_t*>(qkv);
    const int threads   = flm::q4nx::host_threads();

    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> scores;
        std::vector<float> acc(static_cast<size_t>(head_dim));
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
            const int s0  = tasks[static_cast<size_t>(ti)].s0;
            const int s1  = tasks[static_cast<size_t>(ti)].s1;
            const int h   = tasks[static_cast<size_t>(ti)].h;
            const int len = s1 - s0;
            if (static_cast<int>(scores.size()) < len) scores.resize(static_cast<size_t>(len));

            for (int qi = 0; qi < len; ++qi) {
                const uint16_t* qh = qkv_u16 + static_cast<size_t>(s0 + qi) * stride_qkv + static_cast<size_t>(h) * head_dim;
                float mx = bf16_dot_bf16(qh, qkv_u16 + static_cast<size_t>(s0) * stride_qkv + H_real + static_cast<size_t>(h) * head_dim, head_dim) * scale;
                scores[0] = mx;
                for (int ki = 1; ki < len; ++ki) {
                    const uint16_t* kh = qkv_u16 + static_cast<size_t>(s0 + ki) * stride_qkv + H_real + static_cast<size_t>(h) * head_dim;
                    const float sc = bf16_dot_bf16(qh, kh, head_dim) * scale;
                    scores[static_cast<size_t>(ki)] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (int ki = 0; ki < len; ++ki) {
                    const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
                    scores[static_cast<size_t>(ki)] = e;
                    sum += e;
                }
                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int ki = 0; ki < len; ++ki) {
                    const float p = scores[static_cast<size_t>(ki)] * inv;
                    if (p == 0.0f) continue;
                    const uint16_t* vh = qkv_u16 + static_cast<size_t>(s0 + ki) * stride_qkv + 2 * H_real + static_cast<size_t>(h) * head_dim;
                    const __m512 vp = _mm512_set1_ps(p);
                    int d = 0;
                    for (; d + 16 <= head_dim; d += 16) {
                        _mm512_storeu_ps(acc.data() + d, _mm512_fmadd_ps(vp, load_bf16_as_f32_512(vh + d), _mm512_loadu_ps(acc.data() + d)));
                    }
                    for (; d < head_dim; ++d) acc[d] += p * flm::q4nx::bf2f(vh[d]);
                }
                uint16_t* oh = out_u16 + static_cast<size_t>(s0 + qi) * H_pad + static_cast<size_t>(h) * head_dim;
                for (int d = 0; d < head_dim; ++d) oh[d] = flm::q4nx::f2bf(acc[static_cast<size_t>(d)]);
            }
        }
    }

    if (H_pad > H_real && !cu_seqlens.empty()) {
        const int total_seq = cu_seqlens.back();
        for (int s = 0; s < total_seq; ++s) {
            std::memset(out_u16 + static_cast<size_t>(s) * H_pad + H_real, 0,
                        static_cast<size_t>(H_pad - H_real) * sizeof(uint16_t));
        }
    }
}

void Aie2Bridge::flush_profile() {
    if (!impl_ || !impl_->profile || !impl_->gemm) return;
    const auto st = impl_->gemm->stats_snapshot();
    if (st.calls == 0) return;
    const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
    std::fprintf(stderr,
                 "[qwen3.6-moe-aie2-profile] npu_calls=%llu dispatches=%llu npu_ms=%.1f "
                 "(wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                 static_cast<unsigned long long>(st.calls),
                 static_cast<unsigned long long>(st.dispatches),
                 st.total_ms, st.wait_ms, st.prep_ms, gflops);
    std::fflush(stderr);
    impl_->gemm->reset_stats();
}

}  // namespace flm::qwen3_6_moe_aie2

extern "C" void qwen3_6_moe_npu_flush_profile() {
    std::lock_guard<std::mutex> lock(flm::qwen3_6_moe_aie2::g_registry_mtx);
    for (auto* bridge : flm::qwen3_6_moe_aie2::g_live_bridges) {
        if (bridge) bridge->flush_profile();
    }
}
