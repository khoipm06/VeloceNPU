// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for qwen3_5vl_npu (Qwen3.5-0.8B/2B/4B/9B VL).

#include "qwen3_5vl_npu_aie2.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "modules/aie2_q4nx_host.hpp"
#include "utils/debug_utils.hpp"

namespace {

std::mutex g_qwen3_5vl_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_qwen3_5vl_live_flushers;

int parse_env_int(const char* name, int def_val, int min_val, int max_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def_val;
    return static_cast<int>(std::clamp<long>(parsed, min_val, max_val));
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
inline __m512 load_bf16_as_f32_512(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

inline __m256i f32_to_bf16_rne_512(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i biased = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(biased, 16));
}
#endif

inline float bf16_dot_bf16(const uint16_t* a, const uint16_t* b, int n) {
    return flm::q4nx::bf16_dot_bf16_f32(a, b, n);
}

inline void axpy_bf16_f32(float* acc, const uint16_t* v, float w, int n) {
    int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512 wv = _mm512_set1_ps(w);
    for (; i + 16 <= n; i += 16) {
        const __m512 cur = _mm512_loadu_ps(acc + i);
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(wv, load_bf16_as_f32_512(v + i), cur));
    }
#endif
    for (; i < n; ++i) {
        acc[i] += w * flm::q4nx::bf2f(v[i]);
    }
}

void dequant_row_block_f32(float* dst, const uint8_t* w, int rb, int K, bool is_q80, int vblocks, int streams) {
    using namespace flm::qwen3_5vl_aie2;
    const int blocks_per_row = K / kQbCols;
    const size_t chunk_bytes = is_q80 ? kQ80ChunkBytes : kQ4kChunkBytes;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if (!is_q80) {
        const __m512i idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const __m512i idx_hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        const __m512i nib = _mm512_set1_epi32(0x0F);
        for (int cb = 0; cb < blocks_per_row; ++cb) {
            const uint8_t* blk = w + block_offset(rb, cb, blocks_per_row, chunk_bytes, vblocks, streams);
            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + kQbGroups * kQbRows;
            const uint8_t* qs = blk + 2 * kQbGroups * kQbRows;
            const uint16_t* S = reinterpret_cast<const uint16_t*>(qs + kQbCols * (kQbRows / 2));
            const uint16_t* negM = S + kQbRows;
            const __m512 S0 = load_bf16_as_f32_512(S);
            const __m512 S1 = load_bf16_as_f32_512(S + 16);
            const __m512 M0 = load_bf16_as_f32_512(negM);
            const __m512 M1 = load_bf16_as_f32_512(negM + 16);
            for (int g = 0; g < kQbGroups; ++g) {
                const uint8_t* sg = s8 + g * kQbRows;
                const uint8_t* mg = m8 + g * kQbRows;
                const __m512 sc0 = _mm512_mul_ps(S0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sg)))));
                const __m512 sc1 = _mm512_mul_ps(S1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sg + 16)))));
                const __m512 mn0 = _mm512_mul_ps(M0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mg)))));
                const __m512 mn1 = _mm512_mul_ps(M1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mg + 16)))));
                for (int c = 0; c < kQbGroup; ++c) {
                    const int col = cb * kQbCols + g * kQbGroup + c;
                    const __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + static_cast<size_t>(g * kQbGroup + c) * (kQbRows / 2))));
                    const __m512 lo = _mm512_cvtepi32_ps(_mm512_and_si512(b, nib));
                    const __m512 hi = _mm512_cvtepi32_ps(_mm512_srli_epi32(b, 4));
                    const __m512 q0 = _mm512_permutex2var_ps(lo, idx_lo, hi);
                    const __m512 q1 = _mm512_permutex2var_ps(lo, idx_hi, hi);
                    _mm512_storeu_ps(dst + static_cast<size_t>(col) * kQbRows, _mm512_fmadd_ps(q0, sc0, mn0));
                    _mm512_storeu_ps(dst + static_cast<size_t>(col) * kQbRows + 16, _mm512_fmadd_ps(q1, sc1, mn1));
                }
            }
        }
    } else {
        for (int cb = 0; cb < blocks_per_row; ++cb) {
            const uint8_t* blk = w + block_offset(rb, cb, blocks_per_row, chunk_bytes, vblocks, streams);
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + kQbGroups * kQbRows * sizeof(uint16_t));
            for (int g = 0; g < kQbGroups; ++g) {
                const __m512 sc0 = load_bf16_as_f32_512(sc + g * kQbRows);
                const __m512 sc1 = load_bf16_as_f32_512(sc + g * kQbRows + 16);
                for (int c = 0; c < kQbGroup; ++c) {
                    const int col = cb * kQbCols + g * kQbGroup + c;
                    const int8_t* qc = qs + static_cast<size_t>(g * kQbGroup + c) * kQbRows;
                    const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qc))));
                    const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qc + 16))));
                    _mm512_storeu_ps(dst + static_cast<size_t>(col) * kQbRows, _mm512_mul_ps(q0, sc0));
                    _mm512_storeu_ps(dst + static_cast<size_t>(col) * kQbRows + 16, _mm512_mul_ps(q1, sc1));
                }
            }
        }
    }
#else
    for (int cb = 0; cb < blocks_per_row; ++cb) {
        const uint8_t* blk = w + block_offset(rb, cb, blocks_per_row, chunk_bytes, vblocks, streams);
        if (!is_q80) {
            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + kQbGroups * kQbRows;
            const uint8_t* qs = blk + 2 * kQbGroups * kQbRows;
            const uint16_t* S = reinterpret_cast<const uint16_t*>(qs + kQbCols * (kQbRows / 2));
            const uint16_t* negM = S + kQbRows;
            for (int c = 0; c < kQbCols; ++c) {
                const int col = cb * kQbCols + c;
                const int g = c >> 5;
                for (int r = 0; r < kQbRows; ++r) {
                    const float sc = flm::q4nx::bf2f(S[r]) * static_cast<float>(s8[g * kQbRows + r]);
                    const float mn = flm::q4nx::bf2f(negM[r]) * static_cast<float>(m8[g * kQbRows + r]);
                    const uint8_t q = (qs[static_cast<size_t>(c) * (kQbRows / 2) + (r >> 1)] >> ((r & 1) << 2)) & 0x0FU;
                    dst[static_cast<size_t>(col) * kQbRows + r] = static_cast<float>(q) * sc + mn;
                }
            }
        } else {
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + kQbGroups * kQbRows * sizeof(uint16_t));
            for (int c = 0; c < kQbCols; ++c) {
                const int col = cb * kQbCols + c;
                const int g = c >> 5;
                for (int r = 0; r < kQbRows; ++r) {
                    dst[static_cast<size_t>(col) * kQbRows + r] =
                        static_cast<float>(qs[static_cast<size_t>(c) * kQbRows + r]) * flm::q4nx::bf2f(sc[g * kQbRows + r]);
                }
            }
        }
    }
#endif
}

void dequant_mm_host(uint16_t* y,
                     int ldy,
                     const uint8_t* w,
                     const uint16_t* x,
                     int ldx,
                     int L,
                     int K,
                     int N,
                     bool is_q80,
                     int vblocks,
                     int streams) {
    using namespace flm::qwen3_5vl_aie2;
    if (L <= 0 || N <= 0 || K <= 0) return;
    const int row_blocks = (N + kQbRows - 1) / kQbRows;
    const int threads = flm::q4nx::host_threads();

    std::vector<float> xf(static_cast<size_t>(L) * K);
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const uint16_t* xr = x + static_cast<size_t>(l) * ldx;
        float* xo = xf.data() + static_cast<size_t>(l) * K;
        int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        for (; k + 16 <= K; k += 16) {
            _mm512_storeu_ps(xo + k, load_bf16_as_f32_512(xr + k));
        }
#endif
        for (; k < K; ++k) xo[k] = flm::q4nx::bf2f(xr[k]);
    }

    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> tile(static_cast<size_t>(K) * kQbRows);
        #pragma omp for schedule(dynamic, 4)
        for (int rb = 0; rb < row_blocks; ++rb) {
            dequant_row_block_f32(tile.data(), w, rb, K, is_q80, vblocks, streams);
            const int n0 = rb * kQbRows;
            const bool ragged = (n0 + kQbRows > N);
            for (int l0 = 0; l0 < L; l0 += 4) {
                const int nl = std::min(4, L - l0);
                const float* x0 = xf.data() + static_cast<size_t>(l0) * K;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
                __m512 acc[4][2];
                for (int i = 0; i < 4; ++i) {
                    acc[i][0] = _mm512_setzero_ps();
                    acc[i][1] = _mm512_setzero_ps();
                }
                for (int k = 0; k < K; ++k) {
                    const __m512 t0 = _mm512_loadu_ps(tile.data() + static_cast<size_t>(k) * kQbRows);
                    const __m512 t1 = _mm512_loadu_ps(tile.data() + static_cast<size_t>(k) * kQbRows + 16);
                    for (int i = 0; i < nl; ++i) {
                        const __m512 xv = _mm512_set1_ps(x0[static_cast<size_t>(i) * K + k]);
                        acc[i][0] = _mm512_fmadd_ps(xv, t0, acc[i][0]);
                        acc[i][1] = _mm512_fmadd_ps(xv, t1, acc[i][1]);
                    }
                }
                for (int i = 0; i < nl; ++i) {
                    uint16_t* yr = y + static_cast<size_t>(l0 + i) * ldy + n0;
                    if (!ragged) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr), f32_to_bf16_rne_512(acc[i][0]));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + 16), f32_to_bf16_rne_512(acc[i][1]));
                    } else {
                        alignas(64) float tmp[kQbRows];
                        _mm512_store_ps(tmp, acc[i][0]);
                        _mm512_store_ps(tmp + 16, acc[i][1]);
                        for (int r = 0; r < N - n0; ++r) yr[r] = flm::q4nx::f2bf(tmp[r]);
                    }
                }
#else
                float acc[4][kQbRows] = {};
                for (int k = 0; k < K; ++k) {
                    const float* tk = tile.data() + static_cast<size_t>(k) * kQbRows;
                    for (int i = 0; i < nl; ++i) {
                        const float xv = x0[static_cast<size_t>(i) * K + k];
                        for (int r = 0; r < kQbRows; ++r) acc[i][r] += xv * tk[r];
                    }
                }
                for (int i = 0; i < nl; ++i) {
                    uint16_t* yr = y + static_cast<size_t>(l0 + i) * ldy + n0;
                    const int cnt = ragged ? (N - n0) : kQbRows;
                    for (int r = 0; r < cnt; ++r) yr[r] = flm::q4nx::f2bf(acc[i][r]);
                }
#endif
            }
        }
    }
}

void rms_norm_rows(uint16_t* y, const uint16_t* x, const uint16_t* w, int L, int D, float eps = 1e-6f) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const uint16_t* xr = x + static_cast<size_t>(l) * D;
        uint16_t* yr = y + static_cast<size_t>(l) * D;
        const float sum_xx = bf16_dot_bf16(xr, xr, D);
        const float inv_rms = 1.0f / std::sqrt(sum_xx / static_cast<float>(D) + eps);
        int i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m512 inv_v = _mm512_set1_ps(inv_rms);
        for (; i + 16 <= D; i += 16) {
            const __m512 xv = load_bf16_as_f32_512(xr + i);
            const __m512 wv = load_bf16_as_f32_512(w + i);
            const __m512 res = _mm512_mul_ps(_mm512_mul_ps(wv, xv), inv_v);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + i), f32_to_bf16_rne_512(res));
        }
#endif
        for (; i < D; ++i) {
            yr[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(w[i]) * flm::q4nx::bf2f(xr[i]) * inv_rms);
        }
    }
}

void add_rows_inplace(uint16_t* dst, const uint16_t* src, size_t n) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (n >= 16384)
    for (int64_t i = 0; i < static_cast<int64_t>(n / 16) * 16; i += 16) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m512 s = _mm512_add_ps(load_bf16_as_f32_512(dst + i), load_bf16_as_f32_512(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32_to_bf16_rne_512(s));
#else
        for (int j = 0; j < 16; ++j) {
            dst[i + j] = flm::q4nx::f2bf(flm::q4nx::bf2f(dst[i + j]) + flm::q4nx::bf2f(src[i + j]));
        }
#endif
    }
    for (size_t i = (n / 16) * 16; i < n; ++i) {
        dst[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(dst[i]) + flm::q4nx::bf2f(src[i]));
    }
}

void silu_inplace(uint16_t* p, size_t n) {
    flm::q4nx::silu_inplace_bf16(p, n);
}

void conv1d_silu_l2norm(uint16_t* y,
                        const uint16_t* x,
                        const uint16_t* w,
                        int L,
                        int C,
                        int KS,
                        int qk_heads,
                        int qk_dh,
                        float eps = 1e-6f) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        uint16_t* yr = y + static_cast<size_t>(l) * C;
        int c = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        for (; c + 16 <= C; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int t = 0; t < KS; ++t) {
                const __m512 xv = load_bf16_as_f32_512(x + static_cast<size_t>(l + t) * C + c);
                const __m512 wv = load_bf16_as_f32_512(w + static_cast<size_t>(t) * C + c);
                acc = _mm512_fmadd_ps(xv, wv, acc);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + c),
                                f32_to_bf16_rne_512(flm::q4nx::silu_ps_avx512(acc)));
        }
#endif
        for (; c < C; ++c) {
            float acc = 0.0f;
            for (int t = 0; t < KS; ++t) {
                acc += flm::q4nx::bf2f(x[static_cast<size_t>(l + t) * C + c]) *
                       flm::q4nx::bf2f(w[static_cast<size_t>(t) * C + c]);
            }
            yr[c] = flm::q4nx::f2bf(acc / (1.0f + std::exp(-acc)));
        }
        // L2-normalize Q and K heads in-place (first qk_heads * qk_dh channels)
        for (int h = 0; h < qk_heads; ++h) {
            uint16_t* ph = yr + static_cast<size_t>(h) * qk_dh;
            const float inv = 1.0f / std::sqrt(bf16_dot_bf16(ph, ph, qk_dh) + eps);
            int d = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            const __m512 inv_v = _mm512_set1_ps(inv);
            for (; d + 16 <= qk_dh; d += 16) {
                const __m512 v = _mm512_mul_ps(load_bf16_as_f32_512(ph + d), inv_v);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ph + d), f32_to_bf16_rne_512(v));
            }
#endif
            for (; d < qk_dh; ++d) {
                ph[d] = flm::q4nx::f2bf(flm::q4nx::bf2f(ph[d]) * inv);
            }
        }
    }
}

void compute_alpha_beta(float* alpha,
                        float* beta,
                        const uint16_t* wa,
                        const uint16_t* wb,
                        const uint16_t* x,
                        const float* A,
                        const float* dt_bias,
                        int L,
                        int D,
                        int Hv) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const uint16_t* xr = x + static_cast<size_t>(l) * D;
        float* ar = alpha + static_cast<size_t>(l) * Hv;
        float* br = beta + static_cast<size_t>(l) * Hv;
        for (int h = 0; h < Hv; ++h) {
            const float a_raw = bf16_dot_bf16(xr, wa + static_cast<size_t>(h) * D, D) + dt_bias[h];
            const float sp = (a_raw > 20.0f) ? a_raw : std::log1p(std::exp(a_raw));
            ar[h] = std::exp(A[h] * sp);

            const float b_raw = bf16_dot_bf16(xr, wb + static_cast<size_t>(h) * D, D);
            br[h] = 1.0f / (1.0f + std::exp(-b_raw));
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
    const int groups = Hv / Hqk;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DK));
    const int threads = flm::q4nx::host_threads();

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if (DV % 16 == 0) {
        const int slabs = DV / 16;
        const int sg = (slabs % 4 == 0) ? 4 : 1;
        const int units = Hv * (slabs / sg);
        #pragma omp parallel num_threads(threads)
        {
            std::vector<float> qf(static_cast<size_t>(DK));
            std::vector<float> kf(static_cast<size_t>(DK));
            std::vector<float> kf2(static_cast<size_t>(DK));
            #pragma omp for schedule(static)
            for (int u = 0; u < units; ++u) {
                const int hv = u / (slabs / sg);
                const int vs0 = (u % (slabs / sg)) * sg;
                const int hq = hv / groups;
                float* Sh = S + static_cast<size_t>(hv) * DK * DV + static_cast<size_t>(vs0) * 16;

                auto load_qk = [&](int l, float* qdst, float* kdst) {
                    const uint16_t* row = qkv + static_cast<size_t>(l) * ld;
                    const uint16_t* qp = row + q_off + static_cast<size_t>(hq) * DK;
                    const uint16_t* kp = row + k_off + static_cast<size_t>(hq) * DK;
                    const __m512 sc = _mm512_set1_ps(scale);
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
                        float* sp = Sh + static_cast<size_t>(i) * DV;
                        for (int j = 0; j < sg; ++j) {
                            const __m512 s = _mm512_mul_ps(_mm512_loadu_ps(sp + 16 * j), a);
                            _mm512_storeu_ps(sp + 16 * j, s);
                            mem[j] = _mm512_fmadd_ps(s, kk, mem[j]);
                        }
                    }
                }
                for (int l = 0; l < L; ++l) {
                    const uint16_t* row = qkv + static_cast<size_t>(l) * ld;
                    const uint16_t* vp = row + v_off + static_cast<size_t>(hv) * DV + static_cast<size_t>(vs0) * 16;
                    const bool more = (l + 1 < L);
                    const __m512 b = _mm512_set1_ps(beta[static_cast<size_t>(l) * Hv + hv]);
                    const __m512 a_next = _mm512_set1_ps(more ? alpha[static_cast<size_t>(l + 1) * Hv + hv] : 1.0f);
                    __m512 delta[4];
                    for (int j = 0; j < sg; ++j) {
                        const __m512 vv = load_bf16_as_f32_512(vp + 16 * j);
                        delta[j] = _mm512_mul_ps(_mm512_sub_ps(vv, mem[j]), b);
                    }
                    if (more) {
                        load_qk(l + 1, nullptr, kf2.data());
                    } else {
                        std::fill(kf2.begin(), kf2.end(), 0.0f);
                    }
                    __m512 o[4];
                    for (int j = 0; j < sg; ++j) {
                        o[j] = _mm512_setzero_ps();
                        mem[j] = _mm512_setzero_ps();
                    }
                    for (int i = 0; i < DK; ++i) {
                        const __m512 kk = _mm512_set1_ps(kf[i]);
                        const __m512 qq = _mm512_set1_ps(qf[i]);
                        const __m512 kn = _mm512_set1_ps(kf2[i]);
                        float* sp = Sh + static_cast<size_t>(i) * DV;
                        for (int j = 0; j < sg; ++j) {
                            const __m512 s = _mm512_fmadd_ps(kk, delta[j], _mm512_loadu_ps(sp + 16 * j));
                            o[j] = _mm512_fmadd_ps(s, qq, o[j]);
                            const __m512 sn = _mm512_mul_ps(s, a_next);
                            _mm512_storeu_ps(sp + 16 * j, sn);
                            mem[j] = _mm512_fmadd_ps(sn, kn, mem[j]);
                        }
                    }
                    for (int j = 0; j < sg; ++j) {
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(out + static_cast<size_t>(l) * Hv * DV +
                                                       static_cast<size_t>(hv) * DV + static_cast<size_t>(vs0 + j) * 16),
                            f32_to_bf16_rne_512(o[j]));
                    }
                    if (more) {
                        load_qk(l + 1, qf.data(), kf.data());
                    }
                }
            }
        }
        return;
    }
#endif

    // Scalar fallback for non-multiple-of-16 DV or non-AVX512 builds
    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> mem(static_cast<size_t>(DV));
        std::vector<float> o(static_cast<size_t>(DV));
        #pragma omp for schedule(static)
        for (int hv = 0; hv < Hv; ++hv) {
            const int hq = hv / groups;
            float* Sh = S + static_cast<size_t>(hv) * DK * DV;
            for (int l = 0; l < L; ++l) {
                const uint16_t* row = qkv + static_cast<size_t>(l) * ld;
                const uint16_t* qp = row + q_off + static_cast<size_t>(hq) * DK;
                const uint16_t* kp = row + k_off + static_cast<size_t>(hq) * DK;
                const uint16_t* vp = row + v_off + static_cast<size_t>(hv) * DV;
                const float a = alpha[static_cast<size_t>(l) * Hv + hv];
                const float b = beta[static_cast<size_t>(l) * Hv + hv];

                std::fill(mem.begin(), mem.end(), 0.0f);
                for (int i = 0; i < DK; ++i) {
                    const float kk = flm::q4nx::bf2f(kp[i]);
                    float* sp = Sh + static_cast<size_t>(i) * DV;
                    for (int j = 0; j < DV; ++j) {
                        sp[j] *= a;
                        mem[j] += sp[j] * kk;
                    }
                }
                for (int j = 0; j < DV; ++j) {
                    mem[j] = b * (flm::q4nx::bf2f(vp[j]) - mem[j]);
                }
                std::fill(o.begin(), o.end(), 0.0f);
                for (int i = 0; i < DK; ++i) {
                    const float kk = flm::q4nx::bf2f(kp[i]);
                    const float qq = flm::q4nx::bf2f(qp[i]) * scale;
                    float* sp = Sh + static_cast<size_t>(i) * DV;
                    for (int j = 0; j < DV; ++j) {
                        sp[j] += kk * mem[j];
                        o[j] += sp[j] * qq;
                    }
                }
                uint16_t* oh = out + static_cast<size_t>(l) * Hv * DV + static_cast<size_t>(hv) * DV;
                for (int j = 0; j < DV; ++j) oh[j] = flm::q4nx::f2bf(o[j]);
            }
        }
    }
}

void gated_rms_norm_inplace(uint16_t* x, const uint16_t* gate, const uint16_t* w, int L, int Hv, int DV, float eps = 1e-6f) {
    const int threads = flm::q4nx::host_threads();
    const int stride = Hv * DV;
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        for (int h = 0; h < Hv; ++h) {
            uint16_t* xr = x + static_cast<size_t>(l) * stride + static_cast<size_t>(h) * DV;
            const uint16_t* gr = gate + static_cast<size_t>(l) * stride + static_cast<size_t>(h) * DV;
            const float inv_rms = 1.0f / std::sqrt(bf16_dot_bf16(xr, xr, DV) / static_cast<float>(DV) + eps);
            int d = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            const __m512 inv_v = _mm512_set1_ps(inv_rms);
            for (; d + 16 <= DV; d += 16) {
                const __m512 y = _mm512_mul_ps(_mm512_mul_ps(load_bf16_as_f32_512(w + d), load_bf16_as_f32_512(xr + d)), inv_v);
                const __m512 res = _mm512_mul_ps(y, load_bf16_as_f32_512(gr + d));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xr + d), f32_to_bf16_rne_512(res));
            }
#endif
            for (; d < DV; ++d) {
                const float y = flm::q4nx::bf2f(xr[d]) * flm::q4nx::bf2f(w[d]) * inv_rms;
                xr[d] = flm::q4nx::f2bf(y * flm::q4nx::bf2f(gr[d]));
            }
        }
    }
}

void rope_rms_batch(uint16_t* tensor,
                    int row_stride,
                    const int* input_idx,
                    int L,
                    int num_heads,
                    const uint16_t* rms_w,
                    int rope_dim,
                    int dh,
                    const float* inv_freq,
                    float eps = 1e-6f) {
    const int half_rope = rope_dim / 2;
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        std::vector<float> cos_v(static_cast<size_t>(half_rope));
        std::vector<float> sin_v(static_cast<size_t>(half_rope));
        const int idxs[3] = {input_idx[l * 3 + 0], input_idx[l * 3 + 1], input_idx[l * 3 + 2]};
        for (int j = 0; j < half_rope; ++j) {
            const float angle = inv_freq[j] * static_cast<float>(idxs[j % 3]);
            cos_v[j] = std::cos(angle);
            sin_v[j] = std::sin(angle);
        }
        uint16_t* tok = tensor + static_cast<size_t>(l) * row_stride;
        for (int h = 0; h < num_heads; ++h) {
            uint16_t* xh = tok + static_cast<size_t>(h) * dh;
            const float inv_rms = 1.0f / std::sqrt(bf16_dot_bf16(xh, xh, dh) / static_cast<float>(dh) + eps);
            int d = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            const __m512 inv_v = _mm512_set1_ps(inv_rms);
            for (; d + 16 <= dh; d += 16) {
                const __m512 y = _mm512_mul_ps(_mm512_mul_ps(load_bf16_as_f32_512(xh + d), load_bf16_as_f32_512(rms_w + d)), inv_v);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xh + d), f32_to_bf16_rne_512(y));
            }
#endif
            for (; d < dh; ++d) {
                xh[d] = flm::q4nx::f2bf(flm::q4nx::bf2f(xh[d]) * flm::q4nx::bf2f(rms_w[d]) * inv_rms);
            }
            for (int j = 0; j < half_rope; ++j) {
                const float lv = flm::q4nx::bf2f(xh[j]);
                const float rv = flm::q4nx::bf2f(xh[half_rope + j]);
                const float c = cos_v[j];
                const float s = sin_v[j];
                xh[j] = flm::q4nx::f2bf(lv * c - rv * s);
                xh[half_rope + j] = flm::q4nx::f2bf(lv * s + rv * c);
            }
        }
    }
}

void causal_gqa_host(uint16_t* out,
                     const uint16_t* q,
                     const uint16_t* k_cache,
                     const uint16_t* v_cache,
                     int L_q,
                     int L_kv,
                     int num_heads,
                     int num_kv_heads,
                     int DH,
                     int q_pos_begin,
                     int k_stride,
                     int v_stride) {
    const int groups = num_heads / num_kv_heads;
    const int q_stride = num_heads * DH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    if (k_stride == num_kv_heads * DH && v_stride == num_kv_heads * DH &&
        q_pos_begin >= 0 && L_q > 0 && q_pos_begin + L_q <= L_kv) {
        flm::q4nx::gqa_attention_linear_host(
            out, q, k_cache, v_cache, L_q, q_pos_begin,
            static_cast<uint32_t>(num_heads), static_cast<uint32_t>(num_kv_heads),
            static_cast<uint32_t>(DH), scale, /*window_size=*/0);
        return;
    }
    const int threads = flm::q4nx::host_threads();

    #pragma omp parallel num_threads(threads)
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> acc;
        if (static_cast<int>(scores.size()) < std::max(1, L_kv)) scores.resize(static_cast<size_t>(std::max(1, L_kv)));
        if (static_cast<int>(acc.size()) < DH) acc.resize(static_cast<size_t>(DH));
        #pragma omp for collapse(2) schedule(static)
        for (int l = 0; l < L_q; ++l) {
            for (int h = 0; h < num_heads; ++h) {
                uint16_t* o = out + static_cast<size_t>(l) * q_stride + static_cast<size_t>(h) * DH;
                const int j1 = std::min(q_pos_begin + l, L_kv - 1);
                if (j1 < 0) {
                    std::memset(o, 0, static_cast<size_t>(DH) * sizeof(uint16_t));
                    continue;
                }
                const int kv_len = j1 + 1;
                const int hk = h / groups;
                const uint16_t* qh = q + static_cast<size_t>(l) * q_stride + static_cast<size_t>(h) * DH;
                const uint16_t* k0 = k_cache + static_cast<size_t>(hk) * DH;
                const uint16_t* v0 = v_cache + static_cast<size_t>(hk) * DH;
                float mx = 0.0f;
                flm::q4nx::gqa_scores_strided_run(scores.data(), qh, k0, static_cast<size_t>(k_stride), kv_len, static_cast<uint32_t>(DH), scale, mx, true);
                flm::q4nx::gqa_softmax_inplace(scores.data(), kv_len, mx);
                std::fill_n(acc.data(), DH, 0.0f);
                flm::q4nx::gqa_v_accum_strided_run(acc.data(), scores.data(), v0, static_cast<size_t>(v_stride), kv_len, static_cast<uint32_t>(DH));
                flm::q4nx::gqa_store_bf16(o, acc.data(), static_cast<uint32_t>(DH));
            }
        }
    }
}

void attn_gate_mul_inplace(uint16_t* out, const uint16_t* g, size_t n) {
    const int threads = flm::q4nx::host_threads();
#if FLM_Q4NX_HAS_AVX512
    const int64_t nvec = static_cast<int64_t>(n / 16);
    #pragma omp parallel for num_threads(threads) schedule(static) if (n >= 16384)
    for (int64_t v = 0; v < nvec; ++v) {
        const size_t i = static_cast<size_t>(v) * 16;
        const __m512 gv = flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g + i)));
        const __m512 ov = flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i)));
        const __m512 sig = flm::q4nx::sigmoid_ps_avx512(gv);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), flm::q4nx::f2bf_512(_mm512_mul_ps(ov, sig)));
    }
    for (size_t i = static_cast<size_t>(nvec) * 16; i < n; ++i) {
        out[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(out[i]) * flm::q4nx::sigmoidf(flm::q4nx::bf2f(g[i])));
    }
#else
    #pragma omp parallel for num_threads(threads) schedule(static) if (n >= 8192)
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        out[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(out[i]) * flm::q4nx::sigmoidf(flm::q4nx::bf2f(g[i])));
    }
#endif
}

void exp_glu_interleaved(uint16_t* hid, const uint16_t* upgate, int L, int intermediate_size, int slab) {
    const int slices = intermediate_size / slab;
    const int slice_stride = 2 * slab;
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const uint16_t* src = upgate + static_cast<size_t>(l) * intermediate_size * 2;
        uint16_t* dst = hid + static_cast<size_t>(l) * intermediate_size;
        for (int s = 0; s < slices; ++s) {
            const uint16_t* up_s = src + static_cast<size_t>(s) * slice_stride;
            const uint16_t* gate_s = up_s + slab;
            uint16_t* out_s = dst + static_cast<size_t>(s) * slab;
            int i = 0;
#if FLM_Q4NX_HAS_AVX512
            for (; i + 16 <= slab; i += 16) {
                const __m512 uv = flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(up_s + i)));
                const __m512 gv = flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate_s + i)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_s + i),
                                    flm::q4nx::f2bf_512(_mm512_mul_ps(uv, flm::q4nx::silu_ps_avx512(gv))));
            }
#endif
            for (; i < slab; ++i) {
                out_s[i] = flm::q4nx::f2bf(flm::q4nx::bf2f(up_s[i]) * flm::q4nx::siluf(flm::q4nx::bf2f(gate_s[i])));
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
    const int n_blocks = N_pad / tile_n;
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint16_t> tile(static_cast<size_t>(tile_n) * K_pad);
        #pragma omp for schedule(static)
        for (int nb = 0; nb < n_blocks; ++nb) {
            const int n0 = nb * tile_n;
            flm::qwen3_5vl_aie2::unpack_vision_blocked_bf16_tile(
                w_blocked, K_pad, tile_n, tile_k, tile.data(), K_pad, n0, 0, tile_n, K_pad);
            for (int m = 0; m < M; ++m) {
                const uint16_t* xr = x + static_cast<size_t>(m) * K_pad;
                uint16_t* yr = y + static_cast<size_t>(m) * N_pad + n0;
                for (int r = 0; r < tile_n; ++r) {
                    const uint16_t* wr = tile.data() + static_cast<size_t>(r) * K_pad;
                    yr[r] = flm::q4nx::f2bf(bf16_dot_bf16(xr, wr, K_pad));
                }
            }
        }
    }
}

void apply_vision_bias_gelu(uint16_t* data, const uint16_t* bias, int M, int N_pad, int N_real, bool do_gelu) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (static_cast<int64_t>(M) * N_pad > 8192)
    for (int m = 0; m < M; ++m) {
        uint16_t* row = data + static_cast<size_t>(m) * N_pad;
        if (do_gelu) {
            flm::q4nx::bias_gelu_tanh_bf16(row, bias, N_real);
        } else if (bias) {
            flm::q4nx::residual_add(row, bias, static_cast<size_t>(N_real));
        }
        if (N_pad > N_real) {
            std::memset(row + N_real, 0, static_cast<size_t>(N_pad - N_real) * sizeof(uint16_t));
        }
    }
}

}  // namespace

namespace flm::qwen3_5vl_aie2 {

struct Aie2Bridge::State {
    static constexpr uint64_t kNoBo = static_cast<uint64_t>(-1);
    struct LayerQ4Mv {
        flm::aie2::Q4MvWeightBo bo;
        uint64_t linear_qkv = kNoBo;
        uint64_t linear_g = kNoBo;
        uint64_t linear_o = kNoBo;
        uint64_t attn_q = kNoBo;
        uint64_t attn_k = kNoBo;
        uint64_t attn_v = kNoBo;
        uint64_t attn_g = kNoBo;
        uint64_t attn_o = kNoBo;
        uint64_t upgate = kNoBo;
        uint64_t down = kNoBo;
    };

    // runner MUST precede q4mv_layers so weight BOs destroy before XRT hw_context.
    mutable flm::q4nx::Aie2LinearRunner runner;
    std::vector<LayerQ4Mv> q4mv_layers;
    int prefill_min = 16;
    int vision_min = 16;
    bool profile = false;

    void dequant_mm(uint16_t* y,
                    int ldy,
                    const uint8_t* w,
                    const uint16_t* x,
                    int ldx,
                    int L,
                    int K,
                    int N,
                    bool is_q80,
                    int vblocks,
                    int streams) const {
        if (L <= 0 || K <= 0 || N <= 0) return;
        flm::aie2::GemmEngine* gemm = runner.gemm_engine();
        if (gemm && gemm->ready() && L >= prefill_min) {
            const flm::aie2::TileBFillerStrided filler =
                [w, K, is_q80, vblocks, streams](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_layout_submatrix_bf16(
                        w, K, is_q80, vblocks, streams, dst, dst_stride, n0, k0, n_valid, k_valid);
                };
            if (gemm->gemm_bf16_tiled(L, K, N, x, ldx, y, ldy, filler)) {
                return;
            }
        }
        dequant_mm_host(y, ldy, w, x, ldx, L, K, N, is_q80, vblocks, streams);
    }

    void layer_mm(int li,
                  uint64_t bo_off,
                  uint16_t* y,
                  int ldy,
                  const uint8_t* fallback_w,
                  const uint16_t* x,
                  int ldx,
                  int L,
                  int K,
                  int N) const {
        if (L <= 0 || K <= 0 || N <= 0) return;
        if (li >= 0 && static_cast<size_t>(li) < q4mv_layers.size() && bo_off != kNoBo) {
            const auto& bo = q4mv_layers[static_cast<size_t>(li)].bo;
            if (bo.valid()) {
                flm::q4nx::qmat qm{bo.ptr + bo_off, N, K, /*is_signed=*/false, /*vblocks=*/2, 0, 0};
                runner.linear_bo(y, ldy, qm, bo, bo_off, x, ldx, L, "qwen3_5_q41");
                return;
            }
        }
        dequant_mm(y, ldy, fallback_w, x, ldx, L, K, N, /*is_q80=*/false, /*vblocks=*/2, /*streams=*/1);
    }
};

Aie2Bridge::~Aie2Bridge() = default;

std::unique_ptr<Aie2Bridge> Aie2Bridge::try_create(npu_xclbin_manager* npu_instance,
                                                   const std::string& exec_path) {
    if (npu_instance == nullptr || npu_instance->get_device_gen() != npu_device::device_npu1) {
        return nullptr;
    }
    auto bridge = std::unique_ptr<Aie2Bridge>(new Aie2Bridge());
    bridge->st_ = std::make_unique<State>();
    auto& s = *bridge->st_;
    if (const char* e = std::getenv("FLM_AIE2_PROFILE")) s.profile = (std::atoi(e) != 0);
    s.prefill_min = parse_env_int("FLM_AIE2_QWEN3_5VL_PREFILL_MIN", 16, 1, 4096);
    s.vision_min = parse_env_int("FLM_AIE2_QWEN3_5VL_VISION_MIN", 16, 1, 4096);

    (void)s.runner.init(npu_instance, exec_path, "qwen3_5vl_npu",
                        s.prefill_min, /*max_k=*/0, /*max_n=*/0, nullptr, /*enable_decode_npu=*/true);
    return bridge;
}

bool Aie2Bridge::prepare_layer_q4mv(int layer_idx, bool is_attn, const LayerConfig& cfg, const uint8_t* proj_weights) {
    if (!st_ || layer_idx < 0 || !proj_weights || !st_->runner.decode_ready()) {
        return false;
    }
    auto& s = *st_;
    if (static_cast<size_t>(layer_idx) >= s.q4mv_layers.size()) {
        s.q4mv_layers.resize(static_cast<size_t>(layer_idx) + 1u);
    }
    auto& L = s.q4mv_layers[static_cast<size_t>(layer_idx)];
    L = State::LayerQ4Mv{};

    struct ProjInfo {
        size_t src_off;
        int K;
        int N;
        uint64_t* dst_off;
    };
    std::vector<ProjInfo> projs;
    if (!is_attn) {
        projs.push_back({cfg.linear_qkv_offset, cfg.D, cfg.Linear_DQKV, &L.linear_qkv});
        projs.push_back({cfg.linear_g_offset, cfg.D, cfg.Linear_DV, &L.linear_g});
        projs.push_back({cfg.linear_o_offset, cfg.Linear_DV, cfg.D, &L.linear_o});
    } else {
        projs.push_back({cfg.attn_q_offset, cfg.D, cfg.DQ, &L.attn_q});
        projs.push_back({cfg.attn_k_offset, cfg.D, cfg.DK, &L.attn_k});
        projs.push_back({cfg.attn_v_offset, cfg.D, cfg.DV, &L.attn_v});
        projs.push_back({cfg.attn_g_offset, cfg.D, cfg.DQ, &L.attn_g});
        projs.push_back({cfg.attn_o_offset, cfg.DQ, cfg.D, &L.attn_o});
    }
    projs.push_back({cfg.upgate_offset, cfg.D, cfg.intermediate_size * 2, &L.upgate});
    projs.push_back({cfg.down_offset, cfg.intermediate_size, cfg.D, &L.down});

    uint64_t total_bytes = 0;
    bool all_packable = true;
    std::vector<uint64_t> offs(projs.size(), State::kNoBo);
    for (size_t i = 0; i < projs.size(); ++i) {
        const int K = projs[i].K;
        const int N = projs[i].N;
        if (K > 0 && N > 0 && (N % flm::aie2::kQ4MvRowGroup) == 0 && (K % flm::aie2::kQ4MvColUnit) == 0) {
            total_bytes = (total_bytes + 63ull) & ~uint64_t{63};
            offs[i] = total_bytes;
            total_bytes += flm::aie2::q4mv_weight_bytes(N, K);
        } else {
            all_packable = false;
        }
    }
    if (total_bytes == 0) {
        return false;
    }
    L.bo = s.runner.alloc_weight_bo(static_cast<size_t>(total_bytes));
    if (!L.bo.valid()) {
        return false;
    }
    for (size_t i = 0; i < projs.size(); ++i) {
        if (offs[i] == State::kNoBo) continue;
        if (flm::aie2::repack_q4k_4736_to_q4mv_5120(
                L.bo.ptr + offs[i], proj_weights + projs[i].src_off,
                projs[i].N, projs[i].K, /*src_vblocks=*/2, /*src_streams=*/1)) {
            *projs[i].dst_off = offs[i];
        } else {
            all_packable = false;
        }
    }
    L.bo.sync_to_device();
    return all_packable;
}

void Aie2Bridge::forward_layers(const LayerConfig& cfg,
                                const std::vector<LayerBuffers>& layers,
                                uint16_t* residual,
                                int L,
                                int L_begin,
                                const int* input_idx,
                                const std::function<void(int, const uint16_t*)>& layer_tap) const {
    if (!st_ || L <= 0) return;
    const auto& s = *st_;

    std::vector<uint16_t> x_norm(static_cast<size_t>(L) * cfg.D);
    std::vector<uint16_t> block_out(static_cast<size_t>(L) * cfg.D);
    std::vector<uint16_t> upgate(static_cast<size_t>(L) * cfg.intermediate_size * 2);
    std::vector<uint16_t> hid(static_cast<size_t>(L) * cfg.intermediate_size);

    // Linear layer scratch
    std::vector<uint16_t> lin_qkv(static_cast<size_t>(L + cfg.conv_kernel_size - 1) * cfg.Linear_DQKV);
    std::vector<uint16_t> lin_conv(static_cast<size_t>(L) * cfg.Linear_DQKV);
    std::vector<uint16_t> lin_gate(static_cast<size_t>(L) * cfg.Linear_DV);
    std::vector<uint16_t> lin_mix(static_cast<size_t>(L) * cfg.Linear_DV);
    std::vector<float> lin_alpha(static_cast<size_t>(L) * cfg.linear_num_v_heads);
    std::vector<float> lin_beta(static_cast<size_t>(L) * cfg.linear_num_v_heads);

    // Full-attention layer scratch
    std::vector<uint16_t> attn_q(static_cast<size_t>(L) * cfg.DQ);
    std::vector<uint16_t> attn_k(static_cast<size_t>(L) * cfg.DK);
    std::vector<uint16_t> attn_v(static_cast<size_t>(L) * cfg.DV);
    std::vector<uint16_t> attn_g(static_cast<size_t>(L) * cfg.DQ);
    std::vector<uint16_t> attn_mix(static_cast<size_t>(L) * cfg.DQ);

    for (int li = 0; li < cfg.num_hidden_layers; ++li) {
        const auto& lb = layers[static_cast<size_t>(li)];
        const bool is_attn = (li % cfg.full_attention_interval) == (cfg.full_attention_interval - 1);

        const auto* qm_layer = (static_cast<size_t>(li) < s.q4mv_layers.size())
                                   ? &s.q4mv_layers[static_cast<size_t>(li)]
                                   : nullptr;

        // 1. Input RMSNorm
        rms_norm_rows(x_norm.data(), residual, lb.rms_weights, L, cfg.D);

        if (!is_attn) {
            // 2a. Gated DeltaNet linear-attention block
            const int hist = cfg.conv_kernel_size - 1;
            const size_t conv_state_elems = static_cast<size_t>(hist) * cfg.Linear_DQKV;

            {
                auto shared_a = s.runner.share_input_a(x_norm.data(), L, cfg.D, cfg.D);
                // Project QKV into rows [hist .. hist + L)
                s.layer_mm(li, qm_layer ? qm_layer->linear_qkv : State::kNoBo,
                           lin_qkv.data() + conv_state_elems, cfg.Linear_DQKV,
                           lb.proj_weights ? lb.proj_weights + cfg.linear_qkv_offset : nullptr,
                           x_norm.data(), cfg.D, L, cfg.D, cfg.Linear_DQKV);

                // Gate (z) projection + SiLU (shares input x_norm with QKV)
                s.layer_mm(li, qm_layer ? qm_layer->linear_g : State::kNoBo,
                           lin_gate.data(), cfg.Linear_DV,
                           lb.proj_weights ? lb.proj_weights + cfg.linear_g_offset : nullptr,
                           x_norm.data(), cfg.D, L, cfg.D, cfg.Linear_DV);
            }

            // Swap conv history state at front of kv_cache
            std::memcpy(lin_qkv.data(), lb.kv_cache, conv_state_elems * sizeof(uint16_t));
            std::memcpy(lb.kv_cache, lin_qkv.data() + static_cast<size_t>(L) * cfg.Linear_DQKV,
                        conv_state_elems * sizeof(uint16_t));

            // Causal Conv1D + SiLU + L2-norm on Q & K heads
            conv1d_silu_l2norm(lin_conv.data(), lin_qkv.data(), lb.rope_or_ssm_weights,
                               L, cfg.Linear_DQKV, cfg.conv_kernel_size,
                               2 * cfg.linear_num_qk_heads, cfg.linear_qk_head_dim);

            silu_inplace(lin_gate.data(), static_cast<size_t>(L) * cfg.Linear_DV);

            // Alpha & beta projections + activations
            const uint8_t* ssm_bytes = reinterpret_cast<const uint8_t*>(lb.rope_or_ssm_weights);
            const float* A_ptr = reinterpret_cast<const float*>(ssm_bytes + cfg.linear_A_offset);
            const float* dt_ptr = reinterpret_cast<const float*>(ssm_bytes + cfg.linear_dt_offset);
            compute_alpha_beta(lin_alpha.data(), lin_beta.data(),
                               lb.alpha_proj_cpu, lb.beta_proj_cpu, x_norm.data(),
                               A_ptr, dt_ptr, L, cfg.D, cfg.linear_num_v_heads);

            // Gated DeltaNet recurrent state update
            float* S_ptr = reinterpret_cast<float*>(lb.kv_cache + cfg.s_offset_bf16);
            gated_delta_net_host(lin_mix.data(), S_ptr, lin_conv.data(), cfg.Linear_DQKV,
                                 0, cfg.Linear_DQ, cfg.Linear_DQ + cfg.Linear_DK,
                                 lin_alpha.data(), lin_beta.data(), L,
                                 cfg.linear_num_qk_heads, cfg.linear_num_v_heads,
                                 cfg.linear_qk_head_dim, cfg.linear_v_head_dim);

            // Gated RMSNorm
            const uint16_t* ssm_norm_w = reinterpret_cast<const uint16_t*>(ssm_bytes + cfg.linear_ssm_norm_offset);
            gated_rms_norm_inplace(lin_mix.data(), lin_gate.data(), ssm_norm_w,
                                   L, cfg.linear_num_v_heads, cfg.linear_v_head_dim);

            // Output projection
            s.layer_mm(li, qm_layer ? qm_layer->linear_o : State::kNoBo,
                       block_out.data(), cfg.D,
                       lb.proj_weights ? lb.proj_weights + cfg.linear_o_offset : nullptr,
                       lin_mix.data(), cfg.Linear_DV, L, cfg.Linear_DV, cfg.D);
        } else {
            // 2b. Full gated attention block
            {
                auto shared_a = s.runner.share_input_a(x_norm.data(), L, cfg.D, cfg.D);
                s.layer_mm(li, qm_layer ? qm_layer->attn_q : State::kNoBo,
                           attn_q.data(), cfg.DQ, lb.proj_weights ? lb.proj_weights + cfg.attn_q_offset : nullptr,
                           x_norm.data(), cfg.D, L, cfg.D, cfg.DQ);
                s.layer_mm(li, qm_layer ? qm_layer->attn_k : State::kNoBo,
                           attn_k.data(), cfg.DK, lb.proj_weights ? lb.proj_weights + cfg.attn_k_offset : nullptr,
                           x_norm.data(), cfg.D, L, cfg.D, cfg.DK);
                s.layer_mm(li, qm_layer ? qm_layer->attn_v : State::kNoBo,
                           attn_v.data(), cfg.DV, lb.proj_weights ? lb.proj_weights + cfg.attn_v_offset : nullptr,
                           x_norm.data(), cfg.D, L, cfg.D, cfg.DV);
                s.layer_mm(li, qm_layer ? qm_layer->attn_g : State::kNoBo,
                           attn_g.data(), cfg.DQ, lb.proj_weights ? lb.proj_weights + cfg.attn_g_offset : nullptr,
                           x_norm.data(), cfg.D, L, cfg.D, cfg.DQ);
            }

            const uint16_t* q_norm_w = lb.rope_or_ssm_weights + cfg.RoPE_DIM;
            const uint16_t* k_norm_w = lb.rope_or_ssm_weights + cfg.RoPE_DIM + cfg.DH;
            rope_rms_batch(attn_q.data(), cfg.DQ, input_idx, L, cfg.num_heads,
                           q_norm_w, cfg.RoPE_DIM, cfg.DH, cfg.inv_freq);
            rope_rms_batch(attn_k.data(), cfg.DK, input_idx, L, cfg.num_kv_heads,
                           k_norm_w, cfg.RoPE_DIM, cfg.DH, cfg.inv_freq);

            // Append K and V to KV cache
            const size_t half = lb.kv_cache_elems / 2;
            uint16_t* k_cache = lb.kv_cache;
            uint16_t* v_cache = lb.kv_cache + half;
            std::memcpy(k_cache + static_cast<size_t>(L_begin) * cfg.DK, attn_k.data(),
                        static_cast<size_t>(L) * cfg.DK * sizeof(uint16_t));
            std::memcpy(v_cache + static_cast<size_t>(L_begin) * cfg.DV, attn_v.data(),
                        static_cast<size_t>(L) * cfg.DV * sizeof(uint16_t));

            // Causal GQA attention
            causal_gqa_host(attn_mix.data(), attn_q.data(), k_cache, v_cache,
                            L, L_begin + L, cfg.num_heads, cfg.num_kv_heads, cfg.DH,
                            L_begin, cfg.DK, cfg.DV);

            // Sigmoid gate + output projection
            attn_gate_mul_inplace(attn_mix.data(), attn_g.data(), static_cast<size_t>(L) * cfg.DQ);
            s.layer_mm(li, qm_layer ? qm_layer->attn_o : State::kNoBo,
                       block_out.data(), cfg.D, lb.proj_weights ? lb.proj_weights + cfg.attn_o_offset : nullptr,
                       attn_mix.data(), cfg.DQ, L, cfg.DQ, cfg.D);
        }

        // 3. Residual add + post-attention RMSNorm
        add_rows_inplace(residual, block_out.data(), static_cast<size_t>(L) * cfg.D);
        rms_norm_rows(x_norm.data(), residual, lb.rms_weights + cfg.D, L, cfg.D);

        // 4. SwiGLU MLP (interleaved 512-row up/gate slices + down)
        s.layer_mm(li, qm_layer ? qm_layer->upgate : State::kNoBo,
                   upgate.data(), cfg.intermediate_size * 2,
                   lb.proj_weights ? lb.proj_weights + cfg.upgate_offset : nullptr,
                   x_norm.data(), cfg.D, L, cfg.D, cfg.intermediate_size * 2);
        exp_glu_interleaved(hid.data(), upgate.data(), L, cfg.intermediate_size, cfg.upgate_slab);
        s.layer_mm(li, qm_layer ? qm_layer->down : State::kNoBo,
                   block_out.data(), cfg.D,
                   lb.proj_weights ? lb.proj_weights + cfg.down_offset : nullptr,
                   hid.data(), cfg.intermediate_size, L, cfg.intermediate_size, cfg.D);

        // 5. MLP residual add
        add_rows_inplace(residual, block_out.data(), static_cast<size_t>(L) * cfg.D);
        if (layer_tap) {
            layer_tap(li, residual);
        }
    }
}

void Aie2Bridge::run_lm_head(uint16_t* logits_out,
                             const uint8_t* lm_head_w,
                             const uint16_t* hidden,
                             const uint16_t* final_rms_w,
                             int D,
                             int vocab_size) const {
    run_lm_head_batch(logits_out, lm_head_w, hidden, final_rms_w, 1, D, vocab_size);
}

void Aie2Bridge::run_lm_head_batch(uint16_t* logits_out,
                                   const uint8_t* lm_head_w,
                                   const uint16_t* hidden,
                                   const uint16_t* final_rms_w,
                                   int L,
                                   int D,
                                   int vocab_size) const {
    if (!st_ || L <= 0 || D <= 0 || vocab_size <= 0) return;
    std::vector<uint16_t> normed(static_cast<size_t>(L) * D);
    rms_norm_rows(normed.data(), hidden, final_rms_w, L, D);
    st_->dequant_mm(logits_out, vocab_size, lm_head_w, normed.data(), D,
                    L, D, vocab_size, /*is_q80=*/true, /*vblocks=*/4, /*streams=*/2);
}

void Aie2Bridge::vision_mm(uint16_t* y,
                           const uint16_t* x,
                           const uint16_t* w_with_bias,
                           int M,
                           int K_pad,
                           int N_pad,
                           int N_real,
                           int tile_n,
                           int tile_k,
                           bool do_gelu) const {
    if (M <= 0 || K_pad <= 0 || N_pad <= 0) return;
    const uint16_t* bias = w_with_bias;
    const uint16_t* w_blocked = w_with_bias + N_pad;

    bool ok = false;
    flm::aie2::GemmEngine* gemm = st_ ? st_->runner.gemm_engine() : nullptr;
    if (gemm && gemm->ready() && M >= st_->vision_min) {
        const flm::aie2::TileBFillerStrided filler =
            [w_blocked, K_pad, tile_n, tile_k](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                unpack_vision_blocked_bf16_tile(w_blocked, K_pad, tile_n, tile_k, dst, dst_stride, n0, k0, n_valid, k_valid);
            };
        ok = gemm->gemm_bf16_tiled(M, K_pad, N_pad, x, K_pad, y, N_pad, filler);
    }
    if (!ok) {
        vision_host_blocked_matmul(y, x, w_blocked, M, K_pad, N_pad, tile_n, tile_k);
    }
    apply_vision_bias_gelu(y, bias, M, N_pad, N_real, do_gelu);
}

void Aie2Bridge::vision_mha(uint16_t* out,
                            const uint16_t* qkv,
                            const std::vector<int>& cu_seqlens,
                            int num_heads,
                            int head_dim,
                            int H_real,
                            int H_pad) const {
    flm::q4nx::gqa_bidirectional_qkv_strided_host(out, qkv, cu_seqlens, num_heads, head_dim, H_real, H_pad);
}

void Aie2Bridge::flush_profile() const {
    if (!st_) return;
    st_->runner.flush_profile();
}

void Aie2Bridge::register_engine(const void* engine) const {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_qwen3_5vl_live_mtx);
    g_qwen3_5vl_live_flushers[engine] = [bridge = this]() {
        if (bridge) bridge->flush_profile();
    };
}

void Aie2Bridge::unregister_engine(const void* engine) {
    std::lock_guard<std::mutex> lock(g_qwen3_5vl_live_mtx);
    g_qwen3_5vl_live_flushers.erase(engine);
}

}  // namespace flm::qwen3_5vl_aie2

extern "C" FLM_AIE2_EXPORT void qwen3_5vl_npu_flush_profile(void* engine) {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_qwen3_5vl_live_mtx);
    auto it = g_qwen3_5vl_live_flushers.find(engine);
    if (it != g_qwen3_5vl_live_flushers.end() && it->second) {
        it->second();
    }
}
