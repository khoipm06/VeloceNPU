// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4_K/Q8_0 adapter for hunyuan_npu (Hy-MT2 / Hy-MT3 1.8B).

#include "hunyuan_npu_aie2.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "modules/aie2_gemm.hpp"
#include "modules/aie2_q4nx_host.hpp"

namespace {

std::mutex g_hunyuan_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_hunyuan_live_flushers;

using flm::hunyuan_aie2::bf16_to_f32;
using flm::hunyuan_aie2::f32_to_bf16_rne;
using flm::hunyuan_aie2::kQ4kChunkBytes;
using flm::hunyuan_aie2::kQ4kCols;
using flm::hunyuan_aie2::kQ4kGroup;
using flm::hunyuan_aie2::kQ4kGroups;
using flm::hunyuan_aie2::kQ4kMinBytes;
using flm::hunyuan_aie2::kQ4kNibbleBytes;
using flm::hunyuan_aie2::kQ4kRows;
using flm::hunyuan_aie2::kQ4kScaleBytes;
using flm::hunyuan_aie2::kQ80ChunkBytes;
using flm::hunyuan_aie2::kQ80Cols;
using flm::hunyuan_aie2::kQ80Group;
using flm::hunyuan_aie2::kQ80Groups;
using flm::hunyuan_aie2::kQ80Rows;
using flm::hunyuan_aie2::kQ80ScaleBytes;

inline int host_threads() {
    static const int n = [] {
        if (const char* e = std::getenv("FLM_AIE2_THREADS")) {
            const int v = std::atoi(e);
            if (v > 0) return v;
        }
        const int procs = omp_get_num_procs();
        return std::max(1, procs >= 8 ? procs / 2 : procs);
    }();
    return n;
}

inline __m512 load_bf16x16(const bf16* p) {
    const __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
}

inline __m256i store_bf16x16(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
}

/// Exact HunYuanRMSNorm across L rows: rounds (x * inv_rms) to BF16 before multiplying weight `w`.
void hunyuan_rms_norm_rows(bf16* y, const bf16* x, const bf16* w, int L, int D, float eps) {
    const int nt = host_threads();
#pragma omp parallel for num_threads(nt) schedule(static) if (L >= 4)
    for (int l = 0; l < L; ++l) {
        const bf16* xr = x + static_cast<size_t>(l) * D;
        bf16* yr = y + static_cast<size_t>(l) * D;
        __m512 sum_v = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= D; i += 16) {
            const __m512 xv = load_bf16x16(xr + i);
            sum_v = _mm512_fmadd_ps(xv, xv, sum_v);
        }
        float sum_sq = _mm512_reduce_add_ps(sum_v);
        for (; i < D; ++i) {
            const float v = static_cast<float>(xr[i]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + eps);
        const __m512 inv_v = _mm512_set1_ps(inv_rms);
        i = 0;
        for (; i + 16 <= D; i += 16) {
            const __m512 xv = load_bf16x16(xr + i);
            const __m512 wv = load_bf16x16(w + i);
            const __m256i normed_bf = store_bf16x16(_mm512_mul_ps(xv, inv_v));
            const __m512 normed_f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(normed_bf), 16));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + i), store_bf16x16(_mm512_mul_ps(wv, normed_f)));
        }
        for (; i < D; ++i) {
            const bf16 normed = static_cast<bf16>(static_cast<float>(xr[i]) * inv_rms);
            yr[i] = static_cast<bf16>(static_cast<float>(w[i]) * static_cast<float>(normed));
        }
    }
}

/// HunYuanAttention: full-head RoPE first, then per-head HunYuanRMSNorm.
void rope_then_qk_rms_rows(bf16* tensor, int L, int num_heads, int DH,
                           const bf16* norm_w, const float* rope_cos_ptr, const float* rope_sin_ptr, float eps) {
    const int D = num_heads * DH;
    const int half = DH / 2;
    const int nt = host_threads();
#pragma omp parallel for num_threads(nt) schedule(static) if (L >= 2)
    for (int l = 0; l < L; ++l) {
        const float* cos_t = rope_cos_ptr + static_cast<size_t>(l) * half;
        const float* sin_t = rope_sin_ptr + static_cast<size_t>(l) * half;
        bf16* row = tensor + static_cast<size_t>(l) * D;
        for (int h = 0; h < num_heads; ++h) {
            bf16* head = row + static_cast<size_t>(h) * DH;
            bf16* left = head;
            bf16* right = head + half;
            int i = 0;
            for (; i + 16 <= half; i += 16) {
                const __m512 lv = load_bf16x16(left + i);
                const __m512 rv = load_bf16x16(right + i);
                const __m512 cv = _mm512_loadu_ps(cos_t + i);
                const __m512 sv = _mm512_loadu_ps(sin_t + i);
                const __m512 nl = _mm512_fmsub_ps(lv, cv, _mm512_mul_ps(rv, sv));
                const __m512 nr = _mm512_fmadd_ps(lv, sv, _mm512_mul_ps(rv, cv));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(left + i), store_bf16x16(nl));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(right + i), store_bf16x16(nr));
            }
            for (; i < half; ++i) {
                const float lv = static_cast<float>(left[i]);
                const float rv = static_cast<float>(right[i]);
                left[i] = static_cast<bf16>(lv * cos_t[i] - rv * sin_t[i]);
                right[i] = static_cast<bf16>(lv * sin_t[i] + rv * cos_t[i]);
            }
            // Per-head HunYuanRMSNorm after RoPE.
            __m512 sum_v = _mm512_setzero_ps();
            i = 0;
            for (; i + 16 <= DH; i += 16) {
                const __m512 hv = load_bf16x16(head + i);
                sum_v = _mm512_fmadd_ps(hv, hv, sum_v);
            }
            float sum_sq = _mm512_reduce_add_ps(sum_v);
            for (; i < DH; ++i) {
                const float v = static_cast<float>(head[i]);
                sum_sq += v * v;
            }
            const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(DH) + eps);
            const __m512 inv_v = _mm512_set1_ps(inv_rms);
            i = 0;
            for (; i + 16 <= DH; i += 16) {
                const __m512 hv = load_bf16x16(head + i);
                const __m512 wv = load_bf16x16(norm_w + i);
                const __m256i normed_bf = store_bf16x16(_mm512_mul_ps(hv, inv_v));
                const __m512 normed_f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(normed_bf), 16));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(head + i), store_bf16x16(_mm512_mul_ps(wv, normed_f)));
            }
            for (; i < DH; ++i) {
                const bf16 normed = static_cast<bf16>(static_cast<float>(head[i]) * inv_rms);
                head[i] = static_cast<bf16>(static_cast<float>(norm_w[i]) * static_cast<float>(normed));
            }
        }
    }
}

/// Fused AVX-512 L=1 Q4_K matvec: y[N] = x[K] * W[N, K]^T directly over raw 32x256 chunks.
void q4k_matvec_bf16(bf16* y, const bf16* x, const uint8_t* blocks, int K, int N) {
    const int row_blocks = N / kQ4kRows;
    const int col_blocks = K / kQ4kCols;
    const int nt = host_threads();
    std::vector<float> xf(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) xf[static_cast<size_t>(k)] = static_cast<float>(x[k]);

    const __m128i low_mask = _mm_set1_epi8(0x0F);
#pragma omp parallel for num_threads(nt) schedule(static)
    for (int rb = 0; rb < row_blocks; ++rb) {
        __m512 acc_even = _mm512_setzero_ps();
        __m512 acc_odd = _mm512_setzero_ps();

        for (int cb = 0; cb < col_blocks; ++cb) {
            const uint8_t* chunk = blocks + (static_cast<size_t>(rb) * col_blocks + cb) * kQ4kChunkBytes;
            const uint8_t* s8 = chunk;
            const uint8_t* m8 = chunk + kQ4kScaleBytes;
            const uint8_t* quants = m8 + kQ4kMinBytes;
            const auto* S = reinterpret_cast<const uint16_t*>(quants + kQ4kNibbleBytes);
            const auto* M = S + kQ4kRows;

            // Split S and M into even (0,2,...,30) and odd (1,3,...,31) 16-lane vectors.
            alignas(64) float s_even[16], s_odd[16], m_even[16], m_odd[16];
            for (int i = 0; i < 16; ++i) {
                s_even[i] = bf16_to_f32(S[2 * i]);
                s_odd[i] = bf16_to_f32(S[2 * i + 1]);
                m_even[i] = bf16_to_f32(M[2 * i]);
                m_odd[i] = bf16_to_f32(M[2 * i + 1]);
            }
            const __m512 vSe = _mm512_load_ps(s_even);
            const __m512 vSo = _mm512_load_ps(s_odd);
            const __m512 vMe = _mm512_load_ps(m_even);
            const __m512 vMo = _mm512_load_ps(m_odd);

            const float* xb = xf.data() + static_cast<size_t>(cb) * kQ4kCols;
            for (int g = 0; g < kQ4kGroups; ++g) {
                const uint8_t* sg = s8 + g * kQ4kRows;
                const uint8_t* mg = m8 + g * kQ4kRows;
                alignas(64) float sge[16], sgo[16], mge[16], mgo[16];
                for (int i = 0; i < 16; ++i) {
                    sge[i] = static_cast<float>(sg[2 * i]);
                    sgo[i] = static_cast<float>(sg[2 * i + 1]);
                    mge[i] = static_cast<float>(mg[2 * i]);
                    mgo[i] = static_cast<float>(mg[2 * i + 1]);
                }
                const __m512 sc_e = _mm512_mul_ps(vSe, _mm512_load_ps(sge));
                const __m512 sc_o = _mm512_mul_ps(vSo, _mm512_load_ps(sgo));
                const __m512 mv_e = _mm512_mul_ps(vMe, _mm512_load_ps(mge));
                const __m512 mv_o = _mm512_mul_ps(vMo, _mm512_load_ps(mgo));

                __m512 dot_e = _mm512_setzero_ps();
                __m512 dot_o = _mm512_setzero_ps();
                float sum_x = 0.0f;
                const int c0 = g * kQ4kGroup;
                for (int cc = 0; cc < kQ4kGroup; ++cc) {
                    const float xval = xb[c0 + cc];
                    sum_x += xval;
                    const __m512 xv = _mm512_set1_ps(xval);
                    const __m128i packed = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(quants + static_cast<size_t>(c0 + cc) * 16));
                    const __m128i q_lo = _mm_and_si128(packed, low_mask);
                    const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(packed, 4), low_mask);
                    dot_e = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q_lo)), xv, dot_e);
                    dot_o = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q_hi)), xv, dot_o);
                }
                const __m512 sx = _mm512_set1_ps(sum_x);
                acc_even = _mm512_fmadd_ps(sc_e, dot_e, _mm512_fmadd_ps(mv_e, sx, acc_even));
                acc_odd = _mm512_fmadd_ps(sc_o, dot_o, _mm512_fmadd_ps(mv_o, sx, acc_odd));
            }
        }

        alignas(64) float out_e[16], out_o[16];
        _mm512_store_ps(out_e, acc_even);
        _mm512_store_ps(out_o, acc_odd);
        bf16* dst = y + static_cast<size_t>(rb) * kQ4kRows;
        for (int i = 0; i < 16; ++i) {
            dst[2 * i] = static_cast<bf16>(out_e[i]);
            dst[2 * i + 1] = static_cast<bf16>(out_o[i]);
        }
    }
}

/// Host multi-token Q4_K matmul for short prompts (1 < L < prefill_min) and FLM_AIE2_VERIFY reference.
void q4k_matmul_bf16(bf16* y, const bf16* x, const uint8_t* blocks, int L, int K, int N) {
    if (L == 1) {
        q4k_matvec_bf16(y, x, blocks, K, N);
        return;
    }
    const int row_blocks = N / kQ4kRows;
    const int col_blocks = K / kQ4kCols;
    const int nt = host_threads();
#pragma omp parallel num_threads(nt)
    {
        std::vector<float> wbuf(static_cast<size_t>(kQ4kRows) * K);
#pragma omp for schedule(static)
        for (int rb = 0; rb < row_blocks; ++rb) {
            for (int cb = 0; cb < col_blocks; ++cb) {
                const uint8_t* chunk = blocks + (static_cast<size_t>(rb) * col_blocks + cb) * kQ4kChunkBytes;
                const uint8_t* s8 = chunk;
                const uint8_t* m8 = chunk + kQ4kScaleBytes;
                const uint8_t* quants = m8 + kQ4kMinBytes;
                const auto* S = reinterpret_cast<const uint16_t*>(quants + kQ4kNibbleBytes);
                const auto* M = S + kQ4kRows;
                float scale[kQ4kGroups][kQ4kRows];
                float minv[kQ4kGroups][kQ4kRows];
                for (int g = 0; g < kQ4kGroups; ++g) {
                    for (int r = 0; r < kQ4kRows; ++r) {
                        scale[g][r] = bf16_to_f32(S[r]) * static_cast<float>(s8[g * kQ4kRows + r]);
                        minv[g][r] = bf16_to_f32(M[r]) * static_cast<float>(m8[g * kQ4kRows + r]);
                    }
                }
                float* dst_base = wbuf.data() + static_cast<size_t>(cb) * kQ4kCols;
                for (int c = 0; c < kQ4kCols; ++c) {
                    const int g = c / kQ4kGroup;
                    const uint8_t* col = quants + static_cast<size_t>(c) * (kQ4kRows / 2);
                    for (int r = 0; r < kQ4kRows; r += 2) {
                        const uint8_t b = col[r >> 1];
                        dst_base[static_cast<size_t>(r) * K + c] = scale[g][r] * static_cast<float>(b & 0x0Fu) + minv[g][r];
                        dst_base[static_cast<size_t>(r + 1) * K + c] = scale[g][r + 1] * static_cast<float>(b >> 4) + minv[g][r + 1];
                    }
                }
            }
            const int n_base = rb * kQ4kRows;
            for (int l = 0; l < L; ++l) {
                const bf16* xr = x + static_cast<size_t>(l) * K;
                bf16* yr = y + static_cast<size_t>(l) * N + n_base;
                for (int r = 0; r < kQ4kRows; r += 4) {
                    const float* w0 = wbuf.data() + static_cast<size_t>(r + 0) * K;
                    const float* w1 = wbuf.data() + static_cast<size_t>(r + 1) * K;
                    const float* w2 = wbuf.data() + static_cast<size_t>(r + 2) * K;
                    const float* w3 = wbuf.data() + static_cast<size_t>(r + 3) * K;
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    for (int k = 0; k < K; k += 16) {
                        const __m512 xv = load_bf16x16(xr + k);
                        a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w0 + k), a0);
                        a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w1 + k), a1);
                        a2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w2 + k), a2);
                        a3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(w3 + k), a3);
                    }
                    yr[r + 0] = static_cast<bf16>(_mm512_reduce_add_ps(a0));
                    yr[r + 1] = static_cast<bf16>(_mm512_reduce_add_ps(a1));
                    yr[r + 2] = static_cast<bf16>(_mm512_reduce_add_ps(a2));
                    yr[r + 3] = static_cast<bf16>(_mm512_reduce_add_ps(a3));
                }
            }
        }
    }
}

/// Fused AVX-512 L=1 Q8_0 matvec for lm_head: y[N] = x[K] * W[N, K]^T directly over raw 8704 B blocks.
void q80_matvec_bf16(bf16* y, const bf16* x, const uint8_t* blocks, int K, int N) {
    const int row_blocks = N / kQ80Rows;
    const int col_blocks = K / kQ80Cols;
    const int nt = host_threads();
    std::vector<float> xf(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) xf[static_cast<size_t>(k)] = static_cast<float>(x[k]);

#pragma omp parallel for num_threads(nt) schedule(static)
    for (int rb = 0; rb < row_blocks; ++rb) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int cb = 0; cb < col_blocks; ++cb) {
            const uint8_t* blk = blocks + (static_cast<size_t>(rb) * col_blocks + cb) * kQ80ChunkBytes;
            const auto* scales = reinterpret_cast<const uint16_t*>(blk);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + kQ80ScaleBytes);
            const float* xb = xf.data() + static_cast<size_t>(cb) * kQ80Cols;
            for (int g = 0; g < kQ80Groups; ++g) {
                const uint16_t* sc_row = scales + g * kQ80Rows;
                const __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_row))), 16));
                const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_row + 16))), 16));
                __m512 g0 = _mm512_setzero_ps();
                __m512 g1 = _mm512_setzero_ps();
                const int c0 = g * kQ80Group;
                for (int cc = 0; cc < kQ80Group; ++cc) {
                    const __m512 xv = _mm512_set1_ps(xb[c0 + cc]);
                    const int8_t* col = qs + static_cast<size_t>(c0 + cc) * kQ80Rows;
                    const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(col))));
                    const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(col + 16))));
                    g0 = _mm512_fmadd_ps(q0, xv, g0);
                    g1 = _mm512_fmadd_ps(q1, xv, g1);
                }
                acc0 = _mm512_fmadd_ps(s0, g0, acc0);
                acc1 = _mm512_fmadd_ps(s1, g1, acc1);
            }
        }
        bf16* dst = y + static_cast<size_t>(rb) * kQ80Rows;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), store_bf16x16(acc0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), store_bf16x16(acc1));
    }
}

void swiglu_bf16(bf16* dst, const bf16* gate, const bf16* up, size_t count) {
    flm::q4nx::swiglu_bf16(reinterpret_cast<uint16_t*>(dst),
                           reinterpret_cast<const uint16_t*>(gate),
                           reinterpret_cast<const uint16_t*>(up),
                           count);
}

double cosine_bf16(const bf16* a, const bf16* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(static_cast<float>(a[i]));
        const double vb = static_cast<double>(static_cast<float>(b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double den = std::sqrt(na * nb);
    return den > 0.0 ? (dot / den) : 1.0;
}

}  // namespace

hunyuan_npu::Impl::aie2_state::aie2_state() = default;
hunyuan_npu::Impl::aie2_state::~aie2_state() = default;

bool hunyuan_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance) {
    if (this->npu == nullptr || this->npu->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& s = *this->aie2;
#if HUNYUAN_DECODE_ON_NPU || HUNYUAN_LM_HEAD_ON_NPU
    this->layer_app_manager = nullptr;
#endif

    if (const char* e = std::getenv("FLM_AIE2_PROFILE")) s.profile = (std::atoi(e) != 0);
    if (const char* e = std::getenv("FLM_AIE2_VERIFY")) s.verify = (std::atoi(e) != 0);
    if (const char* e = std::getenv("FLM_AIE2_PREFILL_MIN")) s.prefill_min = std::max(1, std::atoi(e));

    const int max_k = std::max<int>(static_cast<int>(desc.D), static_cast<int>(desc.intermediate_size));
    const int max_n = std::max<int>(static_cast<int>(desc.DQ), static_cast<int>(desc.intermediate_size));
    s.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    (void)s.runner->init(npu_instance, this->config.exec_path, "hunyuan_npu",
                         s.prefill_min, max_k, max_n, nullptr, /*enable_decode_npu=*/true);

    kv_caches.resize(desc.num_hidden_layers);
    const size_t kv_elems = static_cast<size_t>(this->MAX_L) * (desc.DK + desc.DV);
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        kv_caches[i] = buffer<bf16>(kv_elems);
        kv_caches[i].memset((bf16)0);
    }
    this->K03_offset = 0;
    this->K47_offset = 0;
    this->V03_offset = static_cast<size_t>(this->MAX_L) * desc.DK;
    this->V47_offset = 0;
    this->bfp16_chunks = 0;
    this->kv_rows_used = 0;
    this->is_checkpoint_valid = false;

    this->x = buffer<bf16>(desc.D);
    this->decode_hidden = buffer<bf16>(desc.D);
    this->logits = buffer<bf16>(desc.vocab_size_padded);
    this->logits.memset((bf16)0);
    this->logits_valid = buffer<bf16>(this->logits.data(), desc.vocab_size);
    this->current_context_length = 0;
    return true;
}

void hunyuan_npu::Impl::_aie2_load_weights(Q4NX& q4nx) {
    auto& s = *this->aie2;
    const std::string q4nx_path = utils::path_join(this->config.model_path, "model.q4nx");

    flm::q4nx::MappedQ4nxReader reader;
    const bool have_mmap = reader.open(q4nx_path);

    s.mapped_embedding = std::make_unique<flm::q4nx::MappedEmbedding>();
    if (!have_mmap || !reader.open_embedding("model.embed_tokens.weight",
                                             static_cast<int>(desc.vocab_size),
                                             static_cast<int>(desc.D),
                                             *s.mapped_embedding)) {
        s.mapped_embedding.reset();
        this->embedding = std::make_unique<Embedding>(desc.vocab_size, desc.D);
        this->embedding->init_weights(&q4nx, "model.embed_tokens");
    }

    auto load_raw_u8 = [&](const std::string& name, buffer<u8>& dst) {
        if (have_mmap) {
            const auto* view = reader.view(name);
            if (view && view->data && view->byte_size > 0) {
                dst = buffer<u8>(view->byte_size);
                flm::q4nx::advise_hugepage(dst.data(), view->byte_size);
                std::memcpy(dst.data(), view->data, view->byte_size);
                return;
            }
        }
        q4nx.load_weights(dst, name);
    };
    auto load_bf16 = [&](const std::string& name, buffer<bf16>& dst, size_t elems) {
        if (have_mmap) {
            const auto* view = reader.view(name);
            if (view && view->data && view->byte_size >= elems * sizeof(bf16)) {
                dst = buffer<bf16>(elems);
                std::memcpy(dst.data(), view->data, elems * sizeof(bf16));
                return;
            }
        }
        q4nx.load_weights(dst, name);
    };

    s.layers.resize(desc.num_hidden_layers);
    const bool use_q4mv = (s.runner && s.runner->decode_ready());
    const int nt = have_mmap ? host_threads() : 1;
#pragma omp parallel for num_threads(nt) schedule(dynamic) if (have_mmap)
    for (int i = 0; i < static_cast<int>(desc.num_hidden_layers); ++i) {
        auto& L = s.layers[static_cast<size_t>(i)];
        const std::string p = "model.layers." + std::to_string(i) + ".";

        L.q.K = static_cast<int>(desc.D);
        L.q.N = static_cast<int>(desc.DQ);
        L.k.K = static_cast<int>(desc.D);
        L.k.N = static_cast<int>(desc.DK);
        L.v.K = static_cast<int>(desc.D);
        L.v.N = static_cast<int>(desc.DV);
        L.o.K = static_cast<int>(desc.DQ);
        L.o.N = static_cast<int>(desc.D);
        L.up.K = static_cast<int>(desc.D);
        L.up.N = static_cast<int>(desc.intermediate_size);
        L.gate.K = static_cast<int>(desc.D);
        L.gate.N = static_cast<int>(desc.intermediate_size);
        L.down.K = static_cast<int>(desc.intermediate_size);
        L.down.N = static_cast<int>(desc.D);

        struct ProjSpec {
            aie2_state::q4k_mat* mat;
            std::string name;
        };
        const ProjSpec projs[7] = {
            {&L.q, p + "self_attn.q_proj.weight"},
            {&L.k, p + "self_attn.k_proj.weight"},
            {&L.v, p + "self_attn.v_proj.weight"},
            {&L.o, p + "self_attn.o_proj.weight"},
            {&L.up, p + "mlp.up_proj.weight"},
            {&L.gate, p + "mlp.gate_proj.weight"},
            {&L.down, p + "mlp.down_proj.weight"},
        };

        if (use_q4mv) {
            uint64_t total_bo = 0;
            uint64_t offs[7];
            for (int j = 0; j < 7; ++j) {
                const int N = projs[j].mat->N;
                const int K = projs[j].mat->K;
                if ((N % flm::aie2::kQ4MvRowGroup) == 0 && (K % flm::aie2::kQ4MvColUnit) == 0) {
                    total_bo = (total_bo + 63ull) & ~uint64_t{63};
                    offs[j] = total_bo;
                    total_bo += flm::aie2::q4mv_weight_bytes(N, K);
                } else {
                    offs[j] = aie2_state::kNoBo;
                }
            }
            if (total_bo > 0) {
                L.bo = s.runner->alloc_weight_bo(static_cast<size_t>(total_bo));
            }
            if (L.bo.valid()) {
                for (int j = 0; j < 7; ++j) {
                    if (offs[j] == aie2_state::kNoBo) {
                        load_raw_u8(projs[j].name, projs[j].mat->raw);
                        continue;
                    }
                    const uint8_t* src_ptr = nullptr;
                    buffer<u8> tmp;
                    if (have_mmap) {
                        const auto* view = reader.view(projs[j].name);
                        if (view && view->data && view->byte_size > 0) {
                            src_ptr = view->data;
                        }
                    }
                    if (!src_ptr) {
                        q4nx.load_weights(tmp, projs[j].name);
                        src_ptr = tmp.data();
                    }
                    if (flm::aie2::repack_q4k_4736_to_q4mv_5120(
                            L.bo.ptr + offs[j], src_ptr, projs[j].mat->N, projs[j].mat->K, 1, 1)) {
                        projs[j].mat->bo_off = offs[j];
                    } else {
                        load_raw_u8(projs[j].name, projs[j].mat->raw);
                    }
                }
                L.bo.sync_to_device();
            } else {
                for (int j = 0; j < 7; ++j) {
                    load_raw_u8(projs[j].name, projs[j].mat->raw);
                }
            }
        } else {
            for (int j = 0; j < 7; ++j) {
                load_raw_u8(projs[j].name, projs[j].mat->raw);
            }
        }

        load_bf16(p + "input_layernorm.weight", L.input_norm, desc.D);
        load_bf16(p + "post_attention_layernorm.weight", L.post_norm, desc.D);
        load_bf16(p + "self_attn.q_norm.weight", L.q_norm, desc.DH);
        load_bf16(p + "self_attn.k_norm.weight", L.k_norm, desc.DH);
    }

    load_bf16("model.norm.weight", s.final_norm, desc.D);
    load_raw_u8(desc.lm_head.name, s.lm_head.raw);
    const size_t row_bytes = static_cast<size_t>(desc.D / kQ80Cols) * kQ80ChunkBytes;
    s.lm_head.K = static_cast<int>(desc.D);
    s.lm_head.N = static_cast<int>((s.lm_head.raw.size() / row_bytes) * kQ80Rows);
    if (s.lm_head.N < static_cast<int>(desc.vocab_size)) {
        throw std::runtime_error("hunyuan_npu(aie2): lm_head rows smaller than vocab_size");
    }

    this->clear_context();
}

void hunyuan_npu::Impl::_aie2_linear_q4k(bf16* y, const bf16* x_in, const uint8_t* blocks,
                                         const void* bo_ptr, uint64_t bo_off, int K, int N, int L) {
    auto& s = *this->aie2;
    if (s.runner && bo_ptr && bo_off != aie2_state::kNoBo) {
        const auto& bo = *static_cast<const flm::aie2::Q4MvWeightBo*>(bo_ptr);
        if (bo.valid()) {
            flm::q4nx::qmat qm{bo.ptr + bo_off, N, K, /*is_signed=*/false, /*vblocks=*/2, 0, 0};
            s.runner->linear_bo(reinterpret_cast<uint16_t*>(y), N, qm, bo, bo_off,
                                reinterpret_cast<const uint16_t*>(x_in), K, L, "hunyuan_q41");
            return;
        }
    }
    if (s.runner && s.runner->gemm_engine() && s.runner->gemm_engine()->ready() && L >= s.prefill_min) {
        const flm::aie2::TileBFillerStrided filler =
            [blocks, K](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                flm::hunyuan_aie2::dequant_q4k_submatrix_bf16(
                    dst, dst_stride, blocks, K, n0, k0, n_valid, k_valid);
            };
        if (s.runner->gemm_engine()->gemm_bf16_tiled(
                L, K, N,
                reinterpret_cast<const uint16_t*>(x_in), K,
                reinterpret_cast<uint16_t*>(y), N,
                filler)) {
            if (s.verify) {
                std::vector<bf16> ref(static_cast<size_t>(L) * N);
                q4k_matmul_bf16(ref.data(), x_in, blocks, L, K, N);
                const double cos = cosine_bf16(y, ref.data(), ref.size());
                s.verify_worst_cos = std::min(s.verify_worst_cos, cos);
                s.verify_count += 1;
            }
            return;
        }
    }
    q4k_matmul_bf16(y, x_in, blocks, L, K, N);
}

buffer<bf16> hunyuan_npu::Impl::_aie2_run_tokens(const int* ids, int L, bool need_logits) {
    auto& s = *this->aie2;
    if (L <= 0) {
        return this->logits_valid;
    }
    const int pos0 = this->current_context_length;
    if (static_cast<uint32_t>(pos0 + L) > this->MAX_L) {
        this->_aie2_update_max_length(static_cast<uint32_t>(pos0 + L));
    }

    const int D = static_cast<int>(desc.D);
    const int DH = static_cast<int>(desc.DH);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DV = static_cast<int>(desc.DV);
    const int I = static_cast<int>(desc.intermediate_size);

    s.h.resize(static_cast<size_t>(L) * D);
    s.x_norm.resize(static_cast<size_t>(L) * D);
    s.q_buf.resize(static_cast<size_t>(L) * DQ);
    s.k_buf.resize(static_cast<size_t>(L) * DK);
    s.v_buf.resize(static_cast<size_t>(L) * DV);
    s.attn_out.resize(static_cast<size_t>(L) * DQ);
    s.o_buf.resize(static_cast<size_t>(L) * D);
    s.up_buf.resize(static_cast<size_t>(L) * I);
    s.gate_buf.resize(static_cast<size_t>(L) * I);
    s.ffn_out.resize(static_cast<size_t>(L) * D);

    // Embed tokens.
    if (s.mapped_embedding) {
        s.mapped_embedding->prefetch_tokens(ids, static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            s.mapped_embedding->lookup(ids[l], reinterpret_cast<uint16_t*>(s.h.data() + static_cast<size_t>(l) * D));
        }
    } else {
        for (int l = 0; l < L; ++l) {
            buffer<bf16> row = this->embedding->forward(ids[l]);
            std::memcpy(s.h.data() + static_cast<size_t>(l) * D, row.data(), static_cast<size_t>(D) * sizeof(bf16));
        }
    }

    static thread_local std::vector<float> rope_cos, rope_sin;
    flm::q4nx::fill_rope_tables(rope_cos, rope_sin, desc.inv_freq.data(), DH / 2, pos0, L);

    for (uint32_t li = 0; li < desc.num_hidden_layers; ++li) {
        const auto& layer = s.layers[li];

        hunyuan_rms_norm_rows(s.x_norm.data(), s.h.data(), layer.input_norm.data(), L, D, desc.rms_norm_eps);

        {
            auto shared_a = s.runner
                ? s.runner->share_input_a(reinterpret_cast<const uint16_t*>(s.x_norm.data()), L, D, D)
                : flm::aie2::GemmEngine::SharedAGuard{};
            this->_aie2_linear_q4k(s.q_buf.data(), s.x_norm.data(), layer.q.raw.data(), &layer.bo, layer.q.bo_off, layer.q.K, layer.q.N, L);
            this->_aie2_linear_q4k(s.k_buf.data(), s.x_norm.data(), layer.k.raw.data(), &layer.bo, layer.k.bo_off, layer.k.K, layer.k.N, L);
            this->_aie2_linear_q4k(s.v_buf.data(), s.x_norm.data(), layer.v.raw.data(), &layer.bo, layer.v.bo_off, layer.v.K, layer.v.N, L);
        }

        // HunYuanAttention: RoPE first, then per-head HunYuanRMSNorm.
        rope_then_qk_rms_rows(s.q_buf.data(), L, static_cast<int>(desc.num_heads), DH,
                              layer.q_norm.data(), rope_cos.data(), rope_sin.data(), desc.rms_norm_eps);
        rope_then_qk_rms_rows(s.k_buf.data(), L, static_cast<int>(desc.num_kv_heads), DH,
                              layer.k_norm.data(), rope_cos.data(), rope_sin.data(), desc.rms_norm_eps);

        // Store K, V into linear host KV cache.
        bf16* k_cache = this->kv_caches[li].data();
        bf16* v_cache = this->kv_caches[li].data() + this->V03_offset;
        std::memcpy(k_cache + static_cast<size_t>(pos0) * DK, s.k_buf.data(), static_cast<size_t>(L) * DK * sizeof(bf16));
        std::memcpy(v_cache + static_cast<size_t>(pos0) * DV, s.v_buf.data(), static_cast<size_t>(L) * DV * sizeof(bf16));

        // Causal GQA attention.
        flm::q4nx::gqa_attention_linear_host(
            reinterpret_cast<uint16_t*>(s.attn_out.data()),
            reinterpret_cast<const uint16_t*>(s.q_buf.data()),
            reinterpret_cast<const uint16_t*>(k_cache),
            reinterpret_cast<const uint16_t*>(v_cache),
            L, pos0, desc.num_heads, desc.num_kv_heads, desc.DH,
            desc.attn_scale, /*window_size=*/0);

        this->_aie2_linear_q4k(s.o_buf.data(), s.attn_out.data(), layer.o.raw.data(), &layer.bo, layer.o.bo_off, layer.o.K, layer.o.N, L);
        flm::q4nx::residual_add(reinterpret_cast<uint16_t*>(s.h.data()),
                                reinterpret_cast<const uint16_t*>(s.o_buf.data()),
                                static_cast<size_t>(L) * D);

        // MLP: HunYuanRMSNorm -> up & gate -> SwiGLU -> down -> residual.
        hunyuan_rms_norm_rows(s.x_norm.data(), s.h.data(), layer.post_norm.data(), L, D, desc.rms_norm_eps);
        {
            auto shared_a = s.runner
                ? s.runner->share_input_a(reinterpret_cast<const uint16_t*>(s.x_norm.data()), L, D, D)
                : flm::aie2::GemmEngine::SharedAGuard{};
            this->_aie2_linear_q4k(s.up_buf.data(), s.x_norm.data(), layer.up.raw.data(), &layer.bo, layer.up.bo_off, layer.up.K, layer.up.N, L);
            this->_aie2_linear_q4k(s.gate_buf.data(), s.x_norm.data(), layer.gate.raw.data(), &layer.bo, layer.gate.bo_off, layer.gate.K, layer.gate.N, L);
        }
        swiglu_bf16(s.gate_buf.data(), s.gate_buf.data(), s.up_buf.data(), static_cast<size_t>(L) * I);
        this->_aie2_linear_q4k(s.ffn_out.data(), s.gate_buf.data(), layer.down.raw.data(), &layer.bo, layer.down.bo_off, layer.down.K, layer.down.N, L);
        flm::q4nx::residual_add(reinterpret_cast<uint16_t*>(s.h.data()),
                                reinterpret_cast<const uint16_t*>(s.ffn_out.data()),
                                static_cast<size_t>(L) * D);
    }

    this->current_context_length = pos0 + L;
    this->kv_rows_used = std::max(this->kv_rows_used, this->current_context_length);

    const bf16* last_hidden = s.h.data() + static_cast<size_t>(L - 1) * D;
    std::memcpy(this->decode_hidden.data(), last_hidden, static_cast<size_t>(D) * sizeof(bf16));
    if (need_logits) {
        return this->_aie2_get_logits(this->decode_hidden);
    }
    return this->logits_valid;
}

buffer<bf16> hunyuan_npu::Impl::_aie2_forward(int ids, bool need_logits) {
    return this->_aie2_run_tokens(&ids, 1, need_logits);
}

buffer<bf16> hunyuan_npu::Impl::_aie2_prefill(std::vector<int>& ids) {
    if (ids.empty()) {
        return this->logits_valid;
    }
    return this->_aie2_run_tokens(ids.data(), static_cast<int>(ids.size()), /*need_logits=*/true);
}

buffer<bf16> hunyuan_npu::Impl::_aie2_get_logits(buffer<bf16>& predict) {
    auto& s = *this->aie2;
    hunyuan_rms_norm_rows(this->x.data(), predict.data(), s.final_norm.data(), 1, static_cast<int>(desc.D), desc.rms_norm_eps);
    q80_matvec_bf16(this->logits.data(), this->x.data(), s.lm_head.raw.data(), s.lm_head.K, s.lm_head.N);
    return this->logits_valid;
}

buffer<bf16> hunyuan_npu::Impl::_aie2_get_k_cache(int layer_idx, int idx) {
    buffer<bf16> out(desc.DK);
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= desc.num_hidden_layers ||
        idx < 0 || static_cast<uint32_t>(idx) >= this->MAX_L) {
        out.memset((bf16)0);
        return out;
    }
    std::memcpy(out.data(), this->kv_caches[layer_idx].data() + static_cast<size_t>(idx) * desc.DK,
                desc.DK * sizeof(bf16));
    return out;
}

buffer<bf16> hunyuan_npu::Impl::_aie2_get_v_cache(int layer_idx, int idx) {
    buffer<bf16> out(desc.DV);
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= desc.num_hidden_layers ||
        idx < 0 || static_cast<uint32_t>(idx) >= this->MAX_L) {
        out.memset((bf16)0);
        return out;
    }
    std::memcpy(out.data(), this->kv_caches[layer_idx].data() + this->V03_offset + static_cast<size_t>(idx) * desc.DV,
                desc.DV * sizeof(bf16));
    return out;
}

void hunyuan_npu::Impl::_aie2_zero_stale_kv(int first) {
    if (first >= this->kv_rows_used) return;
    const size_t rows = static_cast<size_t>(this->kv_rows_used - first);
    for (auto& cache : this->kv_caches) {
        std::memset(cache.data() + static_cast<size_t>(first) * desc.DK, 0, rows * desc.DK * sizeof(bf16));
        std::memset(cache.data() + this->V03_offset + static_cast<size_t>(first) * desc.DV, 0, rows * desc.DV * sizeof(bf16));
    }
    this->kv_rows_used = first;
}

void hunyuan_npu::Impl::_aie2_clear_context() {
    this->_aie2_zero_stale_kv(0);
    this->bfp16_chunks = 0;
    this->kv_rows_used = 0;
    this->current_context_length = 0;
}

void hunyuan_npu::Impl::_aie2_update_max_length(uint32_t new_max) {
    if (new_max <= this->MAX_L) return;
    const size_t old_v_off = this->V03_offset;
    const uint32_t old_max = this->MAX_L;
    this->MAX_L = new_max;
    this->K03_offset = 0;
    this->V03_offset = static_cast<size_t>(new_max) * desc.DK;
    const size_t new_elems = static_cast<size_t>(new_max) * (desc.DK + desc.DV);
    const size_t copy_rows = static_cast<size_t>(std::min<int>(this->kv_rows_used, static_cast<int>(old_max)));
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        buffer<bf16> next(new_elems);
        next.memset((bf16)0);
        if (copy_rows > 0) {
            std::memcpy(next.data(), this->kv_caches[i].data(), copy_rows * desc.DK * sizeof(bf16));
            std::memcpy(next.data() + this->V03_offset, this->kv_caches[i].data() + old_v_off, copy_rows * desc.DV * sizeof(bf16));
        }
        this->kv_caches[i] = std::move(next);
    }
    this->is_checkpoint_valid = false;
}

void hunyuan_npu::Impl::_aie2_flush_profile() {
    if (!this->aie2) return;
    auto& s = *this->aie2;
    if (s.runner) {
        s.runner->flush_profile();
    }
}

void hunyuan_npu::Impl::_aie2_register(const void* engine) {
    if (!this->aie2) return;
    std::lock_guard<std::mutex> lock(g_hunyuan_live_mtx);
    g_hunyuan_live_flushers[engine] = [impl = this]() {
        if (impl) impl->_aie2_flush_profile();
    };
}

void hunyuan_npu::Impl::_aie2_unregister(const void* engine) {
    std::lock_guard<std::mutex> lock(g_hunyuan_live_mtx);
    g_hunyuan_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void hunyuan_npu_flush_profile(void* engine) {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_hunyuan_live_mtx);
    auto it = g_hunyuan_live_flushers.find(engine);
    if (it != g_hunyuan_live_flushers.end() && it->second) {
        it->second();
    }
}
