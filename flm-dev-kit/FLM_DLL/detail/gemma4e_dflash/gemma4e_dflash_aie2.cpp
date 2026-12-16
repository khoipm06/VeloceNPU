// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + 4-column Q4NX hybrid decode & speculative verify adapter for gemma4e_dflash.

#include "gemma4e_dflash_aie2.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "modules/aie2_q4nx_host.hpp"
#include "npu_utils/npu_utils.hpp"

namespace {

std::mutex g_gemma4e_dflash_aie2_bridge_mtx;
flm::gemma4e_dflash_aie2::Aie2Bridge* g_gemma4e_dflash_aie2_active_bridge = nullptr;

inline float bf16_to_f32_fast(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_fast(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

#if defined(__AVX512F__)
inline __m512 load_bf16_16(const uint16_t* p) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

inline float dot_bf16_vec(const uint16_t* a, const uint16_t* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
#if defined(__AVX512BF16__)
    for (; i + 32 <= n; i += 32) {
        acc = _mm512_dpbf16_ps(acc,
                               (__m512bh)_mm512_loadu_si512(a + i),
                               (__m512bh)_mm512_loadu_si512(b + i));
    }
#endif
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(load_bf16_16(a + i), load_bf16_16(b + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) {
        s += bf16_to_f32_fast(a[i]) * bf16_to_f32_fast(b[i]);
    }
    return s;
}

inline void axpy_bf16_vec(float* acc, const uint16_t* v, float w, int n) {
    const __m512 wv = _mm512_set1_ps(w);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(wv, load_bf16_16(v + i), _mm512_loadu_ps(acc + i)));
    }
    for (; i < n; ++i) {
        acc[i] += w * bf16_to_f32_fast(v[i]);
    }
}
#else
inline float dot_bf16_vec(const uint16_t* a, const uint16_t* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += bf16_to_f32_fast(a[i]) * bf16_to_f32_fast(b[i]);
    }
    return s;
}

inline void axpy_bf16_vec(float* acc, const uint16_t* v, float w, int n) {
    for (int i = 0; i < n; ++i) {
        acc[i] += w * bf16_to_f32_fast(v[i]);
    }
}
#endif

/// \brief Host blocked-BF16 GEMM directly over [N/tile_n, K/tile_k, tile_n, tile_k] blocks.
void host_blocked_bf16_mm(uint16_t* Y,
                          int ldy,
                          const uint16_t* X,
                          int ldx,
                          const uint16_t* blocked_w,
                          int M,
                          int K,
                          int N,
                          int tile_k,
                          int tile_n) {
    const int k_blocks = K / tile_k;
    const int n_blocks = N / tile_n;
    const size_t tile_elems = static_cast<size_t>(tile_n) * static_cast<size_t>(tile_k);

#pragma omp parallel for schedule(static) if (M * n_blocks >= 8)
    for (int nb = 0; nb < n_blocks; ++nb) {
        for (int m = 0; m < M; ++m) {
            const uint16_t* xr = X + static_cast<size_t>(m) * ldx;
            uint16_t* yr = Y + static_cast<size_t>(m) * ldy + nb * tile_n;
            for (int rn = 0; rn < tile_n; ++rn) {
                float sum = 0.0f;
                for (int kb = 0; kb < k_blocks; ++kb) {
                    const uint16_t* wr = blocked_w +
                                         (static_cast<size_t>(nb) * k_blocks + static_cast<size_t>(kb)) * tile_elems +
                                         static_cast<size_t>(rn) * tile_k;
                    sum += dot_bf16_vec(xr + kb * tile_k, wr, tile_k);
                }
                yr[rn] = f32_to_bf16_fast(sum);
            }
        }
    }
}

}  // namespace

namespace flm::gemma4e_dflash_aie2 {

struct Aie2Bridge::Impl {
    flm::q4nx::Aie2LinearRunner runner;
    bool ok = false;
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n)
    : impl_(std::make_unique<Impl>()) {
#if !defined(_WIN32) && !defined(FLM_USE_HRX)
    if (npu && npu->get_device()) {
        impl_->ok = impl_->runner.init(npu, exec_path, "gemma4e_dflash", 96, max_k, max_n, nullptr, false);
    }
#else
    (void)npu;
    (void)exec_path;
    (void)max_k;
    (void)max_n;
#endif
    std::lock_guard<std::mutex> lk(g_gemma4e_dflash_aie2_bridge_mtx);
    g_gemma4e_dflash_aie2_active_bridge = this;
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lk(g_gemma4e_dflash_aie2_bridge_mtx);
    if (g_gemma4e_dflash_aie2_active_bridge == this) {
        g_gemma4e_dflash_aie2_active_bridge = nullptr;
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->ok;
}

void Aie2Bridge::q41_linear(void* y_bf16,
                            int ldy,
                            const uint8_t* w_base,
                            int rows_n,
                            int cols_k,
                            int vblocks,
                            int slice_rb,
                            size_t slice_stride,
                            const void* x_bf16,
                            int ldx,
                            int M) {
    if (!impl_ || M <= 0 || rows_n <= 0 || cols_k <= 0 || !y_bf16 || !w_base || !x_bf16) {
        return;
    }
    flm::q4nx::qmat qm;
    qm.base = w_base;
    qm.rows = rows_n;
    qm.cols = cols_k;
    qm.is_signed = false;
    qm.vblocks = vblocks;
    qm.slice_rb = slice_rb;
    qm.slice_stride = slice_stride;
    impl_->runner.linear(static_cast<uint16_t*>(y_bf16), ldy, qm, static_cast<const uint16_t*>(x_bf16), ldx, M, "q41_proj");
}

void Aie2Bridge::blocked_bf16_mm(void* y_bf16,
                                 int ldy,
                                 const void* x_bf16,
                                 int ldx,
                                 const void* w_bf16,
                                 int M,
                                 int K,
                                 int N,
                                 int tile_k,
                                 int tile_n,
                                 bool has_bias,
                                 BlockedAct act,
                                 bool clamp_en,
                                 float clamp_min,
                                 float clamp_max) {
    if (M <= 0 || K <= 0 || N <= 0 || !y_bf16 || !x_bf16 || !w_bf16) {
        return;
    }
    auto* y_ptr = static_cast<uint16_t*>(y_bf16);
    const auto* x_ptr = static_cast<const uint16_t*>(x_bf16);
    const auto* w_raw = static_cast<const uint16_t*>(w_bf16);
    const uint16_t* bias = has_bias ? w_raw : nullptr;
    const uint16_t* blocked_w = has_bias ? (w_raw + N) : w_raw;

    bool ran_npu = false;
    flm::aie2::GemmEngine* eng = impl_ ? impl_->runner.gemm_engine() : nullptr;
    if (eng && eng->ready() && M >= 16) {
        ran_npu = eng->gemm_bf16_tiled(
            M, K, N, x_ptr, ldx, y_ptr, ldy,
            flm::aie2::TileBFillerStrided(
                [blocked_w, K, tile_k, tile_n](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    unpack_blocked_bf16_tile(blocked_w, K, tile_k, tile_n, dst, dst_stride, n0, k0, n_valid, k_valid);
                }));
    }
    if (!ran_npu) {
        host_blocked_bf16_mm(y_ptr, ldy, x_ptr, ldx, blocked_w, M, K, N, tile_k, tile_n);
    }

    if (bias != nullptr || act != BlockedAct::None || clamp_en) {
#pragma omp parallel for schedule(static) if (M * N >= 4096)
        for (int m = 0; m < M; ++m) {
            uint16_t* row = y_ptr + static_cast<size_t>(m) * ldy;
            for (int n = 0; n < N; ++n) {
                float v = bf16_to_f32_fast(row[n]);
                if (bias != nullptr) {
                    v += bf16_to_f32_fast(bias[n]);
                }
                v = apply_blocked_postop(v, act, clamp_en, clamp_min, clamp_max);
                row[n] = f32_to_bf16_fast(v);
            }
        }
    }
}

void Aie2Bridge::vision_mha(void* out_bf16,
                            const void* q_bf16,
                            const void* k_bf16,
                            const void* v_bf16,
                            const std::vector<int>& seq_len_per_image,
                            const std::vector<int>& start_idx_per_image,
                            int padded_hidden,
                            int num_heads,
                            int head_dim) {
    auto* out = static_cast<uint16_t*>(out_bf16);
    const auto* q = static_cast<const uint16_t*>(q_bf16);
    const auto* k = static_cast<const uint16_t*>(k_bf16);
    const auto* v = static_cast<const uint16_t*>(v_bf16);

    for (size_t img = 0; img < seq_len_per_image.size(); ++img) {
        const int n = seq_len_per_image[img];
        const int row0 = start_idx_per_image[img];
        if (n <= 0) continue;

#pragma omp parallel for collapse(2) schedule(dynamic)
        for (int h = 0; h < num_heads; ++h) {
            for (int qi = 0; qi < n; ++qi) {
                const uint16_t* qp = q + static_cast<size_t>(row0 + qi) * padded_hidden + h * head_dim;
                std::vector<float> scores(static_cast<size_t>(n));
                float max_s = -1.0e30f;
                for (int ki = 0; ki < n; ++ki) {
                    const uint16_t* kp = k + static_cast<size_t>(row0 + ki) * padded_hidden + h * head_dim;
                    const float s = dot_bf16_vec(qp, kp, head_dim);
                    scores[static_cast<size_t>(ki)] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int ki = 0; ki < n; ++ki) {
                    const float e = std::exp(scores[static_cast<size_t>(ki)] - max_s);
                    scores[static_cast<size_t>(ki)] = e;
                    sum_e += e;
                }
                const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                std::vector<float> acc(static_cast<size_t>(head_dim), 0.0f);
                for (int ki = 0; ki < n; ++ki) {
                    const uint16_t* vp = v + static_cast<size_t>(row0 + ki) * padded_hidden + h * head_dim;
                    axpy_bf16_vec(acc.data(), vp, scores[static_cast<size_t>(ki)] * inv_sum, head_dim);
                }
                uint16_t* op = out + static_cast<size_t>(row0 + qi) * padded_hidden + h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    op[d] = f32_to_bf16_fast(acc[static_cast<size_t>(d)]);
                }
            }
        }
    }
}

void Aie2Bridge::llm_attention(void* out_bf16,
                               int ldo,
                               const void* q_bf16,
                               int ldq,
                               const void* k_cache,
                               const void* v_cache,
                               int L_q,
                               int q_pos_begin,
                               int num_heads,
                               int num_kv_heads,
                               int DH,
                               int DK,
                               int DV,
                               int sliding_window,
                               int swa_base) {
    if (L_q <= 0 || num_heads <= 0 || num_kv_heads <= 0 || DH <= 0) {
        return;
    }
    auto* out = static_cast<uint16_t*>(out_bf16);
    const auto* q = static_cast<const uint16_t*>(q_bf16);
    const auto* kc = static_cast<const uint16_t*>(k_cache);
    const auto* vc = static_cast<const uint16_t*>(v_cache);
    const int groups = num_heads / num_kv_heads;

#pragma omp parallel for collapse(2) schedule(static) if (L_q * num_heads >= 4)
    for (int l = 0; l < L_q; ++l) {
        for (int h = 0; h < num_heads; ++h) {
            const int pos = q_pos_begin + l;
            const int kv_begin = (sliding_window > 0) ? std::max(0, pos - sliding_window + 1) : 0;
            const int kv_len = pos - kv_begin + 1;
            const int hk = h / groups;
            const uint16_t* qh = q + static_cast<size_t>(l) * ldq + static_cast<size_t>(h) * DH;
            uint16_t* oh = out + static_cast<size_t>(l) * ldo + static_cast<size_t>(h) * DH;

            std::vector<float> scores(static_cast<size_t>(kv_len));
            float max_s = -1.0e30f;
            for (int j = 0; j < kv_len; ++j) {
                const int p = kv_begin + j;
                const size_t row = swa_kv_row_index(p, sliding_window, swa_base);
                const float s = dot_bf16_vec(qh, kc + row * DK + static_cast<size_t>(hk) * DH, DH);
                scores[static_cast<size_t>(j)] = s;
                if (s > max_s) max_s = s;
            }
            float sum = 0.0f;
            for (int j = 0; j < kv_len; ++j) {
                const float e = std::exp(scores[static_cast<size_t>(j)] - max_s);
                scores[static_cast<size_t>(j)] = e;
                sum += e;
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            std::vector<float> acc(static_cast<size_t>(DH), 0.0f);
            for (int j = 0; j < kv_len; ++j) {
                const int p = kv_begin + j;
                const size_t row = swa_kv_row_index(p, sliding_window, swa_base);
                axpy_bf16_vec(acc.data(), vc + row * DV + static_cast<size_t>(hk) * DH,
                              scores[static_cast<size_t>(j)] * inv, DH);
            }
            for (int d = 0; d < DH; ++d) {
                oh[d] = f32_to_bf16_fast(acc[static_cast<size_t>(d)]);
            }
        }
    }
}

void Aie2Bridge::lm_head_q41(void* logits_bf16,
                             const void* x_and_norm_bf16,
                             const uint8_t* w_q41,
                             int D,
                             int vocab_size,
                             int vocab_size_padded,
                             float softcap) {
    if (!x_and_norm_bf16) {
        return;
    }
    const auto* x_in = static_cast<const uint16_t*>(x_and_norm_bf16);
    lm_head_q41_batch(logits_bf16, vocab_size_padded, x_in, x_in + D, w_q41, /*M=*/1, D, vocab_size, vocab_size_padded,
                      softcap);
}

void Aie2Bridge::lm_head_q41_batch(void* logits_bf16,
                                   int ldy,
                                   const void* x_rows_bf16,
                                   const void* norm_w_bf16,
                                   const uint8_t* w_q41,
                                   int M,
                                   int D,
                                   int vocab_size,
                                   int vocab_size_padded,
                                   float softcap) {
    if (!impl_ || M <= 0 || D <= 0 || vocab_size <= 0 || vocab_size_padded <= 0 || !logits_bf16 || !x_rows_bf16 ||
        !norm_w_bf16 || !w_q41) {
        return;
    }
    const auto* x_in = static_cast<const uint16_t*>(x_rows_bf16);
    const auto* norm_w = static_cast<const uint16_t*>(norm_w_bf16);
    std::vector<uint16_t> norm_x(static_cast<size_t>(M) * D);

    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = x_in + static_cast<size_t>(m) * D;
        uint16_t* nr = norm_x.data() + static_cast<size_t>(m) * D;
        float sum_sq = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float v = bf16_to_f32_fast(xr[i]);
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + 1e-6f);
        for (int i = 0; i < D; ++i) {
            nr[i] = f32_to_bf16_fast(bf16_to_f32_fast(xr[i]) * bf16_to_f32_fast(norm_w[i]) * inv_rms);
        }
    }

    auto* logits = static_cast<uint16_t*>(logits_bf16);
    if (ldy >= vocab_size_padded) {
        q41_linear(logits, ldy, w_q41, vocab_size_padded, D, /*vblocks=*/4, /*slice_rb=*/0,
                   /*slice_stride=*/0, norm_x.data(), D, M);
    } else {
        std::vector<uint16_t> padded(static_cast<size_t>(M) * vocab_size_padded);
        q41_linear(padded.data(), vocab_size_padded, w_q41, vocab_size_padded, D, /*vblocks=*/4, /*slice_rb=*/0,
                   /*slice_stride=*/0, norm_x.data(), D, M);
        for (int m = 0; m < M; ++m) {
            std::memcpy(logits + static_cast<size_t>(m) * ldy, padded.data() + static_cast<size_t>(m) * vocab_size_padded,
                        static_cast<size_t>(vocab_size) * sizeof(uint16_t));
        }
    }

    if (softcap > 0.0f) {
#pragma omp parallel for collapse(2) schedule(static)
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < vocab_size; ++i) {
                uint16_t* row = logits + static_cast<size_t>(m) * ldy;
                row[i] = f32_to_bf16_fast(apply_logit_softcap(bf16_to_f32_fast(row[i]), softcap));
            }
        }
    }
}

void Aie2Bridge::flush_profile() {
    if (!impl_) {
        return;
    }
    impl_->runner.flush_profile();
}

}  // namespace flm::gemma4e_dflash_aie2

extern "C" {
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void gemma4e_dflash_flush_profile() {
    std::lock_guard<std::mutex> lk(g_gemma4e_dflash_aie2_bridge_mtx);
    if (g_gemma4e_dflash_aie2_active_bridge) {
        g_gemma4e_dflash_aie2_active_bridge->flush_profile();
    }
}
}
