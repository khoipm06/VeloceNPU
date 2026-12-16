// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM bridge for d3_npu (Decision 3.0 family).

#include "d3_npu_aie2.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <omp.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "modules/aie2_gemm.hpp"
#include "npu_utils/npu_utils.hpp"

namespace {

std::mutex g_d3_aie2_bridge_mtx;
flm::d3_aie2::Aie2Bridge* g_d3_aie2_active_bridge = nullptr;

bool d3_aie2_profile_enabled() {
    const char* env = std::getenv("FLM_AIE2_PROFILE");
    return env && env[0] != '\0' && env[0] != '0';
}

int d3_aie2_prefill_min() {
    static const int v = [] {
        if (const char* e = std::getenv("FLM_AIE2_PREFILL_MIN")) {
            const int n = std::atoi(e);
            if (n > 0) return n;
        }
        return 32;
    }();
    return v;
}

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
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

inline void store_bf16_16(uint16_t* p, __m512 v) {
    __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}
#endif

/// \brief Fast parallel Q4_K submatrix dequantizer into DMA-mapped BF16 B-buffer.
void dequant_q4k_tile_fast(const uint8_t* w,
                           int K,
                           uint16_t* dst,
                           int dst_stride,
                           int n0,
                           int k0,
                           int n_valid,
                           int k_valid) {
    using namespace flm::d3_aie2;
    const int blocks_per_row = K / kQbCols;
    const int rb_begin = n0 / kQbRows;
    const int rb_end = (n0 + n_valid + kQbRows - 1) / kQbRows;
    const int cb_begin = k0 / kQbCols;
    const int cb_end = (k0 + k_valid + kQbCols - 1) / kQbCols;

#pragma omp parallel for schedule(static) if ((rb_end - rb_begin) * (cb_end - cb_begin) >= 8)
    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQbRows);
        const int r_hi = std::min(kQbRows, n0 + n_valid - rb * kQbRows);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = w + block_offset(rb, cb, blocks_per_row, kQ4kChunkBytes, 2, 1);
            const int c_lo = std::max(0, k0 - cb * kQbCols);
            const int c_hi = std::min(kQbCols, k0 + k_valid - cb * kQbCols);
            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + kQbGroups * kQbRows;
            const uint8_t* qs = blk + 2 * kQbGroups * kQbRows;
            const uint16_t* S = reinterpret_cast<const uint16_t*>(qs + kQbCols * (kQbRows / 2));
            const uint16_t* negM = S + kQbRows;
            for (int r = r_lo; r < r_hi; ++r) {
                const float sr = bf16_to_f32_fast(S[r]);
                const float mr = bf16_to_f32_fast(negM[r]);
                uint16_t* dst_row = dst + static_cast<size_t>(rb * kQbRows + r - n0) * dst_stride;
                const int byte_idx = r >> 1;
                const int shift = (r & 1) << 2;
                for (int c = c_lo; c < c_hi; ++c) {
                    const int g = c >> 5;
                    const float sc = sr * static_cast<float>(s8[g * kQbRows + r]);
                    const float mn = mr * static_cast<float>(m8[g * kQbRows + r]);
                    const uint8_t q = (qs[static_cast<size_t>(c) * (kQbRows / 2) + byte_idx] >> shift) & 0x0FU;
                    dst_row[cb * kQbCols + c - k0] = f32_to_bf16_fast(static_cast<float>(q) * sc + mn);
                }
            }
        }
    }
}

void host_bf16_gemm_blocked(uint16_t* Y,
                            int ldy,
                            const uint16_t* X,
                            int ldx,
                            const uint16_t* blocked_w,
                            int M,
                            int K_pad,
                            int N_pad,
                            int tile_k,
                            int tile_n) {
    std::vector<uint16_t> dense_w(static_cast<size_t>(N_pad) * K_pad);
    flm::d3_aie2::unpack_vision_blocked_bf16_tile(blocked_w, K_pad, tile_k, tile_n, dense_w.data(), K_pad, 0, 0, N_pad, K_pad);
#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = X + static_cast<size_t>(m) * ldx;
        uint16_t* yr = Y + static_cast<size_t>(m) * ldy;
        for (int n = 0; n < N_pad; ++n) {
            const uint16_t* br = dense_w.data() + static_cast<size_t>(n) * K_pad;
            float sum = 0.0f;
            int k = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
#if defined(__AVX512BF16__)
            for (; k + 32 <= K_pad; k += 32) {
                acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(xr + k), (__m512bh)_mm512_loadu_si512(br + k));
            }
#endif
            for (; k + 16 <= K_pad; k += 16) {
                acc = _mm512_fmadd_ps(load_bf16_16(xr + k), load_bf16_16(br + k), acc);
            }
            sum = _mm512_reduce_add_ps(acc);
#endif
            for (; k < K_pad; ++k) {
                sum += bf16_to_f32_fast(xr[k]) * bf16_to_f32_fast(br[k]);
            }
            yr[n] = f32_to_bf16_fast(sum);
        }
    }
}

}  // namespace

namespace flm::d3_aie2 {

struct Aie2Bridge::Impl {
    std::unique_ptr<flm::aie2::GemmEngine> engine;
    bool ok = false;
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n)
    : impl_(std::make_unique<Impl>()) {
#if !defined(_WIN32) && !defined(FLM_USE_HRX)
    if (npu && npu->get_device()) {
        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(exec_path);
        if (!overlay_dir.empty()) {
            auto eng = std::make_unique<flm::aie2::GemmEngine>();
            if (eng->init(npu->get_device(), overlay_dir, /*verbose=*/false,
                          max_k, max_n, /*max_overlays=*/0, /*prefer_large_first=*/true)) {
                impl_->engine = std::move(eng);
                impl_->ok = true;
            }
        }
    }
#else
    (void)npu;
    (void)exec_path;
    (void)max_k;
    (void)max_n;
#endif
    std::lock_guard<std::mutex> lk(g_d3_aie2_bridge_mtx);
    g_d3_aie2_active_bridge = this;
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lk(g_d3_aie2_bridge_mtx);
    if (g_d3_aie2_active_bridge == this) {
        g_d3_aie2_active_bridge = nullptr;
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->ok && impl_->engine && impl_->engine->ready();
}

bool Aie2Bridge::gemm_q4k(void* dst_bf16,
                          int ldy,
                          const uint8_t* w_q4k,
                          const void* x_bf16,
                          int ldx,
                          int M,
                          int K,
                          int N) {
    if (!ready() || M < d3_aie2_prefill_min() || K <= 0 || N <= 0 || (K % kQbCols) != 0) {
        return false;
    }
    const auto* x_ptr = static_cast<const uint16_t*>(x_bf16);
    auto* y_ptr = static_cast<uint16_t*>(dst_bf16);
    return impl_->engine->gemm_bf16_tiled(
        M, K, N, x_ptr, ldx, y_ptr, ldy,
        flm::aie2::TileBFillerStrided(
            [w_q4k, K](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                dequant_q4k_tile_fast(w_q4k, K, dst, dst_stride, n0, k0, n_valid, k_valid);
            }));
}

void Aie2Bridge::vision_mm(void* dst_bf16,
                           int ldy,
                           const void* x_bf16,
                           int ldx,
                           const void* bias_and_w_bf16,
                           int M,
                           int K_pad,
                           int N_pad,
                           int tile_k,
                           int tile_n,
                           bool apply_gelu_tanh) {
    if (M <= 0 || K_pad <= 0 || N_pad <= 0) {
        return;
    }
    const auto* x_ptr = static_cast<const uint16_t*>(x_bf16);
    auto* y_ptr = static_cast<uint16_t*>(dst_bf16);
    const auto* bias = static_cast<const uint16_t*>(bias_and_w_bf16);
    const auto* blocked_w = bias + N_pad;

    bool ok = false;
    if (ready() && M >= 16) {
        ok = impl_->engine->gemm_bf16_tiled(
            M, K_pad, N_pad, x_ptr, ldx, y_ptr, ldy,
            flm::aie2::TileBFillerStrided(
                [blocked_w, K_pad, tile_k, tile_n](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    unpack_vision_blocked_bf16_tile(blocked_w, K_pad, tile_k, tile_n, dst, dst_stride, n0, k0, n_valid, k_valid);
                }));
    }
    if (!ok) {
        host_bf16_gemm_blocked(y_ptr, ldy, x_ptr, ldx, blocked_w, M, K_pad, N_pad, tile_k, tile_n);
    }

    // Add bias and optional tanh-GELU activation in FP32, then round once to BF16.
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kGeluCoeff = 0.044715f;
#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        uint16_t* row = y_ptr + static_cast<size_t>(m) * ldy;
        for (int n = 0; n < N_pad; ++n) {
            float v = bf16_to_f32_fast(row[n]) + bf16_to_f32_fast(bias[n]);
            if (apply_gelu_tanh) {
                const float z = kSqrt2OverPi * (v + kGeluCoeff * v * v * v);
                v = 0.5f * v * (1.0f + std::tanh(z));
            }
            row[n] = f32_to_bf16_fast(v);
        }
    }
}

void Aie2Bridge::vision_mha(void* out_bf16,
                            int out_stride,
                            const void* qkv_bf16,
                            int qkv_stride,
                            const std::vector<std::vector<int>>& grid_thw,
                            int num_heads,
                            int head_dim) {
    const auto* qkv = static_cast<const uint16_t*>(qkv_bf16);
    auto* out = static_cast<uint16_t*>(out_bf16);
    const int H_real = num_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    int row0 = 0;
    for (const auto& g : grid_thw) {
        const int n = g[0] * g[1] * g[2];
        if (n <= 0) continue;
#pragma omp parallel for collapse(2) schedule(dynamic)
        for (int h = 0; h < num_heads; ++h) {
            for (int qi = 0; qi < n; ++qi) {
                const uint16_t* qp = qkv + static_cast<size_t>(row0 + qi) * qkv_stride + h * head_dim;
                std::vector<float> scores(static_cast<size_t>(n));
                float max_s = -1.0e30f;
                for (int ki = 0; ki < n; ++ki) {
                    const uint16_t* kp = qkv + static_cast<size_t>(row0 + ki) * qkv_stride + H_real + h * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += bf16_to_f32_fast(qp[d]) * bf16_to_f32_fast(kp[d]);
                    }
                    const float s = dot * scale;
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
                    const float w = scores[static_cast<size_t>(ki)] * inv_sum;
                    const uint16_t* vp = qkv + static_cast<size_t>(row0 + ki) * qkv_stride + 2 * H_real + h * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        acc[static_cast<size_t>(d)] += w * bf16_to_f32_fast(vp[d]);
                    }
                }
                uint16_t* op = out + static_cast<size_t>(row0 + qi) * out_stride + h * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    op[d] = f32_to_bf16_fast(acc[static_cast<size_t>(d)]);
                }
            }
        }
        row0 += n;
    }
}

void Aie2Bridge::flush_profile() {
    if (!impl_ || !impl_->engine) {
        return;
    }
    const auto st = impl_->engine->stats();
    if (d3_aie2_profile_enabled() && st.calls > 0) {
        const double gflops = (st.total_ms > 0.0) ? (st.total_flops / (st.total_ms * 1.0e6)) : 0.0;
        std::fprintf(stderr,
                     "[d3_aie2] gemm calls=%llu dispatches=%llu total=%.2f ms (wait=%.2f prep=%.2f) %.1f GFLOP/s\n",
                     static_cast<unsigned long long>(st.calls),
                     static_cast<unsigned long long>(st.dispatches),
                     st.total_ms,
                     st.wait_ms,
                     st.prep_ms,
                     gflops);
    }
    impl_->engine->reset_stats();
}

}  // namespace flm::d3_aie2

extern "C" {
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void d3_npu_flush_profile(void) {
    std::lock_guard<std::mutex> lk(g_d3_aie2_bridge_mtx);
    if (g_d3_aie2_active_bridge) {
        g_d3_aie2_active_bridge->flush_profile();
    }
}
}
