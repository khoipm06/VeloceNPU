// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM backend for cohere_asr_npu (Cohere Transcribe 2 Nano).

#include "cohere_asr_npu_aie2.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "audio/cohere_asr_common.hpp"
#include "audio/cohere_asr_simd.hpp"
#include "modules/aie2_gemm.hpp"
#include "npu_utils/npu_utils.hpp"

namespace {

namespace simd = cohere_asr_simd;

inline uint16_t f32_to_bf16_rne(float v) {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t v) {
    return std::bit_cast<float>(static_cast<uint32_t>(v) << 16);
}

inline float round_bf16_scalar(float v) {
    return bf16_to_f32(f32_to_bf16_rne(v));
}

inline float gelu_erf_scalar(float x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline void f32_row_to_bf16(const float* src, uint16_t* dst, int K) {
    int k = 0;
#if defined(__AVX512BF16__)
    for (; k + 16 <= K; k += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k),
                            reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_loadu_ps(src + k))));
    }
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i half = _mm512_set1_epi32(0x7FFF);
    for (; k + 16 <= K; k += 16) {
        const __m512i u = _mm512_castps_si512(_mm512_loadu_ps(src + k));
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
        const __m512i rounded = _mm512_add_epi32(u, _mm512_add_epi32(half, lsb));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16)));
    }
#endif
    for (; k < K; ++k) {
        dst[k] = f32_to_bf16_rne(src[k]);
    }
}

void postprocess_bf16_out(const uint16_t* src, int M, int N, const float* bias, bool gelu, float* dst) {
#pragma omp parallel for num_threads(cohere_asr_cpu::threads()) if (static_cast<int64_t>(M) * N > (1 << 16))
    for (int m = 0; m < M; ++m) {
        const uint16_t* sr = src + static_cast<size_t>(m) * N;
        float* dr = dst + static_cast<size_t>(m) * N;
        int n = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        for (; n + 16 <= N; n += 16) {
            __m512 v = simd::load_bf16(sr + n);
            if (bias) {
                v = simd::round_bf16(_mm512_add_ps(v, _mm512_loadu_ps(bias + n)));
            }
            if (gelu) {
                v = simd::round_bf16(simd::gelu_erf(v));
            }
            _mm512_storeu_ps(dr + n, v);
        }
#endif
        for (; n < N; ++n) {
            float v = bf16_to_f32(sr[n]);
            if (bias) {
                v = round_bf16_scalar(v + bias[n]);
            }
            if (gelu) {
                v = round_bf16_scalar(gelu_erf_scalar(v));
            }
            dr[n] = v;
        }
    }
}

/// Exact row-major BF16 GEMM on host for small M/K/N fallback and FLM_AIE2_VERIFY reference:
/// C[M][N] = rbf(A_bf16[M][K] @ W_bf16[N][K]^T + bias), then rbf(erf GELU) when asked.
void host_bf16_gemm(const uint16_t* a_bf16, int M, int K,
                    const uint16_t* w_bf16, int N,
                    const float* bias, bool gelu, float* C) {
    const int nthreads = cohere_asr_cpu::threads();
#pragma omp parallel for num_threads(nthreads) schedule(static) if (static_cast<int64_t>(M) * N > 4096)
    for (int m = 0; m < M; ++m) {
        const uint16_t* ar = a_bf16 + static_cast<size_t>(m) * K;
        float* cr = C + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const uint16_t* wr = w_bf16 + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            int k = 0;
#if defined(__AVX512BF16__)
            __m512 vsum = _mm512_setzero_ps();
            for (; k + 32 <= K; k += 32) {
                const __m512bh av = reinterpret_cast<__m512bh>(_mm512_loadu_si512(ar + k));
                const __m512bh wv = reinterpret_cast<__m512bh>(_mm512_loadu_si512(wr + k));
                vsum = _mm512_dpbf16_ps(vsum, av, wv);
            }
            acc = _mm512_reduce_add_ps(vsum);
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            __m512 vsum = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) {
                vsum = _mm512_fmadd_ps(simd::load_bf16(ar + k), simd::load_bf16(wr + k), vsum);
            }
            acc = _mm512_reduce_add_ps(vsum);
#endif
            for (; k < K; ++k) {
                acc += bf16_to_f32(ar[k]) * bf16_to_f32(wr[k]);
            }
            if (bias) {
                acc += bias[n];
            }
            float out = round_bf16_scalar(acc);
            if (gelu) {
                out = round_bf16_scalar(gelu_erf_scalar(out));
            }
            cr[n] = out;
        }
    }
}

std::string derive_exec_path(const std::string& xclbin_hint) {
    namespace fs = std::filesystem;
    if (!xclbin_hint.empty()) {
        fs::path p(xclbin_hint);
        if (p.extension() == ".xclbin") {
            p = p.parent_path();
        }
        // Typically <exec_path>/xclbins/<model_folder>
        const fs::path parent = p.parent_path();
        if (parent.filename() == "xclbins" && !parent.parent_path().empty()) {
            return parent.parent_path().string();
        }
        return p.string();
    }
    return {};
}

}  // namespace

struct cohere_asr_gemm_aie2::Impl {
    struct weight_t {
        std::vector<uint16_t> w_bf16;  // [N][K] row-major BF16
        std::vector<float> bias;       // [N] BF16-rounded values, empty when no bias
        int N = 0;
        int K = 0;
    };

    flm::aie2::GemmEngine engine;
    std::vector<std::unique_ptr<weight_t>> weights;
    std::mutex mu;
    int min_rows = 64;
    bool profile = false;
    bool verify = false;
    uint64_t host_calls = 0;
    uint64_t verified_count = 0;
    double worst_cosine = 1.0;

    std::vector<float> tmp;
    std::vector<uint16_t> a_bf16;
    std::vector<uint16_t> c_bf16;
    std::vector<float> ref_f32;
};

cohere_asr_gemm_aie2::cohere_asr_gemm_aie2() : impl_(std::make_unique<Impl>()) {}
cohere_asr_gemm_aie2::~cohere_asr_gemm_aie2() = default;

bool cohere_asr_gemm_aie2::is_aie2_device(npu_xclbin_manager* npu) {
    return npu != nullptr && npu->get_device_gen() == npu_device::device_npu1;
}

std::unique_ptr<cohere_asr_gemm_aie2> cohere_asr_gemm_aie2::try_create(npu_xclbin_manager* npu,
                                                                       const std::string& xclbin_hint,
                                                                       std::string& reason_out) {
    if (!is_aie2_device(npu)) {
        return nullptr;
    }
    if (const char* e = std::getenv("FLM_AIE2_PREFILL"); e && std::strcmp(e, "host") == 0) {
        reason_out = "FLM_AIE2_PREFILL=host";
        return nullptr;
    }

    auto acc = std::make_unique<cohere_asr_gemm_aie2>();
    auto& I = *acc->impl_;
    if (const char* e = std::getenv("FLM_AIE2_COHERE_MIN")) {
        I.min_rows = std::max(1, std::atoi(e));
    }
    if (const char* e = std::getenv("FLM_AIE2_PROFILE")) I.profile = (std::atoi(e) != 0);
    if (const char* e = std::getenv("FLM_AIE2_VERIFY")) I.verify = (std::atoi(e) != 0);

    const std::string overlay_dir = flm::aie2::resolve_overlay_dir(derive_exec_path(xclbin_hint));
    // Claim 1 large-first GEMM hw_context slot (matching whisper_npu and parakeet_tdt_npu) so
    // Cohere Transcribe 3-way co-loads cleanly alongside chat + embeddings within the 6-context NPU1 budget.
    if (!I.engine.init(npu->get_device(), overlay_dir, I.profile,
                       /*max_k=*/4096, /*max_n=*/4608,
                       /*max_overlays=*/1, /*prefer_large_first=*/true)) {
        reason_out = "xclbins_aie2 overlays not available in " + overlay_dir;
        return nullptr;
    }
    std::fprintf(stderr, "cohere_asr: AIE2 16-core BF16->FP32 GEMM encoder (%zu overlay, min_rows=%d)\n",
                 I.engine.overlay_count(), I.min_rows);
    return acc;
}

int cohere_asr_gemm_aie2::add_weight(const float* W, int N, int K, const float* bias,
                                     bool /*exact_a*/, bool /*exact_w*/) {
    if (!W || N <= 0 || K <= 0) {
        throw std::invalid_argument("cohere_asr_gemm_aie2::add_weight: invalid dimensions");
    }
    auto w = std::make_unique<Impl::weight_t>();
    w->N = N;
    w->K = K;
    w->w_bf16.resize(static_cast<size_t>(N) * K);
#pragma omp parallel for num_threads(cohere_asr_cpu::threads()) if (static_cast<int64_t>(N) * K > (1 << 16))
    for (int n = 0; n < N; ++n) {
        f32_row_to_bf16(W + static_cast<size_t>(n) * K, w->w_bf16.data() + static_cast<size_t>(n) * K, K);
    }
    if (bias) {
        w->bias.resize(N);
        for (int n = 0; n < N; ++n) {
            w->bias[n] = round_bf16_scalar(bias[n]);
        }
    }
    impl_->weights.push_back(std::move(w));
    return static_cast<int>(impl_->weights.size()) - 1;
}

void cohere_asr_gemm_aie2::run(int weight, const rows_fn& A, int M, float* C, bool gelu) {
    if (M <= 0) return;
    auto& I = *impl_;
    std::lock_guard<std::mutex> lock(I.mu);
    const auto& w = *I.weights.at(weight);
    const int K = w.K;
    const int N = w.N;
    const float* bias_ptr = w.bias.empty() ? nullptr : w.bias.data();

    const int nthreads = std::max(1, cohere_asr_cpu::threads());
    const size_t tmp_need = static_cast<size_t>(nthreads) * K;
    if (I.tmp.size() < tmp_need) I.tmp.resize(tmp_need);
    const size_t a_need = static_cast<size_t>(M) * K;
    if (I.a_bf16.size() < a_need) I.a_bf16.resize(a_need);

#pragma omp parallel for num_threads(nthreads) if (static_cast<int64_t>(M) * K > (1 << 15))
    for (int r = 0; r < M; ++r) {
        float* t = I.tmp.data() + static_cast<size_t>(omp_get_thread_num()) * K;
        const float* a_row = A(r, t);
        f32_row_to_bf16(a_row, I.a_bf16.data() + static_cast<size_t>(r) * K, K);
    }

    bool used_npu = false;
    if (I.engine.ready() && M >= I.min_rows && K >= 256 && N >= 256) {
        const size_t c_need = static_cast<size_t>(M) * N;
        if (I.c_bf16.size() < c_need) I.c_bf16.resize(c_need);
        if (I.engine.gemm_bf16(M, K, N, I.a_bf16.data(), K, w.w_bf16.data(), K, I.c_bf16.data(), N)) {
            postprocess_bf16_out(I.c_bf16.data(), M, N, bias_ptr, gelu, C);
            used_npu = true;
        }
    }

    if (!used_npu) {
        ++I.host_calls;
        host_bf16_gemm(I.a_bf16.data(), M, K, w.w_bf16.data(), N, bias_ptr, gelu, C);
        return;
    }

    if (I.verify) {
        const size_t c_need = static_cast<size_t>(M) * N;
        if (I.ref_f32.size() < c_need) I.ref_f32.resize(c_need);
        host_bf16_gemm(I.a_bf16.data(), M, K, w.w_bf16.data(), N, bias_ptr, gelu, I.ref_f32.data());
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < c_need; ++i) {
            const double a = C[i], b = I.ref_f32[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        if (na > 0.0 && nb > 0.0) {
            const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
            I.worst_cosine = std::min(I.worst_cosine, cos);
            ++I.verified_count;
        }
    }
}

void cohere_asr_gemm_aie2::begin_transcribe() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->engine.reset_stats();
    impl_->host_calls = 0;
    impl_->verified_count = 0;
    impl_->worst_cosine = 1.0;
}

void cohere_asr_gemm_aie2::flush_profile() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto& I = *impl_;
    if (I.verify && I.verified_count > 0) {
        std::fprintf(stderr, "[aie2-cohere-asr-verify] projections=%llu worst_cosine=%.8f\n",
                     static_cast<unsigned long long>(I.verified_count), I.worst_cosine);
    }
    if (I.profile) {
        const auto st = I.engine.stats_snapshot();
        if (st.calls > 0 || I.host_calls > 0) {
            const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
            std::fprintf(stderr,
                         "[aie2-cohere-asr-profile] npu_calls=%llu host_calls=%llu dispatches=%llu "
                         "npu_ms=%.1f (wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                         static_cast<unsigned long long>(st.calls),
                         static_cast<unsigned long long>(I.host_calls),
                         static_cast<unsigned long long>(st.dispatches),
                         st.total_ms, st.wait_ms, st.prep_ms, gflops);
        }
    }
    std::fflush(stderr);
}
