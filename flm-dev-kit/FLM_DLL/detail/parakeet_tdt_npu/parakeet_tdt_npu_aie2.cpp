// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM accelerator for parakeet_tdt_npu encoder.

#include "parakeet_tdt_npu_aie2.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <immintrin.h>
#include <vector>

#include "modules/aie2_gemm.hpp"
#include "npu_utils/npu_utils.hpp"

namespace {

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_f32(uint16_t v) {
    return std::bit_cast<float>(static_cast<uint32_t>(v) << 16);
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
inline __m256i f32_to_bf16_16(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
}

inline __m512 bf16_to_f32_16(__m256i v) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}
#endif

void f32_rows_to_bf16(const float* src, size_t lda, int M, int K, uint16_t* dst) {
    for (int m = 0; m < M; ++m) {
        const float* sr = src + static_cast<size_t>(m) * lda;
        uint16_t* dr = dst + static_cast<size_t>(m) * K;
        int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        for (; k + 16 <= K; k += 16) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + k), f32_to_bf16_16(_mm512_loadu_ps(sr + k)));
        }
#endif
        for (; k < K; ++k) dr[k] = f32_to_bf16_rne(sr[k]);
    }
}

void bf16_rows_to_f32(const uint16_t* src, int M, int N, const float* bias, float* dst, size_t ldc) {
    for (int m = 0; m < M; ++m) {
        const uint16_t* sr = src + static_cast<size_t>(m) * N;
        float* dr = dst + static_cast<size_t>(m) * ldc;
        int n = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        if (bias) {
            for (; n + 16 <= N; n += 16) {
                const __m512 v = bf16_to_f32_16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + n)));
                _mm512_storeu_ps(dr + n, _mm512_add_ps(v, _mm512_loadu_ps(bias + n)));
            }
        } else {
            for (; n + 16 <= N; n += 16) {
                const __m512 v = bf16_to_f32_16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + n)));
                _mm512_storeu_ps(dr + n, v);
            }
        }
#endif
        if (bias) {
            for (; n < N; ++n) dr[n] = bf16_to_f32(sr[n]) + bias[n];
        } else {
            for (; n < N; ++n) dr[n] = bf16_to_f32(sr[n]);
        }
    }
}

/// Unpack a [n_valid, k_valid] submatrix from Parakeet's 16-row-strip packed BF16 layout `[Np/16][K][16]`
/// into row-major BF16 with row stride `dst_stride`.
void unpack_packed_bf16_tile(const parakeet_tdt_cpu::packed_bf16& B,
                             uint16_t* dst, int dst_stride,
                             int n0, int k0, int n_valid, int k_valid) {
    const int K = B.K;
    const uint16_t* src = B.d.data();
    int r = 0;
    while (r < n_valid) {
        const int n = n0 + r;
        const int strip = n / 16;
        const int lane0 = n % 16;
        const int take = std::min(16 - lane0, n_valid - r);
        const uint16_t* strip_base = src + static_cast<size_t>(strip) * K * 16 + static_cast<size_t>(k0) * 16;
        for (int dr = 0; dr < take; ++dr) {
            uint16_t* out_row = dst + static_cast<size_t>(r + dr) * dst_stride;
            const uint16_t* col_ptr = strip_base + (lane0 + dr);
            for (int k = 0; k < k_valid; ++k) {
                out_row[k] = col_ptr[static_cast<size_t>(k) * 16];
            }
        }
        r += take;
    }
}

std::string derive_exec_path(const std::string& xclbin_dir) {
    namespace fs = std::filesystem;
    if (!xclbin_dir.empty()) {
        const fs::path p(xclbin_dir);
        // xclbin_dir is typically <exec_path>/xclbins/<model_name>
        const fs::path parent = p.parent_path();
        if (parent.filename() == "xclbins" && !parent.parent_path().empty()) {
            return parent.parent_path().string();
        }
        return p.string();
    }
    return {};
}

}  // namespace

struct parakeet_tdt_aie2_enc::Impl {
    flm::aie2::GemmEngine engine;
    int min_rows = 64;
    bool profile = false;
    bool verify = false;
    uint64_t verified_count = 0;
    double worst_cosine = 1.0;
    std::vector<uint16_t> a_bf16;
    std::vector<uint16_t> c_bf16;
    std::vector<float> ref_f32;
};

parakeet_tdt_aie2_enc::parakeet_tdt_aie2_enc() : impl_(std::make_unique<Impl>()) {}
parakeet_tdt_aie2_enc::~parakeet_tdt_aie2_enc() = default;

bool parakeet_tdt_aie2_enc::is_aie2_device(npu_xclbin_manager* npu) {
    return npu != nullptr && npu->get_device_gen() == npu_device::device_npu1;
}

std::unique_ptr<parakeet_tdt_aie2_enc> parakeet_tdt_aie2_enc::try_create(npu_xclbin_manager* npu,
                                                                         const std::string& xclbin_dir,
                                                                         std::string& reason_out) {
    if (!npu || npu->get_device_gen() != npu_device::device_npu1) {
        return nullptr;
    }
    if (const char* e = std::getenv("FLM_AIE2_PREFILL"); e && std::strcmp(e, "host") == 0) {
        reason_out = "FLM_AIE2_PREFILL=host";
        return nullptr;
    }

    auto acc = std::make_unique<parakeet_tdt_aie2_enc>();
    auto& I = *acc->impl_;
    if (const char* e = std::getenv("FLM_AIE2_PARAKEET_MIN")) {
        I.min_rows = std::max(1, std::atoi(e));
    }
    if (const char* e = std::getenv("FLM_AIE2_PROFILE")) I.profile = (std::atoi(e) != 0);
    if (const char* e = std::getenv("FLM_AIE2_VERIFY")) I.verify = (std::atoi(e) != 0);

    const std::string overlay_dir = flm::aie2::resolve_overlay_dir(derive_exec_path(xclbin_dir));
    // Claim 1 large-first GEMM hw_context slot (matching whisper_npu) so Parakeet-TDT 3-way
    // co-loads cleanly alongside chat + embeddings within the 6-context NPU1 hardware budget.
    if (!I.engine.init(npu->get_device(), overlay_dir, I.profile,
                       /*max_k=*/4096, /*max_n=*/4096,
                       /*max_overlays=*/1, /*prefer_large_first=*/true)) {
        reason_out = "xclbins_aie2 overlays not available in " + overlay_dir;
        return nullptr;
    }
    std::fprintf(stderr, "parakeet_tdt: AIE2 16-core BF16->FP32 GEMM encoder (%zu overlay, min_rows=%d)\n",
                 I.engine.overlay_count(), I.min_rows);
    return acc;
}

void parakeet_tdt_aie2_enc::begin_transcribe() {
    if (!impl_) return;
    impl_->engine.reset_stats();
    impl_->verified_count = 0;
    impl_->worst_cosine = 1.0;
}

void parakeet_tdt_aie2_enc::flush_profile() {
    if (!impl_) return;
    auto& I = *impl_;
    if (I.verify && I.verified_count > 0) {
        std::fprintf(stderr, "[aie2-parakeet-verify] projections=%llu worst_cosine=%.8f\n",
                     static_cast<unsigned long long>(I.verified_count), I.worst_cosine);
    }
    if (I.profile) {
        const auto st = I.engine.stats_snapshot();
        if (st.calls > 0) {
            const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
            std::fprintf(stderr,
                         "[aie2-parakeet-profile] npu_calls=%llu dispatches=%llu npu_ms=%.1f "
                         "(wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                         static_cast<unsigned long long>(st.calls),
                         static_cast<unsigned long long>(st.dispatches),
                         st.total_ms, st.wait_ms, st.prep_ms, gflops);
        }
    }
    std::fflush(stderr);
}

bool parakeet_tdt_aie2_enc::gemm_hook(void* ctx, const float* A, size_t lda, int M,
                                      const parakeet_tdt_cpu::packed_bf16& B, const float* bias,
                                      float* C, size_t ldc) {
    auto* self = static_cast<parakeet_tdt_aie2_enc*>(ctx);
    if (!self || !self->impl_) return false;
    auto& I = *self->impl_;
    const int K = B.K;
    const int N = B.N;
    if (!I.engine.ready() || M < I.min_rows || K < 256 || N < 256) {
        return false;
    }

    const size_t a_need = static_cast<size_t>(M) * K;
    const size_t c_need = static_cast<size_t>(M) * N;
    if (I.a_bf16.size() < a_need) I.a_bf16.resize(a_need);
    if (I.c_bf16.size() < c_need) I.c_bf16.resize(c_need);

    f32_rows_to_bf16(A, lda, M, K, I.a_bf16.data());

    const flm::aie2::TileBFillerStrided filler =
        [&B](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
            unpack_packed_bf16_tile(B, dst, dst_stride, n0, k0, n_valid, k_valid);
        };
    if (!I.engine.gemm_bf16_tiled(M, K, N, I.a_bf16.data(), K, I.c_bf16.data(), N, filler)) {
        return false;
    }
    bf16_rows_to_f32(I.c_bf16.data(), M, N, bias, C, ldc);

    if (I.verify) {
        if (I.ref_f32.size() < c_need) I.ref_f32.resize(c_need);
        {
            parakeet_tdt_cpu::scoped_gemm_override suspend(nullptr, nullptr);
            parakeet_tdt_cpu::gemm(A, lda, M, B, bias, I.ref_f32.data(), N);
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int m = 0; m < M; ++m) {
            const float* cr = C + static_cast<size_t>(m) * ldc;
            const float* rr = I.ref_f32.data() + static_cast<size_t>(m) * N;
            for (int n = 0; n < N; ++n) {
                const double a = cr[n], b = rr[n];
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
        }
        if (na > 0.0 && nb > 0.0) {
            const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
            I.worst_cosine = std::min(I.worst_cosine, cos);
            ++I.verified_count;
        }
    }
    return true;
}
