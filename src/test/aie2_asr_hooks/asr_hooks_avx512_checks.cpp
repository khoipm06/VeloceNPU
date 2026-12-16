/// \file asr_hooks_avx512_checks.cpp
/// \brief AVX-512 verification for Parakeet-TDT scoped_gemm_override + pack_bf16/unpack parity
///        and Cohere ASR SIMD primitives (round_bf16, load_bf16, exp, gelu_erf).

#include "parakeet_tdt_npu_aie2.hpp"
#include "cohere_asr_simd.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

int g_failures = 0;

void check_true(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "FAIL [" << label << "]\n";
        ++g_failures;
    }
}

uint16_t f32_to_bf16_ref(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_ref(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float round_bf16_ref(float x) {
    return bf16_to_f32_ref(f32_to_bf16_ref(x));
}

void test_parakeet_scoped_gemm_override_and_pack() {
    constexpr int M = 9, K = 35, N = 51;
    std::vector<float> A(static_cast<size_t>(M) * K);
    std::vector<uint16_t> B_raw(static_cast<size_t>(N) * K);
    std::vector<float> bias(N);
    for (int i = 0; i < M * K; ++i) A[i] = std::sin(0.11f * i);
    for (int i = 0; i < N * K; ++i) B_raw[i] = f32_to_bf16_ref(std::cos(0.17f * i));
    for (int i = 0; i < N; ++i) bias[i] = 0.03f * (i - N / 2);

    const auto B = parakeet_tdt_cpu::pack_bf16(B_raw.data(), K, N, K);

    // Verify unpack_packed_bf16_tile matches the production AVX-512 pack_bf16 output bit-for-bit.
    std::vector<uint16_t> unpacked(static_cast<size_t>(N) * K, 0);
    parakeet_tdt_aie2_enc::unpack_packed_bf16_tile(B, unpacked.data(), K, 0, 0, N, K);
    check_true(unpacked == B_raw, "parakeet_tdt_cpu::pack_bf16 <-> unpack_packed_bf16_tile bit-exact");

    // Reference host GEMM output.
    std::vector<float> C_host(static_cast<size_t>(M) * N, 0.0f);
    parakeet_tdt_cpu::gemm(A.data(), K, M, B, bias.data(), C_host.data(), N);

    // 1) Override returning true intercepts gemm().
    struct HookState {
        int calls = 0;
        bool handle = true;
    } outer{0, true}, inner{0, false};

    auto hook = [](void* ctx, const float* /*A*/, size_t /*lda*/, int M_in,
                   const parakeet_tdt_cpu::packed_bf16& B_in, const float* /*bias*/,
                   float* C_out, size_t ldc) -> bool {
        auto* st = static_cast<HookState*>(ctx);
        ++st->calls;
        if (!st->handle) return false;
        for (int m = 0; m < M_in; ++m)
            for (int n = 0; n < B_in.N; ++n)
                C_out[static_cast<size_t>(m) * ldc + n] = 42.0f;
        return true;
    };

    std::vector<float> C_got(static_cast<size_t>(M) * N, 0.0f);
    {
        parakeet_tdt_cpu::scoped_gemm_override g_outer(hook, &outer);
        parakeet_tdt_cpu::gemm(A.data(), K, M, B, bias.data(), C_got.data(), N);
        check_true(outer.calls == 1 && C_got[0] == 42.0f && C_got.back() == 42.0f,
                   "scoped_gemm_override intercepts gemm when hook returns true");

        // 2) Nested override returning false falls back cleanly to host gemm.
        {
            parakeet_tdt_cpu::scoped_gemm_override g_inner(hook, &inner);
            std::fill(C_got.begin(), C_got.end(), -1.0f);
            parakeet_tdt_cpu::gemm(A.data(), K, M, B, bias.data(), C_got.data(), N);
            check_true(inner.calls == 1 && outer.calls == 1 && C_got == C_host,
                       "nested scoped_gemm_override returning false falls back to host gemm");
        }

        // 3) Null suspend override (used by FLM_AIE2_VERIFY) bypasses outer hook cleanly.
        {
            parakeet_tdt_cpu::scoped_gemm_override g_suspend(nullptr, nullptr);
            std::fill(C_got.begin(), C_got.end(), -1.0f);
            parakeet_tdt_cpu::gemm(A.data(), K, M, B, bias.data(), C_got.data(), N);
            check_true(outer.calls == 1 && C_got == C_host,
                       "null scoped_gemm_override suspends outer hook");
        }

        // 4) Exception unwind restores previous override cleanly.
        try {
            parakeet_tdt_cpu::scoped_gemm_override g_throw(hook, &inner);
            throw std::runtime_error("unwind test");
        } catch (const std::runtime_error&) {
        }
        std::fill(C_got.begin(), C_got.end(), 0.0f);
        parakeet_tdt_cpu::gemm(A.data(), K, M, B, bias.data(), C_got.data(), N);
        check_true(outer.calls == 2 && C_got[0] == 42.0f,
                   "scoped_gemm_override restores outer hook after exception unwind");
    }

    // 5) Scope exit restores default (no hook).
    std::fill(C_got.begin(), C_got.end(), -1.0f);
    parakeet_tdt_cpu::gemm(A.data(), K, M, B, bias.data(), C_got.data(), N);
    check_true(outer.calls == 2 && C_got == C_host,
               "scoped_gemm_override restores default host gemm after scope exit");
}

void test_cohere_asr_simd() {
    // round_bf16 + load_bf16 exact bit parity
    alignas(64) float in[16];
    alignas(64) float out[16];
    uint16_t bf_in[16];
    for (int i = 0; i < 16; ++i) {
        in[i] = -3.75f + 0.5123456f * i;
        bf_in[i] = f32_to_bf16_ref(in[i]);
    }
    _mm512_store_ps(out, cohere_asr_simd::round_bf16(_mm512_load_ps(in)));
    bool rbf_ok = true;
    for (int i = 0; i < 16; ++i) {
        if (out[i] != round_bf16_ref(in[i])) rbf_ok = false;
    }
    check_true(rbf_ok, "cohere_asr_simd::round_bf16 exact parity");

    _mm512_store_ps(out, cohere_asr_simd::load_bf16(bf_in));
    bool load_ok = true;
    for (int i = 0; i < 16; ++i) {
        if (out[i] != bf16_to_f32_ref(bf_in[i])) load_ok = false;
    }
    check_true(load_ok, "cohere_asr_simd::load_bf16 exact parity");

    // exp accuracy across [-20, 20]
    bool exp_ok = true;
    for (int blk = 0; blk < 16; ++blk) {
        for (int i = 0; i < 16; ++i) in[i] = -20.0f + (blk * 16 + i) * (40.0f / 255.0f);
        _mm512_store_ps(out, cohere_asr_simd::exp(_mm512_load_ps(in)));
        for (int i = 0; i < 16; ++i) {
            const float ref = std::expf(in[i]);
            if (std::fabs(out[i] - ref) > 1e-5f * std::max(1.0f, ref)) exp_ok = false;
        }
    }
    check_true(exp_ok, "cohere_asr_simd::exp matches std::expf");

    // gelu_erf rounded to bf16 across [-3.8, 4.0]
    bool gelu_ok = true;
    for (int blk = 0; blk < 16; ++blk) {
        for (int i = 0; i < 16; ++i) in[i] = round_bf16_ref(-3.8f + (blk * 16 + i) * (7.8f / 255.0f));
        _mm512_store_ps(out, cohere_asr_simd::round_bf16(cohere_asr_simd::gelu_erf(_mm512_load_ps(in))));
        for (int i = 0; i < 16; ++i) {
            const float ref = round_bf16_ref(0.5f * in[i] * (1.0f + std::erff(in[i] * 0.70710678118654752440f)));
            if (std::fabs(out[i] - ref) > 1e-2f) gelu_ok = false;
        }
    }
    check_true(gelu_ok, "cohere_asr_simd::gelu_erf matches bf16 std::erff reference");
}

}  // namespace

int main() {
    test_parakeet_scoped_gemm_override_and_pack();
    test_cohere_asr_simd();
    if (g_failures != 0) {
        std::cerr << g_failures << " AVX-512 ASR hook check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "test_aie2_asr_hooks: all scalar + AVX-512 checks passed\n";
    return EXIT_SUCCESS;
}
