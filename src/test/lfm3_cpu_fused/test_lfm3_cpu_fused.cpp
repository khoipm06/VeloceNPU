/// \file test_lfm3_cpu_fused.cpp
/// \brief CPUID-guarded entry point for fused AVX-512 Q4NX decode tests.

#include <cstdlib>
#include <iostream>

int run_lfm3_fused_avx512_tests();

namespace {

bool host_has_avx512() {
#if defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq");
#else
    return false;
#endif
#else
    return false;
#endif
}

} // namespace

int main() {
    if (!host_has_avx512()) {
        std::cout << "test_lfm3_cpu_fused: AVX-512 not supported on this host CPU (compile verified, runtime checks skipped)\n";
        return EXIT_SUCCESS;
    }
    return run_lfm3_fused_avx512_tests();
}
