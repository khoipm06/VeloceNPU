/// \file test_lfm3_cpu_fused.cpp
/// \brief CPUID-guarded launcher for fused AVX-512 Q4NX decode tests.

#include <cstdlib>
#include <iostream>

#ifdef _WIN32
#include <process.h>
#else
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

bool host_has_avx512() {
#if defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("fma");
#else
    return false;
#endif
#else
    return false;
#endif
}

int run_avx512_helper_process() {
#ifndef FLM_AVX512_HELPER_EXE
    std::cerr << "FAIL [FLM_AVX512_HELPER_EXE macro not defined]\n";
    return EXIT_FAILURE;
#else
    const char* exe = FLM_AVX512_HELPER_EXE;
    std::cout.flush();
    std::cerr.flush();
#ifdef _WIN32
    const char* const argv[] = {exe, nullptr};
    const intptr_t rc = _spawnv(_P_WAIT, exe, argv);
    return (rc == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
#else
    const pid_t pid = fork();
    if (pid < 0) {
        std::cerr << "FAIL [fork for AVX-512 helper failed]\n";
        return EXIT_FAILURE;
    }
    if (pid == 0) {
        char* const argv[] = {const_cast<char*>(exe), nullptr};
        execv(exe, argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return EXIT_FAILURE;
    }
    return (WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS) ? EXIT_SUCCESS : EXIT_FAILURE;
#endif
#endif
}

} // namespace

int main() {
    if (!host_has_avx512()) {
        std::cout << "test_lfm3_cpu_fused: AVX-512 not supported on this host CPU (compile verified, runtime checks skipped)\n";
        return EXIT_SUCCESS;
    }
    return run_avx512_helper_process();
}
