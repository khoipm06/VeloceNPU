# Standalone unit tests for fused AVX-512 Q4NX decode and submatrix BF16 dequant in lfm3_cpu.hpp.
# CPU-only: requires no NPU or XRT headers. AVX-512 checks live in a separate executable invoked
# only after a scalar CPUID guard so no AVX-512 COMDAT instantiations can leak into the launcher.
cmake_minimum_required(VERSION 3.22)
project(lfm3_cpu_fused_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../..")

find_package(OpenMP)

add_executable(test_lfm3_cpu_fused_avx512 fused_kernel_checks.cpp)
target_include_directories(test_lfm3_cpu_fused_avx512 PRIVATE
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/lfm3_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/include")
target_compile_definitions(test_lfm3_cpu_fused_avx512 PRIVATE FLM_LFM3_CPU_STANDALONE=1)
if(NOT MSVC)
    target_compile_options(test_lfm3_cpu_fused_avx512 PRIVATE -O3 -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -ffast-math)
else()
    target_compile_options(test_lfm3_cpu_fused_avx512 PRIVATE /arch:AVX512 /O2)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_lfm3_cpu_fused_avx512 PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(test_lfm3_cpu_fused test_lfm3_cpu_fused.cpp)
add_dependencies(test_lfm3_cpu_fused test_lfm3_cpu_fused_avx512)
target_compile_definitions(test_lfm3_cpu_fused PRIVATE
    FLM_AVX512_HELPER_EXE="$<TARGET_FILE:test_lfm3_cpu_fused_avx512>")

enable_testing()
add_test(NAME test_lfm3_cpu_fused COMMAND test_lfm3_cpu_fused)
