# Standalone unit tests for flm::q4nx (flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp).
# Portable checks (Q4 signedness detection, RMSNorm, RoPE, SwiGLU, striped KV indexing, GQA attention)
# run unconditionally; AVX-512 kernel checks live in a separate executable so no AVX-512 COMDAT
# instantiations (e.g. std::mt19937, std::to_string) can ever leak into the scalar test binary.
cmake_minimum_required(VERSION 3.22)
project(aie2_q4nx_host_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../..")

find_package(OpenMP)

add_executable(test_aie2_q4nx_avx512 avx512_q4nx_checks.cpp)
target_include_directories(test_aie2_q4nx_avx512 PRIVATE
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/include")
target_compile_definitions(test_aie2_q4nx_avx512 PRIVATE FLM_Q4NX_HOST_STANDALONE=1)
if(NOT MSVC)
    target_compile_options(test_aie2_q4nx_avx512 PRIVATE -O3 -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -ffast-math)
else()
    target_compile_options(test_aie2_q4nx_avx512 PRIVATE /arch:AVX512 /O2)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_aie2_q4nx_avx512 PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(test_aie2_q4nx_host test_aie2_q4nx_host.cpp)
add_dependencies(test_aie2_q4nx_host test_aie2_q4nx_avx512)
target_include_directories(test_aie2_q4nx_host PRIVATE
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/include")
target_compile_definitions(test_aie2_q4nx_host PRIVATE
    FLM_Q4NX_HOST_STANDALONE=1
    FLM_AVX512_HELPER_EXE="$<TARGET_FILE:test_aie2_q4nx_avx512>")
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_aie2_q4nx_host PRIVATE OpenMP::OpenMP_CXX)
endif()

enable_testing()
add_test(NAME test_aie2_q4nx_host COMMAND test_aie2_q4nx_host)
