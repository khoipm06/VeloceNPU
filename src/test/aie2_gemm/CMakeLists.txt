# AIE2 tiled GEMM planner + optional live XRT silicon verification tests.
# Builds CPU-only on hosted CI (no XRT required), and enables live NPU1 hardware
# tests automatically when XRT is provided (-DFLM_TEST_ENABLE_XRT=ON).
cmake_minimum_required(VERSION 3.22)
project(aie2_gemm_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(FLM_TEST_ENABLE_XRT "Link XRT and run live /dev/accel/accel0 silicon checks" OFF)
set(XRT_ROOT "" CACHE PATH "Optional XRT install prefix containing include/xrt and lib/")

set(REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../..")

find_package(Threads REQUIRED)
add_executable(test_aie2_gemm test_aie2_gemm.cpp)
target_link_libraries(test_aie2_gemm PRIVATE Threads::Threads)
target_include_directories(test_aie2_gemm PRIVATE
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/include")
target_compile_definitions(test_aie2_gemm PRIVATE
    FLM_TEST_XCLBINS_AIE2_DIR="${REPO_ROOT}/src/xclbins_aie2")

if(FLM_TEST_ENABLE_XRT AND NOT WIN32)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    if(XRT_ROOT)
        target_include_directories(test_aie2_gemm PRIVATE "${XRT_ROOT}/include")
        target_link_directories(test_aie2_gemm PRIVATE "${XRT_ROOT}/lib" "${XRT_ROOT}/lib64")
    endif()
    find_path(UUID_INCLUDE_DIR NAMES uuid/uuid.h)
    if(UUID_INCLUDE_DIR)
        target_include_directories(test_aie2_gemm PRIVATE "${UUID_INCLUDE_DIR}")
    endif()
    target_compile_options(test_aie2_gemm PRIVATE -O3 -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma)
    target_link_libraries(test_aie2_gemm PRIVATE xrt_coreutil OpenMP::OpenMP_CXX)
else()
    target_compile_definitions(test_aie2_gemm PRIVATE FLM_AIE2_CPU_ONLY=1)
endif()

enable_testing()
add_test(NAME test_aie2_gemm COMMAND test_aie2_gemm)
