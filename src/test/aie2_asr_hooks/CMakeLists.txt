# Standalone CPU unit tests for VeloceNPU AIE2 ASR hooks:
# - parakeet_tdt_aie2_enc::unpack_packed_bf16_tile (scalar + packed strip roundtrip)
# - parakeet_tdt_cpu::scoped_gemm_override nesting, exception safety, and fallback
# - cohere_asr_simd AVX-512 BF16 rounding, exp, and exact erf GELU parity
# CPU-only: requires no NPU or XRT headers. AVX-512 checks live in a separate helper executable
# invoked only after a scalar CPUID guard so no AVX-512 COMDAT code leaks into the launcher.
cmake_minimum_required(VERSION 3.22)
project(aie2_asr_hooks_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../..")

find_package(OpenMP)

add_executable(test_aie2_asr_hooks_avx512
    asr_hooks_avx512_checks.cpp
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/parakeet_tdt_npu/audio/parakeet_tdt_gemm.cpp"
)
target_include_directories(test_aie2_asr_hooks_avx512 PRIVATE
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/parakeet_tdt_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/parakeet_tdt_npu/audio"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/cohere_asr_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/cohere_asr_npu/audio"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/include"
)
if(NOT MSVC)
    target_compile_options(test_aie2_asr_hooks_avx512 PRIVATE
        -O3 -fno-fast-math -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -include climits)
else()
    target_compile_options(test_aie2_asr_hooks_avx512 PRIVATE /arch:AVX512 /O2 /fp:precise /FIclimits)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_aie2_asr_hooks_avx512 PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(test_aie2_asr_hooks test_aie2_asr_hooks.cpp)
add_dependencies(test_aie2_asr_hooks test_aie2_asr_hooks_avx512)
target_include_directories(test_aie2_asr_hooks PRIVATE
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/parakeet_tdt_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/parakeet_tdt_npu/audio"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/gemma_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/qwen3_asr_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/hunyuan_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/qwen2vl_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/qwen3vl_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/qwen3_5vl_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/minicpm_ocr_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/minicpm_v_4_7_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/minicpm_v_4_7_bf16_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/minicpm_v_4_7_q80_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/d1o_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/d3_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/gemma4_12b_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/gemma4e_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/gemma4e_dflash"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/hy_mem_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/inkling2_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/minicpm5_moe_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/minicpm_v_4_7_moe_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/qwen3_6_moe_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/gpt_oss_npu"
    "${REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/lfm3_npu"
)
target_compile_definitions(test_aie2_asr_hooks PRIVATE
    FLM_GEMMA_AIE2_HELPERS_ONLY=1
    FLM_QWEN3_ASR_AIE2_HELPERS_ONLY=1
    FLM_HUNYUAN_AIE2_HELPERS_ONLY=1
    FLM_QWEN2VL_AIE2_HELPERS_ONLY=1
    FLM_QWEN3VL_AIE2_HELPERS_ONLY=1
    FLM_QWEN3_5VL_AIE2_HELPERS_ONLY=1
    FLM_MINICPM_OCR_AIE2_HELPERS_ONLY=1
    FLM_MINICPM_V_AIE2_HELPERS_ONLY=1
    FLM_MINICPM_V_BF16_AIE2_HELPERS_ONLY=1
    FLM_MINICPM_V_Q80_AIE2_HELPERS_ONLY=1
    FLM_D1O_AIE2_HELPERS_ONLY=1
    FLM_D3_AIE2_HELPERS_ONLY=1
    FLM_GEMMA4_12B_AIE2_HELPERS_ONLY=1
    FLM_GEMMA4E_AIE2_HELPERS_ONLY=1
    FLM_GEMMA4E_DFLASH_AIE2_HELPERS_ONLY=1
    FLM_QWEN3_8MTP_AIE2_HELPERS_ONLY=1
    FLM_HY_MEM_AIE2_HELPERS_ONLY=1
    FLM_INKLING2_AIE2_HELPERS_ONLY=1
    FLM_MINICPM5_MOE_AIE2_HELPERS_ONLY=1
    FLM_MINICPM_V_MOE_AIE2_HELPERS_ONLY=1
    FLM_QWEN3_6_MOE_AIE2_HELPERS_ONLY=1
    FLM_QWEN4_MOE_AIE2_HELPERS_ONLY=1
    FLM_GPT_OSS_AIE2_HELPERS_ONLY=1
    FLM_D1_AIE2_HELPERS_ONLY=1
    FLM_AVX512_HELPER_EXE="$<TARGET_FILE:test_aie2_asr_hooks_avx512>")

enable_testing()
add_test(NAME test_aie2_asr_hooks COMMAND test_aie2_asr_hooks)
