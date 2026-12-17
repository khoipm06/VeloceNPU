# Reusable helper for building an FLM_DLL engine shared library from
# flm-dev-kit/FLM_DLL/detail/<target>, superseding src/lib/<backend>/lib<target>.so.

function(flm_add_devkit_engine target_name)
    if(TARGET "${target_name}")
        return()
    endif()

    set(_devkit_root "${CMAKE_CURRENT_SOURCE_DIR}/../flm-dev-kit/FLM_DLL")
    set(_engine_dir "${_devkit_root}/detail/${target_name}")

    file(GLOB _engine_sources CONFIGURE_DEPENDS "${_engine_dir}/*.cpp")
    file(GLOB _engine_spec_sources CONFIGURE_DEPENDS
        "${_engine_dir}/verify/*.cpp"
        "${_engine_dir}/speculate/*.cpp"
    )
    if(target_name STREQUAL "inkling2_npu")
        list(FILTER _engine_spec_sources EXCLUDE REGEX "/dflash2_lmhead\\.cpp$")
    endif()
    if(_engine_spec_sources)
        list(APPEND _engine_sources ${_engine_spec_sources})
        if(MSVC)
            set_source_files_properties(${_engine_spec_sources} PROPERTIES COMPILE_OPTIONS /fp:precise)
        else()
            set_source_files_properties(${_engine_spec_sources} PROPERTIES COMPILE_OPTIONS -fno-fast-math)
        endif()
    endif()
    file(GLOB _engine_sub_sources CONFIGURE_DEPENDS
        "${_engine_dir}/audio/*.cpp"
        "${_engine_dir}/decoder/*.cpp"
        "${_engine_dir}/align/*.cpp"
        "${_engine_dir}/prefill/*.cpp"
        "${_engine_dir}/npu/*.cpp"
    )
    list(FILTER _engine_sub_sources EXCLUDE REGEX "/test_[^/]+\\.cpp$")
    if(_engine_sub_sources)
        list(APPEND _engine_sources ${_engine_sub_sources})
        if(MSVC)
            set_source_files_properties(${_engine_sub_sources} PROPERTIES COMPILE_OPTIONS "/fp:precise;/FIclimits")
        else()
            set_source_files_properties(${_engine_sub_sources} PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-include;climits")
        endif()
    endif()
    add_library("${target_name}" SHARED ${_engine_sources})

    if(MSVC)
        set_target_properties("${target_name}" PROPERTIES
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
            WINDOWS_EXPORT_ALL_SYMBOLS ON
        )
    endif()

    target_include_directories("${target_name}" BEFORE PRIVATE
        "${_devkit_root}/include"
        "${_engine_dir}"
    )
    if(NOT FLM_USE_HRX)
        if(NOT WIN32 AND XRT_FOUND)
            target_include_directories("${target_name}" PRIVATE ${XRT_INCLUDE_DIRS})
        else()
            target_include_directories("${target_name}" PRIVATE ${XRT_INCLUDE_DIR})
        endif()
        if(NOT WIN32)
            find_path(_flm_devkit_uuid_inc NAMES uuid/uuid.h)
            if(_flm_devkit_uuid_inc)
                target_include_directories("${target_name}" PRIVATE "${_flm_devkit_uuid_inc}")
            endif()
        endif()
    endif()
    if(NOT WIN32)
        find_path(_flm_devkit_libdrm_inc NAMES libdrm/drm.h)
        if(_flm_devkit_libdrm_inc)
            target_include_directories("${target_name}" PRIVATE "${_flm_devkit_libdrm_inc}")
        endif()
    endif()

    target_compile_features("${target_name}" PRIVATE cxx_std_20)
    target_compile_definitions("${target_name}" PRIVATE
        VERBOSE=${FLM_ENGINE_VERBOSE}
        DEBUG_LEVEL=${FLM_ENGINE_DEBUG_LEVEL}
    )
    if(FLM_USE_HRX)
        target_compile_definitions("${target_name}" PRIVATE FLM_USE_HRX=1)
    endif()
    if(WIN32)
        target_compile_definitions("${target_name}" PRIVATE
            WIN32_LEAN_AND_MEAN
            NOMINMAX
            _CRT_SECURE_NO_WARNINGS
            _CRT_NONSTDC_NO_DEPRECATE
            __WINDOWS__
        )
    endif()

    if(MSVC)
        target_compile_options("${target_name}" PRIVATE /arch:AVX512)
    else()
        target_compile_options("${target_name}" PRIVATE
            -O3 -Wall -fmax-errors=1
            -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma
            -ffast-math
        )
        if(FLM_ENGINE_NATIVE_ARCH)
            target_compile_options("${target_name}" PRIVATE -march=native)
        endif()
    endif()
    if(target_name STREQUAL "cohere_asr_npu")
        if(MSVC)
            target_compile_options("${target_name}" PRIVATE /fp:precise /FIclimits)
        else()
            target_compile_options("${target_name}" PRIVATE -fno-fast-math -include climits -mavx512bf16)
        endif()
    elseif((target_name STREQUAL "gemma_npu" OR target_name STREQUAL "d1o_npu") AND NOT MSVC)
        target_compile_options("${target_name}" PRIVATE -mavx512bf16)
    elseif(target_name STREQUAL "qwen3_asr_npu")
        target_include_directories("${target_name}" PRIVATE "${_devkit_root}/detail/q4nx")
        if(NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16 -mavx512vnni -mavx512vbmi)
        endif()
    elseif(target_name STREQUAL "hunyuan_npu" OR target_name STREQUAL "embedding_gemma2_npu")
        target_include_directories("${target_name}" PRIVATE "${_devkit_root}/detail/q4nx")
    elseif(target_name STREQUAL "hy_mem_npu" OR target_name STREQUAL "gpt_oss_npu")
        target_include_directories("${target_name}" PRIVATE "${_devkit_root}/detail/q4nx")
        if(NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16)
        endif()
    elseif(target_name STREQUAL "inkling2_npu")
        target_include_directories("${target_name}" PRIVATE
            "${_devkit_root}/detail/q4nx"
            "${_devkit_root}/../aie2p-launchlib/launchlib/include"
        )
        if(NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16 -mavx512vnni -mf16c)
        endif()
    elseif(target_name STREQUAL "minicpm5_moe_npu")
        target_include_directories("${target_name}" PRIVATE
            "${_devkit_root}/detail/q4nx"
            "${_devkit_root}/../aie2p-launchlib/launchlib/include"
        )
        if(NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16)
        endif()
    elseif(target_name STREQUAL "qwen2vl_npu")
        target_sources("${target_name}" PRIVATE
            "${_devkit_root}/detail/vision_common/conv3dPatchEmbedding.cpp"
        )
        file(GLOB _qwen2vl_extra CONFIGURE_DEPENDS
            "${_devkit_root}/detail/dequant/*.cpp"
            "${_devkit_root}/detail/gemm/*.cpp"
        )
        target_sources("${target_name}" PRIVATE ${_qwen2vl_extra})
    elseif(target_name STREQUAL "qwen3vl_npu" OR target_name STREQUAL "qwen3vl_flash")
        target_sources("${target_name}" PRIVATE
            "${_devkit_root}/detail/vision_common/conv3dPatchEmbedding.cpp"
            "${_devkit_root}/detail/vision_common/pos_embed_interpolate.cpp"
        )
        file(GLOB _qwen3vl_extra CONFIGURE_DEPENDS
            "${_devkit_root}/detail/dequant/*.cpp"
            "${_devkit_root}/detail/gemm/*.cpp"
            "${_devkit_root}/detail/lm_head/*.cpp"
        )
        target_sources("${target_name}" PRIVATE ${_qwen3vl_extra})
    elseif(target_name STREQUAL "minicpm_ocr_npu"
           OR target_name STREQUAL "minicpm_v_4_7_npu"
           OR target_name STREQUAL "minicpm_v_4_7_bf16_npu"
           OR target_name STREQUAL "minicpm_v_4_7_q80_npu"
           OR target_name STREQUAL "minicpm_v_4_7_moe_npu")
        target_include_directories("${target_name}" PRIVATE "${_devkit_root}/detail/q4nx")
        if(target_name STREQUAL "minicpm_v_4_7_moe_npu" AND NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16)
        endif()
        if(target_name STREQUAL "minicpm_v_4_7_npu"
           OR target_name STREQUAL "minicpm_v_4_7_bf16_npu"
           OR target_name STREQUAL "minicpm_v_4_7_q80_npu")
            target_compile_definitions("${target_name}" PRIVATE
                FLM_PREFILL_GDN_ON_CPU
                FLM_PREFILL_CONV_ON_CPU
            )
        endif()
        file(GLOB _minicpm_img CONFIGURE_DEPENDS
            "${_engine_dir}/image/*.cpp"
            "${_engine_dir}/image/npu/*.cpp"
            "${_devkit_root}/detail/gemm/*.cpp"
            "${_devkit_root}/detail/lm_head/*.cpp"
        )
        file(GLOB _minicpm_dequant CONFIGURE_DEPENDS "${_devkit_root}/detail/dequant/*.cpp")
        if(NOT MSVC AND _minicpm_dequant)
            set_source_files_properties(${_minicpm_dequant} PROPERTIES COMPILE_OPTIONS -fvisibility=hidden)
        endif()
        target_sources("${target_name}" PRIVATE ${_minicpm_img} ${_minicpm_dequant})
    elseif(target_name STREQUAL "qwen4_moe_npu")
        target_include_directories("${target_name}" PRIVATE
            "${_devkit_root}/detail/q4nx"
            "${_devkit_root}/../aie2p-launchlib/launchlib/include"
        )
        if(NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16 -mavx512vnni)
        endif()
        file(GLOB _qwen4_moe_vision CONFIGURE_DEPENDS "${_devkit_root}/detail/vision_common/*.cpp")
        target_sources("${target_name}" PRIVATE ${_qwen4_moe_vision})
    elseif(target_name STREQUAL "qwen3_5vl_npu" OR target_name STREQUAL "qwen3_6_moe_npu")
        target_include_directories("${target_name}" PRIVATE "${_devkit_root}/detail/q4nx")
        if(target_name STREQUAL "qwen3_6_moe_npu" AND NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16)
        endif()
        file(GLOB _qwen3_5vl_extra CONFIGURE_DEPENDS
            "${_devkit_root}/detail/vision_common/*.cpp"
            "${_devkit_root}/detail/gemm/*.cpp"
            "${_devkit_root}/detail/lm_head/*.cpp"
        )
        file(GLOB _qwen3_5vl_dequant CONFIGURE_DEPENDS "${_devkit_root}/detail/dequant/*.cpp")
        if(NOT MSVC AND _qwen3_5vl_dequant)
            set_source_files_properties(${_qwen3_5vl_dequant} PROPERTIES COMPILE_OPTIONS -fvisibility=hidden)
        endif()
        if(NOT MSVC)
            file(GLOB _qwen3_5vl_spec CONFIGURE_DEPENDS "${_engine_dir}/speculate/*.cpp")
            if(_qwen3_5vl_spec)
                set_source_files_properties(${_qwen3_5vl_spec} PROPERTIES COMPILE_OPTIONS "-fno-fast-math;-mavx512bf16")
            endif()
        endif()
        target_sources("${target_name}" PRIVATE ${_qwen3_5vl_extra} ${_qwen3_5vl_dequant})
    elseif(target_name STREQUAL "d3_npu")
        target_include_directories("${target_name}" PRIVATE "${_devkit_root}/detail/q4nx")
        if(NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16)
        endif()
        file(GLOB _d3_extra CONFIGURE_DEPENDS
            "${_devkit_root}/detail/gemm/*.cpp"
            "${_devkit_root}/detail/vision_common/*.cpp"
        )
        list(APPEND _d3_extra
            "${_devkit_root}/detail/qwen3_5vl_npu/rot_pos_emb.cpp"
            "${_devkit_root}/detail/qwen3_5vl_npu/qwen3_5vision_prefill_helper.cpp"
        )
        file(GLOB _d3_dequant CONFIGURE_DEPENDS "${_devkit_root}/detail/dequant/*.cpp")
        if(NOT MSVC AND _d3_dequant)
            set_source_files_properties(${_d3_dequant} PROPERTIES COMPILE_OPTIONS -fvisibility=hidden)
        endif()
        target_sources("${target_name}" PRIVATE ${_d3_extra} ${_d3_dequant})
    elseif(target_name STREQUAL "gemma4_12b_npu"
           OR target_name STREQUAL "gemma4e_npu"
           OR target_name STREQUAL "gemma4e_flash"
           OR target_name STREQUAL "gemma4e_dflash"
           OR target_name STREQUAL "gemma4e_dflash_flash")
        target_include_directories("${target_name}" PRIVATE "${_devkit_root}/detail/q4nx")
        if(target_name STREQUAL "gemma4e_dflash" OR target_name STREQUAL "gemma4e_dflash_flash")
            target_include_directories("${target_name}" PRIVATE "${_devkit_root}/../aie2p-launchlib/launchlib/include")
            if(target_name STREQUAL "gemma4e_dflash_flash")
                set(_mtp_draft_src "${_devkit_root}/detail/gemma4e_dflash/mtp_draft.cpp")
                target_sources("${target_name}" PRIVATE "${_mtp_draft_src}")
                set_source_files_properties("${_mtp_draft_src}" PROPERTIES
                    COMPILE_OPTIONS "$<$<BOOL:${MSVC}>:/fp:precise>$<$<NOT:$<BOOL:${MSVC}>>:-fno-fast-math>"
                )
            elseif(EXISTS "${_engine_dir}/mtp_draft.cpp")
                set_source_files_properties("${_engine_dir}/mtp_draft.cpp" PROPERTIES
                    COMPILE_OPTIONS "$<$<BOOL:${MSVC}>:/fp:precise>$<$<NOT:$<BOOL:${MSVC}>>:-fno-fast-math>"
                )
            endif()
        endif()
        if(target_name STREQUAL "gemma4e_flash" AND TARGET gemma4e_npu)
            target_link_libraries("${target_name}" PRIVATE gemma4e_npu)
        elseif(target_name STREQUAL "gemma4e_dflash_flash" AND TARGET gemma4e_dflash)
            target_link_libraries("${target_name}" PRIVATE gemma4e_dflash)
        endif()
        if(NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16)
        endif()
        file(GLOB _gemma4_extra CONFIGURE_DEPENDS
            "${_devkit_root}/detail/gemm/*.cpp"
            "${_devkit_root}/detail/lm_head/*.cpp"
        )
        list(APPEND _gemma4_extra "${_devkit_root}/detail/vision_common/norm.cpp")
        file(GLOB _gemma4_dequant CONFIGURE_DEPENDS "${_devkit_root}/detail/dequant/*.cpp")
        if(NOT MSVC AND _gemma4_dequant)
            set_source_files_properties(${_gemma4_dequant} PROPERTIES COMPILE_OPTIONS -fvisibility=hidden)
        endif()
        target_sources("${target_name}" PRIVATE ${_gemma4_extra} ${_gemma4_dequant})
    elseif(target_name STREQUAL "qwen3_8mtp_npu")
        target_include_directories("${target_name}" PRIVATE "${_devkit_root}/detail/q4nx")
        if(NOT MSVC)
            target_compile_options("${target_name}" PRIVATE -mavx512bf16)
        endif()
        file(GLOB _qwen3_8mtp_extra CONFIGURE_DEPENDS
            "${_engine_dir}/common/*.cpp"
            "${_engine_dir}/common/npu/*.cpp"
            "${_engine_dir}/prefill/npu/*.cpp"
            "${_engine_dir}/speculate/npu/*.cpp"
            "${_engine_dir}/verify/npu/*.cpp"
            "${_engine_dir}/image/*.cpp"
            "${_engine_dir}/image/npu/*.cpp"
        )
        list(FILTER _qwen3_8mtp_extra EXCLUDE REGEX "/test_[^/]+\\.cpp$")
        target_sources("${target_name}" PRIVATE ${_qwen3_8mtp_extra})
    endif()

    find_package(OpenMP REQUIRED)
    target_link_libraries("${target_name}" PRIVATE OpenMP::OpenMP_CXX)

    target_link_directories("${target_name}" PRIVATE "${FLM_ENGINE_LIB_DIR}")
    if(FLM_USE_HRX)
        target_link_libraries("${target_name}" PRIVATE hrx::hrx)
    else()
        if(NOT WIN32 AND XRT_FOUND)
            target_link_directories("${target_name}" PRIVATE ${XRT_LIBRARY_DIRS})
        else()
            target_link_directories("${target_name}" PRIVATE ${XRT_LIB_DIR})
        endif()
        if(XRT_BUILT_FROM_SOURCE AND TARGET xrt_coreutil)
            target_link_libraries("${target_name}" PRIVATE xrt_coreutil)
        elseif(NOT WIN32 AND XRT_FOUND)
            target_link_libraries("${target_name}" PRIVATE ${XRT_LIBRARIES})
        else()
            target_link_libraries("${target_name}" PRIVATE xrt_coreutil)
        endif()
        if(WIN32)
            target_link_libraries("${target_name}" PRIVATE aiebu_static)
        else()
            target_link_libraries("${target_name}" PRIVATE "${FLM_ENGINE_LIB_DIR}/libaiebu.a")
        endif()
    endif()

    if(WIN32)
        target_link_libraries("${target_name}" PRIVATE q4_npu_eXpress gemm dequant mha)
    else()
        target_link_options("${target_name}" PRIVATE -Wl,-Bsymbolic-functions)
        target_link_options("${target_name}" PRIVATE -Wl,--allow-shlib-undefined)
    endif()

    set_target_properties("${target_name}" PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/engines"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/engines"
    )
    foreach(_cfg RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
        set_target_properties("${target_name}" PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_BINARY_DIR}/engines"
            RUNTIME_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_BINARY_DIR}/engines"
        )
    endforeach()
endfunction()
