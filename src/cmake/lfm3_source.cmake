# Builds the LFM3 engine from flm-dev-kit/FLM_DLL/detail/lfm3_npu,
# replacing the prebuilt lib/<backend>/liblfm3_npu.so when FLM_BUILD_LFM3=ON.

set(LFM3_DEVKIT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../flm-dev-kit/FLM_DLL")
set(LFM3_ENGINE_DIR "${LFM3_DEVKIT_ROOT}/detail/lfm3_npu")

file(GLOB LFM3_SOURCES "${LFM3_ENGINE_DIR}/*.cpp")

add_library(lfm3_npu SHARED ${LFM3_SOURCES})

if(MSVC)
    set_target_properties(lfm3_npu PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
        WINDOWS_EXPORT_ALL_SYMBOLS ON
    )
endif()

target_include_directories(lfm3_npu BEFORE PRIVATE
    "${LFM3_DEVKIT_ROOT}/include"
)
if(NOT FLM_USE_HRX)
    if(NOT WIN32 AND XRT_FOUND)
        target_include_directories(lfm3_npu PRIVATE ${XRT_INCLUDE_DIRS})
    else()
        target_include_directories(lfm3_npu PRIVATE ${XRT_INCLUDE_DIR})
    endif()
    if(NOT WIN32)
        find_path(_flm_lfm3_uuid_inc NAMES uuid/uuid.h)
        if(_flm_lfm3_uuid_inc)
            target_include_directories(lfm3_npu PRIVATE "${_flm_lfm3_uuid_inc}")
        endif()
    endif()
endif()

target_compile_features(lfm3_npu PRIVATE cxx_std_20)
target_compile_definitions(lfm3_npu PRIVATE
    VERBOSE=${FLM_ENGINE_VERBOSE}
    DEBUG_LEVEL=${FLM_ENGINE_DEBUG_LEVEL}
)
if(FLM_USE_HRX)
    target_compile_definitions(lfm3_npu PRIVATE FLM_USE_HRX=1)
endif()
if(WIN32)
    target_compile_definitions(lfm3_npu PRIVATE
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
        _CRT_NONSTDC_NO_DEPRECATE
        __WINDOWS__
    )
endif()

if(MSVC)
    target_compile_options(lfm3_npu PRIVATE /arch:AVX512)
else()
    target_compile_options(lfm3_npu PRIVATE
        -O3 -Wall -fmax-errors=1
        -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma
        -ffast-math
    )
    if(FLM_ENGINE_NATIVE_ARCH)
        target_compile_options(lfm3_npu PRIVATE -march=native)
    endif()
endif()

find_package(OpenMP REQUIRED)
target_link_libraries(lfm3_npu PRIVATE OpenMP::OpenMP_CXX)

target_link_directories(lfm3_npu PRIVATE "${FLM_ENGINE_LIB_DIR}")
if(FLM_USE_HRX)
    target_link_libraries(lfm3_npu PRIVATE hrx::hrx)
else()
    if(NOT WIN32 AND XRT_FOUND)
        target_link_directories(lfm3_npu PRIVATE ${XRT_LIBRARY_DIRS})
    else()
        target_link_directories(lfm3_npu PRIVATE ${XRT_LIB_DIR})
    endif()
    if(XRT_BUILT_FROM_SOURCE AND TARGET xrt_coreutil)
        target_link_libraries(lfm3_npu PRIVATE xrt_coreutil)
    elseif(NOT WIN32 AND XRT_FOUND)
        target_link_libraries(lfm3_npu PRIVATE ${XRT_LIBRARIES})
    else()
        target_link_libraries(lfm3_npu PRIVATE xrt_coreutil)
    endif()
    if(WIN32)
        target_link_libraries(lfm3_npu PRIVATE aiebu_static)
    else()
        target_link_libraries(lfm3_npu PRIVATE "${FLM_ENGINE_LIB_DIR}/libaiebu.a")
    endif()
endif()

if(WIN32)
    target_link_libraries(lfm3_npu PRIVATE q4_npu_eXpress gemm dequant mha)
else()
    target_link_options(lfm3_npu PRIVATE -Wl,-Bsymbolic-functions)
    target_link_options(lfm3_npu PRIVATE -Wl,--allow-shlib-undefined)
endif()

set_target_properties(lfm3_npu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/engines"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/engines"
)
foreach(_cfg RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
    set_target_properties(lfm3_npu PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_BINARY_DIR}/engines"
        RUNTIME_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_BINARY_DIR}/engines"
    )
endforeach()
