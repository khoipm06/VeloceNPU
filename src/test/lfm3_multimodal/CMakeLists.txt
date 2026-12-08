cmake_minimum_required(VERSION 3.20)
project(lfm3_multimodal_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)

get_filename_component(FLM_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

add_executable(test_lfm3_multimodal
    test_lfm3_multimodal.cpp
)
target_include_directories(test_lfm3_multimodal PRIVATE
    "${FLM_REPO_ROOT}/src/include"
    "${FLM_REPO_ROOT}/src/server"
    "${FLM_REPO_ROOT}/flm-dev-kit/FLM_DLL/include"
    "${FLM_REPO_ROOT}/flm-dev-kit/FLM_DLL/detail/lfm3_npu"
)
target_compile_definitions(test_lfm3_multimodal PRIVATE
    FLM_Q4NX_HOST_STANDALONE=1
    FLM_REPO_ROOT_STR="${FLM_REPO_ROOT}"
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_lfm3_multimodal PRIVATE OpenMP::OpenMP_CXX)
endif()
if(NOT MSVC)
    target_compile_options(test_lfm3_multimodal PRIVATE -O2 -Wall -Wextra)
endif()

add_executable(lfm3_q4nx_convert
    "${FLM_REPO_ROOT}/src/tools/lfm3_q4nx_convert.cpp"
)
target_include_directories(lfm3_q4nx_convert PRIVATE
    "${FLM_REPO_ROOT}/src/include"
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(lfm3_q4nx_convert PRIVATE OpenMP::OpenMP_CXX)
endif()
if(NOT MSVC)
    target_compile_options(lfm3_q4nx_convert PRIVATE -O3 -Wall -Wextra)
endif()

enable_testing()
add_test(NAME lfm3_multimodal COMMAND test_lfm3_multimodal)
