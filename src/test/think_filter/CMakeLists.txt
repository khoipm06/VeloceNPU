# Streaming CLI reasoning filter tests: CPU only, no NPU or XRT runtime required.
cmake_minimum_required(VERSION 3.22)
project(think_filter_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(FLM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../..")

add_executable(test_think_filter
    test_think_filter.cpp
    "${FLM_SOURCE_DIR}/common/chat/chat_format.cpp")
target_include_directories(test_think_filter PRIVATE
    "${FLM_SOURCE_DIR}/include")

enable_testing()
add_test(NAME test_think_filter COMMAND test_think_filter)
