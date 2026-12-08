/// \file aie2_profile_traits.hpp
/// \brief Compile-time profile-flush hook metadata for AIE2-accelerated engines.
/// \note Keeps engine-specific flush symbol mappings out of builtin_backends.cpp
///       so FlmBackend<Engine> resolves optional telemetry hooks automatically.
#pragma once

class gemma_text_npu;
class lfm2_npu;
class lfm3_npu;
class llama_npu;
class phi4_npu;
class qwen2_npu;
class qwen3_npu;

namespace flm::backend {

template <class Engine>
struct EngineProfileTraits {
    static constexpr const char* flush_symbol = nullptr;
    static constexpr const char* windows_module = nullptr;
};

template <>
struct EngineProfileTraits<llama_npu> {
    static constexpr const char* flush_symbol = "llama_npu_flush_profile";
    static constexpr const char* windows_module = "llama_npu.dll";
};

template <>
struct EngineProfileTraits<qwen2_npu> {
    static constexpr const char* flush_symbol = "qwen2_npu_flush_profile";
    static constexpr const char* windows_module = "qwen2_npu.dll";
};

template <>
struct EngineProfileTraits<qwen3_npu> {
    static constexpr const char* flush_symbol = "qwen3_npu_flush_profile";
    static constexpr const char* windows_module = "qwen3_npu.dll";
};

template <>
struct EngineProfileTraits<gemma_text_npu> {
    static constexpr const char* flush_symbol = "gemma_text_npu_flush_profile";
    static constexpr const char* windows_module = "gemma_text_npu.dll";
};

template <>
struct EngineProfileTraits<lfm2_npu> {
    static constexpr const char* flush_symbol = "lfm2_npu_flush_profile";
    static constexpr const char* windows_module = "lfm2_npu.dll";
};

template <>
struct EngineProfileTraits<lfm3_npu> {
    static constexpr const char* flush_symbol = "lfm3_npu_flush_profile";
    static constexpr const char* windows_module = "lfm3_npu.dll";
};

template <>
struct EngineProfileTraits<phi4_npu> {
    static constexpr const char* flush_symbol = "phi4_npu_flush_profile";
    static constexpr const char* windows_module = "phi4_npu.dll";
};

}  // namespace flm::backend
