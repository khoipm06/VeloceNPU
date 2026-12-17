/// \file aie2_profile_traits.hpp
/// \brief Compile-time profile-flush hook metadata and RAII guard for AIE2-accelerated engines.
/// \note Keeps engine-specific flush symbol mappings out of builtin_backends.cpp
///       and modeling_whisper.cpp so FlmBackend<Engine> and standalone engines
///       resolve optional telemetry hooks automatically.
#pragma once

#include "AutoModel/model_backend.hpp"

class d1o_npu;
class d3_npu;
class gemma4_12b_npu;
class gemma4e_dflash;
class gemma4e_dflash_flash;
class gemma4e_flash;
class gemma4e_npu;
class gemma_npu;
class gemma_text_npu;
class gpt_oss_npu;
class hunyuan_npu;
class hy_mem_npu;
class inkling2_npu;
class lfm2_npu;
class lfm3_npu;
class llama_npu;
class minicpm5_moe_npu;
class minicpm_ocr_npu;
class minicpm_v_4_7_npu;
class minicpm_v_4_7_bf16_npu;
class minicpm_v_4_7_q80_npu;
class minicpm_v_4_7_moe_npu;
class nanbeige_npu;
class phi4_npu;
class qwen2_npu;
class qwen2vl_npu;
class qwen3_asr_npu;
class qwen3_npu;
class qwen3_rerank_npu;
class qwen3vl_flash;
class qwen3vl_npu;
class qwen3_5vl_npu;
class qwen3_6_moe_npu;
class qwen3_8mtp_npu;
class qwen4_moe_npu;
class whisper_npu;

namespace flm::backend {

template <class Engine>
struct EngineProfileTraits {
    static constexpr const char* flush_symbol = nullptr;
    static constexpr const char* windows_module = nullptr;
};

template <>
struct EngineProfileTraits<d1o_npu> {
    static constexpr const char* flush_symbol = "d1o_npu_flush_profile";
    static constexpr const char* windows_module = "d1o_npu.dll";
};

template <>
struct EngineProfileTraits<d3_npu> {
    static constexpr const char* flush_symbol = "d3_npu_flush_profile";
    static constexpr const char* windows_module = "d3_npu.dll";
};

template <>
struct EngineProfileTraits<llama_npu> {
    static constexpr const char* flush_symbol = "llama_npu_flush_profile";
    static constexpr const char* windows_module = "llama_npu.dll";
};

template <>
struct EngineProfileTraits<minicpm_ocr_npu> {
    static constexpr const char* flush_symbol = "minicpm_ocr_npu_flush_profile";
    static constexpr const char* windows_module = "minicpm_ocr_npu.dll";
};

template <>
struct EngineProfileTraits<minicpm_v_4_7_npu> {
    static constexpr const char* flush_symbol = "minicpm_v_4_7_npu_flush_profile";
    static constexpr const char* windows_module = "minicpm_v_4_7_npu.dll";
};

template <>
struct EngineProfileTraits<minicpm_v_4_7_bf16_npu> {
    static constexpr const char* flush_symbol = "minicpm_v_4_7_bf16_npu_flush_profile";
    static constexpr const char* windows_module = "minicpm_v_4_7_bf16_npu.dll";
};

template <>
struct EngineProfileTraits<minicpm_v_4_7_q80_npu> {
    static constexpr const char* flush_symbol = "minicpm_v_4_7_q80_npu_flush_profile";
    static constexpr const char* windows_module = "minicpm_v_4_7_q80_npu.dll";
};

template <>
struct EngineProfileTraits<minicpm_v_4_7_moe_npu> {
    static constexpr const char* flush_symbol = "minicpm_v_4_7_moe_npu_flush_profile";
    static constexpr const char* windows_module = "minicpm_v_4_7_moe_npu.dll";
};

template <>
struct EngineProfileTraits<nanbeige_npu> {
    static constexpr const char* flush_symbol = "nanbeige_npu_flush_profile";
    static constexpr const char* windows_module = "nanbeige_npu.dll";
};

template <>
struct EngineProfileTraits<qwen2_npu> {
    static constexpr const char* flush_symbol = "qwen2_npu_flush_profile";
    static constexpr const char* windows_module = "qwen2_npu.dll";
};

template <>
struct EngineProfileTraits<qwen2vl_npu> {
    static constexpr const char* flush_symbol = "qwen2vl_npu_flush_profile";
    static constexpr const char* windows_module = "qwen2vl_npu.dll";
};

template <>
struct EngineProfileTraits<qwen3_npu> {
    static constexpr const char* flush_symbol = "qwen3_npu_flush_profile";
    static constexpr const char* windows_module = "qwen3_npu.dll";
};

template <>
struct EngineProfileTraits<qwen3_asr_npu> {
    static constexpr const char* flush_symbol = "qwen3_asr_npu_flush_profile";
    static constexpr const char* windows_module = "qwen3_asr_npu.dll";
};

template <>
struct EngineProfileTraits<qwen3_rerank_npu> {
    static constexpr const char* flush_symbol = "qwen3_rerank_npu_flush_profile";
    static constexpr const char* windows_module = "qwen3_rerank_npu.dll";
};

template <>
struct EngineProfileTraits<qwen3vl_flash> {
    static constexpr const char* flush_symbol = "qwen3vl_flash_flush_profile";
    static constexpr const char* windows_module = "qwen3vl_flash.dll";
};

template <>
struct EngineProfileTraits<qwen3vl_npu> {
    static constexpr const char* flush_symbol = "qwen3vl_npu_flush_profile";
    static constexpr const char* windows_module = "qwen3vl_npu.dll";
};

template <>
struct EngineProfileTraits<qwen3_5vl_npu> {
    static constexpr const char* flush_symbol = "qwen3_5vl_npu_flush_profile";
    static constexpr const char* windows_module = "qwen3_5vl_npu.dll";
};

template <>
struct EngineProfileTraits<qwen3_6_moe_npu> {
    static constexpr const char* flush_symbol = "qwen3_6_moe_npu_flush_profile";
    static constexpr const char* windows_module = "qwen3_6_moe_npu.dll";
};

template <>
struct EngineProfileTraits<qwen3_8mtp_npu> {
    static constexpr const char* flush_symbol = "qwen3_8mtp_npu_flush_profile";
    static constexpr const char* windows_module = "qwen3_8mtp_npu.dll";
};

template <>
struct EngineProfileTraits<qwen4_moe_npu> {
    static constexpr const char* flush_symbol = "qwen4_moe_npu_flush_profile";
    static constexpr const char* windows_module = "qwen4_moe_npu.dll";
};

template <>
struct EngineProfileTraits<gemma4_12b_npu> {
    static constexpr const char* flush_symbol = "gemma4_12b_npu_flush_profile";
    static constexpr const char* windows_module = "gemma4_12b_npu.dll";
};

template <>
struct EngineProfileTraits<gemma4e_dflash> {
    static constexpr const char* flush_symbol = "gemma4e_dflash_flush_profile";
    static constexpr const char* windows_module = "gemma4e_dflash.dll";
};

template <>
struct EngineProfileTraits<gemma4e_dflash_flash> {
    static constexpr const char* flush_symbol = "gemma4e_dflash_flash_flush_profile";
    static constexpr const char* windows_module = "gemma4e_dflash_flash.dll";
};

template <>
struct EngineProfileTraits<gemma4e_flash> {
    static constexpr const char* flush_symbol = "gemma4e_flash_flush_profile";
    static constexpr const char* windows_module = "gemma4e_flash.dll";
};

template <>
struct EngineProfileTraits<gemma4e_npu> {
    static constexpr const char* flush_symbol = "gemma4e_npu_flush_profile";
    static constexpr const char* windows_module = "gemma4e_npu.dll";
};

template <>
struct EngineProfileTraits<gemma_npu> {
    static constexpr const char* flush_symbol = "gemma_npu_flush_profile";
    static constexpr const char* windows_module = "gemma_npu.dll";
};

template <>
struct EngineProfileTraits<gemma_text_npu> {
    static constexpr const char* flush_symbol = "gemma_text_npu_flush_profile";
    static constexpr const char* windows_module = "gemma_text_npu.dll";
};

template <>
struct EngineProfileTraits<gpt_oss_npu> {
    static constexpr const char* flush_symbol = "gpt_oss_npu_flush_profile";
    static constexpr const char* windows_module = "gpt_oss_npu.dll";
};

template <>
struct EngineProfileTraits<hunyuan_npu> {
    static constexpr const char* flush_symbol = "hunyuan_npu_flush_profile";
    static constexpr const char* windows_module = "hunyuan_npu.dll";
};

template <>
struct EngineProfileTraits<hy_mem_npu> {
    static constexpr const char* flush_symbol = "hy_mem_npu_flush_profile";
    static constexpr const char* windows_module = "hy_mem_npu.dll";
};

template <>
struct EngineProfileTraits<inkling2_npu> {
    static constexpr const char* flush_symbol = "inkling2_npu_flush_profile";
    static constexpr const char* windows_module = "inkling2_npu.dll";
};

template <>
struct EngineProfileTraits<minicpm5_moe_npu> {
    static constexpr const char* flush_symbol = "minicpm5_moe_npu_flush_profile";
    static constexpr const char* windows_module = "minicpm5_moe_npu.dll";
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

template <>
struct EngineProfileTraits<whisper_npu> {
    static constexpr const char* flush_symbol = "whisper_npu_flush_profile";
    static constexpr const char* windows_module = "whisper_npu.dll";
};

/// \brief RAII guard flushing buffered telemetry for any engine via EngineProfileTraits<Engine>.
template <class Engine>
struct ScopedEngineProfileFlush {
    Engine* engine = nullptr;
    ~ScopedEngineProfileFlush() noexcept {
        if (engine) {
            flush_optional_engine_profile(EngineProfileTraits<Engine>::flush_symbol,
                                          engine,
                                          EngineProfileTraits<Engine>::windows_module);
        }
    }
};

}  // namespace flm::backend
