// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM backend for cohere_asr_npu (Cohere Transcribe 2 Nano).
#pragma once

#include <memory>
#include <string>

#include "npu/cohere_asr_gemm.hpp"

class npu_xclbin_manager;

/// \brief Implements cohere_asr_gemm on AIE2 (NPU1) using the reusable 16-core BF16->FP32 GEMM
///        overlay (`xclbins_aie2/`). Claims at most 1 large-first hw_context slot so Cohere ASR
///        co-loads cleanly alongside chat and embedding engines within the 6-context NPU1 budget.
///        Small shapes fall back to exact host AVX-512 BF16 dot products (`_mm512_dpbf16_ps`).
class cohere_asr_gemm_aie2 final : public cohere_asr_gemm {
public:
    cohere_asr_gemm_aie2();
    ~cohere_asr_gemm_aie2() override;
    cohere_asr_gemm_aie2(const cohere_asr_gemm_aie2&) = delete;
    cohere_asr_gemm_aie2& operator=(const cohere_asr_gemm_aie2&) = delete;

    static bool is_aie2_device(npu_xclbin_manager* npu);

    /// \brief Initialize the AIE2 GEMM backend when `npu` is an AIE2 (NPU1) device.
    ///        Returns nullptr and populates `reason_out` if AIE2 prefill is disabled or overlays
    ///        cannot be loaded.
    static std::unique_ptr<cohere_asr_gemm_aie2> try_create(npu_xclbin_manager* npu,
                                                            const std::string& xclbin_hint,
                                                            std::string& reason_out);

    int add_weight(const float* W, int N, int K, const float* bias, bool exact_a, bool exact_w) override;
    void run(int weight, const rows_fn& A, int M, float* C, bool gelu) override;

    void begin_transcribe();
    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
