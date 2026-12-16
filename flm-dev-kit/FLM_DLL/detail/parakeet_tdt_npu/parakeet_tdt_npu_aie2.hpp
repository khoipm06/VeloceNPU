// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM accelerator for parakeet_tdt_npu encoder.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "audio/parakeet_tdt_gemm.hpp"

class npu_xclbin_manager;

class parakeet_tdt_aie2_enc {
public:
    parakeet_tdt_aie2_enc();
    ~parakeet_tdt_aie2_enc();
    parakeet_tdt_aie2_enc(const parakeet_tdt_aie2_enc&) = delete;
    parakeet_tdt_aie2_enc& operator=(const parakeet_tdt_aie2_enc&) = delete;

    static bool is_aie2_device(npu_xclbin_manager* npu);
    static std::unique_ptr<parakeet_tdt_aie2_enc> try_create(npu_xclbin_manager* npu,
                                                             const std::string& xclbin_dir,
                                                             std::string& reason_out);

    static bool gemm_hook(void* ctx, const float* A, size_t lda, int M,
                          const parakeet_tdt_cpu::packed_bf16& B, const float* bias,
                          float* C, size_t ldc);

    void begin_transcribe();
    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
