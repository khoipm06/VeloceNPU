// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM accelerator for parakeet_tdt_npu encoder.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

    /// \brief Unpack a [n_valid, k_valid] submatrix from Parakeet's 16-row-strip packed BF16
    ///        layout `[Np/16][K][16]` into row-major BF16 with row stride `dst_stride`.
    static inline void unpack_packed_bf16_tile(const parakeet_tdt_cpu::packed_bf16& B,
                                               uint16_t* dst, int dst_stride,
                                               int n0, int k0, int n_valid, int k_valid) {
        const int K = B.K;
        const uint16_t* src = B.d.data();
        int r = 0;
        while (r < n_valid) {
            const int n = n0 + r;
            const int strip = n / 16;
            const int lane0 = n % 16;
            const int take = std::min(16 - lane0, n_valid - r);
            const uint16_t* strip_base = src + static_cast<size_t>(strip) * K * 16 + static_cast<size_t>(k0) * 16;
            for (int dr = 0; dr < take; ++dr) {
                uint16_t* out_row = dst + static_cast<size_t>(r + dr) * dst_stride;
                const uint16_t* col_ptr = strip_base + (lane0 + dr);
                for (int k = 0; k < k_valid; ++k) {
                    out_row[k] = col_ptr[static_cast<size_t>(k) * 16];
                }
            }
            r += take;
        }
    }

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
