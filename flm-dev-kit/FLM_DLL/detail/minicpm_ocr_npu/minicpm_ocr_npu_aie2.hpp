// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for minicpm_ocr_npu (MiniCPM-OCR-1.0).

#ifndef __MINICPM_OCR_NPU_AIE2_HPP__
#define __MINICPM_OCR_NPU_AIE2_HPP__

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

namespace flm::minicpm_ocr_aie2 {

constexpr int kQbRows = 32;
constexpr int kQbCols = 256;
constexpr int kQbGroup = 32;
constexpr int kQbGroups = kQbCols / kQbGroup;  // 8
constexpr size_t kQ4kChunkBytes = 4736;
constexpr size_t kQ80ChunkBytes = 8704;

/// \brief Exact inverse of minicpm_ocr_desc::reorder_cpy and reorder_cpy_lm_head.
inline size_t block_offset(int rb, int cb, int blocks_per_row, size_t chunk_bytes, int vblocks, int streams) {
    const int rps = vblocks / streams;
    const size_t idx =
        static_cast<size_t>(rb / vblocks) * static_cast<size_t>(vblocks) * static_cast<size_t>(blocks_per_row) +
        static_cast<size_t>((rb % vblocks) / rps) * static_cast<size_t>(rps) * static_cast<size_t>(blocks_per_row) +
        static_cast<size_t>(cb) * static_cast<size_t>(rps) +
        static_cast<size_t>(rb % rps);
    return idx * chunk_bytes;
}

/// \brief Scalar dequantizer for a [n_valid, k_valid] submatrix from MiniCPM-OCR's reordered
///        Q4_K (`is_q80=false`, 4736 B/block) or Q8_0 (`is_q80=true`, 8704 B/block) layout
///        into row-major BF16 with stride `dst_stride`.
inline void dequant_layout_submatrix_bf16(const uint8_t* w,
                                          int K,
                                          bool is_q80,
                                          int vblocks,
                                          int streams,
                                          uint16_t* dst,
                                          int dst_stride,
                                          int n0,
                                          int k0,
                                          int n_valid,
                                          int k_valid) {
    auto bf_to_f = [](uint16_t b) -> float {
        return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    };
    auto f_to_bf = [](float f) -> uint16_t {
        uint32_t u = std::bit_cast<uint32_t>(f);
        if ((u & 0x7fffffffU) > 0x7f800000U) {
            return static_cast<uint16_t>((u >> 16) | 0x0040U);
        }
        const uint32_t lsb = (u >> 16) & 1U;
        u += 0x7fffU + lsb;
        return static_cast<uint16_t>(u >> 16);
    };

    const int blocks_per_row = K / kQbCols;
    const size_t chunk_bytes = is_q80 ? kQ80ChunkBytes : kQ4kChunkBytes;
    const int rb_begin = n0 / kQbRows;
    const int rb_end = (n0 + n_valid + kQbRows - 1) / kQbRows;
    const int cb_begin = k0 / kQbCols;
    const int cb_end = (k0 + k_valid + kQbCols - 1) / kQbCols;

    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQbRows);
        const int r_hi = std::min(kQbRows, n0 + n_valid - rb * kQbRows);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = w + block_offset(rb, cb, blocks_per_row, chunk_bytes, vblocks, streams);
            const int c_lo = std::max(0, k0 - cb * kQbCols);
            const int c_hi = std::min(kQbCols, k0 + k_valid - cb * kQbCols);
            if (!is_q80) {
                const uint8_t* s8 = blk;
                const uint8_t* m8 = blk + kQbGroups * kQbRows;
                const uint8_t* qs = blk + 2 * kQbGroups * kQbRows;
                const uint16_t* S = reinterpret_cast<const uint16_t*>(qs + kQbCols * (kQbRows / 2));
                const uint16_t* negM = S + kQbRows;
                for (int r = r_lo; r < r_hi; ++r) {
                    const float sr = bf_to_f(S[r]);
                    const float mr = bf_to_f(negM[r]);
                    uint16_t* dst_row = dst + static_cast<size_t>(rb * kQbRows + r - n0) * dst_stride;
                    const int byte_idx = r >> 1;
                    const int shift = (r & 1) << 2;
                    for (int c = c_lo; c < c_hi; ++c) {
                        const int g = c >> 5;
                        const float sc = sr * static_cast<float>(s8[g * kQbRows + r]);
                        const float mn = mr * static_cast<float>(m8[g * kQbRows + r]);
                        const uint8_t q = (qs[static_cast<size_t>(c) * (kQbRows / 2) + byte_idx] >> shift) & 0x0FU;
                        dst_row[cb * kQbCols + c - k0] = f_to_bf(static_cast<float>(q) * sc + mn);
                    }
                }
            } else {
                const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(blk);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + kQbGroups * kQbRows * sizeof(uint16_t));
                for (int r = r_lo; r < r_hi; ++r) {
                    uint16_t* dst_row = dst + static_cast<size_t>(rb * kQbRows + r - n0) * dst_stride;
                    for (int c = c_lo; c < c_hi; ++c) {
                        const int g = c >> 5;
                        const float sc = bf_to_f(sc_ptr[g * kQbRows + r]);
                        const int8_t q = qs[static_cast<size_t>(c) * kQbRows + r];
                        dst_row[cb * kQbCols + c - k0] = f_to_bf(static_cast<float>(q) * sc);
                    }
                }
            }
        }
    }
}

/// \brief Copy a [n_valid, k_valid] submatrix from row-major BF16 weight `[N, K]` into `dst` (stride `dst_stride`).
inline void copy_vision_row_major_bf16_tile(const uint16_t* w,
                                            int K,
                                            uint16_t* dst,
                                            int dst_stride,
                                            int n0,
                                            int k0,
                                            int n_valid,
                                            int k_valid) {
    for (int r = 0; r < n_valid; ++r) {
        const uint16_t* src_row = w + static_cast<size_t>(n0 + r) * K + k0;
        uint16_t* dst_row = dst + static_cast<size_t>(r) * dst_stride;
        std::memcpy(dst_row, src_row, static_cast<size_t>(k_valid) * sizeof(uint16_t));
    }
}

}  // namespace flm::minicpm_ocr_aie2

#ifndef FLM_MINICPM_OCR_AIE2_HELPERS_ONLY
#include "image/vision_ops.hpp"
#include "npu_utils/npu_utils.hpp"

namespace flm::minicpm_ocr_aie2 {

/// \brief Opaque AIE2 runtime bridge owning the shared 16-core BF16 GEMM engine
///        for both the MiniCPM-OCR vision tower and LLM prefill projections.
/// \note  Kept completely decoupled from minicpm_ocr_prefill.hpp / cpu_functions.hpp
///        so non-inline upstream header helpers stay in a single translation unit.
class Aie2Bridge {
public:
    static std::unique_ptr<Aie2Bridge> try_create(npu_xclbin_manager* npu_instance,
                                                  const std::string& exec_path);
    ~Aie2Bridge();

    std::unique_ptr<mco::vision::op_factory> make_vision_op_factory() const;

    bool dequant_mm(uint16_t* y,
                    int ldy,
                    const uint8_t* w,
                    const uint16_t* x,
                    int ldx,
                    int L,
                    int K,
                    int N,
                    bool is_q80,
                    int vblocks,
                    int streams) const;

    void flush_profile() const;
    void register_engine(const void* engine) const;
    static void unregister_engine(const void* engine);

private:
    struct State;
    std::unique_ptr<State> st_;
};

}  // namespace flm::minicpm_ocr_aie2

#endif

#endif
