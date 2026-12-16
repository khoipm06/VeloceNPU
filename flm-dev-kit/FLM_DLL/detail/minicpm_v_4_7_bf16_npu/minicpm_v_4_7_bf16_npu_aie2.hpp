// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for minicpm_v_4_7_bf16_npu (MiniCPM-V-4.7-1B-BF16).

#ifndef __MINICPM_V_4_7_BF16_NPU_AIE2_HPP__
#define __MINICPM_V_4_7_BF16_NPU_AIE2_HPP__

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

namespace flm::minicpm_v_bf16_aie2 {

constexpr int kBf16BlockRows = 32;
constexpr int kBf16BlockCols = 64;
constexpr size_t kBf16BlockElems = static_cast<size_t>(kBf16BlockRows) * static_cast<size_t>(kBf16BlockCols);  // 2048

/// \brief Copy a [n_valid, k_valid] submatrix from row-major BF16 weight `[N, K]` into `dst` (stride `dst_stride`).
inline void copy_row_major_bf16_tile(const uint16_t* w,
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

/// \brief Exact inverse of minicpm_v_bf16_desc::reorder_cpy_bf16 (vblocks > 1) or
///        row-major BF16 (vblocks == 1), unpacking `[n_valid, k_valid]` into row-major BF16 `dst`.
inline void unpack_bf16_layout_submatrix(const uint8_t* w,
                                         int K,
                                         int vblocks,
                                         uint16_t* dst,
                                         int dst_stride,
                                         int n0,
                                         int k0,
                                         int n_valid,
                                         int k_valid) {
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w);
    if (vblocks <= 1) {
        copy_row_major_bf16_tile(w16, K, dst, dst_stride, n0, k0, n_valid, k_valid);
        return;
    }
    const int col_blocks = K / kBf16BlockCols;
    const int rb_begin = n0 / kBf16BlockRows;
    const int rb_end = (n0 + n_valid + kBf16BlockRows - 1) / kBf16BlockRows;
    const int cb_begin = k0 / kBf16BlockCols;
    const int cb_end = (k0 + k_valid + kBf16BlockCols - 1) / kBf16BlockCols;

    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kBf16BlockRows);
        const int r_hi = std::min(kBf16BlockRows, n0 + n_valid - rb * kBf16BlockRows);
        const size_t band_base =
            (static_cast<size_t>(rb / vblocks) * static_cast<size_t>(col_blocks) * static_cast<size_t>(vblocks) +
             static_cast<size_t>(rb % vblocks)) *
            kBf16BlockElems;
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint16_t* blk = w16 + band_base + static_cast<size_t>(cb) * static_cast<size_t>(vblocks) * kBf16BlockElems;
            const int c_lo = std::max(0, k0 - cb * kBf16BlockCols);
            const int c_hi = std::min(kBf16BlockCols, k0 + k_valid - cb * kBf16BlockCols);
            for (int r = r_lo; r < r_hi; ++r) {
                uint16_t* dst_row = dst + static_cast<size_t>(rb * kBf16BlockRows + r - n0) * dst_stride;
                for (int c = c_lo; c < c_hi; ++c) {
                    dst_row[cb * kBf16BlockCols + c - k0] = blk[static_cast<size_t>(c) * kBf16BlockRows + r];
                }
            }
        }
    }
}

}  // namespace flm::minicpm_v_bf16_aie2

#ifndef FLM_MINICPM_V_BF16_AIE2_HELPERS_ONLY
#include "image/vision_ops.hpp"
#include "npu_utils/npu_utils.hpp"

namespace flm::minicpm_v_bf16_aie2 {

/// \brief Opaque AIE2 runtime bridge owning the shared 16-core BF16 GEMM engine
///        for both the MiniCPM-V-4.7-BF16 vision tower and LLM prefill projections.
class Aie2Bridge {
public:
    static std::unique_ptr<Aie2Bridge> try_create(npu_xclbin_manager* npu_instance,
                                                  const std::string& exec_path);
    ~Aie2Bridge();

    std::unique_ptr<mcv_bf16::vision::op_factory> make_vision_op_factory() const;

    bool bf16_mm(uint16_t* y,
                 int ldy,
                 const uint8_t* w,
                 const uint16_t* x,
                 int ldx,
                 int L,
                 int K,
                 int N,
                 int vblocks) const;

    void flush_profile() const;
    void register_engine(const void* engine) const;
    static void unregister_engine(const void* engine);

private:
    struct State;
    std::unique_ptr<State> st_;
};

}  // namespace flm::minicpm_v_bf16_aie2

#endif

#endif
