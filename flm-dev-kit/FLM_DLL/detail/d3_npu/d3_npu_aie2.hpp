// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for d3_npu (Decision 3.0 family).

#ifndef __D3_NPU_AIE2_HPP__
#define __D3_NPU_AIE2_HPP__

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace flm::d3_aie2 {

constexpr int kQbRows = 32;
constexpr int kQbCols = 256;
constexpr int kQbGroup = 32;
constexpr int kQbGroups = kQbCols / kQbGroup;  // 8
constexpr size_t kQ4kChunkBytes = 4736;

/// \brief Exact inverse of d3_desc::reorder_cpy (vertical_blocks = 2, streams = 1).
inline size_t block_offset(int rb, int cb, int blocks_per_row, size_t chunk_bytes, int vblocks = 2, int streams = 1) {
    const int rps = vblocks / streams;
    const size_t idx =
        static_cast<size_t>(rb / vblocks) * static_cast<size_t>(vblocks) * static_cast<size_t>(blocks_per_row) +
        static_cast<size_t>((rb % vblocks) / rps) * static_cast<size_t>(rps) * static_cast<size_t>(blocks_per_row) +
        static_cast<size_t>(cb) * static_cast<size_t>(rps) +
        static_cast<size_t>(rb % rps);
    return idx * chunk_bytes;
}

/// \brief Pure-scalar Q4_K submatrix dequantizer matching d3_cpu::BODY_LAYOUT (`vblocks=2, streams=1`).
inline void dequant_q4k_submatrix_bf16(const uint8_t* w,
                                       int K,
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
    const int rb_begin = n0 / kQbRows;
    const int rb_end = (n0 + n_valid + kQbRows - 1) / kQbRows;
    const int cb_begin = k0 / kQbCols;
    const int cb_end = (k0 + k_valid + kQbCols - 1) / kQbCols;

    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQbRows);
        const int r_hi = std::min(kQbRows, n0 + n_valid - rb * kQbRows);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = w + block_offset(rb, cb, blocks_per_row, kQ4kChunkBytes, 2, 1);
            const int c_lo = std::max(0, k0 - cb * kQbCols);
            const int c_hi = std::min(kQbCols, k0 + k_valid - cb * kQbCols);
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
        }
    }
}

/// \brief Unpack a [n_valid, k_valid] BF16 submatrix from D3VisionEncoder's blocked
///        weight buffer `[N_pad/tile_n][K_pad/tile_k][tile_n][tile_k]` into row-major BF16.
inline void unpack_vision_blocked_bf16_tile(const uint16_t* blocked_w,
                                            int K_pad,
                                            int tile_k,
                                            int tile_n,
                                            uint16_t* dst,
                                            int dst_stride,
                                            int n0,
                                            int k0,
                                            int n_valid,
                                            int k_valid) {
    if (!blocked_w || !dst || K_pad <= 0 || tile_k <= 0 || tile_n <= 0 || n_valid <= 0 || k_valid <= 0) {
        return;
    }
    const int k_blocks = K_pad / tile_k;
    const size_t tile_elems = static_cast<size_t>(tile_n) * static_cast<size_t>(tile_k);
    const int nb_begin = n0 / tile_n;
    const int nb_end = (n0 + n_valid + tile_n - 1) / tile_n;
    const int kb_begin = k0 / tile_k;
    const int kb_end = (k0 + k_valid + tile_k - 1) / tile_k;
    for (int nb = nb_begin; nb < nb_end; ++nb) {
        const int r_lo = std::max(0, n0 - nb * tile_n);
        const int r_hi = std::min(tile_n, n0 + n_valid - nb * tile_n);
        for (int kb = kb_begin; kb < kb_end; ++kb) {
            const int c_lo = std::max(0, k0 - kb * tile_k);
            const int c_hi = std::min(tile_k, k0 + k_valid - kb * tile_k);
            const size_t copy_elems = static_cast<size_t>(c_hi - c_lo);
            const uint16_t* tile =
                blocked_w + (static_cast<size_t>(nb) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)) * tile_elems;
            for (int r = r_lo; r < r_hi; ++r) {
                uint16_t* dst_row = dst + static_cast<size_t>(nb * tile_n + r - n0) * dst_stride + (kb * tile_k + c_lo - k0);
                const uint16_t* src_row = tile + static_cast<size_t>(r) * tile_k + c_lo;
                std::memcpy(dst_row, src_row, copy_elems * sizeof(uint16_t));
            }
        }
    }
}

#ifndef FLM_D3_AIE2_HELPERS_ONLY

}  // namespace flm::d3_aie2

class npu_xclbin_manager;

namespace flm::d3_aie2 {

/// \brief Opaque PIMPL bridge owning the shared 16-core AIE2 BF16 GEMM engine for d3_npu
///        (shared across both the Qwen3.5 text encoder and D3VisionEncoder).
class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    /// \brief Tiled 16-core AIE2 BF16 GEMM over Q4_K (`vblocks=2, streams=1`) weights.
    /// Returns false when M is below the AIE2 dispatch threshold or the engine is unavailable,
    /// allowing the caller to fall back cleanly to d3_cpu::dequant_mm.
    bool gemm_q4k(void* dst_bf16,
                  int ldy,
                  const uint8_t* w_q4k,
                  const void* x_bf16,
                  int ldx,
                  int M,
                  int K,
                  int N);

    /// \brief Blocked-BF16 vision projection `Y = act(X @ W^T + bias)` for D3VisionEncoder.
    /// `bias_and_w_bf16` holds `N_pad` bias BF16s followed by blocked `[N_pad/tile_n][K_pad/tile_k][tile_n][tile_k]` weights.
    void vision_mm(void* dst_bf16,
                   int ldy,
                   const void* x_bf16,
                   int ldx,
                   const void* bias_and_w_bf16,
                   int M,
                   int K_pad,
                   int N_pad,
                   int tile_k,
                   int tile_n,
                   bool apply_gelu_tanh);

    /// \brief Bidirectional per-image vision multi-head attention in FP32.
    /// `qkv_bf16` has row stride `qkv_stride` (`3 * H_pad`) with Q at `0`, K at `H_real`, V at `2 * H_real`.
    void vision_mha(void* out_bf16,
                    int out_stride,
                    const void* qkv_bf16,
                    int qkv_stride,
                    const std::vector<std::vector<int>>& grid_thw,
                    int num_heads,
                    int head_dim);

    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // FLM_D3_AIE2_HELPERS_ONLY

}  // namespace flm::d3_aie2

#endif  // __D3_NPU_AIE2_HPP__
