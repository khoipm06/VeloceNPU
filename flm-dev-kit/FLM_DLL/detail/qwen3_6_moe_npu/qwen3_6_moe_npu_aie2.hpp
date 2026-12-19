// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4_K/Q8_0 hybrid adapter for qwen3_6_moe_npu.

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifndef FLM_QWEN3_6_MOE_AIE2_HELPERS_ONLY
#include "buffer.hpp"
#include "typedef.hpp"
class npu_xclbin_manager;
class Q4NX;
struct qwen3_6_moe_desc;
#endif

namespace flm::qwen3_6_moe_aie2 {

constexpr int    kQ4kRows       = 32;
constexpr int    kQ4kCols       = 256;
constexpr int    kQ4kGroups     = 8;
constexpr size_t kQ4kBlockBytes = 4736;
constexpr size_t kQ80BlockBytes = 8704;

inline float bf16_to_f32_scalar(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

/// \brief Byte offset of Q4_K block (rb, cb) inside qwen3_6_reorder_cpy(vblocks = 2 or 4).
inline size_t q4k_block_offset(int rb, int cb, int blocks_per_row, int vblocks) {
    const size_t vb  = static_cast<size_t>(vblocks);
    const size_t bpr = static_cast<size_t>(blocks_per_row);
    const size_t idx =
        (static_cast<size_t>(rb / vblocks) * bpr + static_cast<size_t>(cb)) * vb +
        static_cast<size_t>(rb % vblocks);
    return idx * kQ4kBlockBytes;
}

/// \brief Byte offset of Q4_K block (rb, cb) inside shared-expert 512-row interleaved up/gate buffer.
inline size_t q4k_shexp_interleaved_block_offset(int rb,
                                                 int cb,
                                                 int blocks_per_row,
                                                 int slice_rows,
                                                 bool is_gate,
                                                 int vblocks) {
    const int slice_rbs = slice_rows / kQ4kRows;
    const int slice     = rb / slice_rbs;
    const int sub_rb    = rb % slice_rbs;
    const size_t slice_bytes =
        static_cast<size_t>(slice_rbs) * static_cast<size_t>(blocks_per_row) * kQ4kBlockBytes;
    const size_t slice_base = static_cast<size_t>(2 * slice + (is_gate ? 1 : 0)) * slice_bytes;
    return slice_base + q4k_block_offset(sub_rb, cb, blocks_per_row, vblocks);
}

/// \brief Pure-scalar Q4_K submatrix dequantizer into row-major BF16 dst[n_valid, dst_stride].
inline void dequant_q4k_submatrix_bf16(const uint8_t* base,
                                       int K,
                                       int N,
                                       int vblocks,
                                       int interleaved_slice_rows,
                                       bool is_gate,
                                       uint16_t* dst,
                                       int dst_stride,
                                       int n0,
                                       int k0,
                                       int n_valid,
                                       int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) {
        return;
    }
    if (!base || K <= 0 || N <= 0 || (K % kQ4kCols) != 0 || (N % kQ4kRows) != 0 ||
        (vblocks != 1 && vblocks != 2 && vblocks != 4)) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    if (n0 < 0 || k0 < 0 || n0 + n_valid > N || k0 + k_valid > K) {
        for (int rn = 0; rn < n_valid; ++rn) {
            std::memset(dst + static_cast<size_t>(rn) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
    }

    const int n_lo = std::max(0, n0);
    const int n_hi = std::min(N, n0 + n_valid);
    const int k_lo = std::max(0, k0);
    const int k_hi = std::min(K, k0 + k_valid);
    if (n_lo >= n_hi || k_lo >= k_hi) {
        return;
    }

    const int bpr      = K / kQ4kCols;
    const int rb_begin = n_lo / kQ4kRows;
    const int rb_end   = (n_hi - 1) / kQ4kRows;
    const int cb_begin = k_lo / kQ4kCols;
    const int cb_end   = (k_hi - 1) / kQ4kCols;

    float sc[kQ4kGroups][kQ4kRows];
    float mn[kQ4kGroups][kQ4kRows];

    for (int rb = rb_begin; rb <= rb_end; ++rb) {
        const int r_base = rb * kQ4kRows;
        const int r_beg  = std::max(n_lo, r_base) - r_base;
        const int r_end  = std::min(n_hi, r_base + kQ4kRows) - r_base;

        for (int cb = cb_begin; cb <= cb_end; ++cb) {
            const int c_base = cb * kQ4kCols;
            const int c_beg  = std::max(k_lo, c_base) - c_base;
            const int c_end  = std::min(k_hi, c_base + kQ4kCols) - c_base;

            const size_t off = (interleaved_slice_rows > 0)
                                   ? q4k_shexp_interleaved_block_offset(
                                         rb, cb, bpr, interleaved_slice_rows, is_gate, vblocks)
                                   : q4k_block_offset(rb, cb, bpr, vblocks);
            const uint8_t* blk = base + off;
            const uint8_t* s8  = blk;
            const uint8_t* m8  = blk + 256;
            const uint8_t* qs  = blk + 512;
            uint16_t S[kQ4kRows];
            uint16_t M[kQ4kRows];
            std::memcpy(S, blk + 4608, sizeof(S));
            std::memcpy(M, blk + 4672, sizeof(M));

            const int g_beg = c_beg >> 5;
            const int g_end = (c_end - 1) >> 5;
            for (int g = g_beg; g <= g_end; ++g) {
                for (int r = r_beg; r < r_end; ++r) {
                    sc[g][r] = bf16_to_f32_scalar(S[r]) * static_cast<float>(s8[g * 32 + r]);
                    mn[g][r] = bf16_to_f32_scalar(M[r]) * static_cast<float>(m8[g * 32 + r]);
                }
            }

            for (int c = c_beg; c < c_end; ++c) {
                const int g       = c >> 5;
                const int dk      = (c_base + c) - k0;
                const uint8_t* qc = qs + c * 16;
                for (int r = r_beg; r < r_end; ++r) {
                    const uint8_t byte = qc[r >> 1];
                    const uint8_t nib  = (r & 1) ? static_cast<uint8_t>(byte >> 4)
                                                 : static_cast<uint8_t>(byte & 0x0F);
                    const int dn = (r_base + r) - n0;
                    dst[static_cast<size_t>(dn) * dst_stride + dk] =
                        f32_to_bf16_rne(sc[g][r] * static_cast<float>(nib) + mn[g][r]);
                }
            }
        }
    }
}

/// \brief Byte offset of Q8_0 block (rb, cb) in qwen3_6_reorder_cpy_lm_head(vertical_blocks=4).
inline size_t q80_lm_head_block_offset(int rb, int cb, int blocks_per_row) {
    const size_t grp  = static_cast<size_t>(rb / 4);
    const size_t half = static_cast<size_t>((rb % 4) / 2);
    const size_t i    = static_cast<size_t>(rb % 2);
    const size_t bpr  = static_cast<size_t>(blocks_per_row);
    return (grp * 4 * bpr + half * 2 * bpr + static_cast<size_t>(cb) * 2 + i) * kQ80BlockBytes;
}

/// \brief Pure-scalar unpacker from Qwen3.6 ViT's (tile_n, tile_k) blocked BF16 weight
///        `[N_pad / tile_n, K_pad / tile_k, tile_n, tile_k]` into row-major BF16.
inline void unpack_vision_blocked_bf16_tile(const uint16_t* w_blocked,
                                            int N_pad,
                                            int K_pad,
                                            int tile_n,
                                            int tile_k,
                                            uint16_t* dst,
                                            int dst_stride,
                                            int n0,
                                            int k0,
                                            int n_valid,
                                            int k_valid) {
    if (!dst || n_valid <= 0 || k_valid <= 0 || dst_stride < k_valid) return;
    if (!w_blocked || N_pad <= 0 || K_pad <= 0 || tile_n <= 0 || tile_k <= 0) {
        for (int r = 0; r < n_valid; ++r) {
            std::memset(dst + static_cast<size_t>(r) * dst_stride, 0,
                        static_cast<size_t>(k_valid) * sizeof(uint16_t));
        }
        return;
    }
    const int k_blocks = K_pad / tile_k;
    for (int r = 0; r < n_valid; ++r) {
        uint16_t* out_row = dst + static_cast<size_t>(r) * dst_stride;
        const int row     = n0 + r;
        if (row < 0 || row >= N_pad) {
            std::memset(out_row, 0, static_cast<size_t>(k_valid) * sizeof(uint16_t));
            continue;
        }
        const int rb = row / tile_n;
        const int rr = row % tile_n;
        int c = 0;
        while (c < k_valid) {
            const int col = k0 + c;
            if (col < 0 || col >= K_pad) {
                out_row[c++] = 0;
                continue;
            }
            const int cb   = col / tile_k;
            const int cc   = col % tile_k;
            const int take = std::min(k_valid - c, std::min(tile_k - cc, K_pad - col));
            const uint16_t* src =
                w_blocked + (static_cast<size_t>(rb) * k_blocks + cb) * tile_n * tile_k +
                static_cast<size_t>(rr) * tile_k + cc;
            std::memcpy(out_row + c, src, static_cast<size_t>(take) * sizeof(uint16_t));
            c += take;
        }
    }
}

#ifndef FLM_QWEN3_6_MOE_AIE2_HELPERS_ONLY

class Aie2Bridge {
public:
    Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n);
    ~Aie2Bridge();

    Aie2Bridge(const Aie2Bridge&) = delete;
    Aie2Bridge& operator=(const Aie2Bridge&) = delete;

    bool ready() const;

    void load_linear_weights_host(qwen3_6_moe_desc& desc,
                                  int layer_idx,
                                  Q4NX& q4nx,
                                  buffer<u8>& proj_weights,
                                  buffer<bf16>& rms_weights,
                                  buffer<bf16>& ssm_weights);

    void load_attn_weights_host(qwen3_6_moe_desc& desc,
                                int layer_idx,
                                Q4NX& q4nx,
                                buffer<u8>& proj_weights,
                                buffer<bf16>& rms_weights,
                                buffer<bf16>& rope_weights);

    void forward_layer(qwen3_6_moe_desc& desc,
                       int layer_idx,
                       buffer<bf16>& residual,
                       int L,
                       const buffer<u8>& proj_weights,
                       const buffer<bf16>& rms_weights,
                       const buffer<bf16>& rope_ssm_weights,
                       buffer<bf16>& kv_cache,
                       std::vector<int>& input_idx,
                       int L_begin);

    void lm_head_q80(bf16* logits_out,
                     const uint8_t* lm_head_w,
                     const bf16* x_last,
                     const bf16* final_norm,
                     int D,
                     int vocab_size,
                     int vocab_padded,
                     float rms_eps);

    void vision_mm(bf16* y,
                   const bf16* x,
                   const bf16* w_with_bias,
                   int M,
                   int K_pad,
                   int N_pad,
                   int N_real,
                   int tile_n,
                   int tile_k,
                   bool do_gelu);

    void vision_mha(bf16* out,
                    const bf16* qkv,
                    const std::vector<int>& cu_seqlens,
                    int num_heads,
                    int head_dim,
                    int H_real,
                    int H_pad);

    void clear_decode_weights();
    void flush_profile();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // FLM_QWEN3_6_MOE_AIE2_HELPERS_ONLY

}  // namespace flm::qwen3_6_moe_aie2

#ifndef FLM_QWEN3_6_MOE_AIE2_HELPERS_ONLY
extern "C" void qwen3_6_moe_npu_flush_profile();
#endif
