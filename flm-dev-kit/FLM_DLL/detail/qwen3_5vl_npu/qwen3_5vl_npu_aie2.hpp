// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for qwen3_5vl_npu (Qwen3.5-0.8B/2B/4B/9B VL).

#ifndef __QWEN3_5VL_NPU_AIE2_HPP__
#define __QWEN3_5VL_NPU_AIE2_HPP__

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace flm::qwen3_5vl_aie2 {

constexpr int kQbRows = 32;
constexpr int kQbCols = 256;
constexpr int kQbGroup = 32;
constexpr int kQbGroups = kQbCols / kQbGroup;  // 8
constexpr size_t kQ4kChunkBytes = 4736;
constexpr size_t kQ80ChunkBytes = 8704;

/// \brief Exact inverse of qwen3_5vl_desc::reorder_cpy and reorder_cpy_lm_head.
inline size_t block_offset(int rb, int cb, int blocks_per_row, size_t chunk_bytes, int vblocks, int streams) {
    const int rps = vblocks / streams;
    const size_t idx =
        static_cast<size_t>(rb / vblocks) * static_cast<size_t>(vblocks) * static_cast<size_t>(blocks_per_row) +
        static_cast<size_t>((rb % vblocks) / rps) * static_cast<size_t>(rps) * static_cast<size_t>(blocks_per_row) +
        static_cast<size_t>(cb) * static_cast<size_t>(rps) +
        static_cast<size_t>(rb % rps);
    return idx * chunk_bytes;
}

/// \brief Scalar dequantizer for a [n_valid, k_valid] submatrix from Qwen3.5's reordered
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

/// \brief Unpack a [n_valid, k_valid] submatrix from Qwen3.5 ViT's (tile_n, tile_k) blocked
///        BF16 weight tensor `[N_pad / tile_n, K_pad / tile_k, tile_n, tile_k]` into row-major BF16.
inline void unpack_vision_blocked_bf16_tile(const uint16_t* w_blocked,
                                            int K_pad,
                                            int tile_n,
                                            int tile_k,
                                            uint16_t* dst,
                                            int dst_stride,
                                            int n0,
                                            int k0,
                                            int n_valid,
                                            int k_valid) {
    const int k_blocks = K_pad / tile_k;
    for (int r = 0; r < n_valid; ++r) {
        const int row = n0 + r;
        const int rb = row / tile_n;
        const int rr = row % tile_n;
        uint16_t* dst_row = dst + static_cast<size_t>(r) * dst_stride;
        int c_done = 0;
        while (c_done < k_valid) {
            const int col = k0 + c_done;
            const int cb = col / tile_k;
            const int cc = col % tile_k;
            const int run = std::min(k_valid - c_done, tile_k - cc);
            const size_t src_off =
                ((static_cast<size_t>(rb) * static_cast<size_t>(k_blocks) + static_cast<size_t>(cb)) *
                     static_cast<size_t>(tile_n) +
                 static_cast<size_t>(rr)) *
                    static_cast<size_t>(tile_k) +
                static_cast<size_t>(cc);
            std::memcpy(dst_row + c_done, w_blocked + src_off, static_cast<size_t>(run) * sizeof(uint16_t));
            c_done += run;
        }
    }
}

}  // namespace flm::qwen3_5vl_aie2

#ifndef FLM_QWEN3_5VL_AIE2_HELPERS_ONLY
#include "npu_utils/npu_utils.hpp"

namespace flm::qwen3_5vl_aie2 {

struct LayerConfig {
    int num_hidden_layers = 0;
    int full_attention_interval = 4;
    int D = 0;
    int DH = 0;
    int DQ = 0;
    int DK = 0;
    int DV = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int Linear_DQ = 0;
    int Linear_DK = 0;
    int Linear_DV = 0;
    int Linear_DQKV = 0;
    int linear_num_qk_heads = 0;
    int linear_num_v_heads = 0;
    int linear_qk_head_dim = 0;
    int linear_v_head_dim = 0;
    int conv_kernel_size = 0;
    int RoPE_DIM = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int upgate_slab = 512;
    size_t s_offset_bf16 = 0;
    size_t upgate_offset = 0;
    size_t down_offset = 0;
    size_t attn_q_offset = 0;
    size_t attn_k_offset = 0;
    size_t attn_v_offset = 0;
    size_t attn_g_offset = 0;
    size_t attn_o_offset = 0;
    size_t linear_qkv_offset = 0;
    size_t linear_g_offset = 0;
    size_t linear_o_offset = 0;
    size_t linear_ssm_norm_offset = 0;
    size_t linear_A_offset = 0;
    size_t linear_dt_offset = 0;
    const float* inv_freq = nullptr;
};

struct LayerBuffers {
    const uint8_t* proj_weights = nullptr;
    const uint16_t* rms_weights = nullptr;
    const uint16_t* rope_or_ssm_weights = nullptr;
    uint16_t* kv_cache = nullptr;
    size_t kv_cache_elems = 0;
    const uint16_t* alpha_proj_cpu = nullptr;
    const uint16_t* beta_proj_cpu = nullptr;
};

/// \brief Opaque AIE2 runtime bridge owning the shared 16-core BF16 GEMM engine
///        for both the Qwen3.5 vision encoder and hybrid GDN + full-attention LLM layers.
/// \note  Kept completely decoupled from qwen3_5vl_prefill.hpp / cpu_functions.hpp
///        so non-inline upstream header helpers stay in a single translation unit.
class Aie2Bridge {
public:
    static std::unique_ptr<Aie2Bridge> try_create(npu_xclbin_manager* npu_instance,
                                                  const std::string& exec_path);
    ~Aie2Bridge();

    /// \brief Repack layer `layer_idx`'s Q4_K (`vblocks=2, streams=1`) projections into a single
    ///        persistent `Q4MvWeightBo` (`5120 B` Q4_1 `vblocks=2`) for 4-col 14-core NPU1 decode
    ///        and 16-core GemmEngine prefill. Returns true when all projections in the layer were
    ///        packed cleanly so the caller can release the original `proj_weights[layer_idx]`.
    bool prepare_layer_q4mv(int layer_idx, bool is_attn, const LayerConfig& cfg, const uint8_t* proj_weights);

    void forward_layers(const LayerConfig& cfg,
                        const std::vector<LayerBuffers>& layers,
                        uint16_t* residual,
                        int L,
                        int L_begin,
                        const int* input_idx,
                        const std::function<void(int, const uint16_t*)>& layer_tap = {}) const;

    void run_lm_head(uint16_t* logits_out,
                     const uint8_t* lm_head_w,
                     const uint16_t* hidden,
                     const uint16_t* final_rms_w,
                     int D,
                     int vocab_size) const;

    void run_lm_head_batch(uint16_t* logits_out,
                           const uint8_t* lm_head_w,
                           const uint16_t* hidden,
                           const uint16_t* final_rms_w,
                           int L,
                           int D,
                           int vocab_size) const;

    void vision_mm(uint16_t* y,
                   const uint16_t* x,
                   const uint16_t* w_with_bias,
                   int M,
                   int K_pad,
                   int N_pad,
                   int N_real,
                   int tile_n,
                   int tile_k,
                   bool do_gelu) const;

    void vision_mha(uint16_t* out,
                    const uint16_t* qkv,
                    const std::vector<int>& cu_seqlens,
                    int num_heads,
                    int head_dim,
                    int H_real,
                    int H_pad) const;

    void flush_profile() const;
    void register_engine(const void* engine) const;
    static void unregister_engine(const void* engine);

private:
    struct State;
    std::unique_ptr<State> st_;
};

}  // namespace flm::qwen3_5vl_aie2

#endif

#endif
