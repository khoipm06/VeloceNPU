// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4NX hybrid adapter for qwen3_8mtp_npu.

#include "qwen3_8mtp_npu_aie2.hpp"

#include "common/cpu_ref_attention_layer.hpp"
#include "common/cpu_ref_common.hpp"
#include "common/cpu_ref_delta_net_layer.hpp"
#include "common/layer.hpp"
#include "common/layer_stack.hpp"
#include "common/rope.hpp"
#include "common/window.hpp"
#include "image/vision_ops.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "npu_utils/npu_utils.hpp"
#include "prefill/prefill_module.hpp"
#include "qwen3_8mtp_model_def.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

std::mutex g_qwen3_8mtp_aie2_bridge_mtx;
flm::qwen3_8mtp_aie2::Aie2Bridge* g_qwen3_8mtp_aie2_active_bridge = nullptr;

inline flm::qwen3_8mtp_aie2::Q4nxFmt to_aie2_fmt(cpu_ref::q4nx_format fmt) {
    switch (fmt) {
        case cpu_ref::q4nx_format::q4_k: return flm::qwen3_8mtp_aie2::Q4nxFmt::Q4K;
        case cpu_ref::q4nx_format::q4_1: return flm::qwen3_8mtp_aie2::Q4nxFmt::Q41;
        case cpu_ref::q4nx_format::q8_0:
        default:                         return flm::qwen3_8mtp_aie2::Q4nxFmt::Q80;
    }
}

inline flm::qwen3_8mtp_aie2::VisionAct to_aie2_act(qwen38::vision::activation act) {
    switch (act) {
        case qwen38::vision::activation::silu:     return flm::qwen3_8mtp_aie2::VisionAct::Silu;
        case qwen38::vision::activation::gelu:     return flm::qwen3_8mtp_aie2::VisionAct::GeluTanh;
        case qwen38::vision::activation::gelu_erf: return flm::qwen3_8mtp_aie2::VisionAct::GeluErf;
        case qwen38::vision::activation::none:
        default:                                   return flm::qwen3_8mtp_aie2::VisionAct::None;
    }
}

bool qwen3_8mtp_aie2_q4nx_hook(const cpu_ref::q4nx_tensor& W, const float* x, int L, float* out) {
    flm::qwen3_8mtp_aie2::Aie2Bridge* bridge = g_qwen3_8mtp_aie2_active_bridge;
    if (!bridge || !W.blocks || !x || !out || L <= 0) {
        return false;
    }
    bridge->q4nx_mm_f32(W.blocks, to_aie2_fmt(W.fmt), W.nrb, W.ncb, W.block_bytes, x, L, out);
    return true;
}

#if defined(__AVX512F__)
inline __m512 load_bf16_16(const uint16_t* p) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

inline float dot_bf16_vec(const uint16_t* a, const uint16_t* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
#if defined(__AVX512BF16__)
    for (; i + 32 <= n; i += 32) {
        acc = _mm512_dpbf16_ps(acc,
                               (__m512bh)_mm512_loadu_si512(a + i),
                               (__m512bh)_mm512_loadu_si512(b + i));
    }
#endif
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(load_bf16_16(a + i), load_bf16_16(b + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) {
        s += flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(a[i]) * flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(b[i]);
    }
    return s;
}
#else
inline float dot_bf16_vec(const uint16_t* a, const uint16_t* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(a[i]) * flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(b[i]);
    }
    return s;
}
#endif

/// \brief Fast AVX-512 host streaming matmul over Q4_K / Q4_1 / Q8_0 [nrb][ncb][block_bytes] chunks.
void host_q4nx_mm_f32(const uint8_t* blocks,
                      flm::qwen3_8mtp_aie2::Q4nxFmt fmt,
                      int nrb,
                      int ncb,
                      int block_bytes,
                      const float* x,
                      int L,
                      float* out) {
    constexpr int kRowBlock  = 32;
    constexpr int kColBlock  = 256;
    constexpr int kGroups    = 8;
    constexpr int kMaxLBatch = 8;

    const int K = ncb * kColBlock;
    const int N = nrb * kRowBlock;

    for (int l0 = 0; l0 < L; l0 += kMaxLBatch) {
        const int lb = std::min(kMaxLBatch, L - l0);

#if defined(__AVX512F__)
        const __m512i kMaskLo = _mm512_set1_epi32(0x0F);

#pragma omp parallel for schedule(static)
        for (int rb = 0; rb < nrb; ++rb) {
            if (fmt == flm::qwen3_8mtp_aie2::Q4nxFmt::Q80) {
                __m512 acc_lo[kMaxLBatch];
                __m512 acc_hi[kMaxLBatch];
                for (int l = 0; l < lb; ++l) {
                    acc_lo[l] = _mm512_setzero_ps();
                    acc_hi[l] = _mm512_setzero_ps();
                }

                for (int cb = 0; cb < ncb; ++cb) {
                    const uint8_t* b =
                        blocks + (static_cast<size_t>(rb) * static_cast<size_t>(ncb) + static_cast<size_t>(cb)) *
                                     static_cast<size_t>(block_bytes);
                    const auto* d_raw = reinterpret_cast<const uint16_t*>(b);
                    const auto* q8    = reinterpret_cast<const int8_t*>(b + 512);

                    for (int g = 0; g < kGroups; ++g) {
                        const __m512 d_lo = load_bf16_16(d_raw + g * 32);
                        const __m512 d_hi = load_bf16_16(d_raw + g * 32 + 16);
                        const int c_base  = g * 32;
                        for (int ci = 0; ci < 32; ++ci) {
                            const int col = cb * kColBlock + c_base + ci;
                            const int8_t* qc = q8 + (c_base + ci) * 32;
                            const __m512 w_lo =
                                _mm512_mul_ps(d_lo, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc)))));
                            const __m512 w_hi =
                                _mm512_mul_ps(d_hi, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(qc + 16)))));
                            for (int l = 0; l < lb; ++l) {
                                const __m512 xv = _mm512_set1_ps(x[static_cast<size_t>(l0 + l) * K + col]);
                                acc_lo[l] = _mm512_fmadd_ps(w_lo, xv, acc_lo[l]);
                                acc_hi[l] = _mm512_fmadd_ps(w_hi, xv, acc_hi[l]);
                            }
                        }
                    }
                }

                for (int l = 0; l < lb; ++l) {
                    float* dst = out + static_cast<size_t>(l0 + l) * N + rb * kRowBlock;
                    _mm512_storeu_ps(dst, acc_lo[l]);
                    _mm512_storeu_ps(dst + 16, acc_hi[l]);
                }
            } else {
                __m512 acc_e[kMaxLBatch];
                __m512 acc_o[kMaxLBatch];
                for (int l = 0; l < lb; ++l) {
                    acc_e[l] = _mm512_setzero_ps();
                    acc_o[l] = _mm512_setzero_ps();
                }

                for (int cb = 0; cb < ncb; ++cb) {
                    const uint8_t* b =
                        blocks + (static_cast<size_t>(rb) * static_cast<size_t>(ncb) + static_cast<size_t>(cb)) *
                                     static_cast<size_t>(block_bytes);
                    const uint8_t* qs = nullptr;

                    alignas(64) float sc_e_buf[kGroups][16];
                    alignas(64) float sc_o_buf[kGroups][16];
                    alignas(64) float mn_e_buf[kGroups][16];
                    alignas(64) float mn_o_buf[kGroups][16];

                    if (fmt == flm::qwen3_8mtp_aie2::Q4nxFmt::Q4K) {
                        const uint8_t* s8 = b;
                        const uint8_t* m8 = b + 256;
                        const auto* S = reinterpret_cast<const uint16_t*>(b + 512 + 4096);
                        const auto* M = reinterpret_cast<const uint16_t*>(b + 512 + 4096 + 64);
                        qs = b + 512;
                        float Sf[32], Mf[32];
                        for (int r = 0; r < 32; ++r) {
                            Sf[r] = flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(S[r]);
                            Mf[r] = flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(M[r]);
                        }
                        for (int g = 0; g < kGroups; ++g) {
                            for (int rp = 0; rp < 16; ++rp) {
                                const int r0 = 2 * rp;
                                const int r1 = r0 + 1;
                                sc_e_buf[g][rp] = Sf[r0] * static_cast<float>(s8[g * 32 + r0]);
                                sc_o_buf[g][rp] = Sf[r1] * static_cast<float>(s8[g * 32 + r1]);
                                mn_e_buf[g][rp] = Mf[r0] * static_cast<float>(m8[g * 32 + r0]);
                                mn_o_buf[g][rp] = Mf[r1] * static_cast<float>(m8[g * 32 + r1]);
                            }
                        }
                    } else {
                        const auto* d_raw = reinterpret_cast<const uint16_t*>(b);
                        const auto* m_raw = reinterpret_cast<const uint16_t*>(b + 512);
                        qs = b + 1024;
                        for (int g = 0; g < kGroups; ++g) {
                            for (int rp = 0; rp < 16; ++rp) {
                                const int r0 = 2 * rp;
                                const int r1 = r0 + 1;
                                sc_e_buf[g][rp] = flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(d_raw[g * 32 + r0]);
                                sc_o_buf[g][rp] = flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(d_raw[g * 32 + r1]);
                                mn_e_buf[g][rp] = flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(m_raw[g * 32 + r0]);
                                mn_o_buf[g][rp] = flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(m_raw[g * 32 + r1]);
                            }
                        }
                    }

                    for (int g = 0; g < kGroups; ++g) {
                        const __m512 sc_e = _mm512_load_ps(sc_e_buf[g]);
                        const __m512 sc_o = _mm512_load_ps(sc_o_buf[g]);
                        const __m512 mn_e = _mm512_load_ps(mn_e_buf[g]);
                        const __m512 mn_o = _mm512_load_ps(mn_o_buf[g]);
                        const int c_base  = g * 32;
                        for (int ci = 0; ci < 32; ++ci) {
                            const int col = cb * kColBlock + c_base + ci;
                            const uint8_t* qc = qs + (c_base + ci) * 16;
                            const __m512i bytes =
                                _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qc)));
                            const __m512i q_lo = _mm512_and_si512(bytes, kMaskLo);
                            const __m512i q_hi = _mm512_srli_epi32(bytes, 4);
                            const __m512 w_e = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q_lo), sc_e, mn_e);
                            const __m512 w_o = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q_hi), sc_o, mn_o);
                            for (int l = 0; l < lb; ++l) {
                                const __m512 xv = _mm512_set1_ps(x[static_cast<size_t>(l0 + l) * K + col]);
                                acc_e[l] = _mm512_fmadd_ps(w_e, xv, acc_e[l]);
                                acc_o[l] = _mm512_fmadd_ps(w_o, xv, acc_o[l]);
                            }
                        }
                    }
                }

                alignas(64) float ev[16];
                alignas(64) float od[16];
                for (int l = 0; l < lb; ++l) {
                    _mm512_store_ps(ev, acc_e[l]);
                    _mm512_store_ps(od, acc_o[l]);
                    float* dst = out + static_cast<size_t>(l0 + l) * N + rb * kRowBlock;
                    for (int rp = 0; rp < 16; ++rp) {
                        dst[2 * rp]     = ev[rp];
                        dst[2 * rp + 1] = od[rp];
                    }
                }
            }
        }
#else
#pragma omp parallel for schedule(static)
        for (int rb = 0; rb < nrb; ++rb) {
            std::vector<uint16_t> tile_bf16(static_cast<size_t>(kRowBlock) * kColBlock);
            float acc[kMaxLBatch][kRowBlock];
            std::memset(acc, 0, sizeof(acc));
            for (int cb = 0; cb < ncb; ++cb) {
                flm::qwen3_8mtp_aie2::dequant_q4nx_submatrix_bf16(
                    blocks, fmt, nrb, ncb, block_bytes, tile_bf16.data(), kColBlock,
                    rb * kRowBlock, cb * kColBlock, kRowBlock, kColBlock);
                for (int l = 0; l < lb; ++l) {
                    const float* xl = x + static_cast<size_t>(l0 + l) * K + cb * kColBlock;
                    for (int r = 0; r < kRowBlock; ++r) {
                        const uint16_t* wr = tile_bf16.data() + r * kColBlock;
                        float s = acc[l][r];
                        for (int c = 0; c < kColBlock; ++c) {
                            s += flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(wr[c]) * xl[c];
                        }
                        acc[l][r] = s;
                    }
                }
            }
            for (int l = 0; l < lb; ++l) {
                std::memcpy(out + static_cast<size_t>(l0 + l) * N + rb * kRowBlock, acc[l], kRowBlock * sizeof(float));
            }
        }
#endif
    }
}

/// \brief AIE2 full-attention decoder_layer backed by cpu_ref::attention_layer + Aie2Bridge q4nx hook.
class Aie2AttnLayer final : public qwen38::decoder_layer, private qwen38::layer_state_slots {
public:
    Aie2AttnLayer(const cpu_ref::safetensors& w, int layer_idx, int max_len)
        : inner_(w, layer_idx, max_len) {}

    void forward(const float* x, int L, const float* cos, const float* sin, float* y) override {
        inner_.forward(x, L, cos, sin, y);
    }

    void reset() override { inner_.reset(); }
    int tokens_seen() const override { return inner_.cache_len(); }
    bool is_full_attention() const override { return true; }

    void set_max_length(int max_len) override { inner_.set_max_length(max_len); }

    void save_state(qwen38::state_slot slot) override {
        shadow_cursor_[qwen38::slot_index(slot)] = inner_.cache_len();
        _mark_saved(slot);
    }

    void restore_state(qwen38::state_slot slot) override {
        _check_saved(slot, "Aie2AttnLayer");
        inner_.truncate(shadow_cursor_[qwen38::slot_index(slot)]);
    }

    size_t state_bytes() const override { return sizeof(int); }
    size_t blob_bytes() const override { return sizeof(int); }

    void export_blob(void* dst) override {
        const int cur = inner_.cache_len();
        std::memcpy(dst, &cur, sizeof(int));
    }

    void import_blob(const void* src) override {
        int cur = 0;
        std::memcpy(&cur, src, sizeof(int));
        inner_.set_cache_len(cur);
    }

    int kv_row_width() const override { return cpu_ref::q38::DKV; }

    void read_rows(int from, int to, void* k, void* v) override {
        if (from >= to) return;
        constexpr int W = cpu_ref::q38::DKV;
        auto* kb = static_cast<uint16_t*>(k);
        auto* vb = static_cast<uint16_t*>(v);
        const auto& ck = inner_.cache_k();
        const auto& cv = inner_.cache_v();
        for (int r = from; r < to; ++r) {
            const float* src_k = ck.data() + static_cast<size_t>(r) * W;
            const float* src_v = cv.data() + static_cast<size_t>(r) * W;
            uint16_t* dst_k = kb + static_cast<size_t>(r - from) * W;
            uint16_t* dst_v = vb + static_cast<size_t>(r - from) * W;
            for (int d = 0; d < W; ++d) {
                dst_k[d] = flm::qwen3_8mtp_aie2::f32_to_bf16_rne(src_k[d]);
                dst_v[d] = flm::qwen3_8mtp_aie2::f32_to_bf16_rne(src_v[d]);
            }
        }
    }

    void write_rows(int from, int to, const void* k, const void* v) override {
        if (from >= to) return;
        constexpr int W = cpu_ref::q38::DKV;
        const auto* kb = static_cast<const uint16_t*>(k);
        const auto* vb = static_cast<const uint16_t*>(v);
        auto& ck = inner_.cache_k_mut();
        auto& cv = inner_.cache_v_mut();
        if (static_cast<size_t>(to) * W > ck.size()) {
            inner_.set_max_length(to);
        }
        for (int r = from; r < to; ++r) {
            const uint16_t* src_k = kb + static_cast<size_t>(r - from) * W;
            const uint16_t* src_v = vb + static_cast<size_t>(r - from) * W;
            float* dst_k = ck.data() + static_cast<size_t>(r) * W;
            float* dst_v = cv.data() + static_cast<size_t>(r) * W;
            for (int d = 0; d < W; ++d) {
                dst_k[d] = flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(src_k[d]);
                dst_v[d] = flm::qwen3_8mtp_aie2::bf16_to_f32_scalar(src_v[d]);
            }
        }
    }

    void zero_rows(int from, int to) override {
        constexpr int W = cpu_ref::q38::DKV;
        auto& ck = inner_.cache_k_mut();
        auto& cv = inner_.cache_v_mut();
        const int cap = static_cast<int>(ck.size() / W);
        const int lo = std::max(0, from);
        const int hi = std::min(cap, to);
        if (lo >= hi) return;
        std::memset(ck.data() + static_cast<size_t>(lo) * W, 0, static_cast<size_t>(hi - lo) * W * sizeof(float));
        std::memset(cv.data() + static_cast<size_t>(lo) * W, 0, static_cast<size_t>(hi - lo) * W * sizeof(float));
    }

    void commit_prefix(qwen38::state_slot slot, int accept_len) override {
        _check_saved(slot, "Aie2AttnLayer");
        inner_.truncate(shadow_cursor_[qwen38::slot_index(slot)] + accept_len);
    }

    bool can_commit_prefix() const override { return true; }

private:
    cpu_ref::attention_layer inner_;
    std::array<int, qwen38::NUM_STATE_SLOTS> shadow_cursor_{};
};

/// \brief AIE2 gated-delta-net decoder_layer backed by cpu_ref::delta_net_layer + Aie2Bridge q4nx hook.
class Aie2DeltaLayer final : public qwen38::decoder_layer, private qwen38::layer_state_slots {
public:
    Aie2DeltaLayer(const cpu_ref::safetensors& w, const cpu_ref::delta_net_geometry& geo, int layer_idx)
        : inner_(w, geo, layer_idx) {}

    void forward(const float* x, int L, const float* cos, const float* sin, float* y) override {
        (void)cos;
        (void)sin;
        inner_.forward(x, L, y);
    }

    void reset() override { inner_.reset(); }
    int tokens_seen() const override { return inner_.tokens_seen(); }
    bool is_full_attention() const override { return false; }

    void set_max_length(int /*max_len*/) override {}

    void save_state(qwen38::state_slot slot) override {
        auto& dst = shadow_[qwen38::slot_index(slot)];
        dst.resize(inner_.state_bytes());
        inner_.save_state(dst.data());
        _mark_saved(slot);
    }

    void restore_state(qwen38::state_slot slot) override {
        _check_saved(slot, "Aie2DeltaLayer");
        inner_.load_state(shadow_[qwen38::slot_index(slot)].data());
    }

    size_t state_bytes() const override { return inner_.state_bytes(); }
    size_t blob_bytes() const override { return inner_.state_bytes(); }

    void export_blob(void* dst) override { inner_.save_state(dst); }
    void import_blob(const void* src) override { inner_.load_state(src); }

    void commit_prefix(qwen38::state_slot, int) override {
        throw std::runtime_error("Aie2DeltaLayer::commit_prefix not supported (use rollback + replay)");
    }

    bool can_commit_prefix() const override { return false; }

private:
    cpu_ref::delta_net_layer inner_;
    std::array<std::vector<uint8_t>, qwen38::NUM_STATE_SLOTS> shadow_{};
};

/// \brief AIE2 prefill_module sweeping layer_stack layers (all matmuls routed through Aie2Bridge).
class Aie2PrefillModule final : public qwen38::prefill_module {
public:
    Aie2PrefillModule(const qwen3_8mtp_desc* desc, qwen38::layer_stack* stack)
        : desc_(desc), stack_(stack) {}

    void begin_window(int L, const int32_t* pos_thw) override {
        bufs_.ensure(L, static_cast<int>(desc_->D), static_cast<int>(desc_->RoPE_DIM));
        cpu_ref::mrope_table(pos_thw, L, bufs_.cos.data(), bufs_.sin.data(), /*round_to_bf16=*/true);
    }

    float* hidden() override { return bufs_.x.data(); }

    void run(int L) override {
        float* x = bufs_.x.data();
        float* y = bufs_.y.data();
        const bool tapping = taps_ && taps_->enabled();
        if (tapping) {
            taps_->begin(L);
        }
        for (uint32_t i = 0; i < desc_->num_hidden_layers; ++i) {
            qwen38::decoder_layer& layer = (*stack_)[static_cast<int>(i)];
            if (layer.is_full_attention()) {
                layer.forward(x, L, bufs_.cos.data(), bufs_.sin.data(), y);
            } else {
                layer.forward(x, L, nullptr, nullptr, y);
            }
            std::memcpy(x, y, static_cast<size_t>(L) * desc_->D * sizeof(float));
            if (tapping) {
                taps_->capture(static_cast<int>(i), x, L);
            }
        }
    }

    void set_taps(qwen38::tap_buffer* taps) override { taps_ = taps; }

private:
    const qwen3_8mtp_desc* desc_  = nullptr;
    qwen38::layer_stack*   stack_ = nullptr;
    qwen38::window_buffers bufs_;
    qwen38::tap_buffer*    taps_  = nullptr;
};

/// \brief AIE2 vision mm_op sharing Aie2Bridge's 16-core GemmEngine (zero extra xclbins).
class Aie2VisionMmOp final : public qwen38::vision::mm_op {
public:
    explicit Aie2VisionMmOp(flm::qwen3_8mtp_aie2::Aie2Bridge* bridge) : bridge_(bridge) {}

    void bind(const uint16_t* w, const uint16_t* bias, int K, int N, qwen38::vision::activation act) override {
        if (!w) {
            throw std::runtime_error("Aie2VisionMmOp::bind got a null weight");
        }
        w_    = w;
        bias_ = bias;
        K_    = K;
        N_    = N;
        act_  = act;
    }

    void run(const float* x, int M, float* y) override {
        if (!bridge_) {
            throw std::runtime_error("Aie2VisionMmOp::run called with null Aie2Bridge");
        }
        bridge_->vision_mm_f32(w_, bias_, K_, N_, to_aie2_act(act_), x, M, y);
    }

    int K() const override { return K_; }
    int N() const override { return N_; }
    const char* backend() const override { return "aie2"; }

private:
    flm::qwen3_8mtp_aie2::Aie2Bridge* bridge_ = nullptr;
    const uint16_t* w_    = nullptr;
    const uint16_t* bias_ = nullptr;
    int K_ = 0;
    int N_ = 0;
    qwen38::vision::activation act_ = qwen38::vision::activation::none;
};

class Aie2VisionOpFactory final : public qwen38::vision::op_factory {
public:
    explicit Aie2VisionOpFactory(flm::qwen3_8mtp_aie2::Aie2Bridge* bridge) : bridge_(bridge) {}

    std::unique_ptr<qwen38::vision::mm_op> make_mm(const char*) override {
        return std::make_unique<Aie2VisionMmOp>(bridge_);
    }

    std::unique_ptr<qwen38::vision::attn_op> make_attn(const char*) override {
        return std::make_unique<qwen38::vision::cpu_attn_op>();
    }

    const char* name() const override { return "aie2"; }

private:
    flm::qwen3_8mtp_aie2::Aie2Bridge* bridge_ = nullptr;
};

}  // namespace

namespace flm::qwen3_8mtp_aie2 {

struct Aie2Bridge::Impl {
    struct CachedQ4Mv {
        flm::aie2::Q4MvWeightBo bo;
        int K = 0;
        int N = 0;
        bool valid = false;
    };
    static constexpr size_t kMaxCacheBytes = 1536ull * 1024ull * 1024ull;

    // runner MUST precede q4mv_cache so Q4MvWeightBo handles destroy before XRT hw_context.
    flm::q4nx::Aie2LinearRunner runner;
    std::unordered_map<const uint8_t*, CachedQ4Mv> q4mv_cache;
    size_t q4mv_cache_bytes = 0;
    bool ok = false;

    const CachedQ4Mv* get_or_repack_q4k(const uint8_t* w, int K, int N) {
        if (!w || !runner.decode_ready() || !flm::aie2::q4mv_supports_shape(N, K)) {
            return nullptr;
        }
        auto it = q4mv_cache.find(w);
        if (it != q4mv_cache.end()) {
            return (it->second.valid && it->second.K == K && it->second.N == N) ? &it->second : nullptr;
        }
        const uint64_t bytes = flm::aie2::q4mv_weight_bytes(N, K);
        if (bytes == 0 || q4mv_cache_bytes + bytes > kMaxCacheBytes) {
            return nullptr;
        }
        CachedQ4Mv entry;
        entry.bo = runner.alloc_weight_bo(static_cast<size_t>(bytes));
        if (!entry.bo.valid() ||
            !flm::aie2::repack_q4k_4736_to_q4mv_5120(entry.bo.ptr, w, N, K, /*src_vblocks=*/1, /*src_streams=*/1)) {
            return nullptr;
        }
        entry.bo.sync_to_device();
        entry.K = K;
        entry.N = N;
        entry.valid = true;
        q4mv_cache_bytes += static_cast<size_t>(bytes);
        auto [ins, ins_ok] = q4mv_cache.emplace(w, std::move(entry));
        return ins_ok ? &ins->second : nullptr;
    }
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n)
    : impl_(std::make_unique<Impl>()) {
#if !defined(_WIN32) && !defined(FLM_USE_HRX)
    if (npu && npu->get_device()) {
        impl_->ok = impl_->runner.init(npu, exec_path, "qwen3_8mtp_npu", 96, max_k, max_n, nullptr, true);
    }
#else
    (void)npu;
    (void)exec_path;
    (void)max_k;
    (void)max_n;
#endif
    std::lock_guard<std::mutex> lk(g_qwen3_8mtp_aie2_bridge_mtx);
    g_qwen3_8mtp_aie2_active_bridge = this;
    cpu_ref::active_q4nx_mm_hook()  = &qwen3_8mtp_aie2_q4nx_hook;
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lk(g_qwen3_8mtp_aie2_bridge_mtx);
    if (g_qwen3_8mtp_aie2_active_bridge == this) {
        cpu_ref::active_q4nx_mm_hook()  = nullptr;
        g_qwen3_8mtp_aie2_active_bridge = nullptr;
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->ok;
}

void Aie2Bridge::q4nx_mm_f32(const uint8_t* blocks,
                             Q4nxFmt fmt,
                             int nrb,
                             int ncb,
                             int block_bytes,
                             const float* x,
                             int L,
                             float* out) {
    if (!blocks || !x || !out || L <= 0 || nrb <= 0 || ncb <= 0 || block_bytes <= 0) {
        return;
    }
    const int K = ncb * 256;
    const int N = nrb * 32;

    if (impl_ && L == 1 && fmt == Q4nxFmt::Q4K) {
        if (const auto* cached = impl_->get_or_repack_q4k(blocks, K, N)) {
            static thread_local std::vector<uint16_t> x_bf16_l1;
            static thread_local std::vector<uint16_t> y_bf16_l1;
            if (x_bf16_l1.size() < static_cast<size_t>(K)) x_bf16_l1.resize(static_cast<size_t>(K));
            if (y_bf16_l1.size() < static_cast<size_t>(N)) y_bf16_l1.resize(static_cast<size_t>(N));
            for (int k = 0; k < K; ++k) x_bf16_l1[k] = f32_to_bf16_rne(x[k]);
            flm::q4nx::qmat qm{cached->bo.ptr, N, K, /*is_signed=*/false, /*vblocks=*/2, 0, 0};
            impl_->runner.linear_bo(y_bf16_l1.data(), N, qm, cached->bo, 0, x_bf16_l1.data(), K, 1, "qwen3_8mtp_q41");
            for (int n = 0; n < N; ++n) out[n] = bf16_to_f32_scalar(y_bf16_l1[n]);
            return;
        }
    }

    bool ran_npu = false;
    flm::aie2::GemmEngine* eng = impl_ ? impl_->runner.gemm_engine() : nullptr;
    if (eng && eng->ready() && L >= 16) {
        const size_t x_cnt = static_cast<size_t>(L) * K;
        const size_t y_cnt = static_cast<size_t>(L) * N;
        static thread_local std::vector<uint16_t> x_bf16;
        static thread_local std::vector<uint16_t> y_bf16;
        if (x_bf16.size() < x_cnt) x_bf16.resize(x_cnt);
        if (y_bf16.size() < y_cnt) y_bf16.resize(y_cnt);
#if FLM_Q4NX_HAS_AVX512
        const int64_t xnvec = static_cast<int64_t>(x_cnt / 16);
#pragma omp parallel for schedule(static) if (x_cnt >= 16384)
        for (int64_t v = 0; v < xnvec; ++v) {
            const size_t i = static_cast<size_t>(v) * 16;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_bf16.data() + i),
                                flm::q4nx::f2bf_512(_mm512_loadu_ps(x + i)));
        }
        for (size_t i = static_cast<size_t>(xnvec) * 16; i < x_cnt; ++i) {
            x_bf16[i] = f32_to_bf16_rne(x[i]);
        }
#else
#pragma omp parallel for schedule(static) if (x_cnt >= 16384)
        for (size_t i = 0; i < x_cnt; ++i) {
            x_bf16[i] = f32_to_bf16_rne(x[i]);
        }
#endif
        ran_npu = eng->gemm_bf16_tiled(
            L, K, N, x_bf16.data(), K, y_bf16.data(), N,
            flm::aie2::TileBFillerStrided(
                [blocks, fmt, nrb, ncb, block_bytes](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_q4nx_submatrix_bf16(blocks, fmt, nrb, ncb, block_bytes, dst, dst_stride, n0, k0, n_valid, k_valid);
                }));
        if (ran_npu) {
#if FLM_Q4NX_HAS_AVX512
            const int64_t ynvec = static_cast<int64_t>(y_cnt / 16);
#pragma omp parallel for schedule(static) if (y_cnt >= 16384)
            for (int64_t v = 0; v < ynvec; ++v) {
                const size_t i = static_cast<size_t>(v) * 16;
                _mm512_storeu_ps(out + i, flm::q4nx::bf16_to_f32_512(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y_bf16.data() + i))));
            }
            for (size_t i = static_cast<size_t>(ynvec) * 16; i < y_cnt; ++i) {
                out[i] = bf16_to_f32_scalar(y_bf16[i]);
            }
#else
#pragma omp parallel for schedule(static) if (y_cnt >= 16384)
            for (size_t i = 0; i < y_cnt; ++i) {
                out[i] = bf16_to_f32_scalar(y_bf16[i]);
            }
#endif
            return;
        }
    }

    host_q4nx_mm_f32(blocks, fmt, nrb, ncb, block_bytes, x, L, out);
}

void Aie2Bridge::vision_mm_f32(const uint16_t* w,
                               const uint16_t* bias,
                               int K,
                               int N,
                               VisionAct act,
                               const float* x,
                               int M,
                               float* y) {
    if (!w || !x || !y || M <= 0 || K <= 0 || N <= 0) {
        return;
    }

    const size_t x_cnt = static_cast<size_t>(M) * K;
    static thread_local std::vector<uint16_t> x_bf16;
    if (x_bf16.size() < x_cnt) x_bf16.resize(x_cnt);
#if FLM_Q4NX_HAS_AVX512
    const int64_t xnvec = static_cast<int64_t>(x_cnt / 16);
#pragma omp parallel for schedule(static) if (x_cnt >= 16384)
    for (int64_t v = 0; v < xnvec; ++v) {
        const size_t i = static_cast<size_t>(v) * 16;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_bf16.data() + i),
                            flm::q4nx::f2bf_512(_mm512_loadu_ps(x + i)));
    }
    for (size_t i = static_cast<size_t>(xnvec) * 16; i < x_cnt; ++i) {
        x_bf16[i] = f32_to_bf16_rne(x[i]);
    }
#else
#pragma omp parallel for schedule(static) if (x_cnt >= 16384)
    for (size_t i = 0; i < x_cnt; ++i) {
        x_bf16[i] = f32_to_bf16_rne(x[i]);
    }
#endif

    bool ran_npu = false;
    flm::aie2::GemmEngine* eng = impl_ ? impl_->runner.gemm_engine() : nullptr;
    if (eng && eng->ready() && M >= 16) {
        const size_t y_cnt = static_cast<size_t>(M) * N;
        static thread_local std::vector<uint16_t> y_bf16;
        if (y_bf16.size() < y_cnt) y_bf16.resize(y_cnt);
        ran_npu = eng->gemm_bf16(M, K, N, x_bf16.data(), K, w, K, y_bf16.data(), N);
        if (ran_npu) {
#pragma omp parallel for schedule(static) if (M * N >= 4096)
            for (int m = 0; m < M; ++m) {
                const uint16_t* yr = y_bf16.data() + static_cast<size_t>(m) * N;
                float* out_row = y + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n) {
                    float v = bf16_to_f32_scalar(yr[n]);
                    if (bias) {
                        v += bf16_to_f32_scalar(bias[n]);
                    }
                    out_row[n] = apply_vision_postop(v, act);
                }
            }
            return;
        }
    }

#pragma omp parallel for schedule(static) if (M * N >= 1024)
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = x_bf16.data() + static_cast<size_t>(m) * K;
        float* out_row = y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            float v = dot_bf16_vec(xr, w + static_cast<size_t>(n) * K, K);
            if (bias) {
                v += bf16_to_f32_scalar(bias[n]);
            }
            out_row[n] = apply_vision_postop(v, act);
        }
    }
}

void Aie2Bridge::flush_profile() {
    if (impl_ && impl_->ok) {
        impl_->runner.flush_profile();
    }
}

std::unique_ptr<qwen38::decoder_layer> make_aie2_attn_layer(const cpu_ref::safetensors& w, int layer_idx, int max_len) {
    return std::make_unique<Aie2AttnLayer>(w, layer_idx, max_len);
}

std::unique_ptr<qwen38::decoder_layer> make_aie2_delta_layer(const cpu_ref::safetensors& w,
                                                             const cpu_ref::delta_net_geometry& geo,
                                                             int layer_idx) {
    return std::make_unique<Aie2DeltaLayer>(w, geo, layer_idx);
}

std::unique_ptr<qwen38::prefill_module> make_aie2_prefill_module(const qwen3_8mtp_desc* desc,
                                                                 qwen38::layer_stack* stack) {
    return std::make_unique<Aie2PrefillModule>(desc, stack);
}

std::unique_ptr<qwen38::vision::op_factory> make_aie2_vision_factory(Aie2Bridge* bridge) {
    return std::make_unique<Aie2VisionOpFactory>(bridge);
}

}  // namespace flm::qwen3_8mtp_aie2

extern "C" void qwen3_8mtp_npu_flush_profile() {
    std::lock_guard<std::mutex> lk(g_qwen3_8mtp_aie2_bridge_mtx);
    if (g_qwen3_8mtp_aie2_active_bridge) {
        g_qwen3_8mtp_aie2_active_bridge->flush_profile();
    }
}
