// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "lfm3_npu_aie2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace lfm3_cpu;

namespace {

std::mutex g_lfm3_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_lfm3_live_flushers;

inline void lfm3_reorder_cpy_raw(uint8_t* dst, const uint8_t* s, size_t src_bytes, int cols, int vblocks = 2) {
    const int cbs = cols / QB_COLS;
    const size_t rbs = src_bytes / QB_BYTES / static_cast<size_t>(cbs);
    if (rbs % static_cast<size_t>(vblocks)) {
        throw std::runtime_error("lfm3: row blocks not a multiple of the interleave");
    }
    size_t o = 0;
    for (size_t r = 0; r < rbs; r += static_cast<size_t>(vblocks)) {
        for (int c = 0; c < cbs; c++) {
            for (int i = 0; i < vblocks; i++, o += QB_BYTES) {
                std::memcpy(dst + o,
                            s + ((r + static_cast<size_t>(i)) * static_cast<size_t>(cbs) + static_cast<size_t>(c)) * QB_BYTES,
                            QB_BYTES);
            }
        }
    }
}

inline void lfm3_load_into_raw(const flm::q4nx::MappedQ4nxReader& reader, uint8_t* base, size_t cap, size_t off,
                               const std::string& name, int rows, int cols) {
    const auto* s = reader.view(name);
    const size_t want = lfm3_desc::qbytes(rows, cols);
    if (!s || s->byte_size != want || off > cap || want > cap - off) {
        throw std::runtime_error("lfm3: tensor " + name + " missing or size mismatch (expected " +
                                 std::to_string(want) + " for " + std::to_string(rows) + " x " + std::to_string(cols) + ")");
    }
    lfm3_reorder_cpy_raw(base + off, s->data, s->byte_size, cols);
}

inline void lfm3_load_up_gate_raw(const flm::q4nx::MappedQ4nxReader& reader, const lfm3_desc& d, uint8_t* base,
                                  size_t cap, size_t off, const std::string& up_name, const std::string& gate_name) {
    const auto* up = reader.view(up_name);
    const auto* gate = reader.view(gate_name);
    const size_t want = lfm3_desc::qbytes(d.intermediate_size, d.D);
    if (!up || !gate || up->byte_size != want || gate->byte_size != want ||
        off > cap || want > (cap - off) / 2) {
        throw std::runtime_error("lfm3: up/gate missing or size mismatch for " + up_name);
    }
    uint8_t* dst = base + off;
    const int slices = d.intermediate_size / lfm3_desc::UP_GATE_SLICE_ROWS;
    const size_t sb = d.up_gate_slice_bytes();
    for (int i = 0; i < slices; i++) {
        lfm3_reorder_cpy_raw(dst + static_cast<size_t>(2 * i) * sb, up->data + static_cast<size_t>(i) * sb, sb, d.D);
        lfm3_reorder_cpy_raw(dst + static_cast<size_t>(2 * i + 1) * sb, gate->data + static_cast<size_t>(i) * sb, sb, d.D);
    }
}

inline qmat lfm3_view_ptr(const uint8_t* base, size_t off, int rows, int cols, bool is_signed = true) {
    qmat m;
    m.base = base + off;
    m.rows = rows;
    m.cols = cols;
    m.is_signed = is_signed;
    return m;
}

inline void lfm3_load_bf16_raw(const flm::q4nx::MappedQ4nxReader& reader, buffer<bf16>& b,
                               const std::string& name, size_t expected) {
    const auto* s = reader.view(name);
    if (!s || s->byte_size != expected * sizeof(bf16)) {
        throw std::runtime_error("lfm3: tensor " + name + " missing or BF16 size mismatch (expected " +
                                 std::to_string(expected) + " elements)");
    }
    b = buffer<bf16>(expected);
    std::memcpy(b.data(), s->data, s->byte_size);
}

} // namespace

const flm::aie2::Q4MvWeightBo& lfm3_npu::Impl::aie2_state::layer_bo(const Impl& self, size_t layer) {
    static const flm::aie2::Q4MvWeightBo kEmptyBo{};
    if (!self.aie2 || layer >= self.aie2->layer_proj_bo.size()) return kEmptyBo;
    return self.aie2->layer_proj_bo[layer];
}

void lfm3_npu::Impl::aie2_state::linear_proj(Impl& self, uint16_t* y, int ldy, const qmat& W,
                                             const uint16_t* x, int ldx, int n, const char* tag) {
    if (self.aie2 && self.aie2->runner) {
        self.aie2->runner->linear(y, ldy, W, x, ldx, n, tag);
        return;
    }
    matmul(y, ldy, W, x, ldx, n);
}

void lfm3_npu::Impl::aie2_state::linear_proj_min(Impl& self, uint16_t* y, int ldy, const qmat& W,
                                                 const uint16_t* x, int ldx, int n, const char* tag, int min_tokens) {
    if (self.aie2 && self.aie2->runner) {
        self.aie2->runner->linear(y, ldy, W, x, ldx, n, tag, min_tokens);
        return;
    }
    matmul(y, ldy, W, x, ldx, n);
}

void lfm3_npu::Impl::aie2_state::linear_proj_bo(Impl& self, uint16_t* y, int ldy, const qmat& W,
                                                const flm::aie2::Q4MvWeightBo& bo, uint64_t w_off,
                                                const uint16_t* x, int ldx, int n, const char* tag) {
    if (self.aie2 && self.aie2->runner) {
        self.aie2->runner->linear_bo(y, ldy, W, bo, w_off, x, ldx, n, tag);
        return;
    }
    matmul(y, ldy, W, x, ldx, n);
}

void lfm3_npu::Impl::aie2_state::dense_bf16_proj(Impl& self, uint16_t* y, int ldy, const uint16_t* W, int out_dim, int in_dim,
                                                 const uint16_t* x, int ldx, int n, const char* tag, int min_tokens) {
    if (self.aie2 && self.aie2->runner) {
        self.aie2->runner->linear_bf16(y, ldy, W, in_dim, x, ldx, n, in_dim, out_dim, tag, min_tokens);
        return;
    }
    flm::q4nx::dense_bf16_matmul(y, ldy, W, in_dim, x, ldx, n, in_dim, out_dim);
}

void lfm3_npu::Impl::aie2_state::ffn_block(Impl& self, uint32_t layer, const lfm3_layer_weights& w,
                                           const uint16_t* h, uint16_t* out, int n) {
    auto& st = *self.aie2;
    auto& scratch = st.scratch;
    const auto& pbo = layer_bo(self, layer);
    const int D = self.desc.D, I = self.desc.intermediate_size;
    const size_t need = static_cast<size_t>(n) * I;
    if (scratch.ffn_a.size() < need) scratch.ffn_a.resize(need);
    auto& a = scratch.ffn_a;
    if (st.runner) {
        const bool need_scratch = (n > 1) || (st.runner->ready() && n >= st.runner->prefill_min());
        if (need_scratch && scratch.ffn_b.size() < need) scratch.ffn_b.resize(need);
        st.runner->linear_swiglu_bo(a.data(), need_scratch ? scratch.ffn_b.data() : nullptr,
                                    w.w3, w.w1, pbo, self.desc.upgate_off(),
                                    lfm3_desc::UP_GATE_SLICE_ROWS, h, D, I, n);
    } else if (n == 1) {
        matmul_vec_swiglu_fused(a.data(), w.w3, w.w1, h);
    } else {
        if (scratch.ffn_b.size() < need) scratch.ffn_b.resize(need);
        auto& b = scratch.ffn_b;
        linear_proj(self, a.data(), I, w.w1, h, D, n, "w1");
        linear_proj(self, b.data(), I, w.w3, h, D, n, "w3");
        flm::q4nx::swiglu_bf16(a.data(), a.data(), b.data(), need);
    }
    linear_proj_bo(self, out, D, w.w2, pbo, self.desc.down_off(), a.data(), I, n, "w2");
}

void lfm3_npu::Impl::aie2_state::conv_core(Impl& self, int layer, const lfm3_layer_weights& w,
                                           const uint16_t* bcx, uint16_t* y, int n) {
    auto& scratch = self.aie2->scratch;
    const int D = self.desc.D, K = self.desc.conv_kernel;
    buffer<bf16>& hist = self.conv_hist[self.conv_index[layer]];
    const int H = K - 1;
    const size_t all_need = static_cast<size_t>(H + n) * D;
    if (scratch.conv_all.size() < all_need) scratch.conv_all.resize(all_need);
    auto& all = scratch.conv_all;
    std::memcpy(all.data(), u16p(hist.data()), static_cast<size_t>(H) * D * sizeof(uint16_t));
    #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
    for (int t = 0; t < n; t++) {
        const uint16_t* row = &bcx[static_cast<size_t>(t) * 3 * D];
        uint16_t* dst = &all[static_cast<size_t>(H + t) * D];
        int d = 0;
#if FLM_Q4NX_HAS_AVX512
        for (; d + 16 <= D; d += 16) {
            const __m512 b0 = flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + d)));
            const __m512 x0 = flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 2 * D + d)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + d), flm::q4nx::f2bf_512(_mm512_mul_ps(b0, x0)));
        }
#endif
        for (; d < D; d++) dst[d] = f2bf(bf2f(row[d]) * bf2f(row[2 * D + d]));
    }
    const bool use_kd = (static_cast<int>(w.conv_taps_kd.size()) == K * D);
    const uint16_t* taps_kd = use_kd ? w.conv_taps_kd.data() : nullptr;
    const uint16_t* taps = u16p(w.conv_taps.data());
    #pragma omp parallel for if(n >= 4) num_threads(host_threads()) schedule(static)
    for (int t = 0; t < n; t++) {
        const uint16_t* c_row = &bcx[static_cast<size_t>(t) * 3 * D + D];
        uint16_t* y_row = &y[static_cast<size_t>(t) * D];
        int d = 0;
#if FLM_Q4NX_HAS_AVX512
        if (taps_kd) {
            for (; d + 16 <= D; d += 16) {
                __m512 acc = _mm512_mul_ps(
                    flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(taps_kd + d))),
                    flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&all[static_cast<size_t>(t) * D + d]))));
                for (int k = 1; k < K; k++) {
                    acc = _mm512_fmadd_ps(
                        flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(taps_kd + static_cast<size_t>(k) * D + d))),
                        flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&all[static_cast<size_t>(t + k) * D + d]))),
                        acc);
                }
                const __m512 conv_bf = flm::q4nx::bf16_to_f32_512(flm::q4nx::f2bf_512(acc));
                const __m512 cv = flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_row + d)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y_row + d), flm::q4nx::f2bf_512(_mm512_mul_ps(cv, conv_bf)));
            }
        }
#endif
        for (; d < D; d++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                const uint16_t tap = taps_kd ? taps_kd[static_cast<size_t>(k) * D + d]
                                             : taps[static_cast<size_t>(d) * K + k];
                acc += bf2f(tap) * bf2f(all[static_cast<size_t>(t + k) * D + d]);
            }
            const uint16_t conv = f2bf(acc);
            y_row[d] = f2bf(bf2f(c_row[d]) * bf2f(conv));
        }
    }
    std::memcpy(u16p(hist.data()), &all[static_cast<size_t>(n) * D], static_cast<size_t>(H) * D * sizeof(uint16_t));
}

void lfm3_npu::Impl::aie2_state::conv_block(Impl& self, int layer, const lfm3_layer_weights& w,
                                            const uint16_t* h, uint16_t* out, int n) {
    auto& scratch = self.aie2->scratch;
    const auto& pbo = layer_bo(self, static_cast<size_t>(layer));
    const int D = self.desc.D;
    const size_t bcx_need = static_cast<size_t>(n) * 3 * D;
    const size_t y_need = static_cast<size_t>(n) * D;
    if (scratch.conv_bcx.size() < bcx_need) scratch.conv_bcx.resize(bcx_need);
    if (scratch.conv_y.size() < y_need) scratch.conv_y.resize(y_need);
    linear_proj_bo(self, scratch.conv_bcx.data(), 3 * D, w.conv_in, pbo, self.desc.slot0_off(), h, D, n, "conv_in");
    conv_core(self, layer, w, scratch.conv_bcx.data(), scratch.conv_y.data(), n);
    linear_proj_bo(self, out, D, w.conv_out, pbo, self.desc.slot1_off(), scratch.conv_y.data(), D, n, "conv_out");
}

void lfm3_npu::Impl::aie2_state::attn_norm_rope_cache(Impl& self, int layer, const lfm3_layer_weights& w,
                                                      uint16_t* q, uint16_t* k, const uint16_t* v, int n, int pos0) {
    const int DH = self.desc.DH, nh = self.desc.num_heads, nkv = self.desc.num_kv_heads;
    const int DQ = self.desc.DQ, DK = self.desc.DK;
    const int half_dh = DH / 2;
    uint16_t* kv = u16p(self.kv_cache[layer].data());
    const uint32_t ML = self.MAX_L;
    #pragma omp parallel if(n >= 4) num_threads(host_threads())
    {
        float cos_stack[256];
        float sin_stack[256];
        std::vector<float> cos_dyn;
        std::vector<float> sin_dyn;
        float* cosv = cos_stack;
        float* sinv = sin_stack;
        if (half_dh > 256) {
            cos_dyn.resize(static_cast<size_t>(half_dh));
            sin_dyn.resize(static_cast<size_t>(half_dh));
            cosv = cos_dyn.data();
            sinv = sin_dyn.data();
        }
        #pragma omp for schedule(static)
        for (int t = 0; t < n; t++) {
            self.desc.rope_cos_sin(w.kind, pos0 + t, cosv, sinv);
            for (int hd = 0; hd < nh; hd++) {
                uint16_t* qh = &q[static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH];
                rms_norm_vec(qh, qh, u16p(w.q_norm.data()), DH, self.desc.eps);
                rope_head(qh, cosv, sinv, DH);
            }
            for (int kh = 0; kh < nkv; kh++) {
                uint16_t* kk = &k[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH];
                rms_norm_vec(kk, kk, u16p(w.k_norm.data()), DH, self.desc.eps);
                rope_head(kk, cosv, sinv, DH);
                std::memcpy(kv + self.desc.kv_index(false, kh, pos0 + t, 0, ML), kk, static_cast<size_t>(DH) * sizeof(uint16_t));
                std::memcpy(kv + self.desc.kv_index(true, kh, pos0 + t, 0, ML),
                            &v[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH],
                            static_cast<size_t>(DH) * sizeof(uint16_t));
            }
        }
    }
}

void lfm3_npu::Impl::aie2_state::attn_host_core(Impl& self, int layer, const lfm3_layer_weights& w,
                                                const uint16_t* q, const uint16_t* gate, uint16_t* o, int n, int pos0) {
    const int DH = self.desc.DH, nh = self.desc.num_heads, nkv = self.desc.num_kv_heads, DQ = self.desc.DQ;
    const int rep = nh / nkv;
    const bool sliding = w.kind == lfm3_block_kind::sliding_attention;
    const int sw = static_cast<int>(self.desc.sliding_window);
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    const uint16_t* kv = u16p(self.kv_cache[layer].data());
    const uint32_t ML = self.MAX_L;
    const size_t kv_stride = static_cast<size_t>(self.desc.DK / 2);
    const size_t score_cap = static_cast<size_t>(pos0 + n);

    auto store_gated = [](uint16_t* oh, const float* acc_ptr, int dh, float g) {
        int d = 0;
#if FLM_Q4NX_HAS_AVX512
        const __m512 gv = _mm512_set1_ps(g);
        for (; d + 16 <= dh; d += 16) {
            const __m512 abf = flm::q4nx::bf16_to_f32_512(flm::q4nx::f2bf_512(_mm512_loadu_ps(acc_ptr + d)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d), flm::q4nx::f2bf_512(_mm512_mul_ps(abf, gv)));
        }
#endif
        for (; d < dh; ++d) {
            oh[d] = f2bf(bf2f(f2bf(acc_ptr[d])) * g);
        }
    };

#if FLM_Q4NX_HAS_RUNTIME_BF16
    if (n == 1 && nkv <= 64 && flm::q4nx::host_has_avx512_bf16() && (DH == 64 || DH == 128)) {
        const int lo = sliding ? std::max(0, pos0 - sw + 1) : 0;
        const int count = pos0 - lo + 1;
        if (count >= 64) {
            const uint16_t* k_heads[64];
            const uint16_t* v_heads[64];
            for (int kh = 0; kh < nkv; ++kh) {
                k_heads[kh] = kv + self.desc.kv_index(false, kh, lo, 0, ML);
                v_heads[kh] = kv + self.desc.kv_index(true, kh, lo, 0, ML);
            }
            if (flm::q4nx::gqa_decode_grouped_strided_host(
                    o, q, k_heads, v_heads, kv_stride, count,
                    static_cast<uint32_t>(nh), static_cast<uint32_t>(nkv),
                    static_cast<uint32_t>(DH), scale, gate)) {
                return;
            }
        }
    }
    // L2-packed per-KV-head contiguous K + paired V_pair with 2-query AVX-512 BF16 (`_mm512_dpbf16_ps`)
    // for prefill chunks, avoiding repeated strided KV-cache walks across GQA query heads.
    const int lo_min = sliding ? std::max(0, pos0 - sw + 1) : 0;
    const int hi_max = pos0 + n - 1;
    const int span_total = hi_max - lo_min + 1;
    if (flm::q4nx::host_has_avx512_bf16() && (DH == 64 || DH == 128 || DH == 256) &&
        n >= 16 && span_total > 0 && span_total <= 8192) {
        auto& scratch = self.aie2->scratch;
        const size_t n_pairs = static_cast<size_t>((span_total + 1) / 2);
        const size_t k_need = static_cast<size_t>(span_total) * static_cast<size_t>(DH);
        const size_t v_need = n_pairs * 2u * static_cast<size_t>(DH);
        if (scratch.attn_k_pack.size() < k_need) scratch.attn_k_pack.resize(k_need);
        if (scratch.attn_v_pair.size() < v_need) scratch.attn_v_pair.resize(v_need);
        uint16_t* const kp_dst = scratch.attn_k_pack.data();
        uint16_t* const vp_dst = scratch.attn_v_pair.data();
        const int nthr = host_threads();
        const uint32_t uDH = static_cast<uint32_t>(DH);
        const int n_full_pairs = span_total / 2;

        for (int kh = 0; kh < nkv; ++kh) {
            const uint16_t* k_base = kv + self.desc.kv_index(false, kh, lo_min, 0, ML);
            const uint16_t* v_base = kv + self.desc.kv_index(true, kh, lo_min, 0, ML);
            #pragma omp parallel num_threads(nthr)
            {
                #pragma omp for schedule(static) nowait
                for (int j = 0; j < span_total; ++j) {
                    std::memcpy(kp_dst + static_cast<size_t>(j) * uDH,
                                k_base + static_cast<size_t>(j) * kv_stride,
                                static_cast<size_t>(DH) * sizeof(uint16_t));
                }
                #pragma omp for schedule(static)
                for (int p = 0; p < n_full_pairs; ++p) {
                    flm::q4nx::gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * uDH),
                                                    v_base + static_cast<size_t>(2 * p) * kv_stride,
                                                    kv_stride, 2, uDH);
                }
                #pragma omp single
                {
                    if (span_total & 1) {
                        flm::q4nx::gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(n_full_pairs) * (2u * uDH),
                                                        v_base + static_cast<size_t>(span_total - 1) * kv_stride,
                                                        kv_stride, 1, uDH);
                    }
                }

                static thread_local std::vector<float> s0, s1, s2, s3, acc0, acc1, acc2, acc3;
                static thread_local std::vector<uint16_t> p0_bf, p1_bf, p2_bf, p3_bf;
                const size_t s_need = static_cast<size_t>(span_total);
                if (s0.size() < s_need) s0.resize(s_need);
                if (s1.size() < s_need) s1.resize(s_need);
                if (s2.size() < s_need) s2.resize(s_need);
                if (s3.size() < s_need) s3.resize(s_need);
                if (p0_bf.size() < s_need + 4u) p0_bf.resize(s_need + 4u);
                if (p1_bf.size() < s_need + 4u) p1_bf.resize(s_need + 4u);
                if (p2_bf.size() < s_need + 4u) p2_bf.resize(s_need + 4u);
                if (p3_bf.size() < s_need + 4u) p3_bf.resize(s_need + 4u);
                if (acc0.size() < static_cast<size_t>(DH)) acc0.resize(static_cast<size_t>(DH));
                if (acc1.size() < static_cast<size_t>(DH)) acc1.resize(static_cast<size_t>(DH));
                if (acc2.size() < static_cast<size_t>(DH)) acc2.resize(static_cast<size_t>(DH));
                if (acc3.size() < static_cast<size_t>(DH)) acc3.resize(static_cast<size_t>(DH));

                if (!sliding && DH == 64) {
                    const int n_t4 = n / 4;
                    #pragma omp for schedule(dynamic, 2) collapse(2)
                    for (int r = 0; r < rep; ++r) {
                        for (int tb = 0; tb < n_t4; ++tb) {
                            const int hd = kh * rep + r;
                            const int t = tb * 4;
                            const int c0 = pos0 + t + 1;
                            const int c1 = c0 + 1;
                            const int c2 = c0 + 2;
                            const int c3 = c0 + 3;
                            const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * 64;
                            const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * 64;
                            const uint16_t* qh2 = q + static_cast<size_t>(t + 2) * DQ + static_cast<size_t>(hd) * 64;
                            const uint16_t* qh3 = q + static_cast<size_t>(t + 3) * DQ + static_cast<size_t>(hd) * 64;
                            float mx0 = -3.4e38f, mx1 = -3.4e38f, mx2 = -3.4e38f, mx3 = -3.4e38f;
                            flm::q4nx::gqa_scores_4q_packed_bf16(s0.data(), s1.data(), s2.data(), s3.data(),
                                                                 qh0, qh1, qh2, qh3, kp_dst, c0, scale,
                                                                 mx0, mx1, mx2, mx3);
                            // Triangular causal tail for keys [c0, c0+1, c0+2].
                            auto add_tail = [&](float* sc, float& mx, const uint16_t* qh, int k_idx) {
                                const float v = flm::q4nx::bf16_dot_bf16_f32_avx512bf16(
                                    qh, kp_dst + static_cast<size_t>(k_idx) * 64u, 64) * scale;
                                sc[k_idx] = v;
                                if (v > mx) mx = v;
                            };
                            add_tail(s1.data(), mx1, qh1, c0);
                            add_tail(s2.data(), mx2, qh2, c0);
                            add_tail(s2.data(), mx2, qh2, c1);
                            add_tail(s3.data(), mx3, qh3, c0);
                            add_tail(s3.data(), mx3, qh3, c1);
                            add_tail(s3.data(), mx3, qh3, c2);

                            const int np3 = (c3 + 1) / 2;
                            const int pad_end = np3 * 2;
                            flm::q4nx::gqa_softmax_to_bf16(p0_bf.data(), s0.data(), c0, mx0);
                            for (int z = c0; z < pad_end; ++z) p0_bf[z] = 0;
                            flm::q4nx::gqa_softmax_to_bf16(p1_bf.data(), s1.data(), c1, mx1);
                            for (int z = c1; z < pad_end; ++z) p1_bf[z] = 0;
                            flm::q4nx::gqa_softmax_to_bf16(p2_bf.data(), s2.data(), c2, mx2);
                            for (int z = c2; z < pad_end; ++z) p2_bf[z] = 0;
                            flm::q4nx::gqa_softmax_to_bf16(p3_bf.data(), s3.data(), c3, mx3);
                            for (int z = c3; z < pad_end; ++z) p3_bf[z] = 0;

                            std::fill_n(acc0.data(), 64, 0.0f);
                            std::fill_n(acc1.data(), 64, 0.0f);
                            std::fill_n(acc2.data(), 64, 0.0f);
                            std::fill_n(acc3.data(), 64, 0.0f);
                            flm::q4nx::gqa_v_accum_4q_pairs_bf16(acc0.data(), acc1.data(), acc2.data(), acc3.data(),
                                                                 p0_bf.data(), p1_bf.data(), p2_bf.data(), p3_bf.data(),
                                                                 vp_dst, np3);
                            store_gated(o + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * 64,
                                        acc0.data(), 64, bf2f(gate[static_cast<size_t>(t + 0) * nh + hd]));
                            store_gated(o + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * 64,
                                        acc1.data(), 64, bf2f(gate[static_cast<size_t>(t + 1) * nh + hd]));
                            store_gated(o + static_cast<size_t>(t + 2) * DQ + static_cast<size_t>(hd) * 64,
                                        acc2.data(), 64, bf2f(gate[static_cast<size_t>(t + 2) * nh + hd]));
                            store_gated(o + static_cast<size_t>(t + 3) * DQ + static_cast<size_t>(hd) * 64,
                                        acc3.data(), 64, bf2f(gate[static_cast<size_t>(t + 3) * nh + hd]));
                        }
                    }
                    const int t_rem0 = n_t4 * 4;
                    if (t_rem0 < n) {
                        #pragma omp for schedule(static) collapse(2)
                        for (int r = 0; r < rep; ++r) {
                            for (int t = t_rem0; t < n; ++t) {
                                const int hd = kh * rep + r;
                                const int count = pos0 + t + 1;
                                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * 64;
                                float mx = -3.4e38f;
                                flm::q4nx::gqa_scores_strided_run_bf16(s0.data(), qh, kp_dst, 64, count, 64, scale, mx, true);
                                flm::q4nx::gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                                std::fill_n(acc0.data(), 64, 0.0f);
                                flm::q4nx::gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), vp_dst, (count + 1) / 2, 64);
                                store_gated(o + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * 64,
                                            acc0.data(), 64, bf2f(gate[static_cast<size_t>(t) * nh + hd]));
                            }
                        }
                    }
                } else if (!sliding && (DH == 64 || DH == 128 || DH == 256)) {
                    const int n_t2 = n / 2;
                    #pragma omp for schedule(dynamic, 4) collapse(2)
                    for (int r = 0; r < rep; ++r) {
                        for (int tb = 0; tb < n_t2; ++tb) {
                            const int hd = kh * rep + r;
                            const int t = tb * 2;
                            const int c0 = pos0 + t + 1;
                            const int c1 = c0 + 1;
                            const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                            const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                            float mx0 = -3.4e38f, mx1 = -3.4e38f;
                            flm::q4nx::gqa_scores_2q_packed_bf16(s0.data(), s1.data(), qh0, qh1, kp_dst, c0, uDH, scale, mx0, mx1);
                            const float sc_extra = flm::q4nx::bf16_dot_bf16_f32_avx512bf16(
                                qh1, kp_dst + static_cast<size_t>(c0) * uDH, DH) * scale;
                            s1[c0] = sc_extra;
                            if (sc_extra > mx1) mx1 = sc_extra;
                            flm::q4nx::gqa_softmax_to_bf16(p0_bf.data(), s0.data(), c0, mx0);
                            p0_bf[c0] = 0;
                            if (c1 & 1) p0_bf[c1] = 0;
                            flm::q4nx::gqa_softmax_to_bf16(p1_bf.data(), s1.data(), c1, mx1);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            std::fill_n(acc1.data(), DH, 0.0f);
                            flm::q4nx::gqa_v_accum_2q_pairs_bf16(acc0.data(), acc1.data(),
                                                                 p0_bf.data(), p1_bf.data(),
                                                                 vp_dst, (c1 + 1) / 2, uDH);
                            store_gated(o + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH,
                                        acc0.data(), DH, bf2f(gate[static_cast<size_t>(t + 0) * nh + hd]));
                            store_gated(o + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH,
                                        acc1.data(), DH, bf2f(gate[static_cast<size_t>(t + 1) * nh + hd]));
                        }
                    }
                    if (n & 1) {
                        const int t = n - 1;
                        const int count = pos0 + t + 1;
                        #pragma omp for schedule(static)
                        for (int r = 0; r < rep; ++r) {
                            const int hd = kh * rep + r;
                            const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                            float mx = -3.4e38f;
                            flm::q4nx::gqa_scores_strided_run_bf16(s0.data(), qh, kp_dst, uDH, count, uDH, scale, mx, true);
                            flm::q4nx::gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            flm::q4nx::gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), vp_dst, (count + 1) / 2, uDH);
                            store_gated(o + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH,
                                        acc0.data(), DH, bf2f(gate[static_cast<size_t>(t) * nh + hd]));
                        }
                    }
                } else if (sliding && sw >= 2) {
                    const int n_t2 = n / 2;
                    #pragma omp for schedule(dynamic, 4) collapse(2)
                    for (int r = 0; r < rep; ++r) {
                        for (int tb = 0; tb < n_t2; ++tb) {
                            const int hd = kh * rep + r;
                            const int t = tb * 2;
                            const int pos_a = pos0 + t;
                            const int pos_b = pos_a + 1;
                            const int lo0 = std::max(0, pos_a - sw + 1) - lo_min;
                            const int hi0 = pos_a - lo_min;
                            const int lo1 = std::max(0, pos_b - sw + 1) - lo_min;
                            const int hi1 = pos_b - lo_min;
                            const int count0 = hi0 - lo0 + 1;
                            const int count1 = hi1 - lo1 + 1;
                            const int common = hi0 - lo1 + 1;
                            const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                            const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                            float mx0 = -3.4e38f, mx1 = -3.4e38f;
                            flm::q4nx::gqa_scores_2q_packed_bf16(s0.data() + (lo1 - lo0), s1.data(), qh0, qh1,
                                                                 kp_dst + static_cast<size_t>(lo1) * uDH, common, uDH, scale, mx0, mx1);
                            if (lo0 < lo1) {
                                const float sc0 = flm::q4nx::bf16_dot_bf16_f32_avx512bf16(
                                    qh0, kp_dst + static_cast<size_t>(lo0) * uDH, DH) * scale;
                                s0[0] = sc0;
                                if (sc0 > mx0) mx0 = sc0;
                            }
                            if (hi1 > hi0) {
                                const float sc1 = flm::q4nx::bf16_dot_bf16_f32_avx512bf16(
                                    qh1, kp_dst + static_cast<size_t>(hi1) * uDH, DH) * scale;
                                s1[common] = sc1;
                                if (sc1 > mx1) mx1 = sc1;
                            }
                            flm::q4nx::gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count0, mx0);
                            flm::q4nx::gqa_softmax_to_bf16(p1_bf.data(), s1.data(), count1, mx1);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            std::fill_n(acc1.data(), DH, 0.0f);
                            flm::q4nx::gqa_v_accum_2q_window_pair_bf16(acc0.data(), acc1.data(),
                                                                       p0_bf.data(), p1_bf.data(),
                                                                       vp_dst, v_base, kv_stride,
                                                                       lo0, hi0, lo1, hi1, uDH);
                            store_gated(o + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH,
                                        acc0.data(), DH, bf2f(gate[static_cast<size_t>(t + 0) * nh + hd]));
                            store_gated(o + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH,
                                        acc1.data(), DH, bf2f(gate[static_cast<size_t>(t + 1) * nh + hd]));
                        }
                    }
                    if (n & 1) {
                        const int t = n - 1;
                        const int pos = pos0 + t;
                        const int lo_rel = std::max(0, pos - sw + 1) - lo_min;
                        const int hi_rel = pos - lo_min;
                        const int count = hi_rel - lo_rel + 1;
                        #pragma omp for schedule(static)
                        for (int r = 0; r < rep; ++r) {
                            const int hd = kh * rep + r;
                            const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                            float mx = -3.4e38f;
                            flm::q4nx::gqa_scores_strided_run_bf16(
                                s0.data(), qh, kp_dst + static_cast<size_t>(lo_rel) * uDH, uDH, count, uDH, scale, mx, true);
                            flm::q4nx::gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            flm::q4nx::gqa_v_accum_window_pair_bf16(
                                acc0.data(), p0_bf.data(), vp_dst, v_base, kv_stride, lo_rel, hi_rel, uDH);
                            store_gated(o + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH,
                                        acc0.data(), DH, bf2f(gate[static_cast<size_t>(t) * nh + hd]));
                        }
                    }
                } else {
                    #pragma omp for schedule(dynamic, 8) collapse(2)
                    for (int r = 0; r < rep; ++r) {
                        for (int t = 0; t < n; ++t) {
                            const int hd = kh * rep + r;
                            const int pos = pos0 + t;
                            const int lo = sliding ? std::max(0, pos - sw + 1) : 0;
                            const int lo_rel = lo - lo_min;
                            const int hi_rel = pos - lo_min;
                            const int count = hi_rel - lo_rel + 1;
                            const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                            float mx = -3.4e38f;
                            flm::q4nx::gqa_scores_strided_run_bf16(
                                s0.data(), qh, kp_dst + static_cast<size_t>(lo_rel) * uDH, uDH, count, uDH, scale, mx, true);
                            flm::q4nx::gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            if (!sliding) {
                                flm::q4nx::gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), vp_dst, (count + 1) / 2, uDH);
                            } else {
                                flm::q4nx::gqa_v_accum_window_pair_bf16(
                                    acc0.data(), p0_bf.data(), vp_dst, v_base, kv_stride, lo_rel, hi_rel, uDH);
                            }
                            store_gated(o + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH,
                                        acc0.data(), DH, bf2f(gate[static_cast<size_t>(t) * nh + hd]));
                        }
                    }
                }
            }
        }
        return;
    }
#endif

    const bool use_omp = (static_cast<size_t>(n) * static_cast<size_t>(nh) * score_cap) >= 1024;
    const int chunk = (n == 1) ? 1 : 8;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> acc;
        if (scores.size() < score_cap) scores.resize(score_cap);
        if (acc.size() < static_cast<size_t>(DH)) acc.resize(static_cast<size_t>(DH));
        #pragma omp for schedule(dynamic, chunk) collapse(2)
        for (int hd = 0; hd < nh; hd++) {
            for (int t = 0; t < n; t++) {
                const int pos = pos0 + t;
                const int lo = sliding ? std::max(0, pos - sw + 1) : 0;
                const int count = pos - lo + 1;
                const int kh = hd / rep;
                const uint16_t* qh = &q[static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH];
                const uint16_t* k_base = kv + self.desc.kv_index(false, kh, lo, 0, ML);
                const uint16_t* v_base = kv + self.desc.kv_index(true, kh, lo, 0, ML);

                float mx = -3.4e38f;
                flm::q4nx::gqa_scores_strided_run(scores.data(), qh, k_base, kv_stride, count,
                                                  static_cast<uint32_t>(DH), scale, mx, true);
                flm::q4nx::gqa_softmax_inplace(scores.data(), count, mx);
                std::fill_n(acc.data(), DH, 0.0f);
                flm::q4nx::gqa_v_accum_strided_run(acc.data(), scores.data(), v_base, kv_stride, count,
                                                   static_cast<uint32_t>(DH));
                store_gated(&o[static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH],
                            acc.data(), DH, bf2f(gate[static_cast<size_t>(t) * nh + hd]));
            }
        }
    }
}

void lfm3_npu::Impl::aie2_state::attention_block(Impl& self, int layer, const lfm3_layer_weights& w,
                                                 const uint16_t* h, uint16_t* out, int n, int pos0) {
    auto& scratch = self.aie2->scratch;
    const auto& pbo = layer_bo(self, static_cast<size_t>(layer));
    const int D = self.desc.D, nh = self.desc.num_heads, DQ = self.desc.DQ, DK = self.desc.DK;
    const size_t q_need = static_cast<size_t>(n) * DQ;
    const size_t k_need = static_cast<size_t>(n) * DK;
    const size_t g_need = static_cast<size_t>(n) * nh;
    if (scratch.attn_q.size() < q_need) scratch.attn_q.resize(q_need);
    if (scratch.attn_k.size() < k_need) scratch.attn_k.resize(k_need);
    if (scratch.attn_v.size() < k_need) scratch.attn_v.resize(k_need);
    if (scratch.attn_g.size() < g_need) scratch.attn_g.resize(g_need);
    if (scratch.attn_o.size() < q_need) scratch.attn_o.resize(q_need);
    auto& q = scratch.attn_q;
    auto& k = scratch.attn_k;
    auto& v = scratch.attn_v;
    auto& g = scratch.attn_g;
    auto& o = scratch.attn_o;
    {
        auto shared_a = (self.aie2->runner && n > 1) ? self.aie2->runner->share_input_a(h, n, D, D)
                                                     : flm::aie2::GemmEngine::SharedAGuard{};
        linear_proj_bo(self, q.data(), DQ, w.q_proj, pbo, self.desc.q_off(), h, D, n, "q_proj");
        linear_proj_bo(self, k.data(), DK, w.k_proj, pbo, self.desc.k_off(), h, D, n, "k_proj");
        linear_proj_bo(self, v.data(), DK, w.v_proj, pbo, self.desc.v_off(), h, D, n, "v_proj");
    }
    {
        static const float nqk = std::getenv("LFM3_NOISE_QK") ? static_cast<float>(std::atof(std::getenv("LFM3_NOISE_QK"))) : 0.0f;
        static const float nv = std::getenv("LFM3_NOISE_V") ? static_cast<float>(std::atof(std::getenv("LFM3_NOISE_V"))) : 0.0f;
        auto noisy = [](uint16_t* ptr, size_t cnt, float sigma, uint64_t seed) {
            uint64_t st = seed * 6364136223846793005ull + 1442695040888963407ull;
            for (size_t idx = 0; idx < cnt; ++idx) {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                const double u1 = ((st >> 11) + 1) * (1.0 / 9007199254740993.0);
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                const double u2 = ((st >> 11) + 1) * (1.0 / 9007199254740993.0);
                const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                ptr[idx] = f2bf(bf2f(ptr[idx]) * (1.0f + sigma * static_cast<float>(z)));
            }
        };
        static uint64_t call = 0;
        if (nqk > 0) {
            noisy(q.data(), q_need, nqk, 7 + call);
            noisy(k.data(), k_need, nqk, 1000003 + call);
        }
        if (nv > 0) noisy(v.data(), k_need, nv, 99991 + call);
        call++;
    }
    matmul_dense(g.data(), nh, u16p(w.gate_proj.data()), nh, D, h, D, n);
    flm::q4nx::sigmoid_bf16(g.data(), g.data(), g_need);
    attn_norm_rope_cache(self, layer, w, q.data(), k.data(), v.data(), n, pos0);
    static const int emu = std::getenv("LFM3_ATTN_EMU") ? std::atoi(std::getenv("LFM3_ATTN_EMU")) : 0;
    if (emu) self.attn_host_core_emu(layer, w, q.data(), g.data(), o.data(), n, pos0, emu);
    else attn_host_core(self, layer, w, q.data(), g.data(), o.data(), n, pos0);
    linear_proj_bo(self, out, D, w.o_proj, pbo, self.desc.slot1_off(), o.data(), DQ, n, "o_proj");
}

void lfm3_npu::Impl::aie2_state::host_layer(Impl& self, uint32_t li, uint16_t* x, uint16_t* h, uint16_t* mix, int n, int pos0) {
    const int D = self.desc.D;
    const lfm3_layer_weights& w = self.layers[li];
    rms_norm_rows(h, x, u16p(w.operator_norm.data()), n, D, self.desc.eps);
    if (w.is_attn()) attention_block(self, static_cast<int>(li), w, h, mix, n, pos0);
    else conv_block(self, static_cast<int>(li), w, h, mix, n);
    rms_norm_residual_rows(x, mix, u16p(w.post_operator_norm.data()), n, D, self.desc.eps);

    rms_norm_rows(h, x, u16p(w.ffn_norm.data()), n, D, self.desc.eps);
    ffn_block(self, li, w, h, mix, n);
    rms_norm_residual_rows(x, mix, u16p(w.post_ffn_norm.data()), n, D, self.desc.eps);
}

buffer<bf16> lfm3_npu::Impl::aie2_state::run_embeds(Impl& self, const uint16_t* embeds, int n, bool want_logits) {
    if (!self.weights_loaded) throw std::runtime_error("lfm3_npu: weights are not loaded");
    if (n <= 0) throw std::runtime_error("lfm3_npu: empty run_embeds");
    if (self.ctx < 0 || static_cast<uint64_t>(self.ctx) + static_cast<uint64_t>(n) > self.MAX_L) {
        throw std::runtime_error("lfm3_npu: context would exceed MAX_L (" + std::to_string(self.MAX_L) + ")");
    }
    self.ensure_conv_host();
    self.kv_to_host();
    auto& st = *self.aie2;
    auto& scratch = st.scratch;
    const int D = self.desc.D;

    const size_t nd = static_cast<size_t>(n) * D;
    if (scratch.x.size() < nd) scratch.x.resize(nd);
    if (scratch.h.size() < nd) scratch.h.resize(nd);
    if (scratch.mix.size() < nd) scratch.mix.resize(nd);
    auto& x = scratch.x;
    auto& h = scratch.h;
    auto& mix = scratch.mix;
    std::memcpy(x.data(), embeds, nd * sizeof(uint16_t));
    static const char* dump_dir = std::getenv("LFM3_DUMP_DIR");
    auto dump = [&](const std::string& name) {
        if (!dump_dir || self.dump_done) return;
        std::FILE* f = std::fopen((std::string(dump_dir) + "/" + name + ".bf16").c_str(), "wb");
        if (f) {
            std::fwrite(x.data(), sizeof(uint16_t), nd, f);
            std::fclose(f);
        }
    };
    dump("embed");
    const bool capture_taps = self.begin_dspark_taps(n);
    for (uint32_t li = 0; li < self.desc.num_hidden_layers; li++) {
        host_layer(self, li, x.data(), h.data(), mix.data(), n, self.ctx);
        if (capture_taps) {
            const int slot = self.dspark_tap_slot(static_cast<int>(li));
            if (slot >= 0) self.record_dspark_tap(slot, x.data(), n);
        }
        dump("layer" + std::to_string(li));
    }
    if (dump_dir) self.dump_done = true;
    self.ctx += n;
    if (capture_taps) self.spec->tap_length = self.ctx;
    self.note_context();
    if (!want_logits) return buffer<bf16>();

    if (scratch.last.size() < static_cast<size_t>(D)) scratch.last.resize(static_cast<size_t>(D));
    rms_norm_vec(scratch.last.data(), &x[static_cast<size_t>(n - 1) * D], u16p(self.final_norm.data()), D, self.desc.eps);
    buffer<bf16> logits(self.desc.vocab_size);
    if (st.runner) {
        st.runner->linear_vec_bo(u16p(logits.data()), self.lm_head, st.lm_head_bo, 0, scratch.last.data(), "lm_head");
    } else {
        matmul(u16p(logits.data()), self.desc.vocab_size, self.lm_head, scratch.last.data(), D, 1);
    }
    return logits;
}

void lfm3_npu::Impl::_aie2_build_desc(const LM_Config& cfg) {
    const nlohmann::json& root = cfg._json_config;
    const nlohmann::json& tc =
        (root.contains("num_hidden_layers") && root.contains("layer_types"))
            ? root
            : (root.contains("text_config") && root["text_config"].is_object()
                   ? root["text_config"]
                   : (root.contains("lfm") && root["lfm"].is_object()
                          ? root["lfm"]
                          : root));
    LM_Config norm = cfg;
    norm._json_config = tc;
    if (!norm._json_config.contains("head_dim") || norm._json_config["head_dim"].is_null()) {
        const uint32_t h = norm._json_config.value("hidden_size", 0u);
        const uint32_t nh = norm._json_config.value("num_attention_heads", 0u);
        if (nh > 0) norm._json_config["head_dim"] = h / nh;
    }
    (void)norm._json_config.at("layer_types");
    const auto& rp = norm._json_config.at("rope_parameters");
    (void)rp.at("full_attention");
    (void)rp.at("sliding_attention");

    this->desc.kinds.clear();
    this->desc.build(norm);
    if (this->desc.D == 0 || this->desc.intermediate_size == 0 || this->desc.DQ == 0) {
        throw std::runtime_error("lfm3: dimensions are not multiples of the q4nx block");
    }
    if (this->desc.DH == 0) {
        throw std::runtime_error("lfm3: head_dim must be even");
    }
}

bool lfm3_npu::Impl::_aie2_init(npu_xclbin_manager* npu_instance) {
    this->aie2 = std::make_unique<aie2_state>();
    if (!npu_instance) return false;

    const bool is_aie2 = (npu_instance->get_device_gen() == npu_device::device_npu1);
    std::string mode = is_aie2 ? "aie2" : "mm+attn+swa";
    if (const char* e = std::getenv("LFM3_PREFILL")) mode = e;
    if (!is_aie2 && mode != "aie2") return false;

    int lfm3_prefill_min_override = -1;
    if (const char* e = std::getenv("LFM3_PREFILL_MIN")) {
        this->npu_prefill_min = std::atoi(e);
        lfm3_prefill_min_override = std::max(1, std::atoi(e));
    }
    const bool lfm3_verify = (std::getenv("LFM3_VERIFY") && std::atoi(std::getenv("LFM3_VERIFY")) != 0);
    const bool lfm3_profile = (std::getenv("LFM3_PROFILE") && std::atoi(std::getenv("LFM3_PROFILE")) != 0);

    this->aie2->runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    this->aie2->runner->init(npu_instance, this->config.exec_path, "lfm3",
                             lfm3_prefill_min_override > 0 ? lfm3_prefill_min_override : 96,
                             0, 0, nullptr, true, mode == "host", lfm3_profile, lfm3_verify);
    if (lfm3_prefill_min_override > 0) this->aie2->runner->set_prefill_min(lfm3_prefill_min_override);
    if (lfm3_verify) this->aie2->runner->set_verify(true);
    if (lfm3_profile) this->aie2->runner->set_profile(true);
    return true;
}

bool lfm3_npu::Impl::_aie2_is_active() const {
    return this->aie2 && this->aie2->runner != nullptr;
}

void lfm3_npu::Impl::_aie2_copy_embed_row(int id, uint16_t* dst) const {
    if (this->aie2 && this->aie2->mapped_embedding.valid()) {
        if (!this->aie2->mapped_embedding.lookup(id, dst)) {
            throw std::runtime_error("lfm3_npu: token id out of range");
        }
        return;
    }
    if (id < 0 || static_cast<uint32_t>(id) >= this->desc.vocab_size) {
        throw std::runtime_error("lfm3_npu: token id out of range");
    }
    std::memcpy(dst, u16p(this->embedding.w.data()) + static_cast<size_t>(id) * this->desc.D,
                static_cast<size_t>(this->desc.D) * sizeof(uint16_t));
}

const uint16_t* lfm3_npu::Impl::_aie2_embed_table() const {
    if (this->aie2 && this->aie2->mapped_embedding.valid()) {
        return this->aie2->mapped_embedding.row_ptr(0);
    }
    return u16p(this->embedding.w.data());
}

void lfm3_npu::Impl::_aie2_prefetch_embed_tokens(const int* ids, size_t n) const {
    if (this->aie2 && this->aie2->mapped_embedding.valid()) {
        this->aie2->mapped_embedding.prefetch_tokens(ids, n);
    }
}

void lfm3_npu::Impl::_aie2_load_weights(Q4NX& q4nx) {
    this->spec.reset();
    auto& st = *this->aie2;
    const int D = this->desc.D, I = this->desc.intermediate_size, DQ = this->desc.DQ, DK = this->desc.DK;
    const std::string q4nx_path = utils::path_join(this->config.model_path, "model.q4nx");
    flm::q4nx::MappedQ4nxReader reader;
    const bool use_mmap = reader.open(q4nx_path);

    // Zero-copy mmap of model.token_embd.weight avoids copying 524 MB into anonymous RAM on startup.
    st.mapped_embedding.close();
    bool emb_mapped = false;
    if (use_mmap) {
        emb_mapped = reader.open_embedding("model.token_embd.weight", static_cast<int>(this->desc.vocab_size), D, st.mapped_embedding);
    }
    if (!emb_mapped) {
        this->embedding = Embedding(static_cast<int>(this->desc.vocab_size), D);
        this->embedding.init_weights(&q4nx, "model.token_embd");
    }

    if (use_mmap) {
        lfm3_load_bf16_raw(reader, this->final_norm, "model.embedding_norm.weight", D);
    } else {
        lfm3_load_bf16(q4nx, this->final_norm, "model.embedding_norm.weight", D);
    }

    // Load tied lm_head (Q4_1 unsigned). On AIE2 with Q4MatvecEngine active, reorder directly into a
    // persistent vblocks=2 host_only XRT BO; on AIE2P / host-only, preserve plain vblocks=1 lm_head_blob.
    const size_t lm_want = lfm3_desc::qbytes(this->desc.vocab_size, D);
    st.lm_head_bo = {};
    const bool use_aie2_bo = st.runner && st.runner->decode_ready() && !this->proj_on_device();
    if (use_aie2_bo && !this->decode_npu && (this->desc.vocab_size % flm::aie2::kQ4MvRowGroup) == 0) {
        st.lm_head_bo = st.runner->alloc_weight_bo(lm_want);
    }
    if (st.lm_head_bo.valid()) {
        const uint8_t* lm_src = nullptr;
        bytes lm_tmp;
        if (use_mmap) {
            const auto* s = reader.view("lm_head.weight");
            if (!s || s->byte_size != lm_want) throw std::runtime_error("lfm3: lm_head.weight has the wrong size");
            lm_src = s->data;
        } else {
            q4nx.load_weights(lm_tmp, "lm_head.weight");
            if (lm_tmp.size() != lm_want) throw std::runtime_error("lfm3: lm_head.weight has the wrong size");
            lm_src = reinterpret_cast<const uint8_t*>(lm_tmp.data());
        }
        const int cbs = D / QB_COLS;
        const size_t rbs = this->desc.vocab_size / QB_ROWS;
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int64_t rpair = 0; rpair < static_cast<int64_t>(rbs / 2); rpair++) {
            const size_t r = static_cast<size_t>(rpair) * 2;
            uint8_t* dst_pair = st.lm_head_bo.ptr + static_cast<size_t>(rpair) * static_cast<size_t>(cbs) * 2 * QB_BYTES;
            for (int c = 0; c < cbs; c++) {
                std::memcpy(dst_pair + static_cast<size_t>(c) * 2 * QB_BYTES,
                            lm_src + (r * static_cast<size_t>(cbs) + static_cast<size_t>(c)) * QB_BYTES, QB_BYTES);
                std::memcpy(dst_pair + (static_cast<size_t>(c) * 2 + 1) * QB_BYTES,
                            lm_src + ((r + 1) * static_cast<size_t>(cbs) + static_cast<size_t>(c)) * QB_BYTES, QB_BYTES);
            }
        }
        st.lm_head_bo.sync_to_device();
        this->lm_head.base = st.lm_head_bo.ptr;
        this->lm_head.rows = static_cast<int>(this->desc.vocab_size);
        this->lm_head.cols = D;
        this->lm_head.is_signed = false;
        this->lm_head.vblocks = 2;
    } else {
        if (use_mmap) {
            const auto* s = reader.view("lm_head.weight");
            if (!s || s->byte_size != lm_want) throw std::runtime_error("lfm3: lm_head.weight has the wrong size");
            this->lm_head_blob = bytes(lm_want);
            flm::q4nx::advise_hugepage(this->lm_head_blob.data(), lm_want);
            std::memcpy(this->lm_head_blob.data(), s->data, lm_want);
        } else {
            q4nx.load_weights(this->lm_head_blob, "lm_head.weight");
            if (this->lm_head_blob.size() != lm_want) throw std::runtime_error("lfm3: lm_head.weight has the wrong size");
            flm::q4nx::advise_hugepage(this->lm_head_blob.data(), this->lm_head_blob.size());
        }
        this->lm_head.base = reinterpret_cast<const uint8_t*>(this->lm_head_blob.data());
        this->lm_head.rows = static_cast<int>(this->desc.vocab_size);
        this->lm_head.cols = D;
        this->lm_head.is_signed = false;
        this->lm_head.vblocks = 1;
    }

    // Allocate per-layer projection buffers upfront.
    const size_t pbytes = this->desc.proj_bytes();
    st.layer_proj_bo.clear();
    st.layer_proj_bo.resize(this->desc.num_hidden_layers);
    for (uint32_t i = 0; i < this->desc.num_hidden_layers; i++) {
        lfm3_layer_weights& w = this->layers[i];
        if (use_aie2_bo) {
            st.layer_proj_bo[i] = st.runner->alloc_weight_bo(pbytes);
        }
        if (!st.layer_proj_bo[i].valid()) {
            w.proj = this->alloc_proj(pbytes);
            if (!this->proj_on_device()) {
                flm::q4nx::advise_hugepage(w.proj.data(), pbytes);
            }
        }
    }

    if (use_mmap) {
        std::mutex err_mtx;
        std::string first_err;
        #pragma omp parallel for num_threads(host_threads()) schedule(dynamic, 1)
        for (int li = 0; li < static_cast<int>(this->desc.num_hidden_layers); li++) {
            try {
                const uint32_t i = static_cast<uint32_t>(li);
                lfm3_layer_weights& w = this->layers[i];
                const auto& pbo = st.layer_proj_bo[i];
                const std::string n = "model.layers." + std::to_string(i) + ".";
                lfm3_load_bf16_raw(reader, w.operator_norm, n + "operator_norm.weight", D);
                lfm3_load_bf16_raw(reader, w.post_operator_norm, n + "post_operator_norm.weight", D);
                lfm3_load_bf16_raw(reader, w.ffn_norm, n + "ffn_norm.weight", D);
                lfm3_load_bf16_raw(reader, w.post_ffn_norm, n + "post_ffn_norm.weight", D);

                uint8_t* proj = pbo.valid() ? pbo.ptr : reinterpret_cast<uint8_t*>(w.proj.data());
                const size_t cap = pbo.valid() ? pbo.bytes : w.proj.size();
                lfm3_load_up_gate_raw(reader, this->desc, proj, cap, this->desc.upgate_off(),
                                      n + "feed_forward.w3.weight", n + "feed_forward.w1.weight");
                lfm3_load_into_raw(reader, proj, cap, this->desc.down_off(),
                                   n + "feed_forward.w2.weight", D, I);
                const size_t slice = this->desc.up_gate_slice_bytes();
                for (int g = 0; g < 2; g++) {
                    qmat& m = g == 0 ? w.w3 : w.w1;
                    m = lfm3_view_ptr(proj, this->desc.upgate_off() + static_cast<size_t>(g) * slice, I, D);
                    m.slice_rb = lfm3_desc::UP_GATE_SLICE_ROWS / QB_ROWS;
                    m.slice_stride = 2 * slice;
                }
                w.w2 = lfm3_view_ptr(proj, this->desc.down_off(), D, I);

                if (w.is_attn()) {
                    lfm3_load_into_raw(reader, proj, cap, this->desc.q_off(), n + "self_attn.q_proj.weight", DQ, D);
                    lfm3_load_into_raw(reader, proj, cap, this->desc.k_off(), n + "self_attn.k_proj.weight", DK, D);
                    lfm3_load_into_raw(reader, proj, cap, this->desc.v_off(), n + "self_attn.v_proj.weight", DK, D);
                    lfm3_load_into_raw(reader, proj, cap, this->desc.slot1_off(), n + "self_attn.o_proj.weight", D, DQ);
                    w.q_proj = lfm3_view_ptr(proj, this->desc.q_off(), DQ, D);
                    w.k_proj = lfm3_view_ptr(proj, this->desc.k_off(), DK, D);
                    w.v_proj = lfm3_view_ptr(proj, this->desc.v_off(), DK, D);
                    w.o_proj = lfm3_view_ptr(proj, this->desc.slot1_off(), D, DQ);
                    lfm3_load_bf16_raw(reader, w.q_norm, n + "self_attn.q_norm.weight", this->desc.DH);
                    lfm3_load_bf16_raw(reader, w.k_norm, n + "self_attn.k_norm.weight", this->desc.DH);
                    lfm3_load_bf16_raw(reader, w.gate_proj, n + "self_attn.gate_proj.weight", static_cast<size_t>(this->desc.num_heads) * D);
                } else {
                    lfm3_load_into_raw(reader, proj, cap, this->desc.slot0_off(), n + "conv.in_proj.weight", 3 * D, D);
                    lfm3_load_into_raw(reader, proj, cap, this->desc.slot1_off(), n + "conv.out_proj.weight", D, D);
                    w.conv_in = lfm3_view_ptr(proj, this->desc.slot0_off(), 3 * D, D);
                    w.conv_out = lfm3_view_ptr(proj, this->desc.slot1_off(), D, D);
                    lfm3_load_bf16_raw(reader, w.conv_taps, n + "conv.conv.weight", static_cast<size_t>(D) * this->desc.conv_kernel);
                    w.conv_taps_kd.resize(static_cast<size_t>(this->desc.conv_kernel) * D);
                    const uint16_t* src_t = u16p(w.conv_taps.data());
                    for (uint32_t tk = 0; tk < this->desc.conv_kernel; tk++) {
                        for (int td = 0; td < D; td++) {
                            w.conv_taps_kd[static_cast<size_t>(tk) * D + td] = src_t[static_cast<size_t>(td) * this->desc.conv_kernel + tk];
                        }
                    }
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (first_err.empty()) first_err = e.what();
            }
        }
        if (!first_err.empty()) throw std::runtime_error(first_err);
        for (uint32_t i = 0; i < this->desc.num_hidden_layers; i++) {
            if (st.layer_proj_bo[i].valid()) st.layer_proj_bo[i].sync_to_device();
            else this->sync_proj(this->layers[i].proj);
        }
    } else {
        for (uint32_t i = 0; i < this->desc.num_hidden_layers; i++) {
            lfm3_layer_weights& w = this->layers[i];
            auto& pbo = st.layer_proj_bo[i];
            const std::string n = "model.layers." + std::to_string(i) + ".";
            lfm3_load_bf16(q4nx, w.operator_norm, n + "operator_norm.weight", D);
            lfm3_load_bf16(q4nx, w.post_operator_norm, n + "post_operator_norm.weight", D);
            lfm3_load_bf16(q4nx, w.ffn_norm, n + "ffn_norm.weight", D);
            lfm3_load_bf16(q4nx, w.post_ffn_norm, n + "post_ffn_norm.weight", D);

            uint8_t* proj = pbo.valid() ? pbo.ptr : reinterpret_cast<uint8_t*>(w.proj.data());
            const size_t cap = pbo.valid() ? pbo.bytes : w.proj.size();
            lfm3_load_up_gate(q4nx, this->desc, proj + this->desc.upgate_off(), n + "feed_forward.w3.weight", n + "feed_forward.w1.weight");
            lfm3_load_into(q4nx, proj + this->desc.down_off(), cap - this->desc.down_off(), n + "feed_forward.w2.weight", D, I);
            const size_t slice = this->desc.up_gate_slice_bytes();
            for (int g = 0; g < 2; g++) {
                qmat& m = g == 0 ? w.w3 : w.w1;
                m = lfm3_view_ptr(proj, this->desc.upgate_off() + static_cast<size_t>(g) * slice, I, D);
                m.slice_rb = lfm3_desc::UP_GATE_SLICE_ROWS / QB_ROWS;
                m.slice_stride = 2 * slice;
            }
            w.w2 = lfm3_view_ptr(proj, this->desc.down_off(), D, I);

            if (w.is_attn()) {
                lfm3_load_into(q4nx, proj + this->desc.q_off(), cap - this->desc.q_off(), n + "self_attn.q_proj.weight", DQ, D);
                lfm3_load_into(q4nx, proj + this->desc.k_off(), cap - this->desc.k_off(), n + "self_attn.k_proj.weight", DK, D);
                lfm3_load_into(q4nx, proj + this->desc.v_off(), cap - this->desc.v_off(), n + "self_attn.v_proj.weight", DK, D);
                lfm3_load_into(q4nx, proj + this->desc.slot1_off(), cap - this->desc.slot1_off(), n + "self_attn.o_proj.weight", D, DQ);
                w.q_proj = lfm3_view_ptr(proj, this->desc.q_off(), DQ, D);
                w.k_proj = lfm3_view_ptr(proj, this->desc.k_off(), DK, D);
                w.v_proj = lfm3_view_ptr(proj, this->desc.v_off(), DK, D);
                w.o_proj = lfm3_view_ptr(proj, this->desc.slot1_off(), D, DQ);
                lfm3_load_bf16(q4nx, w.q_norm, n + "self_attn.q_norm.weight", this->desc.DH);
                lfm3_load_bf16(q4nx, w.k_norm, n + "self_attn.k_norm.weight", this->desc.DH);
                lfm3_load_bf16(q4nx, w.gate_proj, n + "self_attn.gate_proj.weight", static_cast<size_t>(this->desc.num_heads) * D);
            } else {
                lfm3_load_into(q4nx, proj + this->desc.slot0_off(), cap, n + "conv.in_proj.weight", 3 * D, D);
                lfm3_load_into(q4nx, proj + this->desc.slot1_off(), cap - this->desc.slot1_off(), n + "conv.out_proj.weight", D, D);
                w.conv_in = lfm3_view_ptr(proj, this->desc.slot0_off(), 3 * D, D);
                w.conv_out = lfm3_view_ptr(proj, this->desc.slot1_off(), D, D);
                lfm3_load_bf16(q4nx, w.conv_taps, n + "conv.conv.weight", static_cast<size_t>(D) * this->desc.conv_kernel);
                w.conv_taps_kd.resize(static_cast<size_t>(this->desc.conv_kernel) * D);
                const uint16_t* src_t = u16p(w.conv_taps.data());
                for (uint32_t tk = 0; tk < this->desc.conv_kernel; tk++) {
                    for (int td = 0; td < D; td++) {
                        w.conv_taps_kd[static_cast<size_t>(tk) * D + td] = src_t[static_cast<size_t>(td) * this->desc.conv_kernel + tk];
                    }
                }
            }
            if (pbo.valid()) pbo.sync_to_device();
            else this->sync_proj(w.proj);
        }
    }

    const flm::q4nx::MappedQ4nxReader* mm_reader = use_mmap ? &reader : nullptr;
    const bool has_vis = st.vision_encoder.try_load(q4nx, this->config._json_config, D, mm_reader);
    const bool has_aud = st.audio_encoder.try_load(q4nx, this->config._json_config, D, mm_reader);
    reader.close();
    if (has_vis) {
        header_print("FLM", "lfm3 vision encoder loaded (" +
                     std::to_string(st.vision_encoder.cfg.num_hidden_layers) + " layers, D=" +
                     std::to_string(st.vision_encoder.cfg.hidden_size) + ")");
    }
    if (has_aud) {
        header_print("FLM", "lfm3 audio encoder loaded (" +
                     std::to_string(st.audio_encoder.cfg.num_hidden_layers) + " layers, D=" +
                     std::to_string(st.audio_encoder.cfg.hidden_size) + ", swa=" +
                     std::to_string(st.audio_encoder.cfg.sliding_window) + ")");
    }
    this->weights_loaded = true;
    if (this->decode_npu) this->build_decode_weights();
    this->clear_context();

    const auto draft = this->config.get<std::string>("draft_model_path", {});
    if (!draft.empty()) {
        this->load_dspark(draft);
    } else if (!this->config.model_path.empty()) {
        const auto package = std::filesystem::path(this->config.model_path);
        std::error_code ec;
        if (std::filesystem::exists(package / "dspark_weight.q4nx", ec)) {
            this->load_dspark(package.string());
        }
    }
}

buffer<bf16> lfm3_npu::Impl::_aie2_run(const int* ids, int n, bool want_logits) {
    if (!this->weights_loaded) throw std::runtime_error("lfm3_npu: weights are not loaded");
    if (!ids || n <= 0) throw std::runtime_error("lfm3_npu: empty run");
    auto& scratch = this->aie2->scratch;
    const int D = this->desc.D;
    this->_aie2_prefetch_embed_tokens(ids, static_cast<size_t>(n));
    const size_t nd = static_cast<size_t>(n) * D;
    if (scratch.emb_x.size() < nd) scratch.emb_x.resize(nd);
    for (int t = 0; t < n; t++) {
        this->_aie2_copy_embed_row(ids[t], &scratch.emb_x[static_cast<size_t>(t) * D]);
    }
    return aie2_state::run_embeds(*this, scratch.emb_x.data(), n, want_logits);
}

buffer<bf16> lfm3_npu::Impl::_aie2_prefill(std::vector<int>& ids, void* payload) {
    if (ids.empty()) throw std::runtime_error("lfm3_npu: empty prefill");
    if (!this->weights_loaded) throw std::runtime_error("lfm3_npu: weights are not loaded");
    if (this->ctx < 0 || static_cast<uint64_t>(this->ctx) + static_cast<uint64_t>(ids.size()) > this->MAX_L) {
        throw std::runtime_error("lfm3_npu: context would exceed MAX_L (" + std::to_string(this->MAX_L) + ")");
    }
    this->ensure_conv_host();
    this->kv_to_host();

    const flm::lfm3::MultimodalPayload* mm = nullptr;
    if (payload != nullptr) {
        const auto* candidate = static_cast<const flm::lfm3::MultimodalPayload*>(payload);
        if (candidate->magic != flm::lfm3::MultimodalPayload::kMagic) {
            throw std::runtime_error("lfm3_npu: invalid multimodal payload magic");
        }
        if (!candidate->images.empty() || !candidate->audios.empty()) {
            mm = candidate;
        }
    }

    if (!mm && this->pctx && static_cast<int>(ids.size()) >= this->npu_prefill_min) {
        return this->prefill_npu(ids);
    }

    auto& st = *this->aie2;
    const auto t_prefill = std::chrono::steady_clock::now();
    if (st.runner) {
        st.runner->begin_prefill();
    }

    const int total = static_cast<int>(ids.size());
    buffer<bf16> logits;
    double vision_ms = 0.0;
    double audio_ms = 0.0;
    int vision_tokens = 0;
    int audio_tokens = 0;

    if (mm) {
        if (!mm->images.empty() && !mm->audios.empty() && mm->image_token_id == mm->audio_token_id) {
            throw std::runtime_error("lfm3_npu: image_token_id and audio_token_id must be distinct");
        }
        if (!mm->images.empty() && !st.vision_encoder.loaded) {
            throw std::runtime_error("lfm3_npu: image input provided but vision encoder weights are not loaded");
        }
        if (!mm->audios.empty() && !st.audio_encoder.loaded) {
            throw std::runtime_error("lfm3_npu: audio input provided but audio encoder weights are not loaded");
        }

        const int D = this->desc.D;
        const int mm_min = st.runner ? st.runner->prefill_min() : 96;
        const flm::lfm3::Q4LinearFn q4_fn = [this, mm_min](uint16_t* y, int ldy, const flm::q4nx::qmat& W,
                                                            const uint16_t* x, int ldx, int n, const char* tag) {
            aie2_state::linear_proj_min(*this, y, ldy, W, x, ldx, n, tag, mm_min);
        };
        const flm::lfm3::Bf16LinearFn bf16_fn = [this, mm_min](uint16_t* y, int ldy, const uint16_t* W, int out_d,
                                                                int in_d, const uint16_t* x, int ldx, int n, const char* tag) {
            aie2_state::dense_bf16_proj(*this, y, ldy, W, out_d, in_d, x, ldx, n, tag, mm_min);
        };
        const flm::lfm3::ShareAFn share_a_fn = [&st](const uint16_t* x, int M, int K, int ldx) -> std::shared_ptr<void> {
            if (!st.runner) return {};
            return std::make_shared<flm::aie2::GemmEngine::SharedAGuard>(st.runner->share_input_a(x, M, K, ldx));
        };

        std::vector<uint16_t> img_embeds;
        if (!mm->images.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            for (const auto& img : mm->images) {
                auto emb = st.vision_encoder.encode_image(img, q4_fn, bf16_fn, share_a_fn);
                const int n_tok = static_cast<int>(emb.size() / static_cast<size_t>(D));
                if (img.num_soft_tokens > 0 && n_tok != img.num_soft_tokens) {
                    throw std::runtime_error("lfm3_npu: vision soft token count mismatch (" +
                                             std::to_string(n_tok) + " != " + std::to_string(img.num_soft_tokens) + ")");
                }
                vision_tokens += n_tok;
                img_embeds.insert(img_embeds.end(), emb.begin(), emb.end());
            }
            vision_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        std::vector<uint16_t> aud_embeds;
        if (!mm->audios.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            for (const auto& clip : mm->audios) {
                auto emb = st.audio_encoder.encode_audio(clip, q4_fn, bf16_fn, share_a_fn);
                const int n_tok = static_cast<int>(emb.size() / static_cast<size_t>(D));
                if (clip.num_soft_tokens > 0 && n_tok != clip.num_soft_tokens) {
                    throw std::runtime_error("lfm3_npu: audio soft token count mismatch (" +
                                             std::to_string(n_tok) + " != " + std::to_string(clip.num_soft_tokens) + ")");
                }
                audio_tokens += n_tok;
                aud_embeds.insert(aud_embeds.end(), emb.begin(), emb.end());
            }
            audio_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        int found_img = 0;
        int found_aud = 0;
        for (int id : ids) {
            if (!mm->images.empty() && id == mm->image_token_id) ++found_img;
            if (!mm->audios.empty() && id == mm->audio_token_id) ++found_aud;
        }
        if (found_img != vision_tokens) {
            throw std::runtime_error("lfm3_npu: image placeholder count (" + std::to_string(found_img) +
                                     ") != encoded image embeddings (" + std::to_string(vision_tokens) + ")");
        }
        if (found_aud != audio_tokens) {
            throw std::runtime_error("lfm3_npu: audio placeholder count (" + std::to_string(found_aud) +
                                     ") != encoded audio embeddings (" + std::to_string(audio_tokens) + ")");
        }

        std::vector<uint16_t> x_all(static_cast<size_t>(total) * D);
        this->_aie2_prefetch_embed_tokens(ids.data(), static_cast<size_t>(total));
        int img_cursor = 0;
        int aud_cursor = 0;
        for (int t = 0; t < total; ++t) {
            uint16_t* dst = &x_all[static_cast<size_t>(t) * D];
            if (!mm->images.empty() && ids[static_cast<size_t>(t)] == mm->image_token_id) {
                std::memcpy(dst, &img_embeds[static_cast<size_t>(img_cursor++) * D], static_cast<size_t>(D) * sizeof(uint16_t));
            } else if (!mm->audios.empty() && ids[static_cast<size_t>(t)] == mm->audio_token_id) {
                std::memcpy(dst, &aud_embeds[static_cast<size_t>(aud_cursor++) * D], static_cast<size_t>(D) * sizeof(uint16_t));
            } else {
                this->_aie2_copy_embed_row(ids[static_cast<size_t>(t)], dst);
            }
        }

        constexpr int AIE2_CHUNK = 4096;
        for (int begin = 0; begin < total; begin += AIE2_CHUNK) {
            const int n = std::min(AIE2_CHUNK, total - begin);
            const bool last = (begin + n == total);
            buffer<bf16> r = aie2_state::run_embeds(*this, x_all.data() + static_cast<size_t>(begin) * D, n, last);
            if (last) logits = std::move(r);
        }
    } else {
        constexpr int AIE2_CHUNK = 4096;
        for (int begin = 0; begin < total; begin += AIE2_CHUNK) {
            const int n = std::min(AIE2_CHUNK, total - begin);
            const bool last = begin + n == total;
            buffer<bf16> r = this->_aie2_run(ids.data() + begin, n, last);
            if (last) logits = std::move(r);
        }
    }

    if (st.runner && st.runner->ready()) {
        const auto stats = st.runner->gemm_engine()->stats_snapshot();
        if (st.runner->verify_enabled() && st.runner->verified_count() > 0) {
            std::fprintf(stderr, "[aie2-verify] summary: projections=%llu worst_cosine=%.8f\n",
                         static_cast<unsigned long long>(st.runner->verified_count()),
                         st.runner->worst_cosine());
        }
        if (st.runner->profile_enabled() && stats.calls > 0) {
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill).count();
            const double gflops = stats.total_ms > 0.0 ? (stats.total_flops / (stats.total_ms * 1e-3) / 1e9) : 0.0;
            std::fprintf(stderr,
                         "[aie2-profile] tokens=%d prefill_ms=%.1f npu_calls=%llu dispatches=%llu "
                         "npu_ms=%.1f (wait=%.1f prep=%.1f) effective_gflops=%.1f",
                         total, wall_ms,
                         static_cast<unsigned long long>(stats.calls),
                         static_cast<unsigned long long>(stats.dispatches),
                         stats.total_ms, stats.wait_ms, stats.prep_ms, gflops);
            if (vision_tokens > 0 || audio_tokens > 0) {
                std::fprintf(stderr, " vision_tok=%d vision_ms=%.1f audio_tok=%d audio_ms=%.1f",
                             vision_tokens, vision_ms, audio_tokens, audio_ms);
            }
            std::fprintf(stderr, "\n");
        }
        std::fflush(stderr);
    }
    return logits;
}

void lfm3_npu::Impl::_aie2_host_kv_zero(size_t from, size_t to) {
    flm::q4nx::host_kv_zero(this->kv_cache, this->kv_layout(), from, to, &this->attn_mask);
}

int lfm3_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from) {
    header_print_r("FLM", "Reading state at context length " + std::to_string(this->ctx) + ", K/V rows from " + std::to_string(kv_from));
    this->ensure_conv_host();
    const int length = flm::q4nx::host_kv_read(state, this->kv_cache, this->kv_layout(), this->ctx, kv_from, -1, &this->attn_mask);
    if (length < 0) return -1;
    for (uint32_t i = 0; i < this->desc.num_hidden_layers; i++) {
        if (this->attn_mask[i]) continue;
        const buffer<bf16>& hist = this->conv_hist[this->conv_index[i]];
        state.state[i] = buffer<bf16>(hist.size());
        std::memcpy(state.state[i].data(), hist.data(), hist.size() * sizeof(bf16));
    }
    if (this->spec) this->save_dspark_taps(state);
    return length;
}

int lfm3_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state) {
    const int length = flm::q4nx::host_kv_write(state, this->kv_cache, this->kv_layout(), this->MAX_L, &this->attn_mask);
    if (length >= 0) this->restore_dspark_taps(state);
    return length;
}

int lfm3_npu::Impl::_aie2_write_state(const hybrid_engine_state& state) {
    bool ok = state.state.size() == this->kv_cache.size();
    for (uint32_t i = 0; ok && i < this->desc.num_hidden_layers; i++) {
        if (!this->attn_mask[i] && state.state[i].size() != this->conv_hist[this->conv_index[i]].size()) ok = false;
    }
    const int length = ok ? flm::q4nx::host_kv_write(state, this->kv_cache, this->kv_layout(), this->MAX_L, &this->attn_mask) : -1;
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    for (uint32_t i = 0; i < this->desc.num_hidden_layers; i++) {
        if (this->attn_mask[i]) continue;
        buffer<bf16>& hist = this->conv_hist[this->conv_index[i]];
        std::memcpy(hist.data(), state.state[i].data(), hist.size() * sizeof(bf16));
    }
    this->conv_state = conv_where::host;
    flm::q4nx::host_kv_zero(this->kv_cache, this->kv_layout(), static_cast<size_t>(length), this->dirty_rows, &this->attn_mask);
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    this->restore_dspark_taps(state);
    return length;
}

void lfm3_npu::Impl::_aie2_register(const void* owner) {
    std::lock_guard<std::mutex> lock(g_lfm3_live_mtx);
    g_lfm3_live_flushers[owner] = [impl = this]() {
        if (impl && impl->aie2 && impl->aie2->runner) {
            impl->aie2->runner->flush_profile();
        }
    };
}

void lfm3_npu::Impl::_aie2_unregister(const void* owner) {
    std::lock_guard<std::mutex> lock(g_lfm3_live_mtx);
    g_lfm3_live_flushers.erase(owner);
}

extern "C" FLM_AIE2_EXPORT void lfm3_npu_flush_profile(void* engine) {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_lfm3_live_mtx);
    auto it = g_lfm3_live_flushers.find(engine);
    if (it != g_lfm3_live_flushers.end() && it->second) {
        it->second();
    }
}
