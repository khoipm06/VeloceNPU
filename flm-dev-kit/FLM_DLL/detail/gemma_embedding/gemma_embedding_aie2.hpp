// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for gemma_embedding.
// Kept header-only because upstream gemma_embedding_detail.hpp pulls in
// non-inline sequence helpers from gemma_embedding_sequences.hpp.

#ifndef __GEMMA_EMBEDDING_AIE2_HPP__
#define __GEMMA_EMBEDDING_AIE2_HPP__

#include "gemma_embedding_detail.hpp"
#include "modules/aie2_q4nx_host.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct gemma_embedding::Impl::aie2_state {
    uint32_t vocab_size = 0;
    std::unique_ptr<flm::q4nx::Aie2LinearRunner> runner;
    flm::q4nx::MappedEmbedding mapped_embedding;
    std::vector<float> rope_cos_local;
    std::vector<float> rope_sin_local;
    std::vector<float> rope_cos_global;
    std::vector<float> rope_sin_global;
    int rope_cached_L = 0;

    static inline bf16 gelu_tanh_bf16_clamped(bf16 x_bf16) {
        const float x = static_cast<float>(x_bf16);
        if (x <= -10.0f) return bf16(0.0f);
        if (x >= 10.0f) return x_bf16;
        constexpr float kSqrt2OverPi = 0.7978845608f;
        const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
        return bf16(0.5f * x * (1.0f + std::tanh(inner)));
    }
};

inline bool gemma_embedding::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance)
{
    if (this->npu == nullptr || this->npu->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& s = *this->aie2;
    s.vocab_size = static_cast<uint32_t>(config.get("vocab_size"));

    this->gemm_app_manager = nullptr;
    this->full_attn_app_manager = nullptr;
    this->window_attn_app_manager = nullptr;
    this->mv_app_manager = nullptr;

    this->input_layernorm_weights.resize(num_hidden_layers);
    this->post_attention_layernorm_weights.resize(num_hidden_layers);
    this->pre_feedforward_layernorm_weights.resize(num_hidden_layers);
    this->post_feedforward_layernorm_weights.resize(num_hidden_layers);
    this->q_norm_weights.resize(num_hidden_layers);
    this->k_norm_weights.resize(num_hidden_layers);
    this->proj_weights.resize(num_hidden_layers);
    this->kv_caches.resize(num_hidden_layers);
    this->norm_weights = buffer<bf16>(D);
    this->final_tokens_buffer = buffer<bf16>(D);

    for (int i = 0; i < num_hidden_layers; i++) {
        this->input_layernorm_weights[i] = buffer<bf16>(D);
        this->post_attention_layernorm_weights[i] = buffer<bf16>(D);
        this->pre_feedforward_layernorm_weights[i] = buffer<bf16>(D);
        this->post_feedforward_layernorm_weights[i] = buffer<bf16>(D);
        this->q_norm_weights[i] = buffer<bf16>(DH);
        this->k_norm_weights[i] = buffer<bf16>(DH);
        this->proj_weights[i] = buffer<bf16>(total_proj_weights);
    }

    this->buf_q = buffer<bf16>(MAX_L * DQ);
    this->buf_k = buffer<bf16>(MAX_L * DK);
    this->buf_v = buffer<bf16>(MAX_L * DV);
    this->buf_up_gate = buffer<bf16>(2 * MAX_L * intermediate_size);
    this->buf_down = buffer<bf16>(MAX_L * intermediate_size);
    this->buf_x = buffer<bf16>(MAX_L * D);
    this->buf_attn_out = buffer<bf16>(MAX_L * DQ);
    this->buf_pooling_out = buffer<bf16>(D);
    this->dense_1_weights = buffer<bf16>(dense_intermediate_size * D);
    this->dense_2_weights = buffer<bf16>(dense_intermediate_size * D);
    this->buf_dense_1_out = buffer<bf16>(dense_intermediate_size);

    this->residual_buffer = buffer<bf16>(MAX_L * D);
    this->hidden_states_buffer = buffer<bf16>(MAX_L * D);

    this->tensor_residual.assign(residual_buffer, D, 0);
    this->tensor_hidden_states.assign(hidden_states_buffer, D, 0);
    this->tensor_q.assign(buf_q, DQ, 0);
    this->tensor_k.assign(buf_k, DK, 0);
    this->tensor_v.assign(buf_v, DV, 0);
    this->tensor_up_gate.assign(buf_up_gate, intermediate_size, 0);
    this->tensor_down.assign(buf_down, intermediate_size, 0);
    this->tensor_x.assign(buf_x, D, 0);
    this->tensor_attn_out.assign(buf_attn_out, DQ, 0);

    s.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    // Conserve amdxdna hw_context slots when co-loaded with a chat model:
    // largest transformer projections have K <= 1152 and N <= 2304, so 2 overlays
    // (128x512x512 + 256x512x2048) leave 4 slots for a co-loaded chat engine.
    s.runner->init(
        npu_instance,
        this->config.exec_path,
        "gemma_embedding",
        32,
        intermediate_size,
        2 * intermediate_size,
        "host fallback: AIE2 (NPU1) detected, using AVX-512 BF16 matmul below min_tokens",
        false);
    return true;
}

inline void gemma_embedding::Impl::_aie2_ensure_rope_tables(int L)
{
    auto& s = *this->aie2;
    if (L <= s.rope_cached_L) return;
    constexpr int half = DH / 2;
    s.rope_cos_local.resize(static_cast<size_t>(L) * half);
    s.rope_sin_local.resize(static_cast<size_t>(L) * half);
    s.rope_cos_global.resize(static_cast<size_t>(L) * half);
    s.rope_sin_global.resize(static_cast<size_t>(L) * half);
    for (int pos = s.rope_cached_L; pos < L; ++pos) {
        const size_t off = static_cast<size_t>(pos) * half;
        for (int j = 0; j < half; ++j) {
            s.rope_cos_local[off + j] = std::cos(inv_freq_local[j] * pos);
            s.rope_sin_local[off + j] = std::sin(inv_freq_local[j] * pos);
            s.rope_cos_global[off + j] = std::cos(inv_freq[j] * pos);
            s.rope_sin_global[off + j] = std::sin(inv_freq[j] * pos);
        }
    }
    s.rope_cached_L = L;
}

inline void gemma_embedding::Impl::_aie2_load_weights(Q4NX& q4nx)
{
    auto& s = *this->aie2;
    LOG_VERBOSE(1, "Loading embedding weights");
    bool emb_mapped = false;
    if (q4nx.has_tensor("embed_tokens.weight")) {
        const auto meta = q4nx.get_tensor_metadata("embed_tokens.weight");
        const size_t expected = static_cast<size_t>(s.vocab_size) * static_cast<size_t>(D) * sizeof(uint16_t);
        if (meta.dtype == "BF16" && meta.offsets.size() >= 2 &&
            meta.offsets[1] >= meta.offsets[0] &&
            (meta.offsets[1] - meta.offsets[0]) == expected) {
            emb_mapped = s.mapped_embedding.open(
                utils::path_join(this->model_path, "model.q4nx"),
                meta.offsets[0], static_cast<int>(s.vocab_size), D);
        }
    }
    if (!emb_mapped) {
        this->embedding = std::make_unique<Embedding>(s.vocab_size, D);
        this->embedding->init_weights(&q4nx, "embed_tokens");
    }

    q4nx.load_weights(this->norm_weights, "norm.weight");
    q4nx.load_weights(this->dense_1_weights, "dense_2.weight");
    q4nx.load_weights(this->dense_2_weights, "dense_3.weight");

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++) {
        load_all_proj_weights(this->proj_weights[layer_idx], q4nx, layer_idx);
        q4nx.load_weights(this->input_layernorm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".input_layernorm.weight");
        q4nx.load_weights(this->post_attention_layernorm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".post_attention_layernorm.weight");
        q4nx.load_weights(this->pre_feedforward_layernorm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".pre_feedforward_layernorm.weight");
        q4nx.load_weights(this->post_feedforward_layernorm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".post_feedforward_layernorm.weight");
        q4nx.load_weights(this->q_norm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".self_attn.q_norm.weight");
        q4nx.load_weights(this->k_norm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".self_attn.k_norm.weight");
    }
}

inline buffer<bf16> gemma_embedding::Impl::_aie2_embed(std::vector<int>& tokens)
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    int L = static_cast<int>(tokens.size());
    if (L <= 0) {
        this->final_tokens_buffer.memset((bf16)0.0f);
        return this->final_tokens_buffer;
    }
    if (L > MAX_L) {
        header_print("Error", "Sequence length is too long! Clamping to MAX_L.");
        L = MAX_L;
    }

    s.runner->begin_prefill();
    this->_aie2_ensure_rope_tables(L);
    if (s.mapped_embedding.valid()) {
        s.mapped_embedding.prefetch_tokens(tokens.data(), static_cast<size_t>(L));
    }
    for (int l = 0; l < L; l++) {
        if (tokens[l] < 0 || static_cast<uint32_t>(tokens[l]) >= s.vocab_size) {
            throw std::runtime_error("gemma_embedding: token id out of range");
        }
        if (s.mapped_embedding.valid()) {
            s.mapped_embedding.lookup(tokens[l], u16p(this->tensor_residual[l].data()));
        } else {
            this->embedding->forward(tokens[l], this->tensor_residual[l]);
        }
    }

    constexpr float kAttnScale = 0.0625f;
    constexpr int kSlidingRadius = 256;
    constexpr int QKV_N = DQ + DK + DV;
    constexpr int half_dh = DH / 2;
    const size_t off_o = static_cast<size_t>(QKV_N) * D;
    const size_t off_ug = static_cast<size_t>(QKV_N + D) * D;
    const size_t off_down = static_cast<size_t>(QKV_N + D + 2 * intermediate_size) * D;

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++) {
        const uint16_t* w_base = u16p(this->proj_weights[layer_idx].data());
        #pragma omp parallel for if(L >= 16) num_threads(host_threads()) schedule(static)
        for (int l = 0; l < L; l++) {
            apply_rms_norm(this->tensor_x[l], this->tensor_residual[l], this->input_layernorm_weights[layer_idx]);
        }

        s.runner->linear_bf16(
            u16p(this->buf_up_gate.data()), QKV_N,
            w_base, D,
            u16p(this->buf_x.data()), D,
            L, D, QKV_N, "qkv_proj");

        const uint16_t* qkv_ptr = u16p(this->buf_up_gate.data());
        uint16_t* q_ptr = u16p(this->buf_q.data());
        uint16_t* k_ptr = u16p(this->buf_k.data());
        uint16_t* v_ptr = u16p(this->buf_v.data());
        const bool sliding = is_sliding_window(layer_idx);
        const float* cos_tbl = sliding ? s.rope_cos_local.data() : s.rope_cos_global.data();
        const float* sin_tbl = sliding ? s.rope_sin_local.data() : s.rope_sin_global.data();
        #pragma omp parallel for if(L >= 8) num_threads(host_threads()) schedule(static)
        for (int i = 0; i < L; i++) {
            const uint16_t* row = qkv_ptr + static_cast<size_t>(i) * QKV_N;
            uint16_t* q_row = q_ptr + static_cast<size_t>(i) * DQ;
            uint16_t* k_row = k_ptr + static_cast<size_t>(i) * DK;
            uint16_t* v_row = v_ptr + static_cast<size_t>(i) * DV;
            std::memcpy(q_row, row, static_cast<size_t>(DQ) * sizeof(uint16_t));
            std::memcpy(k_row, row + DQ, static_cast<size_t>(DK) * sizeof(uint16_t));
            std::memcpy(v_row, row + DQ + DK, static_cast<size_t>(DV) * sizeof(uint16_t));

            const float* cosv = cos_tbl + static_cast<size_t>(i) * half_dh;
            const float* sinv = sin_tbl + static_cast<size_t>(i) * half_dh;
            auto rotate_head = [&](bf16* head_ptr, buffer<bf16>& norm_w) {
                buffer<bf16> hv(head_ptr, DH);
                apply_rms_norm(hv, hv, norm_w);
                for (int d = 0; d < half_dh; d += 8) {
                    __m256 L_v = bf16o_fp32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(head_ptr + d)));
                    __m256 R_v = bf16o_fp32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(head_ptr + d + half_dh)));
                    __m256 C_v = _mm256_loadu_ps(cosv + d);
                    __m256 S_v = _mm256_loadu_ps(sinv + d);
                    __m256 newL = _mm256_sub_ps(_mm256_mul_ps(L_v, C_v), _mm256_mul_ps(R_v, S_v));
                    __m256 newR = _mm256_add_ps(_mm256_mul_ps(L_v, S_v), _mm256_mul_ps(R_v, C_v));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(head_ptr + d), f32o_bf16(newL));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(head_ptr + d + half_dh), f32o_bf16(newR));
                }
            };
            for (int h = 0; h < num_attention_heads; ++h) {
                rotate_head(this->buf_q.data() + static_cast<size_t>(i) * DQ + static_cast<size_t>(h) * DH,
                            this->q_norm_weights[layer_idx]);
            }
            for (int h = 0; h < num_key_value_heads; ++h) {
                rotate_head(this->buf_k.data() + static_cast<size_t>(i) * DK + static_cast<size_t>(h) * DH,
                            this->k_norm_weights[layer_idx]);
            }
        }

        const int radius = sliding ? kSlidingRadius : 0;
        gqa_bidirectional_attention_host(
            u16p(this->buf_attn_out.data()),
            u16p(this->buf_q.data()),
            u16p(this->buf_k.data()),
            u16p(this->buf_v.data()),
            L, num_attention_heads, num_key_value_heads, DH, kAttnScale, radius);

        s.runner->linear_bf16(u16p(this->buf_q.data()), D, w_base + off_o, DQ, u16p(this->buf_attn_out.data()), DQ, L, DQ, D, "o_proj");

        #pragma omp parallel for if(L >= 16) num_threads(host_threads()) schedule(static)
        for (int i = 0; i < L; i++) {
            apply_rms_norm(this->tensor_hidden_states[i], this->tensor_q[i], this->post_attention_layernorm_weights[layer_idx]);
            residual_add(this->tensor_residual[i], this->tensor_hidden_states[i], this->tensor_residual[i]);
            apply_rms_norm(this->tensor_x[i], this->tensor_residual[i], this->pre_feedforward_layernorm_weights[layer_idx]);
        }

        s.runner->linear_bf16(u16p(this->buf_up_gate.data()), 2 * intermediate_size, w_base + off_ug, D, u16p(this->buf_x.data()), D, L, D, 2 * intermediate_size, "up_gate_proj");
        #pragma omp parallel for if(L >= 16) num_threads(host_threads()) schedule(static)
        for (int i = 0; i < L; i++) {
            const bf16* row = this->buf_up_gate.data() + static_cast<size_t>(i) * intermediate_size * 2;
            const bf16* up = row;
            const bf16* gate = row + intermediate_size;
            bf16* out = this->buf_down.data() + static_cast<size_t>(i) * intermediate_size;
            for (int j = 0; j < intermediate_size; j++) {
                out[j] = aie2_state::gelu_tanh_bf16_clamped(gate[j]) * up[j];
            }
        }
        s.runner->linear_bf16(u16p(this->buf_q.data()), D, w_base + off_down, intermediate_size, u16p(this->buf_down.data()), intermediate_size, L, intermediate_size, D, "down_proj");

        #pragma omp parallel for if(L >= 16) num_threads(host_threads()) schedule(static)
        for (int i = 0; i < L; i++) {
            apply_rms_norm(this->tensor_hidden_states[i], this->tensor_q[i], this->post_feedforward_layernorm_weights[layer_idx]);
            residual_add(this->tensor_residual[i], this->tensor_hidden_states[i], this->tensor_residual[i]);
        }
    }

    #pragma omp parallel for if(L >= 16) num_threads(host_threads()) schedule(static)
    for (int i = 0; i < L; i++) {
        apply_rms_norm(this->tensor_residual[i], this->tensor_residual[i], this->norm_weights);
    }
    pooling_mean(this->buf_pooling_out, this->residual_buffer, L, D);
    s.runner->linear_bf16(u16p(this->buf_dense_1_out.data()), dense_intermediate_size,
                          u16p(this->dense_1_weights.data()), D,
                          u16p(this->buf_pooling_out.data()), D, 1, D, dense_intermediate_size, "dense_1");
    s.runner->linear_bf16(u16p(this->buf_pooling_out.data()), D,
                          u16p(this->dense_2_weights.data()), dense_intermediate_size,
                          u16p(this->buf_dense_1_out.data()), dense_intermediate_size, 1, dense_intermediate_size, D, "dense_2");
    l2_norm(this->final_tokens_buffer, this->buf_pooling_out);
    s.runner->end_prefill(L, "gemma_embedding");
    return this->final_tokens_buffer;
}

#endif
