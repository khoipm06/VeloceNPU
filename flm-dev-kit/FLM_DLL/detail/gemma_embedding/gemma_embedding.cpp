// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "gemma_embedding_detail.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include "metrices.hpp"

extern "C" int flm_gemma_embedding_max_input_tokens() noexcept {
    return MAX_L;
}

// A dispatch that did not complete leaves its output BO holding stale data;
// pooling that would return a plausible-looking but wrong vector with no error.
static void require_completed(ert_cmd_state st, const char* what, int layer_idx) {
    if (st == ERT_CMD_STATE_COMPLETED) return;
    throw std::runtime_error(
        std::string("gemma_embedding::embed: ") + what + " dispatch state " +
        std::to_string((int)st) + " at layer " + std::to_string(layer_idx));
}

gemma_embedding::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance)
    : config(config), npu(npu_instance){

    this->model_path = config.model_path;
    this->vocab_size = static_cast<uint32_t>(config.get("vocab_size"));
    this->is_aie2 = (this->npu != nullptr && this->npu->get_device_gen() == npu_device::device_npu1);
    if (!this->is_aie2) {
        this->embedding = std::make_unique<Embedding>(this->vocab_size, config.get("hidden_size"));
    }

    if (this->is_aie2) {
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

        this->aie2_runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
        // Conserve amdxdna hw_context slots when co-loaded with a chat model:
        // largest transformer projections have K <= 1152 and N <= 2304, so 2 overlays
        // (128x512x512 + 256x512x2048) leave 4 slots for a co-loaded chat engine.
        this->aie2_runner->init(
            npu_instance,
            this->config.exec_path,
            "gemma_embedding",
            32,
            intermediate_size,
            2 * intermediate_size,
            "host fallback: AIE2 (NPU1) detected, using AVX-512 BF16 matmul below min_tokens",
            false);
        return;
    }

    gemm_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "mm.xclbin"));
    full_attn_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "attn_full_mask.xclbin"));
    window_attn_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "sliding_attn.xclbin"));
    mv_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "mv.xclbin"));

    // create all apps

    this->q_proj = gemm_app_manager->create_app();
    this->k_proj = gemm_app_manager->create_app();
    this->v_proj = gemm_app_manager->create_app();
    this->o_proj = gemm_app_manager->create_app();
    this->up_gate_proj = gemm_app_manager->create_app();
    this->down_proj = gemm_app_manager->create_app();

    this->full_attn = full_attn_app_manager->create_app();
    this->window_attn = window_attn_app_manager->create_app();

    this->dense_1 = mv_app_manager->create_app();
    this->dense_2 = mv_app_manager->create_app();

    // create all buffers
    this->input_layernorm_weights.resize(num_hidden_layers);
    this->post_attention_layernorm_weights.resize(num_hidden_layers);
    this->pre_feedforward_layernorm_weights.resize(num_hidden_layers);
    this->post_feedforward_layernorm_weights.resize(num_hidden_layers);
    this->q_norm_weights.resize(num_hidden_layers);
    this->k_norm_weights.resize(num_hidden_layers);
    this->proj_weights.resize(num_hidden_layers);
    this->kv_caches.resize(num_hidden_layers);
    this->norm_weights = buffer<bf16>(D);

    for (int i = 0; i < num_hidden_layers; i++){
        this->input_layernorm_weights[i] = buffer<bf16>(D);
        this->post_attention_layernorm_weights[i] = buffer<bf16>(D);
        this->pre_feedforward_layernorm_weights[i] = buffer<bf16>(D);
        this->post_feedforward_layernorm_weights[i] = buffer<bf16>(D);
        this->q_norm_weights[i] = buffer<bf16>(DH);
        this->k_norm_weights[i] = buffer<bf16>(DH);
    }
    this->final_tokens_buffer = buffer<bf16>(D);
    for (int i = 0; i < num_hidden_layers; i++){
        if (is_sliding_window(i)){
            this->kv_caches[i] = window_attn_app_manager->create_bo_buffer<bf16>(kv_cache_size);
        } else {
            this->kv_caches[i] = full_attn_app_manager->create_bo_buffer<bf16>(kv_cache_size);
        }

        this->proj_weights[i] = gemm_app_manager->create_bo_buffer<bf16>(total_proj_weights);
    }

    // computing buffers
    this->buf_q = gemm_app_manager->create_bo_buffer<bf16>(MAX_L * DQ);
    this->buf_k = gemm_app_manager->create_bo_buffer<bf16>(MAX_L * DK);
    this->buf_v = gemm_app_manager->create_bo_buffer<bf16>(MAX_L * DV);
    this->buf_up_gate = gemm_app_manager->create_bo_buffer<bf16>(2 *MAX_L * intermediate_size);
    this->buf_down = gemm_app_manager->create_bo_buffer<bf16>(MAX_L * intermediate_size);
    this->buf_x = gemm_app_manager->create_bo_buffer<bf16>(MAX_L * D);
    this->buf_attn_out = gemm_app_manager->create_bo_buffer<bf16>(MAX_L * DQ);
    this->buf_pooling_out = dense_1.create_bo_buffer<bf16>(D);
    this->dense_1_weights = dense_1.create_bo_buffer<bf16>(dense_intermediate_size * D);
    this->dense_2_weights = dense_2.create_bo_buffer<bf16>(dense_intermediate_size * D);
    this->buf_dense_1_out = dense_1.create_bo_buffer<bf16>(dense_intermediate_size);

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
}

void gemma_embedding::Impl::load_weights(Q4NX& q4nx){
    // read qkv weights
    LOG_VERBOSE(1, "Loading embedding weights");
    if (this->is_aie2) {
        bool emb_mapped = false;
        if (q4nx.has_tensor("embed_tokens.weight")) {
            const auto meta = q4nx.get_tensor_metadata("embed_tokens.weight");
            const size_t expected = static_cast<size_t>(this->vocab_size) * static_cast<size_t>(D) * sizeof(uint16_t);
            if (meta.dtype == "BF16" && meta.offsets.size() >= 2 &&
                meta.offsets[1] >= meta.offsets[0] &&
                (meta.offsets[1] - meta.offsets[0]) == expected) {
                emb_mapped = this->aie2_mapped_embedding.open(
                    utils::path_join(this->model_path, "model.q4nx"),
                    meta.offsets[0], static_cast<int>(this->vocab_size), D);
            }
        }
        if (!emb_mapped) {
            this->embedding = std::make_unique<Embedding>(this->vocab_size, D);
            this->embedding->init_weights(&q4nx, "embed_tokens");
        }
    } else {
        this->embedding->init_weights(&q4nx, "embed_tokens");
    }

    q4nx.load_weights(this->norm_weights, "norm.weight");

    q4nx.load_weights(this->dense_1_weights, "dense_2.weight");
    q4nx.load_weights(this->dense_2_weights, "dense_3.weight");

    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        load_all_proj_weights(this->proj_weights[layer_idx], q4nx, layer_idx);
        q4nx.load_weights(this->input_layernorm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".input_layernorm.weight");
        q4nx.load_weights(this->post_attention_layernorm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".post_attention_layernorm.weight");
        q4nx.load_weights(this->pre_feedforward_layernorm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".pre_feedforward_layernorm.weight");
        q4nx.load_weights(this->post_feedforward_layernorm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".post_feedforward_layernorm.weight");
        q4nx.load_weights(this->q_norm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".self_attn.q_norm.weight");
        q4nx.load_weights(this->k_norm_weights[layer_idx], "layers." + std::to_string(layer_idx) + ".self_attn.k_norm.weight");
        if (this->proj_weights[layer_idx].has_bo()) {
            this->proj_weights[layer_idx].sync_to_device();
        }
    }
}

buffer<bf16> gemma_embedding::Impl::_aie2_embed(std::vector<int>& tokens) {
    using namespace flm::q4nx;
    int L = static_cast<int>(tokens.size());
    if (L <= 0) {
        this->final_tokens_buffer.memset((bf16)0.0f);
        return this->final_tokens_buffer;
    }
    if (L > MAX_L) {
        header_print("Error", "Sequence length is too long! Clamping to MAX_L.");
        L = MAX_L;
    }

    this->aie2_runner->begin_prefill();
    this->_aie2_ensure_rope_tables(L);
    if (this->aie2_mapped_embedding.valid()) {
        this->aie2_mapped_embedding.prefetch_tokens(tokens.data(), static_cast<size_t>(L));
    }
    for (int l = 0; l < L; l++) {
        if (tokens[l] < 0 || static_cast<uint32_t>(tokens[l]) >= this->vocab_size) {
            throw std::runtime_error("gemma_embedding: token id out of range");
        }
        if (this->aie2_mapped_embedding.valid()) {
            this->aie2_mapped_embedding.lookup(tokens[l], u16p(this->tensor_residual[l].data()));
        } else {
            this->embedding->forward(tokens[l], this->tensor_residual[l]);
        }
    }

    constexpr float kAttnScale = 0.0625f;      // 1 / sqrt(DH = 256)
    constexpr int kSlidingRadius = 256;        // W = 257 => [max(0, t - 256), min(L - 1, t + 256)]
    constexpr int QKV_N = DQ + DK + DV;        // 1280 <= 2 * intermediate_size (2304)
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

        // w_q, w_k, w_v are laid out contiguously at w_base ([QKV_N, D]), and buf_up_gate
        // ([MAX_L, 2 * intermediate_size]) is unused until the MLP stage.
        this->aie2_runner->linear_bf16(
            u16p(this->buf_up_gate.data()), QKV_N,
            w_base, D,
            u16p(this->buf_x.data()), D,
            L, D, QKV_N, "qkv_proj");

        const uint16_t* qkv_ptr = u16p(this->buf_up_gate.data());
        uint16_t* q_ptr = u16p(this->buf_q.data());
        uint16_t* k_ptr = u16p(this->buf_k.data());
        uint16_t* v_ptr = u16p(this->buf_v.data());
        const bool sliding = is_sliding_window(layer_idx);
        const float* cos_tbl = sliding ? this->aie2_rope_cos_local.data() : this->aie2_rope_cos_global.data();
        const float* sin_tbl = sliding ? this->aie2_rope_sin_local.data() : this->aie2_rope_sin_global.data();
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

        this->aie2_runner->linear_bf16(u16p(this->buf_q.data()), D, w_base + off_o, DQ, u16p(this->buf_attn_out.data()), DQ, L, DQ, D, "o_proj");

        #pragma omp parallel for if(L >= 16) num_threads(host_threads()) schedule(static)
        for (int i = 0; i < L; i++) {
            apply_rms_norm(this->tensor_hidden_states[i], this->tensor_q[i], this->post_attention_layernorm_weights[layer_idx]);
            residual_add(this->tensor_residual[i], this->tensor_hidden_states[i], this->tensor_residual[i]);
            apply_rms_norm(this->tensor_x[i], this->tensor_residual[i], this->pre_feedforward_layernorm_weights[layer_idx]);
        }

        this->aie2_runner->linear_bf16(u16p(this->buf_up_gate.data()), 2 * intermediate_size, w_base + off_ug, D, u16p(this->buf_x.data()), D, L, D, 2 * intermediate_size, "up_gate_proj");
        #pragma omp parallel for if(L >= 16) num_threads(host_threads()) schedule(static)
        for (int i = 0; i < L; i++) {
            const bf16* row = this->buf_up_gate.data() + static_cast<size_t>(i) * intermediate_size * 2;
            const bf16* up = row;
            const bf16* gate = row + intermediate_size;
            bf16* out = this->buf_down.data() + static_cast<size_t>(i) * intermediate_size;
            for (int j = 0; j < intermediate_size; j++) {
                out[j] = gelu_tanh_bf16(gate[j]) * up[j];
            }
        }
        this->aie2_runner->linear_bf16(u16p(this->buf_q.data()), D, w_base + off_down, intermediate_size, u16p(this->buf_down.data()), intermediate_size, L, intermediate_size, D, "down_proj");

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
    this->aie2_runner->linear_bf16(u16p(this->buf_dense_1_out.data()), dense_intermediate_size,
                                   u16p(this->dense_1_weights.data()), D,
                                   u16p(this->buf_pooling_out.data()), D, 1, D, dense_intermediate_size, "dense_1");
    this->aie2_runner->linear_bf16(u16p(this->buf_pooling_out.data()), D,
                                   u16p(this->dense_2_weights.data()), dense_intermediate_size,
                                   u16p(this->buf_dense_1_out.data()), dense_intermediate_size, 1, dense_intermediate_size, D, "dense_2");
    l2_norm(this->final_tokens_buffer, this->buf_pooling_out);
    this->aie2_runner->end_prefill(L, "gemma_embedding");
    return this->final_tokens_buffer;
}

buffer<bf16> gemma_embedding::Impl::embed(std::vector<int>& tokens){
    if (this->is_aie2) {
        return this->_aie2_embed(tokens);
    }
    int L = tokens.size();

    if (L > MAX_L) {
        header_print("Error", "Sequence length is too long!");
    }

    int LQ_padded = (L + 128 - 1) / 128 * 128;
    int LK_padded = (L + 16 - 1) / 16 * 16;
    // generate sequence
    gen_mm_seq(q_proj.seq(), LQ_padded, D, DQ, 0);
    gen_mm_seq(k_proj.seq(), LQ_padded, D, DK, DQ * D);
    gen_mm_seq(v_proj.seq(), LQ_padded, D, DV, (DQ + DK) * D);
    gen_mm_seq(o_proj.seq(), LQ_padded, D, D, (DQ + DK + DV) * D);
    gen_mm_seq(up_gate_proj.seq(), LQ_padded, D, 2 * intermediate_size, (DQ + DK + DV + D) * D);
    gen_mm_seq(down_proj.seq(), LQ_padded, intermediate_size, D, D * (DQ + DK + DV + D + intermediate_size * 2));

    gen_sliding_mha_engine_seq(window_attn.seq(), L);
    gen_mha_engine_seq(full_attn.seq(), LK_padded, LQ_padded, L);

    gen_mvm_batch_engine_seq(dense_1.seq(), dense_intermediate_size, D, 32, 256, 1, 0);
    gen_mvm_batch_engine_seq(dense_2.seq(), D, dense_intermediate_size, 32, 256, 1, 0);
    // initial embedding
    for (int l = 0; l < L; l++){
        this->embedding->forward(tokens[l], this->tensor_residual[l]);
    }

    // run sequence
    for (int layer_idx = 0; layer_idx < num_hidden_layers; layer_idx++){
        // input layer norm
        this->buf_x.sync_to_device();
        for (int l = 0; l < L; l++){
            apply_rms_norm(this->tensor_x[l], this->tensor_residual[l], this->input_layernorm_weights[layer_idx]);
        }

        // qkv projection
        this->buf_x.sync_to_device();
        this->buf_q.sync_to_device();
        // this->proj_weights[layer_idx].sync_to_device();
        require_completed(this->q_proj(this->buf_q, this->buf_x, this->proj_weights[layer_idx]), "q_proj", layer_idx);
        this->buf_q.sync_from_device();
        auto k_run = k_proj.create_run(this->buf_k, this->buf_x, this->proj_weights[layer_idx]);
        auto v_run = v_proj.create_run(this->buf_v, this->buf_x, this->proj_weights[layer_idx]);
        this->buf_x.sync_to_device();
        this->buf_k.sync_to_device();
        k_run.start();
        for (int i = 0; i < L; i++){
            rope_rms(this->tensor_q[i], i, this->q_norm_weights[layer_idx], layer_idx);
        }
        this->buf_q.sync_to_device();
        require_completed(k_run.wait(), "k_proj", layer_idx);
        this->buf_k.sync_from_device();

        // this->proj_weights[layer_idx].sync_to_device();
        this->buf_x.sync_to_device();
        this->buf_v.sync_to_device();
        v_run.start();
        for (int i = 0; i < L; i++){
            rope_rms(this->tensor_k[i], i, this->k_norm_weights[layer_idx], layer_idx);
        }
        this->buf_k.sync_to_device();
        require_completed(v_run.wait(), "v_proj", layer_idx);
        this->buf_v.sync_from_device();

        this->buf_attn_out.sync_from_device();
        migrate_kv_cache(layer_idx, L);
        this->buf_q.sync_to_device();
        if (is_sliding_window(layer_idx)){
            require_completed(window_attn(this->buf_attn_out, this->buf_q, this->kv_caches[layer_idx]), "window_attn", layer_idx);
        }
        else{
            require_completed(full_attn(this->buf_attn_out, this->buf_q, this->kv_caches[layer_idx]), "full_attn", layer_idx);
        }
        this->buf_attn_out.sync_from_device();
        memcpy(this->buf_x.data(), this->buf_attn_out.data(), L * D * sizeof(bf16));
        this->buf_x.sync_to_device();
        // this->proj_weights[layer_idx].sync_to_device();
        this->buf_q.sync_to_device();
        require_completed(o_proj(this->buf_q, this->buf_x, this->proj_weights[layer_idx]), "o_proj", layer_idx);

        this->buf_q.sync_from_device();

        for (int i = 0; i < L; i++){
            apply_rms_norm(this->tensor_hidden_states[i], this->tensor_q[i], this->post_attention_layernorm_weights[layer_idx]);
            residual_add(this->tensor_residual[i], this->tensor_hidden_states[i], this->tensor_residual[i]);
            apply_rms_norm(this->tensor_x[i], this->tensor_residual[i], this->pre_feedforward_layernorm_weights[layer_idx]);
        }

        this->buf_x.sync_to_device();
        this->buf_up_gate.sync_to_device();

        require_completed(this->up_gate_proj(this->buf_up_gate, this->buf_x, this->proj_weights[layer_idx]), "up_gate_proj", layer_idx);
        this->buf_up_gate.sync_from_device();
        this->buf_down.sync_from_device();
        element_wise(this->buf_down, this->buf_up_gate, L);
        this->buf_down.sync_to_device();
        this->buf_q.sync_from_device();

        require_completed(this->down_proj(this->buf_q, this->buf_down, this->proj_weights[layer_idx]), "down_proj", layer_idx);
        this->buf_q.sync_from_device();
        this->proj_weights[layer_idx].sync_from_device();
        for (int i = 0; i < L; i++){
            apply_rms_norm(this->tensor_hidden_states[i], this->tensor_q[i], this->post_feedforward_layernorm_weights[layer_idx]);
            residual_add(this->tensor_residual[i], this->tensor_hidden_states[i], this->tensor_residual[i]);
        }
    }
    for (int i = 0; i < L; i++){
        apply_rms_norm(this->tensor_residual[i], this->tensor_residual[i], this->norm_weights);
    }
    pooling_mean(buf_pooling_out, residual_buffer, L, D);
    buf_pooling_out.sync_to_device();
    this->dense_1_weights.sync_to_device();
    require_completed(dense_1(this->buf_dense_1_out, this->dense_1_weights, this->buf_pooling_out), "dense_1", num_hidden_layers);
    this->buf_dense_1_out.sync_from_device();
    this->dense_1_weights.sync_from_device();
    this->dense_2_weights.sync_to_device();
    require_completed(dense_2(this->buf_pooling_out, this->dense_2_weights, this->buf_dense_1_out), "dense_2", num_hidden_layers);
    this->buf_pooling_out.sync_from_device();
    this->dense_2_weights.sync_from_device();
    l2_norm(this->final_tokens_buffer, this->buf_pooling_out);

    return final_tokens_buffer;
}

///@brief destructor of gemma_embedding
gemma_embedding::Impl::~Impl() = default;

// ===============================================
// Externals for gemma_embedding
// ===============================================
gemma_embedding::gemma_embedding(LM_Config config, npu_xclbin_manager *npu_instance){
    this->_impl = new Impl(config, npu_instance);
}

void gemma_embedding::load_weights(Q4NX& q4nx){
    this->_impl->load_weights(q4nx);
}

buffer<bf16> gemma_embedding::embed(std::vector<int>& tokens){
    return this->_impl->embed(tokens);
}

gemma_embedding::~gemma_embedding() = default;
