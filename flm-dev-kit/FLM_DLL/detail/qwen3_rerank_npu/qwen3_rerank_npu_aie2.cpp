// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for qwen3_rerank_npu.

#include "qwen3_rerank_npu_aie2.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

std::mutex g_qwen3_rerank_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_qwen3_rerank_live_flushers;

void load_head_weights_host(qwen3_rerank_desc& desc, Q4NX& q4nx, buffer<u8>& lm_head_weights, buffer<bf16>& final_rms_weight) {
    {
        q4nx.load_weights(final_rms_weight, desc.final_norm.name);
        desc.final_norm.load();
    }
    {
        buffer<u8> w_lm_head;
        q4nx.load_weights(w_lm_head, desc.lm_head.name);
        desc.reorder_cpy(lm_head_weights.data(), w_lm_head, desc.lm_head.shape[0], desc.lm_head.dtype);
        desc.lm_head.load();
    }
}

void load_layer_weights_host(qwen3_rerank_desc& desc, uint32_t layer_idx, Q4NX& q4nx,
                             buffer<u8>& proj_weights, buffer<bf16>& rms_weights, buffer<bf16>& rope_rms_weights) {
    auto& wd = *desc.weight_desc[layer_idx];
    u8* w_ptr_begin = proj_weights.data();

    auto load_proj = [&](weight_desc_t& d) {
        buffer<u8> tmp;
        q4nx.load_weights(tmp, d.format_name(layer_idx));
        desc.reorder_cpy(w_ptr_begin + d.offset, tmp, d.shape[0], d.dtype);
        d.load();
    };
    load_proj(wd.attn_k);
    load_proj(wd.attn_v);
    load_proj(wd.attn_q);
    load_proj(wd.attn_output);

    {
        u8* w_ptr = w_ptr_begin + wd.ffn_up.offset;
        buffer<u8> w_up, w_gate;
        q4nx.load_weights(w_up, wd.ffn_up.format_name(layer_idx));
        q4nx.load_weights(w_gate, wd.ffn_gate.format_name(layer_idx));
        const int slices = static_cast<int>(wd.ffn_up.shape[1] / qwen3_rerank_desc::UP_GATE_OUTDIM_REORDER);
        const size_t slice_size = wd.ffn_up.get_size() / static_cast<size_t>(slices);
        for (int i = 0; i < slices; i++) {
            buffer<u8> up_slice(w_up.data() + static_cast<size_t>(i) * slice_size, slice_size);
            buffer<u8> gate_slice(w_gate.data() + static_cast<size_t>(i) * slice_size, slice_size);
            desc.reorder_cpy(w_ptr, up_slice, wd.ffn_up.shape[0], wd.ffn_up.dtype);
            w_ptr += slice_size;
            desc.reorder_cpy(w_ptr, gate_slice, wd.ffn_gate.shape[0], wd.ffn_gate.dtype);
            w_ptr += slice_size;
        }
        wd.ffn_up.load();
        wd.ffn_gate.load();
    }

    load_proj(wd.ffn_down);

    {
        buffer<bf16> w_pre, w_post;
        u8* rms_begin = reinterpret_cast<u8*>(rms_weights.data());
        q4nx.load_weights(w_pre, wd.input_layer_norm.format_name(layer_idx));
        q4nx.load_weights(w_post, wd.post_attntion_norm.format_name(layer_idx));
        std::memcpy(rms_begin + wd.input_layer_norm.offset, w_pre.data(), wd.input_layer_norm.get_size());
        std::memcpy(rms_begin + wd.post_attntion_norm.offset, w_post.data(), wd.post_attntion_norm.get_size());
        wd.input_layer_norm.load();
        wd.post_attntion_norm.load();
    }
    {
        buffer<bf16> q_norm, k_norm;
        u8* rr_begin = reinterpret_cast<u8*>(rope_rms_weights.data());
        q4nx.load_weights(q_norm, wd.attn_q_norm.format_name(layer_idx));
        q4nx.load_weights(k_norm, wd.attn_k_norm.format_name(layer_idx));
        std::memcpy(rr_begin + wd.attn_q_norm.offset, q_norm.data(), wd.attn_q_norm.get_size());
        std::memcpy(rr_begin + wd.attn_k_norm.offset, k_norm.data(), wd.attn_k_norm.get_size());
        wd.attn_q_norm.load();
        wd.attn_k_norm.load();
    }
}

}  // namespace

bool qwen3_rerank_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance) {
    if (this->npu == nullptr || this->npu->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    if (desc.DH == 0 || (desc.DH % 2) != 0 || (desc.DH / 2) > 64) {
        throw std::runtime_error("qwen3_rerank_npu: unsupported AIE2 head_dim " + std::to_string(desc.DH));
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& st = *this->aie2;
    st.rms_eps = this->config.get<f32>("rms_norm_eps", qwen3_rerank_desc::rms_eps);
    this->layer_app_manager = nullptr;
    st.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    const int max_k = static_cast<int>(std::max({desc.D, desc.DQ, desc.intermediate_size}));
    const int max_n = static_cast<int>(std::max({desc.D, desc.DQ, desc.DK, desc.intermediate_size}));
    // Reranking is prefill-only (never autoregressive L=1 decode): skip Q4MV hw_context and DMA BO pinning,
    // prioritizing the 4 large BF16 GEMM overlays (leaving 2 of 6 hw_context slots free for co-loaded engines).
    st.runner->init(npu_instance,
                    this->config.exec_path,
                    "qwen3_rerank",
                    /*default_prefill_min=*/96,
                    max_k,
                    max_n,
                    "scoring: AIE2 (NPU1) detected, using picked-row AVX-512 Q4NX LM head",
                    /*enable_decode_npu=*/false,
                    /*force_host_prefill=*/false,
                    /*force_profile=*/false,
                    /*force_verify=*/false,
                    /*max_gemm_overlays_override=*/4,
                    /*prefer_large_gemm=*/true);

    rms_weights.resize(desc.num_hidden_layers);
    proj_weights.resize(desc.num_hidden_layers);
    kv_caches.resize(desc.num_hidden_layers);
    rope_rms_weights.resize(desc.num_hidden_layers);
    const size_t kv_cache_size = desc.get_kv_cache_size(this->MAX_L);
    for (size_t i = 0; i < desc.num_hidden_layers; i++) {
        proj_weights[i] = buffer<u8>(desc.total_proj_weights_byte_size);
        flm::q4nx::advise_hugepage(proj_weights[i].data(), desc.total_proj_weights_byte_size);
        rms_weights[i] = buffer<bf16>(desc.rms_weights_byte_size / sizeof(bf16));
        kv_caches[i] = buffer<bf16>(kv_cache_size);
        kv_caches[i].memset((bf16)0.0f);
        rope_rms_weights[i] = buffer<bf16>(desc.rope_rms_weights_byte_size / sizeof(bf16));
        rope_rms_weights[i].memset((bf16)0.0f);
    }
    x = buffer<bf16>(desc.D);
    const size_t lm_bytes = desc.get_lm_head_w_size();
    lm_head_weights = buffer<u8>(lm_bytes);
    flm::q4nx::advise_hugepage(lm_head_weights.data(), lm_bytes);
    final_rms_weight = buffer<bf16>(desc.D);
    logits = buffer<bf16>(desc.vocab_size_padded);
    logits_valid = buffer<bf16>(logits.data(), desc.vocab_size);

    const size_t band = static_cast<size_t>(this->MAX_L) * (desc.DK / 2);
    this->K03_offset = 0;
    this->K47_offset = band;
    this->V03_offset = band * 2;
    this->V47_offset = band * 3;
    this->set_context_length(0);
    return true;
}

void qwen3_rerank_npu::Impl::_aie2_build_views() {
    using namespace flm::q4nx;
    auto& st = *this->aie2;
    st.layers.resize(desc.num_hidden_layers);
    const int D = static_cast<int>(desc.D);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int I = static_cast<int>(desc.intermediate_size);

    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        auto& wd = *desc.weight_desc[i];
        const uint8_t* base = proj_weights[i].data();
        auto& lv = st.layers[i];

        lv.k_proj = qmat{base + wd.attn_k.offset, DK, D, false, 2, 0, 0};
        lv.k_proj.is_signed = detect_q4_signed(lv.k_proj, false);
        const bool is_s = lv.k_proj.is_signed;
        lv.v_proj = qmat{base + wd.attn_v.offset, DK, D, is_s, 2, 0, 0};
        lv.q_proj = qmat{base + wd.attn_q.offset, DQ, D, is_s, 2, 0, 0};
        lv.o_proj = qmat{base + wd.attn_output.offset, D, DQ, is_s, 2, 0, 0};

        const int slices = I / qwen3_rerank_desc::UP_GATE_OUTDIM_REORDER;
        const size_t slice_bytes = wd.ffn_up.get_size() / static_cast<size_t>(slices);
        const int slice_rb = qwen3_rerank_desc::UP_GATE_OUTDIM_REORDER / QB_ROWS;
        lv.ffn_up = qmat{base + wd.ffn_up.offset, I, D, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_gate = qmat{base + wd.ffn_up.offset + slice_bytes, I, D, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_down = qmat{base + wd.ffn_down.offset, D, I, is_s, 2, 0, 0};
    }

    st.lm_head = qmat{lm_head_weights.data(), static_cast<int>(desc.vocab_size), D, false, 2, 0, 0};
    st.lm_head.is_signed = detect_q4_signed(st.lm_head, false);
}

void qwen3_rerank_npu::Impl::_aie2_load_weights(Q4NX& q4nx) {
    auto& st = *this->aie2;
    const std::string q4nx_path = utils::path_join(this->config.model_path, "model.q4nx");
    flm::q4nx::MappedQ4nxReader reader;
    const bool use_mmap = reader.open(q4nx_path);

    st.mapped_embedding.close();
    bool emb_mapped = false;
    if (use_mmap) {
        emb_mapped = reader.open_embedding("model.embed_tokens.weight",
            static_cast<int>(desc.vocab_size), static_cast<int>(desc.D), st.mapped_embedding);
    } else if (q4nx.has_tensor("model.embed_tokens.weight")) {
        const auto meta = q4nx.get_tensor_metadata("model.embed_tokens.weight");
        const size_t expected = static_cast<size_t>(desc.vocab_size) * static_cast<size_t>(desc.D) * sizeof(uint16_t);
        if (meta.dtype == "BF16" && meta.offsets.size() >= 2 &&
            meta.offsets[1] >= meta.offsets[0] && (meta.offsets[1] - meta.offsets[0]) == expected) {
            emb_mapped = st.mapped_embedding.open(
                q4nx_path, meta.offsets[0], static_cast<int>(desc.vocab_size), static_cast<int>(desc.D));
        }
    }
    if (!emb_mapped) {
        this->embedding = std::make_unique<Embedding>(desc.vocab_size, desc.D);
        this->embedding->init_weights(&q4nx, "model.embed_tokens");
    }

    bool head_loaded = false;
    if (use_mmap) {
        const auto* s_norm = reader.view(desc.final_norm.name);
        const auto* s_lm = reader.view(desc.lm_head.name);
        const size_t norm_bytes = static_cast<size_t>(desc.D) * sizeof(bf16);
        const bool dim_ok = (desc.vocab_size % flm::q4nx::QB_ROWS) == 0 && (desc.D % flm::q4nx::QB_COLS) == 0;
        const size_t lm_min_bytes = dim_ok
            ? static_cast<size_t>(desc.vocab_size / flm::q4nx::QB_ROWS) *
              static_cast<size_t>(desc.D / flm::q4nx::QB_COLS) * flm::q4nx::QB_BYTES
            : 0;
        if (s_norm && s_norm->dtype == "BF16" && s_norm->byte_size == norm_bytes &&
            s_lm && dim_ok && s_lm->byte_size >= lm_min_bytes && s_lm->byte_size <= this->lm_head_weights.size() &&
            flm::q4nx::reorder_q4nx_vblocks2(this->lm_head_weights.data(), s_lm->data, s_lm->byte_size,
                                             static_cast<int>(desc.lm_head.shape[0]), flm::q4nx::host_threads())) {
            std::memcpy(this->final_rms_weight.data(), s_norm->data, norm_bytes);
            desc.final_norm.load();
            desc.lm_head.load();
            head_loaded = true;
        }
    }
    if (!head_loaded) {
        load_head_weights_host(this->desc, q4nx, this->lm_head_weights, this->final_rms_weight);
    }

    std::vector<uint8_t> layer_loaded(desc.num_hidden_layers, 0);
    if (use_mmap) {
        const int nthreads = flm::q4nx::host_threads();
        #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
        for (int li = 0; li < static_cast<int>(desc.num_hidden_layers); li++) {
            auto& wd = *desc.weight_desc[li];
            u8* proj_base = this->proj_weights[li].data();
            const size_t proj_cap = this->proj_weights[li].size();
            u8* rms_base = reinterpret_cast<u8*>(this->rms_weights[li].data());
            const size_t rms_cap = this->rms_weights[li].size() * sizeof(bf16);
            u8* rr_base = reinterpret_cast<u8*>(this->rope_rms_weights[li].data());
            const size_t rr_cap = this->rope_rms_weights[li].size() * sizeof(bf16);

            auto load_q = [&](weight_desc_t& w) -> bool {
                const auto* s = reader.view(w.format_name(li));
                const size_t want = w.get_size();
                if (!s || s->byte_size != want || want > proj_cap || w.offset > proj_cap - want) return false;
                return flm::q4nx::reorder_q4nx_vblocks2(proj_base + w.offset, s->data, want,
                                                        static_cast<int>(w.shape[0]));
            };
            auto load_bf16 = [&](weight_desc_t& w, u8* dst_base, size_t dst_cap) -> bool {
                const auto* s = reader.view(w.format_name(li));
                const size_t want = w.get_size();
                if (!s || s->dtype != "BF16" || s->byte_size != want || want > dst_cap || w.offset > dst_cap - want) return false;
                std::memcpy(dst_base + w.offset, s->data, want);
                return true;
            };

            const auto* s_up = reader.view(wd.ffn_up.format_name(li));
            const auto* s_gate = reader.view(wd.ffn_gate.format_name(li));
            const size_t up_bytes = wd.ffn_up.get_size();
            const bool ug_ok = s_up && s_gate &&
                s_up->byte_size == up_bytes && s_gate->byte_size == up_bytes &&
                wd.ffn_gate.get_size() == up_bytes &&
                up_bytes <= proj_cap / 2 && wd.ffn_up.offset <= proj_cap - 2 * up_bytes &&
                flm::q4nx::reorder_q4nx_up_gate_vblocks2(
                    proj_base + wd.ffn_up.offset, s_up->data, s_gate->data, up_bytes,
                    static_cast<int>(wd.ffn_up.shape[0]), static_cast<int>(desc.intermediate_size),
                    qwen3_rerank_desc::UP_GATE_OUTDIM_REORDER);

            if (ug_ok &&
                load_q(wd.attn_k) &&
                load_q(wd.attn_v) &&
                load_q(wd.attn_q) &&
                load_q(wd.attn_output) &&
                load_q(wd.ffn_down) &&
                load_bf16(wd.input_layer_norm, rms_base, rms_cap) &&
                load_bf16(wd.post_attntion_norm, rms_base, rms_cap) &&
                load_bf16(wd.attn_q_norm, rr_base, rr_cap) &&
                load_bf16(wd.attn_k_norm, rr_base, rr_cap)) {
                wd.attn_q.load();
                wd.attn_k.load();
                wd.attn_v.load();
                wd.attn_output.load();
                wd.ffn_up.load();
                wd.ffn_gate.load();
                wd.ffn_down.load();
                wd.input_layer_norm.load();
                wd.post_attntion_norm.load();
                wd.attn_q_norm.load();
                wd.attn_k_norm.load();
                layer_loaded[li] = 1;
            }
        }
    }
    reader.close();

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++) {
        if (!layer_loaded[layer_idx]) {
            load_layer_weights_host(this->desc, layer_idx, q4nx, this->proj_weights[layer_idx],
                                    this->rms_weights[layer_idx], this->rope_rms_weights[layer_idx]);
        }
    }
    this->_aie2_build_views();
    this->clear_context();
}

buffer<bf16> qwen3_rerank_npu::Impl::_aie2_run(const int* ids, int n, bool want_logits) {
    using namespace flm::q4nx;
    if (n <= 0) return buffer<bf16>();
    if (current_context_length < 0 ||
        static_cast<uint64_t>(current_context_length) + static_cast<uint64_t>(n) > MAX_L) {
        throw std::runtime_error("qwen3_rerank_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    }
    auto& st = *this->aie2;
    const int D = static_cast<int>(desc.D);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DH = static_cast<int>(desc.DH);
    const int I = static_cast<int>(desc.intermediate_size);
    const int nh = static_cast<int>(desc.num_heads);
    const int nkv = static_cast<int>(desc.num_kv_heads);
    const float eps = st.rms_eps;
    const int pos0 = this->current_context_length;

    auto ensure_cap = [](std::vector<uint16_t>& buf, size_t need) {
        if (buf.size() < need) buf.resize(need);
    };
    auto& sc = st.scratch;
    ensure_cap(sc.x_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.h_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.mix_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.q, static_cast<size_t>(n) * DQ);
    ensure_cap(sc.k, static_cast<size_t>(n) * DK);
    ensure_cap(sc.v, static_cast<size_t>(n) * DK);
    ensure_cap(sc.attn_o, static_cast<size_t>(n) * DQ);
    ensure_cap(sc.up_buf, static_cast<size_t>(n) * I);
    ensure_cap(sc.gate_buf, static_cast<size_t>(n) * I);

    if (st.mapped_embedding.valid()) {
        st.mapped_embedding.prefetch_tokens(ids, static_cast<size_t>(n));
    }
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= desc.vocab_size) {
            throw std::runtime_error("qwen3_rerank_npu: token id out of range");
        }
        if (st.mapped_embedding.valid()) {
            st.mapped_embedding.lookup(ids[t], &sc.x_buf[static_cast<size_t>(t) * D]);
        } else {
            buffer<bf16> row(reinterpret_cast<bf16*>(&sc.x_buf[static_cast<size_t>(t) * D]), static_cast<size_t>(D));
            this->embedding->forward(ids[t], row);
        }
    }

    const int half_dh = DH / 2;
    static thread_local std::vector<float> rope_cos, rope_sin;
    fill_rope_tables(rope_cos, rope_sin, qwen3_rerank_desc::inv_freq, half_dh, pos0, n);
    const float* const rope_cos_ptr = rope_cos.data();
    const float* const rope_sin_ptr = rope_sin.data();
    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        const auto& wd = *desc.weight_desc[li];
        const auto& lv = st.layers[li];
        const uint8_t* rms_base = reinterpret_cast<const uint8_t*>(rms_weights[li].data());
        const uint16_t* pre_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.input_layer_norm.offset);
        const uint16_t* post_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.post_attntion_norm.offset);
        const uint8_t* rr_base = reinterpret_cast<const uint8_t*>(rope_rms_weights[li].data());
        const uint16_t* q_norm_w = reinterpret_cast<const uint16_t*>(rr_base + wd.attn_q_norm.offset);
        const uint16_t* k_norm_w = reinterpret_cast<const uint16_t*>(rr_base + wd.attn_k_norm.offset);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], pre_norm, D, eps);
        }

        {
            auto shared_a = (n > 1) ? st.runner->share_input_a(sc.h_buf.data(), n, D, D)
                                    : flm::aie2::GemmEngine::SharedAGuard{};
            st.runner->linear(sc.q.data(), DQ, lv.q_proj, sc.h_buf.data(), D, n, "q_proj");
            st.runner->linear(sc.k.data(), DK, lv.k_proj, sc.h_buf.data(), D, n, "k_proj");
            st.runner->linear(sc.v.data(), DK, lv.v_proj, sc.h_buf.data(), D, n, "v_proj");
        }

        uint16_t* kv = u16p(kv_caches[li].data());
        #pragma omp parallel for if(n >= 4) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            const int pos = pos0 + t;
            const float* cosv = rope_cos_ptr + static_cast<size_t>(t) * half_dh;
            const float* sinv = rope_sin_ptr + static_cast<size_t>(t) * half_dh;
            for (int hd = 0; hd < nh; hd++) {
                uint16_t* qh = &sc.q[static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH];
                rms_norm_vec(qh, qh, q_norm_w, DH, eps);
                rope_head(qh, cosv, sinv, DH);
            }
            for (int kh = 0; kh < nkv; kh++) {
                uint16_t* kk = &sc.k[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH];
                rms_norm_vec(kk, kk, k_norm_w, DH, eps);
                rope_head(kk, cosv, sinv, DH);
                const size_t k_off = striped_kv_index(false, static_cast<uint32_t>(kh), static_cast<uint32_t>(pos), 0,
                                                      desc.num_kv_heads, desc.DH, K03_offset, K47_offset, V03_offset, V47_offset);
                const size_t v_off = striped_kv_index(true, static_cast<uint32_t>(kh), static_cast<uint32_t>(pos), 0,
                                                      desc.num_kv_heads, desc.DH, K03_offset, K47_offset, V03_offset, V47_offset);
                std::memcpy(kv + k_off, kk, static_cast<size_t>(DH) * sizeof(uint16_t));
                std::memcpy(kv + v_off, &sc.v[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH], static_cast<size_t>(DH) * sizeof(uint16_t));
            }
        }

        gqa_attention_host(sc.attn_o.data(), sc.q.data(), kv, n, pos0, desc.num_heads, desc.num_kv_heads, desc.DH,
                           K03_offset, K47_offset, V03_offset, V47_offset);
        st.runner->linear(sc.mix_buf.data(), D, lv.o_proj, sc.attn_o.data(), DQ, n, "o_proj");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], post_norm, D, eps);
        }
        st.runner->linear_swiglu(sc.gate_buf.data(), sc.up_buf.data(), lv.ffn_up, lv.ffn_gate,
                                 sc.h_buf.data(), D, I, n);
        st.runner->linear(sc.mix_buf.data(), D, lv.ffn_down, sc.gate_buf.data(), I, n, "ffn_down");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);
    }

    current_context_length += n;
    dirty_rows = std::max(dirty_rows, static_cast<size_t>(current_context_length));
    if (!want_logits) return buffer<bf16>();

    ensure_cap(sc.last, static_cast<size_t>(D));
    rms_norm_vec(sc.last.data(), &sc.x_buf[static_cast<size_t>(n - 1) * D], u16p(final_rms_weight.data()), D, eps);
    matmul_vec_fused(u16p(logits.data()), st.lm_head, sc.last.data());
    return logits_valid;
}

buffer<bf16> qwen3_rerank_npu::Impl::_aie2_prefill(std::vector<int>& ids) {
    if (ids.empty()) return logits_valid;
    this->aie2->runner->begin_prefill();
    constexpr int CHUNK = 2048;
    const int total = static_cast<int>(ids.size());
    for (int begin = 0; begin < total; begin += CHUNK) {
        const int n = std::min(CHUNK, total - begin);
        const bool last = (begin + n == total);
        (void)this->_aie2_run(ids.data() + begin, n, last);
    }
    this->aie2->runner->end_prefill(total, "qwen3_rerank");
    return logits_valid;
}

std::vector<std::vector<float>> qwen3_rerank_npu::Impl::_aie2_prefill_batch(
    const std::vector<int>& shared,
    const std::vector<std::vector<int>>& prompts,
    const std::vector<int>& pick) {
    using namespace flm::q4nx;
    if (this->current_context_length < 0) {
        throw std::runtime_error("qwen3_rerank_npu: negative context length");
    }
    const int L_context = this->current_context_length;
    const int L_prompts = L_context + static_cast<int>(shared.size());

    struct batch_seg {
        int row0;
        int len;
        int pos0;
    };
    std::vector<batch_seg> segs;
    std::vector<const std::vector<int>*> tokens;
    int rows = 0;
    int L_end = L_prompts;
    if (!shared.empty()) {
        segs.push_back({rows, static_cast<int>(shared.size()), L_context});
        tokens.push_back(&shared);
        rows += static_cast<int>(shared.size());
    }
    for (const std::vector<int>& prompt : prompts) {
        if (prompt.empty()) {
            throw std::invalid_argument("qwen3_rerank_npu: prefill_batch got an empty prompt");
        }
        segs.push_back({rows, static_cast<int>(prompt.size()), L_prompts});
        tokens.push_back(&prompt);
        rows += static_cast<int>(prompt.size());
        L_end = std::max(L_end, L_prompts + static_cast<int>(prompt.size()));
    }
    if (L_end > static_cast<int>(this->MAX_L)) {
        throw std::invalid_argument("qwen3_rerank_npu: prefill_batch needs " + std::to_string(L_end) +
                                    " positions, the context has " + std::to_string(this->MAX_L));
    }
    if (rows == 0) {
        return {};
    }
    for (int id : pick) {
        if (id < 0 || static_cast<uint32_t>(id) >= desc.vocab_size) {
            throw std::invalid_argument("qwen3_rerank_npu: prefill_batch pick id out of range");
        }
    }

    auto& st = *this->aie2;
    const int D = static_cast<int>(desc.D);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DH = static_cast<int>(desc.DH);
    const int I = static_cast<int>(desc.intermediate_size);
    const int nh = static_cast<int>(desc.num_heads);
    const int nkv = static_cast<int>(desc.num_kv_heads);
    const float eps = st.rms_eps;

    auto ensure_cap = [](std::vector<uint16_t>& buf, size_t need) {
        if (buf.size() < need) buf.resize(need);
    };
    auto& sc = st.scratch;
    ensure_cap(sc.x_buf, static_cast<size_t>(rows) * D);
    ensure_cap(sc.h_buf, static_cast<size_t>(rows) * D);
    ensure_cap(sc.mix_buf, static_cast<size_t>(rows) * D);
    ensure_cap(sc.q, static_cast<size_t>(rows) * DQ);
    ensure_cap(sc.k, static_cast<size_t>(rows) * DK);
    ensure_cap(sc.v, static_cast<size_t>(rows) * DK);
    ensure_cap(sc.attn_o, static_cast<size_t>(rows) * DQ);
    ensure_cap(sc.up_buf, static_cast<size_t>(rows) * I);
    ensure_cap(sc.gate_buf, static_cast<size_t>(rows) * I);

    std::vector<int> flat_ids;
    std::vector<int> row_pos;
    flat_ids.reserve(static_cast<size_t>(rows));
    row_pos.reserve(static_cast<size_t>(rows));
    for (size_t s = 0; s < segs.size(); ++s) {
        for (int l = 0; l < segs[s].len; ++l) {
            const int tid = (*tokens[s])[static_cast<size_t>(l)];
            if (tid < 0 || static_cast<uint32_t>(tid) >= desc.vocab_size) {
                throw std::runtime_error("qwen3_rerank_npu: token id out of range");
            }
            flat_ids.push_back(tid);
            row_pos.push_back(segs[s].pos0 + l);
        }
    }

    st.runner->begin_prefill();
    if (st.mapped_embedding.valid()) {
        st.mapped_embedding.prefetch_tokens(flat_ids.data(), flat_ids.size());
    }
    for (int t = 0; t < rows; ++t) {
        if (st.mapped_embedding.valid()) {
            st.mapped_embedding.lookup(flat_ids[static_cast<size_t>(t)], &sc.x_buf[static_cast<size_t>(t) * D]);
        } else {
            buffer<bf16> row(reinterpret_cast<bf16*>(&sc.x_buf[static_cast<size_t>(t) * D]), static_cast<size_t>(D));
            this->embedding->forward(flat_ids[static_cast<size_t>(t)], row);
        }
    }

    const int half_dh = DH / 2;
    const int shared_len = static_cast<int>(shared.size());
    static thread_local std::vector<float> rope_cos_b, rope_sin_b;
    {
        const size_t rtot = static_cast<size_t>(rows) * static_cast<size_t>(half_dh);
        if (rope_cos_b.size() < rtot) rope_cos_b.resize(rtot);
        if (rope_sin_b.size() < rtot) rope_sin_b.resize(rtot);
        float* const c_dst = rope_cos_b.data();
        float* const s_dst = rope_sin_b.data();
        #pragma omp parallel for if(rtot >= 4096) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < rows; ++t) {
            const float pos = static_cast<float>(row_pos[static_cast<size_t>(t)]);
            float* c = c_dst + static_cast<size_t>(t) * half_dh;
            float* s = s_dst + static_cast<size_t>(t) * half_dh;
            for (int j = 0; j < half_dh; ++j) {
                const float ang = qwen3_rerank_desc::inv_freq[j] * pos;
                c[j] = std::cos(ang);
                s[j] = std::sin(ang);
            }
        }
    }
    const float* const rope_cos_b_ptr = rope_cos_b.data();
    const float* const rope_sin_b_ptr = rope_sin_b.data();
    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        const auto& wd = *desc.weight_desc[li];
        const auto& lv = st.layers[li];
        const uint8_t* rms_base = reinterpret_cast<const uint8_t*>(rms_weights[li].data());
        const uint16_t* pre_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.input_layer_norm.offset);
        const uint16_t* post_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.post_attntion_norm.offset);
        const uint8_t* rr_base = reinterpret_cast<const uint8_t*>(rope_rms_weights[li].data());
        const uint16_t* q_norm_w = reinterpret_cast<const uint16_t*>(rr_base + wd.attn_q_norm.offset);
        const uint16_t* k_norm_w = reinterpret_cast<const uint16_t*>(rr_base + wd.attn_k_norm.offset);

        #pragma omp parallel for if(rows >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < rows; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], pre_norm, D, eps);
        }

        // Batched Q/K/V across shared + all prompts in one 16-core AIE2 NPU GEMM pass.
        {
            auto shared_a = (rows > 1) ? st.runner->share_input_a(sc.h_buf.data(), rows, D, D)
                                       : flm::aie2::GemmEngine::SharedAGuard{};
            st.runner->linear(sc.q.data(), DQ, lv.q_proj, sc.h_buf.data(), D, rows, "q_proj");
            st.runner->linear(sc.k.data(), DK, lv.k_proj, sc.h_buf.data(), D, rows, "k_proj");
            st.runner->linear(sc.v.data(), DK, lv.v_proj, sc.h_buf.data(), D, rows, "v_proj");
        }

        uint16_t* kv = u16p(kv_caches[li].data());
        #pragma omp parallel for if(rows >= 4) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < rows; t++) {
            const int pos = row_pos[static_cast<size_t>(t)];
            const float* cosv = rope_cos_b_ptr + static_cast<size_t>(t) * half_dh;
            const float* sinv = rope_sin_b_ptr + static_cast<size_t>(t) * half_dh;
            for (int hd = 0; hd < nh; hd++) {
                uint16_t* qh = &sc.q[static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH];
                rms_norm_vec(qh, qh, q_norm_w, DH, eps);
                rope_head(qh, cosv, sinv, DH);
            }
            for (int kh = 0; kh < nkv; kh++) {
                uint16_t* kk = &sc.k[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH];
                rms_norm_vec(kk, kk, k_norm_w, DH, eps);
                rope_head(kk, cosv, sinv, DH);
                // Only persist shared prefix keys/values into kv_caches[li]; prompt rows attend to
                // [0, L_prompts) in kv_caches[li] plus their own contiguous rows in sc.k/sc.v.
                if (t < shared_len) {
                    const size_t k_off = striped_kv_index(false, static_cast<uint32_t>(kh), static_cast<uint32_t>(pos), 0,
                                                          desc.num_kv_heads, desc.DH, K03_offset, K47_offset, V03_offset, V47_offset);
                    const size_t v_off = striped_kv_index(true, static_cast<uint32_t>(kh), static_cast<uint32_t>(pos), 0,
                                                          desc.num_kv_heads, desc.DH, K03_offset, K47_offset, V03_offset, V47_offset);
                    std::memcpy(kv + k_off, kk, static_cast<size_t>(DH) * sizeof(uint16_t));
                    std::memcpy(kv + v_off, &sc.v[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH], static_cast<size_t>(DH) * sizeof(uint16_t));
                }
            }
        }

        for (const auto& seg : segs) {
            gqa_attention_striped_segmented_host(sc.attn_o.data(), sc.q.data(), sc.k.data(), sc.v.data(), kv,
                                                 seg.row0, seg.len, seg.pos0,
                                                 desc.num_heads, desc.num_kv_heads, desc.DH,
                                                 K03_offset, K47_offset, V03_offset, V47_offset);
        }

        st.runner->linear(sc.mix_buf.data(), D, lv.o_proj, sc.attn_o.data(), DQ, rows, "o_proj");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(rows) * D);

        #pragma omp parallel for if(rows >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < rows; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], post_norm, D, eps);
        }
        st.runner->linear_swiglu(sc.gate_buf.data(), sc.up_buf.data(), lv.ffn_up, lv.ffn_gate,
                                 sc.h_buf.data(), D, I, rows);
        st.runner->linear(sc.mix_buf.data(), D, lv.ffn_down, sc.gate_buf.data(), I, rows, "ffn_down");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(rows) * D);
    }
    st.runner->end_prefill(rows, "qwen3_rerank");

    ensure_cap(sc.last, static_cast<size_t>(D));
    std::vector<std::vector<float>> picked;
    picked.reserve(prompts.size());
    for (size_t i = shared.empty() ? 0 : 1; i < segs.size(); ++i) {
        const uint16_t* last_row = &sc.x_buf[static_cast<size_t>(segs[i].row0 + segs[i].len - 1) * D];
        rms_norm_vec(sc.last.data(), last_row, u16p(final_rms_weight.data()), D, eps);
        std::vector<float> values(pick.size(), 0.0f);
        matmul_vec_pick_bf16(values.data(), st.lm_head, sc.last.data(), pick.data(), static_cast<int>(pick.size()));
        picked.push_back(std::move(values));
    }

    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L_prompts));
    this->set_context_length(L_prompts);
    return picked;
}

buffer<bf16> qwen3_rerank_npu::Impl::_aie2_get_logits(buffer<bf16>& predict) {
    auto& st = *this->aie2;
    std::vector<uint16_t> last(desc.D);
    flm::q4nx::rms_norm_vec(last.data(), flm::q4nx::u16p(predict.data()),
                            flm::q4nx::u16p(final_rms_weight.data()),
                            static_cast<int>(desc.D), st.rms_eps);
    flm::q4nx::matmul_vec_fused(flm::q4nx::u16p(this->logits.data()), st.lm_head, last.data());
    return this->logits_valid;
}

void qwen3_rerank_npu::Impl::_aie2_clear_context() {
    flm::q4nx::host_kv_zero(this->kv_caches, kv_layout(), 0, this->dirty_rows);
    this->dirty_rows = 0;
    this->set_context_length(0);
}

int qwen3_rerank_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from) {
    return flm::q4nx::host_kv_read(state, this->kv_caches, kv_layout(), this->current_context_length, kv_from);
}

int qwen3_rerank_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state) {
    return flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L);
}

int qwen3_rerank_npu::Impl::_aie2_write_state(const hybrid_engine_state& state) {
    const int length = flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L);
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    flm::q4nx::host_kv_zero(this->kv_caches, kv_layout(), static_cast<size_t>(length), this->dirty_rows);
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    return length;
}

void qwen3_rerank_npu::Impl::_aie2_update_max_length(uint32_t MAX_L) {
    if (MAX_L <= this->MAX_L || this->kv_caches.empty()) {
        header_print("FLM", "New length is shorter than the current length, no need to update!");
        return;
    }
    this->MAX_L = MAX_L;
    const size_t kv_cache_size = desc.get_kv_cache_size(MAX_L);
    buffer<bf16> kv_cache_temp(this->kv_caches[0].size());
    const size_t original_k03_offset = this->K03_offset;
    const size_t original_k47_offset = this->K47_offset;
    const size_t original_v03_offset = this->V03_offset;
    const size_t original_v47_offset = this->V47_offset;
    const size_t band = static_cast<size_t>(MAX_L) * (desc.DK / 2);
    this->K03_offset = 0;
    this->K47_offset = band;
    this->V03_offset = band * 2;
    this->V47_offset = band * 3;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        std::memcpy(kv_cache_temp.data(), this->kv_caches[i].data(), this->kv_caches[i].size() * sizeof(bf16));
        this->kv_caches[i] = buffer<bf16>(kv_cache_size);
        this->kv_caches[i].memset((bf16)0.0f);
        const size_t old_band = (kv_cache_temp.size() / 4) * sizeof(bf16);
        std::memcpy(this->kv_caches[i].data() + this->K03_offset, kv_cache_temp.data() + original_k03_offset, old_band);
        std::memcpy(this->kv_caches[i].data() + this->V03_offset, kv_cache_temp.data() + original_v03_offset, old_band);
        std::memcpy(this->kv_caches[i].data() + this->K47_offset, kv_cache_temp.data() + original_k47_offset, old_band);
        std::memcpy(this->kv_caches[i].data() + this->V47_offset, kv_cache_temp.data() + original_v47_offset, old_band);
    }
    this->set_context_length(this->current_context_length);
}

void qwen3_rerank_npu::Impl::_aie2_register(const void* engine) {
    std::lock_guard<std::mutex> lock(g_qwen3_rerank_live_mtx);
    g_qwen3_rerank_live_flushers[engine] = [impl = this]() {
        if (impl && impl->aie2 && impl->aie2->runner) {
            impl->aie2->runner->flush_profile();
        }
    };
}

void qwen3_rerank_npu::Impl::_aie2_unregister(const void* engine) {
    std::lock_guard<std::mutex> lock(g_qwen3_rerank_live_mtx);
    g_qwen3_rerank_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void qwen3_rerank_npu_flush_profile(void* engine) {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_qwen3_rerank_live_mtx);
    auto it = g_qwen3_rerank_live_flushers.find(engine);
    if (it != g_qwen3_rerank_live_flushers.end() && it->second) {
        it->second();
    }
}
