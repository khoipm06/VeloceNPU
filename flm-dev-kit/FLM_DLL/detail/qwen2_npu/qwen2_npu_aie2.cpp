// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for qwen2_npu.

#include "qwen2_npu_aie2.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

std::mutex g_qwen2_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_qwen2_live_flushers;

void load_qwen2_head_host_fallback(
    qwen2_desc& desc,
    Q4NX& q4nx,
    buffer<u8>& lm_head_weights,
    buffer<bf16>& final_rms_weight)
{
    q4nx.load_weights(final_rms_weight, desc.final_norm.name);
    desc.final_norm.load();

    buffer<u8> w_lm_head;
    q4nx.load_weights(w_lm_head, desc.lm_head.name);
    desc.reorder_cpy(lm_head_weights.data(), w_lm_head, static_cast<int>(desc.D), desc.lm_head.dtype);
    desc.lm_head.load();
}

void load_qwen2_layer_host_fallback(
    qwen2_desc& desc,
    int layer_idx,
    Q4NX& q4nx,
    buffer<u8>& proj_weights,
    buffer<bf16>& rms_weights)
{
    qwen2_layer_weight_def& wd = *desc.weight_desc[layer_idx];
    u8* w_ptr_begin = proj_weights.data();

    auto load_q = [&](weight_desc_t& w, int col) {
        buffer<u8> tmp;
        q4nx.load_weights(tmp, w.format_name(layer_idx));
        desc.reorder_cpy(w_ptr_begin + w.offset, tmp, col, w.dtype);
        w.load();
    };
    load_q(wd.attn_q, static_cast<int>(desc.D));
    load_q(wd.attn_k, static_cast<int>(desc.D));
    load_q(wd.attn_v, static_cast<int>(desc.D));
    load_q(wd.attn_output, static_cast<int>(desc.DQ));

    {
        u8* w_ptr = w_ptr_begin + wd.ffn_up.offset;
        buffer<u8> w_up;
        buffer<u8> w_gate;
        q4nx.load_weights(w_up, wd.ffn_up.format_name(layer_idx));
        q4nx.load_weights(w_gate, wd.ffn_gate.format_name(layer_idx));
        assert(wd.ffn_up.shape[1] % qwen2_desc::UP_GATE_OUTDIM_REORDER == 0);
        assert(wd.ffn_gate.shape[1] % qwen2_desc::UP_GATE_OUTDIM_REORDER == 0);
        const int slices = static_cast<int>(wd.ffn_up.shape[1]) / qwen2_desc::UP_GATE_OUTDIM_REORDER;
        const size_t slice_size = wd.ffn_up.get_size() / static_cast<size_t>(slices);
        for (int i = 0; i < slices; i++) {
            buffer<u8> up_slice(w_up.data() + i * slice_size, slice_size);
            buffer<u8> gate_slice(w_gate.data() + i * slice_size, slice_size);
            desc.reorder_cpy(w_ptr, up_slice, static_cast<int>(desc.D), wd.ffn_up.dtype);
            w_ptr += slice_size;
            desc.reorder_cpy(w_ptr, gate_slice, static_cast<int>(desc.D), wd.ffn_gate.dtype);
            w_ptr += slice_size;
        }
        wd.ffn_up.load();
        wd.ffn_gate.load();
    }

    load_q(wd.ffn_down, static_cast<int>(desc.intermediate_size));

    u8* rms_base = reinterpret_cast<u8*>(rms_weights.data());
    weight_desc_t* rms_descs[] = {
        &wd.input_layer_norm, &wd.post_attntion_norm,
        &wd.attn_q_bias, &wd.attn_k_bias, &wd.attn_v_bias
    };
    for (weight_desc_t* d : rms_descs) {
        buffer<bf16> w;
        q4nx.load_weights(w, d->format_name(layer_idx));
        std::memcpy(rms_base + d->offset, w.data(), d->get_size());
        d->load();
    }
}

} // namespace

bool qwen2_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance)
{
    if (this->npu == nullptr || this->npu->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& s = *this->aie2;
    s.rms_eps = this->config.get<f32>("rms_norm_eps", 1e-6f);

    this->layer_app_manager = nullptr;
    s.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    s.runner->init(npu_instance, this->config.exec_path, "qwen2");

    rms_weights.resize(desc.num_hidden_layers);
    proj_weights.resize(desc.num_hidden_layers);
    kv_caches.resize(desc.num_hidden_layers);
    s.proj_bos.resize(desc.num_hidden_layers);
    for (size_t i = 0; i < desc.num_hidden_layers; i++) {
        if (s.runner->decode_ready()) {
            s.proj_bos[i] = s.runner->alloc_weight_bo(desc.total_proj_weights_byte_size);
        }
        if (s.proj_bos[i].valid()) {
            proj_weights[i] = buffer<u8>(s.proj_bos[i].ptr, desc.total_proj_weights_byte_size);
        } else {
            proj_weights[i] = buffer<u8>(desc.total_proj_weights_byte_size);
            flm::q4nx::advise_hugepage(proj_weights[i].data(), desc.total_proj_weights_byte_size);
        }
        rms_weights[i] = buffer<bf16>(desc.rms_weights_byte_size / sizeof(bf16));
        kv_caches[i] = buffer<bf16>(desc.get_kv_cache_size(this->MAX_L));
        kv_caches[i].memset((bf16)0.0f);
    }
    x = buffer<bf16>(desc.D);
    this->logits = buffer<bf16>(desc.vocab_size_padded);
    this->logits_valid = buffer<bf16>(this->logits.data(), desc.vocab_size);
    const size_t lm_bytes = desc.get_lm_head_w_size();
    if (s.runner->decode_ready() && (desc.vocab_size % flm::aie2::kQ4MvRowGroup) == 0) {
        s.lm_head_bo = s.runner->alloc_weight_bo(lm_bytes);
    }
    if (s.lm_head_bo.valid()) {
        this->lm_head_weights = buffer<u8>(s.lm_head_bo.ptr, lm_bytes);
    } else {
        this->lm_head_weights = buffer<u8>(lm_bytes);
        flm::q4nx::advise_hugepage(this->lm_head_weights.data(), lm_bytes);
    }
    this->final_rms_weight = buffer<bf16>(desc.D);
    this->V_offset = static_cast<size_t>(this->MAX_L) * desc.DK;
    this->set_context_length(0);
    return true;
}

void qwen2_npu::Impl::_aie2_build_views()
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    s.layers.resize(desc.num_hidden_layers);
    const int D = static_cast<int>(desc.D);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int I = static_cast<int>(desc.intermediate_size);

    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        auto& wd = *desc.weight_desc[i];
        const uint8_t* base = proj_weights[i].data();
        auto& lv = s.layers[i];

        lv.q_proj = qmat{base + wd.attn_q.offset, DQ, D, false, 2, 0, 0};
        lv.q_proj.is_signed = detect_q4_signed(lv.q_proj, false);
        const bool is_s = lv.q_proj.is_signed;
        lv.k_proj = qmat{base + wd.attn_k.offset, DK, D, is_s, 2, 0, 0};
        lv.v_proj = qmat{base + wd.attn_v.offset, DK, D, is_s, 2, 0, 0};
        lv.o_proj = qmat{base + wd.attn_output.offset, D, DQ, is_s, 2, 0, 0};

        const int slices = I / qwen2_desc::UP_GATE_OUTDIM_REORDER;
        const size_t slice_bytes = wd.ffn_up.get_size() / static_cast<size_t>(slices);
        const int slice_rb = qwen2_desc::UP_GATE_OUTDIM_REORDER / QB_ROWS;
        lv.ffn_up = qmat{base + wd.ffn_up.offset, I, D, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_gate = qmat{base + wd.ffn_up.offset + slice_bytes, I, D, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_down = qmat{base + wd.ffn_down.offset, D, I, is_s, 2, 0, 0};
    }

    s.lm_head = qmat{lm_head_weights.data(), static_cast<int>(desc.vocab_size), D, false, 2, 0, 0};
    s.lm_head.is_signed = detect_q4_signed(s.lm_head, false);
}

void qwen2_npu::Impl::_aie2_load_weights(Q4NX& q4nx)
{
    auto& s = *this->aie2;
    const std::string q4nx_path = utils::path_join(this->config.model_path, "model.q4nx");
    flm::q4nx::MappedQ4nxReader reader;
    const bool use_mmap = reader.open(q4nx_path);

    s.mapped_embedding.close();
    bool emb_mapped = false;
    if (use_mmap) {
        emb_mapped = reader.open_embedding("model.embed_tokens.weight",
            static_cast<int>(desc.vocab_size), static_cast<int>(desc.D), s.mapped_embedding);
    } else if (q4nx.has_tensor("model.embed_tokens.weight")) {
        const auto meta = q4nx.get_tensor_metadata("model.embed_tokens.weight");
        const size_t expected = static_cast<size_t>(desc.vocab_size) * static_cast<size_t>(desc.D) * sizeof(uint16_t);
        if (meta.dtype == "BF16" && meta.offsets.size() >= 2 &&
            meta.offsets[1] >= meta.offsets[0] && (meta.offsets[1] - meta.offsets[0]) == expected) {
            emb_mapped = s.mapped_embedding.open(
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
                                             static_cast<int>(desc.D), flm::q4nx::host_threads())) {
            std::memcpy(this->final_rms_weight.data(), s_norm->data, norm_bytes);
            desc.final_norm.load();
            desc.lm_head.load();
            head_loaded = true;
        }
    }
    if (!head_loaded) {
        load_qwen2_head_host_fallback(this->desc, q4nx, this->lm_head_weights, this->final_rms_weight);
    }
    if (s.lm_head_bo.valid()) {
        s.lm_head_bo.sync_to_device();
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

            auto load_q = [&](weight_desc_t& w, int cols) -> bool {
                const auto* sv = reader.view(w.format_name(li));
                const size_t want = w.get_size();
                if (!sv || sv->byte_size != want || want > proj_cap || w.offset > proj_cap - want) return false;
                return flm::q4nx::reorder_q4nx_vblocks2(proj_base + w.offset, sv->data, want, cols);
            };
            auto load_bf16 = [&](weight_desc_t& w) -> bool {
                const auto* sv = reader.view(w.format_name(li));
                const size_t want = w.get_size();
                if (!sv || sv->dtype != "BF16" || sv->byte_size != want || want > rms_cap || w.offset > rms_cap - want) return false;
                std::memcpy(rms_base + w.offset, sv->data, want);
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
                    static_cast<int>(desc.D), static_cast<int>(desc.intermediate_size),
                    qwen2_desc::UP_GATE_OUTDIM_REORDER);

            if (ug_ok &&
                load_q(wd.attn_q, static_cast<int>(desc.D)) &&
                load_q(wd.attn_k, static_cast<int>(desc.D)) &&
                load_q(wd.attn_v, static_cast<int>(desc.D)) &&
                load_q(wd.attn_output, static_cast<int>(desc.DQ)) &&
                load_q(wd.ffn_down, static_cast<int>(desc.intermediate_size)) &&
                load_bf16(wd.input_layer_norm) &&
                load_bf16(wd.post_attntion_norm) &&
                load_bf16(wd.attn_q_bias) &&
                load_bf16(wd.attn_k_bias) &&
                load_bf16(wd.attn_v_bias)) {
                wd.attn_q.load();
                wd.attn_k.load();
                wd.attn_v.load();
                wd.attn_output.load();
                wd.ffn_up.load();
                wd.ffn_gate.load();
                wd.ffn_down.load();
                wd.input_layer_norm.load();
                wd.post_attntion_norm.load();
                wd.attn_q_bias.load();
                wd.attn_k_bias.load();
                wd.attn_v_bias.load();
                layer_loaded[li] = 1;
            }
        }
    }
    reader.close();

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++) {
        if (!layer_loaded[layer_idx]) {
            load_qwen2_layer_host_fallback(
                this->desc, static_cast<int>(layer_idx), q4nx,
                this->proj_weights[layer_idx], this->rms_weights[layer_idx]);
        }
        if (layer_idx < s.proj_bos.size() && s.proj_bos[layer_idx].valid()) {
            s.proj_bos[layer_idx].sync_to_device();
        }
    }
    this->_aie2_build_views();
    this->clear_context();
}

buffer<bf16> qwen2_npu::Impl::_aie2_run(const int* ids, int n, bool want_logits)
{
    using namespace flm::q4nx;
    if (n <= 0) return buffer<bf16>();
    if (current_context_length < 0 ||
        static_cast<uint64_t>(current_context_length) + static_cast<uint64_t>(n) > MAX_L) {
        throw std::runtime_error("qwen2_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    }
    auto& s = *this->aie2;
    const int D = static_cast<int>(desc.D);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DH = static_cast<int>(desc.DH);
    const int I = static_cast<int>(desc.intermediate_size);
    const int nh = static_cast<int>(desc.num_heads);
    const int nkv = static_cast<int>(desc.num_kv_heads);
    const float eps = s.rms_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(DH));
    const int pos0 = this->current_context_length;

    auto ensure_cap = [](std::vector<uint16_t>& buf, size_t need) {
        if (buf.size() < need) buf.resize(need);
    };
    auto& sc = s.scratch;
    ensure_cap(sc.x_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.h_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.mix_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.q, static_cast<size_t>(n) * DQ);
    ensure_cap(sc.k, static_cast<size_t>(n) * DK);
    ensure_cap(sc.v, static_cast<size_t>(n) * DK);
    ensure_cap(sc.attn_o, static_cast<size_t>(n) * DQ);
    ensure_cap(sc.up_buf, static_cast<size_t>(n) * I);
    ensure_cap(sc.gate_buf, static_cast<size_t>(n) * I);

    if (s.mapped_embedding.valid()) {
        s.mapped_embedding.prefetch_tokens(ids, static_cast<size_t>(n));
    }
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= desc.vocab_size) {
            throw std::runtime_error("qwen2_npu: token id out of range");
        }
        if (s.mapped_embedding.valid()) {
            s.mapped_embedding.lookup(ids[t], &sc.x_buf[static_cast<size_t>(t) * D]);
        } else {
            buffer<bf16> row(reinterpret_cast<bf16*>(&sc.x_buf[static_cast<size_t>(t) * D]), static_cast<size_t>(D));
            this->embedding->forward(ids[t], row);
        }
    }

    const int half_dh = DH / 2;
    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        const auto& wd = *desc.weight_desc[li];
        const auto& lv = s.layers[li];
        const uint8_t* rms_base = reinterpret_cast<const uint8_t*>(rms_weights[li].data());
        const uint16_t* pre_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.input_layer_norm.offset);
        const uint16_t* post_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.post_attntion_norm.offset);
        const uint16_t* q_bias = reinterpret_cast<const uint16_t*>(rms_base + wd.attn_q_bias.offset);
        const uint16_t* k_bias = reinterpret_cast<const uint16_t*>(rms_base + wd.attn_k_bias.offset);
        const uint16_t* v_bias = reinterpret_cast<const uint16_t*>(rms_base + wd.attn_v_bias.offset);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], pre_norm, D, eps);
        }

        const auto& pbo = s.proj_bos[li];
        s.runner->linear_bo(sc.q.data(), DQ, lv.q_proj, pbo, wd.attn_q.offset, sc.h_buf.data(), D, n, "q_proj");
        s.runner->linear_bo(sc.k.data(), DK, lv.k_proj, pbo, wd.attn_k.offset, sc.h_buf.data(), D, n, "k_proj");
        s.runner->linear_bo(sc.v.data(), DK, lv.v_proj, pbo, wd.attn_v.offset, sc.h_buf.data(), D, n, "v_proj");

        add_bias_rows_bf16(sc.q.data(), DQ, q_bias, n, DQ);
        add_bias_rows_bf16(sc.k.data(), DK, k_bias, n, DK);
        add_bias_rows_bf16(sc.v.data(), DK, v_bias, n, DK);

        uint16_t* kv = u16p(kv_caches[li].data());
        uint16_t* k_cache = kv;
        uint16_t* v_cache = kv + this->V_offset;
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
                const int pos = pos0 + t;
                for (int j = 0; j < half_dh; j++) {
                    cosv[j] = std::cos(desc.inv_freq[j] * pos);
                    sinv[j] = std::sin(desc.inv_freq[j] * pos);
                }
                for (int hd = 0; hd < nh; hd++) {
                    rope_head(&sc.q[static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH], cosv, sinv, DH);
                }
                for (int kh = 0; kh < nkv; kh++) {
                    rope_head(&sc.k[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH], cosv, sinv, DH);
                }
                std::memcpy(k_cache + static_cast<size_t>(pos) * DK,
                            &sc.k[static_cast<size_t>(t) * DK],
                            static_cast<size_t>(DK) * sizeof(uint16_t));
                std::memcpy(v_cache + static_cast<size_t>(pos) * DK,
                            &sc.v[static_cast<size_t>(t) * DK],
                            static_cast<size_t>(DK) * sizeof(uint16_t));
            }
        }

        gqa_attention_linear_host(sc.attn_o.data(), sc.q.data(), k_cache, v_cache,
                                  n, pos0, desc.num_heads, desc.num_kv_heads, desc.DH, attn_scale, 0);
        s.runner->linear_bo(sc.mix_buf.data(), D, lv.o_proj, pbo, wd.attn_output.offset, sc.attn_o.data(), DQ, n, "o_proj");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], post_norm, D, eps);
        }
        s.runner->linear_swiglu_bo(sc.gate_buf.data(), sc.up_buf.data(), lv.ffn_up, lv.ffn_gate,
                                   pbo, wd.ffn_up.offset, qwen2_desc::UP_GATE_OUTDIM_REORDER, sc.h_buf.data(), D, I, n);
        s.runner->linear_bo(sc.mix_buf.data(), D, lv.ffn_down, pbo, wd.ffn_down.offset, sc.gate_buf.data(), I, n, "ffn_down");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);
    }

    current_context_length += n;
    dirty_rows = std::max(dirty_rows, static_cast<size_t>(current_context_length));
    if (!want_logits) return buffer<bf16>();

    ensure_cap(sc.last, static_cast<size_t>(D));
    rms_norm_vec(sc.last.data(), &sc.x_buf[static_cast<size_t>(n - 1) * D], u16p(final_rms_weight.data()), D, eps);
    s.runner->linear_vec_bo(u16p(logits.data()), s.lm_head, s.lm_head_bo, 0, sc.last.data(), "lm_head");
    return logits_valid;
}

buffer<bf16> qwen2_npu::Impl::_aie2_prefill(std::vector<int>& ids)
{
    if (ids.empty()) return logits_valid;
    auto& s = *this->aie2;
    s.runner->begin_prefill();
    constexpr int CHUNK = 1024;
    const int total = static_cast<int>(ids.size());
    for (int begin = 0; begin < total; begin += CHUNK) {
        const int n = std::min(CHUNK, total - begin);
        const bool last = (begin + n == total);
        (void)_aie2_run(ids.data() + begin, n, last);
    }
    s.runner->end_prefill(total, "qwen2");
    return logits_valid;
}

buffer<bf16> qwen2_npu::Impl::_aie2_get_logits(buffer<bf16>& predict)
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    const int D = static_cast<int>(desc.D);
    if (s.scratch.last.size() < static_cast<size_t>(D)) s.scratch.last.resize(static_cast<size_t>(D));
    rms_norm_vec(s.scratch.last.data(), u16p(predict.data()), u16p(final_rms_weight.data()), D, s.rms_eps);
    s.runner->linear_vec_bo(u16p(logits.data()), s.lm_head, s.lm_head_bo, 0, s.scratch.last.data(), "lm_head");
    return logits_valid;
}

void qwen2_npu::Impl::_aie2_clear_context()
{
    flm::q4nx::host_kv_zero(this->kv_caches, kv_layout(), 0, this->dirty_rows);
    this->dirty_rows = 0;
    this->set_context_length(0);
}

int qwen2_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from)
{
    return flm::q4nx::host_kv_read(state, this->kv_caches, kv_layout(), this->current_context_length, kv_from);
}

int qwen2_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state)
{
    return flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L);
}

int qwen2_npu::Impl::_aie2_write_state(const hybrid_engine_state& state)
{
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

void qwen2_npu::Impl::_aie2_update_max_length(uint32_t MAX_L)
{
    if (MAX_L <= this->MAX_L || this->kv_caches.empty()) return;
    const size_t old_v_off = this->V_offset;
    const size_t old_half = this->kv_caches[0].size() / 2;
    this->MAX_L = MAX_L;
    const size_t new_size = desc.get_kv_cache_size(MAX_L);
    this->V_offset = static_cast<size_t>(MAX_L) * desc.DK;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        buffer<bf16> next(new_size);
        next.memset((bf16)0.0f);
        std::memcpy(static_cast<void*>(next.data()), static_cast<const void*>(this->kv_caches[i].data()), old_half * sizeof(bf16));
        std::memcpy(static_cast<void*>(next.data() + this->V_offset),
                    static_cast<const void*>(this->kv_caches[i].data() + old_v_off), old_half * sizeof(bf16));
        this->kv_caches[i] = std::move(next);
    }
    this->set_context_length(this->current_context_length);
}

void qwen2_npu::Impl::_aie2_register(const void* engine)
{
    if (!this->aie2) return;
    std::lock_guard<std::mutex> lock(g_qwen2_live_mtx);
    g_qwen2_live_flushers[engine] = [impl = this]() {
        if (impl && impl->aie2 && impl->aie2->runner) {
            impl->aie2->runner->flush_profile();
        }
    };
}

void qwen2_npu::Impl::_aie2_unregister(const void* engine)
{
    std::lock_guard<std::mutex> lock(g_qwen2_live_mtx);
    g_qwen2_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void qwen2_npu_flush_profile(void* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_qwen2_live_mtx);
    auto it = g_qwen2_live_flushers.find(engine);
    if (it != g_qwen2_live_flushers.end() && it->second) {
        it->second();
    }
}
