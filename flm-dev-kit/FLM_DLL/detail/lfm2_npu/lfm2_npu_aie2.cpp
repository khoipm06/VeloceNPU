// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for lfm2_npu.

#include "lfm2_npu_aie2.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

std::mutex g_lfm2_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_lfm2_live_flushers;

void load_lfm2_head_host_fallback(
    lfm2_desc& desc,
    Q4NX& q4nx,
    buffer<u8>& lm_head_weights,
    buffer<bf16>& final_rms_weight)
{
    {
        buffer<bf16> w_rms;
        q4nx.load_weights(w_rms, desc.final_norm.name);
        std::memcpy(final_rms_weight.data(), w_rms.data(), desc.D * sizeof(bf16));
        desc.final_norm.load();
    }
    {
        buffer<u8> w_lm_head;
        q4nx.load_weights(w_lm_head, desc.lm_head.name);
        desc.reorder_cpy(lm_head_weights.data(), w_lm_head, static_cast<int>(desc.D), desc.lm_head.dtype);
        desc.lm_head.load();
    }
}

void load_lfm2_layer_host_fallback(
    lfm2_desc& desc,
    int layer_idx,
    Q4NX& q4nx,
    buffer<u8>& proj_weights,
    buffer<bf16>& rms_weights,
    buffer<bf16>& rope_rms_weights)
{
    lfm2_layer_weight_def& wd = *desc.weight_desc[layer_idx];
    u8* w_ptr_begin = proj_weights.data();

    auto load_q = [&](weight_desc_t& w, int col) {
        buffer<u8> tmp;
        q4nx.load_weights(tmp, w.format_name(layer_idx));
        desc.reorder_cpy(w_ptr_begin + w.offset, tmp, col, w.dtype);
        w.load();
    };
    if (wd.is_attn) {
        load_q(wd.attn_q, static_cast<int>(desc.D));
        load_q(wd.attn_k, static_cast<int>(desc.D));
        load_q(wd.attn_v, static_cast<int>(desc.D));
        load_q(wd.attn_output, static_cast<int>(wd.attn_output.shape[0]));
    } else {
        load_q(wd.conv_in, static_cast<int>(desc.D));
        load_q(wd.conv_out, static_cast<int>(desc.D));
    }
    desc.load_mlp_weights(layer_idx, q4nx, w_ptr_begin, proj_weights);

    {
        u8* rms_base = reinterpret_cast<u8*>(rms_weights.data());
        buffer<bf16> w_pre;
        buffer<bf16> w_post;
        q4nx.load_weights(w_pre, wd.input_layer_norm.format_name(layer_idx));
        q4nx.load_weights(w_post, wd.post_attntion_norm.format_name(layer_idx));
        std::memcpy(rms_base + wd.input_layer_norm.offset, w_pre.data(), desc.D * sizeof(bf16));
        std::memcpy(rms_base + wd.post_attntion_norm.offset, w_post.data(), desc.D * sizeof(bf16));
        wd.input_layer_norm.load();
        wd.post_attntion_norm.load();
    }

    u8* rr_base = reinterpret_cast<u8*>(rope_rms_weights.data());
    if (wd.is_attn) {
        buffer<bf16> q_norm;
        buffer<bf16> k_norm;
        q4nx.load_weights(q_norm, wd.attn_q_norm.format_name(layer_idx));
        q4nx.load_weights(k_norm, wd.attn_k_norm.format_name(layer_idx));
        std::memcpy(rr_base + wd.attn_q_norm.offset, q_norm.data(), desc.DH * sizeof(bf16));
        std::memcpy(rr_base + wd.attn_k_norm.offset, k_norm.data(), desc.DH * sizeof(bf16));
        wd.attn_q_norm.load();
        wd.attn_k_norm.load();
    } else {
        buffer<bf16> w_conv;
        q4nx.load_weights(w_conv, wd.conv_kernel.format_name(layer_idx));
        bf16* dst = reinterpret_cast<bf16*>(rr_base + wd.conv_kernel.offset);
        for (int i = 0; i < lfm2_desc::CONV_KERNEL_SIZE; i++) {
            for (uint32_t j = 0; j < desc.D; j++) {
                *dst++ = w_conv[j * lfm2_desc::CONV_KERNEL_SIZE + i];
            }
        }
        wd.conv_kernel.load();
    }
}

} // namespace

bool lfm2_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance)
{
    if (!npu_instance || npu_instance->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& s = *this->aie2;
    s.rms_eps = this->config.get<f32>("norm_eps", 1e-5f);

    const uint32_t D = desc.D;
    const uint32_t num_hidden_layers = desc.num_hidden_layers;
    rms_weights.resize(num_hidden_layers);
    proj_weights.resize(num_hidden_layers);
    kv_caches.resize(num_hidden_layers);
    rope_rms_weights.resize(num_hidden_layers);
    attn_mask.resize(num_hidden_layers);
    for (uint32_t i = 0; i < num_hidden_layers; i++) attn_mask[i] = is_attn_layer(i);
    const size_t kv_cache_size = desc.get_kv_cache_size(this->MAX_L);

    this->layer_app_manager = nullptr;
    s.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    s.runner->init(npu_instance, config.exec_path, "lfm2");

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

    this->logits = buffer<bf16>(desc.vocab_size);
    this->final_rms_weight = buffer<bf16>(D);
    this->x = buffer<bf16>(D);
    s.proj_bos.resize(num_hidden_layers);
    for (uint32_t i = 0; i < num_hidden_layers; i++) {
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
        kv_caches[i] = is_attn_layer(i)
            ? buffer<bf16>(kv_cache_size)
            : buffer<bf16>(desc.get_conv_cache_size());
        kv_caches[i].memset((bf16)0.0f);
        rope_rms_weights[i] = buffer<bf16>(desc.rope_rms_weights_byte_size / sizeof(bf16));
    }
    const size_t band = static_cast<size_t>(this->MAX_L) * (desc.DK / 2);
    this->K03_offset = 0;
    this->K47_offset = band;
    this->V03_offset = band * 2;
    this->V47_offset = band * 3;
    this->set_context_length(0);
    return true;
}

void lfm2_npu::Impl::_aie2_build_views()
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    const int D = static_cast<int>(desc.D);
    const int I = static_cast<int>(desc.intermediate_size);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DV = static_cast<int>(desc.DV);

    s.lm_head = {};
    s.lm_head.base = lm_head_weights.data();
    s.lm_head.rows = static_cast<int>(desc.vocab_size);
    s.lm_head.cols = D;
    s.lm_head.vblocks = 2;
    s.lm_head.is_signed = detect_q4_signed(s.lm_head, true);

    s.layers.resize(desc.num_hidden_layers);
    const int slices = I / lfm2_desc::UP_GATE_OUTDIM_REORDER;
    const int slice_rb = lfm2_desc::UP_GATE_OUTDIM_REORDER / QB_ROWS;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        auto& wd = *desc.weight_desc[i];
        const uint8_t* p = proj_weights[i].data();
        const size_t slice_bytes = wd.ffn_up.get_size() / static_cast<size_t>(slices);

        auto make_view = [](const uint8_t* base, int rows, int cols, bool is_signed) {
            qmat m{};
            m.base = base;
            m.rows = rows;
            m.cols = cols;
            m.is_signed = is_signed;
            m.vblocks = 2;
            return m;
        };

        auto& lw = s.layers[i];
        lw.ffn_up = make_view(p + wd.ffn_up.offset, I, D, true);
        lw.ffn_up.slice_rb = slice_rb;
        lw.ffn_up.slice_stride = 2 * slice_bytes;
        const bool signed_layer = detect_q4_signed(lw.ffn_up, true);
        lw.ffn_up.is_signed = signed_layer;

        lw.ffn_gate = make_view(p + wd.ffn_up.offset + slice_bytes, I, D, signed_layer);
        lw.ffn_gate.slice_rb = slice_rb;
        lw.ffn_gate.slice_stride = 2 * slice_bytes;

        lw.ffn_down = make_view(p + wd.ffn_down.offset, D, I, signed_layer);

        if (is_attn_layer(i)) {
            lw.q_proj = make_view(p + wd.attn_q.offset, DQ, D, signed_layer);
            lw.k_proj = make_view(p + wd.attn_k.offset, DK, D, signed_layer);
            lw.v_proj = make_view(p + wd.attn_v.offset, DV, D, signed_layer);
            lw.o_proj = make_view(p + wd.attn_output.offset, D, DQ, signed_layer);
        } else {
            lw.conv_in = make_view(p + wd.conv_in.offset, 3 * D, D, signed_layer);
            lw.conv_out = make_view(p + wd.conv_out.offset, D, D, signed_layer);
        }
    }
}

void lfm2_npu::Impl::_aie2_load_weights(Q4NX& q4nx)
{
    auto& s = *this->aie2;
    const std::string q4nx_path = utils::path_join(config.model_path, "model.q4nx");
    flm::q4nx::MappedQ4nxReader reader;
    const bool use_mmap = reader.open(q4nx_path);

    s.mapped_embedding.close();
    bool emb_mapped = false;
    if (use_mmap) {
        emb_mapped = reader.open_embedding("model.token_embd.weight",
            static_cast<int>(desc.vocab_size), static_cast<int>(desc.D), s.mapped_embedding);
    } else if (q4nx.has_tensor("model.token_embd.weight")) {
        const auto meta = q4nx.get_tensor_metadata("model.token_embd.weight");
        const size_t expected = static_cast<size_t>(desc.vocab_size) * static_cast<size_t>(desc.D) * sizeof(uint16_t);
        if (meta.dtype == "BF16" && meta.offsets.size() >= 2 &&
            meta.offsets[1] >= meta.offsets[0] && (meta.offsets[1] - meta.offsets[0]) == expected) {
            emb_mapped = s.mapped_embedding.open(
                q4nx_path, meta.offsets[0], static_cast<int>(desc.vocab_size), static_cast<int>(desc.D));
        }
    }
    if (!emb_mapped) {
        this->embedding = std::make_unique<Embedding>(desc.vocab_size, desc.D);
        this->embedding->init_weights(&q4nx, "model.token_embd");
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
        load_lfm2_head_host_fallback(this->desc, q4nx, this->lm_head_weights, this->final_rms_weight);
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
            u8* rr_base = reinterpret_cast<u8*>(this->rope_rms_weights[li].data());
            const size_t rr_cap = this->rope_rms_weights[li].size() * sizeof(bf16);

            auto load_q = [&](weight_desc_t& w, int cols) -> bool {
                const auto* sv = reader.view(w.format_name(li));
                const size_t want = w.get_size();
                if (!sv || sv->byte_size != want || want > proj_cap || w.offset > proj_cap - want) return false;
                return flm::q4nx::reorder_q4nx_vblocks2(proj_base + w.offset, sv->data, want, cols);
            };
            auto load_bf16 = [&](weight_desc_t& w, u8* dst_base, size_t dst_cap) -> bool {
                const auto* sv = reader.view(w.format_name(li));
                const size_t want = w.get_size();
                if (!sv || sv->dtype != "BF16" || sv->byte_size != want || want > dst_cap || w.offset > dst_cap - want) return false;
                std::memcpy(dst_base + w.offset, sv->data, want);
                return true;
            };

            const auto* s_up = reader.view(wd.ffn_up.format_name(li));
            const auto* s_gate = reader.view(wd.ffn_gate.format_name(li));
            const size_t up_bytes = wd.ffn_up.get_size();
            bool ok = s_up && s_gate &&
                s_up->byte_size == up_bytes && s_gate->byte_size == up_bytes &&
                wd.ffn_gate.get_size() == up_bytes &&
                up_bytes <= proj_cap / 2 && wd.ffn_up.offset <= proj_cap - 2 * up_bytes &&
                flm::q4nx::reorder_q4nx_up_gate_vblocks2(
                    proj_base + wd.ffn_up.offset, s_up->data, s_gate->data, up_bytes,
                    static_cast<int>(desc.D), static_cast<int>(desc.intermediate_size),
                    lfm2_desc::UP_GATE_OUTDIM_REORDER) &&
                load_q(wd.ffn_down, static_cast<int>(desc.intermediate_size)) &&
                load_bf16(wd.input_layer_norm, rms_base, rms_cap) &&
                load_bf16(wd.post_attntion_norm, rms_base, rms_cap);

            if (ok && wd.is_attn) {
                ok = load_q(wd.attn_q, static_cast<int>(desc.D)) &&
                     load_q(wd.attn_k, static_cast<int>(desc.D)) &&
                     load_q(wd.attn_v, static_cast<int>(desc.D)) &&
                     load_q(wd.attn_output, static_cast<int>(wd.attn_output.shape[0])) &&
                     load_bf16(wd.attn_q_norm, rr_base, rr_cap) &&
                     load_bf16(wd.attn_k_norm, rr_base, rr_cap);
            } else if (ok) {
                const auto* s_conv = reader.view(wd.conv_kernel.format_name(li));
                const size_t conv_bytes = wd.conv_kernel.get_size();
                const size_t expect_conv = static_cast<size_t>(lfm2_desc::CONV_KERNEL_SIZE) * desc.D * sizeof(uint16_t);
                ok = load_q(wd.conv_in, static_cast<int>(desc.D)) &&
                     load_q(wd.conv_out, static_cast<int>(desc.D)) &&
                     s_conv && s_conv->dtype == "BF16" &&
                     conv_bytes == expect_conv && s_conv->byte_size == conv_bytes &&
                     conv_bytes <= rr_cap && wd.conv_kernel.offset <= rr_cap - conv_bytes;
                if (ok) {
                    u8* dst_conv = rr_base + wd.conv_kernel.offset;
                    for (int k = 0; k < lfm2_desc::CONV_KERNEL_SIZE; k++) {
                        for (uint32_t j = 0; j < desc.D; j++) {
                            const size_t src_idx = static_cast<size_t>(j) * lfm2_desc::CONV_KERNEL_SIZE + k;
                            const size_t dst_idx = static_cast<size_t>(k) * desc.D + j;
                            std::memcpy(dst_conv + dst_idx * sizeof(uint16_t),
                                        s_conv->data + src_idx * sizeof(uint16_t), sizeof(uint16_t));
                        }
                    }
                }
            }

            if (ok) {
                wd.ffn_up.load();
                wd.ffn_gate.load();
                wd.ffn_down.load();
                wd.input_layer_norm.load();
                wd.post_attntion_norm.load();
                if (wd.is_attn) {
                    wd.attn_q.load();
                    wd.attn_k.load();
                    wd.attn_v.load();
                    wd.attn_output.load();
                    wd.attn_q_norm.load();
                    wd.attn_k_norm.load();
                } else {
                    wd.conv_in.load();
                    wd.conv_out.load();
                    wd.conv_kernel.load();
                }
                layer_loaded[li] = 1;
            }
        }
    }
    reader.close();

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++) {
        if (!layer_loaded[layer_idx]) {
            load_lfm2_layer_host_fallback(
                this->desc, static_cast<int>(layer_idx), q4nx,
                this->proj_weights[layer_idx],
                this->rms_weights[layer_idx],
                this->rope_rms_weights[layer_idx]);
        }
        if (layer_idx < s.proj_bos.size() && s.proj_bos[layer_idx].valid()) {
            s.proj_bos[layer_idx].sync_to_device();
        }
    }
    this->_aie2_build_views();
    this->clear_context();
}

buffer<bf16> lfm2_npu::Impl::_aie2_run(const int* ids, int n, bool want_logits)
{
    using namespace flm::q4nx;
    if (n <= 0) return buffer<bf16>();
    if (current_context_length < 0 ||
        static_cast<uint64_t>(current_context_length) + static_cast<uint64_t>(n) > MAX_L) {
        throw std::runtime_error("lfm2_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    }
    auto& s = *this->aie2;
    const int D = static_cast<int>(desc.D);
    const int I = static_cast<int>(desc.intermediate_size);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DH = static_cast<int>(desc.DH);
    const int nh = static_cast<int>(desc.num_heads);
    const int nkv = static_cast<int>(desc.num_kv_heads);
    const int pos0 = current_context_length;
    const float eps = s.rms_eps;
    const int H = lfm2_desc::CONV_KERNEL_SIZE - 1;
    const int half_dh = DH / 2;

    auto ensure_cap = [](std::vector<uint16_t>& buf, size_t need) {
        if (buf.size() < need) buf.resize(need);
    };
    auto& sc = s.scratch;
    ensure_cap(sc.x_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.h_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.mix_buf, static_cast<size_t>(n) * D);
    ensure_cap(sc.up_buf, static_cast<size_t>(n) * I);
    ensure_cap(sc.gate_buf, static_cast<size_t>(n) * I);
    ensure_cap(sc.q, static_cast<size_t>(n) * DQ);
    ensure_cap(sc.k, static_cast<size_t>(n) * DK);
    ensure_cap(sc.v, static_cast<size_t>(n) * DK);
    ensure_cap(sc.attn_o, static_cast<size_t>(n) * DQ);
    ensure_cap(sc.bcx, static_cast<size_t>(n) * 3 * D);
    ensure_cap(sc.conv_y, static_cast<size_t>(n) * D);
    ensure_cap(sc.conv_all, static_cast<size_t>(H + n) * D);

    if (s.mapped_embedding.valid()) {
        s.mapped_embedding.prefetch_tokens(ids, static_cast<size_t>(n));
    }
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= desc.vocab_size) {
            throw std::runtime_error("lfm2_npu: token id out of range");
        }
        if (s.mapped_embedding.valid()) {
            s.mapped_embedding.lookup(ids[t], sc.x_buf.data() + static_cast<size_t>(t) * D);
        } else {
            buffer<bf16> row_view(reinterpret_cast<bf16*>(sc.x_buf.data() + static_cast<size_t>(t) * D), desc.D);
            embedding->forward(ids[t], row_view);
        }
    }

    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        const auto& wd = *desc.weight_desc[li];
        const auto& lw = s.layers[li];
        const uint8_t* rms_base = reinterpret_cast<const uint8_t*>(rms_weights[li].data());
        const uint16_t* pre_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.input_layer_norm.offset);
        const uint16_t* post_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.post_attntion_norm.offset);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], pre_norm, D, eps);
        }

        const auto& pbo = s.proj_bos[li];
        if (is_attn_layer(li)) {
            s.runner->linear_bo(sc.q.data(), DQ, lw.q_proj, pbo, wd.attn_q.offset, sc.h_buf.data(), D, n, "q_proj");
            s.runner->linear_bo(sc.k.data(), DK, lw.k_proj, pbo, wd.attn_k.offset, sc.h_buf.data(), D, n, "k_proj");
            s.runner->linear_bo(sc.v.data(), DK, lw.v_proj, pbo, wd.attn_v.offset, sc.h_buf.data(), D, n, "v_proj");

            const uint8_t* rr_base = reinterpret_cast<const uint8_t*>(rope_rms_weights[li].data());
            const uint16_t* q_norm_w = reinterpret_cast<const uint16_t*>(rr_base + wd.attn_q_norm.offset);
            const uint16_t* k_norm_w = reinterpret_cast<const uint16_t*>(rr_base + wd.attn_k_norm.offset);
            uint16_t* kv = u16p(kv_caches[li].data());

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
            }

            gqa_attention_host(sc.attn_o.data(), sc.q.data(), kv, n, pos0, desc.num_heads, desc.num_kv_heads, desc.DH,
                               K03_offset, K47_offset, V03_offset, V47_offset);
            s.runner->linear_bo(sc.mix_buf.data(), D, lw.o_proj, pbo, wd.attn_output.offset, sc.attn_o.data(), DQ, n, "o_proj");
        } else {
            s.runner->linear_bo(sc.bcx.data(), 3 * D, lw.conv_in, pbo, wd.conv_in.offset, sc.h_buf.data(), D, n, "conv_in");

            uint16_t* hist = u16p(kv_caches[li].data());
            std::memcpy(sc.conv_all.data(), hist, static_cast<size_t>(H) * D * sizeof(uint16_t));
            #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
            for (int t = 0; t < n; t++) {
                const uint16_t* row = &sc.bcx[static_cast<size_t>(t) * 3 * D];
                uint16_t* dst = &sc.conv_all[static_cast<size_t>(H + t) * D];
                int d = 0;
#if FLM_Q4NX_HAS_AVX512
                for (; d + 16 <= D; d += 16) {
                    const __m512 bv = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + d)));
                    const __m512 xv = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + 2 * D + d)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + d), f2bf_512(_mm512_mul_ps(bv, xv)));
                }
#endif
                for (; d < D; d++) {
                    dst[d] = f2bf(bf2f(row[d]) * bf2f(row[2 * D + d]));
                }
            }
            const uint16_t* taps = u16p(rope_rms_weights[li].data());
            #pragma omp parallel for if(n >= 4) num_threads(host_threads()) schedule(static)
            for (int t = 0; t < n; t++) {
                const uint16_t* c_row = &sc.bcx[static_cast<size_t>(t) * 3 * D + D];
                uint16_t* y_row = &sc.conv_y[static_cast<size_t>(t) * D];
                int d = 0;
#if FLM_Q4NX_HAS_AVX512
                for (; d + 16 <= D; d += 16) {
                    __m512 acc = _mm512_mul_ps(
                        bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(taps + d))),
                        bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&sc.conv_all[static_cast<size_t>(t) * D + d]))));
                    for (int k = 1; k < lfm2_desc::CONV_KERNEL_SIZE; k++) {
                        acc = _mm512_fmadd_ps(
                            bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(taps + static_cast<size_t>(k) * D + d))),
                            bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&sc.conv_all[static_cast<size_t>(t + k) * D + d]))),
                            acc);
                    }
                    const __m512 conv_bf = bf16_to_f32_512(f2bf_512(acc));
                    const __m512 cv = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_row + d)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y_row + d), f2bf_512(_mm512_mul_ps(cv, conv_bf)));
                }
#endif
                for (; d < D; d++) {
                    float acc = 0.0f;
                    for (int k = 0; k < lfm2_desc::CONV_KERNEL_SIZE; k++) {
                        acc += bf2f(taps[static_cast<size_t>(k) * D + d]) * bf2f(sc.conv_all[static_cast<size_t>(t + k) * D + d]);
                    }
                    const uint16_t cval = f2bf(acc);
                    y_row[d] = f2bf(bf2f(c_row[d]) * bf2f(cval));
                }
            }
            std::memcpy(hist, &sc.conv_all[static_cast<size_t>(n) * D], static_cast<size_t>(H) * D * sizeof(uint16_t));
            s.runner->linear_bo(sc.mix_buf.data(), D, lw.conv_out, pbo, wd.conv_out.offset, sc.conv_y.data(), D, n, "conv_out");
        }

        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], post_norm, D, eps);
        }
        s.runner->linear_swiglu_bo(sc.gate_buf.data(), sc.up_buf.data(), lw.ffn_up, lw.ffn_gate,
                                   pbo, wd.ffn_up.offset, lfm2_desc::UP_GATE_OUTDIM_REORDER, sc.h_buf.data(), D, I, n);
        s.runner->linear_bo(sc.mix_buf.data(), D, lw.ffn_down, pbo, wd.ffn_down.offset, sc.gate_buf.data(), I, n, "ffn_down");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);
    }

    current_context_length += n;
    dirty_rows = std::max(dirty_rows, static_cast<size_t>(current_context_length));
    if (!want_logits) return buffer<bf16>();

    ensure_cap(sc.last, static_cast<size_t>(D));
    rms_norm_vec(sc.last.data(), &sc.x_buf[static_cast<size_t>(n - 1) * D], u16p(final_rms_weight.data()), D, eps);
    s.runner->linear_vec_bo(u16p(logits.data()), s.lm_head, s.lm_head_bo, 0, sc.last.data(), "lm_head");
    return logits;
}

buffer<bf16> lfm2_npu::Impl::_aie2_prefill(std::vector<int>& ids)
{
    if (ids.empty()) return logits;
    auto& s = *this->aie2;
    s.runner->begin_prefill();
    constexpr int CHUNK = 1024;
    const int total = static_cast<int>(ids.size());
    for (int begin = 0; begin < total; begin += CHUNK) {
        const int n = std::min(CHUNK, total - begin);
        const bool last = (begin + n == total);
        (void)_aie2_run(ids.data() + begin, n, last);
    }
    s.runner->end_prefill(total, "lfm2");
    return logits;
}

buffer<bf16> lfm2_npu::Impl::_aie2_get_logits(buffer<bf16>& predict)
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    const int D = static_cast<int>(desc.D);
    if (s.scratch.last.size() < static_cast<size_t>(D)) s.scratch.last.resize(static_cast<size_t>(D));
    rms_norm_vec(s.scratch.last.data(), u16p(predict.data()), u16p(final_rms_weight.data()), D, s.rms_eps);
    s.runner->linear_vec_bo(u16p(logits.data()), s.lm_head, s.lm_head_bo, 0, s.scratch.last.data(), "lm_head");
    return logits;
}

void lfm2_npu::Impl::_aie2_clear_context()
{
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        std::memset(static_cast<void*>(this->kv_caches[i].data()), 0, this->kv_caches[i].size() * sizeof(bf16));
    }
    this->dirty_rows = 0;
    this->set_context_length(0);
}

void lfm2_npu::Impl::_aie2_allocate_checkpoint_buffers()
{
    this->kv_checkpoint.clear();
    this->kv_checkpoint.resize(desc.num_hidden_layers);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (!is_attn_layer(i)) {
            this->kv_checkpoint[i] = buffer<bf16>(this->kv_caches[i].size());
        }
    }
}

int lfm2_npu::Impl::_aie2_checkpoint()
{
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    if (!is_checkpoint_valid) {
        this->_aie2_allocate_checkpoint_buffers();
    }
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (!is_attn_layer(i)) {
            std::memcpy(static_cast<void*>(this->kv_checkpoint[i].data()),
                        static_cast<const void*>(this->kv_caches[i].data()),
                        this->kv_caches[i].size() * sizeof(bf16));
        }
    }
    is_checkpoint_valid = true;
    checkpoint_context_length = this->current_context_length;
    return checkpoint_context_length;
}

int lfm2_npu::Impl::_aie2_restore()
{
    if (!is_checkpoint_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (!is_attn_layer(i)) {
            std::memcpy(static_cast<void*>(this->kv_caches[i].data()),
                        static_cast<const void*>(this->kv_checkpoint[i].data()),
                        this->kv_caches[i].size() * sizeof(bf16));
        }
    }
    this->set_context_length(checkpoint_context_length);
    return checkpoint_context_length;
}

void lfm2_npu::Impl::_aie2_update_max_length(uint32_t MAX_L)
{
    if (MAX_L <= this->MAX_L || this->kv_caches.empty()) return;
    this->MAX_L = MAX_L;
    const size_t kv_cache_size = desc.get_kv_cache_size(MAX_L);
    const size_t original_offsets[4] = {this->K03_offset, this->K47_offset, this->V03_offset, this->V47_offset};
    const size_t band = static_cast<size_t>(MAX_L) * (desc.DK / 2);
    this->K03_offset = 0;
    this->K47_offset = band;
    this->V03_offset = band * 2;
    this->V47_offset = band * 3;
    const size_t new_offsets[4] = {this->K03_offset, this->K47_offset, this->V03_offset, this->V47_offset};
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (!is_attn_layer(i)) continue;
        const size_t old_quarter = this->kv_caches[i].size() / 4;
        buffer<bf16> next(kv_cache_size);
        next.memset((bf16)0);
        for (int k = 0; k < 4; k++) {
            std::memcpy(static_cast<void*>(next.data() + new_offsets[k]),
                        static_cast<const void*>(this->kv_caches[i].data() + original_offsets[k]),
                        old_quarter * sizeof(bf16));
        }
        this->kv_caches[i] = std::move(next);
    }
    this->set_context_length(this->current_context_length);
    this->is_checkpoint_valid = false;
}

int lfm2_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from)
{
    const int length = flm::q4nx::host_kv_read(state, this->kv_caches, kv_layout(), this->current_context_length, kv_from, -1, &attn_mask);
    if (length < 0) return -1;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (attn_mask[i]) continue;
        state.state[i] = buffer<bf16>(this->kv_caches[i].size());
        std::memcpy(static_cast<void*>(state.state[i].data()),
                    static_cast<const void*>(this->kv_caches[i].data()),
                    this->kv_caches[i].size() * sizeof(bf16));
    }
    return length;
}

int lfm2_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state)
{
    return flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L, &attn_mask);
}

int lfm2_npu::Impl::_aie2_write_state(const hybrid_engine_state& state)
{
    bool ok = state.state.size() == this->kv_caches.size();
    for (uint32_t i = 0; ok && i < desc.num_hidden_layers; i++) {
        if (!attn_mask[i] && state.state[i].size() != this->kv_caches[i].size()) ok = false;
    }
    const int length = ok ? flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L, &attn_mask) : -1;
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (attn_mask[i]) continue;
        std::memcpy(static_cast<void*>(this->kv_caches[i].data()),
                    static_cast<const void*>(state.state[i].data()),
                    this->kv_caches[i].size() * sizeof(bf16));
    }
    flm::q4nx::host_kv_zero(this->kv_caches, kv_layout(), static_cast<size_t>(length), this->dirty_rows, &attn_mask);
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    return length;
}

void lfm2_npu::Impl::_aie2_register(const void* engine)
{
    if (!this->aie2) return;
    std::lock_guard<std::mutex> lock(g_lfm2_live_mtx);
    g_lfm2_live_flushers[engine] = [impl = this]() {
        if (impl && impl->aie2 && impl->aie2->runner) {
            impl->aie2->runner->flush_profile();
        }
    };
}

void lfm2_npu::Impl::_aie2_unregister(const void* engine)
{
    std::lock_guard<std::mutex> lock(g_lfm2_live_mtx);
    g_lfm2_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void lfm2_npu_flush_profile(void* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_lfm2_live_mtx);
    auto it = g_lfm2_live_flushers.find(engine);
    if (it != g_lfm2_live_flushers.end() && it->second) {
        it->second();
    }
}
