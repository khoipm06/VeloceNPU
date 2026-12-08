// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "lfm2_npu_detail.hpp"

lfm2_npu::Impl::Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L)
    : config(config), npu(npu_instance){
    current_context_length = 0;
    is_checkpoint_valid = false;

    this->desc.build(config);

    this->MAX_L = std::max((uint32_t)MAX_L, desc.min_max_length);
    // make MAX_L a power of 2
    float log2_MAX_L = std::log2(this->MAX_L);
    if (log2_MAX_L != std::floor(log2_MAX_L)){
        this->MAX_L = 1 << ((int)std::floor(log2_MAX_L) + 1);
    }
    MAX_L = this->MAX_L; // synchronize MAX_L

    this->is_aie2 = (npu_instance && npu_instance->get_device_gen() == npu_device::device_npu1);
    this->aie2_rms_eps = this->config.get<f32>("norm_eps", 1e-5f);

    const uint32_t D = desc.D;
    const uint32_t num_hidden_layers = desc.num_hidden_layers;
    rms_weights.resize(num_hidden_layers);
    proj_weights.resize(num_hidden_layers);
    kv_caches.resize(num_hidden_layers);
    rope_rms_weights.resize(num_hidden_layers);
    attn_mask.resize(num_hidden_layers);
    for (uint32_t i = 0; i < num_hidden_layers; i++) attn_mask[i] = is_attn_layer(i);
    const size_t kv_cache_size = desc.get_kv_cache_size(MAX_L);

    if (this->is_aie2) {
        this->layer_app_manager = nullptr;
        this->aie2_runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
        this->aie2_runner->init(npu_instance, config.exec_path, "lfm2");

        const size_t lm_bytes = desc.get_lm_head_w_size();
        if (this->aie2_runner->decode_ready() && (desc.vocab_size % flm::aie2::kQ4MvRowGroup) == 0) {
            this->aie2_lm_head_bo = this->aie2_runner->alloc_weight_bo(lm_bytes);
        }
        if (this->aie2_lm_head_bo.valid()) {
            this->lm_head_weights = buffer<u8>(this->aie2_lm_head_bo.ptr, lm_bytes);
        } else {
            this->lm_head_weights = buffer<u8>(lm_bytes);
            flm::q4nx::advise_hugepage(this->lm_head_weights.data(), lm_bytes);
        }

        this->logits = buffer<bf16>(desc.vocab_size);
        this->final_rms_weight = buffer<bf16>(D);
        this->x = buffer<bf16>(D);
        this->aie2_proj_bos.resize(num_hidden_layers);
        for (uint32_t i = 0; i < num_hidden_layers; i++) {
            if (this->aie2_runner->decode_ready()) {
                this->aie2_proj_bos[i] = this->aie2_runner->alloc_weight_bo(desc.total_proj_weights_byte_size);
            }
            if (this->aie2_proj_bos[i].valid()) {
                proj_weights[i] = buffer<u8>(this->aie2_proj_bos[i].ptr, desc.total_proj_weights_byte_size);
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
        return;
    }

    this->sequence = std::make_unique<lfm2_npu_sequence>(this->desc, config, MAX_L);

    layer_app_manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));
    this->attn_layer = layer_app_manager->create_app();
    this->conv_layer = layer_app_manager->create_app();
    this->lm_head = layer_app_manager->create_app();

    if (!this->npu->is_preemption_enabled()){
        this->layers_run = layer_app_manager->create_runlist();
    }

    this->pctx = std::make_unique<lfm2_prefill_context>(npu, &this->desc, this->sequence.get(), config, this->MAX_L);

    lm_head_weights = lm_head.create_bo_buffer<u8>(desc.get_lm_head_w_size());
    logits = lm_head.create_bo_buffer<bf16>(desc.vocab_size);
    final_rms_weight = lm_head.create_bo_buffer<bf16>(D);

    for (uint32_t i = 0; i < num_hidden_layers; i++){
        proj_weights[i] = conv_layer.create_bo_buffer<u8>(desc.total_proj_weights_byte_size);
        rms_weights[i] = attn_layer.create_bo_buffer<bf16>(desc.rms_weights_byte_size / sizeof(bf16));
        if (is_attn_layer(i)){
            kv_caches[i] = attn_layer.create_bo_buffer<bf16>(kv_cache_size);
        }
        else {
            kv_caches[i] = conv_layer.create_bo_buffer<bf16>(desc.get_conv_cache_size());
        }
        rope_rms_weights[i] = conv_layer.create_bo_buffer<bf16>(desc.rope_rms_weights_byte_size / sizeof(bf16));
        kv_caches[i].memset((bf16)0.0f);
        this->kv_caches[i].sync_to_device();
    }

    x = attn_layer.create_bo_buffer<bf16>(D);

    this->K03_offset = sequence->get_k03_offset();
    this->K47_offset = sequence->get_k47_offset();
    this->V03_offset = sequence->get_v03_offset();
    this->V47_offset = sequence->get_v47_offset();
    this->pctx->set_kv_layout(this->K03_offset, this->K47_offset, this->V03_offset, this->V47_offset);

    this->set_context_length(0);
    this->embedding = std::make_unique<Embedding>(desc.vocab_size, D);

    this->sequence->gen_lm_head_seq(this->lm_head.seq());

    this->lm_head_run = this->lm_head.create_run(this->logits, this->lm_head_weights, this->x, this->final_rms_weight);
}

void lfm2_npu::Impl::_aie2_build_views() {
    using namespace flm::q4nx;
    const int D = static_cast<int>(desc.D);
    const int I = static_cast<int>(desc.intermediate_size);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DV = static_cast<int>(desc.DV);

    aie2_lm_head = {};
    aie2_lm_head.base = lm_head_weights.data();
    aie2_lm_head.rows = static_cast<int>(desc.vocab_size);
    aie2_lm_head.cols = D;
    aie2_lm_head.vblocks = 2;
    aie2_lm_head.is_signed = detect_q4_signed(aie2_lm_head, true);

    aie2_layers.resize(desc.num_hidden_layers);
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

        auto& lw = aie2_layers[i];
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

buffer<bf16> lfm2_npu::Impl::_aie2_run(const int* ids, int n, bool want_logits) {
    using namespace flm::q4nx;
    if (n <= 0) return buffer<bf16>();
    if (static_cast<uint32_t>(current_context_length + n) > MAX_L) {
        throw std::runtime_error("lfm2_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    }
    const int D = static_cast<int>(desc.D);
    const int I = static_cast<int>(desc.intermediate_size);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DH = static_cast<int>(desc.DH);
    const int nh = static_cast<int>(desc.num_heads);
    const int nkv = static_cast<int>(desc.num_kv_heads);
    const int pos0 = current_context_length;
    const float eps = this->aie2_rms_eps;
    const int H = lfm2_desc::CONV_KERNEL_SIZE - 1; // 2
    const int half_dh = DH / 2;

    auto ensure_cap = [](std::vector<uint16_t>& buf, size_t need) {
        if (buf.size() < need) buf.resize(need);
    };
    auto& sc = this->aie2_scratch;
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

    if (this->aie2_mapped_embedding.valid()) {
        this->aie2_mapped_embedding.prefetch_tokens(ids, static_cast<size_t>(n));
    }
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= desc.vocab_size) {
            throw std::runtime_error("lfm2_npu: token id out of range");
        }
        if (this->aie2_mapped_embedding.valid()) {
            this->aie2_mapped_embedding.lookup(ids[t], sc.x_buf.data() + static_cast<size_t>(t) * D);
        } else {
            buffer<bf16> row_view(reinterpret_cast<bf16*>(sc.x_buf.data() + static_cast<size_t>(t) * D), desc.D);
            embedding->forward(ids[t], row_view);
        }
    }

    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        const auto& wd = *desc.weight_desc[li];
        const auto& lw = aie2_layers[li];
        const uint8_t* rms_base = reinterpret_cast<const uint8_t*>(rms_weights[li].data());
        const uint16_t* pre_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.input_layer_norm.offset);
        const uint16_t* post_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.post_attntion_norm.offset);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], pre_norm, D, eps);
        }

        const auto& pbo = aie2_proj_bos[li];
        if (is_attn_layer(li)) {
            aie2_runner->linear_bo(sc.q.data(), DQ, lw.q_proj, pbo, wd.attn_q.offset, sc.h_buf.data(), D, n, "q_proj");
            aie2_runner->linear_bo(sc.k.data(), DK, lw.k_proj, pbo, wd.attn_k.offset, sc.h_buf.data(), D, n, "k_proj");
            aie2_runner->linear_bo(sc.v.data(), DK, lw.v_proj, pbo, wd.attn_v.offset, sc.h_buf.data(), D, n, "v_proj");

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
            aie2_runner->linear_bo(sc.mix_buf.data(), D, lw.o_proj, pbo, wd.attn_output.offset, sc.attn_o.data(), DQ, n, "o_proj");
        } else {
            aie2_runner->linear_bo(sc.bcx.data(), 3 * D, lw.conv_in, pbo, wd.conv_in.offset, sc.h_buf.data(), D, n, "conv_in");

            uint16_t* hist = u16p(kv_caches[li].data());
            std::memcpy(sc.conv_all.data(), hist, static_cast<size_t>(H) * D * sizeof(uint16_t));
            for (int t = 0; t < n; t++) {
                const uint16_t* row = &sc.bcx[static_cast<size_t>(t) * 3 * D];
                uint16_t* dst = &sc.conv_all[static_cast<size_t>(H + t) * D];
                for (int d = 0; d < D; d++) {
                    dst[d] = f2bf(bf2f(row[d]) * bf2f(row[2 * D + d])); // B * x
                }
            }
            // rope_rms_weights[li] holds conv_kernel transposed as [3][D]: tap k multiplies conv_all[t + k].
            const uint16_t* taps = u16p(rope_rms_weights[li].data());
            #pragma omp parallel for if(n >= 4) num_threads(host_threads()) schedule(static)
            for (int t = 0; t < n; t++) {
                const uint16_t* row = &sc.bcx[static_cast<size_t>(t) * 3 * D];
                for (int d = 0; d < D; d++) {
                    float acc = 0.0f;
                    for (int k = 0; k < lfm2_desc::CONV_KERNEL_SIZE; k++) {
                        acc += bf2f(taps[static_cast<size_t>(k) * D + d]) * bf2f(sc.conv_all[static_cast<size_t>(t + k) * D + d]);
                    }
                    const uint16_t cval = f2bf(acc);
                    sc.conv_y[static_cast<size_t>(t) * D + d] = f2bf(bf2f(row[D + d]) * bf2f(cval)); // C * conv
                }
            }
            std::memcpy(hist, &sc.conv_all[static_cast<size_t>(n) * D], static_cast<size_t>(H) * D * sizeof(uint16_t));
            aie2_runner->linear_bo(sc.mix_buf.data(), D, lw.conv_out, pbo, wd.conv_out.offset, sc.conv_y.data(), D, n, "conv_out");
        }

        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], post_norm, D, eps);
        }
        aie2_runner->linear_swiglu_bo(sc.gate_buf.data(), sc.up_buf.data(), lw.ffn_up, lw.ffn_gate,
                                      pbo, wd.ffn_up.offset, lfm2_desc::UP_GATE_OUTDIM_REORDER, sc.h_buf.data(), D, I, n);
        aie2_runner->linear_bo(sc.mix_buf.data(), D, lw.ffn_down, pbo, wd.ffn_down.offset, sc.gate_buf.data(), I, n, "ffn_down");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);
    }

    current_context_length += n;
    dirty_rows = std::max(dirty_rows, static_cast<size_t>(current_context_length));
    if (!want_logits) return buffer<bf16>();

    ensure_cap(sc.last, static_cast<size_t>(D));
    rms_norm_vec(sc.last.data(), &sc.x_buf[static_cast<size_t>(n - 1) * D], u16p(final_rms_weight.data()), D, eps);
    aie2_runner->linear_vec_bo(u16p(logits.data()), aie2_lm_head, aie2_lm_head_bo, 0, sc.last.data(), "lm_head");
    return logits;
}

buffer<bf16> lfm2_npu::Impl::_aie2_prefill(std::vector<int>& ids) {
    if (ids.empty()) return logits;
    aie2_runner->begin_prefill();
    constexpr int CHUNK = 256;
    const int total = static_cast<int>(ids.size());
    for (int begin = 0; begin < total; begin += CHUNK) {
        const int n = std::min(CHUNK, total - begin);
        const bool last = (begin + n == total);
        (void)_aie2_run(ids.data() + begin, n, last);
    }
    aie2_runner->end_prefill(total, "lfm2");
    return logits;
}

void lfm2_npu::Impl::load_weights(Q4NX& q4nx){
    if (!this->is_aie2) {
        this->embedding->init_weights(&q4nx, "model.token_embd");
        this->desc.load_head_weights(q4nx, this->lm_head_weights, this->final_rms_weight);
        for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++){
            this->desc.load_layer_weights(layer_idx, q4nx,
                this->proj_weights[layer_idx],
                this->rms_weights[layer_idx],
                this->rope_rms_weights[layer_idx]);
        }
        this->clear_context();
        return;
    }

    const std::string q4nx_path = utils::path_join(config.model_path, "model.q4nx");
    flm::q4nx::MappedQ4nxReader reader;
    const bool use_mmap = reader.open(q4nx_path);

    bool emb_mapped = false;
    if (use_mmap) {
        emb_mapped = reader.open_embedding("model.token_embd.weight",
            static_cast<int>(desc.vocab_size), static_cast<int>(desc.D), this->aie2_mapped_embedding);
    } else if (q4nx.has_tensor("model.token_embd.weight")) {
        const auto meta = q4nx.get_tensor_metadata("model.token_embd.weight");
        const size_t expected = static_cast<size_t>(desc.vocab_size) * static_cast<size_t>(desc.D) * sizeof(uint16_t);
        if (meta.dtype == "BF16" && meta.offsets.size() >= 2 &&
            meta.offsets[1] >= meta.offsets[0] && (meta.offsets[1] - meta.offsets[0]) == expected) {
            emb_mapped = this->aie2_mapped_embedding.open(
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
        this->desc.load_head_weights(q4nx, this->lm_head_weights, this->final_rms_weight);
    }
    if (this->aie2_lm_head_bo.valid()) {
        this->aie2_lm_head_bo.sync_to_device();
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
                const auto* s = reader.view(w.format_name(li));
                const size_t want = w.get_size();
                if (!s || s->byte_size != want || w.offset + want > proj_cap) return false;
                return flm::q4nx::reorder_q4nx_vblocks2(proj_base + w.offset, s->data, want, cols);
            };
            auto load_bf16 = [&](weight_desc_t& w, u8* dst_base, size_t dst_cap) -> bool {
                const auto* s = reader.view(w.format_name(li));
                const size_t want = w.get_size();
                if (!s || s->dtype != "BF16" || s->byte_size != want || w.offset + want > dst_cap) return false;
                std::memcpy(dst_base + w.offset, s->data, want);
                return true;
            };

            const auto* s_up = reader.view(wd.ffn_up.format_name(li));
            const auto* s_gate = reader.view(wd.ffn_gate.format_name(li));
            const size_t up_bytes = wd.ffn_up.get_size();
            bool ok = s_up && s_gate &&
                s_up->byte_size == up_bytes && s_gate->byte_size == up_bytes &&
                wd.ffn_gate.get_size() == up_bytes &&
                wd.ffn_up.offset + 2 * up_bytes <= proj_cap &&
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
                     wd.conv_kernel.offset + conv_bytes <= rr_cap;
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

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++){
        if (!layer_loaded[layer_idx]) {
            this->desc.load_layer_weights(layer_idx, q4nx,
                this->proj_weights[layer_idx],
                this->rms_weights[layer_idx],
                this->rope_rms_weights[layer_idx]);
        }
        if (layer_idx < this->aie2_proj_bos.size() && this->aie2_proj_bos[layer_idx].valid()) {
            this->aie2_proj_bos[layer_idx].sync_to_device();
        }
    }
    this->_aie2_build_views();
    this->clear_context();
}

void lfm2_npu::Impl::set_context_length(int L){
    this->current_context_length = L;
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(L));
    if (this->is_aie2) {
        return;
    }

    this->sequence->gen_attn_layer_seq(this->attn_layer.seq(), L + 1);
    this->sequence->gen_conv_layer_seq(this->conv_layer.seq(), L + 1);

    this->attn_layer.update_ctrl_seq();
    this->conv_layer.update_ctrl_seq();

    if (!this->npu->is_preemption_enabled()){
        this->layers_run.reset();
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (is_attn_layer(i)){
                this->layers_run.add(this->attn_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
            }
            else{
                this->layers_run.add(this->conv_layer.create_run(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]));
            }
        }
    }

    this->desc.set_rope_weights(L, this->rope_rms_weights);
}

buffer<bf16> lfm2_npu::Impl::forward(int ids){
    if (this->is_aie2) {
        return this->_aie2_run(&ids, 1, true);
    }
    this->embedding->forward(ids, this->x);
    this->x.sync_to_device();

    if (!this->npu->is_preemption_enabled()){
        this->layers_run.execute();
        flm::npu::wait_for_completion(this->layers_run, "layers_run");
    }
    else{
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
            if (is_attn_layer(i)){
                this->attn_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
            else{
                this->conv_layer(this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], this->kv_caches[i]);
            }
        }
    }

    lm_head_run.start();
    this->set_context_length(this->current_context_length + 1);

    flm::npu::wait_for_completion(lm_head_run, "lm_head_run");
    this->logits.sync_from_device();
    return this->logits;
}

buffer<bf16> lfm2_npu::Impl::prefill(std::vector<int>& ids, void* payload){
    if (this->is_aie2) {
        return this->_aie2_prefill(ids);
    }
#ifdef MVPREFILL
    header_print("warning", "Prefilling with Decoder, Slow!");
    return this->_prefill_with_mv(ids);
#else
    return this->_prefill_with_mm(ids);
#endif
}

buffer<bf16> lfm2_npu::Impl::_prefill_with_mv(std::vector<int>& ids){
    for (int i = 0; i < ids.size(); i++){
        this->embedding->forward(ids[i], this->x);
        this->x.sync_to_device();

        if (!this->npu->is_preemption_enabled()){
            this->layers_run.execute();
            flm::npu::wait_for_completion(this->layers_run, "layers_run");
        }
        else{
            for (uint32_t j = 0; j < desc.num_hidden_layers; j++){
                if (is_attn_layer(j)){
                    this->attn_layer(this->x, this->proj_weights[j], this->rms_weights[j], this->rope_rms_weights[j], this->kv_caches[j]);
                }
                else{
                    this->conv_layer(this->x, this->proj_weights[j], this->rms_weights[j], this->rope_rms_weights[j], this->kv_caches[j]);
                }
            }
        }
        this->set_context_length(this->current_context_length + 1);
    }
    buffer<bf16> logits = get_logits(this->x);

    return logits;
}

buffer<bf16> lfm2_npu::Impl::_prefill_with_mm(std::vector<int>& ids){
    int L_effective = ids.size();
    lfm2_prefill_shape shape = this->pctx->setup(L_effective, this->current_context_length);

    // embedding
    for (int i = 0; i < L_effective; i++){
        this->embedding->forward(ids[i], this->pctx->residual_row(i));
    }

    for (uint32_t layer_idx = 0; layer_idx < desc.num_hidden_layers; layer_idx++){
        this->pctx->forward(layer_idx, shape,
            this->proj_weights[layer_idx],
            this->rms_weights[layer_idx],
            this->rope_rms_weights[layer_idx],
            this->kv_caches[layer_idx]);
    }

    buffer<bf16> predict = this->pctx->residual_row(L_effective - 1);
    memcpy(this->x.data(), predict.data(), desc.D * sizeof(bf16));
    this->x.sync_to_device();
    this->final_rms_weight.sync_to_device();
    this->lm_head_weights.sync_to_device();
    buffer<bf16> logits = get_logits(this->x);
    this->set_context_length(this->current_context_length + L_effective);
    return logits;
}

buffer<bf16> lfm2_npu::Impl::get_k_cache(int layer_idx, int idx){
    if (!is_attn_layer(layer_idx)){
        header_print("warning", "Not an attn layer!");
        return buffer<bf16>(0);
    }
    const uint32_t DK = desc.DK;
    if (!this->is_aie2) this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> k_cache(DK);
    bf16* k_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = idx * desc.DH * 4;
    memcpy(static_cast<void*>(k_cache.data()), static_cast<void*>(k_cache_ptr + offset), DK / 2 * sizeof(bf16));
    memcpy(static_cast<void*>(k_cache.data() + DK / 2), static_cast<void*>(k_cache_ptr + offset + K47_offset), DK / 2 * sizeof(bf16));

    return k_cache;
}

buffer<bf16> lfm2_npu::Impl::get_v_cache(int layer_idx, int idx){
    if (!is_attn_layer(layer_idx)){
        header_print("warning", "Not an attn layer!");
        return buffer<bf16>(0);
    }
    const uint32_t DV = desc.DV;
    if (!this->is_aie2) this->kv_caches[layer_idx].sync_from_device();
    buffer<bf16> v_cache(DV);
    bf16* v_cache_ptr = this->kv_caches[layer_idx].data();
    uint32_t offset = idx * desc.DH * 4;
    memcpy(static_cast<void*>(v_cache.data()), static_cast<void*>(v_cache_ptr + offset + V03_offset), DV / 2 * sizeof(bf16));
    memcpy(static_cast<void*>(v_cache.data() + DV / 2), static_cast<void*>(v_cache_ptr + offset + V47_offset), DV / 2 * sizeof(bf16));
    return v_cache;
}

buffer<bf16> lfm2_npu::Impl::get_logits(buffer<bf16>& x){
    if (this->is_aie2) {
        std::vector<uint16_t> last(desc.D);
        flm::q4nx::rms_norm_vec(last.data(), flm::q4nx::u16p(x.data()), flm::q4nx::u16p(final_rms_weight.data()), static_cast<int>(desc.D), this->aie2_rms_eps);
        this->aie2_runner->linear_vec_bo(flm::q4nx::u16p(this->logits.data()), aie2_lm_head, aie2_lm_head_bo, 0, last.data(), "lm_head");
        return this->logits;
    }
    this->lm_head(this->logits, this->lm_head_weights, this->x, this->final_rms_weight);
    logits.sync_from_device();
    return this->logits;
}

void lfm2_npu::Impl::clear_context(){
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!this->is_aie2) this->kv_caches[i].sync_from_device();
        memset(static_cast<void*>(this->kv_caches[i].data()), 0, this->kv_caches[i].size() * sizeof(bf16));
        if (!this->is_aie2) this->kv_caches[i].sync_to_device();
    }
    this->dirty_rows = 0;
    this->set_context_length(0);
}

int lfm2_npu::Impl::get_current_context_length(){
    return this->current_context_length;
}

void lfm2_npu::Impl::_allocate_checkpoint_buffers(){
    this->kv_checkpoint.clear();
    this->kv_checkpoint.resize(desc.num_hidden_layers);
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!is_attn_layer(i)){
            this->kv_checkpoint[i] = this->is_aie2
                ? buffer<bf16>(this->kv_caches[i].size())
                : conv_layer.create_bo_buffer<bf16>(this->kv_caches[i].size());
        }
    }
}

int lfm2_npu::Impl::checkpoint(){
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    if (!is_checkpoint_valid) {
        _allocate_checkpoint_buffers();
    } // lazy allocation of checkpoint buffers, only allocate when checkpoint is called for the first time
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!is_attn_layer(i)){
            if (!this->is_aie2) this->kv_caches[i].sync_from_device();
            memcpy(static_cast<void*>(this->kv_checkpoint[i].data()), static_cast<void*>(this->kv_caches[i].data()), this->kv_caches[i].size() * sizeof(bf16));
            if (!this->is_aie2) this->kv_caches[i].sync_to_device();
        }
    }
    is_checkpoint_valid = true;
    checkpoint_context_length = this->current_context_length;
    return checkpoint_context_length;
}

int lfm2_npu::Impl::restore(){
    if (!is_checkpoint_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!is_attn_layer(i)){
            if (!this->is_aie2) this->kv_caches[i].sync_from_device();
            memcpy(static_cast<void*>(this->kv_caches[i].data()), static_cast<void*>(this->kv_checkpoint[i].data()), this->kv_caches[i].size() * sizeof(bf16));
            if (!this->is_aie2) this->kv_caches[i].sync_to_device();
        }
    }
    this->set_context_length(checkpoint_context_length); // regenerate sequence
    return checkpoint_context_length;
}

void lfm2_npu::Impl::update_max_length(uint32_t MAX_L){
    if (MAX_L <= this->MAX_L){
        header_print("FLM", "New length is shorter than the current length, no need to update!");
        return; // no need to update
	}
    this->MAX_L = MAX_L;
    const size_t kv_cache_size = desc.get_kv_cache_size(MAX_L);
    const size_t original_offsets[4] = {this->K03_offset, this->K47_offset, this->V03_offset, this->V47_offset};
    if (this->is_aie2) {
        const size_t band = static_cast<size_t>(MAX_L) * (desc.DK / 2);
        this->K03_offset = 0;
        this->K47_offset = band;
        this->V03_offset = band * 2;
        this->V47_offset = band * 3;
    } else {
        this->sequence->set_max_length(MAX_L);
        this->K03_offset = this->sequence->get_k03_offset();
        this->K47_offset = this->sequence->get_k47_offset();
        this->V03_offset = this->sequence->get_v03_offset();
        this->V47_offset = this->sequence->get_v47_offset();
    }
    const size_t new_offsets[4] = {this->K03_offset, this->K47_offset, this->V03_offset, this->V47_offset};
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (!is_attn_layer(i)){
            continue; // a conv layer's history does not depend on MAX_L
        }
        // sizes come from this layer's own buffer (layer 0 is a conv layer with a much smaller one)
        if (!this->is_aie2) this->kv_caches[i].sync_from_device();
        const size_t old_quarter = this->kv_caches[i].size() / 4;
        buffer<bf16> kv_cache_temp(this->kv_caches[i].size());
        memcpy(static_cast<void*>(kv_cache_temp.data()), static_cast<void*>(this->kv_caches[i].data()), this->kv_caches[i].size() * sizeof(bf16));
        this->kv_caches[i] = this->is_aie2
            ? buffer<bf16>(kv_cache_size)
            : attn_layer.create_bo_buffer<bf16>(kv_cache_size);
        this->kv_caches[i].memset((bf16)0);
        for (int k = 0; k < 4; k++){
            memcpy(static_cast<void*>(this->kv_caches[i].data() + new_offsets[k]), static_cast<void*>(kv_cache_temp.data() + original_offsets[k]), old_quarter * sizeof(bf16));
        }
        if (!this->is_aie2) this->kv_caches[i].sync_to_device(); // after the copy: the device must see the migrated rows
    }
    if (!this->is_aie2) {
        // both the cache layout and MAX_L are baked into the cached mha sequence
        this->pctx->set_max_length(MAX_L);
        this->pctx->set_kv_layout(this->K03_offset, this->K47_offset, this->V03_offset, this->V47_offset);
    }
    this->set_context_length(this->current_context_length); // regenerate sequence
    this->is_checkpoint_valid = false; // invalidate checkpoint since the underlying buffer has changed
}

kv_row_layout lfm2_npu::Impl::kv_layout() const{
    kv_row_layout l;
    l.DK = desc.DK; l.DV = desc.DV; l.striped = true;
    l.k47 = K47_offset; l.v03 = V03_offset; l.v47 = V47_offset;
    return l;
}

std::unique_ptr<hybrid_engine_state> lfm2_npu::Impl::new_state(){
    size_t conv_layers = 0;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) conv_layers += attn_mask[i] ? 0 : 1;
    return kv_rows_new_state(desc.num_hidden_layers - conv_layers, kv_layout(), conv_layers * desc.get_conv_cache_size() * sizeof(bf16));
}

int lfm2_npu::Impl::read_state(hybrid_engine_state& state, int kv_from){
    header_print_r("FLM", "Reading state at context length " + std::to_string(this->current_context_length) + ", K/V rows from " + std::to_string(kv_from));
    const int length = this->is_aie2
        ? flm::q4nx::host_kv_read(state, this->kv_caches, kv_layout(), this->current_context_length, kv_from, -1, &attn_mask)
        : kv_rows_read(state, this->kv_caches, kv_layout(), this->current_context_length, kv_from, -1, &attn_mask);
    if (length < 0) return -1;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (attn_mask[i]) continue;
        if (!this->is_aie2) this->kv_caches[i].sync_from_device();
        state.state[i] = buffer<bf16>(this->kv_caches[i].size());
        memcpy(static_cast<void*>(state.state[i].data()), static_cast<void*>(this->kv_caches[i].data()), this->kv_caches[i].size() * sizeof(bf16));
    }
    return length;
}

int lfm2_npu::Impl::write_state_kv(const hybrid_engine_state& state){
    return this->is_aie2
        ? flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L, &attn_mask)
        : kv_rows_write(state, this->kv_caches, kv_layout(), this->MAX_L, &attn_mask);
}

int lfm2_npu::Impl::write_state(const hybrid_engine_state& state){
    // check the conv blobs before anything is written
    bool ok = state.state.size() == this->kv_caches.size();
    for (uint32_t i = 0; ok && i < desc.num_hidden_layers; i++){
        if (!attn_mask[i] && state.state[i].size() != this->kv_caches[i].size()) ok = false;
    }
    const int length = ok
        ? (this->is_aie2
            ? flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L, &attn_mask)
            : kv_rows_write(state, this->kv_caches, kv_layout(), this->MAX_L, &attn_mask))
        : -1;
    if (length < 0){
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++){
        if (attn_mask[i]) continue;
        if (!this->is_aie2) this->kv_caches[i].sync_from_device();
        memcpy(static_cast<void*>(this->kv_caches[i].data()), static_cast<const void*>(state.state[i].data()), this->kv_caches[i].size() * sizeof(bf16));
        if (!this->is_aie2) this->kv_caches[i].sync_to_device();
    }
    // rows past the length hold what the requests since the state was read left there: put back the zeros of a fresh engine
    if (this->is_aie2) {
        flm::q4nx::host_kv_zero(this->kv_caches, kv_layout(), static_cast<size_t>(length), this->dirty_rows, &attn_mask);
    } else {
        kv_rows_zero(this->kv_caches, kv_layout(), static_cast<size_t>(length), this->dirty_rows, &attn_mask);
    }
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    return length;
}

///@brief destructor of lfm2_npu
lfm2_npu::Impl::~Impl() = default;

namespace {
std::mutex g_lfm2_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_lfm2_live_flushers;
}

// ===============================================
// Externals for lfm2_npu
// ===============================================
lfm2_npu::lfm2_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L){
    this->_impl = new Impl(config, npu_instance, MAX_L);
    std::lock_guard<std::mutex> lock(g_lfm2_live_mtx);
    g_lfm2_live_flushers[this] = [impl = this->_impl]() {
        if (impl && impl->aie2_runner) {
            impl->aie2_runner->flush_profile();
        }
    };
}

buffer<bf16> lfm2_npu::forward(int ids){
    return this->_impl->forward(ids);
}

buffer<bf16> lfm2_npu::prefill(std::vector<int>& ids, void* payload){
    try {
        buffer<bf16> result = this->_impl->prefill(ids, payload);
        return result;
    }
    catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}

void lfm2_npu::set_context_length(int L){
    this->_impl->set_context_length(L);
}

void lfm2_npu::load_weights(Q4NX& q4nx){
    this->_impl->load_weights(q4nx);
}

void lfm2_npu::update_max_length(uint32_t MAX_L){
    this->_impl->update_max_length(MAX_L);
}

void lfm2_npu::clear_context(){
    this->_impl->clear_context();
}

buffer<bf16> lfm2_npu::get_k_cache(int layer_idx, int idx){
    return this->_impl->get_k_cache(layer_idx, idx);
}

buffer<bf16> lfm2_npu::get_v_cache(int layer_idx, int idx){
    return this->_impl->get_v_cache(layer_idx, idx);
}

int lfm2_npu::get_current_context_length(){
    return this->_impl->get_current_context_length();
}

int lfm2_npu::checkpoint(){
    return this->_impl->checkpoint();
}

int lfm2_npu::restore(){
    return this->_impl->restore();
}

std::unique_ptr<hybrid_engine_state> lfm2_npu::new_state(){
    return this->_impl->new_state();
}

int lfm2_npu::read_state(hybrid_engine_state& state, int kv_from){
    return this->_impl->read_state(state, kv_from);
}

int lfm2_npu::write_state(const hybrid_engine_state& state){
    return this->_impl->write_state(state);
}

int lfm2_npu::write_state_kv(const hybrid_engine_state& state){
    return this->_impl->write_state_kv(state);
}

extern "C" const flm_state_api* lfm2_npu_state_api(void* engine){
    return hybrid_state_api<lfm2_npu>(engine);
}

extern "C" FLM_AIE2_EXPORT void lfm2_npu_flush_profile(void* engine){
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_lfm2_live_mtx);
    auto it = g_lfm2_live_flushers.find(engine);
    if (it != g_lfm2_live_flushers.end() && it->second) {
        it->second();
    }
}

lfm2_npu::~lfm2_npu(){
    {
        std::lock_guard<std::mutex> lock(g_lfm2_live_mtx);
        g_lfm2_live_flushers.erase(this);
    }
    delete this->_impl;
}
