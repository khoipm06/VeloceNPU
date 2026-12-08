// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "lfm3_npu_detail.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cstdio>

using namespace lfm3_cpu;

namespace {

template <class Caches>
void host_kv_zero(Caches& kv_caches, const kv_row_layout& l, size_t from, size_t to, const std::vector<bool>* attn) {
    if (!l.valid() || to <= from) return;
    const size_t rows = to - from;
    for (size_t i = 0; i < kv_caches.size(); i++) {
        if (!kv_rows_layer(attn, i)) continue;
        bf16* kv = kv_caches[i].data();
        if (l.striped) {
            const size_t stride = l.stride();
            for (size_t plane : {size_t(0), l.k47, l.v03, l.v47}) {
                std::memset(kv + plane + from * stride, 0, rows * stride * sizeof(bf16));
            }
        } else {
            std::memset(kv + from * l.DK, 0, rows * l.DK * sizeof(bf16));
            std::memset(kv + l.v_offset + from * l.DV, 0, rows * l.DV * sizeof(bf16));
        }
    }
}

template <class Caches>
int host_kv_read(hybrid_engine_state& st, Caches& kv_caches, const kv_row_layout& l, int length, int kv_from,
                 int general_token_idx, const std::vector<bool>* attn) {
    if (!l.valid()) return -1;
    kv_from = std::clamp(kv_from, 0, length);
    const size_t rows = static_cast<size_t>(length - kv_from);
    const size_t layers = kv_caches.size();
    st.state.assign(layers, buffer<bf16>());
    st.kv_k.resize(layers);
    st.kv_v.resize(layers);
    for (size_t i = 0; i < layers; i++) {
        if (rows == 0 || !kv_rows_layer(attn, i)) {
            st.kv_k[i] = buffer<bf16>();
            st.kv_v[i] = buffer<bf16>();
            continue;
        }
        if (st.kv_k[i].size() != rows * l.DK) st.kv_k[i] = buffer<bf16>(rows * l.DK);
        if (st.kv_v[i].size() != rows * l.DV) st.kv_v[i] = buffer<bf16>(rows * l.DV);
        kv_rows_copy(kv_caches[i].data(), l, static_cast<size_t>(kv_from), rows,
                     st.kv_k[i].data(), st.kv_v[i].data(), true);
    }
    st.filled = true;
    st.context_length = length;
    st.kv_from = kv_from;
    st.general_token_idx = general_token_idx >= 0 ? general_token_idx : length;
    return length;
}

template <class Caches>
int host_kv_write(const hybrid_engine_state& st, Caches& kv_caches, const kv_row_layout& l, size_t max_length,
                  const std::vector<bool>* attn) {
    if (!kv_rows_fits(st, kv_caches, l, max_length, attn)) return -1;
    const size_t rows = static_cast<size_t>(st.context_length - st.kv_from);
    if (rows == 0) return st.context_length;
    for (size_t i = 0; i < kv_caches.size(); i++) {
        if (!kv_rows_layer(attn, i)) continue;
        kv_rows_copy(kv_caches[i].data(), l, static_cast<size_t>(st.kv_from), rows,
                     const_cast<bf16*>(st.kv_k[i].data()), const_cast<bf16*>(st.kv_v[i].data()), false);
    }
    return st.context_length;
}

} // namespace

lfm3_npu::Impl::Impl(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L)
    : config(config), npu(npu_instance) {
    this->desc.build(config);
    this->MAX_L = std::max<uint32_t>((uint32_t)MAX_L, 1u);
    // MAX_L is a power of two like the other engines (the attention kernel's cache layout is sized by it)
    if (npu_instance) {
        uint32_t m = 1;
        while (m < this->MAX_L) m <<= 1;
        this->MAX_L = m;
    }

    // NPU prefill & AIE2 decode stages: LFM3_PREFILL = host | aie2 | mm | mm+attn | mm+attn+swa
    if (npu_instance) {
        const bool is_aie2 = (npu_instance->get_device_gen() == npu_device::device_npu1);
        std::string mode = is_aie2 ? "aie2" : "mm+attn+swa";
        if (const char* e = std::getenv("LFM3_PREFILL")) mode = e;
        int lfm3_prefill_min_override = -1;
        if (const char* e = std::getenv("LFM3_PREFILL_MIN")) {
            npu_prefill_min = std::atoi(e);
            lfm3_prefill_min_override = std::max(1, std::atoi(e));
        }
        const bool lfm3_verify = (std::getenv("LFM3_VERIFY") && std::atoi(std::getenv("LFM3_VERIFY")) != 0);
        const bool lfm3_profile = (std::getenv("LFM3_PROFILE") && std::atoi(std::getenv("LFM3_PROFILE")) != 0);

        if (is_aie2 || mode == "aie2") {
            aie2_runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
            aie2_runner->init(npu_instance, config.exec_path, "lfm3",
                              lfm3_prefill_min_override > 0 ? lfm3_prefill_min_override : 96,
                              0, 0, nullptr, true, mode == "host", lfm3_profile, lfm3_verify);
            if (lfm3_prefill_min_override > 0) aie2_runner->set_prefill_min(lfm3_prefill_min_override);
            if (lfm3_verify) aie2_runner->set_verify(true);
            if (lfm3_profile) aie2_runner->set_profile(true);
        } else if (mode != "host") {
            const std::string dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
            bool present = true;
            for (const char* f : {"mm.xclbin", "dequant.xclbin", "attn.xclbin"})
                present = present && std::filesystem::exists(utils::path_join(dir, f));
            if (!present) {
                header_print("FLM", "lfm3: mm/dequant/attn xclbins not found in " + dir + ", running prefill on the host");
            } else {
                pctx = std::make_unique<lfm3_prefill_ctx>(npu_instance, &desc, config, this->MAX_L);
                stage_attn_full = mode.find("attn") != std::string::npos;
                stage_attn_swa = mode.find("swa") != std::string::npos;
                header_print("FLM", "lfm3 prefill stages: mm" + std::string(stage_attn_full ? "+attn" : "") + std::string(stage_attn_swa ? "+swa" : ""));
            }
        }
    }

    init_decode();

    const uint32_t L = desc.num_hidden_layers;
    this->layers.resize(L);
    this->kv_cache.resize(L);
    this->conv_index.assign(L, -1);
    this->attn_mask.resize(L);
    for (uint32_t i = 0; i < L; i++) this->attn_mask[i] = desc.is_attn_layer(i);
    int nconv = 0;
    for (uint32_t i = 0; i < L; i++) {
        layers[i].kind = desc.kinds[i];
        if (desc.is_attn_layer(i)) {
            kv_cache[i] = alloc_kv(2 * desc.kv_cache_elems(this->MAX_L) + (size_t)KV_SLACK_TOKENS * (desc.DK / 2));
            kv_cache[i].memset((bf16)0.0f);
            if (kv_on_device()) kv_cache[i].sync_to_device();
        } else {
            conv_index[i] = nconv++;
        }
    }
    conv_hist.resize(nconv);
    for (auto& h : conv_hist) {
        h = buffer<bf16>((size_t)(desc.conv_kernel - 1) * desc.D);
        h.memset((bf16)0.0f);
    }
}

lfm3_npu::Impl::~Impl() = default;

void lfm3_npu::Impl::load_weights(Q4NX& q4nx) {
    const int D = desc.D, I = desc.intermediate_size, DQ = desc.DQ, DK = desc.DK;
    const std::string q4nx_path = utils::path_join(config.model_path, "model.q4nx");
    flm::q4nx::MappedQ4nxReader reader;
    const bool use_mmap = reader.open(q4nx_path);

    // Zero-copy mmap of model.token_embd.weight avoids copying 524 MB into anonymous RAM on startup.
    bool emb_mapped = false;
    if (use_mmap) {
        emb_mapped = reader.open_embedding("model.token_embd.weight", static_cast<int>(desc.vocab_size), D, mapped_embedding);
    }
    if (!emb_mapped) {
        embedding = Embedding(static_cast<int>(desc.vocab_size), D);
        this->embedding.init_weights(&q4nx, "model.token_embd");
    }

    if (use_mmap) {
        lfm3_load_bf16_raw(reader, final_norm, "model.embedding_norm.weight", D);
    } else {
        lfm3_load_bf16(q4nx, final_norm, "model.embedding_norm.weight", D);
    }

    // Load tied lm_head (Q4_1 unsigned). On AIE2 with Q4MatvecEngine active, reorder directly into a
    // persistent vblocks=2 host_only XRT BO (skipping lm_head_blob duplication); on AIE2P / host-only,
    // preserve plain vblocks=1 lm_head_blob expected by build_decode_weights().
    const size_t lm_want = lfm3_desc::qbytes(desc.vocab_size, D);
    const bool use_aie2_bo = aie2_runner && aie2_runner->decode_ready() && !proj_on_device();
    if (use_aie2_bo && !decode_npu && (desc.vocab_size % flm::aie2::kQ4MvRowGroup) == 0) {
        lm_head_bo = aie2_runner->alloc_weight_bo(lm_want);
    }
    if (lm_head_bo.valid()) {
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
        const size_t rbs = desc.vocab_size / QB_ROWS;
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (long rpair = 0; rpair < static_cast<long>(rbs / 2); rpair++) {
            const size_t r = static_cast<size_t>(rpair) * 2;
            uint8_t* dst_pair = lm_head_bo.ptr + static_cast<size_t>(rpair) * static_cast<size_t>(cbs) * 2 * QB_BYTES;
            for (int c = 0; c < cbs; c++) {
                std::memcpy(dst_pair + static_cast<size_t>(c) * 2 * QB_BYTES,
                            lm_src + (r * static_cast<size_t>(cbs) + static_cast<size_t>(c)) * QB_BYTES, QB_BYTES);
                std::memcpy(dst_pair + (static_cast<size_t>(c) * 2 + 1) * QB_BYTES,
                            lm_src + ((r + 1) * static_cast<size_t>(cbs) + static_cast<size_t>(c)) * QB_BYTES, QB_BYTES);
            }
        }
        lm_head_bo.sync_to_device();
        lm_head.base = lm_head_bo.ptr;
        lm_head.rows = static_cast<int>(desc.vocab_size);
        lm_head.cols = D;
        lm_head.is_signed = false;
        lm_head.vblocks = 2;
    } else {
        if (use_mmap) {
            const auto* s = reader.view("lm_head.weight");
            if (!s || s->byte_size != lm_want) throw std::runtime_error("lfm3: lm_head.weight has the wrong size");
            lm_head_blob = bytes(lm_want);
            flm::q4nx::advise_hugepage(lm_head_blob.data(), lm_want);
            std::memcpy(lm_head_blob.data(), s->data, lm_want);
        } else {
            q4nx.load_weights(lm_head_blob, "lm_head.weight");
            if (lm_head_blob.size() != lm_want) throw std::runtime_error("lfm3: lm_head.weight has the wrong size");
            flm::q4nx::advise_hugepage(lm_head_blob.data(), lm_head_blob.size());
        }
        lm_head.base = reinterpret_cast<const uint8_t*>(lm_head_blob.data());
        lm_head.rows = static_cast<int>(desc.vocab_size);
        lm_head.cols = D;
        lm_head.is_signed = false;
        lm_head.vblocks = 1;
    }

    // Allocate per-layer projection buffers (persistent host_only BO on AIE2, else alloc_proj) upfront.
    const size_t pbytes = desc.proj_bytes();
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        lfm3_layer_weights& w = layers[i];
        if (use_aie2_bo) {
            w.proj_bo = aie2_runner->alloc_weight_bo(pbytes);
        }
        if (!w.proj_bo.valid()) {
            w.proj = this->alloc_proj(pbytes);
            if (!proj_on_device()) {
                flm::q4nx::advise_hugepage(w.proj.data(), pbytes);
            }
        }
    }

    if (use_mmap) {
        std::mutex err_mtx;
        std::string first_err;
        #pragma omp parallel for num_threads(host_threads()) schedule(dynamic, 1)
        for (int li = 0; li < static_cast<int>(desc.num_hidden_layers); li++) {
            try {
                const uint32_t i = static_cast<uint32_t>(li);
                lfm3_layer_weights& w = layers[i];
                const std::string n = "model.layers." + std::to_string(i) + ".";
                lfm3_load_bf16_raw(reader, w.operator_norm, n + "operator_norm.weight", D);
                lfm3_load_bf16_raw(reader, w.post_operator_norm, n + "post_operator_norm.weight", D);
                lfm3_load_bf16_raw(reader, w.ffn_norm, n + "ffn_norm.weight", D);
                lfm3_load_bf16_raw(reader, w.post_ffn_norm, n + "post_ffn_norm.weight", D);

                uint8_t* proj = w.proj_bo.valid() ? w.proj_bo.ptr : reinterpret_cast<uint8_t*>(w.proj.data());
                const size_t cap = w.proj_bo.valid() ? w.proj_bo.bytes : w.proj.size();
                lfm3_load_up_gate_raw(reader, desc, proj + desc.upgate_off(),
                                      n + "feed_forward.w3.weight", n + "feed_forward.w1.weight");
                lfm3_load_into_raw(reader, proj + desc.down_off(), cap - desc.down_off(),
                                   n + "feed_forward.w2.weight", D, I);
                const size_t slice = desc.up_gate_slice_bytes();
                for (int g = 0; g < 2; g++) {
                    lfm3_cpu::qmat& m = g == 0 ? w.w3 : w.w1;
                    m = lfm3_view_ptr(proj, desc.upgate_off() + static_cast<size_t>(g) * slice, I, D);
                    m.slice_rb = lfm3_desc::UP_GATE_SLICE_ROWS / lfm3_cpu::QB_ROWS;
                    m.slice_stride = 2 * slice;
                }
                w.w2 = lfm3_view_ptr(proj, desc.down_off(), D, I);

                if (w.is_attn()) {
                    lfm3_load_into_raw(reader, proj + desc.q_off(), cap - desc.q_off(), n + "self_attn.q_proj.weight", DQ, D);
                    lfm3_load_into_raw(reader, proj + desc.k_off(), cap - desc.k_off(), n + "self_attn.k_proj.weight", DK, D);
                    lfm3_load_into_raw(reader, proj + desc.v_off(), cap - desc.v_off(), n + "self_attn.v_proj.weight", DK, D);
                    lfm3_load_into_raw(reader, proj + desc.slot1_off(), cap - desc.slot1_off(), n + "self_attn.o_proj.weight", D, DQ);
                    w.q_proj = lfm3_view_ptr(proj, desc.q_off(), DQ, D);
                    w.k_proj = lfm3_view_ptr(proj, desc.k_off(), DK, D);
                    w.v_proj = lfm3_view_ptr(proj, desc.v_off(), DK, D);
                    w.o_proj = lfm3_view_ptr(proj, desc.slot1_off(), D, DQ);
                    lfm3_load_bf16_raw(reader, w.q_norm, n + "self_attn.q_norm.weight", desc.DH);
                    lfm3_load_bf16_raw(reader, w.k_norm, n + "self_attn.k_norm.weight", desc.DH);
                    lfm3_load_bf16_raw(reader, w.gate_proj, n + "self_attn.gate_proj.weight", static_cast<size_t>(desc.num_heads) * D);
                } else {
                    lfm3_load_into_raw(reader, proj + desc.slot0_off(), cap, n + "conv.in_proj.weight", 3 * D, D);
                    lfm3_load_into_raw(reader, proj + desc.slot1_off(), cap - desc.slot1_off(), n + "conv.out_proj.weight", D, D);
                    w.conv_in = lfm3_view_ptr(proj, desc.slot0_off(), 3 * D, D);
                    w.conv_out = lfm3_view_ptr(proj, desc.slot1_off(), D, D);
                    lfm3_load_bf16_raw(reader, w.conv_taps, n + "conv.conv.weight", static_cast<size_t>(D) * desc.conv_kernel);
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (first_err.empty()) first_err = e.what();
            }
        }
        if (!first_err.empty()) throw std::runtime_error(first_err);
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
            if (layers[i].proj_bo.valid()) layers[i].proj_bo.sync_to_device();
            else this->sync_proj(layers[i].proj);
        }
    } else {
        for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
            lfm3_layer_weights& w = layers[i];
            const std::string n = "model.layers." + std::to_string(i) + ".";
            lfm3_load_bf16(q4nx, w.operator_norm, n + "operator_norm.weight", D);
            lfm3_load_bf16(q4nx, w.post_operator_norm, n + "post_operator_norm.weight", D);
            lfm3_load_bf16(q4nx, w.ffn_norm, n + "ffn_norm.weight", D);
            lfm3_load_bf16(q4nx, w.post_ffn_norm, n + "post_ffn_norm.weight", D);

            uint8_t* proj = w.proj_bo.valid() ? w.proj_bo.ptr : reinterpret_cast<uint8_t*>(w.proj.data());
            const size_t cap = w.proj_bo.valid() ? w.proj_bo.bytes : w.proj.size();
            lfm3_load_up_gate(q4nx, desc, proj + desc.upgate_off(), n + "feed_forward.w3.weight", n + "feed_forward.w1.weight");
            lfm3_load_into(q4nx, proj + desc.down_off(), cap - desc.down_off(), n + "feed_forward.w2.weight", D, I);
            const size_t slice = desc.up_gate_slice_bytes();
            for (int g = 0; g < 2; g++) {
                lfm3_cpu::qmat& m = g == 0 ? w.w3 : w.w1;
                m = lfm3_view_ptr(proj, desc.upgate_off() + static_cast<size_t>(g) * slice, I, D);
                m.slice_rb = lfm3_desc::UP_GATE_SLICE_ROWS / lfm3_cpu::QB_ROWS;
                m.slice_stride = 2 * slice;
            }
            w.w2 = lfm3_view_ptr(proj, desc.down_off(), D, I);

            if (w.is_attn()) {
                lfm3_load_into(q4nx, proj + desc.q_off(), cap - desc.q_off(), n + "self_attn.q_proj.weight", DQ, D);
                lfm3_load_into(q4nx, proj + desc.k_off(), cap - desc.k_off(), n + "self_attn.k_proj.weight", DK, D);
                lfm3_load_into(q4nx, proj + desc.v_off(), cap - desc.v_off(), n + "self_attn.v_proj.weight", DK, D);
                lfm3_load_into(q4nx, proj + desc.slot1_off(), cap - desc.slot1_off(), n + "self_attn.o_proj.weight", D, DQ);
                w.q_proj = lfm3_view_ptr(proj, desc.q_off(), DQ, D);
                w.k_proj = lfm3_view_ptr(proj, desc.k_off(), DK, D);
                w.v_proj = lfm3_view_ptr(proj, desc.v_off(), DK, D);
                w.o_proj = lfm3_view_ptr(proj, desc.slot1_off(), D, DQ);
                lfm3_load_bf16(q4nx, w.q_norm, n + "self_attn.q_norm.weight", desc.DH);
                lfm3_load_bf16(q4nx, w.k_norm, n + "self_attn.k_norm.weight", desc.DH);
                lfm3_load_bf16(q4nx, w.gate_proj, n + "self_attn.gate_proj.weight", static_cast<size_t>(desc.num_heads) * D);
            } else {
                lfm3_load_into(q4nx, proj + desc.slot0_off(), cap, n + "conv.in_proj.weight", 3 * D, D);
                lfm3_load_into(q4nx, proj + desc.slot1_off(), cap - desc.slot1_off(), n + "conv.out_proj.weight", D, D);
                w.conv_in = lfm3_view_ptr(proj, desc.slot0_off(), 3 * D, D);
                w.conv_out = lfm3_view_ptr(proj, desc.slot1_off(), D, D);
                lfm3_load_bf16(q4nx, w.conv_taps, n + "conv.conv.weight", static_cast<size_t>(D) * desc.conv_kernel);
            }
            if (w.proj_bo.valid()) w.proj_bo.sync_to_device();
            else this->sync_proj(w.proj);
        }
    }

    const flm::q4nx::MappedQ4nxReader* mm_reader = use_mmap ? &reader : nullptr;
    const bool has_vis = vision_encoder.try_load(q4nx, config._json_config, D, mm_reader);
    const bool has_aud = audio_encoder.try_load(q4nx, config._json_config, D, mm_reader);
    reader.close();
    if (has_vis) {
        header_print("FLM", "lfm3 vision encoder loaded (" +
                     std::to_string(vision_encoder.cfg.num_hidden_layers) + " layers, D=" +
                     std::to_string(vision_encoder.cfg.hidden_size) + ")");
    }
    if (has_aud) {
        header_print("FLM", "lfm3 audio encoder loaded (" +
                     std::to_string(audio_encoder.cfg.num_hidden_layers) + " layers, D=" +
                     std::to_string(audio_encoder.cfg.hidden_size) + ", swa=" +
                     std::to_string(audio_encoder.cfg.sliding_window) + ")");
    }
    this->weights_loaded = true;
    if (decode_npu) build_decode_weights();
    this->clear_context();
}

// ---------------------------------------------------------------------------------------------------------------
// blocks
// ---------------------------------------------------------------------------------------------------------------

void lfm3_npu::Impl::linear_proj(uint16_t* y, int ldy, const lfm3_cpu::qmat& W, const uint16_t* x, int ldx, int n, const char* tag) {
    if (aie2_runner) {
        aie2_runner->linear(y, ldy, W, x, ldx, n, tag);
        return;
    }
    matmul(y, ldy, W, x, ldx, n);
}

void lfm3_npu::Impl::linear_proj_min(uint16_t* y, int ldy, const lfm3_cpu::qmat& W, const uint16_t* x, int ldx, int n,
                                     const char* tag, int min_tokens) {
    if (aie2_runner) {
        aie2_runner->linear(y, ldy, W, x, ldx, n, tag, min_tokens);
        return;
    }
    matmul(y, ldy, W, x, ldx, n);
}

void lfm3_npu::Impl::linear_proj_bo(uint16_t* y, int ldy, const lfm3_cpu::qmat& W, const flm::aie2::Q4MvWeightBo& bo, uint64_t w_off,
                                    const uint16_t* x, int ldx, int n, const char* tag) {
    if (aie2_runner) {
        aie2_runner->linear_bo(y, ldy, W, bo, w_off, x, ldx, n, tag);
        return;
    }
    matmul(y, ldy, W, x, ldx, n);
}

void lfm3_npu::Impl::dense_bf16_proj(uint16_t* y, int ldy, const uint16_t* W, int out_dim, int in_dim,
                                     const uint16_t* x, int ldx, int n, const char* tag, int min_tokens) {
    if (aie2_runner) {
        aie2_runner->linear_bf16(y, ldy, W, in_dim, x, ldx, n, in_dim, out_dim, tag, min_tokens);
        return;
    }
    flm::q4nx::dense_bf16_matmul(y, ldy, W, in_dim, x, ldx, n, in_dim, out_dim);
}

void lfm3_npu::Impl::ffn_block(const lfm3_layer_weights& w, const uint16_t* h, uint16_t* out, int n) {
    const int D = desc.D, I = desc.intermediate_size;
    const size_t need = static_cast<size_t>(n) * I;
    if (scratch.ffn_a.size() < need) scratch.ffn_a.resize(need);
    auto& a = scratch.ffn_a;
    if (aie2_runner) {
        const bool need_scratch = (n > 1) || (aie2_runner->ready() && n >= aie2_runner->prefill_min());
        if (need_scratch && scratch.ffn_b.size() < need) scratch.ffn_b.resize(need);
        aie2_runner->linear_swiglu_bo(a.data(), need_scratch ? scratch.ffn_b.data() : nullptr,
                                      w.w3, w.w1, w.proj_bo, desc.upgate_off(),
                                      lfm3_desc::UP_GATE_SLICE_ROWS, h, D, I, n);
    } else if (n == 1) {
        matmul_vec_swiglu_fused(a.data(), w.w3, w.w1, h);
    } else {
        if (scratch.ffn_b.size() < need) scratch.ffn_b.resize(need);
        auto& b = scratch.ffn_b;
        linear_proj(a.data(), I, w.w1, h, D, n, "w1");
        linear_proj(b.data(), I, w.w3, h, D, n, "w3");
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (long i = 0; i < static_cast<long>(n) * I; i++) {
            const uint16_t s = f2bf(siluf(bf2f(a[i])));
            a[i] = f2bf(bf2f(s) * bf2f(b[i]));
        }
    }
    linear_proj_bo(out, D, w.w2, w.proj_bo, desc.down_off(), a.data(), I, n, "w2");
}

/// conv block core on the host: bcx = in_proj output [n][3D] (B | C | x); writes y = C * conv(B * x) [n][D] and advances the history
void lfm3_npu::Impl::conv_core(int layer, const lfm3_layer_weights& w, const uint16_t* bcx, uint16_t* y, int n) {
    const int D = desc.D, K = desc.conv_kernel;
    // all = [K-1 history rows][n rows of B*x]; output row t reads rows t .. t+K-1
    buffer<bf16>& hist = conv_hist[conv_index[layer]];
    const int H = K - 1;
    const size_t all_need = static_cast<size_t>(H + n) * D;
    if (scratch.conv_all.size() < all_need) scratch.conv_all.resize(all_need);
    auto& all = scratch.conv_all;
    std::memcpy(all.data(), u16p(hist.data()), (size_t)H * D * sizeof(uint16_t));
    for (int t = 0; t < n; t++) {
        const uint16_t* row = &bcx[(size_t)t * 3 * D];
        uint16_t* dst = &all[(size_t)(H + t) * D];
        for (int d = 0; d < D; d++) dst[d] = f2bf(bf2f(row[d]) * bf2f(row[2 * D + d]));   // B * x
    }
    const uint16_t* taps = u16p(w.conv_taps.data());            // [D][K]
    #pragma omp parallel for if(n >= 4) num_threads(host_threads()) schedule(static)
    for (int t = 0; t < n; t++) {
        const uint16_t* row = &bcx[(size_t)t * 3 * D];
        for (int d = 0; d < D; d++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += bf2f(taps[(size_t)d * K + k]) * bf2f(all[(size_t)(t + k) * D + d]);
            const uint16_t conv = f2bf(acc);                      // the conv output is bf16
            y[(size_t)t * D + d] = f2bf(bf2f(row[D + d]) * bf2f(conv));   // C * conv
        }
    }
    // the next call's history is the last K-1 rows of `all`
    std::memcpy(u16p(hist.data()), &all[(size_t)n * D], (size_t)H * D * sizeof(uint16_t));
}

void lfm3_npu::Impl::conv_block(int layer, const lfm3_layer_weights& w, const uint16_t* h, uint16_t* out, int n) {
    const int D = desc.D;
    const size_t bcx_need = static_cast<size_t>(n) * 3 * D;
    const size_t y_need = static_cast<size_t>(n) * D;
    if (scratch.conv_bcx.size() < bcx_need) scratch.conv_bcx.resize(bcx_need);
    if (scratch.conv_y.size() < y_need) scratch.conv_y.resize(y_need);
    linear_proj_bo(scratch.conv_bcx.data(), 3 * D, w.conv_in, w.proj_bo, desc.slot0_off(), h, D, n, "conv_in");
    conv_core(layer, w, scratch.conv_bcx.data(), scratch.conv_y.data(), n);
    linear_proj_bo(out, D, w.conv_out, w.proj_bo, desc.slot1_off(), scratch.conv_y.data(), D, n, "conv_out");
}

/// q/k norm + RoPE for the n new tokens (q: [n][DQ], k: [n][DK], rows contiguous) and the K/V rows into the cache
void lfm3_npu::Impl::attn_norm_rope_cache(int layer, const lfm3_layer_weights& w, uint16_t* q, uint16_t* k, const uint16_t* v, int n, int pos0) {
    const int DH = desc.DH, nh = desc.num_heads, nkv = desc.num_kv_heads, DQ = desc.DQ, DK = desc.DK;
    const int half_dh = DH / 2;
    uint16_t* kv = u16p(kv_cache[layer].data());
    const uint32_t ML = this->MAX_L;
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
            desc.rope_cos_sin(w.kind, pos0 + t, cosv, sinv);
            for (int hd = 0; hd < nh; hd++) {
                uint16_t* qh = &q[(size_t)t * DQ + (size_t)hd * DH];
                rms_norm_vec(qh, qh, u16p(w.q_norm.data()), DH, desc.eps);
                rope_head(qh, cosv, sinv, DH);
            }
            for (int kh = 0; kh < nkv; kh++) {
                uint16_t* kk = &k[(size_t)t * DK + (size_t)kh * DH];
                rms_norm_vec(kk, kk, u16p(w.k_norm.data()), DH, desc.eps);
                rope_head(kk, cosv, sinv, DH);
                std::memcpy(kv + desc.kv_index(false, kh, pos0 + t, 0, ML), kk, (size_t)DH * sizeof(uint16_t));
                std::memcpy(kv + desc.kv_index(true, kh, pos0 + t, 0, ML), &v[(size_t)t * DK + (size_t)kh * DH], (size_t)DH * sizeof(uint16_t));
            }
        }
    }
}

/// attention for the n new tokens on the host: q [n][DQ] (normed, rotated), gate [n][nh] (sigmoid applied), o [n][DQ] = gate * attention
void lfm3_npu::Impl::attn_host_core(int layer, const lfm3_layer_weights& w, const uint16_t* q, const uint16_t* gate, uint16_t* o, int n, int pos0) {
    const int DH = desc.DH, nh = desc.num_heads, nkv = desc.num_kv_heads, DQ = desc.DQ;
    const int rep = nh / nkv;
    const bool sliding = w.kind == lfm3_block_kind::sliding_attention;
    const float scale = 1.0f / std::sqrt((float)DH);
    const uint16_t* kv = u16p(kv_cache[layer].data());
    const uint32_t ML = this->MAX_L;
    const size_t score_cap = static_cast<size_t>(pos0 + n);
    const bool use_omp = (static_cast<size_t>(n) * static_cast<size_t>(nh) * score_cap) >= 1024;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> qf;
        static thread_local std::vector<float> acc;
        if (scores.size() < score_cap) scores.resize(score_cap);
        if (qf.size() < static_cast<size_t>(DH)) qf.resize(static_cast<size_t>(DH));
        if (acc.size() < static_cast<size_t>(DH)) acc.resize(static_cast<size_t>(DH));
        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int t = 0; t < n; t++) {
            for (int hd = 0; hd < nh; hd++) {
                const int pos = pos0 + t;
                // window: key j is visible when pos - j < sliding_window
                const int lo = sliding ? std::max(0, pos - (int)desc.sliding_window + 1) : 0;
                const int kh = hd / rep;
                const uint16_t* qh = &q[(size_t)t * DQ + (size_t)hd * DH];
                for (int d = 0; d < DH; d++) qf[d] = bf2f(qh[d]);
                float mx = -3.4e38f;
                for (int j = lo; j <= pos; j++) {
                    const uint16_t* kj = kv + desc.kv_index(false, kh, j, 0, ML);
                    const float sc = bf16_dot_f32(qf.data(), kj, DH) * scale;
                    scores[j - lo] = sc;
                    if (j == lo || sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (int j = lo; j <= pos; j++) { scores[j - lo] = std::exp(scores[j - lo] - mx); sum += scores[j - lo]; }
                std::fill_n(acc.data(), DH, 0.0f);
                const float inv_sum = 1.0f / sum;
                for (int j = lo; j <= pos; j++) {
                    const float p = bf2f(f2bf(scores[j - lo] * inv_sum));   // probabilities are cast to bf16
                    const uint16_t* vj = kv + desc.kv_index(true, kh, j, 0, ML);
                    bf16_axpy_f32(acc.data(), p, vj, DH);
                }
                const float g = bf2f(gate[(size_t)t * nh + hd]);
                for (int d = 0; d < DH; d++) o[(size_t)t * DQ + (size_t)hd * DH + d] = f2bf(bf2f(f2bf(acc[d])) * g);
            }
        }
    }
}


// ---------------------------------------------------------------------------------------------------------------
// LFM3_ATTN_EMU=<bits>: accuracy study only. Runs the host attention with some of the NPU kernel's numerics, to see which
// step costs accuracy. 1: scores rounded to bf16 (raw dot, then scaled, both rounded); 2: Q and K quantized to block floating
// point (blocks of 8 along the head dim, shared exponent, 7-bit magnitude) before the dot; 4: probabilities as bf16 numerators
// (exp(s - max) rounded to bf16, normalized at the end); 8: P and V quantized to block floating point along the token dim
// (blocks of 8 tokens); 16: final 1/l rounded to bf16.
// ---------------------------------------------------------------------------------------------------------------
static float bfp_q(float x, float scale) { float q = std::nearbyint(x / scale); q = std::max(-127.0f, std::min(127.0f, q)); return q * scale; }
static void bfp_block(float* v, int n, int stride = 1) {   // quantize n values (stride apart) with one shared exponent
    float mx = 0; for (int i = 0; i < n; i++) mx = std::max(mx, std::fabs(v[i * stride]));
    if (mx == 0) return;
    int e; std::frexp(mx, &e);                               // mx = m * 2^e, m in [0.5, 1)
    const float scale = std::ldexp(1.0f, e - 7);             // 7 magnitude bits below the leading one
    for (int i = 0; i < n; i++) v[i * stride] = bfp_q(v[i * stride], scale);
}

void lfm3_npu::Impl::attn_host_core_emu(int layer, const lfm3_layer_weights& w, const uint16_t* q, const uint16_t* gate, uint16_t* o, int n, int pos0, int emu) {
    const int DH = desc.DH, nh = desc.num_heads, nkv = desc.num_kv_heads, DQ = desc.DQ;
    const int rep = nh / nkv;
    const bool sliding = w.kind == lfm3_block_kind::sliding_attention;
    const float scale = 1.0f / std::sqrt((float)DH);
    const float scale_b = bf2f(f2bf(scale));
    const uint16_t* kv = u16p(kv_cache[layer].data());
    const uint32_t ML = this->MAX_L;
    #pragma omp parallel num_threads(host_threads())
    {
        std::vector<float> scores(pos0 + n), qf(DH), kf(DH), acc(DH), pv;
        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int t = 0; t < n; t++) {
            for (int hd = 0; hd < nh; hd++) {
                const int pos = pos0 + t;
                const int lo = sliding ? std::max(0, pos - (int)desc.sliding_window + 1) : 0;
                const int cnt = pos - lo + 1;
                const int kh = hd / rep;
                const uint16_t* qh = &q[(size_t)t * DQ + (size_t)hd * DH];
                for (int d = 0; d < DH; d++) qf[d] = bf2f(qh[d]);
                if (emu & 2) for (int d = 0; d < DH; d += 8) bfp_block(&qf[d], 8);
                float mx = -3.4e38f;
                for (int j = lo; j <= pos; j++) {
                    const uint16_t* kj = kv + desc.kv_index(false, kh, j, 0, ML);
                    for (int d = 0; d < DH; d++) kf[d] = bf2f(kj[d]);
                    if (emu & 2) for (int d = 0; d < DH; d += 8) bfp_block(&kf[d], 8);
                    float sc = 0.0f;
                    for (int d = 0; d < DH; d++) sc += qf[d] * kf[d];
                    if (emu & 1) { sc = bf2f(f2bf(sc)); sc = bf2f(f2bf(sc * scale_b)); } else sc *= scale;
                    scores[j - lo] = sc;
                    mx = std::max(mx, sc);
                }
                float sum = 0.0f;
                for (int j = 0; j < cnt; j++) {
                    float e = std::exp(scores[j] - mx);
                    if (emu & 4) e = bf2f(f2bf(e));
                    scores[j] = e; sum += e;
                }
                for (int d = 0; d < DH; d++) acc[d] = 0.0f;
                if (emu & 8) {
                    // P and V in blocks of 8 tokens: shared exponent per block of 8 tokens (P per row, V per column)
                    for (int j0 = 0; j0 < cnt; j0 += 8) {
                        const int m8 = std::min(8, cnt - j0);
                        float pb[8], vb[8];
                        for (int i = 0; i < m8; i++) pb[i] = (emu & 4) ? scores[j0 + i] : scores[j0 + i];
                        bfp_block(pb, m8);
                        for (int d = 0; d < DH; d++) {
                            for (int i = 0; i < m8; i++) vb[i] = bf2f(kv[desc.kv_index(true, kh, lo + j0 + i, d, ML)]);
                            bfp_block(vb, m8);
                            float a = 0; for (int i = 0; i < m8; i++) a += pb[i] * vb[i];
                            acc[d] += a;
                        }
                    }
                } else {
                    for (int j = 0; j < cnt; j++) {
                        const uint16_t* vj = kv + desc.kv_index(true, kh, lo + j, 0, ML);
                        for (int d = 0; d < DH; d++) acc[d] += scores[j] * bf2f(vj[d]);
                    }
                }
                float inv = 1.0f / sum;
                if (emu & 16) inv = bf2f(f2bf(inv));
                const float g = bf2f(gate[(size_t)t * nh + hd]);
                for (int d = 0; d < DH; d++) o[(size_t)t * DQ + (size_t)hd * DH + d] = f2bf(bf2f(f2bf(acc[d] * inv)) * g);
            }
        }
    }
}

void lfm3_npu::Impl::attention_block(int layer, const lfm3_layer_weights& w, const uint16_t* h, uint16_t* out, int n, int pos0) {
    const int D = desc.D, nh = desc.num_heads, DQ = desc.DQ, DK = desc.DK;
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
    linear_proj_bo(q.data(), DQ, w.q_proj, w.proj_bo, desc.q_off(), h, D, n, "q_proj");
    linear_proj_bo(k.data(), DK, w.k_proj, w.proj_bo, desc.k_off(), h, D, n, "k_proj");
    linear_proj_bo(v.data(), DK, w.v_proj, w.proj_bo, desc.v_off(), h, D, n, "v_proj");
    // accuracy study: LFM3_NOISE_QK / LFM3_NOISE_V = relative sigma of multiplicative noise on the q, k / v projections
    {
        static const float nqk = std::getenv("LFM3_NOISE_QK") ? (float)std::atof(std::getenv("LFM3_NOISE_QK")) : 0.0f;
        static const float nv = std::getenv("LFM3_NOISE_V") ? (float)std::atof(std::getenv("LFM3_NOISE_V")) : 0.0f;
        auto noisy = [](uint16_t* ptr, size_t cnt, float sigma, uint64_t seed) {
            uint64_t st = seed * 6364136223846793005ull + 1442695040888963407ull;
            for (size_t idx = 0; idx < cnt; ++idx) {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                const double u1 = ((st >> 11) + 1) * (1.0 / 9007199254740993.0);
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                const double u2 = ((st >> 11) + 1) * (1.0 / 9007199254740993.0);
                const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                ptr[idx] = f2bf(bf2f(ptr[idx]) * (1.0f + sigma * (float)z));
            }
        };
        static uint64_t call = 0;
        if (nqk > 0) { noisy(q.data(), q_need, nqk, 7 + call); noisy(k.data(), k_need, nqk, 1000003 + call); }
        if (nv > 0) noisy(v.data(), k_need, nv, 99991 + call);
        call++;
    }
    matmul_dense(g.data(), nh, u16p(w.gate_proj.data()), nh, D, h, D, n);
    for (size_t gi = 0; gi < g_need; ++gi) g[gi] = f2bf(sigmoidf(bf2f(g[gi])));          // gate = bf16(sigmoid(bf16(h . Wg)))
    attn_norm_rope_cache(layer, w, q.data(), k.data(), v.data(), n, pos0);
    static const int emu = std::getenv("LFM3_ATTN_EMU") ? std::atoi(std::getenv("LFM3_ATTN_EMU")) : 0;
    if (emu) attn_host_core_emu(layer, w, q.data(), g.data(), o.data(), n, pos0, emu);
    else attn_host_core(layer, w, q.data(), g.data(), o.data(), n, pos0);
    linear_proj_bo(out, D, w.o_proj, w.proj_bo, desc.slot1_off(), o.data(), DQ, n, "o_proj");
}

// ---------------------------------------------------------------------------------------------------------------
// model
// ---------------------------------------------------------------------------------------------------------------

void lfm3_npu::Impl::host_layer(uint32_t li, uint16_t* x, uint16_t* h, uint16_t* mix, int n, int pos0) {
    const int D = desc.D;
    const lfm3_layer_weights& w = layers[li];
    #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
    for (int t = 0; t < n; t++) rms_norm_vec(&h[(size_t)t * D], &x[(size_t)t * D], u16p(w.operator_norm.data()), D, desc.eps);
    if (w.is_attn()) attention_block(li, w, h, mix, n, pos0);
    else conv_block(li, w, h, mix, n);
    #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
    for (int t = 0; t < n; t++) rms_norm_vec(&mix[(size_t)t * D], &mix[(size_t)t * D], u16p(w.post_operator_norm.data()), D, desc.eps);
    residual_add(x, mix, (size_t)n * D);

    #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
    for (int t = 0; t < n; t++) rms_norm_vec(&h[(size_t)t * D], &x[(size_t)t * D], u16p(w.ffn_norm.data()), D, desc.eps);
    ffn_block(w, h, mix, n);
    #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
    for (int t = 0; t < n; t++) rms_norm_vec(&mix[(size_t)t * D], &mix[(size_t)t * D], u16p(w.post_ffn_norm.data()), D, desc.eps);
    residual_add(x, mix, (size_t)n * D);
}

buffer<bf16> lfm3_npu::Impl::run_embeds(const uint16_t* embeds, int n, bool want_logits) {
    if (!weights_loaded) throw std::runtime_error("lfm3_npu: weights are not loaded");
    if (n <= 0) throw std::runtime_error("lfm3_npu: empty run_embeds");
    if ((uint32_t)(ctx + n) > MAX_L) throw std::runtime_error("lfm3_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    ensure_conv_host();
    kv_to_host();
    const int D = desc.D;

    const size_t nd = static_cast<size_t>(n) * D;
    if (scratch.x.size() < nd) scratch.x.resize(nd);
    if (scratch.h.size() < nd) scratch.h.resize(nd);
    if (scratch.mix.size() < nd) scratch.mix.resize(nd);
    auto& x = scratch.x;
    auto& h = scratch.h;
    auto& mix = scratch.mix;
    std::memcpy(x.data(), embeds, nd * sizeof(uint16_t));
    // LFM3_DUMP_DIR=<dir>: write the residual stream (bf16, n x D) after the embedding and after every layer, for the
    // first call only. Used to find the first layer that disagrees with the PyTorch reference.
    static const char* dump_dir = std::getenv("LFM3_DUMP_DIR");
    auto dump = [&](const std::string& name) {
        if (!dump_dir || dump_done) return;
        std::FILE* f = std::fopen((std::string(dump_dir) + "/" + name + ".bf16").c_str(), "wb");
        if (f) { std::fwrite(x.data(), sizeof(uint16_t), nd, f); std::fclose(f); }
    };
    dump("embed");
    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        host_layer(li, x.data(), h.data(), mix.data(), n, ctx);
        dump("layer" + std::to_string(li));
    }
    if (dump_dir) dump_done = true;
    this->ctx += n;
    note_context();
    if (!want_logits) return buffer<bf16>();

    if (scratch.last.size() < static_cast<size_t>(D)) scratch.last.resize(static_cast<size_t>(D));
    rms_norm_vec(scratch.last.data(), &x[static_cast<size_t>(n - 1) * D], u16p(final_norm.data()), D, desc.eps);
    buffer<bf16> logits(desc.vocab_size);
    if (aie2_runner) {
        aie2_runner->linear_vec_bo(u16p(logits.data()), lm_head, lm_head_bo, 0, scratch.last.data(), "lm_head");
    } else {
        matmul(u16p(logits.data()), desc.vocab_size, lm_head, scratch.last.data(), D, 1);
    }
    return logits;
}

buffer<bf16> lfm3_npu::Impl::run(const int* ids, int n, bool want_logits) {
    if (!weights_loaded) throw std::runtime_error("lfm3_npu: weights are not loaded");
    const int D = desc.D;
    prefetch_embed_tokens(ids, static_cast<size_t>(n));
    const size_t nd = static_cast<size_t>(n) * D;
    if (scratch.emb_x.size() < nd) scratch.emb_x.resize(nd);
    for (int t = 0; t < n; t++) {
        copy_embed_row(ids[t], &scratch.emb_x[static_cast<size_t>(t) * D]);
    }
    return run_embeds(scratch.emb_x.data(), n, want_logits);
}

buffer<bf16> lfm3_npu::Impl::forward(int id) {
    if (decode_npu) return decode_token(id);
    return run(&id, 1, true);
}

buffer<bf16> lfm3_npu::Impl::prefill(std::vector<int>& ids, void* payload) {
    if (ids.empty()) throw std::runtime_error("lfm3_npu: empty prefill");
    if (!weights_loaded) throw std::runtime_error("lfm3_npu: weights are not loaded");
    if (static_cast<uint64_t>(ctx) + static_cast<uint64_t>(ids.size()) > MAX_L) {
        throw std::runtime_error("lfm3_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    }
    ensure_conv_host();
    kv_to_host();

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

    if (!mm && pctx && (int)ids.size() >= npu_prefill_min) return prefill_npu(ids);

    const auto t_prefill = std::chrono::steady_clock::now();
    if (aie2_runner) {
        aie2_runner->begin_prefill();
    }

    const int total = (int)ids.size();
    buffer<bf16> logits;
    double vision_ms = 0.0;
    double audio_ms = 0.0;
    int vision_tokens = 0;
    int audio_tokens = 0;

    if (mm) {
        if (!mm->images.empty() && !mm->audios.empty() && mm->image_token_id == mm->audio_token_id) {
            throw std::runtime_error("lfm3_npu: image_token_id and audio_token_id must be distinct");
        }
        if (!mm->images.empty() && !vision_encoder.loaded) {
            throw std::runtime_error("lfm3_npu: image input provided but vision encoder weights are not loaded");
        }
        if (!mm->audios.empty() && !audio_encoder.loaded) {
            throw std::runtime_error("lfm3_npu: audio input provided but audio encoder weights are not loaded");
        }

        const int D = desc.D;
        const int mm_min = std::min(aie2_runner ? aie2_runner->prefill_min() : 96, 32);
        const flm::lfm3::Q4LinearFn q4_fn = [this, mm_min](uint16_t* y, int ldy, const flm::q4nx::qmat& W,
                                                            const uint16_t* x, int ldx, int n, const char* tag) {
            this->linear_proj_min(y, ldy, W, x, ldx, n, tag, mm_min);
        };
        const flm::lfm3::Bf16LinearFn bf16_fn = [this, mm_min](uint16_t* y, int ldy, const uint16_t* W, int out_d,
                                                                int in_d, const uint16_t* x, int ldx, int n, const char* tag) {
            this->dense_bf16_proj(y, ldy, W, out_d, in_d, x, ldx, n, tag, mm_min);
        };

        std::vector<uint16_t> img_embeds;
        if (!mm->images.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            for (const auto& img : mm->images) {
                auto emb = vision_encoder.encode_image(img, q4_fn, bf16_fn);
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
                auto emb = audio_encoder.encode_audio(clip, q4_fn, bf16_fn);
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
        prefetch_embed_tokens(ids.data(), static_cast<size_t>(total));
        int img_cursor = 0;
        int aud_cursor = 0;
        for (int t = 0; t < total; ++t) {
            uint16_t* dst = &x_all[static_cast<size_t>(t) * D];
            if (!mm->images.empty() && ids[static_cast<size_t>(t)] == mm->image_token_id) {
                std::memcpy(dst, &img_embeds[static_cast<size_t>(img_cursor++) * D], static_cast<size_t>(D) * sizeof(uint16_t));
            } else if (!mm->audios.empty() && ids[static_cast<size_t>(t)] == mm->audio_token_id) {
                std::memcpy(dst, &aud_embeds[static_cast<size_t>(aud_cursor++) * D], static_cast<size_t>(D) * sizeof(uint16_t));
            } else {
                copy_embed_row(ids[static_cast<size_t>(t)], dst);
            }
        }

        for (int begin = 0; begin < total; begin += CHUNK) {
            const int n = std::min(CHUNK, total - begin);
            const bool last = (begin + n == total);
            buffer<bf16> r = run_embeds(x_all.data() + static_cast<size_t>(begin) * D, n, last);
            if (last) logits = std::move(r);
        }
    } else {
        for (int begin = 0; begin < total; begin += CHUNK) {
            const int n = std::min(CHUNK, total - begin);
            const bool last = begin + n == total;
            buffer<bf16> r = run(ids.data() + begin, n, last);
            if (last) logits = std::move(r);   // move: copy-assigning a buffer makes a non-owning view (XRT build)
        }
    }

    if (aie2_runner && aie2_runner->ready()) {
        const auto st = aie2_runner->gemm_engine()->stats_snapshot();
        if (aie2_runner->verify_enabled() && aie2_runner->verified_count() > 0) {
            std::fprintf(stderr, "[aie2-verify] summary: projections=%llu worst_cosine=%.8f\n",
                         static_cast<unsigned long long>(aie2_runner->verified_count()),
                         aie2_runner->worst_cosine());
        }
        if (aie2_runner->profile_enabled() && st.calls > 0) {
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill).count();
            const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
            std::fprintf(stderr,
                         "[aie2-profile] tokens=%d prefill_ms=%.1f npu_calls=%llu dispatches=%llu "
                         "npu_ms=%.1f (wait=%.1f prep=%.1f) effective_gflops=%.1f",
                         total, wall_ms,
                         static_cast<unsigned long long>(st.calls),
                         static_cast<unsigned long long>(st.dispatches),
                         st.total_ms, st.wait_ms, st.prep_ms, gflops);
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

void lfm3_npu::Impl::set_context_length(int L) {
    this->ctx = L;
    note_context();
}

void lfm3_npu::Impl::clear_context() {
    conv_state = conv_where::host;
    for (auto& h : conv_hist) h.memset((bf16)0.0f);
    // a cleared context must look like a fresh engine: zero the K/V rows what earlier requests left behind
    if (dirty_rows > 0) {
        if (kv_on_device()) {
            kv_to_dev();
            kv_rows_zero(kv_cache, kv_layout(), 0, dirty_rows, &attn_mask);
        } else {
            host_kv_zero(kv_cache, kv_layout(), 0, dirty_rows, &attn_mask);
        }
    }
    dirty_rows = 0;
    std::fill(kv_owner.begin(), kv_owner.end(), 0);
    this->ctx = 0;
}

buffer<bf16> lfm3_npu::Impl::get_k_cache(int layer_idx, int idx) {
    kv_to_host();
    if (layer_idx < 0 || (uint32_t)layer_idx >= desc.num_hidden_layers || !desc.is_attn_layer(layer_idx)) return buffer<bf16>(0);
    buffer<bf16> r(desc.DK);
    for (uint32_t h = 0; h < desc.num_kv_heads; h++)
        std::memcpy(r.data() + (size_t)h * desc.DH, kv_cache[layer_idx].data() + desc.kv_index(false, h, idx, 0, MAX_L), (size_t)desc.DH * sizeof(bf16));
    return r;
}

buffer<bf16> lfm3_npu::Impl::get_v_cache(int layer_idx, int idx) {
    kv_to_host();
    if (layer_idx < 0 || (uint32_t)layer_idx >= desc.num_hidden_layers || !desc.is_attn_layer(layer_idx)) return buffer<bf16>(0);
    buffer<bf16> r(desc.DV);
    for (uint32_t h = 0; h < desc.num_kv_heads; h++)
        std::memcpy(r.data() + (size_t)h * desc.DH, kv_cache[layer_idx].data() + desc.kv_index(true, h, idx, 0, MAX_L), (size_t)desc.DH * sizeof(bf16));
    return r;
}

int lfm3_npu::Impl::checkpoint() {
    // attention rows are addressed by position, so only the conv history and the length need saving
    ensure_conv_host();
    conv_ckpt.resize(conv_hist.size());
    for (size_t i = 0; i < conv_hist.size(); i++) {
        conv_ckpt[i] = buffer<bf16>(conv_hist[i].size());
        std::memcpy(conv_ckpt[i].data(), conv_hist[i].data(), conv_hist[i].size() * sizeof(bf16));
    }
    ckpt_valid = true;
    ckpt_ctx = ctx;
    return ckpt_ctx;
}

int lfm3_npu::Impl::restore() {
    if (!ckpt_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    for (size_t i = 0; i < conv_hist.size(); i++)
        std::memcpy(conv_hist[i].data(), conv_ckpt[i].data(), conv_hist[i].size() * sizeof(bf16));
    conv_state = conv_where::host;
    ctx = ckpt_ctx;
    note_context();
    return ckpt_ctx;
}

void lfm3_npu::Impl::update_max_length(uint32_t new_max) {
    if (new_max <= MAX_L) return;
    kv_to_host();
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (!desc.is_attn_layer(i)) continue;
        buffer<bf16> nkv = alloc_kv(2 * desc.kv_cache_elems(new_max) + (size_t)KV_SLACK_TOKENS * (desc.DK / 2));
        nkv.memset((bf16)0.0f);
        // each of the four bands moves to its new offset
        const size_t band = (size_t)MAX_L * (desc.DK / 2);
        for (uint32_t b = 0; b < 2; b++) {
            std::memcpy(nkv.data() + desc.k_band_off(b, new_max), kv_cache[i].data() + desc.k_band_off(b, MAX_L), band * sizeof(bf16));
            std::memcpy(nkv.data() + desc.v_band_off(b, new_max), kv_cache[i].data() + desc.v_band_off(b, MAX_L), band * sizeof(bf16));
        }
        if (kv_on_device()) nkv.sync_to_device();
        kv_cache[i] = std::move(nkv);   // move, never copy-assign: XRT buffer copies don't own the allocation
    }
    MAX_L = new_max;
    if (pctx) pctx->set_max_length(new_max);
    if (dseq) { dseq->set_max_length(new_max); seq_gen_L = -1; }
}

void lfm3_npu::Impl::dump_layer(int li, const uint16_t* rows, int n) {
    static const char* dump_dir = std::getenv("LFM3_DUMP_DIR");
    if (!dump_dir || dump_done) return;
    std::FILE* f = std::fopen((std::string(dump_dir) + "/layer" + std::to_string(li) + ".bf16").c_str(), "wb");
    if (f) { std::fwrite(rows, sizeof(uint16_t), (size_t)n * desc.D, f); std::fclose(f); }
    if (li + 1 == (int)desc.num_hidden_layers) dump_done = true;
}

// ---------------------------------------------------------------------------------------------------------------
// saved states for the multi-slot prefix cache (flm_state_api.h)
// ---------------------------------------------------------------------------------------------------------------

kv_row_layout lfm3_npu::Impl::kv_layout() const {
    kv_row_layout l;
    l.DK = desc.DK; l.DV = desc.DV; l.striped = true;
    l.k47 = desc.k_band_off(1, MAX_L);
    l.v03 = desc.v_band_off(0, MAX_L);
    l.v47 = desc.v_band_off(1, MAX_L);
    return l;
}

std::unique_ptr<hybrid_engine_state> lfm3_npu::Impl::new_state() {
    const size_t conv_layers = desc.num_conv_layers();
    return kv_rows_new_state(desc.num_attn_layers(), kv_layout(), conv_layers * (size_t)(desc.conv_kernel - 1) * desc.D * sizeof(bf16));
}

int lfm3_npu::Impl::read_state(hybrid_engine_state& state, int kv_from) {
    header_print_r("FLM", "Reading state at context length " + std::to_string(ctx) + ", K/V rows from " + std::to_string(kv_from));
    ensure_conv_host();                        // the conv history lives in the device ring after NPU decode steps
    int length = -1;
    if (kv_on_device()) {
        kv_to_dev();                           // rows the host wrote since the last sync reach the device; the helpers read the device copy
        length = kv_rows_read(state, kv_cache, kv_layout(), ctx, kv_from, -1, &attn_mask);
    } else {
        length = host_kv_read(state, kv_cache, kv_layout(), ctx, kv_from, -1, &attn_mask);
    }
    if (length < 0) return -1;
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (attn_mask[i]) continue;
        const buffer<bf16>& hist = conv_hist[conv_index[i]];
        state.state[i] = buffer<bf16>(hist.size());
        std::memcpy(state.state[i].data(), hist.data(), hist.size() * sizeof(bf16));
    }
    return length;
}

int lfm3_npu::Impl::write_state_kv(const hybrid_engine_state& state) {
    if (kv_on_device()) {
        kv_to_dev();
        return kv_rows_write(state, kv_cache, kv_layout(), MAX_L, &attn_mask);
    }
    return host_kv_write(state, kv_cache, kv_layout(), MAX_L, &attn_mask);
}

int lfm3_npu::Impl::write_state(const hybrid_engine_state& state) {
    // check the conv blobs before anything is written
    bool ok = state.state.size() == kv_cache.size();
    for (uint32_t i = 0; ok && i < desc.num_hidden_layers; i++) {
        if (!attn_mask[i] && state.state[i].size() != conv_hist[conv_index[i]].size()) ok = false;
    }
    int length = -1;
    if (kv_on_device()) {
        kv_to_dev();
        length = ok ? kv_rows_write(state, kv_cache, kv_layout(), MAX_L, &attn_mask) : -1;
    } else {
        length = ok ? host_kv_write(state, kv_cache, kv_layout(), MAX_L, &attn_mask) : -1;
    }
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    for (uint32_t i = 0; i < desc.num_hidden_layers; i++) {
        if (attn_mask[i]) continue;
        buffer<bf16>& hist = conv_hist[conv_index[i]];
        std::memcpy(hist.data(), state.state[i].data(), hist.size() * sizeof(bf16));
    }
    conv_state = conv_where::host;
    // rows past the length hold what the requests since the state was read left there: put back the zeros of a fresh engine
    if (kv_on_device()) {
        kv_rows_zero(kv_cache, kv_layout(), static_cast<size_t>(length), dirty_rows, &attn_mask);
    } else {
        host_kv_zero(kv_cache, kv_layout(), static_cast<size_t>(length), dirty_rows, &attn_mask);
    }
    dirty_rows = static_cast<size_t>(length);
    set_context_length(length);
    return length;
}

namespace {
std::mutex g_lfm3_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_lfm3_live_flushers;
}

// ===============================================
// Externals for lfm3_npu
// ===============================================
lfm3_npu::lfm3_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L) {
    this->_impl = new Impl(config, npu_instance, MAX_L);
    std::lock_guard<std::mutex> lock(g_lfm3_live_mtx);
    g_lfm3_live_flushers[this] = [impl = this->_impl]() {
        if (impl && impl->aie2_runner) {
            impl->aie2_runner->flush_profile();
        }
    };
}
buffer<bf16> lfm3_npu::forward(int ids) { return this->_impl->forward(ids); }
buffer<bf16> lfm3_npu::prefill(std::vector<int>& ids, void* payload) {
    try {
        return this->_impl->prefill(ids, payload);
    } catch (const std::runtime_error& e) {
        header_print("FLM", e.what());
        throw;
    }
}
void lfm3_npu::set_context_length(int L) { this->_impl->set_context_length(L); }
void lfm3_npu::load_weights(Q4NX& q4nx) { this->_impl->load_weights(q4nx); }
void lfm3_npu::update_max_length(uint32_t MAX_L) { this->_impl->update_max_length(MAX_L); }
void lfm3_npu::clear_context() { this->_impl->clear_context(); }
buffer<bf16> lfm3_npu::get_k_cache(int layer_idx, int idx) { return this->_impl->get_k_cache(layer_idx, idx); }
buffer<bf16> lfm3_npu::get_v_cache(int layer_idx, int idx) { return this->_impl->get_v_cache(layer_idx, idx); }
int lfm3_npu::get_current_context_length() { return this->_impl->get_current_context_length(); }
int lfm3_npu::checkpoint() { return this->_impl->checkpoint(); }
int lfm3_npu::restore() { return this->_impl->restore(); }
std::unique_ptr<hybrid_engine_state> lfm3_npu::new_state() { return this->_impl->new_state(); }
int lfm3_npu::read_state(hybrid_engine_state& state, int kv_from) { return this->_impl->read_state(state, kv_from); }
int lfm3_npu::write_state(const hybrid_engine_state& state) { return this->_impl->write_state(state); }
int lfm3_npu::write_state_kv(const hybrid_engine_state& state) { return this->_impl->write_state_kv(state); }
extern "C" const flm_state_api* lfm3_npu_state_api(void* engine) { return hybrid_state_api<lfm3_npu>(engine); }
extern "C" FLM_AIE2_EXPORT void lfm3_npu_flush_profile(void* engine) {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_lfm3_live_mtx);
    auto it = g_lfm3_live_flushers.find(engine);
    if (it != g_lfm3_live_flushers.end() && it->second) {
        it->second();
    }
}
lfm3_npu::~lfm3_npu() {
    {
        std::lock_guard<std::mutex> lock(g_lfm3_live_mtx);
        g_lfm3_live_flushers.erase(this);
    }
    delete this->_impl;
}
