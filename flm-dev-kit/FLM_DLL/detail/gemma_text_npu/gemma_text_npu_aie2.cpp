// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for gemma_text_npu.

#include "gemma_text_npu_aie2.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

std::mutex g_gemma_text_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_gemma_text_live_flushers;

} // namespace

bool gemma_text_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance)
{
    if (this->npu == nullptr || this->npu->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& s = *this->aie2;

    this->layer_app_manager = nullptr;
    this->gemm_app_manager = nullptr;
    this->dequant_app_manager = nullptr;
    this->mha_app_manager = nullptr;

    s.padded_d = ((D + 255u) / 256u) * 256u;
    s.padded_d_rows = ((D + 63u) / 64u) * 64u;
    s.vocab_size = config.get("vocab_size");
    s.vocab_padded = ((s.vocab_size + 63u) / 64u) * 64u;
    s.rms_eps = config.get<f32>("rms_norm_eps", 1e-6f);
    const int pre_attn_scalar = config.get<int>("query_pre_attn_scalar", static_cast<int>(DH));
    s.attn_scale = 1.0f / std::sqrt(static_cast<float>(pre_attn_scalar > 0 ? pre_attn_scalar : static_cast<int>(DH)));

    const int max_k = std::max<int>({static_cast<int>(s.padded_d), static_cast<int>(DQ), static_cast<int>(INTERMEDIATE_SIZE)});
    const int max_n = std::max<int>({static_cast<int>(s.padded_d_rows), static_cast<int>(DQ), static_cast<int>(INTERMEDIATE_SIZE)});
    s.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    s.runner->init(npu_instance, this->config.exec_path, "gemma_text", 96, max_k, max_n);

    auto q4_bytes = [](uint32_t rows, uint32_t cols) -> size_t {
        return static_cast<size_t>(rows / flm::q4nx::QB_ROWS) *
               static_cast<size_t>(cols / flm::q4nx::QB_COLS) *
               static_cast<size_t>(flm::q4nx::QB_BYTES);
    };
    auto& off = s.offsets;
    size_t cur = 0;
    off.q_off = cur; cur += q4_bytes(DQ, s.padded_d);
    off.k_off = cur; cur += q4_bytes(DK, s.padded_d);
    off.v_off = cur; cur += q4_bytes(DV, s.padded_d);
    off.o_off = cur; cur += q4_bytes(s.padded_d_rows, DQ);
    off.upgate_off = cur; cur += 2 * q4_bytes(INTERMEDIATE_SIZE, s.padded_d);
    off.down_off = cur; cur += q4_bytes(s.padded_d_rows, INTERMEDIATE_SIZE);
    off.total_bytes = cur;

    rms_weights.resize(num_hidden_layers);
    proj_weights.resize(num_hidden_layers);
    kv_caches.resize(num_hidden_layers);
    rope_rms_weights.resize(num_hidden_layers);
    attn_mask.resize(num_hidden_layers);
    s.proj_bos.resize(num_hidden_layers);
    for (uint32_t i = 0; i < num_hidden_layers; i++) {
        attn_mask[i] = !is_sliding_window(static_cast<int>(i));
    }

    const size_t kv_cache_size = static_cast<size_t>(this->MAX_L) * DK * 2;
    const size_t kv_cache_size_sliding = static_cast<size_t>(SLIDING_WINDOW) * DK * 2;
    for (uint32_t i = 0; i < num_hidden_layers; i++) {
        if (s.runner->decode_ready()) {
            s.proj_bos[i] = s.runner->alloc_weight_bo(off.total_bytes);
        }
        if (s.proj_bos[i].valid()) {
            proj_weights[i] = buffer<u8>(s.proj_bos[i].ptr, off.total_bytes);
        } else {
            proj_weights[i] = buffer<u8>(off.total_bytes);
            flm::q4nx::advise_hugepage(proj_weights[i].data(), off.total_bytes);
        }
        kv_caches[i] = buffer<bf16>(is_sliding_window(static_cast<int>(i)) ? kv_cache_size_sliding : kv_cache_size);
        kv_caches[i].memset((bf16)0);
        rope_rms_weights[i] = buffer<bf16>(static_cast<size_t>(DH) * 3);
        rms_weights[i] = buffer<bf16>(static_cast<size_t>(D) * 4);
    }

    this->x = buffer<bf16>(D);
    this->final_rms_weight = buffer<bf16>(D);
    s.logits_buf = buffer<bf16>(s.vocab_padded);
    this->logits_temp = buffer<bf16>(s.logits_buf.data(), s.vocab_size);

    const size_t lm_bytes = q4_bytes(s.vocab_padded, s.padded_d);
    if (s.runner->decode_ready()) {
        s.lm_head_bo = s.runner->alloc_weight_bo(lm_bytes);
    }
    if (s.lm_head_bo.valid()) {
        s.lm_head_weights = buffer<u8>(s.lm_head_bo.ptr, lm_bytes);
    } else {
        s.lm_head_weights = buffer<u8>(lm_bytes);
        flm::q4nx::advise_hugepage(s.lm_head_weights.data(), lm_bytes);
    }

    this->K_offset = 0;
    this->V_offset = static_cast<size_t>(this->MAX_L) * DK;
    this->sliding_K_offset = 0;
    this->sliding_V_offset = static_cast<size_t>(SLIDING_WINDOW) * DK;
    this->set_context_length(0);
    return true;
}

void gemma_text_npu::Impl::_aie2_build_views()
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    s.layers.resize(num_hidden_layers);
    const int PD = static_cast<int>(s.padded_d);
    const int PDR = static_cast<int>(s.padded_d_rows);
    const int dq = static_cast<int>(DQ);
    const int dk = static_cast<int>(DK);
    const int dv = static_cast<int>(DV);
    const int I = static_cast<int>(INTERMEDIATE_SIZE);
    const auto& off = s.offsets;

    const int slice_rb = aie2_state::UP_GATE_SLICE / QB_ROWS;
    const size_t slice_bytes = static_cast<size_t>(slice_rb) * static_cast<size_t>(PD / QB_COLS) * QB_BYTES;

    for (uint32_t i = 0; i < num_hidden_layers; i++) {
        const uint8_t* base = proj_weights[i].data();
        auto& lv = s.layers[i];
        lv.q_proj = qmat{base + off.q_off, dq, PD, false, 2, 0, 0};
        lv.q_proj.is_signed = detect_q4_signed(lv.q_proj, false);
        const bool is_s = lv.q_proj.is_signed;
        lv.k_proj = qmat{base + off.k_off, dk, PD, is_s, 2, 0, 0};
        lv.v_proj = qmat{base + off.v_off, dv, PD, is_s, 2, 0, 0};
        lv.o_proj = qmat{base + off.o_off, PDR, dq, is_s, 2, 0, 0};
        lv.ffn_up = qmat{base + off.upgate_off, I, PD, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_gate = qmat{base + off.upgate_off + slice_bytes, I, PD, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_down = qmat{base + off.down_off, PDR, I, is_s, 2, 0, 0};
    }

    s.lm_head = qmat{s.lm_head_weights.data(), static_cast<int>(s.vocab_padded), PD, false, 2, 0, 0};
    s.lm_head.is_signed = detect_q4_signed(s.lm_head, false);
}

void gemma_text_npu::Impl::_aie2_load_weights(Q4NX& q4nx)
{
    auto& s = *this->aie2;
    s.mapped_embedding.close();
    const std::string q4nx_path = utils::path_join(this->config.model_path, "model.q4nx");
    flm::q4nx::MappedQ4nxReader reader;
    const bool use_mmap = reader.open(q4nx_path);

    bool emb_mapped = false;
    if (use_mmap) {
        emb_mapped = reader.open_embedding("model.embed_tokens.weight",
            static_cast<int>(s.vocab_size), static_cast<int>(D), s.mapped_embedding);
    } else if (q4nx.has_tensor("model.embed_tokens.weight")) {
        const auto meta = q4nx.get_tensor_metadata("model.embed_tokens.weight");
        const size_t expected = static_cast<size_t>(s.vocab_size) * static_cast<size_t>(D) * sizeof(uint16_t);
        if (meta.dtype == "BF16" && meta.offsets.size() >= 2 &&
            meta.offsets[1] >= meta.offsets[0] && (meta.offsets[1] - meta.offsets[0]) == expected) {
            emb_mapped = s.mapped_embedding.open(
                q4nx_path, meta.offsets[0], static_cast<int>(s.vocab_size), static_cast<int>(D));
        }
    }
    if (!emb_mapped) {
        this->embedding = std::make_unique<Embedding>(s.vocab_size, D);
        this->embedding->init_weights(&q4nx, "model.embed_tokens");
    }

    const int d = static_cast<int>(D);
    const int pd = static_cast<int>(s.padded_d);
    const int pdr = static_cast<int>(s.padded_d_rows);
    const int dq = static_cast<int>(DQ);
    const int dk = static_cast<int>(DK);
    const int dv = static_cast<int>(DV);
    const int I = static_cast<int>(INTERMEDIATE_SIZE);
    const int nthreads = flm::q4nx::host_threads();

    auto expected_16x128_bytes = [](int rows, int cols) -> size_t {
        return static_cast<size_t>(rows / flm::q4nx::QB16x128_ROWS) *
               static_cast<size_t>(cols / flm::q4nx::QB16x128_COLS) *
               static_cast<size_t>(flm::q4nx::QB16x128_BYTES);
    };

    auto repack_lm_head_parallel = [&](const uint8_t* src, size_t src_bytes) -> bool {
        const size_t want = expected_16x128_bytes(static_cast<int>(s.vocab_size), d);
        if (!src || src_bytes != want) return false;
        constexpr int CHUNK_ROWS = 2048;
        const int total_rows = static_cast<int>(s.vocab_padded);
        const int src_rows_total = static_cast<int>(s.vocab_size);
        const int chunks = (total_rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
        const size_t src_row16_bytes = static_cast<size_t>(d / flm::q4nx::QB16x128_COLS) * flm::q4nx::QB16x128_BYTES;
        const size_t dst_row32_bytes = static_cast<size_t>(pd / flm::q4nx::QB_COLS) * flm::q4nx::QB_BYTES;
        std::atomic<bool> ok{true};
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int c = 0; c < chunks; c++) {
            const int r0 = c * CHUNK_ROWS;
            const int dst_rows = std::min(CHUNK_ROWS, total_rows - r0);
            const int src_rows = std::max(0, std::min(dst_rows, src_rows_total - r0));
            uint8_t* dst_p = s.lm_head_weights.data() + static_cast<size_t>(r0 / flm::q4nx::QB_ROWS) * dst_row32_bytes;
            if (src_rows == 0) {
                std::memset(dst_p, 0, static_cast<size_t>(dst_rows / flm::q4nx::QB_ROWS) * dst_row32_bytes);
            } else {
                const uint8_t* src_p = src + static_cast<size_t>(r0 / flm::q4nx::QB16x128_ROWS) * src_row16_bytes;
                if (!flm::q4nx::repack_q4nx_16x128_to_32x256_vblocks2(dst_p, src_p, src_rows, d, dst_rows, pd)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        }
        return ok.load(std::memory_order_relaxed);
    };

    bool head_loaded = false;
    if (use_mmap) {
        const auto* s_norm = reader.view("model.norm.weight");
        const auto* s_lm = reader.view("lm_head.weight");
        if (s_norm && s_norm->dtype == "BF16" && s_norm->byte_size == static_cast<size_t>(d) * sizeof(bf16) &&
            s_lm && repack_lm_head_parallel(s_lm->data, s_lm->byte_size)) {
            std::memcpy(this->final_rms_weight.data(), s_norm->data, s_norm->byte_size);
            head_loaded = true;
        }
    }
    if (!head_loaded) {
        q4nx.load_weights(this->final_rms_weight, "model.norm.weight");
        buffer<u8> w_lm;
        q4nx.load_weights(w_lm, "lm_head.weight");
        if (!repack_lm_head_parallel(w_lm.data(), w_lm.size())) {
            throw std::runtime_error("gemma_text_npu: failed to repack lm_head.weight for AIE2");
        }
    }
    if (s.lm_head_bo.valid()) {
        s.lm_head_bo.sync_to_device();
    }

    const auto& off = s.offsets;
    std::vector<uint8_t> layer_loaded(num_hidden_layers, 0);
    if (use_mmap) {
        #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
        for (int li = 0; li < static_cast<int>(num_hidden_layers); li++) {
            const std::string pfx = "model.layers." + std::to_string(li) + ".";
            u8* base = this->proj_weights[li].data();
            auto load_q = [&](const std::string& name, size_t dst_off, int sr, int sc, int dr, int dc) -> bool {
                const auto* sv = reader.view(name);
                if (!sv || sv->byte_size != expected_16x128_bytes(sr, sc)) return false;
                return flm::q4nx::repack_q4nx_16x128_to_32x256_vblocks2(base + dst_off, sv->data, sr, sc, dr, dc);
            };
            auto load_bf16 = [&](const std::string& name, bf16* dst, size_t count) -> bool {
                const auto* sv = reader.view(name);
                const size_t bytes = count * sizeof(bf16);
                if (!sv || sv->dtype != "BF16" || sv->byte_size != bytes) return false;
                std::memcpy(dst, sv->data, bytes);
                return true;
            };
            const auto* s_up = reader.view(pfx + "mlp.up_proj.weight");
            const auto* s_gate = reader.view(pfx + "mlp.gate_proj.weight");
            const size_t want_ug = expected_16x128_bytes(I, d);
            const bool ug_ok = s_up && s_gate && s_up->byte_size == want_ug && s_gate->byte_size == want_ug &&
                flm::q4nx::repack_q4nx_16x128_up_gate_vblocks2(
                    base + off.upgate_off, s_up->data, s_gate->data, I, d, pd, aie2_state::UP_GATE_SLICE);

            bf16* rms_ptr = this->rms_weights[li].data();
            bf16* rr_ptr = this->rope_rms_weights[li].data();
            if (ug_ok &&
                load_q(pfx + "self_attn.q_proj.weight", off.q_off, dq, d, dq, pd) &&
                load_q(pfx + "self_attn.k_proj.weight", off.k_off, dk, d, dk, pd) &&
                load_q(pfx + "self_attn.v_proj.weight", off.v_off, dv, d, dv, pd) &&
                load_q(pfx + "self_attn.o_proj.weight", off.o_off, d, dq, pdr, dq) &&
                load_q(pfx + "mlp.down_proj.weight", off.down_off, d, I, pdr, I) &&
                load_bf16(pfx + "input_layernorm.weight", rms_ptr + 0 * d, d) &&
                load_bf16(pfx + "post_attention_layernorm.weight", rms_ptr + 1 * d, d) &&
                load_bf16(pfx + "pre_feedforward_layernorm.weight", rms_ptr + 2 * d, d) &&
                load_bf16(pfx + "post_feedforward_layernorm.weight", rms_ptr + 3 * d, d) &&
                load_bf16(pfx + "self_attn.q_norm.weight", rr_ptr + DH, DH) &&
                load_bf16(pfx + "self_attn.k_norm.weight", rr_ptr + 2 * DH, DH)) {
                layer_loaded[li] = 1;
            }
        }
    }
    reader.close();

    for (uint32_t li = 0; li < num_hidden_layers; li++) {
        if (!layer_loaded[li]) {
            const std::string pfx = "model.layers." + std::to_string(li) + ".";
            u8* base = this->proj_weights[li].data();
            buffer<u8> wq, wk, wv, wo, wup, wgate, wdown;
            q4nx.load_weights(wq, pfx + "self_attn.q_proj.weight");
            q4nx.load_weights(wk, pfx + "self_attn.k_proj.weight");
            q4nx.load_weights(wv, pfx + "self_attn.v_proj.weight");
            q4nx.load_weights(wo, pfx + "self_attn.o_proj.weight");
            q4nx.load_weights(wup, pfx + "mlp.up_proj.weight");
            q4nx.load_weights(wgate, pfx + "mlp.gate_proj.weight");
            q4nx.load_weights(wdown, pfx + "mlp.down_proj.weight");
            if (wq.size() != expected_16x128_bytes(dq, d) ||
                wk.size() != expected_16x128_bytes(dk, d) ||
                wv.size() != expected_16x128_bytes(dv, d) ||
                wo.size() != expected_16x128_bytes(d, dq) ||
                wup.size() != expected_16x128_bytes(I, d) ||
                wgate.size() != expected_16x128_bytes(I, d) ||
                wdown.size() != expected_16x128_bytes(d, I) ||
                !flm::q4nx::repack_q4nx_16x128_to_32x256_vblocks2(base + off.q_off, wq.data(), dq, d, dq, pd) ||
                !flm::q4nx::repack_q4nx_16x128_to_32x256_vblocks2(base + off.k_off, wk.data(), dk, d, dk, pd) ||
                !flm::q4nx::repack_q4nx_16x128_to_32x256_vblocks2(base + off.v_off, wv.data(), dv, d, dv, pd) ||
                !flm::q4nx::repack_q4nx_16x128_to_32x256_vblocks2(base + off.o_off, wo.data(), d, dq, pdr, dq) ||
                !flm::q4nx::repack_q4nx_16x128_up_gate_vblocks2(base + off.upgate_off, wup.data(), wgate.data(), I, d, pd, aie2_state::UP_GATE_SLICE) ||
                !flm::q4nx::repack_q4nx_16x128_to_32x256_vblocks2(base + off.down_off, wdown.data(), d, I, pdr, I)) {
                throw std::runtime_error("gemma_text_npu: failed to repack layer " + std::to_string(li) + " weights for AIE2");
            }
            buffer<bf16> w_pre, w_post, w_pre_mlp, w_post_mlp, w_qn, w_kn;
            q4nx.load_weights(w_pre, pfx + "input_layernorm.weight");
            q4nx.load_weights(w_post, pfx + "post_attention_layernorm.weight");
            q4nx.load_weights(w_pre_mlp, pfx + "pre_feedforward_layernorm.weight");
            q4nx.load_weights(w_post_mlp, pfx + "post_feedforward_layernorm.weight");
            q4nx.load_weights(w_qn, pfx + "self_attn.q_norm.weight");
            q4nx.load_weights(w_kn, pfx + "self_attn.k_norm.weight");
            if (w_pre.size() < static_cast<size_t>(d) || w_post.size() < static_cast<size_t>(d) ||
                w_pre_mlp.size() < static_cast<size_t>(d) || w_post_mlp.size() < static_cast<size_t>(d) ||
                w_qn.size() < static_cast<size_t>(DH) || w_kn.size() < static_cast<size_t>(DH)) {
                throw std::runtime_error("gemma_text_npu: norm weight size mismatch in layer " + std::to_string(li));
            }
            bf16* rms_ptr = this->rms_weights[li].data();
            std::memcpy(rms_ptr + 0 * d, w_pre.data(), static_cast<size_t>(d) * sizeof(bf16));
            std::memcpy(rms_ptr + 1 * d, w_post.data(), static_cast<size_t>(d) * sizeof(bf16));
            std::memcpy(rms_ptr + 2 * d, w_pre_mlp.data(), static_cast<size_t>(d) * sizeof(bf16));
            std::memcpy(rms_ptr + 3 * d, w_post_mlp.data(), static_cast<size_t>(d) * sizeof(bf16));
            bf16* rr_ptr = this->rope_rms_weights[li].data();
            std::memcpy(rr_ptr + DH, w_qn.data(), static_cast<size_t>(DH) * sizeof(bf16));
            std::memcpy(rr_ptr + 2 * DH, w_kn.data(), static_cast<size_t>(DH) * sizeof(bf16));
        }
        if (li < s.proj_bos.size() && s.proj_bos[li].valid()) {
            s.proj_bos[li].sync_to_device();
        }
    }
    this->_aie2_build_views();
    this->clear_context();
}

buffer<bf16> gemma_text_npu::Impl::_aie2_run(const int* ids, int n, bool want_logits)
{
    using namespace flm::q4nx;
    if (n <= 0) return buffer<bf16>();
    if (current_context_length < 0 ||
        static_cast<uint64_t>(current_context_length) + static_cast<uint64_t>(n) > MAX_L) {
        throw std::runtime_error("gemma_text_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
    }
    auto& s = *this->aie2;
    const int d = static_cast<int>(D);
    const int pd = static_cast<int>(s.padded_d);
    const int pdr = static_cast<int>(s.padded_d_rows);
    const int dq = static_cast<int>(DQ);
    const int dk = static_cast<int>(DK);
    const int dh = static_cast<int>(DH);
    const int I = static_cast<int>(INTERMEDIATE_SIZE);
    const uint32_t nh = DQ / DH;
    const uint32_t nkv = DK / DH;
    const float eps = s.rms_eps;
    const int pos0 = this->current_context_length;
    const int half_dh = dh / 2;

    auto ensure_cap = [](std::vector<uint16_t>& buf, size_t need) {
        if (buf.size() < need) buf.resize(need);
    };
    auto& sc = s.scratch;
    ensure_cap(sc.x_buf, static_cast<size_t>(n) * d);
    ensure_cap(sc.h_pad, static_cast<size_t>(n) * pd);
    ensure_cap(sc.mix_buf, static_cast<size_t>(n) * pdr);
    ensure_cap(sc.q, static_cast<size_t>(n) * dq);
    ensure_cap(sc.k, static_cast<size_t>(n) * dk);
    ensure_cap(sc.v, static_cast<size_t>(n) * dk);
    ensure_cap(sc.attn_o, static_cast<size_t>(n) * dq);
    ensure_cap(sc.up_buf, static_cast<size_t>(n) * I);
    ensure_cap(sc.gate_buf, static_cast<size_t>(n) * I);

    if (s.mapped_embedding.valid()) {
        s.mapped_embedding.prefetch_tokens(ids, static_cast<size_t>(n));
    }
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= s.vocab_size) {
            throw std::runtime_error("gemma_text_npu: token id out of range");
        }
        if (s.mapped_embedding.valid()) {
            s.mapped_embedding.lookup(ids[t], &sc.x_buf[static_cast<size_t>(t) * d]);
        } else {
            buffer<bf16> row(reinterpret_cast<bf16*>(&sc.x_buf[static_cast<size_t>(t) * d]), static_cast<size_t>(d));
            this->embedding->forward(ids[t], row);
        }
    }

    const auto& off = s.offsets;
    static thread_local std::vector<float> rope_cos_glob, rope_sin_glob, rope_cos_loc, rope_sin_loc;
    fill_rope_tables(rope_cos_glob, rope_sin_glob, this->inv_freq, half_dh, pos0, n);
    fill_rope_tables(rope_cos_loc, rope_sin_loc, this->inv_freq_local, half_dh, pos0, n);
    const float* const rope_cos_glob_ptr = rope_cos_glob.data();
    const float* const rope_sin_glob_ptr = rope_sin_glob.data();
    const float* const rope_cos_loc_ptr = rope_cos_loc.data();
    const float* const rope_sin_loc_ptr = rope_sin_loc.data();

    for (uint32_t li = 0; li < num_hidden_layers; li++) {
        const auto& lv = s.layers[li];
        const auto& pbo = s.proj_bos[li];
        const uint16_t* rms_base = u16p(rms_weights[li].data());
        const uint16_t* rms_pre_attn = rms_base + static_cast<size_t>(0) * d;
        const uint16_t* rms_post_attn = rms_base + static_cast<size_t>(1) * d;
        const uint16_t* rms_pre_mlp = rms_base + static_cast<size_t>(2) * d;
        const uint16_t* rms_post_mlp = rms_base + static_cast<size_t>(3) * d;
        const uint16_t* q_norm_w = u16p(rope_rms_weights[li].data()) + dh;
        const uint16_t* k_norm_w = u16p(rope_rms_weights[li].data()) + 2 * dh;
        const bool sliding = is_sliding_window(static_cast<int>(li));

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            uint16_t* dst = &sc.h_pad[static_cast<size_t>(t) * pd];
            rms_norm_vec(dst, &sc.x_buf[static_cast<size_t>(t) * d], rms_pre_attn, d, eps);
            if (pd > d) {
                std::memset(dst + d, 0, static_cast<size_t>(pd - d) * sizeof(uint16_t));
            }
        }

        {
            auto shared_a = (n > 1) ? s.runner->share_input_a(sc.h_pad.data(), n, pd, pd)
                                    : flm::aie2::GemmEngine::SharedAGuard{};
            s.runner->linear_bo(sc.q.data(), dq, lv.q_proj, pbo, off.q_off, sc.h_pad.data(), pd, n, "q_proj");
            s.runner->linear_bo(sc.k.data(), dk, lv.k_proj, pbo, off.k_off, sc.h_pad.data(), pd, n, "k_proj");
            s.runner->linear_bo(sc.v.data(), dk, lv.v_proj, pbo, off.v_off, sc.h_pad.data(), pd, n, "v_proj");
        }

        const float* const rope_cos_ptr = sliding ? rope_cos_loc_ptr : rope_cos_glob_ptr;
        const float* const rope_sin_ptr = sliding ? rope_sin_loc_ptr : rope_sin_glob_ptr;
        #pragma omp parallel for if(n >= 4) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            const float* cosv = rope_cos_ptr + static_cast<size_t>(t) * half_dh;
            const float* sinv = rope_sin_ptr + static_cast<size_t>(t) * half_dh;
            for (uint32_t hd = 0; hd < nh; hd++) {
                uint16_t* qh = &sc.q[static_cast<size_t>(t) * dq + static_cast<size_t>(hd) * dh];
                rms_norm_vec(qh, qh, q_norm_w, dh, eps);
                rope_head(qh, cosv, sinv, dh);
            }
            for (uint32_t kh = 0; kh < nkv; kh++) {
                uint16_t* kk = &sc.k[static_cast<size_t>(t) * dk + static_cast<size_t>(kh) * dh];
                rms_norm_vec(kk, kk, k_norm_w, dh, eps);
                rope_head(kk, cosv, sinv, dh);
            }
        }

        uint16_t* kv = u16p(kv_caches[li].data());
        if (sliding) {
            uint16_t* rk = kv + sliding_K_offset;
            uint16_t* rv = kv + sliding_V_offset;
            if (n == 1) {
                const int slot = pos0 % SLIDING_WINDOW;
                std::memcpy(rk + static_cast<size_t>(slot) * dk, sc.k.data(), static_cast<size_t>(dk) * sizeof(uint16_t));
                std::memcpy(rv + static_cast<size_t>(slot) * dk, sc.v.data(), static_cast<size_t>(dk) * sizeof(uint16_t));
                gqa_attention_linear_host(sc.attn_o.data(), sc.q.data(), rk, rv, 1, pos0, nh, nkv, DH,
                                          s.attn_scale, SLIDING_WINDOW);
            } else {
                // Attend against untouched ring slots (< pos0) plus in-flight chunk K/V (>= pos0)
                // before writing the chunk into the circular ring, avoiding wrap-around clobber.
                gqa_attention_sliding_prefill_host(sc.attn_o.data(), sc.q.data(), rk, rv,
                                                   sc.k.data(), sc.v.data(), n, pos0, nh, nkv, DH,
                                                   s.attn_scale, SLIDING_WINDOW);
                const int t_ring0 = std::max(0, n - SLIDING_WINDOW);
                for (int t = t_ring0; t < n; t++) {
                    const int slot = (pos0 + t) % SLIDING_WINDOW;
                    std::memcpy(rk + static_cast<size_t>(slot) * dk, &sc.k[static_cast<size_t>(t) * dk], static_cast<size_t>(dk) * sizeof(uint16_t));
                    std::memcpy(rv + static_cast<size_t>(slot) * dk, &sc.v[static_cast<size_t>(t) * dk], static_cast<size_t>(dk) * sizeof(uint16_t));
                }
            }
        } else {
            uint16_t* gk = kv + K_offset;
            uint16_t* gv = kv + V_offset;
            std::memcpy(gk + static_cast<size_t>(pos0) * dk, sc.k.data(), static_cast<size_t>(n) * dk * sizeof(uint16_t));
            std::memcpy(gv + static_cast<size_t>(pos0) * dk, sc.v.data(), static_cast<size_t>(n) * dk * sizeof(uint16_t));
            gqa_attention_linear_host(sc.attn_o.data(), sc.q.data(), gk, gv, n, pos0, nh, nkv, DH,
                                      s.attn_scale, 0);
        }

        s.runner->linear_bo(sc.mix_buf.data(), pdr, lv.o_proj, pbo, off.o_off, sc.attn_o.data(), dq, n, "o_proj");
        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            uint16_t* mrow = &sc.mix_buf[static_cast<size_t>(t) * pdr];
            rms_norm_vec(mrow, mrow, rms_post_attn, d, eps);
            residual_add(&sc.x_buf[static_cast<size_t>(t) * d], mrow, static_cast<size_t>(d));
            uint16_t* dst = &sc.h_pad[static_cast<size_t>(t) * pd];
            rms_norm_vec(dst, &sc.x_buf[static_cast<size_t>(t) * d], rms_pre_mlp, d, eps);
            if (pd > d) {
                std::memset(dst + d, 0, static_cast<size_t>(pd - d) * sizeof(uint16_t));
            }
        }

        s.runner->linear_geglu_bo(sc.gate_buf.data(), sc.up_buf.data(), lv.ffn_up, lv.ffn_gate,
                                  pbo, off.upgate_off, aie2_state::UP_GATE_SLICE, sc.h_pad.data(), pd, I, n);
        s.runner->linear_bo(sc.mix_buf.data(), pdr, lv.ffn_down, pbo, off.down_off, sc.gate_buf.data(), I, n, "ffn_down");
        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            uint16_t* mrow = &sc.mix_buf[static_cast<size_t>(t) * pdr];
            rms_norm_vec(mrow, mrow, rms_post_mlp, d, eps);
            residual_add(&sc.x_buf[static_cast<size_t>(t) * d], mrow, static_cast<size_t>(d));
        }
    }

    current_context_length += n;
    dirty_rows = std::max(dirty_rows, static_cast<size_t>(current_context_length));
    if (!want_logits) return buffer<bf16>();

    ensure_cap(sc.last_pad, static_cast<size_t>(pd));
    rms_norm_vec(sc.last_pad.data(), &sc.x_buf[static_cast<size_t>(n - 1) * d], u16p(final_rms_weight.data()), d, eps);
    if (pd > d) {
        std::memset(sc.last_pad.data() + d, 0, static_cast<size_t>(pd - d) * sizeof(uint16_t));
    }
    s.runner->linear_vec_bo(u16p(s.logits_buf.data()), s.lm_head, s.lm_head_bo, 0, sc.last_pad.data(), "lm_head");
    return logits_temp;
}

buffer<bf16> gemma_text_npu::Impl::_aie2_prefill(std::vector<int>& ids)
{
    if (ids.empty()) return logits_temp;
    auto& s = *this->aie2;
    s.runner->begin_prefill();
    constexpr int CHUNK = 2048;
    const int total = static_cast<int>(ids.size());
    for (int begin = 0; begin < total; begin += CHUNK) {
        const int n = std::min(CHUNK, total - begin);
        const bool last = (begin + n == total);
        (void)_aie2_run(ids.data() + begin, n, last);
    }
    s.runner->end_prefill(total, "gemma_text");
    return logits_temp;
}

buffer<bf16> gemma_text_npu::Impl::_aie2_get_k_cache(int layer_idx, int idx)
{
    buffer<bf16> k_cache(DK);
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= num_hidden_layers ||
        idx < 0 || static_cast<uint32_t>(idx) >= this->MAX_L ||
        static_cast<size_t>(layer_idx) >= this->kv_caches.size()) {
        k_cache.memset((bf16)0.0f);
        return k_cache;
    }
    if (is_sliding_window(layer_idx)) {
        if (idx < this->current_context_length - SLIDING_WINDOW) {
            header_print("warning", "Out of sliding window range!");
            k_cache.memset((bf16)0.0f);
            return k_cache;
        }
        bf16* k_cache_ptr = this->kv_caches[layer_idx].data();
        const size_t read_ptr = static_cast<size_t>(idx % SLIDING_WINDOW);
        const size_t offset = read_ptr * DK;
        std::memcpy(static_cast<void*>(k_cache.data()), static_cast<const void*>(k_cache_ptr + offset), DK * sizeof(bf16));
    } else {
        bf16* k_cache_ptr = this->kv_caches[layer_idx].data();
        const size_t offset = static_cast<size_t>(idx) * DK;
        std::memcpy(static_cast<void*>(k_cache.data()), static_cast<const void*>(k_cache_ptr + offset), DK * sizeof(bf16));
    }
    return k_cache;
}

buffer<bf16> gemma_text_npu::Impl::_aie2_get_v_cache(int layer_idx, int idx)
{
    buffer<bf16> v_cache(DV);
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= num_hidden_layers ||
        idx < 0 || static_cast<uint32_t>(idx) >= this->MAX_L ||
        static_cast<size_t>(layer_idx) >= this->kv_caches.size()) {
        v_cache.memset((bf16)0.0f);
        return v_cache;
    }
    if (is_sliding_window(layer_idx)) {
        if (idx < this->current_context_length - SLIDING_WINDOW) {
            header_print("warning", "Out of sliding window range!");
            v_cache.memset((bf16)0.0f);
            return v_cache;
        }
        bf16* v_cache_ptr = this->kv_caches[layer_idx].data();
        const size_t read_ptr = static_cast<size_t>(idx % SLIDING_WINDOW);
        const size_t offset = read_ptr * DV;
        const size_t v_offset = static_cast<size_t>(SLIDING_WINDOW) * DV;
        std::memcpy(static_cast<void*>(v_cache.data()), static_cast<const void*>(v_cache_ptr + offset + v_offset), DV * sizeof(bf16));
    } else {
        bf16* v_cache_ptr = this->kv_caches[layer_idx].data();
        const size_t offset = static_cast<size_t>(idx) * DV;
        std::memcpy(static_cast<void*>(v_cache.data()), static_cast<const void*>(v_cache_ptr + offset + V_offset), DV * sizeof(bf16));
    }
    return v_cache;
}

buffer<bf16> gemma_text_npu::Impl::_aie2_get_logits(buffer<bf16>& predict)
{
    auto& s = *this->aie2;
    const int d = static_cast<int>(D);
    const int pd = static_cast<int>(s.padded_d);
    if (s.scratch.last_pad.size() < static_cast<size_t>(pd)) {
        s.scratch.last_pad.resize(static_cast<size_t>(pd));
    }
    flm::q4nx::rms_norm_vec(s.scratch.last_pad.data(), flm::q4nx::u16p(predict.data()),
                            flm::q4nx::u16p(final_rms_weight.data()), d, s.rms_eps);
    if (pd > d) {
        std::memset(s.scratch.last_pad.data() + d, 0, static_cast<size_t>(pd - d) * sizeof(uint16_t));
    }
    s.runner->linear_vec_bo(flm::q4nx::u16p(s.logits_buf.data()),
                            s.lm_head, s.lm_head_bo, 0, s.scratch.last_pad.data(), "lm_head");
    return this->logits_temp;
}

void gemma_text_npu::Impl::_aie2_clear_context()
{
    this->set_context_length(0);
    for (uint32_t i = 0; i < this->num_hidden_layers; i++) {
        this->kv_caches[i].memset((bf16)0);
    }
    this->temp_dirty = false;
    this->dirty_rows = 0;
}

int gemma_text_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from)
{
    const int length = flm::q4nx::host_kv_read(state, this->kv_caches, kv_layout(), this->current_context_length, kv_from, -1, &attn_mask);
    if (length < 0) return -1;
    for (size_t i = 0; i < kv_caches.size(); i++) {
        if (attn_mask[i]) continue;
        state.state[i] = buffer<bf16>(this->kv_caches[i].size());
        std::memcpy(static_cast<void*>(state.state[i].data()),
                    static_cast<const void*>(this->kv_caches[i].data()),
                    this->kv_caches[i].size() * sizeof(bf16));
    }
    return length;
}

int gemma_text_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state)
{
    return flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L, &attn_mask);
}

int gemma_text_npu::Impl::_aie2_write_state(const hybrid_engine_state& state)
{
    bool ok = state.state.size() == this->kv_caches.size();
    for (size_t i = 0; ok && i < kv_caches.size(); i++) {
        if (!attn_mask[i] && state.state[i].size() != this->kv_caches[i].size()) ok = false;
    }
    const int length = ok ? flm::q4nx::host_kv_write(state, this->kv_caches, kv_layout(), this->MAX_L, &attn_mask) : -1;
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    for (size_t i = 0; i < kv_caches.size(); i++) {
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

void gemma_text_npu::Impl::_aie2_allocate_checkpoint_buffers()
{
    this->kv_checkpoint.clear();
    this->kv_checkpoint.resize(num_hidden_layers);
    for (uint32_t i = 0; i < num_hidden_layers; i++) {
        if (is_sliding_window(static_cast<int>(i))) {
            this->kv_checkpoint[i] = buffer<bf16>(this->kv_caches[i].size());
        }
    }
}

int gemma_text_npu::Impl::_aie2_checkpoint()
{
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    if (!is_checkpoint_valid) {
        this->_aie2_allocate_checkpoint_buffers();
    }
    for (uint32_t i = 0; i < num_hidden_layers; i++) {
        if (is_sliding_window(static_cast<int>(i))) {
            std::memcpy(static_cast<void*>(this->kv_checkpoint[i].data()),
                        static_cast<const void*>(this->kv_caches[i].data()),
                        this->kv_caches[i].size() * sizeof(bf16));
        }
    }
    is_checkpoint_valid = true;
    checkpoint_context_length = this->current_context_length;
    return checkpoint_context_length;
}

int gemma_text_npu::Impl::_aie2_restore()
{
    if (!is_checkpoint_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    for (uint32_t i = 0; i < num_hidden_layers; i++) {
        if (is_sliding_window(static_cast<int>(i))) {
            std::memcpy(static_cast<void*>(this->kv_caches[i].data()),
                        static_cast<const void*>(this->kv_checkpoint[i].data()),
                        this->kv_caches[i].size() * sizeof(bf16));
        }
    }
    this->set_context_length(checkpoint_context_length);
    return checkpoint_context_length;
}

void gemma_text_npu::Impl::_aie2_update_max_length(uint32_t MAX_L)
{
    if (MAX_L <= this->MAX_L || this->kv_caches.empty()) return;
    this->MAX_L = MAX_L;
    const size_t kv_cache_size = static_cast<size_t>(MAX_L) * DK * 2;
    const size_t old_v_off = this->V_offset;
    this->K_offset = 0;
    this->V_offset = static_cast<size_t>(MAX_L) * DK;
    for (uint32_t i = 0; i < num_hidden_layers; i++) {
        if (is_sliding_window(static_cast<int>(i))) continue;
        buffer<bf16> next(kv_cache_size);
        next.memset((bf16)0);
        const size_t copy_elems = std::min(old_v_off, this->kv_caches[i].size() / 2);
        if (copy_elems > 0) {
            std::memcpy(static_cast<void*>(next.data()),
                        static_cast<const void*>(this->kv_caches[i].data()),
                        copy_elems * sizeof(bf16));
            std::memcpy(static_cast<void*>(next.data() + this->V_offset),
                        static_cast<const void*>(this->kv_caches[i].data() + old_v_off),
                        copy_elems * sizeof(bf16));
        }
        this->kv_caches[i] = std::move(next);
    }
    this->set_context_length(this->current_context_length);
}

void gemma_text_npu::Impl::_aie2_register(const void* engine)
{
    if (!this->aie2) return;
    std::lock_guard<std::mutex> lock(g_gemma_text_live_mtx);
    g_gemma_text_live_flushers[engine] = [impl = this]() {
        if (impl && impl->aie2 && impl->aie2->runner) {
            impl->aie2->runner->flush_profile();
        }
    };
}

void gemma_text_npu::Impl::_aie2_unregister(const void* engine)
{
    std::lock_guard<std::mutex> lock(g_gemma_text_live_mtx);
    g_gemma_text_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void gemma_text_npu_flush_profile(void* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_gemma_text_live_mtx);
    auto it = g_gemma_text_live_flushers.find(engine);
    if (it != g_gemma_text_live_flushers.end() && it->second) {
        it->second();
    }
}
