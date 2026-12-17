// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + 4-col Q4NX VLM adapter for qwen3vl_npu (Qwen3-VL-4B-Instruct).

#include "qwen3vl_npu_aie2.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "vision/conv3dPatchEmbedding.hpp"
#include "vision/pos_embed_interpolate.hpp"
#include "vision/vision_prefill_helper.hpp"

namespace {

std::mutex g_qwen3vl_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_qwen3vl_live_flushers;

void load_qwen3vl_head_host_fallback(
    qwen3vl_desc& desc,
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

void load_qwen3vl_layer_host_fallback(
    qwen3vl_desc& desc,
    int layer_idx,
    Q4NX& q4nx,
    buffer<u8>& proj_weights,
    buffer<bf16>& rms_weights,
    buffer<bf16>& rope_rms_weights)
{
    qwen3vl_layer_weight_def& wd = *desc.weight_desc[layer_idx];
    u8* w_ptr_begin = proj_weights.data();

    auto load_q = [&](weight_desc_t& w, int col) {
        buffer<u8> tmp;
        q4nx.load_weights(tmp, w.format_name(layer_idx));
        desc.reorder_cpy(w_ptr_begin + w.offset, tmp, col, w.dtype);
        w.load();
    };
    load_q(wd.attn_k, static_cast<int>(desc.D));
    load_q(wd.attn_v, static_cast<int>(desc.D));
    load_q(wd.attn_q, static_cast<int>(desc.D));
    load_q(wd.attn_output, static_cast<int>(desc.DQ));

    {
        u8* w_ptr = w_ptr_begin + wd.ffn_up.offset;
        buffer<u8> w_up;
        buffer<u8> w_gate;
        q4nx.load_weights(w_up, wd.ffn_up.format_name(layer_idx));
        q4nx.load_weights(w_gate, wd.ffn_gate.format_name(layer_idx));
        assert(wd.ffn_up.shape[1] % qwen3vl_desc::UP_GATE_OUTDIM_REORDER == 0);
        assert(wd.ffn_gate.shape[1] % qwen3vl_desc::UP_GATE_OUTDIM_REORDER == 0);
        const int slices = static_cast<int>(wd.ffn_up.shape[1]) / qwen3vl_desc::UP_GATE_OUTDIM_REORDER;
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
    for (weight_desc_t* d : {&wd.input_layer_norm, &wd.post_attntion_norm}) {
        buffer<bf16> w;
        q4nx.load_weights(w, d->format_name(layer_idx));
        std::memcpy(rms_base + d->offset, w.data(), d->get_size());
        d->load();
    }

    u8* rope_rms_base = reinterpret_cast<u8*>(rope_rms_weights.data());
    for (weight_desc_t* d : {&wd.attn_q_norm, &wd.attn_k_norm}) {
        buffer<bf16> w;
        q4nx.load_weights(w, d->format_name(layer_idx));
        std::memcpy(rope_rms_base + d->offset, w.data(), d->get_size());
        d->load();
    }
}

inline float bf16_dot_bf16(const uint16_t* a, const uint16_t* b, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        const __m512 av = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i))), 16));
        const __m512 bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))), 16));
        acc = _mm512_fmadd_ps(av, bv, acc);
    }
    sum = _mm512_reduce_add_ps(acc);
#endif
    for (; i < n; ++i) {
        sum += flm::q4nx::bf2f(a[i]) * flm::q4nx::bf2f(b[i]);
    }
    return sum;
}

void vision_segmented_qkv_mha_host(uint16_t* out,
                                   const uint16_t* qkv,
                                   const std::vector<int>& cu_seqlens,
                                   int num_heads,
                                   int head_dim) {
    const int hidden = num_heads * head_dim;
    const int stride_qkv = 3 * hidden;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int num_segs = static_cast<int>(cu_seqlens.size()) - 1;
    if (num_segs <= 0) return;

    struct Task { int s0, s1, h; };
    std::vector<Task> tasks;
    tasks.reserve(static_cast<size_t>(num_segs) * num_heads);
    for (int seg = 0; seg < num_segs; ++seg) {
        const int s0 = cu_seqlens[static_cast<size_t>(seg)];
        const int s1 = cu_seqlens[static_cast<size_t>(seg + 1)];
        if (s1 <= s0) continue;
        for (int h = 0; h < num_heads; ++h) {
            tasks.push_back(Task{s0, s1, h});
        }
    }

    #pragma omp parallel num_threads(flm::q4nx::host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> acc;
        if (acc.size() < static_cast<size_t>(head_dim)) acc.resize(static_cast<size_t>(head_dim));
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
            const int s0 = tasks[static_cast<size_t>(ti)].s0;
            const int s1 = tasks[static_cast<size_t>(ti)].s1;
            const int h = tasks[static_cast<size_t>(ti)].h;
            const int len = s1 - s0;
            if (static_cast<int>(scores.size()) < len) scores.resize(static_cast<size_t>(len));

            const uint16_t* k_base = qkv + static_cast<size_t>(s0) * stride_qkv + hidden + static_cast<size_t>(h) * head_dim;
            const uint16_t* v_base = qkv + static_cast<size_t>(s0) * stride_qkv + 2 * hidden + static_cast<size_t>(h) * head_dim;
            for (int qi = 0; qi < len; ++qi) {
                const uint16_t* qh = qkv + static_cast<size_t>(s0 + qi) * stride_qkv + static_cast<size_t>(h) * head_dim;
                float mx = -3.4e38f;
                flm::q4nx::gqa_scores_strided_run(scores.data(), qh, k_base, static_cast<size_t>(stride_qkv),
                                                  len, static_cast<uint32_t>(head_dim), scale, mx, true);
                flm::q4nx::gqa_softmax_inplace(scores.data(), len, mx);
                std::fill_n(acc.data(), static_cast<size_t>(head_dim), 0.0f);
                flm::q4nx::gqa_v_accum_strided_run(acc.data(), scores.data(), v_base, static_cast<size_t>(stride_qkv),
                                                   len, static_cast<uint32_t>(head_dim));
                flm::q4nx::gqa_store_bf16(out + static_cast<size_t>(s0 + qi) * hidden + static_cast<size_t>(h) * head_dim,
                                          acc.data(), static_cast<uint32_t>(head_dim));
            }
        }
    }
}

void vision_host_blocked_matmul(uint16_t* y,
                                const uint16_t* x,
                                const uint16_t* w_blocked,
                                int M, int K_pad, int N_pad) {
    const int n_blocks = N_pad / flm::qwen3vl_aie2::kVisBlockN;
    #pragma omp parallel num_threads(flm::q4nx::host_threads())
    {
        std::vector<uint16_t> tile(static_cast<size_t>(flm::qwen3vl_aie2::kVisBlockN) * K_pad);
        #pragma omp for schedule(static)
        for (int nb = 0; nb < n_blocks; ++nb) {
            const int n0 = nb * flm::qwen3vl_aie2::kVisBlockN;
            flm::qwen3vl_aie2::unpack_vision_blocked_bf16_tile(
                w_blocked, K_pad, tile.data(), K_pad, n0, 0, flm::qwen3vl_aie2::kVisBlockN, K_pad);
            for (int m = 0; m < M; ++m) {
                const uint16_t* xr = x + static_cast<size_t>(m) * K_pad;
                uint16_t* yr = y + static_cast<size_t>(m) * N_pad + n0;
                for (int r = 0; r < flm::qwen3vl_aie2::kVisBlockN; ++r) {
                    const uint16_t* wr = tile.data() + static_cast<size_t>(r) * K_pad;
                    yr[r] = flm::q4nx::f2bf(bf16_dot_bf16(xr, wr, K_pad));
                }
            }
        }
    }
}

void apply_bias_and_gelu_bf16(uint16_t* data, const uint16_t* bias, int M, int N_pad, int N_real, bool do_gelu) {
    if (do_gelu && bias != nullptr && N_pad == N_real) {
        simd_bias_add_gelu(
            reinterpret_cast<bf16*>(data),
            reinterpret_cast<const bf16*>(bias),
            reinterpret_cast<bf16*>(data),
            static_cast<size_t>(M) * static_cast<size_t>(N_real),
            static_cast<size_t>(N_real));
        return;
    }
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static) if (static_cast<int64_t>(M) * N_pad > 8192)
    for (int m = 0; m < M; ++m) {
        uint16_t* row = data + static_cast<size_t>(m) * N_pad;
        if (do_gelu) {
            flm::q4nx::bias_gelu_tanh_bf16(row, bias, N_real);
        } else if (bias) {
            int n = 0;
#if FLM_Q4NX_HAS_AVX512
            for (; n + 16 <= N_real; n += 16) {
                const __m512 v = _mm512_add_ps(
                    flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + n))),
                    flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + n))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + n), flm::q4nx::f2bf_512(v));
            }
#endif
            for (; n < N_real; ++n) {
                row[n] = flm::q4nx::f2bf(flm::q4nx::bf2f(row[n]) + flm::q4nx::bf2f(bias[n]));
            }
        }
        if (N_real < N_pad) {
            std::memset(row + N_real, 0, static_cast<size_t>(N_pad - N_real) * sizeof(uint16_t));
        }
    }
}

}  // namespace

bool qwen3vl_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance)
{
    if (this->npu == nullptr || this->npu->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& s = *this->aie2;
    s.rms_eps = this->config.get<f32>("rms_norm_eps", qwen3vl_desc::rms_eps);

    this->layer_app_manager = nullptr;
    s.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    s.runner->init(npu_instance, this->config.exec_path, "qwen3vl");

    rms_weights.resize(desc.num_hidden_layers);
    rope_rms_weights.resize(desc.num_hidden_layers);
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
        rope_rms_weights[i] = buffer<bf16>(desc.rope_rms_weights_byte_size / sizeof(bf16));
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

    this->K03_offset = 0;
    this->K47_offset = 0;
    this->V03_offset = static_cast<size_t>(this->MAX_L) * desc.DK;
    this->V47_offset = 0;
    this->current_context_length = 0;
    this->general_token_idx = 0;
    this->dirty_rows = 0;
    return true;
}

void qwen3vl_npu::Impl::_aie2_build_views()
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

        const int slices = I / qwen3vl_desc::UP_GATE_OUTDIM_REORDER;
        const size_t slice_bytes = wd.ffn_up.get_size() / static_cast<size_t>(slices);
        const int slice_rb = qwen3vl_desc::UP_GATE_OUTDIM_REORDER / QB_ROWS;
        lv.ffn_up = qmat{base + wd.ffn_up.offset, I, D, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_gate = qmat{base + wd.ffn_up.offset + slice_bytes, I, D, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_down = qmat{base + wd.ffn_down.offset, D, I, is_s, 2, 0, 0};
    }

    s.lm_head = qmat{lm_head_weights.data(), static_cast<int>(desc.vocab_size), D, false, 2, 0, 0};
    s.lm_head.is_signed = detect_q4_signed(s.lm_head, false);
}

void qwen3vl_npu::Impl::_aie2_load_vision_weights()
{
    auto& s = *this->aie2;
    const std::string vpath = this->config.get<std::string>("vision_model_weight", "");
    if (vpath.empty()) return;

    SafeTensors st(vpath);
    auto& v = s.vision;
    constexpr int H = static_cast<int>(QWEN3_VISION_HIDDEN_SIZE);              // 1024
    constexpr int I_vis = static_cast<int>(QWEN3_VISION_MLP_INTERMEDIATE_SIZE); // 4096
    constexpr int MH = static_cast<int>(QWEN3_DEEPSTACK_HIDDEN_SIZE);          // 4096
    const int MO = static_cast<int>(desc.D);                                   // 2560 for 4B
    v.output_dim = MO;

    st.load_weights(v.patch_embed_w, "model.visual.patch_embed.proj.weight");
    st.load_weights(v.patch_embed_b, "model.visual.patch_embed.proj.bias");
    st.load_weights(v.pos_embed_w, "model.visual.pos_embed.weight");

    auto load_lin = [&](aie2_state::vision_linear& dst, const std::string& prefix, int K_pad, int N_pad, int N_real) {
        dst.K_pad = K_pad;
        dst.N_pad = N_pad;
        dst.N_real = N_real;
        dst.bias = buffer<bf16>(static_cast<size_t>(N_pad));
        dst.bias.memset((bf16)0.0f);
        st.load_weights(dst.bias, prefix + ".bias", 0);
        dst.weight = buffer<bf16>(static_cast<size_t>(N_pad) * K_pad);
        dst.weight.memset((bf16)0.0f);
        flm::q4nx::advise_hugepage(dst.weight.data(), dst.weight.size() * sizeof(bf16));
        st.load_weights(dst.weight, prefix + ".weight", 0);
    };

    v.layers.resize(QWEN3_VISION_NUM_LAYERS);
    for (int li = 0; li < static_cast<int>(QWEN3_VISION_NUM_LAYERS); ++li) {
        const std::string p = "model.visual.blocks." + std::to_string(li) + ".";
        auto& L = v.layers[static_cast<size_t>(li)];
        st.load_weights(L.norm1_w, p + "norm1.weight");
        st.load_weights(L.norm1_b, p + "norm1.bias");
        st.load_weights(L.norm2_w, p + "norm2.weight");
        st.load_weights(L.norm2_b, p + "norm2.bias");
        load_lin(L.qkv, p + "attn.qkv", H, 3 * H, 3 * H);
        load_lin(L.proj, p + "attn.proj", H, H, H);
        load_lin(L.fc1, p + "mlp.linear_fc1", H, I_vis, I_vis);
        load_lin(L.fc2, p + "mlp.linear_fc2", I_vis, H, H);
    }

    v.mergers.resize(QWEN3_VISION_DEEPSTACK_NUM_LAYERS);
    for (int ds = 0; ds < static_cast<int>(QWEN3_VISION_DEEPSTACK_NUM_LAYERS) - 1; ++ds) {
        const std::string p = "model.visual.deepstack_merger_list." + std::to_string(ds) + ".";
        auto& M = v.mergers[static_cast<size_t>(ds)];
        st.load_weights(M.norm_w, p + "norm.weight");
        st.load_weights(M.norm_b, p + "norm.bias");
        load_lin(M.fc1, p + "linear_fc1", MH, MH, MH);
        load_lin(M.fc2, p + "linear_fc2", MH, MO, MO);
    }
    {
        auto& M = v.mergers[QWEN3_VISION_DEEPSTACK_NUM_LAYERS - 1];
        st.load_weights(M.norm_w, "model.visual.merger.norm.weight");
        st.load_weights(M.norm_b, "model.visual.merger.norm.bias");
        load_lin(M.fc1, "model.visual.merger.linear_fc1", MH, MH, MH);
        load_lin(M.fc2, "model.visual.merger.linear_fc2", MH, MO, MO);
    }
    v.loaded = true;
}

void qwen3vl_npu::Impl::_aie2_load_weights(Q4NX& q4nx)
{
    auto& s = *this->aie2;
    if (this->is_vlm) {
        this->_aie2_load_vision_weights();
    }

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
        load_qwen3vl_head_host_fallback(this->desc, q4nx, this->lm_head_weights, this->final_rms_weight);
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
            u8* rope_base = reinterpret_cast<u8*>(this->rope_rms_weights[li].data());
            const size_t rope_cap = this->rope_rms_weights[li].size() * sizeof(bf16);
            const std::string pfx = "model.layers." + std::to_string(li) + ".";

            auto load_q = [&](weight_desc_t& w, const std::string& tname, int cols) -> bool {
                const auto* sv = reader.view(tname);
                const size_t want = w.get_size();
                if (!sv || sv->byte_size != want || want > proj_cap || w.offset > proj_cap - want) return false;
                return flm::q4nx::reorder_q4nx_vblocks2(proj_base + w.offset, sv->data, want, cols);
            };
            auto load_bf16 = [&](weight_desc_t& w, const std::string& tname, u8* base, size_t cap) -> bool {
                const auto* sv = reader.view(tname);
                const size_t want = w.get_size();
                if (!sv || sv->dtype != "BF16" || sv->byte_size != want || want > cap || w.offset > cap - want) return false;
                std::memcpy(base + w.offset, sv->data, want);
                return true;
            };

            const auto* s_up = reader.view(pfx + "mlp.up_proj.weight");
            const auto* s_gate = reader.view(pfx + "mlp.gate_proj.weight");
            const size_t up_bytes = wd.ffn_up.get_size();
            const bool ug_ok = s_up && s_gate &&
                s_up->byte_size == up_bytes && s_gate->byte_size == up_bytes &&
                wd.ffn_gate.get_size() == up_bytes &&
                up_bytes <= proj_cap / 2 && wd.ffn_up.offset <= proj_cap - 2 * up_bytes &&
                flm::q4nx::reorder_q4nx_up_gate_vblocks2(
                    proj_base + wd.ffn_up.offset, s_up->data, s_gate->data, up_bytes,
                    static_cast<int>(desc.D), static_cast<int>(desc.intermediate_size),
                    qwen3vl_desc::UP_GATE_OUTDIM_REORDER);

            if (ug_ok &&
                load_q(wd.attn_k, pfx + "self_attn.k_proj.weight", static_cast<int>(desc.D)) &&
                load_q(wd.attn_v, pfx + "self_attn.v_proj.weight", static_cast<int>(desc.D)) &&
                load_q(wd.attn_q, pfx + "self_attn.q_proj.weight", static_cast<int>(desc.D)) &&
                load_q(wd.attn_output, pfx + "self_attn.o_proj.weight", static_cast<int>(desc.DQ)) &&
                load_q(wd.ffn_down, pfx + "mlp.down_proj.weight", static_cast<int>(desc.intermediate_size)) &&
                load_bf16(wd.input_layer_norm, pfx + "input_layernorm.weight", rms_base, rms_cap) &&
                load_bf16(wd.post_attntion_norm, pfx + "post_attention_layernorm.weight", rms_base, rms_cap) &&
                load_bf16(wd.attn_q_norm, pfx + "self_attn.q_norm.weight", rope_base, rope_cap) &&
                load_bf16(wd.attn_k_norm, pfx + "self_attn.k_norm.weight", rope_base, rope_cap)) {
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
            load_qwen3vl_layer_host_fallback(
                this->desc, static_cast<int>(layer_idx), q4nx,
                this->proj_weights[layer_idx], this->rms_weights[layer_idx], this->rope_rms_weights[layer_idx]);
        }
        if (layer_idx < s.proj_bos.size() && s.proj_bos[layer_idx].valid()) {
            s.proj_bos[layer_idx].sync_to_device();
        }
    }
    this->_aie2_build_views();
    this->clear_context();
}

std::vector<std::vector<bf16>> qwen3vl_npu::Impl::_aie2_encode_images(void* payload_ptr)
{
    auto& s = *this->aie2;
    auto& vw = s.vision;
    if (!vw.loaded || !payload_ptr) return {};

    auto* payload = static_cast<qwen3vl_image_payload_t*>(payload_ptr);
    if (payload->images.empty()) return {};

    std::vector<std::vector<int32_t>> image_grid_thw;
    std::vector<int> cu_image_seqlens;
    cu_image_seqlens.push_back(0);
    int seq_len = 0;
    for (const auto& img : payload->images) {
        const int t = img.grid_h * img.grid_w;
        seq_len += t;
        cu_image_seqlens.push_back(seq_len);
        image_grid_thw.push_back({1, img.grid_h, img.grid_w});
    }
    if (seq_len <= 0) return {};

    constexpr int H = static_cast<int>(QWEN3_VISION_HIDDEN_SIZE);               // 1024
    constexpr int NH = static_cast<int>(QWEN3_VISION_NUM_HEADS);               // 16
    constexpr int HD = static_cast<int>(QWEN3_VISION_HEAD_DIM);                // 64
    constexpr int I_vis = static_cast<int>(QWEN3_VISION_MLP_INTERMEDIATE_SIZE); // 4096
    constexpr int MH = static_cast<int>(QWEN3_DEEPSTACK_HIDDEN_SIZE);          // 4096
    constexpr int merge_sq = QWEN3_SPATIAL_MERGE_SIZE * QWEN3_SPATIAL_MERGE_SIZE; // 4
    const int MO = vw.output_dim > 0 ? vw.output_dim : static_cast<int>(desc.D);
    const int deepstack_seq_len = seq_len / merge_sq;

    // 1. Conv3D patch embedding + interpolated 2D positional embedding.
    std::vector<bf16> patch_embed = conv3d_patch_embed_avx512_max_performance(
        payload->_data__processed.data(),
        vw.patch_embed_w.data(),
        vw.patch_embed_b.data(),
        seq_len,
        3,
        QWEN3_VISION_EMBED_DIM,
        QWEN3_TEMPORAL_PATCH_SIZE,
        QWEN3_PATCH_SIZE);

    std::vector<bf16> pos_embeds = fast_pos_embed_interpolate(
        image_grid_thw,
        vw.pos_embed_w.data(),
        static_cast<int>(std::sqrt(QWEN3_VISION_NUM_POSITION_EMBEDDINGS)),
        QWEN3_VISION_EMBED_DIM,
        QWEN3_SPATIAL_MERGE_SIZE);

    std::vector<uint16_t> hidden(static_cast<size_t>(seq_len) * H);
    simd_add(patch_embed.data(), pos_embeds.data(),
             reinterpret_cast<bf16*>(hidden.data()), static_cast<size_t>(seq_len) * H);

    // 2. 2D vision RoPE tables.
    std::vector<float> rotary_pos_emb = rot_pos_emb_float(
        image_grid_thw,
        QWEN3_SPATIAL_MERGE_SIZE,
        QWEN3_VISION_HEAD_DIM / 2);
    std::vector<float> cos_emb, sin_emb;
    cos_sine_pose_emb(rotary_pos_emb, cos_emb, sin_emb);

    auto run_vis_lin = [&](uint16_t* dst, const uint16_t* src, const aie2_state::vision_linear& lin, int M, bool do_gelu) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(lin.weight.data());
        flm::aie2::GemmEngine* gemm = s.runner ? s.runner->gemm_engine() : nullptr;
        bool ran_npu = false;
        if (gemm && gemm->ready() && M >= 16) {
            const flm::aie2::TileBFillerStrided filler =
                [wb, K_pad = lin.K_pad](uint16_t* tile_dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    flm::qwen3vl_aie2::unpack_vision_blocked_bf16_tile(
                        wb, K_pad, tile_dst, dst_stride, n0, k0, n_valid, k_valid);
                };
            ran_npu = gemm->gemm_bf16_tiled(M, lin.K_pad, lin.N_pad, src, lin.K_pad, dst, lin.N_pad, filler);
        }
        if (!ran_npu) {
            vision_host_blocked_matmul(dst, src, wb, M, lin.K_pad, lin.N_pad);
        }
        apply_bias_and_gelu_bf16(dst, reinterpret_cast<const uint16_t*>(lin.bias.data()), M, lin.N_pad, lin.N_real, do_gelu);
    };

    std::vector<uint16_t> norm_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> qkv_buf(static_cast<size_t>(seq_len) * 3 * H);
    std::vector<uint16_t> attn_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> o_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> fc1_buf(static_cast<size_t>(seq_len) * I_vis);
    std::vector<uint16_t> ds_in_buf(static_cast<size_t>(deepstack_seq_len) * MH);
    std::vector<uint16_t> ds_fc1_buf(static_cast<size_t>(deepstack_seq_len) * MH);

    std::vector<std::vector<bf16>> final_res;
    final_res.reserve(QWEN3_VISION_DEEPSTACK_NUM_LAYERS);

    // 3. 24 vision transformer blocks + 3 deepstack feature mergers (layers 5, 11, 17).
    for (int li = 0; li < static_cast<int>(QWEN3_VISION_NUM_LAYERS); ++li) {
        auto& L = vw.layers[static_cast<size_t>(li)];

        layernorm_parallel(seq_len, H, reinterpret_cast<bf16*>(hidden.data()),
                           L.norm1_w.data(), L.norm1_b.data(), QWEN3_VISION_LAYER_NORM_EPSILON,
                           reinterpret_cast<bf16*>(norm_buf.data()));

        run_vis_lin(qkv_buf.data(), norm_buf.data(), L.qkv, seq_len, /*do_gelu=*/false);
        apply_rotary_pos_emb_vision_inplace(
            reinterpret_cast<bf16*>(qkv_buf.data()), cos_emb.data(), sin_emb.data(),
            seq_len, seq_len, H, NH);

        vision_segmented_qkv_mha_host(attn_buf.data(), qkv_buf.data(), cu_image_seqlens, NH, HD);

        run_vis_lin(o_buf.data(), attn_buf.data(), L.proj, seq_len, /*do_gelu=*/false);
        flm::q4nx::residual_add(hidden.data(), o_buf.data(), static_cast<size_t>(seq_len) * H);

        layernorm_parallel(seq_len, H, reinterpret_cast<bf16*>(hidden.data()),
                           L.norm2_w.data(), L.norm2_b.data(), QWEN3_VISION_LAYER_NORM_EPSILON,
                           reinterpret_cast<bf16*>(norm_buf.data()));

        run_vis_lin(fc1_buf.data(), norm_buf.data(), L.fc1, seq_len, /*do_gelu=*/true);
        run_vis_lin(o_buf.data(), fc1_buf.data(), L.fc2, seq_len, /*do_gelu=*/false);
        flm::q4nx::residual_add(hidden.data(), o_buf.data(), static_cast<size_t>(seq_len) * H);

        if (li == 5 || li == 11 || li == 17) {
            const int ds_idx = static_cast<int>(final_res.size());
            auto& M = vw.mergers[static_cast<size_t>(ds_idx)];
            // Deepstack mergers 0..2 apply post-shuffle LayerNorm over merged 4096-wide tokens.
            layernorm_parallel(deepstack_seq_len, MH, reinterpret_cast<bf16*>(hidden.data()),
                               M.norm_w.data(), M.norm_b.data(), QWEN3_VISION_LAYER_NORM_EPSILON,
                               reinterpret_cast<bf16*>(ds_in_buf.data()));
            run_vis_lin(ds_fc1_buf.data(), ds_in_buf.data(), M.fc1, deepstack_seq_len, /*do_gelu=*/true);
            std::vector<bf16> out(static_cast<size_t>(deepstack_seq_len) * MO);
            run_vis_lin(reinterpret_cast<uint16_t*>(out.data()), ds_fc1_buf.data(), M.fc2, deepstack_seq_len, /*do_gelu=*/false);
            final_res.push_back(std::move(out));
        }
    }

    // 4. Final merger (index 3): pre-shuffle LayerNorm over unmerged 1024-wide tokens, then 4096 -> 4096 GELU -> D.
    {
        auto& M = vw.mergers[QWEN3_VISION_DEEPSTACK_NUM_LAYERS - 1];
        layernorm_parallel(seq_len, H, reinterpret_cast<bf16*>(hidden.data()),
                           M.norm_w.data(), M.norm_b.data(), QWEN3_VISION_LAYER_NORM_EPSILON,
                           reinterpret_cast<bf16*>(ds_in_buf.data()));
        run_vis_lin(ds_fc1_buf.data(), ds_in_buf.data(), M.fc1, deepstack_seq_len, /*do_gelu=*/true);
        std::vector<bf16> out(static_cast<size_t>(deepstack_seq_len) * MO);
        run_vis_lin(reinterpret_cast<uint16_t*>(out.data()), ds_fc1_buf.data(), M.fc2, deepstack_seq_len, /*do_gelu=*/false);
        final_res.push_back(std::move(out));
    }

    return final_res;
}

buffer<bf16> qwen3vl_npu::Impl::_aie2_run(const int* ids, int n, void* payload, bool want_logits)
{
    using namespace flm::q4nx;
    if (n <= 0) return buffer<bf16>();
    if (current_context_length < 0 ||
        static_cast<uint64_t>(current_context_length) + static_cast<uint64_t>(n) > MAX_L) {
        throw std::runtime_error("qwen3vl_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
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

    // Build 3-axis interleaved M-RoPE indices and optional vision + deepstack embeddings.
    std::vector<int> input_idx(static_cast<size_t>(n) * 3);
    std::vector<bool> vision_mask(static_cast<size_t>(n), false);
    std::vector<std::vector<bf16>> image_embedding;
    const int saved_general_idx = this->general_token_idx;
    int next_general_idx = saved_general_idx;
    if (payload != nullptr) {
        std::vector<int> id_vec(ids, ids + n);
        input_idx = this->get_input_idx(vision_mask, id_vec, static_cast<qwen3vl_image_payload_t*>(payload));
        this->general_token_idx = saved_general_idx;  // Commit only after forward succeeds.
        if (this->is_vlm) {
            image_embedding = this->_aie2_encode_images(payload);
        }
        next_general_idx = input_idx[static_cast<size_t>(n) * 3 - 1] + 1;
    } else {
        for (int t = 0; t < n; ++t) {
            const int g = saved_general_idx + t;
            input_idx[static_cast<size_t>(t) * 3 + 0] = g;
            input_idx[static_cast<size_t>(t) * 3 + 1] = g;
            input_idx[static_cast<size_t>(t) * 3 + 2] = g;
        }
        next_general_idx = saved_general_idx + n;
    }

    if (s.mapped_embedding.valid()) {
        s.mapped_embedding.prefetch_tokens(ids, static_cast<size_t>(n));
    }
    const bool has_vision = (payload != nullptr && image_embedding.size() == QWEN3_VISION_DEEPSTACK_NUM_LAYERS);
    const bf16* vision_ptr = has_vision ? image_embedding[3].data() : nullptr;
    const bf16* vision_end = has_vision ? (vision_ptr + image_embedding[3].size()) : nullptr;
    for (int t = 0; t < n; ++t) {
        if (vision_mask[static_cast<size_t>(t)] && vision_ptr != nullptr) {
            if (vision_ptr + D > vision_end) {
                throw std::runtime_error("qwen3vl_npu(aie2): vision token pointer out of bounds");
            }
            std::memcpy(&sc.x_buf[static_cast<size_t>(t) * D], vision_ptr, static_cast<size_t>(D) * sizeof(uint16_t));
            vision_ptr += D;
        } else {
            if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= desc.vocab_size) {
                throw std::runtime_error("qwen3vl_npu: token id out of range");
            }
            if (s.mapped_embedding.valid()) {
                s.mapped_embedding.lookup(ids[t], &sc.x_buf[static_cast<size_t>(t) * D]);
            } else {
                buffer<bf16> row(reinterpret_cast<bf16*>(&sc.x_buf[static_cast<size_t>(t) * D]), static_cast<size_t>(D));
                this->embedding->forward(ids[t], row);
            }
        }
    }

    const int half_dh = DH / 2;
    for (uint32_t li = 0; li < desc.num_hidden_layers; li++) {
        const auto& wd = *desc.weight_desc[li];
        const auto& lv = s.layers[li];
        const uint8_t* rms_base = reinterpret_cast<const uint8_t*>(rms_weights[li].data());
        const uint16_t* pre_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.input_layer_norm.offset);
        const uint16_t* post_norm = reinterpret_cast<const uint16_t*>(rms_base + wd.post_attntion_norm.offset);
        const uint8_t* rope_base = reinterpret_cast<const uint8_t*>(rope_rms_weights[li].data());
        const uint16_t* q_norm = reinterpret_cast<const uint16_t*>(rope_base + wd.attn_q_norm.offset);
        const uint16_t* k_norm = reinterpret_cast<const uint16_t*>(rope_base + wd.attn_k_norm.offset);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], pre_norm, D, eps);
        }

        const auto& pbo = s.proj_bos[li];
        {
            auto shared_a = (n > 1) ? s.runner->share_input_a(sc.h_buf.data(), n, D, D)
                                    : flm::aie2::GemmEngine::SharedAGuard{};
            s.runner->linear_bo(sc.q.data(), DQ, lv.q_proj, pbo, wd.attn_q.offset, sc.h_buf.data(), D, n, "q_proj");
            s.runner->linear_bo(sc.k.data(), DK, lv.k_proj, pbo, wd.attn_k.offset, sc.h_buf.data(), D, n, "k_proj");
            s.runner->linear_bo(sc.v.data(), DK, lv.v_proj, pbo, wd.attn_v.offset, sc.h_buf.data(), D, n, "v_proj");
        }

        uint16_t* kv = u16p(kv_caches[li].data());
        uint16_t* k_cache = kv;
        uint16_t* v_cache = kv + this->V03_offset;
        #pragma omp parallel if(n >= 4) num_threads(host_threads())
        {
            float cosv[256];
            float sinv[256];
            #pragma omp for schedule(static)
            for (int t = 0; t < n; t++) {
                const int pos = pos0 + t;
                flm::qwen3vl_aie2::fill_interleaved_mrope_cos_sin(
                    cosv, sinv,
                    input_idx[static_cast<size_t>(t) * 3 + 0],
                    input_idx[static_cast<size_t>(t) * 3 + 1],
                    input_idx[static_cast<size_t>(t) * 3 + 2],
                    half_dh, desc.inv_freq);
                for (int hd = 0; hd < nh; hd++) {
                    uint16_t* qh = &sc.q[static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH];
                    rms_norm_vec(qh, qh, q_norm, DH, eps);
                    rope_head(qh, cosv, sinv, DH);
                }
                for (int kh = 0; kh < nkv; kh++) {
                    uint16_t* khp = &sc.k[static_cast<size_t>(t) * DK + static_cast<size_t>(kh) * DH];
                    rms_norm_vec(khp, khp, k_norm, DH, eps);
                    rope_head(khp, cosv, sinv, DH);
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
                                  n, pos0, desc.num_heads, desc.num_kv_heads, desc.DH,
                                  attn_scale, /*window_size=*/0);

        s.runner->linear_bo(sc.mix_buf.data(), D, lv.o_proj, pbo, wd.attn_output.offset, sc.attn_o.data(), DQ, n, "o_proj");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);

        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; t++) {
            rms_norm_vec(&sc.h_buf[static_cast<size_t>(t) * D], &sc.x_buf[static_cast<size_t>(t) * D], post_norm, D, eps);
        }

        s.runner->linear_swiglu_bo(sc.gate_buf.data(), sc.up_buf.data(),
                                   lv.ffn_up, lv.ffn_gate, pbo, wd.ffn_up.offset,
                                   qwen3vl_desc::UP_GATE_OUTDIM_REORDER, sc.h_buf.data(), D, I, n);
        s.runner->linear_bo(sc.mix_buf.data(), D, lv.ffn_down, pbo, wd.ffn_down.offset, sc.gate_buf.data(), I, n, "down_proj");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);

        // Deepstack: inject per-stage vision residual into vision token rows after layers 0, 1, 2.
        if (has_vision && li < 3) {
            flm::qwen3vl_aie2::apply_deepstack_residual_bf16(
                sc.x_buf.data(),
                vision_mask,
                reinterpret_cast<const uint16_t*>(image_embedding[li].data()),
                image_embedding[li].size(),
                D);
        }
    }

    this->current_context_length = pos0 + n;
    this->general_token_idx = next_general_idx;
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(this->current_context_length));

    if (!want_logits) return buffer<bf16>();

    uint16_t* last_x = &sc.x_buf[static_cast<size_t>(n - 1) * D];
    rms_norm_vec(u16p(this->x.data()), last_x, u16p(this->final_rms_weight.data()), D, eps);
    s.runner->linear_bo(u16p(this->logits.data()), static_cast<int>(desc.vocab_size),
                        s.lm_head, s.lm_head_bo, 0, u16p(this->x.data()), D, 1, "lm_head");
    return this->logits_valid;
}

buffer<bf16> qwen3vl_npu::Impl::_aie2_forward(int ids)
{
    return this->_aie2_run(&ids, 1, nullptr, true);
}

buffer<bf16> qwen3vl_npu::Impl::_aie2_prefill(std::vector<int>& ids, void* payload)
{
    if (ids.empty()) return buffer<bf16>();
    return this->_aie2_run(ids.data(), static_cast<int>(ids.size()), payload, true);
}

buffer<bf16> qwen3vl_npu::Impl::_aie2_get_logits(buffer<bf16>& predict)
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    rms_norm_vec(u16p(this->x.data()), u16p(predict.data()), u16p(this->final_rms_weight.data()),
                 static_cast<int>(desc.D), s.rms_eps);
    s.runner->linear_bo(u16p(this->logits.data()), static_cast<int>(desc.vocab_size),
                        s.lm_head, s.lm_head_bo, 0, u16p(this->x.data()), static_cast<int>(desc.D), 1, "lm_head");
    return this->logits_valid;
}

buffer<bf16> qwen3vl_npu::Impl::_aie2_get_k_cache(int layer_idx, int idx)
{
    buffer<bf16> k_cache(desc.DK);
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= desc.num_hidden_layers ||
        idx < 0 || static_cast<uint32_t>(idx) >= this->MAX_L) {
        k_cache.memset((bf16)0);
        return k_cache;
    }
    std::memcpy(k_cache.data(), this->kv_caches[layer_idx].data() + static_cast<size_t>(idx) * desc.DK,
                desc.DK * sizeof(bf16));
    return k_cache;
}

buffer<bf16> qwen3vl_npu::Impl::_aie2_get_v_cache(int layer_idx, int idx)
{
    buffer<bf16> v_cache(desc.DV);
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= desc.num_hidden_layers ||
        idx < 0 || static_cast<uint32_t>(idx) >= this->MAX_L) {
        v_cache.memset((bf16)0);
        return v_cache;
    }
    std::memcpy(v_cache.data(), this->kv_caches[layer_idx].data() + this->V03_offset + static_cast<size_t>(idx) * desc.DV,
                desc.DV * sizeof(bf16));
    return v_cache;
}

void qwen3vl_npu::Impl::_aie2_clear_context()
{
    flm::q4nx::host_kv_zero(this->kv_caches, this->kv_layout(), 0, this->dirty_rows);
    this->dirty_rows = 0;
    this->current_context_length = 0;
    this->general_token_idx = 0;
}

int qwen3vl_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from)
{
    return flm::q4nx::host_kv_read(state, this->kv_caches, this->kv_layout(),
                                   this->current_context_length, kv_from, this->general_token_idx);
}

int qwen3vl_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state)
{
    return flm::q4nx::host_kv_write(state, this->kv_caches, this->kv_layout(), this->MAX_L);
}

int qwen3vl_npu::Impl::_aie2_write_state(const hybrid_engine_state& state)
{
    const int length = flm::q4nx::host_kv_write(state, this->kv_caches, this->kv_layout(), this->MAX_L);
    if (length < 0) return -1;
    flm::q4nx::host_kv_zero(this->kv_caches, this->kv_layout(), static_cast<size_t>(length), this->dirty_rows);
    this->dirty_rows = static_cast<size_t>(length);
    this->current_context_length = length;
    this->general_token_idx = state.general_token_idx;
    return length;
}

void qwen3vl_npu::Impl::_aie2_update_max_length(uint32_t MAX_L)
{
    if (MAX_L <= this->MAX_L) return;
    const size_t old_v_off = this->V03_offset;
    this->MAX_L = MAX_L;
    this->V03_offset = static_cast<size_t>(MAX_L) * desc.DK;
    const size_t new_elems = desc.get_kv_cache_size(MAX_L);
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        buffer<bf16> next(new_elems);
        next.memset((bf16)0.0f);
        const size_t copy_k = std::min(old_v_off, this->kv_caches[i].size());
        const size_t copy_v = (this->kv_caches[i].size() > old_v_off)
            ? std::min(this->kv_caches[i].size() - old_v_off, static_cast<size_t>(MAX_L) * desc.DV)
            : 0;
        if (copy_k > 0) std::memcpy(next.data(), this->kv_caches[i].data(), copy_k * sizeof(bf16));
        if (copy_v > 0) std::memcpy(next.data() + this->V03_offset, this->kv_caches[i].data() + old_v_off, copy_v * sizeof(bf16));
        this->kv_caches[i] = std::move(next);
    }
}

void qwen3vl_npu::Impl::_aie2_flush_profile()
{
    if (this->aie2 && this->aie2->runner) {
        this->aie2->runner->flush_profile();
    }
}

void qwen3vl_npu::Impl::_aie2_register(const void* engine)
{
    if (!this->aie2) return;
    std::lock_guard<std::mutex> lock(g_qwen3vl_live_mtx);
    g_qwen3vl_live_flushers[engine] = [impl = this]() {
        if (impl) impl->_aie2_flush_profile();
    };
}

void qwen3vl_npu::Impl::_aie2_unregister(const void* engine)
{
    std::lock_guard<std::mutex> lock(g_qwen3vl_live_mtx);
    g_qwen3vl_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void qwen3vl_npu_flush_profile(void* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_qwen3vl_live_mtx);
    auto it = g_qwen3vl_live_flushers.find(engine);
    if (it != g_qwen3vl_live_flushers.end() && it->second) {
        it->second();
    }
}
