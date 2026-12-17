// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + 4-col Q4NX VLM adapter for qwen2vl_npu (Qwen2.5-VL-3B-Instruct).

#include "qwen2vl_npu_aie2.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "vision/conv3dPatchEmbedding.hpp"

namespace {

std::mutex g_qwen2vl_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_qwen2vl_live_flushers;

void load_qwen2vl_head_host_fallback(
    qwen2vl_desc& desc,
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

void load_qwen2vl_layer_host_fallback(
    qwen2vl_desc& desc,
    int layer_idx,
    Q4NX& q4nx,
    buffer<u8>& proj_weights,
    buffer<bf16>& rms_weights)
{
    qwen2vl_layer_weight_def& wd = *desc.weight_desc[layer_idx];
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
        assert(wd.ffn_up.shape[1] % qwen2vl_desc::UP_GATE_OUTDIM_REORDER == 0);
        assert(wd.ffn_gate.shape[1] % qwen2vl_desc::UP_GATE_OUTDIM_REORDER == 0);
        const int slices = static_cast<int>(wd.ffn_up.shape[1]) / qwen2vl_desc::UP_GATE_OUTDIM_REORDER;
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

void vision_apply_rope_host(uint16_t* q, uint16_t* k,
                            const float* cos_emb, const float* sin_emb,
                            int seq_len, int hidden_size, int head_dim) {
    const int num_heads = hidden_size / head_dim;
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static) if (seq_len >= 16)
    for (int i = 0; i < seq_len; ++i) {
        const float* cp = cos_emb + static_cast<size_t>(i) * head_dim;
        const float* sp = sin_emb + static_cast<size_t>(i) * head_dim;
        uint16_t* qt = q + static_cast<size_t>(i) * hidden_size;
        uint16_t* kt = k + static_cast<size_t>(i) * hidden_size;
        for (int h = 0; h < num_heads; ++h) {
            flm::q4nx::rope_head(qt + static_cast<size_t>(h) * head_dim, cp, sp, head_dim);
            flm::q4nx::rope_head(kt + static_cast<size_t>(h) * head_dim, cp, sp, head_dim);
        }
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

void vision_segmented_mha_host(uint16_t* out,
                               const uint16_t* q,
                               const uint16_t* k,
                               const uint16_t* v,
                               const std::vector<int>& cu_seqlens,
                               int num_heads,
                               int head_dim) {
    const int hidden = num_heads * head_dim;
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
        std::vector<float> scores;
        std::vector<float> acc(static_cast<size_t>(head_dim));
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
            const int s0 = tasks[static_cast<size_t>(ti)].s0;
            const int s1 = tasks[static_cast<size_t>(ti)].s1;
            const int h = tasks[static_cast<size_t>(ti)].h;
            const int len = s1 - s0;
            if (static_cast<int>(scores.size()) < len) scores.resize(static_cast<size_t>(len));

            const uint16_t* k_base = k + static_cast<size_t>(s0) * hidden + static_cast<size_t>(h) * head_dim;
            const uint16_t* v_base = v + static_cast<size_t>(s0) * hidden + static_cast<size_t>(h) * head_dim;
            for (int qi = 0; qi < len; ++qi) {
                const uint16_t* qh = q + static_cast<size_t>(s0 + qi) * hidden + static_cast<size_t>(h) * head_dim;
                float mx = -3.4e38f;
                flm::q4nx::gqa_scores_strided_run(scores.data(), qh, k_base, static_cast<size_t>(hidden),
                                                  len, static_cast<uint32_t>(head_dim), scale, mx, true);
                flm::q4nx::gqa_softmax_inplace(scores.data(), len, mx);
                std::fill(acc.begin(), acc.end(), 0.0f);
                flm::q4nx::gqa_v_accum_strided_run(acc.data(), scores.data(), v_base, static_cast<size_t>(hidden),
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
    // Unpack block rows of 64 and run AVX-512 BF16 dot products when AIE2 GemmEngine is unavailable.
    const int n_blocks = N_pad / flm::qwen2vl_aie2::kVisBlockN;
    #pragma omp parallel num_threads(flm::q4nx::host_threads())
    {
        std::vector<uint16_t> tile(static_cast<size_t>(flm::qwen2vl_aie2::kVisBlockN) * K_pad);
        #pragma omp for schedule(static)
        for (int nb = 0; nb < n_blocks; ++nb) {
            const int n0 = nb * flm::qwen2vl_aie2::kVisBlockN;
            flm::qwen2vl_aie2::unpack_vision_blocked_bf16_tile(
                w_blocked, K_pad, tile.data(), K_pad, n0, 0, flm::qwen2vl_aie2::kVisBlockN, K_pad);
            for (int m = 0; m < M; ++m) {
                const uint16_t* xr = x + static_cast<size_t>(m) * K_pad;
                uint16_t* yr = y + static_cast<size_t>(m) * N_pad + n0;
                for (int r = 0; r < flm::qwen2vl_aie2::kVisBlockN; ++r) {
                    const uint16_t* wr = tile.data() + static_cast<size_t>(r) * K_pad;
                    yr[r] = flm::q4nx::f2bf(bf16_dot_bf16(xr, wr, K_pad));
                }
            }
        }
    }
}

void apply_bias_and_act_bf16(uint16_t* data, const uint16_t* bias, int M, int N_pad, int N_real, int act_kind) {
    // act_kind: 0 = none, 1 = erf GELU, 2 = SiLU
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static) if (static_cast<int64_t>(M) * N_pad > 8192)
    for (int m = 0; m < M; ++m) {
        uint16_t* row = data + static_cast<size_t>(m) * N_pad;
        int n = 0;
#if FLM_Q4NX_HAS_AVX512
        if (act_kind == 0) {
            if (bias) {
                for (; n + 16 <= N_real; n += 16) {
                    const __m512 v = _mm512_add_ps(
                        flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + n))),
                        flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + n))));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + n), flm::q4nx::f2bf_512(v));
                }
            } else {
                n = N_real;
            }
        } else if (act_kind == 2) {
            for (; n + 16 <= N_real; n += 16) {
                __m512 v = flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + n)));
                if (bias) {
                    v = _mm512_add_ps(v, flm::q4nx::bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + n))));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + n), flm::q4nx::f2bf_512(flm::q4nx::silu_ps_avx512(v)));
            }
        }
#endif
        for (; n < N_real; ++n) {
            float v = flm::q4nx::bf2f(row[n]) + (bias ? flm::q4nx::bf2f(bias[n]) : 0.0f);
            if (act_kind == 1) {
                v = 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));
            } else if (act_kind == 2) {
                v = flm::q4nx::siluf(v);
            }
            row[n] = flm::q4nx::f2bf(v);
        }
        if (N_real < N_pad) {
            std::memset(row + N_real, 0, static_cast<size_t>(N_pad - N_real) * sizeof(uint16_t));
        }
    }
}

}  // namespace

bool qwen2vl_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance)
{
    if (this->npu == nullptr || this->npu->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& s = *this->aie2;
    s.rms_eps = this->config.get<f32>("rms_norm_eps", 1e-6f);

    this->layer_app_manager = nullptr;
    s.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    s.runner->init(npu_instance, this->config.exec_path, "qwen2vl");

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
    this->current_context_length = 0;
    this->general_token_idx = 0;
    this->dirty_rows = 0;
    return true;
}

void qwen2vl_npu::Impl::_aie2_build_views()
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

        const int slices = I / qwen2vl_desc::UP_GATE_OUTDIM_REORDER;
        const size_t slice_bytes = wd.ffn_up.get_size() / static_cast<size_t>(slices);
        const int slice_rb = qwen2vl_desc::UP_GATE_OUTDIM_REORDER / QB_ROWS;
        lv.ffn_up = qmat{base + wd.ffn_up.offset, I, D, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_gate = qmat{base + wd.ffn_up.offset + slice_bytes, I, D, is_s, 2, slice_rb, slice_bytes * 2};
        lv.ffn_down = qmat{base + wd.ffn_down.offset, D, I, is_s, 2, 0, 0};
    }

    s.lm_head = qmat{lm_head_weights.data(), static_cast<int>(desc.vocab_size), D, false, 2, 0, 0};
    s.lm_head.is_signed = detect_q4_signed(s.lm_head, false);
}

void qwen2vl_npu::Impl::_aie2_load_vision_weights()
{
    auto& s = *this->aie2;
    const std::string vpath = this->config.get<std::string>("vision_model_weight", "");
    if (vpath.empty()) return;

    SafeTensors st(vpath);
    auto& v = s.vision;
    constexpr int H = static_cast<int>(QWEN2_VISION_HIDDEN_SIZE);              // 1280
    constexpr int I_real = static_cast<int>(QWEN2_VISION_MLP_INTERMEDIATE_SIZE); // 3420
    constexpr int I_pad = ((I_real + 255) / 256) * 256;                        // 3584
    constexpr int MH = static_cast<int>(QWEN2_MERGER_HIDDEN_SIZE);             // 5120
    constexpr int MO = static_cast<int>(QWEN2_VISION_OUT_HIDDEN_SIZE);         // 2048

    st.load_weights(v.patch_embed, "model.visual.patch_embed.proj.weight");
    st.load_weights(v.post_norm, "model.visual.merger.ln_q.weight");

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

    v.layers.resize(QWEN2_NUM_LAYERS);
    for (int li = 0; li < static_cast<int>(QWEN2_NUM_LAYERS); ++li) {
        const std::string p = "model.visual." + std::to_string(li) + ".";
        auto& L = v.layers[static_cast<size_t>(li)];
        st.load_weights(L.norm1, p + "rmsnorm1.weight");
        st.load_weights(L.norm2, p + "rmsnorm2.weight");
        load_lin(L.q, p + "attn.q_proj", H, H, H);
        load_lin(L.k, p + "attn.k_proj", H, H, H);
        load_lin(L.v, p + "attn.v_proj", H, H, H);
        load_lin(L.o, p + "attn.o_proj", H, H, H);
        load_lin(L.gate, p + "mlp.gate_proj", H, I_pad, I_real);
        load_lin(L.up, p + "mlp.up_proj", H, I_pad, I_real);
        load_lin(L.down, p + "mlp.down_proj", I_pad, H, H);
    }

    load_lin(v.merger_fc1, "model.visual.merger.mlp.0", MH, MH, MH);
    load_lin(v.merger_fc2, "model.visual.merger.mlp.2", MH, MO, MO);
    v.loaded = true;
}

void qwen2vl_npu::Impl::_aie2_load_weights(Q4NX& q4nx)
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
        load_qwen2vl_head_host_fallback(this->desc, q4nx, this->lm_head_weights, this->final_rms_weight);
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
                    qwen2vl_desc::UP_GATE_OUTDIM_REORDER);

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
            load_qwen2vl_layer_host_fallback(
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

std::vector<bf16> qwen2vl_npu::Impl::_aie2_encode_images(void* payload_ptr)
{
    auto& s = *this->aie2;
    auto& vw = s.vision;
    if (!vw.loaded || !payload_ptr) return {};

    auto* payload = static_cast<qwen2vl_image_payload_t*>(payload_ptr);
    if (payload->images.empty()) return {};

    std::vector<std::pair<int, int>> image_hw;
    int seq_len = 0;
    for (const auto& img : payload->images) {
        image_hw.emplace_back(img.grid_h, img.grid_w);
        seq_len += img.grid_h * img.grid_w;
    }
    if (seq_len <= 0) return {};

    constexpr int H = static_cast<int>(QWEN2_VISION_HIDDEN_SIZE);              // 1280
    constexpr int NH = static_cast<int>(QWEN2_VISION_NUM_HEADS);               // 16
    constexpr int HD = static_cast<int>(QWEN2_VISION_HEAD_DIM);                // 80
    constexpr int I_real = static_cast<int>(QWEN2_VISION_MLP_INTERMEDIATE_SIZE); // 3420
    constexpr int I_pad = ((I_real + 255) / 256) * 256;                        // 3584
    constexpr int MH = static_cast<int>(QWEN2_MERGER_HIDDEN_SIZE);             // 5120
    constexpr int MO = static_cast<int>(QWEN2_VISION_OUT_HIDDEN_SIZE);         // 2048
    constexpr int merge_sq = QWEN2_SPATIAL_MERGE_SIZE * QWEN2_SPATIAL_MERGE_SIZE; // 4
    const int merge_seq_len = seq_len / merge_sq;

    // 1. Patch embedding (Conv3D).
    std::vector<bf16> patch_embed = conv3d_patch_embed_avx512_max_performance(
        payload->_data__processed.data(),
        vw.patch_embed.data(),
        nullptr,
        seq_len,
        3,
        QWEN2_VISION_HIDDEN_SIZE,
        QWEN2_TEMPORAL_PATCH_SIZE,
        QWEN2_PATCH_SIZE);

    // 2. Window permutation, segment boundaries, and 2D RoPE tables.
    std::vector<int> window_index, cu_window_seqlens, cu_full_seqlens;
    std::vector<float> cos_emb, sin_emb;
    flm::qwen2vl_aie2::build_vision_window_and_rope(
        image_hw,
        QWEN2_SPATIAL_MERGE_SIZE,
        QWEN2_PATCH_SIZE,
        QWEN2_WINDOW_ATTENTION_PIXEL_SIZE,
        HD,
        window_index,
        cu_window_seqlens,
        cu_full_seqlens,
        cos_emb,
        sin_emb);

    std::vector<uint16_t> hidden(static_cast<size_t>(seq_len) * H);
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
    for (int i = 0; i < seq_len; ++i) {
        const int src_idx = window_index[static_cast<size_t>(i)];
        std::memcpy(hidden.data() + static_cast<size_t>(i) * H,
                    reinterpret_cast<const uint16_t*>(patch_embed.data()) + static_cast<size_t>(src_idx) * H,
                    static_cast<size_t>(H) * sizeof(uint16_t));
    }

    auto run_vis_lin = [&](uint16_t* dst, const uint16_t* src, const aie2_state::vision_linear& lin, int M, int act_kind) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(lin.weight.data());
        flm::aie2::GemmEngine* gemm = s.runner ? s.runner->gemm_engine() : nullptr;
        bool ran_npu = false;
        if (gemm && gemm->ready() && M >= 16) {
            const flm::aie2::TileBFillerStrided filler =
                [wb, K_pad = lin.K_pad](uint16_t* tile_dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    flm::qwen2vl_aie2::unpack_vision_blocked_bf16_tile(
                        wb, K_pad, tile_dst, dst_stride, n0, k0, n_valid, k_valid);
                };
            ran_npu = gemm->gemm_bf16_tiled(M, lin.K_pad, lin.N_pad, src, lin.K_pad, dst, lin.N_pad, filler);
        }
        if (!ran_npu) {
            vision_host_blocked_matmul(dst, src, wb, M, lin.K_pad, lin.N_pad);
        }
        apply_bias_and_act_bf16(dst, reinterpret_cast<const uint16_t*>(lin.bias.data()), M, lin.N_pad, lin.N_real, act_kind);
    };

    std::vector<uint16_t> norm_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> q_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> k_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> v_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> attn_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> o_buf(static_cast<size_t>(seq_len) * H);
    std::vector<uint16_t> gate_buf(static_cast<size_t>(seq_len) * I_pad);
    std::vector<uint16_t> up_buf(static_cast<size_t>(seq_len) * I_pad);

    // 3. 32 vision transformer blocks.
    for (int li = 0; li < static_cast<int>(QWEN2_NUM_LAYERS); ++li) {
        const auto& L = vw.layers[static_cast<size_t>(li)];
        const uint16_t* n1 = reinterpret_cast<const uint16_t*>(L.norm1.data());
        const uint16_t* n2 = reinterpret_cast<const uint16_t*>(L.norm2.data());

        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
        for (int i = 0; i < seq_len; ++i) {
            flm::q4nx::rms_norm_vec(norm_buf.data() + static_cast<size_t>(i) * H,
                                    hidden.data() + static_cast<size_t>(i) * H,
                                    n1, H, QWEN2_VISION_RMS_NORM_EPSILON);
        }

        run_vis_lin(q_buf.data(), norm_buf.data(), L.q, seq_len, 0);
        run_vis_lin(k_buf.data(), norm_buf.data(), L.k, seq_len, 0);
        run_vis_lin(v_buf.data(), norm_buf.data(), L.v, seq_len, 0);

        vision_apply_rope_host(q_buf.data(), k_buf.data(), cos_emb.data(), sin_emb.data(), seq_len, H, HD);

        const bool is_full = (li == 7 || li == 15 || li == 23 || li == 31);
        vision_segmented_mha_host(attn_buf.data(), q_buf.data(), k_buf.data(), v_buf.data(),
                                  is_full ? cu_full_seqlens : cu_window_seqlens, NH, HD);

        run_vis_lin(o_buf.data(), attn_buf.data(), L.o, seq_len, 0);
        flm::q4nx::residual_add(hidden.data(), o_buf.data(), static_cast<size_t>(seq_len) * H);

        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
        for (int i = 0; i < seq_len; ++i) {
            flm::q4nx::rms_norm_vec(norm_buf.data() + static_cast<size_t>(i) * H,
                                    hidden.data() + static_cast<size_t>(i) * H,
                                    n2, H, QWEN2_VISION_RMS_NORM_EPSILON);
        }

        run_vis_lin(gate_buf.data(), norm_buf.data(), L.gate, seq_len, /*silu=*/2);
        run_vis_lin(up_buf.data(), norm_buf.data(), L.up, seq_len, 0);
        const size_t mlp_elems = static_cast<size_t>(seq_len) * I_pad;
        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(mlp_elems); ++i) {
            gate_buf[static_cast<size_t>(i)] =
                flm::q4nx::f2bf(flm::q4nx::bf2f(gate_buf[static_cast<size_t>(i)]) *
                                flm::q4nx::bf2f(up_buf[static_cast<size_t>(i)]));
        }
        run_vis_lin(o_buf.data(), gate_buf.data(), L.down, seq_len, 0);
        flm::q4nx::residual_add(hidden.data(), o_buf.data(), static_cast<size_t>(seq_len) * H);
    }

    // 4. Post-norm + 2x2 spatial merger MLP (5120 -> 5120 GELU -> 2048).
    const uint16_t* pn = reinterpret_cast<const uint16_t*>(vw.post_norm.data());
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
    for (int i = 0; i < seq_len; ++i) {
        flm::q4nx::rms_norm_vec(norm_buf.data() + static_cast<size_t>(i) * H,
                                hidden.data() + static_cast<size_t>(i) * H,
                                pn, H, QWEN2_VISION_RMS_NORM_EPSILON);
    }

    std::vector<uint16_t> fc1_out(static_cast<size_t>(merge_seq_len) * MH);
    std::vector<uint16_t> fc2_out(static_cast<size_t>(merge_seq_len) * MO);
    run_vis_lin(fc1_out.data(), norm_buf.data(), vw.merger_fc1, merge_seq_len, /*gelu=*/1);
    run_vis_lin(fc2_out.data(), fc1_out.data(), vw.merger_fc2, merge_seq_len, 0);

    // 5. Reverse window permutation back to raster order.
    std::vector<int> reverse_indices(static_cast<size_t>(merge_seq_len));
    std::iota(reverse_indices.begin(), reverse_indices.end(), 0);
    std::sort(reverse_indices.begin(), reverse_indices.end(), [&](int a, int b) {
        return window_index[static_cast<size_t>(a) * merge_sq] < window_index[static_cast<size_t>(b) * merge_sq];
    });

    std::vector<bf16> out(static_cast<size_t>(merge_seq_len) * MO);
    for (int i = 0; i < merge_seq_len; ++i) {
        const int src_idx = reverse_indices[static_cast<size_t>(i)];
        std::memcpy(static_cast<void*>(out.data() + static_cast<size_t>(i) * MO),
                    fc2_out.data() + static_cast<size_t>(src_idx) * MO,
                    static_cast<size_t>(MO) * sizeof(bf16));
    }
    return out;
}

buffer<bf16> qwen2vl_npu::Impl::_aie2_run(const int* ids, int n, void* payload, bool want_logits)
{
    using namespace flm::q4nx;
    if (n <= 0) return buffer<bf16>();
    if (current_context_length < 0 ||
        static_cast<uint64_t>(current_context_length) + static_cast<uint64_t>(n) > MAX_L) {
        throw std::runtime_error("qwen2vl_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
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

    // Build 3-axis M-RoPE indices and optional vision embeddings.
    std::vector<int> input_idx(static_cast<size_t>(n) * 3);
    std::vector<bool> vision_mask(static_cast<size_t>(n), false);
    std::vector<bf16> image_embedding;
    int next_general_idx = this->general_token_idx;
    if (payload != nullptr) {
        std::vector<int> id_vec(ids, ids + n);
        input_idx = this->get_input_idx(vision_mask, id_vec, static_cast<qwen2vl_image_payload_t*>(payload));
        if (this->is_vlm) {
            image_embedding = this->_aie2_encode_images(payload);
        }
        next_general_idx = input_idx[static_cast<size_t>(n) * 3 - 1] + 1;
    } else {
        for (int t = 0; t < n; ++t) {
            const int g = this->general_token_idx + t;
            input_idx[static_cast<size_t>(t) * 3 + 0] = g;
            input_idx[static_cast<size_t>(t) * 3 + 1] = g;
            input_idx[static_cast<size_t>(t) * 3 + 2] = g;
        }
        next_general_idx = this->general_token_idx + n;
    }

    if (s.mapped_embedding.valid()) {
        s.mapped_embedding.prefetch_tokens(ids, static_cast<size_t>(n));
    }
    const bf16* vision_ptr = image_embedding.empty() ? nullptr : image_embedding.data();
    const bf16* vision_end = vision_ptr ? (vision_ptr + image_embedding.size()) : nullptr;
    for (int t = 0; t < n; ++t) {
        if (vision_mask[static_cast<size_t>(t)] && vision_ptr != nullptr) {
            if (vision_ptr + D > vision_end) {
                throw std::runtime_error("qwen2vl_npu(aie2): vision token pointer out of bounds");
            }
            std::memcpy(&sc.x_buf[static_cast<size_t>(t) * D], vision_ptr, static_cast<size_t>(D) * sizeof(uint16_t));
            vision_ptr += D;
        } else {
            if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= desc.vocab_size) {
                throw std::runtime_error("qwen2vl_npu: token id out of range");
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
        const uint16_t* q_bias = reinterpret_cast<const uint16_t*>(rms_base + wd.attn_q_bias.offset);
        const uint16_t* k_bias = reinterpret_cast<const uint16_t*>(rms_base + wd.attn_k_bias.offset);
        const uint16_t* v_bias = reinterpret_cast<const uint16_t*>(rms_base + wd.attn_v_bias.offset);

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

        add_bias_rows_bf16(sc.q.data(), DQ, q_bias, n, DQ);
        add_bias_rows_bf16(sc.k.data(), DK, k_bias, n, DK);
        add_bias_rows_bf16(sc.v.data(), DK, v_bias, n, DK);

        uint16_t* kv = u16p(kv_caches[li].data());
        uint16_t* k_cache = kv;
        uint16_t* v_cache = kv + this->V_offset;
        #pragma omp parallel if(n >= 4) num_threads(host_threads())
        {
            float cosv[256];
            float sinv[256];
            #pragma omp for schedule(static)
            for (int t = 0; t < n; t++) {
                const int pos = pos0 + t;
                flm::qwen2vl_aie2::fill_mrope_cos_sin(
                    cosv, sinv,
                    input_idx[static_cast<size_t>(t) * 3 + 0],
                    input_idx[static_cast<size_t>(t) * 3 + 1],
                    input_idx[static_cast<size_t>(t) * 3 + 2],
                    half_dh, desc.inv_freq);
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
                                   qwen2vl_desc::UP_GATE_OUTDIM_REORDER, sc.h_buf.data(), D, I, n);
        s.runner->linear_bo(sc.mix_buf.data(), D, lv.ffn_down, pbo, wd.ffn_down.offset, sc.gate_buf.data(), I, n, "down_proj");
        residual_add(sc.x_buf.data(), sc.mix_buf.data(), static_cast<size_t>(n) * D);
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

buffer<bf16> qwen2vl_npu::Impl::_aie2_forward(int ids)
{
    return this->_aie2_run(&ids, 1, nullptr, true);
}

buffer<bf16> qwen2vl_npu::Impl::_aie2_prefill(std::vector<int>& ids, void* payload)
{
    if (ids.empty()) return buffer<bf16>();
    return this->_aie2_run(ids.data(), static_cast<int>(ids.size()), payload, true);
}

buffer<bf16> qwen2vl_npu::Impl::_aie2_get_logits(buffer<bf16>& predict)
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    rms_norm_vec(u16p(this->x.data()), u16p(predict.data()), u16p(this->final_rms_weight.data()),
                 static_cast<int>(desc.D), s.rms_eps);
    s.runner->linear_bo(u16p(this->logits.data()), static_cast<int>(desc.vocab_size),
                        s.lm_head, s.lm_head_bo, 0, u16p(this->x.data()), static_cast<int>(desc.D), 1, "lm_head");
    return this->logits_valid;
}

buffer<bf16> qwen2vl_npu::Impl::_aie2_get_k_cache(int layer_idx, int idx)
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

buffer<bf16> qwen2vl_npu::Impl::_aie2_get_v_cache(int layer_idx, int idx)
{
    buffer<bf16> v_cache(desc.DV);
    if (layer_idx < 0 || static_cast<uint32_t>(layer_idx) >= desc.num_hidden_layers ||
        idx < 0 || static_cast<uint32_t>(idx) >= this->MAX_L) {
        v_cache.memset((bf16)0);
        return v_cache;
    }
    std::memcpy(v_cache.data(), this->kv_caches[layer_idx].data() + this->V_offset + static_cast<size_t>(idx) * desc.DV,
                desc.DV * sizeof(bf16));
    return v_cache;
}

void qwen2vl_npu::Impl::_aie2_clear_context()
{
    flm::q4nx::host_kv_zero(this->kv_caches, this->kv_layout(), 0, this->dirty_rows);
    this->dirty_rows = 0;
    this->current_context_length = 0;
    this->general_token_idx = 0;
}

int qwen2vl_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from)
{
    return flm::q4nx::host_kv_read(state, this->kv_caches, this->kv_layout(),
                                   this->current_context_length, kv_from, this->general_token_idx);
}

int qwen2vl_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state)
{
    return flm::q4nx::host_kv_write(state, this->kv_caches, this->kv_layout(), this->MAX_L);
}

int qwen2vl_npu::Impl::_aie2_write_state(const hybrid_engine_state& state)
{
    const int length = flm::q4nx::host_kv_write(state, this->kv_caches, this->kv_layout(), this->MAX_L);
    if (length < 0) return -1;
    flm::q4nx::host_kv_zero(this->kv_caches, this->kv_layout(), static_cast<size_t>(length), this->dirty_rows);
    this->dirty_rows = static_cast<size_t>(length);
    this->current_context_length = length;
    this->general_token_idx = state.general_token_idx;
    return length;
}

void qwen2vl_npu::Impl::_aie2_update_max_length(uint32_t MAX_L)
{
    if (MAX_L <= this->MAX_L) return;
    const size_t old_v_off = this->V_offset;
    this->MAX_L = MAX_L;
    this->V_offset = static_cast<size_t>(MAX_L) * desc.DK;
    const size_t new_elems = desc.get_kv_cache_size(MAX_L);
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        buffer<bf16> next(new_elems);
        next.memset((bf16)0.0f);
        const size_t copy_k = std::min(old_v_off, this->kv_caches[i].size());
        const size_t copy_v = (this->kv_caches[i].size() > old_v_off)
            ? std::min(this->kv_caches[i].size() - old_v_off, static_cast<size_t>(MAX_L) * desc.DV)
            : 0;
        if (copy_k > 0) std::memcpy(next.data(), this->kv_caches[i].data(), copy_k * sizeof(bf16));
        if (copy_v > 0) std::memcpy(next.data() + this->V_offset, this->kv_caches[i].data() + old_v_off, copy_v * sizeof(bf16));
        this->kv_caches[i] = std::move(next);
    }
}

void qwen2vl_npu::Impl::_aie2_flush_profile()
{
    if (this->aie2 && this->aie2->runner) {
        this->aie2->runner->flush_profile();
    }
}

void qwen2vl_npu::Impl::_aie2_register(const void* engine)
{
    if (!this->aie2) return;
    std::lock_guard<std::mutex> lock(g_qwen2vl_live_mtx);
    g_qwen2vl_live_flushers[engine] = [impl = this]() {
        if (impl) impl->_aie2_flush_profile();
    };
}

void qwen2vl_npu::Impl::_aie2_unregister(const void* engine)
{
    std::lock_guard<std::mutex> lock(g_qwen2vl_live_mtx);
    g_qwen2vl_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void qwen2vl_npu_flush_profile(void* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_qwen2vl_live_mtx);
    auto it = g_qwen2vl_live_flushers.find(engine);
    if (it != g_qwen2vl_live_flushers.end() && it->second) {
        it->second();
    }
}
