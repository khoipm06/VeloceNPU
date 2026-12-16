// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for gemma_npu (Gemma 3 4B / MedGemma / TranslateGemma VLM).

#include "gemma_npu_aie2.hpp"
#include "gemma_image_param.hpp"
#include "gemma_image_util.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

std::mutex g_gemma_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_gemma_live_flushers;

/// Interleave raw Q4NX 32x256 blocks into vblocks=2 order (`reorder_cpy(..., 2)`), zero-padding
/// trailing columns/rows when `dst_rows > src_rows` or `dst_cols > src_cols`.
bool copy_q4nx_vblocks2(uint8_t* dst,
                        const uint8_t* src,
                        int src_rows,
                        int src_cols,
                        int dst_rows,
                        int dst_cols) {
    using namespace flm::q4nx;
    if (!dst || !src || src_rows <= 0 || src_cols <= 0 ||
        (src_rows % QB_ROWS) != 0 || (src_cols % QB_COLS) != 0 ||
        (dst_rows % (2 * QB_ROWS)) != 0 || (dst_cols % QB_COLS) != 0 ||
        dst_rows < src_rows || dst_cols < src_cols) {
        return false;
    }
    const int src_rbs = src_rows / QB_ROWS;
    const int dst_rbs = dst_rows / QB_ROWS;
    const int src_cbs = src_cols / QB_COLS;
    const int dst_cbs = dst_cols / QB_COLS;

    uint8_t* out = dst;
    for (int rb = 0; rb < dst_rbs; rb += 2) {
        for (int cb = 0; cb < dst_cbs; ++cb) {
            for (int v = 0; v < 2; ++v) {
                const int r = rb + v;
                if (r < src_rbs && cb < src_cbs) {
                    const uint8_t* blk = src + (static_cast<size_t>(r) * src_cbs + cb) * QB_BYTES;
                    std::memcpy(out, blk, QB_BYTES);
                } else {
                    std::memset(out, 0, QB_BYTES);
                }
                out += QB_BYTES;
            }
        }
    }
    return true;
}

/// Interleave up_proj and gate_proj in `slice_rows`-row bands (each band in vblocks=2 order).
bool copy_q4nx_up_gate_vblocks2(uint8_t* dst,
                                const uint8_t* src_up,
                                const uint8_t* src_gate,
                                int inter_rows,
                                int src_cols,
                                int dst_cols,
                                int slice_rows) {
    using namespace flm::q4nx;
    if (!dst || !src_up || !src_gate || slice_rows <= 0 ||
        (slice_rows % (2 * QB_ROWS)) != 0 || (inter_rows % slice_rows) != 0) {
        return false;
    }
    const int slices = inter_rows / slice_rows;
    const size_t src_slice_bytes = static_cast<size_t>(slice_rows / QB_ROWS) *
                                   static_cast<size_t>(src_cols / QB_COLS) * QB_BYTES;
    const size_t dst_slice_bytes = static_cast<size_t>(slice_rows / QB_ROWS) *
                                   static_cast<size_t>(dst_cols / QB_COLS) * QB_BYTES;
    for (int s = 0; s < slices; ++s) {
        uint8_t* up_dst = dst + static_cast<size_t>(2 * s) * dst_slice_bytes;
        uint8_t* gate_dst = up_dst + dst_slice_bytes;
        if (!copy_q4nx_vblocks2(up_dst, src_up + static_cast<size_t>(s) * src_slice_bytes,
                                slice_rows, src_cols, slice_rows, dst_cols) ||
            !copy_q4nx_vblocks2(gate_dst, src_gate + static_cast<size_t>(s) * src_slice_bytes,
                                slice_rows, src_cols, slice_rows, dst_cols)) {
            return false;
        }
    }
    return true;
}

/// Run one SigLIP BF16 linear projection (with optional bias and GeLU-tanh) on the shared
/// 16-core AIE2 GemmEngine, falling back to dense AVX-512 host matmul when NPU prefill is off.
void vision_linear(flm::q4nx::Aie2LinearRunner* runner,
                   uint16_t* dst,
                   const uint16_t* src,
                   int M,
                   int K,
                   int N,
                   int valid_cols,
                   const uint16_t* w_blocked,
                   const uint16_t* bias,
                   bool apply_gelu) {
    using namespace flm::q4nx;
    bool ran_npu = false;
    auto* engine = runner ? runner->gemm_engine() : nullptr;
    if (engine && engine->ready() && engine->supports_dims(M, K, N)) {
        const flm::aie2::TileBFillerStrided filler =
            [w_blocked, K](uint16_t* tile_dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                flm::gemma_aie2::unpack_vision_blocked_bf16_tile(
                    w_blocked, K, tile_dst, dst_stride, n0, k0, n_valid, k_valid);
            };
        ran_npu = engine->gemm_bf16_tiled(M, K, N, src, K, dst, N, filler);
    }
    if (!ran_npu) {
        std::vector<uint16_t> w_dense(static_cast<size_t>(N) * K);
        flm::gemma_aie2::unpack_vision_blocked_bf16_tile(w_blocked, K, w_dense.data(), K, 0, 0, N, K);
        dense_bf16_matmul(dst, N, w_dense.data(), K, src, K, M, K, N);
    }
    if (bias) {
        add_bias_rows_bf16(dst, N, bias, M, N);
    }
    if (apply_gelu) {
        const size_t total = static_cast<size_t>(M) * N;
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(total); ++i) {
            dst[i] = f2bf(gelu_tanh_f32(bf2f(dst[i])));
        }
    }
    if (valid_cols < N) {
        const size_t tail = static_cast<size_t>(N - valid_cols) * sizeof(uint16_t);
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int m = 0; m < M; ++m) {
            std::memset(dst + static_cast<size_t>(m) * N + valid_cols, 0, tail);
        }
    }
}

/// Bidirectional multi-head attention for SigLIP vision encoder (16 heads x 72 head_dim, S=4096).
void siglip_mha_host(uint16_t* out,
                     const uint16_t* q,
                     const uint16_t* k,
                     const uint16_t* v,
                     int num_images,
                     int seq_len,
                     int stride,
                     int num_heads,
                     int head_dim) {
    using namespace flm::q4nx;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int valid_hidden = num_heads * head_dim;
    const int total_tasks = num_images * num_heads * seq_len;

    #pragma omp parallel num_threads(host_threads())
    {
        std::vector<float> qf(static_cast<size_t>(head_dim));
        std::vector<float> acc(static_cast<size_t>(head_dim));
        std::vector<float> scores(static_cast<size_t>(seq_len));

        #pragma omp for schedule(static)
        for (int task = 0; task < total_tasks; ++task) {
            const int img = task / (num_heads * seq_len);
            const int rem = task % (num_heads * seq_len);
            const int h = rem / seq_len;
            const int qi = rem % seq_len;

            const size_t img_base = static_cast<size_t>(img) * seq_len * stride;
            const int h_off = h * head_dim;
            const uint16_t* q_row = q + img_base + static_cast<size_t>(qi) * stride + h_off;
            for (int d = 0; d < head_dim; ++d) {
                qf[d] = bf2f(q_row[d]);
            }

            float max_s = -1e30f;
            const uint16_t* k_base = k + img_base + h_off;
            for (int ki = 0; ki < seq_len; ++ki) {
                const float s = bf16_dot_f32(qf.data(), k_base + static_cast<size_t>(ki) * stride, head_dim) * scale;
                scores[ki] = s;
                if (s > max_s) max_s = s;
            }

            float sum = 0.0f;
            for (int ki = 0; ki < seq_len; ++ki) {
                const float e = std::exp(scores[ki] - max_s);
                scores[ki] = e;
                sum += e;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

            std::fill(acc.begin(), acc.end(), 0.0f);
            const uint16_t* v_base = v + img_base + h_off;
            for (int ki = 0; ki < seq_len; ++ki) {
                bf16_axpy_f32(acc.data(), scores[ki] * inv_sum, v_base + static_cast<size_t>(ki) * stride, head_dim);
            }

            uint16_t* o_row = out + img_base + static_cast<size_t>(qi) * stride + h_off;
            for (int d = 0; d < head_dim; ++d) {
                o_row[d] = f2bf(acc[d]);
            }
        }
    }

    if (valid_hidden < stride) {
        const int total_rows = num_images * seq_len;
        const size_t tail = static_cast<size_t>(stride - valid_hidden) * sizeof(uint16_t);
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int r = 0; r < total_rows; ++r) {
            std::memset(out + static_cast<size_t>(r) * stride + valid_hidden, 0, tail);
        }
    }
}

}  // namespace

bool gemma_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance)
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
    this->use_bfp = false;
    this->bfp_has_m32 = false;

    s.padded_d = ((D + 255u) / 256u) * 256u;
    s.padded_d_rows = ((D + 63u) / 64u) * 64u;
    s.vocab_size = config.get("vocab_size");
    s.vocab_padded = ((s.vocab_size + 63u) / 64u) * 64u;
    s.rms_eps = config.get<f32>("rms_norm_eps", 1e-6f);
    s.attn_scale = 1.0f / std::sqrt(config.get<f32>("query_pre_attn_scalar", static_cast<f32>(DH)));
    if ((INTERMEDIATE_SIZE % 512u) == 0) {
        s.up_gate_slice = 512;
    } else if ((INTERMEDIATE_SIZE % 256u) == 0) {
        s.up_gate_slice = 256;
    } else {
        s.up_gate_slice = 64;
    }

    const int max_k = std::max<int>({static_cast<int>(s.padded_d), static_cast<int>(DQ), static_cast<int>(INTERMEDIATE_SIZE), 4352});
    const int max_n = std::max<int>({static_cast<int>(s.padded_d_rows), static_cast<int>(DQ), static_cast<int>(INTERMEDIATE_SIZE), 4352});
    s.runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    s.runner->init(npu_instance, this->config.exec_path, "gemma", 96, max_k, max_n);

    if (this->is_vlm) {
        s.vision = std::make_unique<aie2_state::vision_state>();
        s.vision->hidden_padded = round_up_to_multiple(IMAGE_HIDDEN_SIZE, 256);
        s.vision->inter_padded = round_up_to_multiple(IMAGE_INTERMEDIATE_SIZE, 256);
        s.vision->seq_per_image = static_cast<int>(CONV2D_IMAGE_OUT_HEIGHT * CONV2D_IMAGE_OUT_WIDTH);
    }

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
    ring_zero_pending.assign(num_hidden_layers, 0);
    s.proj_bos.resize(num_hidden_layers);
    for (uint32_t i = 0; i < num_hidden_layers; ++i) {
        attn_mask[i] = !is_sliding_window(static_cast<int>(i));
    }

    const size_t kv_cache_size = static_cast<size_t>(this->MAX_L) * DK * 2;
    const size_t kv_cache_size_sliding = static_cast<size_t>(SLIDING_WINDOW) * DK * 2;
    for (uint32_t i = 0; i < num_hidden_layers; ++i) {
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
    this->logits = buffer<bf16>(s.logits_buf.data(), s.vocab_padded);
    this->logits_valid = buffer<bf16>(s.logits_buf.data(), s.vocab_size);

    const size_t lm_bytes = q4_bytes(s.vocab_padded, s.padded_d);
    if (s.runner->decode_ready()) {
        s.lm_head_bo = s.runner->alloc_weight_bo(lm_bytes);
    }
    if (s.lm_head_bo.valid()) {
        s.lm_head_weights_aie2 = buffer<u8>(s.lm_head_bo.ptr, lm_bytes);
    } else {
        s.lm_head_weights_aie2 = buffer<u8>(lm_bytes);
        flm::q4nx::advise_hugepage(s.lm_head_weights_aie2.data(), lm_bytes);
    }

    this->K01_offset = 0;
    this->K23_offset = 0;
    this->V01_offset = static_cast<size_t>(this->MAX_L) * DK;
    this->V23_offset = 0;
    this->sliding_K01_offset = 0;
    this->sliding_K23_offset = 0;
    this->sliding_V01_offset = static_cast<size_t>(SLIDING_WINDOW) * DK;
    this->sliding_V23_offset = 0;
    this->kv_never_cleared = false;
    this->set_context_length(0);
    return true;
}

void gemma_npu::Impl::_aie2_build_views()
{
    using namespace flm::q4nx;
    auto& s = *this->aie2;
    s.layers.resize(num_hidden_layers);

    const int pd = static_cast<int>(s.padded_d);
    const int pdr = static_cast<int>(s.padded_d_rows);
    const int dq = static_cast<int>(DQ);
    const int dk = static_cast<int>(DK);
    const int dv = static_cast<int>(DV);
    const int I = static_cast<int>(INTERMEDIATE_SIZE);
    const int vp = static_cast<int>(s.vocab_padded);
    const auto& off = s.offsets;
    const int slice_rb = s.up_gate_slice / QB_ROWS;
    const size_t slice_bytes = static_cast<size_t>(slice_rb) * static_cast<size_t>(pd / QB_COLS) * QB_BYTES;

    for (uint32_t i = 0; i < num_hidden_layers; ++i) {
        const uint8_t* base = proj_weights[i].data();
        auto& lv = s.layers[i];
        lv.q_proj = qmat{base + off.q_off, dq, pd, false, 2, 0, 0};
        lv.q_proj.is_signed = detect_q4_signed(lv.q_proj, false);
        const bool is_s = lv.q_proj.is_signed;

        lv.k_proj = qmat{base + off.k_off, dk, pd, is_s, 2, 0, 0};
        lv.v_proj = qmat{base + off.v_off, dv, pd, is_s, 2, 0, 0};
        lv.o_proj = qmat{base + off.o_off, pdr, dq, is_s, 2, 0, 0};
        lv.ffn_up = qmat{base + off.upgate_off, I, pd, is_s, 2, slice_rb, 2 * slice_bytes};
        lv.ffn_gate = qmat{base + off.upgate_off + slice_bytes, I, pd, is_s, 2, slice_rb, 2 * slice_bytes};
        lv.ffn_down = qmat{base + off.down_off, pdr, I, is_s, 2, 0, 0};
    }

    s.lm_head = qmat{s.lm_head_weights_aie2.data(), vp, pd, false, 2, 0, 0};
    s.lm_head.is_signed = detect_q4_signed(s.lm_head, false);
}

void gemma_npu::Impl::_aie2_load_vision_weights()
{
    auto& s = *this->aie2;
    if (!this->is_vlm || !s.vision) return;
    auto& v = *s.vision;
    const std::string vpath = config.get<std::string>("vision_model_weight", "");
    if (vpath.empty()) {
        throw std::runtime_error("gemma_npu: vision_model_weight path is empty for VLM");
    }
    SafeTensors st(vpath);

    st.load_weights(v.conv2d_w, "vision_tower.vision_model.embeddings.patch_embedding.weight");
    st.load_weights(v.conv2d_b, "vision_tower.vision_model.embeddings.patch_embedding.bias");
    st.load_weights(v.pos_emb, "vision_tower.vision_model.embeddings.position_embedding.weight");

    v.ln1_w.resize(VISION_LAYER);
    v.ln1_b.resize(VISION_LAYER);
    v.ln2_w.resize(VISION_LAYER);
    v.ln2_b.resize(VISION_LAYER);
    v.q_w.resize(VISION_LAYER);
    v.q_b.resize(VISION_LAYER);
    v.k_w.resize(VISION_LAYER);
    v.k_b.resize(VISION_LAYER);
    v.v_w.resize(VISION_LAYER);
    v.v_b.resize(VISION_LAYER);
    v.o_w.resize(VISION_LAYER);
    v.o_b.resize(VISION_LAYER);
    v.fc1_w.resize(VISION_LAYER);
    v.fc1_b.resize(VISION_LAYER);
    v.fc2_w.resize(VISION_LAYER);
    v.fc2_b.resize(VISION_LAYER);

    const size_t hp = static_cast<size_t>(v.hidden_padded);
    const size_t ip = static_cast<size_t>(v.inter_padded);

    auto pad_bias = [](buffer<bf16>& dst, const buffer<bf16>& src, size_t n_pad) {
        dst = buffer<bf16>(n_pad);
        dst.memset((bf16)0);
        const size_t n_copy = std::min(src.size(), n_pad);
        if (n_copy > 0) {
            std::memcpy(dst.data(), src.data(), n_copy * sizeof(bf16));
        }
    };

    for (uint32_t i = 0; i < VISION_LAYER; ++i) {
        const std::string pfx = "vision_tower.vision_model.encoder.layers." + std::to_string(i) + ".";
        st.load_weights(v.ln1_w[i], pfx + "layer_norm1.weight");
        st.load_weights(v.ln1_b[i], pfx + "layer_norm1.bias");
        st.load_weights(v.ln2_w[i], pfx + "layer_norm2.weight");
        st.load_weights(v.ln2_b[i], pfx + "layer_norm2.bias");

        st.load_weights(v.q_w[i], pfx + "self_attn.q_proj.weight");
        st.load_weights(v.k_w[i], pfx + "self_attn.k_proj.weight");
        st.load_weights(v.v_w[i], pfx + "self_attn.v_proj.weight");
        st.load_weights(v.o_w[i], pfx + "self_attn.out_proj.weight");
        if (v.q_w[i].size() != hp * hp || v.k_w[i].size() != hp * hp ||
            v.v_w[i].size() != hp * hp || v.o_w[i].size() != hp * hp) {
            throw std::runtime_error("gemma_npu: vision attention weight size mismatch at layer " + std::to_string(i));
        }

        buffer<bf16> tb;
        st.load_weights(tb, pfx + "self_attn.q_proj.bias"); pad_bias(v.q_b[i], tb, hp);
        st.load_weights(tb, pfx + "self_attn.k_proj.bias"); pad_bias(v.k_b[i], tb, hp);
        st.load_weights(tb, pfx + "self_attn.v_proj.bias"); pad_bias(v.v_b[i], tb, hp);
        st.load_weights(tb, pfx + "self_attn.out_proj.bias"); pad_bias(v.o_b[i], tb, hp);

        st.load_weights(v.fc1_w[i], pfx + "mlp.fc1.weight");
        st.load_weights(v.fc2_w[i], pfx + "mlp.fc2.weight");
        if (v.fc1_w[i].size() != hp * ip || v.fc2_w[i].size() != ip * hp) {
            throw std::runtime_error("gemma_npu: vision MLP weight size mismatch at layer " + std::to_string(i));
        }
        st.load_weights(tb, pfx + "mlp.fc1.bias"); pad_bias(v.fc1_b[i], tb, ip);
        st.load_weights(tb, pfx + "mlp.fc2.bias"); pad_bias(v.fc2_b[i], tb, hp);
    }

    st.load_weights(v.post_ln_w, "vision_tower.vision_model.post_layernorm.weight");
    st.load_weights(v.post_ln_b, "vision_tower.vision_model.post_layernorm.bias");
    st.load_weights(v.mm_rms_w, "multi_modal_projector.mm_soft_emb_norm.weight");
    st.load_weights(v.mm_proj_w, "multi_modal_projector.mm_input_projection_weight");
    if (v.mm_proj_w.size() != static_cast<size_t>(MULTI_MODAL_HIDDEN_SIZE) * hp) {
        throw std::runtime_error("gemma_npu: multi_modal_projector.mm_input_projection_weight size mismatch");
    }
    v.loaded = true;
}

buffer<bf16> gemma_npu::Impl::_aie2_encode_images(const buffer<bf16>& pixel_values)
{
    auto& s = *this->aie2;
    if (!s.vision || !s.vision->loaded) {
        throw std::runtime_error("gemma_npu: AIE2 vision weights not loaded");
    }
    auto& v = *s.vision;
    const size_t pixels_per_img = static_cast<size_t>(CONV2D_CIN) * CONV2D_IMAGE_IN_HEIGHT * CONV2D_IMAGE_IN_WIDTH;
    if (pixel_values.size() == 0 || (pixel_values.size() % pixels_per_img) != 0) {
        throw std::runtime_error("gemma_npu: invalid pixel_values size for SigLIP vision encoder");
    }
    const int num_images = static_cast<int>(pixel_values.size() / pixels_per_img);
    const int S = v.seq_per_image;
    const int M_tot = num_images * S;
    const int H = static_cast<int>(IMAGE_HIDDEN_SIZE);
    const int Hp = v.hidden_padded;
    const int I = static_cast<int>(IMAGE_INTERMEDIATE_SIZE);
    const int Ip = v.inter_padded;

    buffer<biovault::bfloat16_t> conv_out(static_cast<size_t>(M_tot) * H);
    const auto* img_ptr = reinterpret_cast<const biovault::bfloat16_t*>(pixel_values.data());
    for (int i = 0; i < num_images; ++i) {
        conv2d_avx512_bf16_ptr_bias_hwc_out(
            img_ptr + static_cast<size_t>(i) * pixels_per_img,
            v.conv2d_w.data(), v.conv2d_b.data(),
            conv_out.data() + static_cast<size_t>(i) * S * H,
            CONV2D_CIN, CONV2D_IMAGE_IN_HEIGHT, CONV2D_IMAGE_IN_WIDTH,
            CONV2D_COUT, CONV2D_KERNEL_SIZE, CONV2D_STRIDE);
    }

    buffer<biovault::bfloat16_t> hidden(static_cast<size_t>(M_tot) * Hp);
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
    for (int r = 0; r < M_tot; ++r) {
        auto* dst = hidden.data() + static_cast<size_t>(r) * Hp;
        std::memcpy(dst, conv_out.data() + static_cast<size_t>(r) * H, static_cast<size_t>(H) * sizeof(bf16));
        if (Hp > H) {
            std::memset(dst + H, 0, static_cast<size_t>(Hp - H) * sizeof(bf16));
        }
    }
    add_embedding(hidden.data(), v.pos_emb.data(), num_images, S, H, Hp);

    std::vector<uint16_t> norm_buf(static_cast<size_t>(M_tot) * Hp);
    std::vector<uint16_t> q_buf(static_cast<size_t>(M_tot) * Hp);
    std::vector<uint16_t> k_buf(static_cast<size_t>(M_tot) * Hp);
    std::vector<uint16_t> v_buf(static_cast<size_t>(M_tot) * Hp);
    std::vector<uint16_t> attn_buf(static_cast<size_t>(M_tot) * Hp);
    std::vector<uint16_t> proj_buf(static_cast<size_t>(M_tot) * Hp);
    std::vector<uint16_t> fc1_buf(static_cast<size_t>(M_tot) * Ip);

    using flm::q4nx::u16p;
    for (uint32_t li = 0; li < VISION_LAYER; ++li) {
        layernorm_avx512_bf16_single_core(
            hidden.data(), reinterpret_cast<biovault::bfloat16_t*>(norm_buf.data()),
            v.ln1_w[li].data(), v.ln1_b[li].data(),
            num_images, S, S, H, Hp, VISION_LAYER_NORM_EPS);

        vision_linear(s.runner.get(), q_buf.data(), norm_buf.data(), M_tot, Hp, Hp, H,
                      u16p(v.q_w[li].data()), u16p(v.q_b[li].data()), false);
        vision_linear(s.runner.get(), k_buf.data(), norm_buf.data(), M_tot, Hp, Hp, H,
                      u16p(v.k_w[li].data()), u16p(v.k_b[li].data()), false);
        vision_linear(s.runner.get(), v_buf.data(), norm_buf.data(), M_tot, Hp, Hp, H,
                      u16p(v.v_w[li].data()), u16p(v.v_b[li].data()), false);

        siglip_mha_host(attn_buf.data(), q_buf.data(), k_buf.data(), v_buf.data(),
                        num_images, S, Hp, static_cast<int>(IMAGE_NUM_HEADS), static_cast<int>(IMAGE_DH));

        vision_linear(s.runner.get(), proj_buf.data(), attn_buf.data(), M_tot, Hp, Hp, H,
                      u16p(v.o_w[li].data()), u16p(v.o_b[li].data()), false);
        flm::q4nx::residual_add(u16p(hidden.data()), proj_buf.data(), static_cast<size_t>(M_tot) * Hp);

        layernorm_avx512_bf16_single_core(
            hidden.data(), reinterpret_cast<biovault::bfloat16_t*>(norm_buf.data()),
            v.ln2_w[li].data(), v.ln2_b[li].data(),
            num_images, S, S, H, Hp, VISION_LAYER_NORM_EPS);

        vision_linear(s.runner.get(), fc1_buf.data(), norm_buf.data(), M_tot, Hp, Ip, I,
                      u16p(v.fc1_w[li].data()), u16p(v.fc1_b[li].data()), true);
        vision_linear(s.runner.get(), proj_buf.data(), fc1_buf.data(), M_tot, Ip, Hp, H,
                      u16p(v.fc2_w[li].data()), u16p(v.fc2_b[li].data()), false);
        flm::q4nx::residual_add(u16p(hidden.data()), proj_buf.data(), static_cast<size_t>(M_tot) * Hp);
    }

    layernorm_avx512_bf16_single_core(
        hidden.data(), hidden.data(),
        v.post_ln_w.data(), v.post_ln_b.data(),
        num_images, S, S, H, Hp, VISION_LAYER_NORM_EPS);

    const int pooled_seq = average_pooling_avx512(
        hidden.data(), num_images, S, S, H, Hp,
        AVERAGE_POOLING_KERNEL_SIZE, AVERAGE_POOLING_STRIDE, AVERAGE_POOLING_PADDING);
    if (pooled_seq != static_cast<int>(IMAGE_SEQ_LEN_AVERAGE_POOLING)) {
        throw std::runtime_error("gemma_npu: unexpected SigLIP pooled token count");
    }

    const int mm_rows = num_images * pooled_seq;
    buffer<biovault::bfloat16_t> mm_in(static_cast<size_t>(mm_rows) * Hp);
    rmsnorm_avx512_bf16_single_core(
        mm_in.data(), hidden.data(), v.mm_rms_w.data(),
        num_images, pooled_seq, pooled_seq, H, Hp, VISION_RMS_NORM_EPS);

    buffer<bf16> mm_out(static_cast<size_t>(mm_rows) * MULTI_MODAL_HIDDEN_SIZE);
    vision_linear(s.runner.get(), u16p(mm_out.data()), u16p(mm_in.data()),
                  mm_rows, Hp, static_cast<int>(MULTI_MODAL_HIDDEN_SIZE),
                  static_cast<int>(MULTI_MODAL_HIDDEN_SIZE),
                  u16p(v.mm_proj_w.data()), nullptr, false);
    return mm_out;
}

void gemma_npu::Impl::_aie2_load_weights(Q4NX& q4nx)
{
    auto& s = *this->aie2;
    if (this->is_vlm) {
        this->_aie2_load_vision_weights();
    }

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
    const int vp = static_cast<int>(s.vocab_padded);
    const int nthreads = flm::q4nx::host_threads();

    auto expected_q4_bytes = [](int r, int c) -> size_t {
        return static_cast<size_t>(r / flm::q4nx::QB_ROWS) *
               static_cast<size_t>(c / flm::q4nx::QB_COLS) *
               static_cast<size_t>(flm::q4nx::QB_BYTES);
    };

    auto load_lm_head_parallel = [&](const uint8_t* src, size_t src_bytes) -> bool {
        const int src_rows = static_cast<int>(s.vocab_size);
        if (src_bytes != expected_q4_bytes(src_rows, d)) return false;
        constexpr int CHUNK_ROWS = 2048;
        const int chunks = (vp + CHUNK_ROWS - 1) / CHUNK_ROWS;
        const size_t src_row32_bytes = static_cast<size_t>(d / flm::q4nx::QB_COLS) * flm::q4nx::QB_BYTES;
        const size_t dst_row32_bytes = static_cast<size_t>(pd / flm::q4nx::QB_COLS) * flm::q4nx::QB_BYTES;
        std::atomic<bool> ok{true};
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int c = 0; c < chunks; ++c) {
            const int r0 = c * CHUNK_ROWS;
            const int dst_r = std::min(CHUNK_ROWS, vp - r0);
            const int src_r = std::max(0, std::min(dst_r, src_rows - r0));
            uint8_t* dst_p = s.lm_head_weights_aie2.data() + static_cast<size_t>(r0 / flm::q4nx::QB_ROWS) * dst_row32_bytes;
            if (src_r == 0) {
                std::memset(dst_p, 0, static_cast<size_t>(dst_r / flm::q4nx::QB_ROWS) * dst_row32_bytes);
            } else {
                const uint8_t* src_p = src + static_cast<size_t>(r0 / flm::q4nx::QB_ROWS) * src_row32_bytes;
                if (!copy_q4nx_vblocks2(dst_p, src_p, src_r, d, dst_r, pd)) {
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
            s_lm && load_lm_head_parallel(s_lm->data, s_lm->byte_size)) {
            std::memcpy(this->final_rms_weight.data(), s_norm->data, s_norm->byte_size);
            head_loaded = true;
        }
    }
    if (!head_loaded) {
        q4nx.load_weights(this->final_rms_weight, "model.norm.weight");
        buffer<u8> w_lm;
        q4nx.load_weights(w_lm, "lm_head.weight");
        if (!load_lm_head_parallel(w_lm.data(), w_lm.size())) {
            throw std::runtime_error("gemma_npu: failed to load lm_head.weight for AIE2");
        }
    }
    if (s.lm_head_bo.valid()) {
        s.lm_head_bo.sync_to_device();
    }

    const auto& off = s.offsets;
    std::vector<uint8_t> layer_loaded(num_hidden_layers, 0);
    if (use_mmap) {
        #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
        for (int li = 0; li < static_cast<int>(num_hidden_layers); ++li) {
            const std::string pfx = "model.layers." + std::to_string(li) + ".";
            u8* base = this->proj_weights[li].data();
            auto load_q = [&](const std::string& name, size_t dst_off, int sr, int sc, int dr, int dc) -> bool {
                const auto* sv = reader.view(name);
                if (!sv || sv->byte_size != expected_q4_bytes(sr, sc)) return false;
                return copy_q4nx_vblocks2(base + dst_off, sv->data, sr, sc, dr, dc);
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
            const size_t want_ug = expected_q4_bytes(I, d);
            const bool ug_ok = s_up && s_gate && s_up->byte_size == want_ug && s_gate->byte_size == want_ug &&
                copy_q4nx_up_gate_vblocks2(base + off.upgate_off, s_up->data, s_gate->data,
                                           I, d, pd, s.up_gate_slice);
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

    for (uint32_t li = 0; li < num_hidden_layers; ++li) {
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
            if (!copy_q4nx_vblocks2(base + off.q_off, wq.data(), dq, d, dq, pd) ||
                !copy_q4nx_vblocks2(base + off.k_off, wk.data(), dk, d, dk, pd) ||
                !copy_q4nx_vblocks2(base + off.v_off, wv.data(), dv, d, dv, pd) ||
                !copy_q4nx_vblocks2(base + off.o_off, wo.data(), d, dq, pdr, dq) ||
                !copy_q4nx_up_gate_vblocks2(base + off.upgate_off, wup.data(), wgate.data(),
                                            I, d, pd, s.up_gate_slice) ||
                !copy_q4nx_vblocks2(base + off.down_off, wdown.data(), d, I, pdr, I)) {
                throw std::runtime_error("gemma_npu: failed to pack layer " + std::to_string(li) + " weights for AIE2");
            }
            buffer<bf16> w_pre, w_post, w_pre_mlp, w_post_mlp, w_qn, w_kn;
            q4nx.load_weights(w_pre, pfx + "input_layernorm.weight");
            q4nx.load_weights(w_post, pfx + "post_attention_layernorm.weight");
            q4nx.load_weights(w_pre_mlp, pfx + "pre_feedforward_layernorm.weight");
            q4nx.load_weights(w_post_mlp, pfx + "post_feedforward_layernorm.weight");
            q4nx.load_weights(w_qn, pfx + "self_attn.q_norm.weight");
            q4nx.load_weights(w_kn, pfx + "self_attn.k_norm.weight");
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

buffer<bf16> gemma_npu::Impl::_aie2_run(const int* ids,
                                        int n,
                                        bool want_logits,
                                        const bf16* image_embeds,
                                        size_t total_image_tokens,
                                        size_t& image_cursor)
{
    using namespace flm::q4nx;
    if (n <= 0) return buffer<bf16>();
    if (current_context_length < 0 ||
        static_cast<uint64_t>(current_context_length) + static_cast<uint64_t>(n) > MAX_L) {
        throw std::runtime_error("gemma_npu: context would exceed MAX_L (" + std::to_string(MAX_L) + ")");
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
    for (int t = 0; t < n; ++t) {
        if (this->is_vlm && ids[t] == img_soft_token_id) {
            if (!image_embeds || image_cursor >= total_image_tokens) {
                throw std::runtime_error("gemma_npu: image placeholder without matching encoded image token");
            }
            std::memcpy(&sc.x_buf[static_cast<size_t>(t) * d],
                        image_embeds + image_cursor * d,
                        static_cast<size_t>(d) * sizeof(uint16_t));
            ++image_cursor;
            continue;
        }
        if (ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= s.vocab_size) {
            throw std::runtime_error("gemma_npu: token id out of range");
        }
        if (s.mapped_embedding.valid()) {
            s.mapped_embedding.lookup(ids[t], &sc.x_buf[static_cast<size_t>(t) * d]);
        } else {
            buffer<bf16> row(reinterpret_cast<bf16*>(&sc.x_buf[static_cast<size_t>(t) * d]), static_cast<size_t>(d));
            this->embedding->forward(ids[t], row);
        }
    }

    const auto& off = s.offsets;
    for (uint32_t li = 0; li < num_hidden_layers; ++li) {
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
        for (int t = 0; t < n; ++t) {
            uint16_t* dst = &sc.h_pad[static_cast<size_t>(t) * pd];
            rms_norm_vec(dst, &sc.x_buf[static_cast<size_t>(t) * d], rms_pre_attn, d, eps);
            if (pd > d) {
                std::memset(dst + d, 0, static_cast<size_t>(pd - d) * sizeof(uint16_t));
            }
        }

        s.runner->linear_bo(sc.q.data(), dq, lv.q_proj, pbo, off.q_off, sc.h_pad.data(), pd, n, "q_proj");
        s.runner->linear_bo(sc.k.data(), dk, lv.k_proj, pbo, off.k_off, sc.h_pad.data(), pd, n, "k_proj");
        s.runner->linear_bo(sc.v.data(), dk, lv.v_proj, pbo, off.v_off, sc.h_pad.data(), pd, n, "v_proj");

        const f32* freq = sliding ? this->inv_freq_local : this->inv_freq;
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
            for (int t = 0; t < n; ++t) {
                const int pos = pos0 + t;
                for (int j = 0; j < half_dh; ++j) {
                    cosv[j] = std::cos(freq[j] * pos);
                    sinv[j] = std::sin(freq[j] * pos);
                }
                for (uint32_t hd = 0; hd < nh; ++hd) {
                    uint16_t* qh = &sc.q[static_cast<size_t>(t) * dq + static_cast<size_t>(hd) * dh];
                    rms_norm_vec(qh, qh, q_norm_w, dh, eps);
                    rope_head(qh, cosv, sinv, dh);
                }
                for (uint32_t kh = 0; kh < nkv; ++kh) {
                    uint16_t* kk = &sc.k[static_cast<size_t>(t) * dk + static_cast<size_t>(kh) * dh];
                    rms_norm_vec(kk, kk, k_norm_w, dh, eps);
                    rope_head(kk, cosv, sinv, dh);
                }
            }
        }

        uint16_t* kv = u16p(kv_caches[li].data());
        if (sliding) {
            uint16_t* rk = kv + sliding_K01_offset;
            uint16_t* rv = kv + sliding_V01_offset;
            if (n == 1) {
                const int slot = pos0 % SLIDING_WINDOW;
                std::memcpy(rk + static_cast<size_t>(slot) * dk, sc.k.data(), static_cast<size_t>(dk) * sizeof(uint16_t));
                std::memcpy(rv + static_cast<size_t>(slot) * dk, sc.v.data(), static_cast<size_t>(dk) * sizeof(uint16_t));
                gqa_attention_linear_host(sc.attn_o.data(), sc.q.data(), rk, rv, 1, pos0, nh, nkv, DH,
                                          s.attn_scale, SLIDING_WINDOW);
            } else {
                gqa_attention_sliding_prefill_host(sc.attn_o.data(), sc.q.data(), rk, rv,
                                                   sc.k.data(), sc.v.data(), n, pos0, nh, nkv, DH,
                                                   s.attn_scale, SLIDING_WINDOW);
                for (int t = 0; t < n; ++t) {
                    const int slot = (pos0 + t) % SLIDING_WINDOW;
                    std::memcpy(rk + static_cast<size_t>(slot) * dk, &sc.k[static_cast<size_t>(t) * dk], static_cast<size_t>(dk) * sizeof(uint16_t));
                    std::memcpy(rv + static_cast<size_t>(slot) * dk, &sc.v[static_cast<size_t>(t) * dk], static_cast<size_t>(dk) * sizeof(uint16_t));
                }
            }
        } else {
            uint16_t* gk = kv + K01_offset;
            uint16_t* gv = kv + V01_offset;
            std::memcpy(gk + static_cast<size_t>(pos0) * dk, sc.k.data(), static_cast<size_t>(n) * dk * sizeof(uint16_t));
            std::memcpy(gv + static_cast<size_t>(pos0) * dk, sc.v.data(), static_cast<size_t>(n) * dk * sizeof(uint16_t));
            gqa_attention_linear_host(sc.attn_o.data(), sc.q.data(), gk, gv, n, pos0, nh, nkv, DH,
                                      s.attn_scale, 0);
        }

        s.runner->linear_bo(sc.mix_buf.data(), pdr, lv.o_proj, pbo, off.o_off, sc.attn_o.data(), dq, n, "o_proj");
        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; ++t) {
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
                                  pbo, off.upgate_off, s.up_gate_slice, sc.h_pad.data(), pd, I, n);
        s.runner->linear_bo(sc.mix_buf.data(), pdr, lv.ffn_down, pbo, off.down_off, sc.gate_buf.data(), I, n, "ffn_down");
        #pragma omp parallel for if(n >= 16) num_threads(host_threads()) schedule(static)
        for (int t = 0; t < n; ++t) {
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
    return logits_valid;
}

buffer<bf16> gemma_npu::Impl::_aie2_prefill(std::vector<int>& ids, void* payload)
{
    if (ids.empty()) return logits_valid;
    auto& s = *this->aie2;
    s.runner->begin_prefill();

    buffer<bf16> image_embeddings;
    const bf16* img_ptr = nullptr;
    size_t total_img_tokens = 0;
    size_t img_cursor = 0;
    const auto* image_buffer = static_cast<const buffer<bf16>*>(payload);
    if (this->is_vlm && image_buffer != nullptr && image_buffer->size() > 0) {
        image_embeddings = this->_aie2_encode_images(*image_buffer);
        img_ptr = image_embeddings.data();
        total_img_tokens = image_embeddings.size() / D;
    }

    constexpr int CHUNK = 1024;
    const int total = static_cast<int>(ids.size());
    for (int begin = 0; begin < total; begin += CHUNK) {
        const int n = std::min(CHUNK, total - begin);
        const bool last = (begin + n == total);
        (void)_aie2_run(ids.data() + begin, n, last, img_ptr, total_img_tokens, img_cursor);
    }
    s.runner->end_prefill(total, "gemma");
    return logits_valid;
}

buffer<bf16> gemma_npu::Impl::_aie2_get_k_cache(int layer_idx, int idx)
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
        const size_t read_ptr = static_cast<size_t>(idx % SLIDING_WINDOW);
        std::memcpy(static_cast<void*>(k_cache.data()),
                    static_cast<const void*>(this->kv_caches[layer_idx].data() + read_ptr * DK),
                    DK * sizeof(bf16));
    } else {
        std::memcpy(static_cast<void*>(k_cache.data()),
                    static_cast<const void*>(this->kv_caches[layer_idx].data() + static_cast<size_t>(idx) * DK),
                    DK * sizeof(bf16));
    }
    return k_cache;
}

buffer<bf16> gemma_npu::Impl::_aie2_get_v_cache(int layer_idx, int idx)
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
        const size_t read_ptr = static_cast<size_t>(idx % SLIDING_WINDOW);
        std::memcpy(static_cast<void*>(v_cache.data()),
                    static_cast<const void*>(this->kv_caches[layer_idx].data() + sliding_V01_offset + read_ptr * DV),
                    DV * sizeof(bf16));
    } else {
        std::memcpy(static_cast<void*>(v_cache.data()),
                    static_cast<const void*>(this->kv_caches[layer_idx].data() + V01_offset + static_cast<size_t>(idx) * DV),
                    DV * sizeof(bf16));
    }
    return v_cache;
}

buffer<bf16> gemma_npu::Impl::_aie2_get_logits(buffer<bf16>& predict)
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
    return this->logits_valid;
}

void gemma_npu::Impl::_aie2_clear_context()
{
    this->set_context_length(0);
    for (uint32_t i = 0; i < this->num_hidden_layers; ++i) {
        this->kv_caches[i].memset((bf16)0);
    }
    this->temp_dirty = false;
    this->dirty_rows = 0;
}

kv_row_layout gemma_npu::Impl::_aie2_kv_layout() const
{
    kv_row_layout l;
    l.DK = DK;
    l.DV = DV;
    l.striped = false;
    l.k47 = 0;
    l.v03 = this->V01_offset;
    l.v47 = 0;
    return l;
}

std::unique_ptr<hybrid_engine_state> gemma_npu::Impl::_aie2_new_state()
{
    size_t ring_bytes = 0;
    size_t global_layers = 0;
    for (size_t i = 0; i < kv_caches.size(); ++i) {
        if (attn_mask[i]) global_layers++;
        else ring_bytes += kv_caches[i].size() * sizeof(bf16);
    }
    return kv_rows_new_state(global_layers, _aie2_kv_layout(), ring_bytes);
}

int gemma_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from)
{
    const int length = flm::q4nx::host_kv_read(state, this->kv_caches, _aie2_kv_layout(),
                                               this->current_context_length, kv_from, -1, &attn_mask);
    if (length < 0) return -1;
    for (size_t i = 0; i < kv_caches.size(); ++i) {
        if (attn_mask[i]) continue;
        state.state[i] = buffer<bf16>(this->kv_caches[i].size());
        std::memcpy(static_cast<void*>(state.state[i].data()),
                    static_cast<const void*>(this->kv_caches[i].data()),
                    this->kv_caches[i].size() * sizeof(bf16));
    }
    return length;
}

int gemma_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state)
{
    return flm::q4nx::host_kv_write(state, this->kv_caches, _aie2_kv_layout(), this->MAX_L, &attn_mask);
}

int gemma_npu::Impl::_aie2_write_state(const hybrid_engine_state& state)
{
    bool ok = state.state.size() == this->kv_caches.size();
    for (size_t i = 0; ok && i < kv_caches.size(); ++i) {
        if (!attn_mask[i] && state.state[i].size() != this->kv_caches[i].size()) ok = false;
    }
    const int length = ok ? flm::q4nx::host_kv_write(state, this->kv_caches, _aie2_kv_layout(), this->MAX_L, &attn_mask) : -1;
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    header_print_r("FLM", "Writing state at context length " + std::to_string(length));
    for (size_t i = 0; i < kv_caches.size(); ++i) {
        if (attn_mask[i]) continue;
        std::memcpy(static_cast<void*>(this->kv_caches[i].data()),
                    static_cast<const void*>(state.state[i].data()),
                    this->kv_caches[i].size() * sizeof(bf16));
    }
    flm::q4nx::host_kv_zero(this->kv_caches, _aie2_kv_layout(), static_cast<size_t>(length), this->dirty_rows, &attn_mask);
    this->dirty_rows = static_cast<size_t>(length);
    this->set_context_length(length);
    return length;
}

void gemma_npu::Impl::_aie2_allocate_checkpoint_buffers()
{
    this->kv_checkpoint.clear();
    this->kv_checkpoint.resize(num_hidden_layers);
    for (uint32_t i = 0; i < num_hidden_layers; ++i) {
        if (is_sliding_window(static_cast<int>(i))) {
            this->kv_checkpoint[i] = buffer<bf16>(this->kv_caches[i].size());
        }
    }
}

int gemma_npu::Impl::_aie2_checkpoint()
{
    header_print_r("FLM", "Creating checkpoint at context length " + std::to_string(this->current_context_length));
    if (!is_checkpoint_valid) {
        this->_aie2_allocate_checkpoint_buffers();
    }
    for (uint32_t i = 0; i < num_hidden_layers; ++i) {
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

int gemma_npu::Impl::_aie2_restore()
{
    if (!is_checkpoint_valid) {
        header_print("FLM", "No valid checkpoint found!");
        return -1;
    }
    header_print_r("FLM", "Restoring checkpoint at context length " + std::to_string(checkpoint_context_length));
    for (uint32_t i = 0; i < num_hidden_layers; ++i) {
        if (is_sliding_window(static_cast<int>(i))) {
            std::memcpy(static_cast<void*>(this->kv_caches[i].data()),
                        static_cast<const void*>(this->kv_checkpoint[i].data()),
                        this->kv_caches[i].size() * sizeof(bf16));
        }
    }
    this->set_context_length(checkpoint_context_length);
    return checkpoint_context_length;
}

void gemma_npu::Impl::_aie2_update_max_length(uint32_t MAX_L)
{
    if (MAX_L <= this->MAX_L || this->kv_caches.empty()) return;
    this->MAX_L = MAX_L;
    const size_t kv_cache_size = static_cast<size_t>(MAX_L) * DK * 2;
    const size_t old_v_off = this->V01_offset;
    this->K01_offset = 0;
    this->V01_offset = static_cast<size_t>(MAX_L) * DK;
    for (uint32_t i = 0; i < num_hidden_layers; ++i) {
        if (is_sliding_window(static_cast<int>(i))) continue;
        buffer<bf16> next(kv_cache_size);
        next.memset((bf16)0);
        const size_t copy_elems = std::min(old_v_off, this->kv_caches[i].size() / 2);
        if (copy_elems > 0) {
            std::memcpy(static_cast<void*>(next.data()),
                        static_cast<const void*>(this->kv_caches[i].data()),
                        copy_elems * sizeof(bf16));
            std::memcpy(static_cast<void*>(next.data() + this->V01_offset),
                        static_cast<const void*>(this->kv_caches[i].data() + old_v_off),
                        copy_elems * sizeof(bf16));
        }
        this->kv_caches[i] = std::move(next);
    }
    this->set_context_length(this->current_context_length);
}

void gemma_npu::Impl::_aie2_register(const void* engine)
{
    if (!this->aie2) return;
    std::lock_guard<std::mutex> lock(g_gemma_live_mtx);
    g_gemma_live_flushers[engine] = [impl = this]() {
        if (impl && impl->aie2 && impl->aie2->runner) {
            impl->aie2->runner->flush_profile();
        }
    };
}

void gemma_npu::Impl::_aie2_unregister(const void* engine)
{
    std::lock_guard<std::mutex> lock(g_gemma_live_mtx);
    g_gemma_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void gemma_npu_flush_profile(void* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_gemma_live_mtx);
    auto it = g_gemma_live_flushers.find(engine);
    if (it != g_gemma_live_flushers.end() && it->second) {
        it->second();
    }
}
