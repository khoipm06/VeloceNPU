// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) execution adapter for whisper_npu.

#include "whisper_npu_aie2.hpp"
#include "whisper_prof.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

std::mutex g_whisper_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_whisper_live_flushers;

} // namespace

// =========================================================================
// WhisperEncoder AIE2 adapter
// =========================================================================

bool WhisperEncoder::_aie2_try_init(npu_xclbin_manager* npu_instance, flm::q4nx::Aie2LinearRunner* runner)
{
    if (npu_instance != nullptr && npu_instance->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    this->aie2->runner = runner;

    this->attn_norm_weights.resize(num_hidden_layers);
    this->attn_norm_biases.resize(num_hidden_layers);
    this->mlp_norm_weights.resize(num_hidden_layers);
    this->mlp_norm_biases.resize(num_hidden_layers);
    this->q_biases.resize(num_hidden_layers);
    this->v_biases.resize(num_hidden_layers);
    this->o_biases.resize(num_hidden_layers);
    this->fc1_biases.resize(num_hidden_layers);
    this->fc2_biases.resize(num_hidden_layers);
    this->cross_attn_v_proj_biases.resize(num_decoder_layers);
    for (int i = 0; i < num_hidden_layers; i++) {
        this->attn_norm_weights[i] = buffer<bf16>(hidden_size);
        this->attn_norm_biases[i] = buffer<bf16>(hidden_size);
        this->mlp_norm_weights[i] = buffer<bf16>(hidden_size);
        this->mlp_norm_biases[i] = buffer<bf16>(hidden_size);
        this->q_biases[i] = buffer<bf16>(hidden_size);
        this->v_biases[i] = buffer<bf16>(hidden_size);
        this->o_biases[i] = buffer<bf16>(hidden_size);
        this->fc1_biases[i] = buffer<bf16>(intermediate_size);
        this->fc2_biases[i] = buffer<bf16>(hidden_size);
    }
    for (int i = 0; i < num_decoder_layers; i++) {
        this->cross_attn_v_proj_biases[i] = buffer<bf16>(DV);
    }
    const int mel_bins = dims.mel_bins;
    this->conv1d_1_weight = buffer<bf16>(static_cast<size_t>(D) * mel_bins * 3);
    this->conv1d_1_bias   = buffer<bf16>(D);
    this->conv1d_2_weight = buffer<bf16>(static_cast<size_t>(D) * D * 3);
    this->conv1d_2_bias   = buffer<bf16>(D);
    this->positional_embedding = buffer<bf16>(static_cast<size_t>(L) * D);
    this->encoder_layer_norm_weights = buffer<bf16>(hidden_size);
    this->encoder_layer_norm_biases = buffer<bf16>(hidden_size);
    this->residual_f32.assign(static_cast<size_t>(L) * D, 0.0f);
    this->KV_CACHE = buffer<bf16>(static_cast<size_t>(num_decoder_layers) * (static_cast<size_t>(L) * DK + static_cast<size_t>(L) * DV));
    std::memset(this->KV_CACHE.data(), 0, this->KV_CACHE.size() * sizeof(bf16));
    this->aie2->layers.resize(num_hidden_layers);
    this->aie2->xattn.resize(num_decoder_layers);
    return true;
}

void WhisperEncoder::_aie2_load_weights(Q4NX& q4nx, const flm::q4nx::MappedQ4nxReader* mapped)
{
    auto& st = *this->aie2;
    auto try_load_bf16_mapped = [&](buffer<bf16>& dst, const std::string& name, bool allow_shorter = false) -> bool {
        if (!mapped) return false;
        const auto* s = mapped->view(name);
        const size_t dst_bytes = dst.size() * sizeof(bf16);
        if (!s || s->dtype != "BF16") return false;
        if (allow_shorter ? (s->byte_size == 0 || s->byte_size > dst_bytes || (s->byte_size % sizeof(bf16)) != 0)
                          : (s->byte_size != dst_bytes)) {
            return false;
        }
        std::memcpy(dst.data(), s->data, s->byte_size);
        if (s->byte_size < dst_bytes) {
            std::memset(reinterpret_cast<uint8_t*>(dst.data()) + s->byte_size, 0, dst_bytes - s->byte_size);
        }
        return true;
    };

    auto load_bf16_serial = [&](buffer<bf16>& dst, const std::string& name, bool allow_shorter = false) {
        if (try_load_bf16_mapped(dst, name, allow_shorter)) return;
        q4nx.load_weights(dst, name);
    };

    auto try_load_q4_mapped = [&](uint8_t* dst, const std::string& name, int rows, int cols, flm::q4nx::qmat& out_view) -> bool {
        if (!mapped) return false;
        const size_t expected_raw = static_cast<size_t>(rows) * static_cast<size_t>(cols) * 5 / 8;
        const auto* s = mapped->view(name);
        if (!s || s->byte_size != expected_raw) return false;
        if (!flm::q4nx::repack_q4nx_32x128_to_32x256_vblocks2(dst, s->data, rows, cols, rows, cols)) {
            return false;
        }
        out_view = flm::q4nx::qmat{dst, rows, cols, false, 2, 0, 0};
        out_view.is_signed = flm::q4nx::detect_q4_signed(out_view, false);
        return true;
    };

    auto load_q4_serial = [&](uint8_t* dst, const std::string& name, int rows, int cols, flm::q4nx::qmat& out_view) {
        buffer<u8> tmp;
        q4nx.load_weights(tmp, name);
        const size_t expected_raw = static_cast<size_t>(rows) * static_cast<size_t>(cols) * 5 / 8;
        if (tmp.size() != expected_raw ||
            !flm::q4nx::repack_q4nx_32x128_to_32x256_vblocks2(dst, tmp.data(), rows, cols, rows, cols)) {
            throw std::runtime_error("whisper_npu: failed to repack encoder weight " + name);
        }
        out_view = flm::q4nx::qmat{dst, rows, cols, false, 2, 0, 0};
        out_view.is_signed = flm::q4nx::detect_q4_signed(out_view, false);
    };

    load_bf16_serial(this->conv1d_1_weight, "model.encoder.conv1.weight");
    load_bf16_serial(this->conv1d_1_bias,   "model.encoder.conv1.bias");
    load_bf16_serial(this->conv1d_2_weight, "model.encoder.conv2.weight");
    load_bf16_serial(this->conv1d_2_bias,   "model.encoder.conv2.bias");
    load_bf16_serial(this->positional_embedding, "model.encoder.embed_positions.weight", /*allow_shorter=*/true);
    load_bf16_serial(this->encoder_layer_norm_weights, "model.encoder.layer_norm.weight");
    load_bf16_serial(this->encoder_layer_norm_biases, "model.encoder.layer_norm.bias");

    const int mel_bins = dims.mel_bins;
    st.conv1_w.assign(static_cast<size_t>(D) * (3 * mel_bins), 0);
    for (int oc = 0; oc < D; ++oc) {
        for (int c = 0; c < mel_bins; ++c) {
            for (int k = 0; k < 3; ++k) {
                st.conv1_w[static_cast<size_t>(oc) * (3 * mel_bins) + k * mel_bins + c] =
                    flm::q4nx::u16p(conv1d_1_weight.data())[((static_cast<size_t>(oc) * mel_bins) + c) * 3 + k];
            }
        }
    }
    st.conv2_w.assign(static_cast<size_t>(D) * (3 * D), 0);
    for (int oc = 0; oc < D; ++oc) {
        for (int ic = 0; ic < D; ++ic) {
            for (int k = 0; k < 3; ++k) {
                st.conv2_w[static_cast<size_t>(oc) * (3 * D) + k * D + ic] =
                    flm::q4nx::u16p(conv1d_2_weight.data())[((static_cast<size_t>(oc) * D) + ic) * 3 + k];
            }
        }
    }
    conv1_bias_f32.assign(conv1d_1_bias.begin(), conv1d_1_bias.end());
    conv2_bias_f32.assign(conv1d_2_bias.begin(), conv1d_2_bias.end());

    o_bias_f32.assign(num_hidden_layers, {});
    fc1_bias_f32.assign(num_hidden_layers, {});
    fc2_bias_f32.assign(num_hidden_layers, {});

    const size_t q_bytes = static_cast<size_t>(DQ) * D * 5 / 8;
    const size_t k_bytes = static_cast<size_t>(DK) * D * 5 / 8;
    const size_t v_bytes = static_cast<size_t>(DV) * D * 5 / 8;
    const size_t o_bytes = static_cast<size_t>(D) * DQ * 5 / 8;
    const size_t fc1_bytes = static_cast<size_t>(intermediate_size) * D * 5 / 8;
    const size_t fc2_bytes = static_cast<size_t>(D) * intermediate_size * 5 / 8;
    const size_t layer_total = q_bytes + k_bytes + v_bytes + o_bytes + fc1_bytes + fc2_bytes;

    for (int layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
        auto& lw = st.layers[layer_idx];
        lw.storage.resize(layer_total);
        flm::q4nx::advise_hugepage(lw.storage.data(), lw.storage.size());
    }

    std::vector<uint8_t> layer_loaded(num_hidden_layers, 0);
    if (mapped) {
        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(dynamic, 1)
        for (int layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
            const std::string pfx = "model.encoder.layers." + std::to_string(layer_idx);
            auto& lw = st.layers[layer_idx];
            size_t off = 0;
            const size_t off_q = off; off += q_bytes;
            const size_t off_k = off; off += k_bytes;
            const size_t off_v = off; off += v_bytes;
            const size_t off_o = off; off += o_bytes;
            const size_t off_fc1 = off; off += fc1_bytes;
            const size_t off_fc2 = off;
            if (try_load_bf16_mapped(this->attn_norm_weights[layer_idx], pfx + ".self_attn_layer_norm.weight") &&
                try_load_bf16_mapped(this->attn_norm_biases[layer_idx],  pfx + ".self_attn_layer_norm.bias") &&
                try_load_bf16_mapped(this->mlp_norm_weights[layer_idx],  pfx + ".final_layer_norm.weight") &&
                try_load_bf16_mapped(this->mlp_norm_biases[layer_idx],   pfx + ".final_layer_norm.bias") &&
                try_load_bf16_mapped(this->q_biases[layer_idx],   pfx + ".self_attn.q_proj.bias") &&
                try_load_bf16_mapped(this->v_biases[layer_idx],   pfx + ".self_attn.v_proj.bias") &&
                try_load_bf16_mapped(this->o_biases[layer_idx],   pfx + ".self_attn.out_proj.bias") &&
                try_load_bf16_mapped(this->fc1_biases[layer_idx], pfx + ".fc1.bias") &&
                try_load_bf16_mapped(this->fc2_biases[layer_idx], pfx + ".fc2.bias") &&
                try_load_q4_mapped(lw.storage.data() + off_q,   pfx + ".self_attn.q_proj.weight",   DQ, D, lw.w_q) &&
                try_load_q4_mapped(lw.storage.data() + off_k,   pfx + ".self_attn.k_proj.weight",   DK, D, lw.w_k) &&
                try_load_q4_mapped(lw.storage.data() + off_v,   pfx + ".self_attn.v_proj.weight",   DV, D, lw.w_v) &&
                try_load_q4_mapped(lw.storage.data() + off_o,   pfx + ".self_attn.out_proj.weight", D, DQ, lw.w_o) &&
                try_load_q4_mapped(lw.storage.data() + off_fc1, pfx + ".fc1.weight", intermediate_size, D, lw.w_fc1) &&
                try_load_q4_mapped(lw.storage.data() + off_fc2, pfx + ".fc2.weight", D, intermediate_size, lw.w_fc2)) {
                o_bias_f32[layer_idx].assign(o_biases[layer_idx].begin(), o_biases[layer_idx].end());
                fc1_bias_f32[layer_idx].assign(fc1_biases[layer_idx].begin(), fc1_biases[layer_idx].end());
                fc2_bias_f32[layer_idx].assign(fc2_biases[layer_idx].begin(), fc2_biases[layer_idx].end());
                layer_loaded[layer_idx] = 1;
            }
        }
    }
    for (int layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
        if (layer_loaded[layer_idx]) continue;
        const std::string pfx = "model.encoder.layers." + std::to_string(layer_idx);
        q4nx.load_weights(this->attn_norm_weights[layer_idx], pfx + ".self_attn_layer_norm.weight");
        q4nx.load_weights(this->attn_norm_biases[layer_idx],  pfx + ".self_attn_layer_norm.bias");
        q4nx.load_weights(this->mlp_norm_weights[layer_idx],  pfx + ".final_layer_norm.weight");
        q4nx.load_weights(this->mlp_norm_biases[layer_idx],   pfx + ".final_layer_norm.bias");
        q4nx.load_weights(this->q_biases[layer_idx],   pfx + ".self_attn.q_proj.bias");
        q4nx.load_weights(this->v_biases[layer_idx],   pfx + ".self_attn.v_proj.bias");
        q4nx.load_weights(this->o_biases[layer_idx],   pfx + ".self_attn.out_proj.bias");
        q4nx.load_weights(this->fc1_biases[layer_idx], pfx + ".fc1.bias");
        q4nx.load_weights(this->fc2_biases[layer_idx], pfx + ".fc2.bias");
        o_bias_f32[layer_idx].assign(o_biases[layer_idx].begin(), o_biases[layer_idx].end());
        fc1_bias_f32[layer_idx].assign(fc1_biases[layer_idx].begin(), fc1_biases[layer_idx].end());
        fc2_bias_f32[layer_idx].assign(fc2_biases[layer_idx].begin(), fc2_biases[layer_idx].end());
        auto& lw = st.layers[layer_idx];
        size_t off = 0;
        load_q4_serial(lw.storage.data() + off, pfx + ".self_attn.q_proj.weight",   DQ, D, lw.w_q); off += q_bytes;
        load_q4_serial(lw.storage.data() + off, pfx + ".self_attn.k_proj.weight",   DK, D, lw.w_k); off += k_bytes;
        load_q4_serial(lw.storage.data() + off, pfx + ".self_attn.v_proj.weight",   DV, D, lw.w_v); off += v_bytes;
        load_q4_serial(lw.storage.data() + off, pfx + ".self_attn.out_proj.weight", D, DQ, lw.w_o); off += o_bytes;
        load_q4_serial(lw.storage.data() + off, pfx + ".fc1.weight", intermediate_size, D, lw.w_fc1); off += fc1_bytes;
        load_q4_serial(lw.storage.data() + off, pfx + ".fc2.weight", D, intermediate_size, lw.w_fc2);
    }

    const size_t xk_bytes = static_cast<size_t>(DK) * DK * 5 / 8;
    const size_t xv_bytes = static_cast<size_t>(DV) * DV * 5 / 8;
    for (int layer_idx = 0; layer_idx < num_decoder_layers; ++layer_idx) {
        st.xattn[layer_idx].storage.resize(xk_bytes + xv_bytes);
    }
    std::vector<uint8_t> xattn_loaded(num_decoder_layers, 0);
    if (mapped) {
        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
        for (int layer_idx = 0; layer_idx < num_decoder_layers; ++layer_idx) {
            const std::string pfx = "model.decoder.layers." + std::to_string(layer_idx) + ".encoder_attn";
            auto& xw = st.xattn[layer_idx];
            if (try_load_bf16_mapped(this->cross_attn_v_proj_biases[layer_idx], pfx + ".v_proj.bias") &&
                try_load_q4_mapped(xw.storage.data(),            pfx + ".k_proj.weight", DK, DK, xw.w_k) &&
                try_load_q4_mapped(xw.storage.data() + xk_bytes, pfx + ".v_proj.weight", DV, DV, xw.w_v)) {
                xattn_loaded[layer_idx] = 1;
            }
        }
    }
    for (int layer_idx = 0; layer_idx < num_decoder_layers; ++layer_idx) {
        if (xattn_loaded[layer_idx]) continue;
        const std::string pfx = "model.decoder.layers." + std::to_string(layer_idx) + ".encoder_attn";
        q4nx.load_weights(this->cross_attn_v_proj_biases[layer_idx], pfx + ".v_proj.bias");
        auto& xw = st.xattn[layer_idx];
        load_q4_serial(xw.storage.data(),            pfx + ".k_proj.weight", DK, DK, xw.w_k);
        load_q4_serial(xw.storage.data() + xk_bytes, pfx + ".v_proj.weight", DV, DV, xw.w_v);
    }
}

void WhisperEncoder::_aie2_conv_front_end(const buffer<bf16>& mel)
{
    auto& st = *this->aie2;
    const int MEL = dims.mel_bins;
    constexpr int MEL_FRAMES = WHISPER_MEL_FRAMES;
    const int C = D;
    constexpr int n_out = MEL_FRAMES / 2;
    if (mel.size() < static_cast<size_t>(MEL) * static_cast<size_t>(MEL_FRAMES)) {
        throw std::runtime_error("whisper_npu: mel input buffer smaller than expected");
    }

    std::vector<uint16_t> mel_pad(static_cast<size_t>(MEL_FRAMES + 2) * MEL, 0);
    const uint16_t* mel_u16 = flm::q4nx::u16p(mel.data());
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
    for (int f = 0; f < MEL_FRAMES; ++f) {
        uint16_t* dst = mel_pad.data() + static_cast<size_t>(f + 1) * MEL;
        for (int c = 0; c < MEL; ++c) {
            dst[c] = mel_u16[static_cast<size_t>(c) * MEL_FRAMES + f];
        }
    }

    std::vector<uint16_t> x1(static_cast<size_t>(MEL_FRAMES) * (3 * MEL));
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
    for (int f = 0; f < MEL_FRAMES; ++f) {
        std::memcpy(x1.data() + static_cast<size_t>(f) * (3 * MEL),
                    mel_pad.data() + static_cast<size_t>(f) * MEL,
                    static_cast<size_t>(3 * MEL) * sizeof(uint16_t));
    }

    std::vector<uint16_t> y1(static_cast<size_t>(MEL_FRAMES) * C);
    if (st.runner) {
        st.runner->linear_bf16(y1.data(), C, st.conv1_w.data(), 3 * MEL,
                               x1.data(), 3 * MEL, MEL_FRAMES, 3 * MEL, C, "enc_conv1");
    } else {
        flm::q4nx::dense_bf16_matmul(y1.data(), C, st.conv1_w.data(), 3 * MEL,
                                     x1.data(), 3 * MEL, MEL_FRAMES, 3 * MEL, C);
    }

    std::vector<uint16_t> x2_pad(static_cast<size_t>(MEL_FRAMES + 2) * C, 0);
    add_bias_gelu_to(reinterpret_cast<bf16*>(x2_pad.data() + C),
                     reinterpret_cast<const bf16*>(y1.data()),
                     conv1_bias_f32.data(), MEL_FRAMES, C);

    std::vector<uint16_t> x2(static_cast<size_t>(n_out) * (3 * C));
    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
    for (int t = 0; t < n_out; ++t) {
        std::memcpy(x2.data() + static_cast<size_t>(t) * (3 * C),
                    x2_pad.data() + static_cast<size_t>(2 * t) * C,
                    static_cast<size_t>(3 * C) * sizeof(uint16_t));
    }

    std::vector<uint16_t> y2(static_cast<size_t>(n_out) * C);
    if (st.runner) {
        st.runner->linear_bf16(y2.data(), C, st.conv2_w.data(), 3 * C,
                               x2.data(), 3 * C, n_out, 3 * C, C, "enc_conv2");
    } else {
        flm::q4nx::dense_bf16_matmul(y2.data(), C, st.conv2_w.data(), 3 * C,
                                     x2.data(), 3 * C, n_out, 3 * C, C);
    }

    #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
    for (int t = 0; t < L; ++t) {
        float* out = residual_f32.data() + static_cast<size_t>(t) * D;
        if (t >= n_out) {
            std::memset(out, 0, static_cast<size_t>(D) * sizeof(float));
            continue;
        }
        const bf16* y = reinterpret_cast<const bf16*>(y2.data()) + static_cast<size_t>(t) * C;
        const bf16* pos = positional_embedding.data() + static_cast<size_t>(t) * D;
        for (int c = 0; c < C; c += 16) {
            __m512 g = round_bf16_ps(gelu_avx512(round_bf16_ps(
                _mm512_add_ps(loadu_bf16x16_to_ps(y + c), _mm512_loadu_ps(conv2_bias_f32.data() + c)))));
            _mm512_storeu_ps(out + c, round_bf16_ps(_mm512_add_ps(g, loadu_bf16x16_to_ps(pos + c))));
        }
    }
}

buffer<bf16> WhisperEncoder::_aie2_forward(buffer<bf16>& mel_feature)
{
    auto& st = *this->aie2;
    PROF_START();
    if (st.runner) {
        st.runner->begin_prefill();
    }
    constexpr int M = WHISPER_AUDIO_FRAMES;
    _aie2_conv_front_end(mel_feature);
    PROF_LAP("embed");

    std::vector<uint16_t> x_buf(static_cast<size_t>(M) * D);
    std::vector<uint16_t> q_buf(static_cast<size_t>(M) * DQ);
    std::vector<uint16_t> k_buf(static_cast<size_t>(M) * DK);
    std::vector<uint16_t> v_buf(static_cast<size_t>(M) * DV);
    std::vector<uint16_t> attn_buf(static_cast<size_t>(M) * DQ);
    std::vector<uint16_t> o_buf(static_cast<size_t>(M) * D);
    std::vector<uint16_t> up_buf(static_cast<size_t>(M) * intermediate_size);

    auto run_linear = [&](uint16_t* y, int ldy, const flm::q4nx::qmat& W, const uint16_t* x, int ldx, const char* tag) {
        if (st.runner) {
            st.runner->linear(y, ldy, W, x, ldx, M, tag);
        } else {
            flm::q4nx::matmul(y, ldy, W, x, ldx, M);
        }
    };

    for (int layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
        const auto& lw = st.layers[layer_idx];

        apply_layernorm_f32(reinterpret_cast<bf16*>(x_buf.data()), residual_f32.data(), M,
                            this->attn_norm_weights[layer_idx], this->attn_norm_biases[layer_idx], 1e-5f);
        if (st.runner && M > 1) {
            st.runner->linear_batch_bo(x_buf.data(), D, M, {}, {
                {q_buf.data(), DQ, lw.w_q, 0, "enc_q"},
                {k_buf.data(), DK, lw.w_k, 0, "enc_k"},
                {v_buf.data(), DV, lw.w_v, 0, "enc_v"}});
        } else {
            run_linear(q_buf.data(), DQ, lw.w_q, x_buf.data(), D, "enc_q");
            run_linear(k_buf.data(), DK, lw.w_k, x_buf.data(), D, "enc_k");
            run_linear(v_buf.data(), DV, lw.w_v, x_buf.data(), D, "enc_v");
        }
        flm::q4nx::add_bias_rows_bf16(q_buf.data(), DQ, flm::q4nx::u16p(q_biases[layer_idx].data()), M, DQ);
        flm::q4nx::add_bias_rows_bf16(v_buf.data(), DV, flm::q4nx::u16p(v_biases[layer_idx].data()), M, DV);

        flm::q4nx::gqa_bidirectional_attention_host(
            attn_buf.data(), q_buf.data(), k_buf.data(), v_buf.data(),
            M, num_attention_heads, num_key_value_heads, head_dim, 0.125f, 0);

        run_linear(o_buf.data(), D, lw.w_o, attn_buf.data(), DQ, "enc_o");
        add_biased_bf16_to_f32(residual_f32.data(), reinterpret_cast<const bf16*>(o_buf.data()),
                               o_bias_f32[layer_idx].data(), M, D);

        apply_layernorm_f32(reinterpret_cast<bf16*>(x_buf.data()), residual_f32.data(), M,
                            this->mlp_norm_weights[layer_idx], this->mlp_norm_biases[layer_idx], 1e-5f);
        run_linear(up_buf.data(), intermediate_size, lw.w_fc1, x_buf.data(), D, "enc_fc1");
        add_bias_gelu(reinterpret_cast<bf16*>(up_buf.data()), fc1_bias_f32[layer_idx].data(), M, intermediate_size);
        run_linear(o_buf.data(), D, lw.w_fc2, up_buf.data(), intermediate_size, "enc_fc2");
        add_biased_bf16_to_f32(residual_f32.data(), reinterpret_cast<const bf16*>(o_buf.data()),
                               fc2_bias_f32[layer_idx].data(), M, D);
    }

    apply_layernorm_f32(reinterpret_cast<bf16*>(x_buf.data()), residual_f32.data(), M,
                        this->encoder_layer_norm_weights, this->encoder_layer_norm_biases, 1e-5f);

    std::memset(KV_CACHE.data(), 0, KV_CACHE.size() * sizeof(bf16));
    uint16_t* out_ptr = flm::q4nx::u16p(KV_CACHE.data());
    {
        auto shared_a = st.runner ? st.runner->share_input_a(x_buf.data(), M, D, D)
                                  : flm::aie2::GemmEngine::SharedAGuard{};
        for (int layer_idx = 0; layer_idx < num_decoder_layers; ++layer_idx) {
            const auto& xw = st.xattn[layer_idx];
            run_linear(out_ptr, DK, xw.w_k, x_buf.data(), D, "xattn_k");
            out_ptr += static_cast<size_t>(L) * DK;
            run_linear(out_ptr, DV, xw.w_v, x_buf.data(), D, "xattn_v");
            flm::q4nx::add_bias_rows_bf16(out_ptr, DV, flm::q4nx::u16p(cross_attn_v_proj_biases[layer_idx].data()), M, DV);
            out_ptr += static_cast<size_t>(L) * DV;
        }
    }

    if (st.runner) {
        st.runner->end_prefill(M, "whisper");
    }
    PROF_LAP("xattn_kv");
    return KV_CACHE;
}

// =========================================================================
// WhisperDecoder AIE2 adapter
// =========================================================================

bool WhisperDecoder::_aie2_try_init(npu_xclbin_manager* npu_instance, flm::q4nx::Aie2LinearRunner* runner)
{
    if (npu_instance != nullptr && npu_instance->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    this->aie2->runner = runner;

    this->self_attn_norm_weights.resize(num_hidden_layers);
    this->self_attn_norm_biases.resize(num_hidden_layers);
    this->cross_attn_norm_weights.resize(num_hidden_layers);
    this->cross_attn_norm_biases.resize(num_hidden_layers);
    this->mlp_norm_weights.resize(num_hidden_layers);
    this->mlp_norm_biases.resize(num_hidden_layers);
    this->self_attn_q_biases.resize(num_hidden_layers);
    this->self_attn_v_biases.resize(num_hidden_layers);
    this->self_attn_o_biases.resize(num_hidden_layers);
    this->cross_attn_q_biases.resize(num_hidden_layers);
    this->cross_attn_o_biases.resize(num_hidden_layers);
    this->fc1_biases.resize(num_hidden_layers);
    this->fc2_biases.resize(num_hidden_layers);

    this->self_attn_k_cache.resize(num_hidden_layers);
    this->self_attn_v_cache.resize(num_hidden_layers);
    this->cross_attn_k_cache.resize(num_hidden_layers);
    this->cross_attn_v_cache.resize(num_hidden_layers);

    for (int i = 0; i < num_hidden_layers; i++) {
        this->self_attn_k_cache[i] = buffer<bf16>(SELF_ATTN_L * DK);
        this->self_attn_v_cache[i] = buffer<bf16>(SELF_ATTN_L * DV);
        this->cross_attn_k_cache[i] = buffer<bf16>(WHISPER_AUDIO_FRAMES * DK);
        this->cross_attn_v_cache[i] = buffer<bf16>(WHISPER_AUDIO_FRAMES * DV);
        this->self_attn_norm_weights[i] = buffer<bf16>(D);
        this->self_attn_norm_biases[i] = buffer<bf16>(D);
        this->cross_attn_norm_weights[i] = buffer<bf16>(D);
        this->cross_attn_norm_biases[i] = buffer<bf16>(D);
        this->mlp_norm_weights[i] = buffer<bf16>(D);
        this->mlp_norm_biases[i] = buffer<bf16>(D);
        this->self_attn_q_biases[i] = buffer<bf16>(D);
        this->self_attn_v_biases[i] = buffer<bf16>(D);
        this->self_attn_o_biases[i] = buffer<bf16>(D);
        this->cross_attn_q_biases[i] = buffer<bf16>(D);
        this->cross_attn_o_biases[i] = buffer<bf16>(D);
        this->fc1_biases[i] = buffer<bf16>(intermediate_size);
        this->fc2_biases[i] = buffer<bf16>(D);
    }
    this->buf_q_o_d = buffer<bf16>(D);
    this->buf_qkv = buffer<bf16>(DQ + DK + DV);
    this->buf_q = buffer<bf16>(buf_qkv.data(), DQ);
    this->buf_k = buffer<bf16>(buf_qkv.data() + DQ, DK);
    this->buf_v = buffer<bf16>(buf_qkv.data() + DQ + DK, DV);
    this->buf_up = buffer<bf16>(intermediate_size);
    this->buf_x = buffer<bf16>(D);
    this->positional_embedding = buffer<bf16>(SELF_ATTN_L * D);
    this->positional_embedding_tensor = tensor_2d<bf16>(this->positional_embedding, D);
    this->decoder_layer_norm_weights = buffer<bf16>(D);
    this->decoder_layer_norm_biases = buffer<bf16>(D);
    this->residual_buffer = buffer<bf16>(D);
    this->residual_f32.assign(D, 0.0f);
    this->hidden_states_buffer = buffer<bf16>(D);
    this->aie2->layers.resize(num_hidden_layers);
    set_context_length(0);
    return true;
}

void WhisperDecoder::_aie2_load_weights(Q4NX& q4nx, const flm::q4nx::MappedQ4nxReader* mapped)
{
    auto& st = *this->aie2;
    auto try_load_bf16_mapped = [&](buffer<bf16>& dst, const std::string& name) -> bool {
        if (!mapped) return false;
        const auto* s = mapped->view(name);
        if (!s || s->dtype != "BF16" || s->byte_size != dst.size() * sizeof(bf16)) {
            return false;
        }
        std::memcpy(dst.data(), s->data, s->byte_size);
        return true;
    };

    auto load_bf16_serial = [&](buffer<bf16>& dst, const std::string& name) {
        if (try_load_bf16_mapped(dst, name)) return;
        q4nx.load_weights(dst, name);
    };

    const int vocab_size = config.get("vocab_size");
    const int d_model = this->D;
    st.mapped_embedding.close();
    bool emb_mapped = false;
    if (mapped) {
        emb_mapped = mapped->open_embedding("model.decoder.embed_tokens.weight", vocab_size, d_model, st.mapped_embedding);
    }
    if (!emb_mapped) {
        this->embedding = std::make_unique<Embedding>(vocab_size, d_model);
        this->embedding->init_weights(&q4nx, "model.decoder.embed_tokens");
    }

    load_bf16_serial(this->positional_embedding, "model.decoder.embed_positions.weight");
    this->positional_embedding_tensor = tensor_2d<bf16>(this->positional_embedding, D);
    load_bf16_serial(this->decoder_layer_norm_weights, "model.decoder.layer_norm.weight");
    load_bf16_serial(this->decoder_layer_norm_biases, "model.decoder.layer_norm.bias");

    const size_t q_bytes   = static_cast<size_t>(DQ) * D * 5 / 8;
    const size_t k_bytes   = static_cast<size_t>(DK) * D * 5 / 8;
    const size_t v_bytes   = static_cast<size_t>(DV) * D * 5 / 8;
    const size_t o_bytes   = static_cast<size_t>(D) * DQ * 5 / 8;
    const size_t fc1_bytes = static_cast<size_t>(intermediate_size) * D * 5 / 8;
    const size_t fc2_bytes = static_cast<size_t>(D) * intermediate_size * 5 / 8;
    const size_t layer_total = q_bytes + k_bytes + v_bytes + o_bytes + q_bytes + o_bytes + fc1_bytes + fc2_bytes;

    for (int layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
        auto& lw = st.layers[layer_idx];
        if (st.runner && st.runner->decode_ready()) {
            lw.bo = st.runner->alloc_weight_bo(layer_total);
        }
        if (!lw.bo.valid()) {
            lw.storage.resize(layer_total);
            flm::q4nx::advise_hugepage(lw.storage.data(), lw.storage.size());
        }
        uint64_t off = 0;
        lw.off_sq = off; off += q_bytes;
        lw.off_sk = off; off += k_bytes;
        lw.off_sv = off; off += v_bytes;
        lw.off_so = off; off += o_bytes;
        lw.off_cq = off; off += q_bytes;
        lw.off_co = off; off += o_bytes;
        lw.off_fc1 = off; off += fc1_bytes;
        lw.off_fc2 = off;
    }

    auto try_load_q4_mapped = [&](uint8_t* dst, const std::string& name, int rows, int cols, flm::q4nx::qmat& out_view) -> bool {
        if (!mapped) return false;
        const size_t expected_raw = static_cast<size_t>(rows) * static_cast<size_t>(cols) * 5 / 8;
        const auto* s = mapped->view(name);
        if (!s || s->byte_size != expected_raw) return false;
        if (!flm::q4nx::repack_q4nx_32x128_to_32x256_vblocks2(dst, s->data, rows, cols, rows, cols)) {
            return false;
        }
        out_view = flm::q4nx::qmat{dst, rows, cols, false, 2, 0, 0};
        out_view.is_signed = flm::q4nx::detect_q4_signed(out_view, false);
        return true;
    };

    auto load_q4_serial = [&](uint8_t* dst, const std::string& name, int rows, int cols, flm::q4nx::qmat& out_view) {
        buffer<u8> tmp;
        q4nx.load_weights(tmp, name);
        const size_t expected_raw = static_cast<size_t>(rows) * static_cast<size_t>(cols) * 5 / 8;
        if (tmp.size() != expected_raw ||
            !flm::q4nx::repack_q4nx_32x128_to_32x256_vblocks2(dst, tmp.data(), rows, cols, rows, cols)) {
            throw std::runtime_error("whisper_npu: failed to repack decoder weight " + name);
        }
        out_view = flm::q4nx::qmat{dst, rows, cols, false, 2, 0, 0};
        out_view.is_signed = flm::q4nx::detect_q4_signed(out_view, false);
    };

    std::vector<uint8_t> layer_loaded(num_hidden_layers, 0);
    if (mapped) {
        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static)
        for (int layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
            const std::string pfx = "model.decoder.layers." + std::to_string(layer_idx);
            auto& lw = st.layers[layer_idx];
            uint8_t* base = lw.bo.valid() ? lw.bo.ptr : lw.storage.data();
            if (try_load_bf16_mapped(this->self_attn_norm_weights[layer_idx],  pfx + ".self_attn_layer_norm.weight") &&
                try_load_bf16_mapped(this->self_attn_norm_biases[layer_idx],   pfx + ".self_attn_layer_norm.bias") &&
                try_load_bf16_mapped(this->cross_attn_norm_weights[layer_idx], pfx + ".encoder_attn_layer_norm.weight") &&
                try_load_bf16_mapped(this->cross_attn_norm_biases[layer_idx],  pfx + ".encoder_attn_layer_norm.bias") &&
                try_load_bf16_mapped(this->mlp_norm_weights[layer_idx],        pfx + ".final_layer_norm.weight") &&
                try_load_bf16_mapped(this->mlp_norm_biases[layer_idx],         pfx + ".final_layer_norm.bias") &&
                try_load_bf16_mapped(this->self_attn_q_biases[layer_idx],      pfx + ".self_attn.q_proj.bias") &&
                try_load_bf16_mapped(this->self_attn_v_biases[layer_idx],      pfx + ".self_attn.v_proj.bias") &&
                try_load_bf16_mapped(this->self_attn_o_biases[layer_idx],      pfx + ".self_attn.out_proj.bias") &&
                try_load_bf16_mapped(this->cross_attn_q_biases[layer_idx],     pfx + ".encoder_attn.q_proj.bias") &&
                try_load_bf16_mapped(this->cross_attn_o_biases[layer_idx],     pfx + ".encoder_attn.out_proj.bias") &&
                try_load_bf16_mapped(this->fc1_biases[layer_idx],              pfx + ".fc1.bias") &&
                try_load_bf16_mapped(this->fc2_biases[layer_idx],              pfx + ".fc2.bias") &&
                try_load_q4_mapped(base + lw.off_sq,  pfx + ".self_attn.q_proj.weight",      DQ, D, lw.w_sq) &&
                try_load_q4_mapped(base + lw.off_sk,  pfx + ".self_attn.k_proj.weight",      DK, D, lw.w_sk) &&
                try_load_q4_mapped(base + lw.off_sv,  pfx + ".self_attn.v_proj.weight",      DV, D, lw.w_sv) &&
                try_load_q4_mapped(base + lw.off_so,  pfx + ".self_attn.out_proj.weight",    D, DQ, lw.w_so) &&
                try_load_q4_mapped(base + lw.off_cq,  pfx + ".encoder_attn.q_proj.weight",   DQ, D, lw.w_cq) &&
                try_load_q4_mapped(base + lw.off_co,  pfx + ".encoder_attn.out_proj.weight", D, DQ, lw.w_co) &&
                try_load_q4_mapped(base + lw.off_fc1, pfx + ".fc1.weight", intermediate_size, D, lw.w_fc1) &&
                try_load_q4_mapped(base + lw.off_fc2, pfx + ".fc2.weight", D, intermediate_size, lw.w_fc2)) {
                layer_loaded[layer_idx] = 1;
            }
        }
    }

    for (int layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
        if (!layer_loaded[layer_idx]) {
            const std::string pfx = "model.decoder.layers." + std::to_string(layer_idx);
            q4nx.load_weights(this->self_attn_norm_weights[layer_idx],  pfx + ".self_attn_layer_norm.weight");
            q4nx.load_weights(this->self_attn_norm_biases[layer_idx],   pfx + ".self_attn_layer_norm.bias");
            q4nx.load_weights(this->cross_attn_norm_weights[layer_idx], pfx + ".encoder_attn_layer_norm.weight");
            q4nx.load_weights(this->cross_attn_norm_biases[layer_idx],  pfx + ".encoder_attn_layer_norm.bias");
            q4nx.load_weights(this->mlp_norm_weights[layer_idx],        pfx + ".final_layer_norm.weight");
            q4nx.load_weights(this->mlp_norm_biases[layer_idx],         pfx + ".final_layer_norm.bias");
            q4nx.load_weights(this->self_attn_q_biases[layer_idx],      pfx + ".self_attn.q_proj.bias");
            q4nx.load_weights(this->self_attn_v_biases[layer_idx],      pfx + ".self_attn.v_proj.bias");
            q4nx.load_weights(this->self_attn_o_biases[layer_idx],      pfx + ".self_attn.out_proj.bias");
            q4nx.load_weights(this->cross_attn_q_biases[layer_idx],     pfx + ".encoder_attn.q_proj.bias");
            q4nx.load_weights(this->cross_attn_o_biases[layer_idx],     pfx + ".encoder_attn.out_proj.bias");
            q4nx.load_weights(this->fc1_biases[layer_idx],              pfx + ".fc1.bias");
            q4nx.load_weights(this->fc2_biases[layer_idx],              pfx + ".fc2.bias");
            auto& lw = st.layers[layer_idx];
            uint8_t* base = lw.bo.valid() ? lw.bo.ptr : lw.storage.data();
            load_q4_serial(base + lw.off_sq,  pfx + ".self_attn.q_proj.weight",      DQ, D, lw.w_sq);
            load_q4_serial(base + lw.off_sk,  pfx + ".self_attn.k_proj.weight",      DK, D, lw.w_sk);
            load_q4_serial(base + lw.off_sv,  pfx + ".self_attn.v_proj.weight",      DV, D, lw.w_sv);
            load_q4_serial(base + lw.off_so,  pfx + ".self_attn.out_proj.weight",    D, DQ, lw.w_so);
            load_q4_serial(base + lw.off_cq,  pfx + ".encoder_attn.q_proj.weight",   DQ, D, lw.w_cq);
            load_q4_serial(base + lw.off_co,  pfx + ".encoder_attn.out_proj.weight", D, DQ, lw.w_co);
            load_q4_serial(base + lw.off_fc1, pfx + ".fc1.weight", intermediate_size, D, lw.w_fc1);
            load_q4_serial(base + lw.off_fc2, pfx + ".fc2.weight", D, intermediate_size, lw.w_fc2);
        }
        if (st.layers[layer_idx].bo.valid()) {
            st.layers[layer_idx].bo.sync_to_device();
        }
    }
}

void WhisperDecoder::_aie2_load_cross_attn_kv_cache(buffer<bf16>& kv_cache)
{
    const size_t slice_elems = static_cast<size_t>(CROSS_ATTN_L) * static_cast<size_t>(DK);
    const size_t need_elems = static_cast<size_t>(2 * num_hidden_layers) * slice_elems;
    if (kv_cache.size() < need_elems) {
        throw std::runtime_error("whisper_npu: cross-attention KV cache buffer too small");
    }
    tensor_2d<bf16> kv_cache_tensor(kv_cache, CROSS_ATTN_L * DK);
    const size_t copy_bytes = static_cast<size_t>(WHISPER_AUDIO_FRAMES) * DK * sizeof(bf16);
    for (int i = 0; i < num_hidden_layers; i++) {
        std::memcpy(this->cross_attn_k_cache[i].data(), kv_cache_tensor[2 * i].data(), copy_bytes);
        std::memcpy(this->cross_attn_v_cache[i].data(), kv_cache_tensor[2 * i + 1].data(), copy_bytes);
    }
}

buffer<bf16> WhisperDecoder::_aie2_forward(int ids)
{
    auto& st = *this->aie2;
    if (this->context_length < 0 || this->context_length >= SELF_ATTN_L) {
        throw std::runtime_error("whisper_npu: decoder context length out of range [0, " + std::to_string(SELF_ATTN_L) + ")");
    }
    if (st.mapped_embedding.valid()) {
        if (!st.mapped_embedding.lookup(ids, flm::q4nx::u16p(this->residual_buffer.data()))) {
            throw std::runtime_error("whisper_npu: decoder token id out of range");
        }
    } else {
        if (!this->embedding || ids < 0 || ids >= this->embedding->vocab_size) {
            throw std::runtime_error("whisper_npu: decoder token id out of range");
        }
        this->embedding->forward(ids, this->residual_buffer);
    }
    bf16_to_f32(residual_f32.data(), residual_buffer.data(), D);
    add_bf16_to_f32(residual_f32.data(), this->positional_embedding_tensor[context_length].data(), D);

    buffer<bf16> temporary_buffer(intermediate_size);
    auto run_vec = [&](bf16* dst, const flm::q4nx::qmat& W, const flm::aie2::Q4MvWeightBo& bo, uint64_t off,
                       const bf16* src, const char* tag) {
        if (st.runner) {
            st.runner->linear_vec_bo(flm::q4nx::u16p(dst), W, bo, off, flm::q4nx::u16p(src), tag);
        } else {
            flm::q4nx::matmul_vec_fused(flm::q4nx::u16p(dst), W, flm::q4nx::u16p(src));
        }
    };

    for (int layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
        const auto& lw = st.layers[layer_idx];

        apply_layernorm_f32(this->buf_x, residual_f32.data(), 1,
                            this->self_attn_norm_weights[layer_idx], this->self_attn_norm_biases[layer_idx], 1e-5f);
        run_vec(this->buf_q.data(), lw.w_sq, lw.bo, lw.off_sq, this->buf_x.data(), "dec_self_q");
        run_vec(this->buf_k.data(), lw.w_sk, lw.bo, lw.off_sk, this->buf_x.data(), "dec_self_k");
        run_vec(this->buf_v.data(), lw.w_sv, lw.bo, lw.off_sv, this->buf_x.data(), "dec_self_v");
        residual_add(this->buf_q, this->buf_q, this->self_attn_q_biases[layer_idx]);
        residual_add(this->buf_v, this->buf_v, this->self_attn_v_biases[layer_idx]);

        std::memcpy(this->self_attn_k_cache[layer_idx].data() + static_cast<size_t>(context_length) * DK,
                    this->buf_k.data(), static_cast<size_t>(DK) * sizeof(bf16));
        std::memcpy(this->self_attn_v_cache[layer_idx].data() + static_cast<size_t>(context_length) * DV,
                    this->buf_v.data(), static_cast<size_t>(DV) * sizeof(bf16));

        flm::q4nx::gqa_attention_linear_host(
            flm::q4nx::u16p(this->buf_x.data()),
            flm::q4nx::u16p(this->buf_q.data()),
            flm::q4nx::u16p(this->self_attn_k_cache[layer_idx].data()),
            flm::q4nx::u16p(this->self_attn_v_cache[layer_idx].data()),
            1, context_length, num_attention_heads, num_key_value_heads, head_dim, SCALING, 0);

        run_vec(this->buf_q_o_d.data(), lw.w_so, lw.bo, lw.off_so, this->buf_x.data(), "dec_self_o");
        residual_add(this->buf_q_o_d, this->buf_q_o_d, this->self_attn_o_biases[layer_idx]);
        add_bf16_to_f32(residual_f32.data(), this->buf_q_o_d.data(), D);

        apply_layernorm_f32(this->buf_x, residual_f32.data(), 1,
                            this->cross_attn_norm_weights[layer_idx], this->cross_attn_norm_biases[layer_idx], 1e-5f);
        run_vec(this->buf_q_o_d.data(), lw.w_cq, lw.bo, lw.off_cq, this->buf_x.data(), "dec_cross_q");
        residual_add(this->buf_q_o_d, this->buf_q_o_d, this->cross_attn_q_biases[layer_idx]);

        flm::q4nx::gqa_attention_linear_host(
            flm::q4nx::u16p(this->buf_x.data()),
            flm::q4nx::u16p(this->buf_q_o_d.data()),
            flm::q4nx::u16p(this->cross_attn_k_cache[layer_idx].data()),
            flm::q4nx::u16p(this->cross_attn_v_cache[layer_idx].data()),
            1, WHISPER_AUDIO_FRAMES - 1, num_attention_heads, num_key_value_heads, head_dim, SCALING, 0);

        run_vec(this->buf_q_o_d.data(), lw.w_co, lw.bo, lw.off_co, this->buf_x.data(), "dec_cross_o");
        residual_add(this->buf_q_o_d, this->buf_q_o_d, this->cross_attn_o_biases[layer_idx]);
        add_bf16_to_f32(residual_f32.data(), this->buf_q_o_d.data(), D);

        apply_layernorm_f32(this->buf_x, residual_f32.data(), 1,
                            this->mlp_norm_weights[layer_idx], this->mlp_norm_biases[layer_idx], 1e-5f);
        run_vec(this->buf_up.data(), lw.w_fc1, lw.bo, lw.off_fc1, this->buf_x.data(), "dec_fc1");
        residual_add(temporary_buffer, this->buf_up, this->fc1_biases[layer_idx]);
        apply_gelu_avx512(this->buf_up, temporary_buffer);
        run_vec(this->buf_x.data(), lw.w_fc2, lw.bo, lw.off_fc2, this->buf_up.data(), "dec_fc2");
        add_bf16_to_f32(residual_f32.data(), this->buf_x.data(), D);
        add_bf16_to_f32(residual_f32.data(), this->fc2_biases[layer_idx].data(), D);
    }

    this->context_length++;
    for (int i = 0; i < D; i++) this->residual_buffer[i] = bf16(residual_f32[i]);
    return this->residual_buffer;
}

// =========================================================================
// WhisperLMHead AIE2 adapter
// =========================================================================

WhisperLMHeadAie2::WhisperLMHeadAie2(uint32_t vocab_size_, uint32_t hidden_size_, flm::q4nx::Aie2LinearRunner* runner_)
    : runner(runner_),
      vocab_size(vocab_size_),
      vocab_padded((vocab_size_ + 63u) / 64u * 64u),
      hidden_size(hidden_size_),
      logits_padded(vocab_padded, 0) {}

void WhisperLMHeadAie2::load_weights(Q4NX& q4nx, const flm::q4nx::MappedQ4nxReader* mapped)
{
    const size_t raw_bytes = static_cast<size_t>(vocab_size) * static_cast<size_t>(hidden_size) * 5 / 8;
    const size_t dst_bytes = static_cast<size_t>(vocab_padded) * static_cast<size_t>(hidden_size) * 5 / 8;
    const uint8_t* raw_ptr = nullptr;
    buffer<u8> tmp;
    if (mapped) {
        if (const auto* s = mapped->view("lm_head.weight"); s && s->byte_size == raw_bytes) {
            raw_ptr = s->data;
        }
    }
    if (!raw_ptr) {
        q4nx.load_weights(tmp, "lm_head.weight");
        if (tmp.size() != raw_bytes) {
            throw std::runtime_error("whisper_npu: lm_head.weight size mismatch");
        }
        raw_ptr = tmp.data();
    }
    if (runner && runner->decode_ready()) {
        lm_bo = runner->alloc_weight_bo(dst_bytes);
    }
    uint8_t* dst_ptr = nullptr;
    if (lm_bo.valid()) {
        dst_ptr = lm_bo.ptr;
    } else {
        lm_storage.resize(dst_bytes);
        flm::q4nx::advise_hugepage(lm_storage.data(), lm_storage.size());
        dst_ptr = lm_storage.data();
    }
    if (!flm::q4nx::repack_q4nx_32x128_to_32x256_vblocks2(
            dst_ptr, raw_ptr, static_cast<int>(vocab_size), static_cast<int>(hidden_size),
            static_cast<int>(vocab_padded), static_cast<int>(hidden_size))) {
        throw std::runtime_error("whisper_npu: failed to repack lm_head.weight");
    }
    lm_w = flm::q4nx::qmat{dst_ptr, static_cast<int>(vocab_padded), static_cast<int>(hidden_size), false, 2, 0, 0};
    lm_w.is_signed = flm::q4nx::detect_q4_signed(lm_w, false);
    if (lm_bo.valid()) {
        lm_bo.sync_to_device();
    }
}

void WhisperLMHeadAie2::execute(const buffer<bf16>& lm_head_x, buffer<bf16>& logits)
{
    if (runner) {
        runner->linear_vec_bo(logits_padded.data(), lm_w, lm_bo, 0,
                              flm::q4nx::u16p(lm_head_x.data()), "lm_head");
    } else {
        flm::q4nx::matmul_vec_fused(logits_padded.data(), lm_w, flm::q4nx::u16p(lm_head_x.data()));
    }
    std::memcpy(flm::q4nx::u16p(logits.data()), logits_padded.data(), static_cast<size_t>(vocab_size) * sizeof(uint16_t));
}

// =========================================================================
// Top-level whisper_npu AIE2 helpers & profile-flush export
// =========================================================================

namespace flm::whisper_aie2 {

std::unique_ptr<flm::q4nx::Aie2LinearRunner> try_create_runner(
    const Whisper_Config& config, npu_xclbin_manager* npu_instance)
{
    if (npu_instance != nullptr && npu_instance->get_device_gen() != npu_device::device_npu1) {
        return nullptr;
    }
    const WhisperDims dims(config);
    const int max_dim = std::max({dims.encoder_ffn, dims.decoder_ffn, 3 * dims.d_model});
    const char* wd = std::getenv("FLM_AIE2_WHISPER_DECODE");
    const bool enable_decode_npu = (wd && std::atoi(wd) != 0);
    auto runner = std::make_unique<flm::q4nx::Aie2LinearRunner>();
    runner->init(
        npu_instance, config.exec_path, "whisper",
        /*default_prefill_min=*/128, /*max_k=*/max_dim, /*max_n=*/max_dim,
        "decoder: AIE2 (NPU1) using fused AVX-512 Q4NX host decode (set FLM_AIE2_WHISPER_DECODE=1 for NPU decode)",
        enable_decode_npu, /*force_host_prefill=*/false, /*force_profile=*/false, /*force_verify=*/false,
        /*max_gemm_overlays_override=*/1, /*prefer_large_gemm=*/true);
    return runner;
}

void load_all_weights(
    const Whisper_Config& config,
    Q4NX& q4nx,
    WhisperEncoder& encoder,
    WhisperDecoder& decoder,
    WhisperLMHeadAie2& lm_head,
    buffer<bf16>& final_layer_norm_weights,
    buffer<bf16>& final_layer_norm_biases)
{
    flm::q4nx::MappedQ4nxReader reader;
    const bool use_mmap = reader.open(utils::path_join(config.model_path, "model.q4nx"));
    const flm::q4nx::MappedQ4nxReader* mapped = use_mmap ? &reader : nullptr;
    encoder.load_weights(q4nx, mapped);
    decoder.load_weights(q4nx, mapped);
    lm_head.load_weights(q4nx, mapped);
    auto load_bf16 = [&](buffer<bf16>& dst, const std::string& name) {
        if (mapped) {
            if (const auto* s = mapped->view(name);
                s && s->dtype == "BF16" && s->byte_size == dst.size() * sizeof(bf16)) {
                std::memcpy(dst.data(), s->data, s->byte_size);
                return;
            }
        }
        q4nx.load_weights(dst, name);
    };
    load_bf16(final_layer_norm_weights, "model.decoder.layer_norm.weight");
    load_bf16(final_layer_norm_biases, "model.decoder.layer_norm.bias");
}

void register_flusher(const void* engine, flm::q4nx::Aie2LinearRunner* runner)
{
    if (!runner) return;
    std::lock_guard<std::mutex> lock(g_whisper_live_mtx);
    g_whisper_live_flushers[engine] = [runner]() {
        runner->flush_profile();
    };
}

void unregister_flusher(const void* engine)
{
    std::lock_guard<std::mutex> lock(g_whisper_live_mtx);
    g_whisper_live_flushers.erase(engine);
}

} // namespace flm::whisper_aie2

extern "C" FLM_AIE2_EXPORT void whisper_npu_flush_profile(void* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_whisper_live_mtx);
    auto it = g_whisper_live_flushers.find(engine);
    if (it != g_whisper_live_flushers.end() && it->second) {
        it->second();
    }
}
