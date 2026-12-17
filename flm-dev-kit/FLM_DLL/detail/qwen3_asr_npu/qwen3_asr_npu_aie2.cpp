// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for qwen3_asr_npu (Qwen3-ASR / Confucius4-R2T2 1.7B).

#include "qwen3_asr_npu_aie2.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "audio/qwen3_asr_audio_simd.hpp"
#include "decoder/mapped_safetensors.hpp"
#include "modules/aie2_gemm.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "omp_threads.hpp"

namespace {

std::mutex g_qwen3_asr_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_qwen3_asr_live_flushers;

using flm::qwen3_asr_aie2::bf16_to_f32;
using flm::qwen3_asr_aie2::f32_to_bf16_rne;

inline float round_bf16_scalar(float v) {
    return bf16_to_f32(f32_to_bf16_rne(v));
}

inline float gelu_erf_scalar(float x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
}

inline void f32_row_to_bf16(const float* src, uint16_t* dst, int K) {
    int k = 0;
#if defined(__AVX512BF16__)
    for (; k + 16 <= K; k += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k),
                            reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_loadu_ps(src + k))));
    }
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i half = _mm512_set1_epi32(0x7FFF);
    for (; k + 16 <= K; k += 16) {
        const __m512i u = _mm512_castps_si512(_mm512_loadu_ps(src + k));
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
        const __m512i rounded = _mm512_add_epi32(u, _mm512_add_epi32(half, lsb));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16)));
    }
#endif
    for (; k < K; ++k) {
        dst[k] = f32_to_bf16_rne(src[k]);
    }
}

void postprocess_bf16_audio(const uint16_t* src, int M, int N, const float* bias, bool gelu, float* dst) {
    namespace simd = qwen3_asr_audio_simd;
#pragma omp parallel for num_threads(qwen3_asr_cpu::asr_threads()) if (static_cast<int64_t>(M) * N > (1 << 16))
    for (int m = 0; m < M; ++m) {
        const uint16_t* sr = src + static_cast<size_t>(m) * N;
        float* dr = dst + static_cast<size_t>(m) * N;
        int n = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        for (; n + 16 <= N; n += 16) {
            __m512 v = simd::load_bf16(sr + n);
            if (bias) {
                v = simd::round_bf16(_mm512_add_ps(v, _mm512_loadu_ps(bias + n)));
            }
            if (gelu) {
                v = simd::round_bf16(simd::gelu_erf(v));
            }
            _mm512_storeu_ps(dr + n, v);
        }
#endif
        for (; n < N; ++n) {
            float v = bf16_to_f32(sr[n]);
            if (bias) v = round_bf16_scalar(v + bias[n]);
            if (gelu) v = round_bf16_scalar(gelu_erf_scalar(v));
            dr[n] = v;
        }
    }
}

void host_bf16_gemm(const uint16_t* a_bf16, int M, int K,
                    const uint16_t* w_bf16, int N,
                    const float* bias, bool gelu, float* C) {
    namespace simd = qwen3_asr_audio_simd;
    const int nthreads = qwen3_asr_cpu::asr_threads();
#pragma omp parallel for num_threads(nthreads) schedule(static) if (static_cast<int64_t>(M) * N > 4096)
    for (int m = 0; m < M; ++m) {
        const uint16_t* ar = a_bf16 + static_cast<size_t>(m) * K;
        float* cr = C + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const uint16_t* wr = w_bf16 + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            int k = 0;
#if defined(__AVX512BF16__)
            __m512 vsum = _mm512_setzero_ps();
            for (; k + 32 <= K; k += 32) {
                const __m512bh av = reinterpret_cast<__m512bh>(_mm512_loadu_si512(ar + k));
                const __m512bh wv = reinterpret_cast<__m512bh>(_mm512_loadu_si512(wr + k));
                vsum = _mm512_dpbf16_ps(vsum, av, wv);
            }
            acc = _mm512_reduce_add_ps(vsum);
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            __m512 vsum = _mm512_setzero_ps();
            for (; k + 16 <= K; k += 16) {
                vsum = _mm512_fmadd_ps(simd::load_bf16(ar + k), simd::load_bf16(wr + k), vsum);
            }
            acc = _mm512_reduce_add_ps(vsum);
#endif
            for (; k < K; ++k) {
                acc += bf16_to_f32(ar[k]) * bf16_to_f32(wr[k]);
            }
            if (bias) acc += bias[n];
            float out = round_bf16_scalar(acc);
            if (gelu) out = round_bf16_scalar(gelu_erf_scalar(out));
            cr[n] = out;
        }
    }
}

}  // namespace

/// AIE2 16-core BF16 GEMM backend for qwen3_asr_audio_encoder (shares the engine's single GemmEngine).
class qwen3_asr_audio_gemm_aie2 final : public qwen3_asr_audio_gemm {
public:
    qwen3_asr_audio_gemm_aie2(std::shared_ptr<flm::aie2::GemmEngine> engine, std::mutex* mu, int min_rows)
        : engine_(std::move(engine)), mu_(mu), min_rows_(min_rows) {}

    int add_weight(const float* W, int N, int K, const float* bias, bool /*exact_a*/, bool /*exact_w*/) override {
        if (!W || N <= 0 || K <= 0) {
            throw std::invalid_argument("qwen3_asr_audio_gemm_aie2::add_weight: invalid dimensions");
        }
        auto w = std::make_unique<weight_t>();
        w->N = N;
        w->K = K;
        w->w_bf16.resize(static_cast<size_t>(N) * K);
#pragma omp parallel for num_threads(qwen3_asr_cpu::asr_threads()) if (static_cast<int64_t>(N) * K > (1 << 16))
        for (int n = 0; n < N; ++n) {
            f32_row_to_bf16(W + static_cast<size_t>(n) * K, w->w_bf16.data() + static_cast<size_t>(n) * K, K);
        }
        if (bias) {
            w->bias.resize(N);
            for (int n = 0; n < N; ++n) w->bias[n] = round_bf16_scalar(bias[n]);
        }
        weights_.push_back(std::move(w));
        return static_cast<int>(weights_.size()) - 1;
    }

    void run(int weight, const rows_fn& A, int M, float* C, bool gelu) override {
        if (M <= 0) return;
        std::lock_guard<std::mutex> lock(*mu_);
        const auto& w = *weights_.at(weight);
        const int K = w.K;
        const int N = w.N;
        const float* bias_ptr = w.bias.empty() ? nullptr : w.bias.data();

        const int nthreads = std::max(1, qwen3_asr_cpu::asr_threads());
        const size_t tmp_need = static_cast<size_t>(nthreads) * K;
        if (tmp_.size() < tmp_need) tmp_.resize(tmp_need);
        const size_t a_need = static_cast<size_t>(M) * K;
        if (a_bf16_.size() < a_need) a_bf16_.resize(a_need);

#pragma omp parallel for num_threads(nthreads) if (static_cast<int64_t>(M) * K > (1 << 15))
        for (int r = 0; r < M; ++r) {
            float* t = tmp_.data() + static_cast<size_t>(omp_get_thread_num()) * K;
            const float* a_row = A(r, t);
            f32_row_to_bf16(a_row, a_bf16_.data() + static_cast<size_t>(r) * K, K);
        }

        if (engine_ && engine_->ready() && M >= min_rows_ && K >= 256 && N >= 256) {
            const size_t c_need = static_cast<size_t>(M) * N;
            if (c_bf16_.size() < c_need) c_bf16_.resize(c_need);
            if (engine_->gemm_bf16(M, K, N, a_bf16_.data(), K, w.w_bf16.data(), K, c_bf16_.data(), N)) {
                postprocess_bf16_audio(c_bf16_.data(), M, N, bias_ptr, gelu, C);
                return;
            }
        }
        host_bf16_gemm(a_bf16_.data(), M, K, w.w_bf16.data(), N, bias_ptr, gelu, C);
    }

private:
    struct weight_t {
        std::vector<uint16_t> w_bf16;
        std::vector<float> bias;
        int N = 0;
        int K = 0;
    };

    std::shared_ptr<flm::aie2::GemmEngine> engine_;
    std::mutex* mu_;
    int min_rows_;
    std::vector<std::unique_ptr<weight_t>> weights_;
    std::vector<float> tmp_;
    std::vector<uint16_t> a_bf16_;
    std::vector<uint16_t> c_bf16_;
};

/// AIE2 16-core BF16 GEMM backend for qwen3_asr_cpu::decoder prompt prefill over zero-copy mmap Q8_0 weights.
class qwen3_asr_prefill_aie2 final : public qwen3_asr_cpu::projections {
public:
    qwen3_asr_prefill_aie2(std::shared_ptr<flm::aie2::GemmEngine> engine,
                           std::mutex* mu,
                           const std::string& q4nx_path,
                           const qwen3_asr_cpu::decoder_config& cfg,
                           int min_rows)
        : engine_(std::move(engine)), mu_(mu), file_(q4nx_path), cfg_(cfg), min_rows_(min_rows) {
        const int D = cfg_.hidden;
        const int DQ = cfg_.heads * cfg_.head_dim;
        const int DK = cfg_.kv_heads * cfg_.head_dim;
        const int I = cfg_.inter;
        layers_.resize(static_cast<size_t>(cfg_.layers));
        for (int i = 0; i < cfg_.layers; ++i) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            auto& L = layers_[static_cast<size_t>(i)];
            L.q = load_q8(p + "self_attn.q_proj.weight", DQ, D);
            L.k = load_q8(p + "self_attn.k_proj.weight", DK, D);
            L.v = load_q8(p + "self_attn.v_proj.weight", DK, D);
            L.o = load_q8(p + "self_attn.o_proj.weight", D, DQ);
            L.gate = load_q8(p + "mlp.gate_proj.weight", I, D);
            L.up = load_q8(p + "mlp.up_proj.weight", I, D);
            L.down = load_q8(p + "mlp.down_proj.weight", D, I);
        }
    }

    int min_rows() const override { return min_rows_; }

    void qkv(int layer, const float* x, int n, const rows_sink& out) override {
        std::lock_guard<std::mutex> lock(*mu_);
        const auto& L = layers_.at(static_cast<size_t>(layer));
        const int D = cfg_.hidden;
        const int DQ = cfg_.heads * cfg_.head_dim;
        const int DK = cfg_.kv_heads * cfg_.head_dim;
        const int width = 2 * DK + DQ;

        convert_input(x, n, D);
        buf_k_.resize(static_cast<size_t>(n) * DK);
        buf_v_.resize(static_cast<size_t>(n) * DK);
        buf_q_.resize(static_cast<size_t>(n) * DQ);
        buf_qkv_.resize(static_cast<size_t>(n) * width);

        {
            auto shared_a = (engine_ && engine_->ready())
                ? engine_->share_input_a(x_bf16_.data(), n, D, D)
                : flm::aie2::GemmEngine::SharedAGuard{};
            run_q8(L.k, x_bf16_.data(), n, buf_k_.data());
            run_q8(L.v, x_bf16_.data(), n, buf_v_.data());
            run_q8(L.q, x_bf16_.data(), n, buf_q_.data());
        }

        // Pack into [k | v | q] per row as expected by qwen3_asr_cpu::decoder.
#pragma omp parallel for num_threads(qwen3_asr_cpu::asr_threads()) schedule(static)
        for (int r = 0; r < n; ++r) {
            uint16_t* dst = buf_qkv_.data() + static_cast<size_t>(r) * width;
            std::memcpy(dst, buf_k_.data() + static_cast<size_t>(r) * DK, static_cast<size_t>(DK) * sizeof(uint16_t));
            std::memcpy(dst + DK, buf_v_.data() + static_cast<size_t>(r) * DK, static_cast<size_t>(DK) * sizeof(uint16_t));
            std::memcpy(dst + 2 * DK, buf_q_.data() + static_cast<size_t>(r) * DQ, static_cast<size_t>(DQ) * sizeof(uint16_t));
        }
        out(buf_qkv_.data(), 0, n);
    }

    void o(int layer, const float* att, int n, const rows_sink& out) override {
        std::lock_guard<std::mutex> lock(*mu_);
        const auto& L = layers_.at(static_cast<size_t>(layer));
        const int D = cfg_.hidden;
        const int DQ = cfg_.heads * cfg_.head_dim;
        convert_input(att, n, DQ);
        buf_d_.resize(static_cast<size_t>(n) * D);
        run_q8(L.o, x_bf16_.data(), n, buf_d_.data());
        out(buf_d_.data(), 0, n);
    }

    void mlp(int layer, const float* x, int n, const rows_sink& out) override {
        std::lock_guard<std::mutex> lock(*mu_);
        const auto& L = layers_.at(static_cast<size_t>(layer));
        const int D = cfg_.hidden;
        const int I = cfg_.inter;
        convert_input(x, n, D);
        buf_gate_.resize(static_cast<size_t>(n) * I);
        buf_up_.resize(static_cast<size_t>(n) * I);
        buf_d_.resize(static_cast<size_t>(n) * D);

        {
            auto shared_a = (engine_ && engine_->ready())
                ? engine_->share_input_a(x_bf16_.data(), n, D, D)
                : flm::aie2::GemmEngine::SharedAGuard{};
            run_q8(L.gate, x_bf16_.data(), n, buf_gate_.data());
            run_q8(L.up, x_bf16_.data(), n, buf_up_.data());
        }

        const size_t total = static_cast<size_t>(n) * I;
        flm::q4nx::swiglu_bf16(buf_gate_.data(), buf_gate_.data(), buf_up_.data(), total);

        run_q8(L.down, buf_gate_.data(), n, buf_d_.data());
        out(buf_d_.data(), 0, n);
    }

private:
    struct q8_mat {
        int rows = 0;
        int cols = 0;
        const uint8_t* blocks = nullptr;
    };
    struct layer_mats {
        q8_mat q, k, v, o, gate, up, down;
    };

    q8_mat load_q8(const std::string& name, int rows, int cols) const {
        const auto& t = file_.get(name);
        if (t.dtype != "I8" || t.shape.size() != 3 ||
            t.shape[2] != static_cast<size_t>(flm::qwen3_asr_aie2::kQ8BlockBytes) ||
            static_cast<int>(t.shape[0]) * flm::qwen3_asr_aie2::kQ8RowsPerBlock != rows ||
            static_cast<int>(t.shape[1]) * flm::qwen3_asr_aie2::kQ8ColsPerBlock != cols) {
            throw std::runtime_error("qwen3_asr_prefill_aie2: unexpected Q8_0 tensor layout for " + name);
        }
        return q8_mat{rows, cols, t.data};
    }

    void convert_input(const float* src, int n, int K) {
        x_bf16_.resize(static_cast<size_t>(n) * K);
#pragma omp parallel for num_threads(qwen3_asr_cpu::asr_threads()) if (static_cast<int64_t>(n) * K > (1 << 15))
        for (int r = 0; r < n; ++r) {
            f32_row_to_bf16(src + static_cast<size_t>(r) * K, x_bf16_.data() + static_cast<size_t>(r) * K, K);
        }
    }

    void run_q8(const q8_mat& W, const uint16_t* X_bf16, int M, uint16_t* Y_bf16) {
        const flm::aie2::TileBFillerStrided filler =
            [&W](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                flm::qwen3_asr_aie2::dequant_q8_0_submatrix_bf16(
                    dst, dst_stride, W.blocks, W.cols, n0, k0, n_valid, k_valid);
            };
        if (!engine_ || !engine_->gemm_bf16_tiled(M, W.cols, W.rows, X_bf16, W.cols, Y_bf16, W.rows, filler)) {
            throw std::runtime_error("qwen3_asr_prefill_aie2: AIE2 gemm_bf16_tiled failed");
        }
    }

    std::shared_ptr<flm::aie2::GemmEngine> engine_;
    std::mutex* mu_;
    qwen3_asr_cpu::mapped_safetensors file_;
    qwen3_asr_cpu::decoder_config cfg_;
    int min_rows_;
    std::vector<layer_mats> layers_;
    std::vector<uint16_t> x_bf16_;
    std::vector<uint16_t> buf_k_, buf_v_, buf_q_, buf_qkv_, buf_d_, buf_gate_, buf_up_;
};

qwen3_asr_npu::Impl::aie2_state::aie2_state() = default;
qwen3_asr_npu::Impl::aie2_state::~aie2_state() = default;

bool qwen3_asr_npu::Impl::_aie2_try_init(npu_xclbin_manager* npu_instance)
{
    if (this->npu == nullptr || this->npu->get_device_gen() != npu_device::device_npu1) {
        return false;
    }
    this->aie2 = std::make_unique<aie2_state>();
    auto& s = *this->aie2;
    this->layer_app_manager = nullptr;

    if (const char* e = std::getenv("FLM_AIE2_QWEN3_ASR_MIN")) {
        s.min_rows = std::max(1, std::atoi(e));
    }
    if (const char* e = std::getenv("FLM_AIE2_PROFILE")) s.profile = (std::atoi(e) != 0);
    if (const char* e = std::getenv("FLM_AIE2_VERIFY")) s.verify = (std::atoi(e) != 0);

    const bool host_only = [] {
        const char* e = std::getenv("FLM_AIE2_PREFILL");
        return e && std::strcmp(e, "host") == 0;
    }();
    if (!host_only) {
        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(this->config.exec_path);
        auto eng = std::make_shared<flm::aie2::GemmEngine>();
        // Claim 1 large-first GEMM hw_context slot (matching whisper_npu, parakeet_tdt_npu, and
        // cohere_asr_npu) shared across both the audio encoder and decoder prompt prefill.
        if (eng->init(npu_instance->get_device(), overlay_dir, s.profile,
                      /*max_k=*/6144, /*max_n=*/6144,
                      /*max_overlays=*/1, /*prefer_large_first=*/true)) {
            s.engine = std::move(eng);
            header_print("FLM", "qwen3_asr_npu: AIE2 16-core BF16->FP32 GEMM (" << s.engine->overlay_count()
                         << " overlay, min_rows=" << s.min_rows << ")");
        } else {
            header_print("FLM", "qwen3_asr_npu: AIE2 overlays unavailable in " << overlay_dir << ", using AVX-512 host");
        }
    }

    kv_caches.resize(desc.num_hidden_layers);
    const size_t kv_elems = static_cast<size_t>(this->MAX_L) * (desc.DK + desc.DV);
    for (size_t i = 0; i < desc.num_hidden_layers; ++i) {
        kv_caches[i] = buffer<bf16>(kv_elems);
        kv_caches[i].memset((bf16)0);
    }
    this->K03_offset = 0;
    this->K47_offset = 0;
    this->V03_offset = static_cast<size_t>(this->MAX_L) * desc.DK;
    this->V47_offset = 0;
    this->current_context_length = 0;
    this->dirty_rows = 0;
    return true;
}

void qwen3_asr_npu::Impl::_aie2_load_weights(Q4NX& /*q4nx*/)
{
    auto& s = *this->aie2;
    const std::string q4nx_path = utils::path_join(this->config.model_path, "model.q4nx");
    this->cpu_decoder = std::make_unique<qwen3_asr_cpu::decoder>(q4nx_path);
    this->cpu_kv_length = 0;

    const char* cpu_prefill = std::getenv("QWEN3_ASR_CPU_PREFILL");
    if (s.engine && s.engine->ready() && !(cpu_prefill && std::atoi(cpu_prefill) != 0)) {
        s.prefill_proj = std::make_unique<qwen3_asr_prefill_aie2>(
            s.engine, &this->npu_mu, q4nx_path, this->cpu_decoder->cfg(), s.min_rows);
        this->cpu_decoder->set_projections(s.prefill_proj.get());
    }

    const std::string audio_path = utils::path_join(this->config.model_path, "audio_weight.q4nx");
    if (std::filesystem::exists(audio_path)) {
        const char* cpu_enc = std::getenv("QWEN3_ASR_CPU_ENCODER");
        qwen3_asr_audio_gemm* ag = nullptr;
        if (s.engine && s.engine->ready() && !(cpu_enc && std::atoi(cpu_enc) != 0)) {
            s.audio_gemm = std::make_unique<qwen3_asr_audio_gemm_aie2>(s.engine, &this->npu_mu, s.min_rows);
            ag = s.audio_gemm.get();
        }
        this->audio_encoder = std::make_unique<qwen3_asr_audio_encoder>(
            audio_path, qwen3_asr_audio_config{}, ag, /*host_copy=*/false);
    }
    this->clear_context();
}

buffer<bf16> qwen3_asr_npu::Impl::_aie2_forward(int ids)
{
    std::lock_guard<std::mutex> lock(this->npu_mu);
    std::vector<float> e(desc.D), cpu_logits;
    this->cpu_decoder->embed(ids, e.data());
    this->cpu_decoder->forward(e.data(), 1, cpu_logits);
    const int next_ctx = this->cpu_decoder->context_length();
    this->cpu_kv_length = next_ctx;
    this->current_context_length = next_ctx;
    this->dirty_rows = std::max(this->dirty_rows, static_cast<size_t>(next_ctx));
    if (next_ctx > 0 && static_cast<uint32_t>(next_ctx) <= this->MAX_L) {
        const int row = next_ctx - 1;
        for (uint32_t li = 0; li < desc.num_hidden_layers; ++li) {
            uint16_t* k_dst = reinterpret_cast<uint16_t*>(this->kv_caches[li].data()) + static_cast<size_t>(row) * desc.DK;
            uint16_t* v_dst = reinterpret_cast<uint16_t*>(this->kv_caches[li].data() + this->V03_offset) + static_cast<size_t>(row) * desc.DV;
            this->cpu_decoder->export_kv(static_cast<int>(li), row, 1, k_dst, v_dst);
        }
    }
    if (this->prefill_logits.size() != desc.vocab_size) {
        this->prefill_logits = buffer<bf16>(desc.vocab_size);
    }
    for (uint32_t i = 0; i < desc.vocab_size; ++i) {
        this->prefill_logits.data()[i] = (bf16)cpu_logits[i];
    }
    return this->prefill_logits;
}

buffer<bf16> qwen3_asr_npu::Impl::_aie2_get_k_cache(int layer_idx, int idx)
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

buffer<bf16> qwen3_asr_npu::Impl::_aie2_get_v_cache(int layer_idx, int idx)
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

void qwen3_asr_npu::Impl::_aie2_kv_rows_zero(size_t from, size_t to)
{
    flm::q4nx::host_kv_zero(this->kv_caches, this->_aie2_kv_layout(), from, to);
}

kv_row_layout qwen3_asr_npu::Impl::_aie2_kv_layout() const
{
    kv_row_layout l;
    l.DK = desc.DK;
    l.DV = desc.DV;
    l.striped = false;
    l.k47 = 0;
    l.v03 = 0;
    l.v47 = 0;
    l.v_offset = this->V03_offset;
    return l;
}

int qwen3_asr_npu::Impl::_aie2_read_state(hybrid_engine_state& state, int kv_from)
{
    return flm::q4nx::host_kv_read(state, this->kv_caches, _aie2_kv_layout(), this->current_context_length, kv_from);
}

int qwen3_asr_npu::Impl::_aie2_write_state_kv(const hybrid_engine_state& state)
{
    this->_join_prefetch();
    this->prefetch_done.reset();
    this->npu_kept_rows = 0;
    this->stream_cache = stream_cache_t();
    return flm::q4nx::host_kv_write(state, this->kv_caches, _aie2_kv_layout(), this->MAX_L);
}

int qwen3_asr_npu::Impl::_aie2_write_state(const hybrid_engine_state& state)
{
    const int length = flm::q4nx::host_kv_write(state, this->kv_caches, _aie2_kv_layout(), this->MAX_L);
    if (length < 0) {
        header_print_r("FLM", "No valid state to write");
        return -1;
    }
    this->_join_prefetch();
    this->prefetch_done.reset();
    this->npu_kept_rows = 0;
    this->stream_cache = stream_cache_t();
    flm::q4nx::host_kv_zero(this->kv_caches, _aie2_kv_layout(), static_cast<size_t>(length), this->dirty_rows);
    this->dirty_rows = static_cast<size_t>(length);
    this->current_context_length = length;
    this->cpu_kv_length = -1;  // force _sync_cpu_kv_from_npu on next prefill
    if (this->cpu_decoder) {
        this->_sync_cpu_kv_from_npu(length);
    }
    return length;
}

void qwen3_asr_npu::Impl::_aie2_update_max_length(uint32_t MAX_L)
{
    if (MAX_L <= this->MAX_L || this->kv_caches.empty()) return;
    this->MAX_L = MAX_L;
    const size_t kv_elems = static_cast<size_t>(MAX_L) * (desc.DK + desc.DV);
    const size_t old_v_off = this->V03_offset;
    this->K03_offset = 0;
    this->V03_offset = static_cast<size_t>(MAX_L) * desc.DK;
    for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
        buffer<bf16> next(kv_elems);
        next.memset((bf16)0);
        const size_t copy_k = std::min(old_v_off, this->kv_caches[i].size());
        const size_t copy_v = (this->kv_caches[i].size() > old_v_off)
            ? std::min(this->kv_caches[i].size() - old_v_off, static_cast<size_t>(MAX_L) * desc.DV)
            : 0;
        if (copy_k > 0) {
            std::memcpy(next.data(), this->kv_caches[i].data(), copy_k * sizeof(bf16));
        }
        if (copy_v > 0) {
            std::memcpy(next.data() + this->V03_offset, this->kv_caches[i].data() + old_v_off, copy_v * sizeof(bf16));
        }
        this->kv_caches[i] = std::move(next);
    }
}

void qwen3_asr_npu::Impl::_aie2_flush_profile()
{
    if (!this->aie2 || !this->aie2->profile || !this->aie2->engine) return;
    const auto st = this->aie2->engine->stats_snapshot();
    if (st.calls > 0) {
        const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
        std::fprintf(stderr,
                     "[qwen3-asr-aie2-profile] npu_calls=%llu dispatches=%llu npu_ms=%.1f "
                     "(wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                     static_cast<unsigned long long>(st.calls),
                     static_cast<unsigned long long>(st.dispatches),
                     st.total_ms, st.wait_ms, st.prep_ms, gflops);
        std::fflush(stderr);
        this->aie2->engine->reset_stats();
    }
}

void qwen3_asr_npu::Impl::_aie2_register(const void* engine)
{
    if (!this->aie2) return;
    std::lock_guard<std::mutex> lock(g_qwen3_asr_live_mtx);
    g_qwen3_asr_live_flushers[engine] = [impl = this]() {
        if (impl) impl->_aie2_flush_profile();
    };
}

void qwen3_asr_npu::Impl::_aie2_unregister(const void* engine)
{
    std::lock_guard<std::mutex> lock(g_qwen3_asr_live_mtx);
    g_qwen3_asr_live_flushers.erase(engine);
}

extern "C" FLM_AIE2_EXPORT void qwen3_asr_npu_flush_profile(void* engine)
{
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_qwen3_asr_live_mtx);
    auto it = g_qwen3_asr_live_flushers.find(engine);
    if (it != g_qwen3_asr_live_flushers.end() && it->second) {
        it->second();
    }
}
