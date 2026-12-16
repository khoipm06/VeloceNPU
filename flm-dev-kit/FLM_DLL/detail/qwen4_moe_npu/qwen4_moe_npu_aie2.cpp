// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512/VNNI hybrid adapter for qwen4_moe_npu.

#include "qwen4_moe_npu_aie2.hpp"

#include "modules/aie2_gemm.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "npu_utils/npu_utils.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace flm::qwen4_moe_aie2 {

namespace {

std::mutex g_registry_mtx;
std::vector<Aie2Bridge*> g_live_bridges;

int parse_env_int(const char* name, int fallback, int lo, int hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s) return fallback;
    return static_cast<int>(std::clamp<long>(v, lo, hi));
}

inline __m512 load_bf16_as_f32_512(const uint16_t* p) {
    const __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m512i v32 = _mm512_cvtepu16_epi32(v16);
    return _mm512_castsi512_ps(_mm512_slli_epi32(v32, 16));
}

inline __m256i f32_to_bf16_rne_512(__m512 v) {
#if defined(__AVX512BF16__)
    return reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(v));
#else
    const __m512i u   = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rnd = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    const __m512i shr = _mm512_srli_epi32(rnd, 16);
    const __mmask16 nan_mask = _mm512_cmpgt_epu32_mask(
        _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF)),
        _mm512_set1_epi32(0x7F800000));
    const __m512i nan_q = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x0040));
    const __m512i res   = _mm512_mask_blend_epi32(nan_mask, shr, nan_q);
    return _mm512_cvtepi32_epi16(res);
#endif
}

inline float bf16_dot_bf16(const uint16_t* a, const uint16_t* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(load_bf16_as_f32_512(a + i), load_bf16_as_f32_512(b + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += flm::q4nx::bf2f(a[i]) * flm::q4nx::bf2f(b[i]);
    return s;
}

inline float silu_f32(float x) {
    const float c = std::clamp(x, -80.0f, 80.0f);
    return x / (1.0f + std::exp(-c));
}

inline float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

void f32_to_bf16_rows(uint16_t* dst, const float* src, int rows, int cols) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (rows >= 8)
    for (int r = 0; r < rows; ++r) {
        const float* sr = src + static_cast<size_t>(r) * cols;
        uint16_t* dr    = dst + static_cast<size_t>(r) * cols;
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + c), f32_to_bf16_rne_512(_mm512_loadu_ps(sr + c)));
        }
        for (; c < cols; ++c) dr[c] = flm::q4nx::f2bf(sr[c]);
    }
}

void bf16_to_f32_rows(float* dst, int ldy, const uint16_t* src, int rows, int cols) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (rows >= 8)
    for (int r = 0; r < rows; ++r) {
        const uint16_t* sr = src + static_cast<size_t>(r) * cols;
        float* dr          = dst + static_cast<size_t>(r) * ldy;
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            _mm512_storeu_ps(dr + c, load_bf16_as_f32_512(sr + c));
        }
        for (; c < cols; ++c) dr[c] = flm::q4nx::bf2f(sr[c]);
    }
}

void apply_vision_bias_gelu(uint16_t* y, const uint16_t* bias, int M, int N_pad, int N_real, bool do_gelu) {
    const int threads = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static) if (M >= 4)
    for (int m = 0; m < M; ++m) {
        uint16_t* row = y + static_cast<size_t>(m) * N_pad;
        if (do_gelu) {
            for (int n = 0; n < N_real; ++n) {
                row[n] = flm::q4nx::f2bf(gelu_tanh_f32(flm::q4nx::bf2f(row[n]) + flm::q4nx::bf2f(bias[n])));
            }
        } else {
            int n = 0;
            for (; n + 16 <= N_real; n += 16) {
                const __m512 v = _mm512_add_ps(load_bf16_as_f32_512(row + n), load_bf16_as_f32_512(bias + n));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + n), f32_to_bf16_rne_512(v));
            }
            for (; n < N_real; ++n) {
                row[n] = flm::q4nx::f2bf(flm::q4nx::bf2f(row[n]) + flm::q4nx::bf2f(bias[n]));
            }
        }
        if (N_pad > N_real) {
            std::memset(row + N_real, 0, static_cast<size_t>(N_pad - N_real) * sizeof(uint16_t));
        }
    }
}

void vision_host_blocked_matmul(uint16_t* y,
                                const uint16_t* x,
                                const uint16_t* w_blocked,
                                int M,
                                int K_pad,
                                int N_pad,
                                int tile_n,
                                int tile_k) {
    const int n_blocks = N_pad / tile_n;
    const int k_blocks = K_pad / tile_k;
    const int threads  = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int m = 0; m < M; ++m) {
        const uint16_t* xm = x + static_cast<size_t>(m) * K_pad;
        uint16_t* ym       = y + static_cast<size_t>(m) * N_pad;
        for (int rb = 0; rb < n_blocks; ++rb) {
            for (int rr = 0; rr < tile_n; ++rr) {
                float acc = 0.0f;
                for (int cb = 0; cb < k_blocks; ++cb) {
                    const uint16_t* w_row =
                        w_blocked + (static_cast<size_t>(rb) * k_blocks + cb) * tile_n * tile_k +
                        static_cast<size_t>(rr) * tile_k;
                    acc += bf16_dot_bf16(xm + cb * tile_k, w_row, tile_k);
                }
                ym[rb * tile_n + rr] = flm::q4nx::f2bf(acc);
            }
        }
    }
}

}  // namespace

struct Aie2Bridge::Impl {
    std::unique_ptr<flm::aie2::GemmEngine> gemm;
    std::vector<uint16_t> x_bf16;
    std::vector<uint16_t> y_bf16;
    int prefill_min = 16;
    int vision_min  = 16;
    bool profile    = false;
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n)
    : impl_(std::make_unique<Impl>()) {
    impl_->prefill_min = parse_env_int("VELOCE_QWEN4_MOE_AIE2_PREFILL_MIN", 16, 1, 65536);
    impl_->vision_min  = parse_env_int("VELOCE_QWEN4_MOE_AIE2_VISION_MIN", 16, 1, 65536);
    impl_->profile     = (std::getenv("VELOCE_AIE2_PROFILE") != nullptr) ||
                         (std::getenv("VELOCE_QWEN4_MOE_AIE2_PROFILE") != nullptr);

    if (npu && npu->get_device()) {
        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(exec_path);
        auto engine                   = std::make_unique<flm::aie2::GemmEngine>();
        if (engine->init(npu->get_device(), overlay_dir, /*verbose=*/false, max_k, max_n)) {
            impl_->gemm = std::move(engine);
        }
    }

    std::lock_guard<std::mutex> lock(g_registry_mtx);
    g_live_bridges.push_back(this);
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lock(g_registry_mtx);
    auto it = std::find(g_live_bridges.begin(), g_live_bridges.end(), this);
    if (it != g_live_bridges.end()) {
        g_live_bridges.erase(it);
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->gemm && impl_->gemm->ready();
}

void Aie2Bridge::qmat_mm(const q4m::qmat& w, const float* x, int T, float* y, int ldy) {
    if (T <= 0 || w.N <= 0 || w.K <= 0) return;

    if (impl_ && impl_->gemm && impl_->gemm->ready() && T >= impl_->prefill_min) {
        const size_t x_elems = static_cast<size_t>(T) * static_cast<size_t>(w.K);
        const size_t y_elems = static_cast<size_t>(T) * static_cast<size_t>(w.N);
        if (impl_->x_bf16.size() < x_elems) impl_->x_bf16.resize(x_elems);
        if (impl_->y_bf16.size() < y_elems) impl_->y_bf16.resize(y_elems);

        f32_to_bf16_rows(impl_->x_bf16.data(), x, T, w.K);

        const bool is_q4k   = (w.fmt == q4m::qfmt::q4k);
        const uint8_t* base = w.data;
        const int K         = w.K;
        const int N         = w.N;
        const flm::aie2::TileBFillerStrided filler =
            [base, K, N, is_q4k](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                dequant_q4m_qmat_submatrix_bf16(base, K, N, is_q4k, dst, dst_stride, n0, k0, n_valid, k_valid);
            };
        if (impl_->gemm->gemm_bf16_tiled(
                T, K, N, impl_->x_bf16.data(), K, impl_->y_bf16.data(), N, filler)) {
            bf16_to_f32_rows(y, ldy, impl_->y_bf16.data(), T, N);
            return;
        }
    }

    q4m::qmm_host(w, x, T, y, ldy);
}

void Aie2Bridge::vision_mm(bf16* y,
                           const bf16* x,
                           const bf16* w_with_bias,
                           int M,
                           int K_pad,
                           int N_pad,
                           int N_real,
                           int tile_n,
                           int tile_k,
                           bool do_gelu) {
    if (M <= 0 || K_pad <= 0 || N_pad <= 0) return;
    auto* y_u16           = reinterpret_cast<uint16_t*>(y);
    const auto* x_u16     = reinterpret_cast<const uint16_t*>(x);
    const auto* bias      = reinterpret_cast<const uint16_t*>(w_with_bias);
    const auto* w_blocked = bias + N_pad;

    bool ok = false;
    if (impl_ && impl_->gemm && impl_->gemm->ready() && M >= impl_->vision_min) {
        const flm::aie2::TileBFillerStrided filler =
            [w_blocked, N_pad, K_pad, tile_n, tile_k](
                uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                unpack_vision_blocked_bf16_tile(
                    w_blocked, N_pad, K_pad, tile_n, tile_k, dst, dst_stride, n0, k0, n_valid, k_valid);
            };
        ok = impl_->gemm->gemm_bf16_tiled(M, K_pad, N_pad, x_u16, K_pad, y_u16, N_pad, filler);
    }
    if (!ok) {
        vision_host_blocked_matmul(y_u16, x_u16, w_blocked, M, K_pad, N_pad, tile_n, tile_k);
    }
    apply_vision_bias_gelu(y_u16, bias, M, N_pad, N_real, do_gelu);
}

void Aie2Bridge::vision_mha(bf16* out,
                            const bf16* qkv,
                            const std::vector<int>& cu_seqlens,
                            int num_heads,
                            int head_dim,
                            int H_real,
                            int H_pad) {
    const int stride_qkv = 3 * H_pad;
    const float scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int num_segs   = static_cast<int>(cu_seqlens.size()) - 1;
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

    auto* out_u16       = reinterpret_cast<uint16_t*>(out);
    const auto* qkv_u16 = reinterpret_cast<const uint16_t*>(qkv);
    const int threads   = flm::q4nx::host_threads();

    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> scores;
        std::vector<float> acc(static_cast<size_t>(head_dim));
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
            const int s0  = tasks[static_cast<size_t>(ti)].s0;
            const int s1  = tasks[static_cast<size_t>(ti)].s1;
            const int h   = tasks[static_cast<size_t>(ti)].h;
            const int len = s1 - s0;
            if (static_cast<int>(scores.size()) < len) scores.resize(static_cast<size_t>(len));

            for (int qi = 0; qi < len; ++qi) {
                const uint16_t* qh = qkv_u16 + static_cast<size_t>(s0 + qi) * stride_qkv + static_cast<size_t>(h) * head_dim;
                float mx = bf16_dot_bf16(qh, qkv_u16 + static_cast<size_t>(s0) * stride_qkv + H_real + static_cast<size_t>(h) * head_dim, head_dim) * scale;
                scores[0] = mx;
                for (int ki = 1; ki < len; ++ki) {
                    const uint16_t* kh = qkv_u16 + static_cast<size_t>(s0 + ki) * stride_qkv + H_real + static_cast<size_t>(h) * head_dim;
                    const float sc = bf16_dot_bf16(qh, kh, head_dim) * scale;
                    scores[static_cast<size_t>(ki)] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (int ki = 0; ki < len; ++ki) {
                    const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
                    scores[static_cast<size_t>(ki)] = e;
                    sum += e;
                }
                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int ki = 0; ki < len; ++ki) {
                    const float p = scores[static_cast<size_t>(ki)] * inv;
                    if (p == 0.0f) continue;
                    const uint16_t* vh = qkv_u16 + static_cast<size_t>(s0 + ki) * stride_qkv + 2 * H_real + static_cast<size_t>(h) * head_dim;
                    const __m512 vp = _mm512_set1_ps(p);
                    int d = 0;
                    for (; d + 16 <= head_dim; d += 16) {
                        _mm512_storeu_ps(acc.data() + d, _mm512_fmadd_ps(vp, load_bf16_as_f32_512(vh + d), _mm512_loadu_ps(acc.data() + d)));
                    }
                    for (; d < head_dim; ++d) acc[d] += p * flm::q4nx::bf2f(vh[d]);
                }
                uint16_t* oh = out_u16 + static_cast<size_t>(s0 + qi) * H_pad + static_cast<size_t>(h) * head_dim;
                for (int d = 0; d < head_dim; ++d) oh[d] = flm::q4nx::f2bf(acc[static_cast<size_t>(d)]);
            }
        }
    }

    if (H_pad > H_real && !cu_seqlens.empty()) {
        const int total_seq = cu_seqlens.back();
        for (int s = 0; s < total_seq; ++s) {
            std::memset(out_u16 + static_cast<size_t>(s) * H_pad + H_real, 0,
                        static_cast<size_t>(H_pad - H_real) * sizeof(uint16_t));
        }
    }
}

void Aie2Bridge::flush_profile() {
    if (!impl_ || !impl_->profile || !impl_->gemm) return;
    const auto st = impl_->gemm->stats_snapshot();
    if (st.calls == 0) return;
    const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
    std::fprintf(stderr,
                 "[qwen4-moe-aie2-profile] npu_calls=%llu dispatches=%llu npu_ms=%.1f "
                 "(wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                 static_cast<unsigned long long>(st.calls),
                 static_cast<unsigned long long>(st.dispatches),
                 st.total_ms, st.wait_ms, st.prep_ms, gflops);
    std::fflush(stderr);
    impl_->gemm->reset_stats();
}

// =============================================================================
// Aie2MmBackend
// =============================================================================

Aie2MmBackend::Aie2MmBackend(Aie2Bridge& bridge, const q4m::weights& w)
    : bridge_(bridge), w_(w) {}

void Aie2MmBackend::hc(int il, int mixer, const float* xn, int T, float* gate) {
    const q4m::hc_mixer& m = (mixer == 2 || il >= q4m::NL)
                                 ? w_.hc_head
                                 : (mixer == 0 ? w_.layer[il].hc_attn : w_.layer[il].hc_ffn);
    std::vector<float> lo(static_cast<size_t>(T) * q4m::HC_RANK);
    bridge_.qmat_mm(m.down, xn, T, lo.data(), q4m::HC_RANK);
    for (float& v : lo) {
        v = silu_f32(v / static_cast<float>(q4m::HC));
    }
    bridge_.qmat_mm(m.up, lo.data(), T, gate, q4m::HCD);
}

void Aie2MmBackend::in_proj(int il, const float* x, int T, float* y) {
    const q4m::layer_weights& L = w_.layer[il];
    if (q4m::is_attn(il)) {
        bridge_.qmat_mm(L.q, x, T, y, q4m::IN_ATTN);
        bridge_.qmat_mm(L.k, x, T, y + 2 * q4m::QD, q4m::IN_ATTN);
        bridge_.qmat_mm(L.v, x, T, y + 2 * q4m::QD + q4m::KVD, q4m::IN_ATTN);
    } else {
        bridge_.qmat_mm(L.qkv, x, T, y, q4m::IN_GDN);
        bridge_.qmat_mm(L.z, x, T, y + q4m::GCONV_CH, q4m::IN_GDN);
        bridge_.qmat_mm(L.alpha, x, T, y + q4m::GCONV_CH + q4m::GVD, q4m::IN_GDN);
        bridge_.qmat_mm(L.beta, x, T, y + q4m::GCONV_CH + q4m::GVD + q4m::GV_H, q4m::IN_GDN);
    }
}

void Aie2MmBackend::out_proj(int il, const float* o, int T, float* out) {
    const q4m::layer_weights& L = w_.layer[il];
    bridge_.qmat_mm(q4m::is_attn(il) ? L.o : L.ssm_out, o, T, out, q4m::D);
}

void Aie2MmBackend::moe(int il,
                        const float* x,
                        int T,
                        const int* top,
                        const float* topw,
                        const float* sgate,
                        float* out) {
    const q4m::layer_weights& L = w_.layer[il];
    const int threads           = flm::q4nx::host_threads();

    // Shared expert (Q8_0): 16-core AIE2 GEMM for T >= prefill_min
    std::vector<float> sg(static_cast<size_t>(T) * q4m::SFF);
    std::vector<float> su(static_cast<size_t>(T) * q4m::SFF);
    std::vector<float> sd(static_cast<size_t>(T) * q4m::D);
    bridge_.qmat_mm(L.sh_gate, x, T, sg.data(), q4m::SFF);
    bridge_.qmat_mm(L.sh_up, x, T, su.data(), q4m::SFF);
    for (size_t i = 0; i < sg.size(); ++i) {
        sg[i] = silu_f32(sg[i]) * su[i];
    }
    bridge_.qmat_mm(L.sh_down, sg.data(), T, sd.data(), q4m::D);

    // Pre-quantized VNNI host-MoE path (qwen4-lowmem:35b-a3b)
    if (L.host_moe.valid()) {
        std::vector<float> routed(static_cast<size_t>(T) * q4m::D);
        q4m::vnni::eval_host_moe_batch(
            routed.data(), x, top, topw, L.host_moe, T, q4m::D, q4m::FF, q4m::NE, q4m::TOPK);
        #pragma omp parallel for num_threads(threads) schedule(static) if (T >= 4)
        for (int t = 0; t < T; ++t) {
            float* ot       = out + static_cast<size_t>(t) * q4m::D;
            const float* st = sd.data() + static_cast<size_t>(t) * q4m::D;
            const float* rt = routed.data() + static_cast<size_t>(t) * q4m::D;
            const float sgv = sgate[t];
            for (int d = 0; d < q4m::D; ++d) {
                ot[d] = sgv * st[d] + rt[d];
            }
        }
        return;
    }

    // Standard Q4_K routed experts grouped by expert ID
    std::vector<int> first(q4m::NE + 1, 0);
    std::vector<int> slot(static_cast<size_t>(T) * q4m::TOPK);
    for (int i = 0; i < T * q4m::TOPK; ++i) first[top[i] + 1]++;
    for (int e = 0; e < q4m::NE; ++e) first[e + 1] += first[e];
    {
        std::vector<int> fill(first.begin(), first.end() - 1);
        for (int i = 0; i < T * q4m::TOPK; ++i) slot[i] = fill[top[i]]++;
    }

    const int R = T * q4m::TOPK;
    std::vector<float> xe(static_cast<size_t>(R) * q4m::D);
    std::vector<float> g(static_cast<size_t>(R) * q4m::FF);
    std::vector<float> u(static_cast<size_t>(R) * q4m::FF);
    std::vector<float> dn(static_cast<size_t>(R) * q4m::D);

    #pragma omp parallel for num_threads(threads) schedule(static) if (R >= 16)
    for (int i = 0; i < R; ++i) {
        std::memcpy(xe.data() + static_cast<size_t>(slot[i]) * q4m::D,
                    x + static_cast<size_t>(i / q4m::TOPK) * q4m::D,
                    static_cast<size_t>(q4m::D) * sizeof(float));
    }

    for (int e = 0; e < q4m::NE; ++e) {
        const int n = first[e + 1] - first[e];
        if (n <= 0) continue;
        const size_t r0 = static_cast<size_t>(first[e]);
        bridge_.qmat_mm(L.gate_exps.rows(e * q4m::FF / q4m::QROWS, q4m::FF),
                        xe.data() + r0 * q4m::D, n, g.data() + r0 * q4m::FF, q4m::FF);
        bridge_.qmat_mm(L.up_exps.rows(e * q4m::FF / q4m::QROWS, q4m::FF),
                        xe.data() + r0 * q4m::D, n, u.data() + r0 * q4m::FF, q4m::FF);
        float* gr       = g.data() + r0 * q4m::FF;
        const float* ur = u.data() + r0 * q4m::FF;
        const size_t sz = static_cast<size_t>(n) * q4m::FF;
        for (size_t i = 0; i < sz; ++i) {
            gr[i] = silu_f32(gr[i]) * ur[i];
        }
        bridge_.qmat_mm(L.down_exps.rows(e * q4m::D / q4m::QROWS, q4m::D),
                        gr, n, dn.data() + r0 * q4m::D, q4m::D);
    }

    #pragma omp parallel for num_threads(threads) schedule(static) if (T >= 4)
    for (int t = 0; t < T; ++t) {
        float* ot       = out + static_cast<size_t>(t) * q4m::D;
        const float* st = sd.data() + static_cast<size_t>(t) * q4m::D;
        const float sgv = sgate[t];
        for (int d = 0; d < q4m::D; ++d) {
            ot[d] = sgv * st[d];
        }
        for (int k = 0; k < q4m::TOPK; ++k) {
            const float w_k = topw[t * q4m::TOPK + k];
            const float* dt = dn.data() + static_cast<size_t>(slot[t * q4m::TOPK + k]) * q4m::D;
            for (int d = 0; d < q4m::D; ++d) {
                ot[d] += w_k * dt[d];
            }
        }
    }
}

}  // namespace flm::qwen4_moe_aie2

extern "C" void qwen4_moe_npu_flush_profile() {
    std::lock_guard<std::mutex> lock(flm::qwen4_moe_aie2::g_registry_mtx);
    for (auto* bridge : flm::qwen4_moe_aie2::g_live_bridges) {
        if (bridge) bridge->flush_profile();
    }
}
