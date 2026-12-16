// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + exact set/tree/sliding attention adapter
// for d1_npu (d1-omni:2b, d1:2b) and d1_lfm2 (d1:3b).

#include "d1_npu_aie2.hpp"

#include "modules/aie2_gemm.hpp"
#include "modules/aie2_q4nx_host.hpp"
#include "npu_utils/npu_utils.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace flm::d1_aie2 {

namespace {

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
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
}

inline float dot_bf16_avx512(const uint16_t* a, const uint16_t* b, uint32_t K) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    uint32_t k = 0;
    for (; k + 32U <= K; k += 32U) {
        acc0 = _mm512_fmadd_ps(load_bf16_as_f32_512(a + k), load_bf16_as_f32_512(b + k), acc0);
        acc1 = _mm512_fmadd_ps(load_bf16_as_f32_512(a + k + 16U), load_bf16_as_f32_512(b + k + 16U), acc1);
    }
    for (; k + 16U <= K; k += 16U) {
        acc0 = _mm512_fmadd_ps(load_bf16_as_f32_512(a + k), load_bf16_as_f32_512(b + k), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; k < K; ++k) {
        sum += bf16_to_f32(a[k]) * bf16_to_f32(b[k]);
    }
    return sum;
}

inline void host_gemm_bf16_tiled(uint32_t M,
                                 uint32_t K,
                                 uint32_t N,
                                 const uint16_t* x,
                                 uint16_t* y,
                                 const flm::aie2::TileBFillerStrided& filler) {
    const int nt = flm::q4nx::host_threads();
    constexpr uint32_t kNBlock = 64U;
    const uint32_t n_blocks = (N + kNBlock - 1U) / kNBlock;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int nb = 0; nb < static_cast<int>(n_blocks); ++nb) {
        const uint32_t n0 = static_cast<uint32_t>(nb) * kNBlock;
        const uint32_t nr = std::min(kNBlock, N - n0);
        std::vector<uint16_t> wtile(static_cast<size_t>(nr) * K);
        filler(wtile.data(), static_cast<int>(K), static_cast<int>(n0), 0, static_cast<int>(nr), static_cast<int>(K));
        for (uint32_t m = 0; m < M; ++m) {
            const uint16_t* xr = x + static_cast<size_t>(m) * K;
            uint16_t* yr = y + static_cast<size_t>(m) * N + n0;
            for (uint32_t r = 0; r < nr; ++r) {
                yr[r] = f32_to_bf16(dot_bf16_avx512(xr, wtile.data() + static_cast<size_t>(r) * K, K));
            }
        }
    }
}

inline void apply_post_op_rows(uint16_t* y,
                               uint32_t rows,
                               uint32_t Dout,
                               const float* bias,
                               int act) {
    const int nt = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(nt) schedule(static) if (rows >= 16U)
    for (int r = 0; r < static_cast<int>(rows); ++r) {
        uint16_t* yr = y + static_cast<size_t>(r) * Dout;
        if (act == 2) {
            for (uint32_t c = 0; c < Dout; ++c) {
                float v = bf16_to_f32(yr[c]) + (bias ? bias[c] : 0.0f);
                yr[c] = f32_to_bf16(gelu_tanh_f32(v));
            }
        } else if (bias) {
            uint32_t c = 0;
            for (; c + 16U <= Dout; c += 16U) {
                const __m512 v = _mm512_add_ps(load_bf16_as_f32_512(yr + c), _mm512_loadu_ps(bias + c));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(yr + c), f32_to_bf16_rne_512(v));
            }
            for (; c < Dout; ++c) {
                yr[c] = f32_to_bf16(bf16_to_f32(yr[c]) + bias[c]);
            }
        }
    }
}

inline void apply_swiglu_rows(uint16_t* out_bf16,
                              const uint16_t* up_bf16,
                              const uint16_t* gate_bf16,
                              uint32_t rows,
                              uint32_t I) {
    const int nt = flm::q4nx::host_threads();
    #pragma omp parallel for num_threads(nt) schedule(static) if (rows >= 8U)
    for (int r = 0; r < static_cast<int>(rows); ++r) {
        const uint16_t* ur = up_bf16 + static_cast<size_t>(r) * I;
        const uint16_t* gr = gate_bf16 + static_cast<size_t>(r) * I;
        uint16_t* dst = out_bf16 + static_cast<size_t>(r) * I;
        for (uint32_t c = 0; c < I; ++c) {
            const float g = bf16_to_f32(gr[c]);
            const float u = bf16_to_f32(ur[c]);
            const float silu = g / (1.0f + std::exp(-g));
            dst[c] = f32_to_bf16(silu * u);
        }
    }
}

}  // namespace

struct Aie2Bridge::Impl {
    std::unique_ptr<flm::aie2::GemmEngine> gemm;
    int prefill_min = 4;
    std::vector<uint16_t> x_scratch;
    std::vector<uint16_t> glu_up;
    std::vector<uint16_t> glu_gate;
    std::vector<float> bias_scratch;

    const uint16_t* prepare_x(const uint8_t* x_src, uint32_t rows, uint32_t Din, bool x_hid) {
        if (x_hid) {
            return reinterpret_cast<const uint16_t*>(x_src);
        }
        const size_t elems = static_cast<size_t>(rows) * Din;
        if (x_scratch.size() < elems) x_scratch.resize(elems);
        const int nt = flm::q4nx::host_threads();
        const uint32_t kt_n = Din / 8U;
        #pragma omp parallel for num_threads(nt) schedule(static) if (rows >= 16U)
        for (int r = 0; r < static_cast<int>(rows); ++r) {
            const uint32_t g = static_cast<uint32_t>(r) / 8U;
            const uint32_t rr = static_cast<uint32_t>(r) % 8U;
            const uint8_t* gbase = x_src + static_cast<size_t>(g) * kt_n * kBfpTileBytes;
            uint16_t* row_dst = x_scratch.data() + static_cast<size_t>(r) * Din;
            for (uint32_t kt = 0; kt < kt_n; ++kt) {
                const uint8_t* blk = gbase + static_cast<size_t>(kt) * kBfpTileBytes + static_cast<size_t>(rr) * 9U;
                float vals[8];
                unpack_bfp16_block8(blk, vals);
                for (uint32_t c = 0; c < 8U; ++c) {
                    row_dst[kt * 8U + c] = f32_to_bf16(vals[c]);
                }
            }
        }
        return x_scratch.data();
    }

    void run_gemm(uint32_t rows,
                  uint32_t Din,
                  uint32_t Dout,
                  const uint16_t* x,
                  uint16_t* y,
                  const flm::aie2::TileBFillerStrided& filler) {
        if (gemm && gemm->ready() && static_cast<int>(rows) >= prefill_min) {
            if (gemm->gemm_bf16_tiled(static_cast<int>(rows), static_cast<int>(Din), static_cast<int>(Dout),
                                      x, static_cast<int>(Din), y, static_cast<int>(Dout), filler)) {
                return;
            }
        }
        host_gemm_bf16_tiled(rows, Din, Dout, x, y, filler);
    }
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, uint32_t max_k, uint32_t max_n)
    : impl_(std::make_unique<Impl>()) {
    impl_->prefill_min = parse_env_int("VELOCE_D1_AIE2_PREFILL_MIN", 4, 1, 65536);
    if (npu && npu->get_device()) {
        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(exec_path);
        auto engine = std::make_unique<flm::aie2::GemmEngine>();
        if (engine->init(npu->get_device(), overlay_dir, /*verbose=*/false,
                         static_cast<int>(max_k), static_cast<int>(max_n))) {
            impl_->gemm = std::move(engine);
        }
    }
}

Aie2Bridge::~Aie2Bridge() = default;

void Aie2Bridge::mm_w16(void* y_dst,
                        const uint8_t* x_src,
                        const uint8_t* w_w16,
                        uint32_t rows,
                        uint32_t Din,
                        uint32_t Dout,
                        int act,
                        bool x_hid) {
    if (rows == 0U || Din == 0U || Dout == 0U) return;
    const uint16_t* x = impl_->prepare_x(x_src, rows, Din, x_hid);
    uint16_t* y = reinterpret_cast<uint16_t*>(y_dst);

    if (act == 5) {
        const uint32_t I = Dout / 2U;
        const size_t elems = static_cast<size_t>(rows) * I;
        if (impl_->glu_up.size() < elems) impl_->glu_up.resize(elems);
        if (impl_->glu_gate.size() < elems) impl_->glu_gate.resize(elems);
        const flm::aie2::TileBFillerStrided up_filler =
            [w_w16, Din](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                unpack_w16_submatrix_bf16(w_w16, Din, dst, dst_stride, n0, k0, n_valid, k_valid, 1);
            };
        const flm::aie2::TileBFillerStrided gate_filler =
            [w_w16, Din](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                unpack_w16_submatrix_bf16(w_w16, Din, dst, dst_stride, n0, k0, n_valid, k_valid, 2);
            };
        impl_->run_gemm(rows, Din, I, x, impl_->glu_up.data(), up_filler);
        impl_->run_gemm(rows, Din, I, x, impl_->glu_gate.data(), gate_filler);
        apply_swiglu_rows(y, impl_->glu_up.data(), impl_->glu_gate.data(), rows, I);
        return;
    }

    const flm::aie2::TileBFillerStrided filler =
        [w_w16, Din](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
            unpack_w16_submatrix_bf16(w_w16, Din, dst, dst_stride, n0, k0, n_valid, k_valid, 0);
        };
    impl_->run_gemm(rows, Din, Dout, x, y, filler);

    if (impl_->bias_scratch.size() < Dout) impl_->bias_scratch.resize(Dout);
    const bool has_bias = extract_w16_bias_f32(w_w16, Din, Dout, impl_->bias_scratch.data());
    if (has_bias || act == 2) {
        apply_post_op_rows(y, rows, Dout, has_bias ? impl_->bias_scratch.data() : nullptr, act);
    }
}

void Aie2Bridge::mm_q4k(void* y_dst,
                        const uint8_t* x_src,
                        const uint8_t* w_q4k,
                        uint32_t rows,
                        uint32_t Din,
                        uint32_t Dout,
                        int act,
                        bool x_hid) {
    if (rows == 0U || Din == 0U || Dout == 0U) return;
    const uint16_t* x = impl_->prepare_x(x_src, rows, Din, x_hid);
    uint16_t* y = reinterpret_cast<uint16_t*>(y_dst);

    if (act == 5) {
        const uint32_t I = Dout / 2U;
        const size_t elems = static_cast<size_t>(rows) * I;
        if (impl_->glu_up.size() < elems) impl_->glu_up.resize(elems);
        if (impl_->glu_gate.size() < elems) impl_->glu_gate.resize(elems);
        const flm::aie2::TileBFillerStrided up_filler =
            [w_q4k, Din](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                dequant_q4k_reordered_submatrix_bf16(w_q4k, Din, dst, dst_stride, n0, k0, n_valid, k_valid, 1);
            };
        const flm::aie2::TileBFillerStrided gate_filler =
            [w_q4k, Din](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                dequant_q4k_reordered_submatrix_bf16(w_q4k, Din, dst, dst_stride, n0, k0, n_valid, k_valid, 2);
            };
        impl_->run_gemm(rows, Din, I, x, impl_->glu_up.data(), up_filler);
        impl_->run_gemm(rows, Din, I, x, impl_->glu_gate.data(), gate_filler);
        apply_swiglu_rows(y, impl_->glu_up.data(), impl_->glu_gate.data(), rows, I);
        return;
    }

    const flm::aie2::TileBFillerStrided filler =
        [w_q4k, Din](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
            dequant_q4k_reordered_submatrix_bf16(w_q4k, Din, dst, dst_stride, n0, k0, n_valid, k_valid, 0);
        };
    impl_->run_gemm(rows, Din, Dout, x, y, filler);
}

void Aie2Bridge::attention(uint16_t* o,
                           const uint16_t* q,
                           const uint16_t* k,
                           const uint16_t* v,
                           int Lq,
                           int Lk,
                           const AttnMask& mask) {
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 4;
    constexpr int kDH = 128;
    constexpr int kGroup = kHeads / kKvHeads;
    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

    const int active_k = std::min(Lk, mask.n);
    const int active_q = (mask.has_set && mask.ng == 0) ? Lq : std::min(Lq, mask.n);
    const int nt = flm::q4nx::host_threads();

    #pragma omp parallel num_threads(nt)
    {
        static thread_local std::vector<float> scores;
        const size_t need_scores = static_cast<size_t>(std::max(1, active_k));
        if (scores.size() < need_scores) scores.resize(need_scores);
        #pragma omp for schedule(static)
        for (int qi = 0; qi < Lq; ++qi) {
            uint16_t* orow = o + static_cast<size_t>(qi) * kHeads * kDH;
            if (qi >= active_q) {
                std::memset(orow, 0, static_cast<size_t>(kHeads * kDH) * sizeof(uint16_t));
                continue;
            }
            const uint16_t* qrow = q + static_cast<size_t>(qi) * kHeads * kDH;

        for (int h = 0; h < kHeads; ++h) {
            const int kv_h = h / kGroup;
            const uint16_t* qh = qrow + static_cast<size_t>(h) * kDH;
            __m512 qv[8];
            for (int i = 0; i < 8; ++i) qv[i] = load_bf16_as_f32_512(qh + i * 16);

            float mx = -INFINITY;
            int count = 0;
            for (int ki = 0; ki < active_k; ++ki) {
                if (!d1_attn_allows(qi, ki, mask)) {
                    scores[static_cast<size_t>(ki)] = -INFINITY;
                    continue;
                }
                const uint16_t* kh = k + (static_cast<size_t>(ki) * kKvHeads + static_cast<size_t>(kv_h)) * kDH;
                __m512 s0 = _mm512_setzero_ps();
                __m512 s1 = _mm512_setzero_ps();
                for (int i = 0; i < 8; i += 2) {
                    s0 = _mm512_fmadd_ps(qv[i], load_bf16_as_f32_512(kh + i * 16), s0);
                    s1 = _mm512_fmadd_ps(qv[i + 1], load_bf16_as_f32_512(kh + (i + 1) * 16), s1);
                }
                const float s = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * kScale;
                scores[static_cast<size_t>(ki)] = s;
                if (s > mx) mx = s;
                ++count;
            }
            uint16_t* oh = orow + static_cast<size_t>(h) * kDH;
            if (count == 0 || !std::isfinite(mx)) {
                std::memset(oh, 0, static_cast<size_t>(kDH) * sizeof(uint16_t));
                continue;
            }
            float sum = 0.0f;
            for (int ki = 0; ki < active_k; ++ki) {
                if (scores[static_cast<size_t>(ki)] == -INFINITY) {
                    scores[static_cast<size_t>(ki)] = 0.0f;
                } else {
                    const float p = std::exp(scores[static_cast<size_t>(ki)] - mx);
                    scores[static_cast<size_t>(ki)] = p;
                    sum += p;
                }
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            __m512 acc[8];
            for (int i = 0; i < 8; ++i) acc[i] = _mm512_setzero_ps();
            for (int ki = 0; ki < active_k; ++ki) {
                const float p = scores[static_cast<size_t>(ki)] * inv_sum;
                if (p == 0.0f) continue;
                const __m512 pv = _mm512_set1_ps(p);
                const uint16_t* vh = v + (static_cast<size_t>(ki) * kKvHeads + static_cast<size_t>(kv_h)) * kDH;
                for (int i = 0; i < 8; ++i) {
                    acc[i] = _mm512_fmadd_ps(pv, load_bf16_as_f32_512(vh + i * 16), acc[i]);
                }
            }
            for (int i = 0; i < 8; ++i) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + i * 16), f32_to_bf16_rne_512(acc[i]));
            }
        }
        }
    }
}

}  // namespace flm::d1_aie2
