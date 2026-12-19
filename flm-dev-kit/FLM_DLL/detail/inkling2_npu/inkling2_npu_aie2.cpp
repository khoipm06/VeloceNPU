// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 hybrid adapter for inkling2_npu.

#include "inkling2_npu_aie2.hpp"

#include "inkling2_host.hpp"
#include "inkling2_vision.hpp"
#include "modules/aie2_q4mv_cache.hpp"
#include "npu_utils/npu_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

std::mutex g_inkling2_aie2_bridge_mtx;
flm::inkling2_aie2::Aie2Bridge* g_inkling2_aie2_active_bridge = nullptr;

inline flm::inkling2_aie2::Q4nxFmt to_aie2_fmt(inkling2_host::qfmt fmt) {
    switch (fmt) {
        case inkling2_host::qfmt::q4k: return flm::inkling2_aie2::Q4nxFmt::Q4K;
        case inkling2_host::qfmt::q41: return flm::inkling2_aie2::Q4nxFmt::Q41;
        case inkling2_host::qfmt::q80:
        default:                       return flm::inkling2_aie2::Q4nxFmt::Q80;
    }
}

void f32_to_bf16_vec(const float* src, uint16_t* dst, size_t n) {
#pragma omp parallel for schedule(static) if (n >= 16384)
    for (size_t i = 0; i < n; ++i) {
        dst[i] = flm::inkling2_aie2::f32_to_bf16_rne(src[i]);
    }
}

void bf16_to_f32_vec(const uint16_t* src, float* dst, size_t n) {
#pragma omp parallel for schedule(static) if (n >= 16384)
    for (size_t i = 0; i < n; ++i) {
        dst[i] = flm::inkling2_aie2::bf16_to_f32_scalar(src[i]);
    }
}

#if defined(__AVX512F__)
inline __m512 load_bf16_16(const uint16_t* p) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

inline float dot_f32_bf16(const float* a, const uint16_t* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), load_bf16_16(b + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) {
        s += a[i] * flm::inkling2_aie2::bf16_to_f32_scalar(b[i]);
    }
    return s;
}
#else
inline float dot_f32_bf16(const float* a, const uint16_t* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += a[i] * flm::inkling2_aie2::bf16_to_f32_scalar(b[i]);
    }
    return s;
}
#endif

/// \brief AIE2 mm_offload for inkling2_host::model: routes prompt/prefill projections & dense MoE experts
///        through Aie2Bridge's 16-core GemmEngine while leaving L < 16 decode/verify to AVX-512 host kernels.
class Aie2MmOffload final : public inkling2_host::mm_offload {
public:
    Aie2MmOffload(flm::inkling2_aie2::Aie2Bridge* bridge, const inkling2_host::weights* w)
        : bridge_(bridge), w_(w) {}

    void set_lane(int lane) override { cur_lane_ = (lane & 1); }

    bool attn_in(int il,
                 const float* xq,
                 const float* xk,
                 const float* xv,
                 int T,
                 float* Q,
                 float* K,
                 float* V,
                 float* R,
                 float* G,
                 inkling2_host::bf16_rows* view) override {
        using namespace inkling2_host;
        if ((T < 16 && (T != 1 || !view)) || !bridge_ || !bridge_->ready() || !w_) {
            return false;
        }
        const layer_weights& L = w_->layer[il];
        if (L.q.grouped || L.k.grouped || L.v.grouped || L.rel.grouped || L.gate.grouped) {
            return false;
        }

        LaneBuf& lb = lane_[cur_lane_ & 1];
        lb.xq_bf16.resize(static_cast<size_t>(T) * D);
        f32_to_bf16_vec(xq, lb.xq_bf16.data(), lb.xq_bf16.size());

        const uint16_t* xk_ptr = lb.xq_bf16.data();
        if (xk != xq) {
            lb.xk_bf16.resize(static_cast<size_t>(T) * D);
            f32_to_bf16_vec(xk, lb.xk_bf16.data(), lb.xk_bf16.size());
            xk_ptr = lb.xk_bf16.data();
        }
        const uint16_t* xv_ptr = lb.xq_bf16.data();
        if (xv == xk) {
            xv_ptr = xk_ptr;
        } else if (xv != xq) {
            lb.xv_bf16.resize(static_cast<size_t>(T) * D);
            f32_to_bf16_vec(xv, lb.xv_bf16.data(), lb.xv_bf16.size());
            xv_ptr = lb.xv_bf16.data();
        }

        lb.q.resize(static_cast<size_t>(T) * QD);
        lb.k.resize(static_cast<size_t>(T) * KVD);
        lb.v.resize(static_cast<size_t>(T) * KVD);
        lb.r.resize(static_cast<size_t>(T) * NH * NREL);
        lb.g.resize(static_cast<size_t>(T) * QD);

        auto run_mat = [&](const qmat& m, const uint16_t* x_ptr, uint16_t* y_ptr) -> bool {
            return bridge_->qmat_gemm_bf16(m.data, to_aie2_fmt(m.fmt), m.N, m.K, x_ptr, T, y_ptr);
        };
        if (T == 1) {
            bool accelerated = false;
            const auto project = [&](int slot, const qmat& w, const uint16_t* x, uint16_t* y) {
                if (run_mat(w, x, y)) {
                    view[slot] = {y, static_cast<size_t>(w.N)};
                    accelerated = true;
                }
            };
            project(0, L.q, lb.xq_bf16.data(), lb.q.data());
            project(1, L.k, xk_ptr, lb.k.data());
            project(2, L.v, xv_ptr, lb.v.data());
            project(3, L.rel, lb.xq_bf16.data(), lb.r.data());
            project(4, L.gate, lb.xq_bf16.data(), lb.g.data());
            return accelerated;
        }
        if (!run_mat(L.q, lb.xq_bf16.data(), lb.q.data()) ||
            !run_mat(L.k, xk_ptr, lb.k.data()) ||
            !run_mat(L.v, xv_ptr, lb.v.data()) ||
            !run_mat(L.rel, lb.xq_bf16.data(), lb.r.data()) ||
            !run_mat(L.gate, lb.xq_bf16.data(), lb.g.data())) {
            return false;
        }

        if (view != nullptr) {
            view[0] = {lb.q.data(), static_cast<size_t>(QD)};
            view[1] = {lb.k.data(), static_cast<size_t>(KVD)};
            view[2] = {lb.v.data(), static_cast<size_t>(KVD)};
            view[3] = {lb.r.data(), static_cast<size_t>(NH * NREL)};
            view[4] = {lb.g.data(), static_cast<size_t>(QD)};
        } else {
            bf16_to_f32_vec(lb.q.data(), Q, lb.q.size());
            bf16_to_f32_vec(lb.k.data(), K, lb.k.size());
            bf16_to_f32_vec(lb.v.data(), V, lb.v.size());
            bf16_to_f32_vec(lb.r.data(), R, lb.r.size());
            bf16_to_f32_vec(lb.g.data(), G, lb.g.size());
        }
        return true;
    }

    bool attn_out(int il, const float* O, int T, float* y, inkling2_host::bf16_rows* view) override {
        using namespace inkling2_host;
        if ((T < 16 && T != 1) || !bridge_ || !bridge_->ready() || !w_) {
            return false;
        }
        const layer_weights& L = w_->layer[il];
        if (L.o.grouped) {
            return false;
        }

        LaneBuf& lb = lane_[cur_lane_ & 1];
        lb.o_bf16.resize(static_cast<size_t>(T) * QD);
        f32_to_bf16_vec(O, lb.o_bf16.data(), lb.o_bf16.size());
        lb.y.resize(static_cast<size_t>(T) * D);
        if (!bridge_->qmat_gemm_bf16(L.o.data, to_aie2_fmt(L.o.fmt), L.o.N, L.o.K, lb.o_bf16.data(), T, lb.y.data())) {
            return false;
        }
        if (view != nullptr) {
            *view = {lb.y.data(), static_cast<size_t>(D)};
        } else {
            bf16_to_f32_vec(lb.y.data(), y, lb.y.size());
        }
        return true;
    }

    bool experts(int il,
                 const float* x,
                 int T,
                 const int* token_of,
                 const int* count,
                 const int* start,
                 const int* slot_of,
                 const float* wsel,
                 float* out) override {
        using namespace inkling2_host;
        if (T < 64 || !bridge_ || !bridge_->ready() || !w_) {
            return false;
        }
        const layer_weights& L = w_->layer[il];
        if (L.gate_up.grouped || L.down.grouped || L.gate_up.glu != 0) {
            return false;
        }

        bool any_npu_expert = false;
        for (int e = 0; e < NE; ++e) {
            if (count[e] >= 16) {
                any_npu_expert = true;
                break;
            }
        }
        if (!any_npu_expert) {
            return false;
        }

        const int M = T * TOPK;
        std::vector<float> Z(static_cast<size_t>(M) * D, 0.0f);
        std::vector<float> xe_f32;
        std::vector<uint16_t> xe_bf16, gu_bf16, hid_bf16, ze_bf16;

        for (int e = 0; e < NE; ++e) {
            const int n = count[e];
            if (n <= 0) continue;
            const int s0 = start[e];
            xe_f32.resize(static_cast<size_t>(n) * D);
            for (int r = 0; r < n; ++r) {
                std::memcpy(xe_f32.data() + static_cast<size_t>(r) * D,
                            x + static_cast<size_t>(token_of[s0 + r]) * D,
                            static_cast<size_t>(D) * sizeof(float));
            }
            if (n >= 16) {
                xe_bf16.resize(static_cast<size_t>(n) * D);
                f32_to_bf16_vec(xe_f32.data(), xe_bf16.data(), xe_bf16.size());
                gu_bf16.resize(static_cast<size_t>(n) * 2 * FF);
                const qmat gu = L.gate_up.rows(e * (2 * FF / QROWS), 2 * FF);
                const qmat dn = L.down.rows(e * (D / QROWS), D);
                bool ok = bridge_->qmat_gemm_bf16(gu.data, to_aie2_fmt(gu.fmt), gu.N, gu.K, xe_bf16.data(), n, gu_bf16.data());
                if (ok) {
                    hid_bf16.assign(static_cast<size_t>(n) * FF_PAD, 0);
#pragma omp parallel for schedule(static) if (n * FF >= 4096)
                    for (int r = 0; r < n; ++r) {
                        const uint16_t* g_row = gu_bf16.data() + static_cast<size_t>(r) * 2 * FF;
                        const uint16_t* u_row = g_row + FF;
                        uint16_t* h_row       = hid_bf16.data() + static_cast<size_t>(r) * FF_PAD;
                        for (int j = 0; j < FF; ++j) {
                            const float gv = flm::inkling2_aie2::bf16_to_f32_scalar(g_row[j]);
                            const float uv = flm::inkling2_aie2::bf16_to_f32_scalar(u_row[j]);
                            h_row[j] = flm::inkling2_aie2::f32_to_bf16_rne(flm::inkling2_aie2::situ_scalar(gv, uv));
                        }
                    }
                    ze_bf16.resize(static_cast<size_t>(n) * D);
                    ok = bridge_->qmat_gemm_bf16(dn.data, to_aie2_fmt(dn.fmt), dn.N, dn.K, hid_bf16.data(), n, ze_bf16.data());
                    if (ok) {
                        bf16_to_f32_vec(ze_bf16.data(), Z.data() + static_cast<size_t>(s0) * D, ze_bf16.size());
                        continue;
                    }
                }
            }
            // Sparse expert (n < 16) or fallback: reuse inkling2_host's AVX-512 expert_rows directly.
            inkling2_host::expert_rows(L, 1, &e, &n, xe_f32.data(), Z.data() + static_cast<size_t>(s0) * D);
        }

#pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            float* dst = out + static_cast<size_t>(t) * D;
            std::memset(dst, 0, static_cast<size_t>(D) * sizeof(float));
            for (int k = 0; k < TOPK; ++k) {
                const float w = wsel[static_cast<size_t>(t) * TOPK + k];
                const float* src = Z.data() + static_cast<size_t>(slot_of[static_cast<size_t>(t) * TOPK + k]) * D;
                for (int d = 0; d < D; ++d) {
                    dst[d] += w * src[d];
                }
            }
        }
        return true;
    }

private:
    struct LaneBuf {
        std::vector<uint16_t> xq_bf16, xk_bf16, xv_bf16, o_bf16;
        std::vector<uint16_t> q, k, v, r, g, y;
    };
    flm::inkling2_aie2::Aie2Bridge* bridge_ = nullptr;
    const inkling2_host::weights*   w_      = nullptr;
    std::array<LaneBuf, 2>          lane_;
    static inline thread_local int  cur_lane_ = 0;
};

/// \brief AIE2 vision accel sharing Aie2Bridge's 16-core GemmEngine (zero extra xclbins).
class Aie2VisionAccel final : public inkling2_vision::accel {
public:
    explicit Aie2VisionAccel(flm::inkling2_aie2::Aie2Bridge* bridge) : bridge_(bridge) {}

    void bind(const mat& patch,
              const std::vector<layer_mats>& layers,
              const mat& proj_in,
              const mat& proj_out) override {
        patch_    = store_mat(patch);
        proj_in_  = store_mat(proj_in);
        proj_out_ = store_mat(proj_out);
        layers_.resize(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            layers_[i].qkv = store_mat(layers[i].qkv);
            layers_[i].out = store_mat(layers[i].out);
            layers_[i].fc1 = store_mat(layers[i].fc1);
            layers_[i].fc2 = store_mat(layers[i].fc2);
        }
    }

    void embed(const float* patches, int T, float* y) override {
        run_mm(patch_, patches, T, y);
    }

    void attention(int layer, const float* h, int L, const float* cos, const float* sin, float* delta) override {
        using namespace inkling2_vision;
        const auto& ly = layers_[static_cast<size_t>(layer)];
        std::vector<float> qkv(static_cast<size_t>(L) * 3 * DIM);
        run_mm(ly.qkv, h, L, qkv.data());

        const int Lp = (L + 15) / 16 * 16;
        std::vector<float> kt(static_cast<size_t>(NHEAD) * HDIM * Lp, 0.0f);
        std::vector<float> vv(static_cast<size_t>(NHEAD) * L * HDIM, 0.0f);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < L; ++t) {
            float* q       = qkv.data() + static_cast<size_t>(t) * 3 * DIM;
            const float* c = cos + static_cast<size_t>(t) * (HDIM / 2);
            const float* s = sin + static_cast<size_t>(t) * (HDIM / 2);
            for (int hd = 0; hd < NHEAD; ++hd) {
                for (int part = 0; part < 2; ++part) {
                    float* v = q + part * DIM + hd * HDIM;
                    for (int i = 0; i < HDIM / 2; ++i) {
                        const float a = v[2 * i];
                        const float b = v[2 * i + 1];
                        v[2 * i]     = a * c[i] - b * s[i];
                        v[2 * i + 1] = b * c[i] + a * s[i];
                    }
                }
            }
            const float* k    = q + DIM;
            const float* vsrc = q + 2 * DIM;
            for (int hd = 0; hd < NHEAD; ++hd) {
                for (int d = 0; d < HDIM; ++d) {
                    kt[(static_cast<size_t>(hd) * HDIM + d) * Lp + t] = k[hd * HDIM + d];
                }
                std::memcpy(vv.data() + (static_cast<size_t>(hd) * L + t) * HDIM, vsrc + hd * HDIM, HDIM * sizeof(float));
            }
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(HDIM));
        std::vector<float> att(static_cast<size_t>(L) * DIM, 0.0f);
#pragma omp parallel
        {
            std::vector<float> sc(static_cast<size_t>(Lp));
#pragma omp for schedule(dynamic, 8)
            for (int ht = 0; ht < NHEAD * L; ++ht) {
                const int hd   = ht / L;
                const int t    = ht % L;
                const float* q = qkv.data() + static_cast<size_t>(t) * 3 * DIM + hd * HDIM;
                const float* K = kt.data() + static_cast<size_t>(hd) * HDIM * Lp;
                std::fill(sc.begin(), sc.end(), 0.0f);
                for (int d = 0; d < HDIM; ++d) {
                    const float qd = q[d] * scale;
                    const float* kd = K + static_cast<size_t>(d) * Lp;
#if defined(__AVX512F__)
                    const __m512 qv = _mm512_set1_ps(qd);
                    for (int j = 0; j < Lp; j += 16) {
                        _mm512_storeu_ps(&sc[j], _mm512_fmadd_ps(qv, _mm512_loadu_ps(kd + j), _mm512_loadu_ps(&sc[j])));
                    }
#else
                    for (int j = 0; j < L; ++j) sc[j] += qd * kd[j];
#endif
                }
                float mx = sc[0];
                for (int j = 1; j < L; ++j) mx = std::max(mx, sc[j]);
                flm::q4nx::gqa_softmax_inplace(sc.data(), L, mx);
                const float* V = vv.data() + static_cast<size_t>(hd) * L * HDIM;
                float* o = att.data() + static_cast<size_t>(t) * DIM + hd * HDIM;
#if defined(__AVX512F__)
                __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                for (int j = 0; j < L; ++j) {
                    const __m512 p = _mm512_set1_ps(sc[j]);
                    const float* v = V + static_cast<size_t>(j) * HDIM;
                    a0 = _mm512_fmadd_ps(p, _mm512_loadu_ps(v), a0);
                    a1 = _mm512_fmadd_ps(p, _mm512_loadu_ps(v + 16), a1);
                    a2 = _mm512_fmadd_ps(p, _mm512_loadu_ps(v + 32), a2);
                    a3 = _mm512_fmadd_ps(p, _mm512_loadu_ps(v + 48), a3);
                }
                _mm512_storeu_ps(o, a0);
                _mm512_storeu_ps(o + 16, a1);
                _mm512_storeu_ps(o + 32, a2);
                _mm512_storeu_ps(o + 48, a3);
#else
                std::memset(o, 0, HDIM * sizeof(float));
                for (int j = 0; j < L; ++j) {
                    const float p = sc[j];
                    const float* v = V + static_cast<size_t>(j) * HDIM;
                    for (int d = 0; d < HDIM; ++d) o[d] += p * v[d];
                }
#endif
            }
        }
        run_mm(ly.out, att.data(), L, delta);
    }

    void mlp(int layer, const float* h, int L, float* delta) override {
        using namespace inkling2_vision;
        const auto& ly = layers_[static_cast<size_t>(layer)];
        std::vector<float> ff(static_cast<size_t>(L) * FFN);
        run_mm(ly.fc1, h, L, ff.data());
#pragma omp parallel for schedule(static) if (L * FFN >= 4096)
        for (size_t i = 0; i < ff.size(); ++i) {
            ff[i] = flm::inkling2_aie2::gelu_erf_scalar(ff[i]);
        }
        run_mm(ly.fc2, ff.data(), L, delta);
    }

    void merge(const float* rows, int N, float* out) override {
        using namespace inkling2_vision;
        std::vector<float> m1(static_cast<size_t>(N) * MERGED);
        run_mm(proj_in_, rows, N, m1.data());
#pragma omp parallel for schedule(static) if (N * MERGED >= 4096)
        for (size_t i = 0; i < m1.size(); ++i) {
            m1[i] = flm::inkling2_aie2::gelu_erf_scalar(m1[i]);
        }
        run_mm(proj_out_, m1.data(), N, out);
    }

private:
    struct StoredMat {
        const uint16_t* tiles = nullptr;
        int N = 0, K = 0;
        std::vector<float> bias;
    };
    struct StoredLayer {
        StoredMat qkv, out, fc1, fc2;
    };

    static StoredMat store_mat(const mat& m) {
        StoredMat s;
        s.tiles = m.tiles;
        s.N     = m.N;
        s.K     = m.K;
        if (m.bias && m.N > 0) {
            s.bias.assign(m.bias, m.bias + m.N);
        }
        return s;
    }

    void run_mm(const StoredMat& m, const float* x, int M, float* y) {
        bridge_->vision_tile_gemm_f32(m.tiles, m.bias.empty() ? nullptr : m.bias.data(), m.N, m.K, x, M, y);
    }

    flm::inkling2_aie2::Aie2Bridge* bridge_ = nullptr;
    StoredMat patch_, proj_in_, proj_out_;
    std::vector<StoredLayer> layers_;
};

}  // namespace

namespace flm::inkling2_aie2 {

struct Aie2Bridge::Impl {
    flm::q4nx::Aie2LinearRunner runner;
    flm::q4nx::Q4MvWeightCache decode_weights;
    bool ok = false;
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n)
    : impl_(std::make_unique<Impl>()) {
#if !defined(_WIN32) && !defined(FLM_USE_HRX)
    if (npu && npu->get_device()) {
        impl_->ok = impl_->runner.init(npu, exec_path, "inkling2_npu", 96, max_k, max_n);
    }
#else
    (void)npu;
    (void)exec_path;
    (void)max_k;
    (void)max_n;
#endif
    std::lock_guard<std::mutex> lk(g_inkling2_aie2_bridge_mtx);
    g_inkling2_aie2_active_bridge = this;
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lk(g_inkling2_aie2_bridge_mtx);
    if (g_inkling2_aie2_active_bridge == this) {
        g_inkling2_aie2_active_bridge = nullptr;
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->ok;
}

bool Aie2Bridge::qmat_gemm_bf16(const uint8_t* data,
                                Q4nxFmt fmt,
                                int N,
                                int K,
                                const uint16_t* x_bf16,
                                int M,
                                uint16_t* y_bf16) {
    if (!impl_ || !data || !x_bf16 || !y_bf16 || N <= 0 || K <= 0) {
        return false;
    }
    if (M == 1) {
        return fmt == Q4nxFmt::Q4K && impl_->decode_weights.try_matvec(
            impl_->runner, y_bf16, x_bf16, data, N, K, 0, "inkling2_q4k",
            [&](uint8_t* dst) { return flm::aie2::repack_q4k_4736_to_q4mv_5120(dst, data, N, K); });
    }
    if (M < 16) return false;
    auto* eng = impl_->runner.gemm_engine();
    if (!eng || !eng->ready()) {
        return false;
    }
    return eng->gemm_bf16_tiled(
        M, K, N, x_bf16, K, y_bf16, N,
        flm::aie2::TileBFillerStrided(
            [data, fmt, N, K](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                dequant_inkling2_qmat_submatrix_bf16(data, fmt, N, K, dst, dst_stride, n0, k0, n_valid, k_valid);
            }));
}

void Aie2Bridge::vision_tile_gemm_f32(const uint16_t* tiles,
                                      const float* bias,
                                      int N,
                                      int K,
                                      const float* x_f32,
                                      int M,
                                      float* y_f32) {
    if (!tiles || !x_f32 || !y_f32 || M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    flm::aie2::GemmEngine* eng = impl_ ? impl_->runner.gemm_engine() : nullptr;
    if (eng && eng->ready() && M >= 16) {
        std::vector<uint16_t> x_bf16(static_cast<size_t>(M) * K);
        std::vector<uint16_t> y_bf16(static_cast<size_t>(M) * N);
        f32_to_bf16_vec(x_f32, x_bf16.data(), x_bf16.size());
        const bool ok = eng->gemm_bf16_tiled(
            M, K, N, x_bf16.data(), K, y_bf16.data(), N,
            flm::aie2::TileBFillerStrided(
                [tiles, N, K](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    unpack_inkling2_vision_tile_bf16(tiles, N, K, dst, dst_stride, n0, k0, n_valid, k_valid);
                }));
        if (ok) {
#pragma omp parallel for schedule(static) if (M * N >= 4096)
            for (int m = 0; m < M; ++m) {
                const uint16_t* yr = y_bf16.data() + static_cast<size_t>(m) * N;
                float* out_row     = y_f32 + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n) {
                    const float v = bf16_to_f32_scalar(yr[n]);
                    out_row[n] = bias ? (v + bias[n]) : v;
                }
            }
            return;
        }
    }

    // Host fallback for M < 16 or when GemmEngine is unavailable.
    const int nb = (N + kVisTileN - 1) / kVisTileN;
    const int kb = (K + kVisTileK - 1) / kVisTileK;
#pragma omp parallel for schedule(static) if (M * nb >= 8)
    for (int ib = 0; ib < nb; ++ib) {
        const int r1 = std::min(kVisTileN, N - ib * kVisTileN);
        for (int r = 0; r < r1; ++r) {
            const int n   = ib * kVisTileN + r;
            const float b = bias ? bias[n] : 0.0f;
            for (int m = 0; m < M; ++m) {
                float acc = b;
                const float* xr = x_f32 + static_cast<size_t>(m) * K;
                for (int k = 0; k < kb; ++k) {
                    const int kn = std::min(kVisTileK, K - k * kVisTileK);
                    if (kn <= 0) break;
                    const uint16_t* w = tiles + (static_cast<size_t>(ib) * kb + k) * kVisTileElem +
                                        static_cast<size_t>(r) * kVisTileK;
                    acc += dot_f32_bf16(xr + k * kVisTileK, w, kn);
                }
                y_f32[static_cast<size_t>(m) * N + n] = acc;
            }
        }
    }
}

void Aie2Bridge::flush_profile() {
    if (impl_ && impl_->ok) {
        impl_->runner.flush_profile();
    }
}

std::unique_ptr<inkling2_host::mm_offload> make_aie2_mm_offload(Aie2Bridge* bridge, const inkling2_host::weights* w) {
    return std::make_unique<Aie2MmOffload>(bridge, w);
}

std::unique_ptr<inkling2_vision::accel> make_aie2_vision_accel(Aie2Bridge* bridge) {
    return std::make_unique<Aie2VisionAccel>(bridge);
}

}  // namespace flm::inkling2_aie2

extern "C" void inkling2_npu_flush_profile() {
    std::lock_guard<std::mutex> lk(g_inkling2_aie2_bridge_mtx);
    if (g_inkling2_aie2_active_bridge) {
        g_inkling2_aie2_active_bridge->flush_profile();
    }
}
