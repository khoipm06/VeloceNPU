// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for minicpm_v_4_7_q80_npu (MiniCPM-V-4.7-1B-Q80).

#include "minicpm_v_4_7_q80_npu_aie2.hpp"

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "modules/aie2_q4nx_host.hpp"
#include "utils/debug_utils.hpp"

namespace {

std::mutex g_minicpm_v_q80_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_minicpm_v_q80_live_flushers;

int parse_env_int(const char* name, int def_val, int min_val, int max_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def_val;
    return static_cast<int>(std::clamp<long>(parsed, min_val, max_val));
}

class aie2_vision_mm_op final : public mcv_q80::vision::mm_op {
public:
    aie2_vision_mm_op(flm::aie2::GemmEngine* gemm, int vision_min)
        : gemm_(gemm), vision_min_(vision_min) {}

    void bind(const uint16_t* w, const uint16_t* bias,
              int K, int N, mcv_q80::vision::activation act) override {
        w_ = w;
        bias_ = bias;
        K_ = K;
        N_ = N;
        act_ = act;
        fallback_.bind(w, bias, K, N, act);
    }

    void run(const float* x, int M, float* y) override {
        if (!gemm_ || !gemm_->ready() || M < vision_min_ || K_ <= 0 || N_ <= 0) {
            fallback_.run(x, M, y);
            return;
        }
        const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(K_);
        const size_t y_elems = static_cast<size_t>(M) * static_cast<size_t>(N_);
        if (x_bf16_.size() < x_elems) x_bf16_.resize(x_elems);
        if (y_bf16_.size() < y_elems) y_bf16_.resize(y_elems);

        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static) if (x_elems >= 8192)
        for (int64_t i = 0; i < static_cast<int64_t>(x_elems); ++i) {
            x_bf16_[static_cast<size_t>(i)] = flm::q4nx::f2bf(x[static_cast<size_t>(i)]);
        }

        const uint16_t* w_ptr = w_;
        const int K = K_;
        const flm::aie2::TileBFillerStrided filler =
            [w_ptr, K](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                flm::minicpm_v_q80_aie2::copy_vision_row_major_bf16_tile(
                    w_ptr, K, dst, dst_stride, n0, k0, n_valid, k_valid);
            };
        if (!gemm_->gemm_bf16_tiled(M, K_, N_, x_bf16_.data(), K_, y_bf16_.data(), N_, filler)) {
            fallback_.run(x, M, y);
            return;
        }

        const uint16_t* bias = bias_;
        const int N = N_;
        const mcv_q80::vision::activation act = act_;
        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static) if (y_elems >= 8192)
        for (int m = 0; m < M; ++m) {
            const uint16_t* yr = y_bf16_.data() + static_cast<size_t>(m) * N;
            float* out = y + static_cast<size_t>(m) * N;
            for (int n = 0; n < N; ++n) {
                float v = flm::q4nx::bf2f(yr[n]);
                if (bias) v += flm::q4nx::bf2f(bias[n]);
                out[n] = mcv_q80::vision::apply_activation(v, act);
            }
        }
    }

    int K() const override { return K_; }
    int N() const override { return N_; }
    const char* backend() const override { return (gemm_ && gemm_->ready()) ? "aie2-gemm" : "cpu"; }

private:
    flm::aie2::GemmEngine* gemm_ = nullptr;
    int vision_min_ = 16;
    const uint16_t* w_ = nullptr;
    const uint16_t* bias_ = nullptr;
    int K_ = 0;
    int N_ = 0;
    mcv_q80::vision::activation act_ = mcv_q80::vision::activation::none;
    mcv_q80::vision::cpu_mm_op fallback_;
    std::vector<uint16_t> x_bf16_;
    std::vector<uint16_t> y_bf16_;
};

class aie2_vision_op_factory final : public mcv_q80::vision::op_factory {
public:
    aie2_vision_op_factory(flm::aie2::GemmEngine* gemm, int vision_min)
        : gemm_(gemm), vision_min_(vision_min) {}

    std::unique_ptr<mcv_q80::vision::mm_op> make_mm(const char*) override {
        return std::make_unique<aie2_vision_mm_op>(gemm_, vision_min_);
    }

    std::unique_ptr<mcv_q80::vision::attn_op> make_attn(const char*) override {
        return std::make_unique<mcv_q80::vision::cpu_attn_op>();
    }

    const char* name() const override {
        return (gemm_ && gemm_->ready()) ? "mm=aie2 attn=cpu bf16" : "cpu";
    }

private:
    flm::aie2::GemmEngine* gemm_ = nullptr;
    int vision_min_ = 16;
};

}  // namespace

namespace flm::minicpm_v_q80_aie2 {

struct Aie2Bridge::State {
    std::unique_ptr<flm::aie2::GemmEngine> gemm;
    int prefill_min = 16;
    int vision_min = 16;
    bool profile = false;
};

Aie2Bridge::~Aie2Bridge() = default;

std::unique_ptr<Aie2Bridge> Aie2Bridge::try_create(npu_xclbin_manager* npu_instance,
                                                   const std::string& exec_path) {
    if (npu_instance == nullptr || npu_instance->get_device_gen() != npu_device::device_npu1) {
        return nullptr;
    }
    auto bridge = std::unique_ptr<Aie2Bridge>(new Aie2Bridge());
    bridge->st_ = std::make_unique<State>();
    auto& s = *bridge->st_;
    if (const char* e = std::getenv("FLM_AIE2_PROFILE")) s.profile = (std::atoi(e) != 0);
    s.prefill_min = parse_env_int("FLM_AIE2_MINICPM_V_PREFILL_MIN", 16, 1, 4096);
    s.vision_min = parse_env_int("FLM_AIE2_MINICPM_V_VISION_MIN", 16, 1, 4096);
    const int max_overlays = parse_env_int("FLM_AIE2_MINICPM_V_MAX_OVERLAYS", 4, 1, 4);

    const bool host_only = [] {
        const char* e = std::getenv("FLM_AIE2_PREFILL");
        return e && std::strcmp(e, "host") == 0;
    }();
    if (!host_only) {
        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(exec_path);
        auto eng = std::make_unique<flm::aie2::GemmEngine>();
        if (eng->init(npu_instance->get_device(), overlay_dir, s.profile,
                      /*max_k=*/0, /*max_n=*/0, max_overlays, /*prefer_large_first=*/true)) {
            s.gemm = std::move(eng);
            header_print("FLM", "minicpm_v_4_7_q80_npu: AIE2 16-core BF16->FP32 GEMM (" << s.gemm->overlay_count()
                         << " overlays, prefill_min=" << s.prefill_min
                         << ", vision_min=" << s.vision_min << ")");
        } else {
            header_print("FLM", "minicpm_v_4_7_q80_npu: AIE2 overlays unavailable in " << overlay_dir << ", using AVX-512 host");
        }
    }
    return bridge;
}

std::unique_ptr<mcv_q80::vision::op_factory> Aie2Bridge::make_vision_op_factory() const {
    flm::aie2::GemmEngine* eng = (st_ && st_->gemm) ? st_->gemm.get() : nullptr;
    const int vmin = st_ ? st_->vision_min : 16;
    return std::make_unique<aie2_vision_op_factory>(eng, vmin);
}

bool Aie2Bridge::dequant_mm(uint16_t* y,
                            int ldy,
                            const uint8_t* w,
                            const uint16_t* x,
                            int ldx,
                            int L,
                            int K,
                            int N,
                            int vblocks,
                            int streams) const {
    if (!st_ || !st_->gemm || !st_->gemm->ready()) return false;
    if (L < st_->prefill_min || K <= 0 || N <= 0) return false;

    const flm::aie2::TileBFillerStrided filler =
        [w, K, vblocks, streams](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
            dequant_q80_submatrix_bf16(
                w, K, vblocks, streams, dst, dst_stride, n0, k0, n_valid, k_valid);
        };
    return st_->gemm->gemm_bf16_tiled(L, K, N, x, ldx, y, ldy, filler);
}

void Aie2Bridge::flush_profile() const {
    if (!st_ || !st_->profile || !st_->gemm) return;
    const auto st = st_->gemm->stats_snapshot();
    if (st.calls > 0) {
        const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
        std::fprintf(stderr,
                     "[minicpm-v-q80-aie2-profile] npu_calls=%llu dispatches=%llu npu_ms=%.1f "
                     "(wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                     static_cast<unsigned long long>(st.calls),
                     static_cast<unsigned long long>(st.dispatches),
                     st.total_ms,
                     st.wait_ms,
                     st.prep_ms,
                     gflops);
        std::fflush(stderr);
        st_->gemm->reset_stats();
    }
}

void Aie2Bridge::register_engine(const void* engine) const {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_minicpm_v_q80_live_mtx);
    g_minicpm_v_q80_live_flushers[engine] = [bridge = this]() {
        if (bridge) bridge->flush_profile();
    };
}

void Aie2Bridge::unregister_engine(const void* engine) {
    std::lock_guard<std::mutex> lock(g_minicpm_v_q80_live_mtx);
    g_minicpm_v_q80_live_flushers.erase(engine);
}

}  // namespace flm::minicpm_v_q80_aie2

extern "C" FLM_AIE2_EXPORT void minicpm_v_4_7_q80_npu_flush_profile(void* engine) {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_minicpm_v_q80_live_mtx);
    auto it = g_minicpm_v_q80_live_flushers.find(engine);
    if (it != g_minicpm_v_q80_live_flushers.end() && it->second) {
        it->second();
    }
}
