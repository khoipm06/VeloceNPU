// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM adapter for minicpm_ocr_npu (MiniCPM-OCR-1.0).

#include "minicpm_ocr_npu_aie2.hpp"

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

std::mutex g_minicpm_ocr_live_mtx;
std::unordered_map<const void*, std::function<void()>> g_minicpm_ocr_live_flushers;

int parse_env_int(const char* name, int def_val, int min_val, int max_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def_val;
    return static_cast<int>(std::clamp<long>(parsed, min_val, max_val));
}

class aie2_vision_mm_op final : public mco::vision::mm_op {
public:
    aie2_vision_mm_op(flm::aie2::GemmEngine* gemm, int vision_min)
        : gemm_(gemm), vision_min_(vision_min) {}

    void bind(const uint16_t* w, const uint16_t* bias,
              int K, int N, mco::vision::activation act) override {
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
                flm::minicpm_ocr_aie2::copy_vision_row_major_bf16_tile(
                    w_ptr, K, dst, dst_stride, n0, k0, n_valid, k_valid);
            };
        if (!gemm_->gemm_bf16_tiled(M, K_, N_, x_bf16_.data(), K_, y_bf16_.data(), N_, filler)) {
            fallback_.run(x, M, y);
            return;
        }

        const uint16_t* bias = bias_;
        const int N = N_;
        const mco::vision::activation act = act_;
        #pragma omp parallel for num_threads(flm::q4nx::host_threads()) schedule(static) if (y_elems >= 8192)
        for (int m = 0; m < M; ++m) {
            const uint16_t* yr = y_bf16_.data() + static_cast<size_t>(m) * N;
            float* out = y + static_cast<size_t>(m) * N;
            for (int n = 0; n < N; ++n) {
                float v = flm::q4nx::bf2f(yr[n]);
                if (bias) v += flm::q4nx::bf2f(bias[n]);
                out[n] = mco::vision::apply_activation(v, act);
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
    mco::vision::activation act_ = mco::vision::activation::none;
    mco::vision::cpu_mm_op fallback_;
    std::vector<uint16_t> x_bf16_;
    std::vector<uint16_t> y_bf16_;
};

class aie2_vision_op_factory final : public mco::vision::op_factory {
public:
    aie2_vision_op_factory(flm::aie2::GemmEngine* gemm, int vision_min)
        : gemm_(gemm), vision_min_(vision_min) {}

    std::unique_ptr<mco::vision::mm_op> make_mm(const char*) override {
        return std::make_unique<aie2_vision_mm_op>(gemm_, vision_min_);
    }

    std::unique_ptr<mco::vision::attn_op> make_attn(const char*) override {
        return std::make_unique<mco::vision::cpu_attn_op>();
    }

    const char* name() const override {
        return (gemm_ && gemm_->ready()) ? "mm=aie2 attn=cpu bf16" : "cpu";
    }

private:
    flm::aie2::GemmEngine* gemm_ = nullptr;
    int vision_min_ = 16;
};

}  // namespace

namespace flm::minicpm_ocr_aie2 {

struct Aie2Bridge::State {
    struct CachedQ4Mv {
        flm::aie2::Q4MvWeightBo bo;
        int K = 0;
        int N = 0;
        bool valid = false;
    };
    static constexpr size_t kMaxCacheBytes = 1536ull * 1024ull * 1024ull;

    // runner MUST precede q4mv_cache so Q4MvWeightBo handles destroy before XRT hw_context.
    mutable flm::q4nx::Aie2LinearRunner runner;
    mutable std::unordered_map<const uint8_t*, CachedQ4Mv> q4mv_cache;
    mutable size_t q4mv_cache_bytes = 0;
    int prefill_min = 16;
    int vision_min = 16;
    bool profile = false;

    const CachedQ4Mv* get_or_repack_q4k(const uint8_t* w, int K, int N, int vblocks, int streams) const {
        if (!w || !runner.decode_ready() || !flm::aie2::q4mv_supports_shape(N, K)) {
            return nullptr;
        }
        auto it = q4mv_cache.find(w);
        if (it != q4mv_cache.end()) {
            return (it->second.valid && it->second.K == K && it->second.N == N) ? &it->second : nullptr;
        }
        const uint64_t bytes = flm::aie2::q4mv_weight_bytes(N, K);
        if (bytes == 0 || q4mv_cache_bytes + bytes > kMaxCacheBytes) {
            return nullptr;
        }
        CachedQ4Mv entry;
        entry.bo = runner.alloc_weight_bo(static_cast<size_t>(bytes));
        if (!entry.bo.valid() ||
            !flm::aie2::repack_q4k_4736_to_q4mv_5120(entry.bo.ptr, w, N, K, vblocks, streams)) {
            return nullptr;
        }
        entry.bo.sync_to_device();
        entry.K = K;
        entry.N = N;
        entry.valid = true;
        q4mv_cache_bytes += static_cast<size_t>(bytes);
        auto [ins, ok] = q4mv_cache.emplace(w, std::move(entry));
        return ok ? &ins->second : nullptr;
    }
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
    s.prefill_min = parse_env_int("FLM_AIE2_MINICPM_OCR_PREFILL_MIN", 16, 1, 4096);
    s.vision_min = parse_env_int("FLM_AIE2_MINICPM_OCR_VISION_MIN", 16, 1, 4096);

    (void)s.runner.init(npu_instance, exec_path, "minicpm_ocr_npu",
                        s.prefill_min, /*max_k=*/0, /*max_n=*/0, nullptr, /*enable_decode_npu=*/true);
    return bridge;
}

std::unique_ptr<mco::vision::op_factory> Aie2Bridge::make_vision_op_factory() const {
    flm::aie2::GemmEngine* eng = st_ ? st_->runner.gemm_engine() : nullptr;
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
                            bool is_q80,
                            int vblocks,
                            int streams) const {
    if (!st_ || K <= 0 || N <= 0) return false;
    if (!is_q80 && L == 1) {
        if (const auto* cached = st_->get_or_repack_q4k(w, K, N, vblocks, streams)) {
            flm::q4nx::qmat qm{cached->bo.ptr, N, K, /*is_signed=*/false, /*vblocks=*/2, 0, 0};
            st_->runner.linear_bo(y, ldy, qm, cached->bo, 0, x, ldx, 1, "minicpm_ocr_q41");
            return true;
        }
        return false;
    }
    flm::aie2::GemmEngine* gemm = st_->runner.gemm_engine();
    if (!gemm || !gemm->ready() || L < st_->prefill_min) return false;

    const flm::aie2::TileBFillerStrided filler =
        [w, K, is_q80, vblocks, streams](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
            dequant_layout_submatrix_bf16(
                w, K, is_q80, vblocks, streams, dst, dst_stride, n0, k0, n_valid, k_valid);
        };
    return gemm->gemm_bf16_tiled(L, K, N, x, ldx, y, ldy, filler);
}

void Aie2Bridge::flush_profile() const {
    if (!st_) return;
    st_->runner.flush_profile();
}

void Aie2Bridge::register_engine(const void* engine) const {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_minicpm_ocr_live_mtx);
    g_minicpm_ocr_live_flushers[engine] = [bridge = this]() {
        if (bridge) bridge->flush_profile();
    };
}

void Aie2Bridge::unregister_engine(const void* engine) {
    std::lock_guard<std::mutex> lock(g_minicpm_ocr_live_mtx);
    g_minicpm_ocr_live_flushers.erase(engine);
}

}  // namespace flm::minicpm_ocr_aie2

extern "C" FLM_AIE2_EXPORT void minicpm_ocr_npu_flush_profile(void* engine) {
    if (!engine) return;
    std::lock_guard<std::mutex> lock(g_minicpm_ocr_live_mtx);
    auto it = g_minicpm_ocr_live_flushers.find(engine);
    if (it != g_minicpm_ocr_live_flushers.end() && it->second) {
        it->second();
    }
}
