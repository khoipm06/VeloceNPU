// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM bridge for d1o_npu (D1-Omni-600M).

#include "d1o_npu_aie2.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>

#include "modules/aie2_gemm.hpp"
#include "npu_utils/npu_utils.hpp"

namespace {

std::mutex g_d1o_aie2_bridge_mtx;
flm::d1o_aie2::Aie2Bridge* g_d1o_aie2_active_bridge = nullptr;

bool d1o_aie2_profile_enabled() {
    const char* env = std::getenv("FLM_AIE2_PROFILE");
    return env && env[0] != '\0' && env[0] != '0';
}

std::string resolve_d1o_overlay_dir(const std::string& xclbin_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!xclbin_dir.empty()) {
        fs::path p(xclbin_dir);
        for (int up = 0; up <= 3; ++up) {
            const std::string found = flm::aie2::resolve_overlay_dir(p.string());
            if (!found.empty()) {
                return found;
            }
            if (!p.has_parent_path() || p == p.parent_path()) {
                break;
            }
            p = p.parent_path();
        }
    }
    return flm::aie2::resolve_overlay_dir("");
}

}  // namespace

namespace flm::d1o_aie2 {

struct Aie2Bridge::Impl {
    std::unique_ptr<flm::aie2::GemmEngine> engine;
    bool ok = false;
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* mgr, const std::string& xclbin_dir)
    : impl_(std::make_unique<Impl>()) {
#if !defined(_WIN32) && !defined(FLM_USE_HRX)
    if (mgr && mgr->get_device()) {
        const std::string overlay_dir = resolve_d1o_overlay_dir(xclbin_dir);
        if (!overlay_dir.empty()) {
            // D1-Omni-600M projections span K/N up to 4608 (trunk FFN) and 3072 (ViT MLP);
            // prioritize high-throughput 2048-wide overlays ahead of the 128x512x512 base tile.
            auto eng = std::make_unique<flm::aie2::GemmEngine>();
            if (eng->init(mgr->get_device(), overlay_dir, /*verbose=*/false,
                          /*max_k=*/4608, /*max_n=*/4608, /*max_overlays=*/0,
                          /*prefer_large_first=*/true)) {
                impl_->engine = std::move(eng);
                impl_->ok = true;
            }
        }
    }
#else
    (void)mgr;
    (void)xclbin_dir;
#endif
    std::lock_guard<std::mutex> lk(g_d1o_aie2_bridge_mtx);
    g_d1o_aie2_active_bridge = this;
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lk(g_d1o_aie2_bridge_mtx);
    if (g_d1o_aie2_active_bridge == this) {
        g_d1o_aie2_active_bridge = nullptr;
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->ok && impl_->engine && impl_->engine->ready();
}

bool Aie2Bridge::gemm_bf16(int M,
                           int K,
                           int N,
                           const uint16_t* X,
                           int ldx,
                           const uint16_t* B,
                           int ldb,
                           uint16_t* Y,
                           int ldy) {
    if (!ready()) {
        return false;
    }
    return impl_->engine->gemm_bf16(M, K, N, X, ldx, B, ldb, Y, ldy);
}

void Aie2Bridge::flush_profile() {
    if (!impl_ || !impl_->engine) {
        return;
    }
    const auto st = impl_->engine->stats();
    if (d1o_aie2_profile_enabled() && st.calls > 0) {
        const double gflops = (st.total_ms > 0.0) ? (st.total_flops / (st.total_ms * 1.0e6)) : 0.0;
        std::fprintf(stderr,
                     "[d1o_aie2] gemm calls=%llu dispatches=%llu total=%.2f ms (wait=%.2f prep=%.2f) %.1f GFLOP/s\n",
                     static_cast<unsigned long long>(st.calls),
                     static_cast<unsigned long long>(st.dispatches),
                     st.total_ms,
                     st.wait_ms,
                     st.prep_ms,
                     gflops);
    }
    impl_->engine->reset_stats();
}

}  // namespace flm::d1o_aie2

extern "C" {
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void d1o_npu_flush_profile(void) {
    std::lock_guard<std::mutex> lk(g_d1o_aie2_bridge_mtx);
    if (g_d1o_aie2_active_bridge) {
        g_d1o_aie2_active_bridge->flush_profile();
    }
}
}
