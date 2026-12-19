/// \file test_aie2_gemm.cpp
/// \brief Unit tests for flm::aie2::plan_gemm_tiles, BF16 RNE conversion, and live NPU1 silicon GEMM.

#include "modules/aie2_gemm.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace flm::aie2;

int g_failures = 0;

void check_true(bool cond, const std::string& label) {
    if (!cond) {
        std::cerr << "FAIL [" << label << "]\n";
        ++g_failures;
    }
}

void verify_exact_coverage(int M, int K, int N, const std::vector<OverlayShape>& overlays, const std::string& tag) {
    const auto jobs = plan_gemm_tiles(M, K, N, overlays);
    check_true(!jobs.empty(), tag + ": non-empty plan");
    if (jobs.empty()) {
        return;
    }

    // Check every (m, k_seg, n_seg) sub-region is covered exactly once using coordinate intervals.
    std::vector<int> k_cuts = {0, K};
    std::vector<int> n_cuts = {0, N};
    for (const auto& j : jobs) {
        check_true(j.overlay_idx >= 0 && j.overlay_idx < static_cast<int>(overlays.size()), tag + ": valid overlay_idx");
        const auto& ov = overlays[j.overlay_idx];
        check_true(j.m_valid > 0 && j.m_valid <= ov.M, tag + ": valid m_valid");
        check_true(j.m0 >= 0 && j.m0 + j.m_valid <= M, tag + ": valid m range");
        check_true(j.k_len == ov.K && j.k_valid > 0 && j.k_valid <= j.k_len && j.k0 >= 0 && j.k0 + j.k_valid <= K,
                   tag + ": valid k range");
        check_true(j.n_len == ov.N && j.n_valid > 0 && j.n_valid <= j.n_len && j.n0 >= 0 && j.n0 + j.n_valid <= N,
                   tag + ": valid n range");
        k_cuts.push_back(j.k0);
        k_cuts.push_back(j.k0 + j.k_valid);
        n_cuts.push_back(j.n0);
        n_cuts.push_back(j.n0 + j.n_valid);
    }
    std::sort(k_cuts.begin(), k_cuts.end());
    k_cuts.erase(std::unique(k_cuts.begin(), k_cuts.end()), k_cuts.end());
    std::sort(n_cuts.begin(), n_cuts.end());
    n_cuts.erase(std::unique(n_cuts.begin(), n_cuts.end()), n_cuts.end());

    const int kb = static_cast<int>(k_cuts.size()) - 1;
    const int nb = static_cast<int>(n_cuts.size()) - 1;
    std::vector<int> cover(static_cast<size_t>(M) * kb * nb, 0);
    for (const auto& j : jobs) {
        const int ki0 = static_cast<int>(std::lower_bound(k_cuts.begin(), k_cuts.end(), j.k0) - k_cuts.begin());
        const int ki1 = static_cast<int>(std::lower_bound(k_cuts.begin(), k_cuts.end(), j.k0 + j.k_valid) - k_cuts.begin());
        const int ni0 = static_cast<int>(std::lower_bound(n_cuts.begin(), n_cuts.end(), j.n0) - n_cuts.begin());
        const int ni1 = static_cast<int>(std::lower_bound(n_cuts.begin(), n_cuts.end(), j.n0 + j.n_valid) - n_cuts.begin());
        for (int m = j.m0; m < j.m0 + j.m_valid; ++m) {
            for (int k = ki0; k < ki1; ++k) {
                for (int n = ni0; n < ni1; ++n) {
                    cover[(static_cast<size_t>(m) * kb + k) * nb + n] += 1;
                }
            }
        }
    }

    bool all_once = true;
    for (int c : cover) {
        if (c != 1) {
            all_once = false;
            break;
        }
    }
    check_true(all_once, tag + ": every (m, k_seg, n_seg) covered exactly once");
}

void test_tile_planner() {
    const auto full_catalog = default_overlay_catalog();
    const std::vector<int> ms = {1, 63, 64, 128, 129, 200, 256, 300, 384, 512};
    const std::vector<std::pair<int, int>> kns = {
        {1, 1},
        {17, 33},
        {256, 2048},
        {500, 700},
        {512, 512},
        {768, 1152},
        {1152, 6912},
        {2048, 256},
        {2048, 512},
        {2048, 2048},
        {2048, 6144},
        {2048, 7680},
        {2048, 11008},
        {3072, 8192},
        {7680, 2048},
        {7680, 7680},
        {4096, 14336},
    };

    for (int m : ms) {
        for (const auto& [k, n] : kns) {
            const std::string tag = "full_" + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
            verify_exact_coverage(m, k, n, full_catalog, tag);
        }
    }

    // Graceful degradation: only base 128x512x512 overlay available (including arbitrary non-512 dims).
    const std::vector<OverlayShape> base_only = {full_catalog[0]};
    verify_exact_coverage(73, 2048, 7680, base_only, "base_only_73x2048x7680");
    verify_exact_coverage(256, 7680, 2048, base_only, "base_only_256x7680x2048");
    verify_exact_coverage(73, 500, 700, base_only, "base_only_73x500x700");
    verify_exact_coverage(128, 1152, 6912, base_only, "base_only_128x1152x6912");

    // Verify fast-path selection on full catalog: 256x2048x2048 must dispatch 1 job!
    const auto single_large = plan_gemm_tiles(256, 2048, 2048, full_catalog);
    check_true(single_large.size() == 1 && full_catalog[single_large[0].overlay_idx].M == 256 &&
                   full_catalog[single_large[0].overlay_idx].K == 2048 &&
                   full_catalog[single_large[0].overlay_idx].N == 2048,
               "256x2048x2048 picks 1x 256x2048x2048 overlay");

    // 128x2048x2048 must prefer 128x2048x2048 over 256x2048x2048!
    const auto single_128 = plan_gemm_tiles(128, 2048, 2048, full_catalog);
    check_true(single_128.size() == 1 && full_catalog[single_128[0].overlay_idx].M == 128,
               "128x2048x2048 picks 1x 128x2048x2048 overlay");

    // 256x7680x2048 (LFM3 down_proj) must stay on 4x 256x2048x2048 (avoiding 3x 256x512x2048
    // extra c_bo flushes and an XRT hw_context switch on the K=1536 tail).
    const auto lfm3_down = plan_gemm_tiles(256, 7680, 2048, full_catalog);
    check_true(lfm3_down.size() == 4, "256x7680x2048 dispatches 4 homogeneous 256x2048x2048 jobs");

    // 256x2560x2048 (K=2048+512) uses 1x 256x2048x2048 + 1x 256x512x2048 (2 jobs, no wasted 1536-K zero pad).
    const auto k2560_plan = plan_gemm_tiles(256, 2560, 2048, full_catalog);
    check_true(k2560_plan.size() == 2 &&
                   full_catalog[k2560_plan[0].overlay_idx].K == 2048 &&
                   full_catalog[k2560_plan[1].overlay_idx].K == 512 &&
                   full_catalog[k2560_plan[1].overlay_idx].N == 2048,
               "256x2560x2048 dispatches 1x 256x2048x2048 + 1x 256x512x2048");

    // Non-512-multiple fast paths: 256x2048x256 (Qwen2.5 k/v) uses 1x 256x2048x512 with n_valid=256.
    const auto qwen_kv = plan_gemm_tiles(256, 2048, 256, full_catalog);
    check_true(qwen_kv.size() == 1 && qwen_kv[0].k_valid == 2048 && qwen_kv[0].n_valid == 256 &&
                   qwen_kv[0].n_len == 512,
               "256x2048x256 dispatches 1x 256x2048x512 with n_valid=256");

    // 1024-wide blocks (Qwen3-0.6B) must avoid fragmenting into 8x 128x512x512 tiles.
    const auto qwen_small = plan_gemm_tiles(256, 1024, 3072, full_catalog);
    check_true(qwen_small.size() <= 4, "256x1024x3072 dispatches <= 4 jobs (no 128x512x512 fragmentation)");

    // Non-positive or empty inputs must return empty plans.
    check_true(plan_gemm_tiles(0, 2048, 2048, full_catalog).empty(), "reject M=0");
    check_true(plan_gemm_tiles(128, 0, 512, full_catalog).empty(), "reject K=0");
    check_true(plan_gemm_tiles(128, 512, 0, full_catalog).empty(), "reject N=0");
    check_true(plan_gemm_tiles(-4, 512, 512, full_catalog).empty(), "reject M<0");
    check_true(plan_gemm_tiles(128, 512, 512, {}).empty(), "reject empty overlays");

    // Overlay directory resolver finds shipped src/xclbins_aie2 from its parent directory.
    const std::filesystem::path xcl_dir(FLM_TEST_XCLBINS_AIE2_DIR);
    check_true(std::filesystem::equivalent(resolve_overlay_dir(xcl_dir.parent_path().string()), xcl_dir),
               "resolve_overlay_dir locates xclbins_aie2 from parent exec_path");

    // Shape-budgeted overlay selection (conserves amdxdna hw_context slots for co-loaded engines).
    {
        const auto all = select_overlays_for_dims(0, 0);
        check_true(all.size() == 5, "select_overlays_for_dims(0, 0) keeps all 5 overlays");
        // The first 4 entries (the default 4-overlay chat budget alongside Q4MatvecEngine) must
        // retain both 256x2048x512 (N-tail) and 256x512x2048 (K-tail) ahead of 128x2048x2048 so
        // K=1024 (Qwen3-0.6B) and K=2560 (Qwen3-4B/Gemma3-4B) projections avoid zero-padded K MACs.
        const std::vector<OverlayShape> budget4(all.begin(), all.begin() + 4);
        const auto qwen06_up = plan_gemm_tiles(256, 1024, 2048, budget4);
        check_true(qwen06_up.size() == 2 &&
                       budget4[qwen06_up[0].overlay_idx].K == 512 &&
                       budget4[qwen06_up[0].overlay_idx].N == 2048,
                   "4-overlay chat budget plans 256x1024x2048 as 2x 256x512x2048");
        const auto k2560_b4 = plan_gemm_tiles(256, 2560, 2048, budget4);
        check_true(k2560_b4.size() == 2 &&
                       budget4[k2560_b4[0].overlay_idx].K == 2048 &&
                       budget4[k2560_b4[1].overlay_idx].K == 512 &&
                       budget4[k2560_b4[1].overlay_idx].N == 2048,
                   "4-overlay chat budget plans 256x2560x2048 as 1x 256x2048x2048 + 1x 256x512x2048");
        const auto gemma_emb = select_overlays_for_dims(1152, 2304);
        check_true(gemma_emb.size() == 2 && gemma_emb[0].M == 128 && gemma_emb[0].K == 512 && gemma_emb[0].N == 512 &&
                       gemma_emb[1].M == 256 && gemma_emb[1].K == 512 && gemma_emb[1].N == 2048,
                   "select_overlays_for_dims(1152, 2304) selects 128x512x512 and 256x512x2048");
        const auto small_only = select_overlays_for_dims(512, 512);
        check_true(small_only.size() == 1 && small_only[0].K == 512 && small_only[0].N == 512,
                   "select_overlays_for_dims(512, 512) keeps only base overlay");
        const auto k_wide = select_overlays_for_dims(2048, 512);
        check_true(k_wide.size() == 2 && k_wide[1].K == 2048 && k_wide[1].N == 512,
                   "select_overlays_for_dims(2048, 512) selects base + 256x2048x512");
        verify_exact_coverage(575, 768, 1280, gemma_emb, "gemma_emb_budget_qkv");

        // Large-first priority order for single-slot large-M encoders (e.g. Whisper M=1500).
        const auto whisper_pref = select_overlays_for_dims(5120, 5120, true);
        check_true(whisper_pref.size() == 5 &&
                       whisper_pref.front().M == 256 && whisper_pref.front().K == 2048 && whisper_pref.front().N == 2048 &&
                       whisper_pref.back().M == 128 && whisper_pref.back().K == 512 && whisper_pref.back().N == 512,
                   "select_overlays_for_dims(5120, 5120, prefer_large_first=true) prioritizes 256x2048x2048 and keeps 128x512x512 fallback last");
        const auto small_pref = select_overlays_for_dims(512, 512, true);
        check_true(small_pref.size() == 1 && small_pref[0].M == 128 && small_pref[0].K == 512 && small_pref[0].N == 512,
                   "select_overlays_for_dims(512, 512, true) keeps single base overlay");

        const std::vector<OverlayShape> large_only = {whisper_pref.front()};
        verify_exact_coverage(1500, 1280, 5120, large_only, "whisper_1slot_fc1");
        verify_exact_coverage(1500, 5120, 1280, large_only, "whisper_1slot_fc2");
        verify_exact_coverage(3000, 384, 1280, large_only, "whisper_1slot_conv1");
        verify_exact_coverage(64, 1280, 1280, large_only, "whisper_1slot_short_m");

        // Multi-strip B-tile locality: 1500x1280x5120 on 256x2048x2048 has 6 M-strips x 3 N-tiles = 18 jobs,
        // and must group by (overlay_idx, k0, n0) so only 3 unique weight-tile loads occur instead of 18.
        const auto w_jobs = plan_gemm_tiles(1500, 1280, 5120, large_only);
        int b_transitions = 0;
        for (size_t i = 0; i < w_jobs.size(); ++i) {
            if (i == 0 ||
                std::tie(w_jobs[i].overlay_idx, w_jobs[i].k0, w_jobs[i].n0, w_jobs[i].k_valid, w_jobs[i].n_valid) !=
                std::tie(w_jobs[i - 1].overlay_idx, w_jobs[i - 1].k0, w_jobs[i - 1].n0, w_jobs[i - 1].k_valid, w_jobs[i - 1].n_valid)) {
                ++b_transitions;
            }
        }
        check_true(w_jobs.size() == 18 && b_transitions == 3,
                   "plan_gemm_tiles groups multi-strip B tiles (18 jobs -> 3 unique B loads)");

        // Uniform M=256 overlay selection across multi-strip partial tails (e.g. M=300 = 256+44,
        // M=2856 = 11*256+40) must NOT switch to 128-row overlays on the final strip, preserving
        // single-pass B-tile reuse and avoiding overlay hw_context switches.
        for (int m_partial : {276, 300, 339, 626, 2856}) {
            const auto p_jobs = plan_gemm_tiles(m_partial, 2048, 2048, full_catalog);
            int p_b_trans = 0;
            bool all_m256 = !p_jobs.empty();
            for (size_t i = 0; i < p_jobs.size(); ++i) {
                if (full_catalog[p_jobs[i].overlay_idx].M != 256) all_m256 = false;
                if (i == 0 ||
                    std::tie(p_jobs[i].overlay_idx, p_jobs[i].k0, p_jobs[i].n0, p_jobs[i].k_valid, p_jobs[i].n_valid) !=
                    std::tie(p_jobs[i - 1].overlay_idx, p_jobs[i - 1].k0, p_jobs[i - 1].n0, p_jobs[i - 1].k_valid, p_jobs[i - 1].n_valid)) {
                    ++p_b_trans;
                }
            }
            check_true(all_m256 && p_b_trans == 1,
                       "plan_gemm_tiles M=" + std::to_string(m_partial) + " keeps uniform M=256 overlay and 1 unique B load");
        }
    }
}

void test_bf16_conversion_and_accum() {
    std::vector<float> vals = {
        0.0f, -0.0f, 1.0f, -1.0f, 1.5f, -3.25f, 1e-38f, 3.38953139e38f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    // Add tie-to-even boundary cases.
    for (int i = 0; i < 64; ++i) {
        uint32_t bits = 0x3F800000u + (static_cast<uint32_t>(i) << 15);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        vals.push_back(f);
        vals.push_back(-f);
    }

    auto bf16_matches = [](uint16_t got, float v) {
        if (std::isnan(v)) {
            return (got & 0x7FFFu) > 0x7F80u;
        }
        const uint16_t ref = float_to_bf16_rne_scalar(v);
        if (got == ref) {
            return true;
        }
        // Per x86-64 AVX-512-BF16 ISA, VCVTNEPS2BF16/VCVTNE2PS2BF16 flushes FP32 subnormals to signed zero.
        if (std::fpclassify(v) == FP_SUBNORMAL) {
            uint32_t u = 0;
            std::memcpy(&u, &v, sizeof(u));
            return got == static_cast<uint16_t>((u >> 16) & 0x8000u);
        }
        return false;
    };

    for (int count : {0, 1, 7, 15, 16, 17, 31, 32, 33, static_cast<int>(vals.size())}) {
        std::vector<uint16_t> got(static_cast<size_t>(count), 0);
        convert_fp32_to_bf16_row(got.data(), vals.data(), count);
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            if (!bf16_matches(got[i], vals[i])) {
                ok = false;
            }
        }
        check_true(ok, "convert_fp32_to_bf16_row count=" + std::to_string(count));
    }

    std::vector<float> dst(37, 1.25f);
    std::vector<float> add(37, -0.5f);
    accum_fp32_row(dst.data(), add.data(), 37);
    bool acc_ok = true;
    for (float v : dst) {
        if (std::fabs(v - 0.75f) > 1e-6f) acc_ok = false;
    }
    check_true(acc_ok, "accum_fp32_row count=37");

    // Verify fused accum_and_convert_fp32_to_bf16_row exact bit parity across 32-wide, 16-wide, and tail.
    std::vector<float> acc_in(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        acc_in[i] = std::isfinite(vals[i]) ? (0.375f * static_cast<float>((static_cast<int>(i) % 7) - 3)) : 0.0f;
    }
    for (int count : {0, 1, 7, 15, 16, 17, 31, 32, 33, 53, static_cast<int>(vals.size())}) {
        std::vector<uint16_t> got(static_cast<size_t>(count), 0);
        accum_and_convert_fp32_to_bf16_row(got.data(), acc_in.data(), vals.data(), count);
        bool ok = true;
        for (int i = 0; i < count; ++i) {
            const float sum = acc_in[static_cast<size_t>(i)] + vals[static_cast<size_t>(i)];
            if (!bf16_matches(got[i], sum)) {
                ok = false;
            }
        }
        check_true(ok, "accum_and_convert_fp32_to_bf16_row count=" + std::to_string(count));
    }

    // Verify plan_k_tile_roles across single-K, multi-K (LFM3 w2 2856x7680x2048), arbitrary tail, and mixed-rect fallback.
    {
        const auto full_catalog = default_overlay_catalog();
        std::vector<KTileRole> roles;

        const auto single_k = plan_gemm_tiles(256, 2048, 2048, full_catalog);
        check_true(plan_k_tile_roles(single_k, 2048, roles), "plan_k_tile_roles single-K fused");
        bool all_direct = !roles.empty();
        for (KTileRole r : roles) {
            if (r != KTileRole::Direct) all_direct = false;
        }
        check_true(all_direct, "plan_k_tile_roles single-K all Direct");

        const auto w2_jobs = plan_gemm_tiles(2856, 7680, 2048, full_catalog);
        const bool w2_fused = plan_k_tile_roles(w2_jobs, 7680, roles);
        check_true(w2_fused && roles.size() == w2_jobs.size(), "plan_k_tile_roles LFM3 w2 2856x7680x2048 fused");
        int n_first = 0, n_mid = 0, n_last = 0;
        for (KTileRole r : roles) {
            if (r == KTileRole::First) ++n_first;
            else if (r == KTileRole::Middle) ++n_mid;
            else if (r == KTileRole::Last) ++n_last;
        }
        check_true(n_first > 0 && n_first == n_last && n_mid > 0,
                   "plan_k_tile_roles LFM3 w2 emits matched First/Middle/Last roles");

        const auto odd_same_n = plan_gemm_tiles(73, 5000, 512, full_catalog);
        check_true(plan_k_tile_roles(odd_same_n, 5000, roles), "plan_k_tile_roles odd 73x5000x512 fused");

        // 73x5000x700 stays homogeneous on 128x2048x2048 (fused zero-memset mode), while 73x4500x700
        // (K tail = 404 <= 512) splits N=700 as [0,700) on 128x2048x2048 vs [0,512)+[512,700) on
        // 128x512x512, so plan_k_tile_roles must detect the mismatched rectangles and safely fall back.
        const auto odd_73x5000 = plan_gemm_tiles(73, 5000, 700, full_catalog);
        check_true(plan_k_tile_roles(odd_73x5000, 5000, roles), "plan_k_tile_roles odd 73x5000x700 fused");
        const auto odd_mixed_n = plan_gemm_tiles(73, 4500, 700, full_catalog);
        check_true(!plan_k_tile_roles(odd_mixed_n, 4500, roles), "plan_k_tile_roles odd 73x4500x700 mixed-N legacy fallback");

        // Synthetic mismatched rectangle split across K must safely fall back to AccumLegacy.
        std::vector<TileJob> mixed = {
            {1, 0, 256, 0, 2048, 0, 2048, 2048, 2048},
            {0, 0, 128, 2048, 512, 0, 512, 512, 512},
        };
        check_true(!plan_k_tile_roles(mixed, 2560, roles), "plan_k_tile_roles mixed-rect falls back to legacy");
        check_true(roles.size() == 2 && roles[0] == KTileRole::AccumLegacy && roles[1] == KTileRole::AccumLegacy,
                   "plan_k_tile_roles mixed-rect marks all AccumLegacy");
    }
}

void test_shipped_overlays_present() {
    const std::filesystem::path dir(FLM_TEST_XCLBINS_AIE2_DIR);
    check_true(std::filesystem::is_directory(dir), "src/xclbins_aie2 directory exists");
    for (const auto& shape : default_overlay_catalog()) {
        const std::string stem = overlay_stem(shape);
        const auto xp = dir / (stem + ".xclbin");
        const auto bp = dir / (stem + ".bin");
        check_true(std::filesystem::exists(xp) && std::filesystem::file_size(xp) > 1024,
                   "overlay xclbin exists: " + stem);
        check_true(std::filesystem::exists(bp) && std::filesystem::file_size(bp) > 0 &&
                       (std::filesystem::file_size(bp) % 4) == 0,
                   "overlay bin valid: " + stem);
    }
}

void test_resolve_overlay_dir() {
    const std::filesystem::path shipped(FLM_TEST_XCLBINS_AIE2_DIR);
    const std::filesystem::path parent = shipped.parent_path();

    // Direct exec_path containing xclbins_aie2.
    check_true(std::filesystem::equivalent(resolve_overlay_dir(parent.string()), shipped),
               "resolve_overlay_dir direct exec_path");

#if !defined(_WIN32)
    struct ScopedEnv {
        const char* name;
        bool had = false;
        std::string old;
        explicit ScopedEnv(const char* n) : name(n) {
            if (const char* v = std::getenv(n)) {
                had = true;
                old = v;
            }
        }
        ~ScopedEnv() {
            if (had) setenv(name, old.c_str(), 1);
            else unsetenv(name);
        }
    } restore_env("FLM_XCLBIN_PATH");

    const auto empty_root = std::filesystem::temp_directory_path() / "flm_test_aie2_resolve_empty";
    std::error_code ec;
    std::filesystem::remove_all(empty_root, ec);
    std::filesystem::create_directories(empty_root / "xclbins", ec);

    // Direct FLM_XCLBIN_PATH pointing straight at xclbins_aie2 (with and without trailing slash).
    setenv("FLM_XCLBIN_PATH", shipped.string().c_str(), 1);
    check_true(std::filesystem::equivalent(resolve_overlay_dir(empty_root.string()), shipped),
               "resolve_overlay_dir FLM_XCLBIN_PATH direct xclbins_aie2");

    const std::string with_slash = shipped.string() + "/";
    setenv("FLM_XCLBIN_PATH", with_slash.c_str(), 1);
    check_true(std::filesystem::equivalent(resolve_overlay_dir(empty_root.string()), shipped),
               "resolve_overlay_dir FLM_XCLBIN_PATH trailing slash");

    // Parent FLM_XCLBIN_PATH containing xclbins_aie2.
    setenv("FLM_XCLBIN_PATH", parent.string().c_str(), 1);
    check_true(std::filesystem::equivalent(resolve_overlay_dir(empty_root.string()), shipped),
               "resolve_overlay_dir FLM_XCLBIN_PATH parent");

    // Unset FLM_XCLBIN_PATH on an unrelated exec_path lacking xclbins_aie2 returns direct fallback
    // (or exe-relative xclbins_aie2 if staged beside the test binary).
    unsetenv("FLM_XCLBIN_PATH");
    const std::string fallback = resolve_overlay_dir(empty_root.string());
    check_true(!fallback.empty() && std::filesystem::path(fallback).filename() == "xclbins_aie2",
               "resolve_overlay_dir fallback ends in xclbins_aie2");

    std::filesystem::remove_all(empty_root, ec);
#endif
}

void test_unavailable_projection_batch() {
    GemmEngine eng;
    const uint16_t x = 0x3F80;
    std::array<uint16_t, 2> output{0xBEEF, 0xBEEF};
    bool filled = false;
    const TileBFillerStrided fill = [&](uint16_t*, int, int, int, int, int) { filled = true; };
    const std::array<GemmEngine::Projection, 2> batch{{
        {1, &output[0], 1, fill}, {1, &output[1], 1, fill},
    }};
    check_true(!eng.gemm_bf16_tiled_batch(1, 1, &x, 1, batch), "batch rejects unavailable engine");
    check_true(!filled && output[0] == 0xBEEF && output[1] == 0xBEEF, "unavailable batch preserves outputs");
}

#if FLM_AIE2_HAS_XRT
int64_t read_npu_active_ms() {
    std::ifstream f("/sys/class/accel/accel0/device/power/runtime_active_time");
    int64_t v = -1;
    if (f >> v) return v;
    return -1;
}

void verify_silicon_shape(GemmEngine& eng, int M, int K, int N, int extra_ldx = 0, int extra_ldy = 0) {
    const int ldx = K + extra_ldx;
    const int ldy = N + extra_ldy;
    std::mt19937 rng(42 + M * 13 + K * 7 + N);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    std::vector<uint16_t> X(static_cast<size_t>(M) * ldx, 0x7E00);
    std::vector<uint16_t> B(static_cast<size_t>(N) * K, 0);
    const uint16_t kCanary = 0xBEEF;
    std::vector<uint16_t> Y(static_cast<size_t>(M) * ldy, kCanary);

    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < K; ++c) {
            X[static_cast<size_t>(r) * ldx + c] = float_to_bf16_rne_scalar(dist(rng));
        }
    }
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) {
            B[static_cast<size_t>(r) * K + c] = float_to_bf16_rne_scalar(dist(rng));
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = eng.gemm_bf16(M, K, N, X.data(), ldx, B.data(), K, Y.data(), ldy);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string tag = "silicon_" + std::to_string(M) + "x" + std::to_string(K) + "x" + std::to_string(N);
    check_true(ok, tag + ": gemm_bf16 returned true");
    if (!ok) return;

    // Verify stride padding was untouched.
    if (extra_ldy > 0) {
        bool canary_ok = true;
        for (int r = 0; r < M; ++r) {
            for (int c = N; c < ldy; ++c) {
                if (Y[static_cast<size_t>(r) * ldy + c] != kCanary) canary_ok = false;
            }
        }
        check_true(canary_ok, tag + ": ldy stride canary untouched");
    }

    // Spot-check up to 16 rows (all rows if M <= 16, strided otherwise) against exact FP32 reference.
    const int step = std::max(1, M / 16);
    double dot = 0.0, n_npu = 0.0, n_ref = 0.0;
    double max_abs = 0.0;
    size_t checked = 0, exact = 0;
    for (int r = 0; r < M; r += step) {
        for (int n = 0; n < N; ++n) {
            float ref_f = 0.0f;
            for (int k = 0; k < K; ++k) {
                ref_f += bf16_to_float_scalar(X[static_cast<size_t>(r) * ldx + k]) *
                         bf16_to_float_scalar(B[static_cast<size_t>(n) * K + k]);
            }
            const uint16_t ref_bf = float_to_bf16_rne_scalar(ref_f);
            const uint16_t npu_bf = Y[static_cast<size_t>(r) * ldy + n];
            const double a = static_cast<double>(bf16_to_float_scalar(npu_bf));
            const double b = static_cast<double>(bf16_to_float_scalar(ref_bf));
            dot += a * b;
            n_npu += a * a;
            n_ref += b * b;
            max_abs = std::max(max_abs, std::fabs(a - b));
            if (npu_bf == ref_bf) ++exact;
            ++checked;
        }
    }
    const double cosine = dot / (std::sqrt(n_npu * n_ref) + 1e-30);
    const double exact_pct = 100.0 * static_cast<double>(exact) / static_cast<double>(checked);
    const double gflops = (2.0 * M * K * N) / (ms * 1e-3) / 1e9;
    std::cout << "  " << tag << ": " << ms << " ms (" << gflops << " GFLOP/s), cosine="
              << cosine << ", max_abs=" << max_abs << ", bf16_exact=" << exact_pct << "%\n";
    check_true(cosine >= 0.99995, tag + ": cosine >= 0.99995");
    check_true(exact_pct >= 99.0, tag + ": bf16_exact >= 99.0%");
}

void verify_projection_batch(GemmEngine& eng, int M, int K, const std::array<int, 3>& widths) {
    const int ldx = K + 5;
    constexpr uint16_t canary = 0xBEEF;
    std::mt19937 rng(M + K);
    std::normal_distribution<float> sample(0.0f, 0.25f);
    std::vector<uint16_t> x(static_cast<size_t>(M) * ldx, canary);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) x[static_cast<size_t>(m) * ldx + k] = float_to_bf16_rne_scalar(sample(rng));
    }

    std::array<std::vector<uint16_t>, 3> weights, single, batched;
    std::array<GemmEngine::Projection, 3> batch;
    eng.reset_stats();
    for (size_t i = 0; i < widths.size(); ++i) {
        const int N = widths[i];
        const int stride = N + 7;
        auto& w = weights[i];
        w.resize(static_cast<size_t>(N) * K);
        for (auto& v : w) v = float_to_bf16_rne_scalar(sample(rng));
        single[i].resize(static_cast<size_t>(M) * stride, canary);
        batched[i] = single[i];
        const TileBFillerStrided fill = [&w, K](uint16_t* dst, int ld, int n, int k, int nv, int kv) {
            for (int r = 0; r < nv; ++r) {
                std::memcpy(dst + static_cast<size_t>(r) * ld, w.data() + static_cast<size_t>(n + r) * K + k,
                            static_cast<size_t>(kv) * sizeof(uint16_t));
            }
        };
        batch[i] = {N, batched[i].data(), stride, fill};
        check_true(eng.gemm_bf16_tiled(M, K, N, x.data(), ldx, single[i].data(), stride, fill),
                   "standalone projection");
    }
    const auto before = eng.stats_snapshot();
    eng.reset_stats();
    {
        auto shared = eng.share_input_a(x.data(), M, K, ldx);
        check_true(eng.gemm_bf16_tiled_batch(M, K, x.data(), ldx, batch), "multi-projection GEMM");
    }
    const auto after = eng.stats_snapshot();
    check_true(after.calls == 1 && after.dispatches == before.dispatches, "batch preserves tile count");
    check_true(after.overlay_batches < before.overlay_batches, "shared overlays use one pipeline");
    check_true(after.a_uploads < before.a_uploads, "batch reuses A uploads");

    for (size_t i = 0; i < widths.size(); ++i) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int m = 0; m < M; ++m) {
            const size_t row = static_cast<size_t>(m) * batch[i].stride;
            for (int n = 0; n < widths[i]; ++n) {
                const double a = bf16_to_float_scalar(single[i][row + n]);
                const double b = bf16_to_float_scalar(batched[i][row + n]);
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            for (int n = widths[i]; n < batch[i].stride; ++n) {
                check_true(batched[i][row + n] == canary, "batch preserves output stride padding");
            }
        }
        const double cosine = dot / std::sqrt(na * nb);
        std::printf("[aie2_gemm] batch %dx%dx%d: cosine=%.8f\n", M, K, widths[i], cosine);
        check_true(cosine >= 0.999999, "batch cosine against standalone projection");
    }
}

void test_live_silicon() {
    if (!std::filesystem::exists("/dev/accel/accel0")) {
        std::cout << "  [skip] /dev/accel/accel0 not present\n";
        return;
    }
    xrt::device dev(0);
    GemmEngine eng;
    const bool inited = eng.init(&dev, FLM_TEST_XCLBINS_AIE2_DIR, true);
    check_true(inited && eng.ready(), "GemmEngine::init succeeded on /dev/accel/accel0");
    if (!inited) return;
    std::cout << "Loaded " << eng.overlay_count() << " AIE2 GEMM overlays on /dev/accel/accel0\n";
    check_true(eng.overlay_count() == 5, "all 5 overlays loaded");

    const int64_t active_before = read_npu_active_ms();
    verify_projection_batch(eng, 256, 4096, {2048, 2048, 512});
    verify_projection_batch(eng, 261, 2311, {641, 517, 259});
    verify_silicon_shape(eng, 1, 1, 1, 7, 13);
    verify_silicon_shape(eng, 17, 300, 129, 11, 19);
    verify_silicon_shape(eng, 73, 500, 700, 16, 16);
    verify_silicon_shape(eng, 73, 2048, 512, 16, 16);
    verify_silicon_shape(eng, 128, 768, 1152, 8, 8);
    verify_silicon_shape(eng, 128, 2048, 6144);
    verify_silicon_shape(eng, 140, 1152, 6912);
    verify_silicon_shape(eng, 200, 7680, 2048);
    verify_silicon_shape(eng, 256, 2048, 256, 0, 16);
    verify_silicon_shape(eng, 256, 2048, 7680);
    verify_silicon_shape(eng, 256, 7680, 2048);
    verify_silicon_shape(eng, 256, 2048, 11008);
    verify_silicon_shape(eng, 384, 2048, 2048);
    const int64_t active_after = read_npu_active_ms();

    // Verify 5-arg legacy TileBFiller safely rejects non-512-aligned K or N without overrunning,
    // and produces bit-identical results on 512-aligned shapes dispatched onto padded K=2048 overlays.
    {
        std::vector<uint16_t> x(64 * 500, 0);
        std::vector<uint16_t> y(64 * 700, 0);
        bool called = false;
        const TileBFiller legacy = [&called](uint16_t*, int, int, int, int) { called = true; };
        check_true(!eng.gemm_bf16_tiled(64, 500, 512, x.data(), 500, y.data(), 512, legacy),
                   "legacy 5-arg TileBFiller rejects K%512!=0");
        check_true(!eng.gemm_bf16_tiled(64, 512, 700, x.data(), 512, y.data(), 700, legacy),
                   "legacy 5-arg TileBFiller rejects N%512!=0");
        check_true(!called, "legacy 5-arg TileBFiller never invoked on unaligned dims");

        std::mt19937 rng(777);
        std::normal_distribution<float> dist(0.0f, 0.35f);
        for (const auto& [M, K, N] : std::vector<std::tuple<int, int, int>>{
                 {256, 1024, 512},
                 {256, 1024, 1024},
                 {256, 1536, 512}}) {
            std::vector<uint16_t> xm(static_cast<size_t>(M) * K);
            std::vector<uint16_t> bm(static_cast<size_t>(N) * K);
            std::vector<uint16_t> y_dense(static_cast<size_t>(M) * N, 0);
            std::vector<uint16_t> y_legacy(static_cast<size_t>(M) * N, 0);
            for (auto& v : xm) v = float_to_bf16_rne_scalar(dist(rng));
            for (auto& v : bm) v = float_to_bf16_rne_scalar(dist(rng));

            const bool ok_dense = eng.gemm_bf16(M, K, N, xm.data(), K, bm.data(), K, y_dense.data(), N);
            const TileBFiller dense_5arg = [&bm, K](uint16_t* dst, int n0, int k0, int n_tile, int k_tile) {
                for (int r = 0; r < n_tile; ++r) {
                    std::memcpy(dst + static_cast<size_t>(r) * k_tile,
                                bm.data() + static_cast<size_t>(n0 + r) * K + k0,
                                static_cast<size_t>(k_tile) * sizeof(uint16_t));
                }
            };
            const bool ok_legacy = eng.gemm_bf16_tiled(M, K, N, xm.data(), K, y_legacy.data(), N, dense_5arg);
            const std::string tag = "legacy_5arg_" + std::to_string(M) + "x" + std::to_string(K) + "x" + std::to_string(N);
            check_true(ok_dense && ok_legacy && y_dense == y_legacy,
                       tag + ": 5-arg TileBFiller bit-exact vs gemm_bf16 on padded overlay");
        }
    }

    // Verify invalid leading dimensions are rejected before touching memory or launching NPU.
    {
        std::vector<uint16_t> small_x(128 * 512, 0);
        std::vector<uint16_t> small_b(512 * 512, 0);
        std::vector<uint16_t> small_y(128 * 512, 0);
        check_true(!eng.gemm_bf16(128, 512, 512, small_x.data(), 100, small_b.data(), 512, small_y.data(), 512),
                   "reject ldx < K");
        check_true(!eng.gemm_bf16(128, 512, 512, small_x.data(), 512, small_b.data(), 512, small_y.data(), 100),
                   "reject ldy < N");
        check_true(!eng.gemm_bf16(128, 512, 512, small_x.data(), 512, small_b.data(), 100, small_y.data(), 512),
                   "reject ldb < K");
    }

    // Verify concurrent multi-threaded callers serialize safely with exact outputs.
    {
        const std::vector<uint16_t> x1(128 * 512, float_to_bf16_rne_scalar(1.0f));
        const std::vector<uint16_t> b1(512 * 512, float_to_bf16_rne_scalar(0.25f));  // 512 * 0.25 = 128.0
        const std::vector<uint16_t> x2(128 * 512, float_to_bf16_rne_scalar(-2.0f));
        const std::vector<uint16_t> b2(512 * 512, float_to_bf16_rne_scalar(0.5f));   // 512 * -1.0 = -512.0
        std::atomic<int> conc_errors{0};
        auto worker = [&](const std::vector<uint16_t>& xw, const std::vector<uint16_t>& bw, float expected) {
            std::vector<uint16_t> yw(128 * 512, 0);
            for (int iter = 0; iter < 8; ++iter) {
                bool ok = false;
                try {
                    ok = eng.gemm_bf16(128, 512, 512, xw.data(), 512, bw.data(), 512, yw.data(), 512);
                } catch (...) {
                    conc_errors.fetch_add(1);
                    return;
                }
                if (!ok) {
                    conc_errors.fetch_add(1);
                    return;
                }
                for (size_t i = 0; i < yw.size(); i += 64) {
                    if (std::fabs(bf16_to_float_scalar(yw[i]) - expected) > 1.0f) {
                        conc_errors.fetch_add(1);
                        return;
                    }
                }
            }
        };
        std::thread t1(worker, std::cref(x1), std::cref(b1), 128.0f);
        std::thread t2(worker, std::cref(x2), std::cref(b2), -512.0f);
        std::atomic<bool> done{false};
        std::thread observer([&]() {
            while (!done.load(std::memory_order_relaxed)) {
                const auto shapes = eng.loaded_shapes();
                const auto st_a = eng.stats();
                const auto st_b = eng.stats_snapshot();
                if (shapes.size() != 5 || st_b.calls < st_a.calls) {
                    conc_errors.fetch_add(1);
                    return;
                }
            }
        });
        t1.join();
        t2.join();
        done.store(true, std::memory_order_relaxed);
        observer.join();
        check_true(conc_errors.load() == 0, "concurrent GemmEngine::gemm_bf16 and stats/loaded_shapes produces zero errors");
    }

    // Verify exception safety when TileBFiller throws mid-batch (while slot 0 is in flight on NPU).
    {
        constexpr int M = 128, K = 512, N = 4096;
        const auto jobs = plan_gemm_tiles(M, K, N, eng.loaded_shapes());
        check_true(jobs.size() >= 2 && jobs[0].overlay_idx == jobs[1].overlay_idx,
                   "filler exception test dispatches two tiles on one overlay");
        const std::vector<uint16_t> x(M * K, float_to_bf16_rne_scalar(0.5f));
        std::vector<uint16_t> y(M * N, 0);
        int calls = 0;
        bool caught = false;
        try {
            (void)eng.gemm_bf16_tiled(
                M, K, N, x.data(), K, y.data(), N,
                [&calls](uint16_t* dst, int, int, int n_tile, int k_tile) {
                    if (++calls == 2) {
                        throw std::runtime_error("injected mid-batch filler error");
                    }
                    std::fill_n(dst, static_cast<size_t>(n_tile) * k_tile, float_to_bf16_rne_scalar(0.25f));
                });
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check_true(caught, "injected mid-batch filler exception propagated");
        // Engine must recover cleanly after unwinding the in-flight run.
        verify_silicon_shape(eng, 128, 512, 512);
    }

    // Distinct slice contents detect dropped or aliased DMA ranges when a BO is reused.
    {
        constexpr int M = 128, K = 500, N = 480, group = 32;
        const std::vector<uint16_t> x(M * K, float_to_bf16_rne_scalar(0.5f));
        std::vector<uint16_t> y(M * N);
        for (int pass : {0, 1}) {
            const auto weight = [pass](int row) { return (row / group + 3 * pass) % 7 + 1; };
            const TileBFillerStrided fill = [&](uint16_t* dst, int stride, int n0, int, int rows, int cols) {
                for (int row = 0; row < rows; ++row) {
                    std::fill_n(dst + static_cast<size_t>(row) * stride, cols,
                                float_to_bf16_rne_scalar(static_cast<float>(weight(n0 + row))));
                }
            };
            const bool ok = eng.gemm_bf16_tiled(M, K, N, x.data(), K, y.data(), N, fill, group, 4);
            bool exact = ok;
            for (int row = 0; row < M; ++row) {
                for (int col = 0; col < N; ++col) {
                    exact &= y[row * N + col] == float_to_bf16_rne_scalar(0.5f * K * weight(col));
                }
            }
            check_true(exact, "partitioned weight upload matches BF16 reference after BO reuse");
        }
    }

    // Verify multi-strip A-BO pool + B-BO reuse: 1024x2048x4096 = 8 dispatches (4 M-strips x 2 N-tiles),
    // must invoke fill_b only twice (once per unique B tile), match FP32 reference, and never leak stale A or B across calls.
    {
        const int M = 1024, K = 2048, N = 4096;
        std::mt19937 rng(9911);
        std::normal_distribution<float> dist(0.0f, 0.3f);
        std::vector<uint16_t> X1(static_cast<size_t>(M) * K);
        std::vector<uint16_t> X2(static_cast<size_t>(M) * K);
        std::vector<uint16_t> B1(static_cast<size_t>(N) * K);
        std::vector<uint16_t> B2(static_cast<size_t>(N) * K);
        for (auto& v : X1) v = float_to_bf16_rne_scalar(dist(rng));
        for (auto& v : X2) v = float_to_bf16_rne_scalar(dist(rng));
        for (auto& v : B1) v = float_to_bf16_rne_scalar(dist(rng));
        for (auto& v : B2) v = float_to_bf16_rne_scalar(dist(rng));
        std::vector<uint16_t> Y1(static_cast<size_t>(M) * N, 0);
        std::vector<uint16_t> Y2(static_cast<size_t>(M) * N, 0);

        int fill_calls_1 = 0, fill_calls_2 = 0;
        const auto run_counting = [&](const std::vector<uint16_t>& X, const std::vector<uint16_t>& B,
                                      std::vector<uint16_t>& Y, int& counter) {
            return eng.gemm_bf16_tiled(
                M, K, N, X.data(), K, Y.data(), N,
                TileBFillerStrided([&B, &counter, K](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    ++counter;
                    for (int r = 0; r < n_valid; ++r) {
                        std::memcpy(dst + static_cast<size_t>(r) * dst_stride,
                                    B.data() + static_cast<size_t>(n0 + r) * K + k0,
                                    static_cast<size_t>(k_valid) * sizeof(uint16_t));
                    }
                }));
        };
        const bool ok1 = run_counting(X1, B1, Y1, fill_calls_1);
        const bool ok2 = run_counting(X2, B2, Y2, fill_calls_2);
        check_true(ok1 && ok2, "multi-strip A+B-reuse calls succeeded on silicon");
        check_true(fill_calls_1 == 2 && fill_calls_2 == 2,
                   "1024x2048x4096 invoked fill_b exactly 2 times per call (got " +
                   std::to_string(fill_calls_1) + ", " + std::to_string(fill_calls_2) + ")");
        // Spot-check all 4 M-strips (rows 0, 256, 512, 768) for BOTH (X1,B1) and (X2,B2) against FP32 reference.
        for (int pass = 0; pass < 2; ++pass) {
            const auto& X = (pass == 0) ? X1 : X2;
            const auto& B = (pass == 0) ? B1 : B2;
            const auto& Y = (pass == 0) ? Y1 : Y2;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int r : {0, 127, 256, 383, 512, 768, 1023}) {
                for (int n = 0; n < N; n += 17) {
                    float ref_f = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        ref_f += bf16_to_float_scalar(X[static_cast<size_t>(r) * K + k]) *
                                 bf16_to_float_scalar(B[static_cast<size_t>(n) * K + k]);
                    }
                    const double a = bf16_to_float_scalar(Y[static_cast<size_t>(r) * N + n]);
                    const double b = bf16_to_float_scalar(float_to_bf16_rne_scalar(ref_f));
                    dot += a * b; na += a * a; nb += b * b;
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(cos >= 0.99995, "multi-strip A+B-reuse pass " + std::to_string(pass) + " cosine=" + std::to_string(cos));
        }
    }

    // Exercise A-BO pool eviction (>8 M-strips) + partial c_bo.sync on a non-multiple-of-256 tail strip.
    {
        const int M = 2500, K = 512, N = 2048;
        std::mt19937 rng(4242);
        std::normal_distribution<float> dist(0.0f, 0.3f);
        std::vector<uint16_t> X(static_cast<size_t>(M) * K);
        std::vector<uint16_t> B(static_cast<size_t>(N) * K);
        for (auto& v : X) v = float_to_bf16_rne_scalar(dist(rng));
        for (auto& v : B) v = float_to_bf16_rne_scalar(dist(rng));
        std::vector<uint16_t> Y(static_cast<size_t>(M) * N, 0);
        const bool ok = eng.gemm_bf16(M, K, N, X.data(), K, B.data(), K, Y.data(), N);
        check_true(ok, "10-strip A-BO pool eviction + tail strip succeeded on silicon");
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int r : {0, 256, 1024, 2048, 2304, 2499}) {
            for (int n = 0; n < N; n += 13) {
                float ref_f = 0.0f;
                for (int k = 0; k < K; ++k) {
                    ref_f += bf16_to_float_scalar(X[static_cast<size_t>(r) * K + k]) *
                             bf16_to_float_scalar(B[static_cast<size_t>(n) * K + k]);
                }
                const double a = bf16_to_float_scalar(Y[static_cast<size_t>(r) * N + n]);
                const double b = bf16_to_float_scalar(float_to_bf16_rne_scalar(ref_f));
                dot += a * b; na += a * a; nb += b * b;
            }
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        check_true(cos >= 0.99995, "10-strip A-BO pool eviction cosine=" + std::to_string(cos));
    }

    // Shared-A reuse across consecutive calls (e.g. ffn_up/ffn_gate, q/k/v) + invalidation after scope exit.
    {
        const int M = 512, K = 2048, N = 512;
        std::mt19937 rng(0x5A1ED0A1u);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        std::vector<uint16_t> X(static_cast<size_t>(M) * K);
        std::vector<uint16_t> B1(static_cast<size_t>(N) * K);
        std::vector<uint16_t> B2(static_cast<size_t>(N) * K);
        for (auto& v : X) v = float_to_bf16_rne_scalar(dist(rng));
        for (auto& v : B1) v = float_to_bf16_rne_scalar(dist(rng));
        for (auto& v : B2) v = float_to_bf16_rne_scalar(dist(rng));
        std::vector<uint16_t> Y1(static_cast<size_t>(M) * N, 0);
        std::vector<uint16_t> Y2(static_cast<size_t>(M) * N, 0);
        std::vector<uint16_t> Y3(static_cast<size_t>(M) * N, 0);
        {
            auto guard = eng.share_input_a(X.data(), M, K, K);
            // Nested call must be an inert no-op and must not prematurely clear the outer scope.
            {
                auto nested = eng.share_input_a(X.data(), M, K, K);
            }
            check_true(eng.gemm_bf16(M, K, N, X.data(), K, B1.data(), K, Y1.data(), N), "shared_a call 1 ok");
            check_true(eng.gemm_bf16(M, K, N, X.data(), K, B2.data(), K, Y2.data(), N), "shared_a call 2 ok");
            // Prefix M <= shared_a_M_ (used by hybrid tail-strip split) must also reuse A safely.
            std::vector<uint16_t> Y_pref(static_cast<size_t>(256) * N, 0);
            check_true(eng.gemm_bf16(256, K, N, X.data(), K, B1.data(), K, Y_pref.data(), N), "shared_a prefix M=256 ok");
            bool pref_exact = true;
            for (size_t idx = 0; idx < Y_pref.size(); ++idx) {
                if (Y_pref[idx] != Y1[idx]) { pref_exact = false; break; }
            }
            check_true(pref_exact, "shared_a prefix M=256 bit-identical to full Y1[0..256)");
        }
        // Mutate X in-place after guard destruction: next call MUST re-upload X (zero stale cache).
        for (auto& v : X) v = float_to_bf16_rne_scalar(-bf16_to_float_scalar(v) + 0.125f);
        check_true(eng.gemm_bf16(M, K, N, X.data(), K, B2.data(), K, Y3.data(), N), "post-shared_a mutated X ok");

        auto check_mat = [&](const std::vector<uint16_t>& Y, const std::vector<uint16_t>& Xin,
                             const std::vector<uint16_t>& Bin, const std::string& label) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int r : {0, 127, 256, 511}) {
                for (int n = 0; n < N; n += 17) {
                    float ref_f = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        ref_f += bf16_to_float_scalar(Xin[static_cast<size_t>(r) * K + k]) *
                                 bf16_to_float_scalar(Bin[static_cast<size_t>(n) * K + k]);
                    }
                    const double a = bf16_to_float_scalar(Y[static_cast<size_t>(r) * N + n]);
                    const double b = bf16_to_float_scalar(float_to_bf16_rne_scalar(ref_f));
                    dot += a * b; na += a * a; nb += b * b;
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(cos >= 0.99995, label + " cosine=" + std::to_string(cos));
        };
        check_mat(Y3, X, B2, "post-shared_a mutated X");
        // Restore original X to check Y1/Y2 against original X.
        for (auto& v : X) v = float_to_bf16_rne_scalar(-(bf16_to_float_scalar(v) - 0.125f));
        check_mat(Y1, X, B1, "shared_a Y1");
        check_mat(Y2, X, B2, "shared_a Y2");
    }

    if (active_before >= 0 && active_after >= 0) {
        std::cout << "  NPU runtime_active_time delta: " << (active_after - active_before) << " ms\n";
        check_true(active_after > active_before, "NPU runtime_active_time increased during GEMM");
    }
    const auto st = eng.stats_snapshot();
    std::cout << "  Engine stats: calls=" << st.calls << ", dispatches=" << st.dispatches
              << ", total_ms=" << st.total_ms << ", wait_ms=" << st.wait_ms
              << ", prep_ms=" << st.prep_ms << "\n";
}
#endif

} // namespace

int main() {
    test_unavailable_projection_batch();
    test_tile_planner();
    test_bf16_conversion_and_accum();
    test_shipped_overlays_present();
    test_resolve_overlay_dir();

    // Regression: partition_dim near INT_MAX must not overflow signed int addition.
    {
        const std::vector<OverlayShape> single = {OverlayShape{128, 2048, 2048, 1.0}};
        const auto jobs = plan_gemm_tiles(1, std::numeric_limits<int>::max(), 1, single);
        check_true(!jobs.empty(), "plan_gemm_tiles handles K=INT_MAX without signed overflow");
        if (!jobs.empty()) {
            const auto& last = jobs.back();
            check_true(last.k0 + last.k_valid == std::numeric_limits<int>::max(),
                       "plan_gemm_tiles K=INT_MAX covers exact final column");
        }

        // Custom OverlayShape near INT_MAX must not overflow signed addition, and non-finite/non-positive est_ms must be ignored.
        const std::vector<OverlayShape> huge_ov = {
            OverlayShape{std::numeric_limits<int>::max(), 64, 64, 1.0},
            OverlayShape{64, 64, 64, std::numeric_limits<double>::quiet_NaN()},
            OverlayShape{64, 64, 64, -1.0},
        };
        const auto hjobs = plan_gemm_tiles(128, 128, 128, huge_ov);
        check_true(hjobs.size() == 4, "plan_gemm_tiles handles ov.M=INT_MAX and skips invalid est_ms");
        for (const auto& j : hjobs) {
            check_true(j.overlay_idx == 0, "plan_gemm_tiles selects only valid positive finite est_ms overlay");
        }
        const std::vector<OverlayShape> bad_only = {
            OverlayShape{64, 64, 64, std::numeric_limits<double>::quiet_NaN()},
            OverlayShape{64, 64, 64, 0.0},
            OverlayShape{64, 64, 64, std::numeric_limits<double>::infinity()},
        };
        check_true(plan_gemm_tiles(64, 64, 64, bad_only).empty(),
                   "plan_gemm_tiles returns empty when all overlays have non-finite or non-positive est_ms");
    }
    // Verify gemm_host_threads() honors FLM_AIE2_GEMM_THREADS / FLM_PREFILL_THREADS within [1, 8].
    {
        const int baseline_t = gemm_host_threads();
        check_true(baseline_t >= 1 && baseline_t <= 8, "gemm_host_threads within [1, 8]");
#if !defined(_WIN32)
        const char* prev_gemm = std::getenv("FLM_AIE2_GEMM_THREADS");
        const std::string saved_gemm = prev_gemm ? prev_gemm : "";
        const bool had_gemm = (prev_gemm != nullptr);
        const char* prev_prefill = std::getenv("FLM_PREFILL_THREADS");
        const std::string saved_prefill = prev_prefill ? prev_prefill : "";
        const bool had_prefill = (prev_prefill != nullptr);

        unsetenv("FLM_AIE2_GEMM_THREADS");
        setenv("FLM_PREFILL_THREADS", "2", 1);
        check_true(gemm_host_threads() <= 2 && gemm_host_threads() >= 1,
                   "gemm_host_threads falls back to FLM_PREFILL_THREADS");
        setenv("FLM_AIE2_GEMM_THREADS", "1", 1);
        check_true(gemm_host_threads() == 1,
                   "gemm_host_threads prioritizes FLM_AIE2_GEMM_THREADS=1");
        setenv("FLM_AIE2_GEMM_THREADS", "64", 1);
        check_true(gemm_host_threads() <= 8,
                   "gemm_host_threads caps excessive env values at 8");

        if (had_gemm) setenv("FLM_AIE2_GEMM_THREADS", saved_gemm.c_str(), 1);
        else unsetenv("FLM_AIE2_GEMM_THREADS");
        if (had_prefill) setenv("FLM_PREFILL_THREADS", saved_prefill.c_str(), 1);
        else unsetenv("FLM_PREFILL_THREADS");
#endif
    }
#if FLM_AIE2_HAS_XRT
    test_live_silicon();
#endif

    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "test_aie2_gemm: all checks passed\n";
    return EXIT_SUCCESS;
}
