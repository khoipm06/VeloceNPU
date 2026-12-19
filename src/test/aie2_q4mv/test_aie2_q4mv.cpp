// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "modules/aie2_q4mv.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace flm::aie2;

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

void test_shipped_overlay_and_patch_table() {
    const std::filesystem::path dir(FLM_TEST_XCLBINS_AIE2_DIR);
    const std::filesystem::path xclbin_p = dir / "q4nx_matvec_4col.xclbin";
    const std::filesystem::path insts_p = dir / "q4nx_matvec_4col.bin";

    EXPECT_TRUE(std::filesystem::exists(xclbin_p), "shipped q4nx_matvec_4col.xclbin missing");
    EXPECT_TRUE(std::filesystem::exists(insts_p), "shipped q4nx_matvec_4col.bin missing");
    if (!std::filesystem::exists(insts_p)) {
        return;
    }

    EXPECT_TRUE(std::filesystem::file_size(xclbin_p) > 4096, "xclbin unexpectedly small");
    const auto sz = std::filesystem::file_size(insts_p);
    EXPECT_TRUE(sz > 256 && (sz % 4) == 0, "insts bin size invalid");

    std::ifstream ifs(insts_p, std::ios::binary);
    std::vector<uint32_t> tpl(static_cast<size_t>(sz / 4));
    EXPECT_TRUE(static_cast<bool>(ifs.read(reinterpret_cast<char*>(tpl.data()), static_cast<std::streamsize>(sz))),
                "failed reading insts bin");

    Q4MvPatchTable tbl;
    EXPECT_TRUE(parse_q4mv_patch_table(tpl, tbl) && tbl.valid, "parse_q4mv_patch_table failed on shipped bin");
    if (!tbl.valid) {
        return;
    }

    // Verify invalid / corrupted templates are rejected.
    std::vector<uint32_t> empty_tpl;
    Q4MvPatchTable bad_tbl;
    EXPECT_TRUE(!parse_q4mv_patch_table(empty_tpl, bad_tbl) && !bad_tbl.valid, "empty template must fail");

    std::vector<uint32_t> corrupt_tpl = tpl;
    corrupt_tpl[tbl.w_slots[3].len_idx] ^= 0x12345678u;
    EXPECT_TRUE(!parse_q4mv_patch_table(corrupt_tpl, bad_tbl) && !bad_tbl.valid, "corrupt template must fail");

    // Patch representative shape with non-zero offsets and verify all 7 stream slots.
    std::vector<uint32_t> patched;
    const uint64_t w_off0 = 2621440ull;
    const uint64_t y_off0 = 1024ull;
    EXPECT_TRUE(patch_q4mv_insts(tpl, tbl, 7680, 2048, w_off0, y_off0, patched), "patch 7680x2048 failed");
    const auto grps = q4mv_stream_groups(7680);
    uint64_t exp_y = y_off0;
    uint64_t exp_w = w_off0;
    for (int s = 0; s < kQ4MvStreams; ++s) {
        const uint32_t ylen = static_cast<uint32_t>(grps[s] * kQ4MvRowGroup);
        const uint32_t wlen = static_cast<uint32_t>(grps[s] * kQ4MvRps * (2048 / 256) * kQ4MvBlockWords);
        EXPECT_TRUE(patched[tbl.y_slots[s].len_idx] == ylen, "Y len mismatch");
        EXPECT_TRUE(patched[tbl.y_slots[s].off1_idx] == exp_y && patched[tbl.y_slots[s].off2_idx] == exp_y,
                    "Y offset mismatch");
        EXPECT_TRUE(patched[tbl.w_slots[s].len_idx] == wlen, "W len mismatch");
        EXPECT_TRUE(patched[tbl.w_slots[s].off1_idx] == exp_w && patched[tbl.w_slots[s].off2_idx] == exp_w,
                    "W offset mismatch");
        exp_y += static_cast<uint64_t>(ylen) * 4ull;
        exp_w += static_cast<uint64_t>(wlen) * 4ull;
    }
    EXPECT_TRUE(exp_y - y_off0 == 7680ull * 4ull, "total Y bytes mismatch");
    EXPECT_TRUE(exp_w - w_off0 == q4mv_weight_bytes(7680, 2048), "total W bytes mismatch");

    // Reject bad alignments / overflow / unsupported shapes.
    EXPECT_TRUE(!patch_q4mv_insts(tpl, tbl, 7680, 2048, 32ull, 0ull, patched), "unaligned w_off must fail");
    EXPECT_TRUE(!patch_q4mv_insts(tpl, tbl, 7680, 2048, 0ull, 2ull, patched), "unaligned y_off must fail");
    EXPECT_TRUE(!patch_q4mv_insts(tpl, tbl, 7680, 2048, 0xFFFF0000ull, 0ull, patched), "u32 overflow must fail");
    EXPECT_TRUE(!patch_q4mv_insts(tpl, tbl, 384, 2048, 0ull, 0ull, patched), "N < 448 must fail");
    EXPECT_TRUE(!patch_q4mv_insts(tpl, tbl, 2048, 8448, 0ull, 0ull, patched), "K > 8192 must fail");
}

void test_shape_and_chunk_planners() {
    EXPECT_TRUE(q4mv_supports_shape(448, 256), "448x256 must be valid");
    EXPECT_TRUE(q4mv_supports_shape(32768, 8192), "32768x8192 must be valid");
    EXPECT_TRUE(!q4mv_supports_shape(384, 256), "384x256 must be invalid");
    EXPECT_TRUE(!q4mv_supports_shape(480, 256), "480x256 must be invalid");
    EXPECT_TRUE(!q4mv_supports_shape(448, 128), "448x128 must be invalid");
    EXPECT_TRUE(!q4mv_supports_shape(448, 384), "448x384 must be invalid");
    EXPECT_TRUE(!q4mv_supports_shape(448, 8448), "448x8448 must be invalid");

    // Boundary chunking including tail < 448 case (65536 + 64 = 65600, 2*65536 + 64 = 131136).
    const int ns[] = {448, 2048, 65536, 65600, 70144, 128000, 128256, 131136, 151936};
    for (int N : ns) {
        const auto chunks = plan_q4mv_row_chunks(N, kQ4MvMaxChunkRows);
        EXPECT_TRUE(!chunks.empty(), "chunks unexpectedly empty");
        int covered = 0;
        for (const auto& [off, cnt] : chunks) {
            EXPECT_TRUE(off == covered, "chunk offset non-contiguous");
            EXPECT_TRUE(cnt >= kQ4MvMinN && cnt <= kQ4MvMaxChunkRows && (cnt % kQ4MvRowGroup) == 0,
                        "chunk count out of valid range");
            covered += cnt;
        }
        EXPECT_TRUE(covered == N, "chunk total rows mismatch");
    }

    EXPECT_TRUE(plan_q4mv_row_chunks(0).empty(), "N=0 must yield empty chunks");
    EXPECT_TRUE(plan_q4mv_row_chunks(384).empty(), "N=384 must yield empty chunks");
    EXPECT_TRUE(plan_q4mv_row_chunks(500).empty(), "N=500 unaligned must yield empty chunks");
}

void test_pack_x_header_and_hybrid_planner() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int K : {256, 2048, 7680, 8192}) {
        std::vector<uint16_t> x_bf(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) {
            x_bf[i] = float_to_bf16_rne_scalar(dist(rng));
        }
        std::vector<int32_t> buf(kQ4MvXWords, 0);
        EXPECT_TRUE(pack_q4mv_x_header(buf.data(), x_bf.data(), 7680, K, false), "pack Q4_1 failed");
        EXPECT_TRUE(buf[kQ4MvHdrWordOff] == K / 256, "n_cb header mismatch");
        EXPECT_TRUE(buf[kQ4MvHdrWordOff + 1] == 0, "is_signed=0 header mismatch");
        int sum_grps = 0;
        for (int s = 0; s < kQ4MvStreams; ++s) {
            sum_grps += buf[kQ4MvHdrWordOff + 2 + s];
        }
        EXPECT_TRUE(sum_grps == 7680 / 64, "stream groups sum mismatch");

        const float* gsum = reinterpret_cast<const float*>(buf.data() + kQ4MvXGsumWordOff);
        for (int g = 0; g < K / 32; ++g) {
            float ref = 0.0f;
            for (int j = 0; j < 32; ++j) {
                ref += bf16_to_float_scalar(x_bf[g * 32 + j]);
            }
            EXPECT_TRUE(std::fabs(gsum[g] - ref) < 1e-4f, "x_gsum mismatch");
        }
    }

    // Hybrid split planner across catalog model shapes.
    EXPECT_TRUE(compute_hybrid_npu_rows(3072, 1024, 0.42, 6.0, 64) == 0,
                "Qwen3 small 1.9MB matrix must stay CPU-only");
    const int lfm3_w2 = compute_hybrid_npu_rows(2048, 7680, 0.42, 6.0, 64);
    EXPECT_TRUE(lfm3_w2 == 896, "LFM3 w2 should snap to 896 (balanced 7*2 groups)");
    const int lfm3_upgate = compute_hybrid_npu_rows(15360, 2048, 0.42, 6.0, 1024);
    EXPECT_TRUE(lfm3_upgate == 6144 && (lfm3_upgate % 1024) == 0,
                "LFM3 interleaved up+gate should snap to 1024 boundary (6144)");
    const int llama3b_upgate = compute_hybrid_npu_rows(16384, 3072, 0.42, 6.0, 1024);
    EXPECT_TRUE(llama3b_upgate == 7168 && (llama3b_upgate % 1024) == 0,
                "Llama-3B interleaved up+gate should snap to 7168");
    const int lm_head_hybrid = compute_hybrid_npu_rows(151936, 1024, 0.70, 6.0, 64, kQ4MvMaxChunkRows);
    EXPECT_TRUE(lm_head_hybrid >= kQ4MvMinN && lm_head_hybrid <= kQ4MvMaxChunkRows &&
                (lm_head_hybrid % kQ4MvRowGroup) == 0,
                "high npu_ratio hybrid split must clamp to kQ4MvMaxChunkRows");
    EXPECT_TRUE(compute_hybrid_npu_rows(128000, 2048, 1.0, 6.0, 64) == 128000,
                "full-NPU ratio=1.0 must return full N when aligned");
    const int unaligned_full = compute_hybrid_npu_rows(128256, 2048, 1.0, 6.0, 1024, kQ4MvMaxChunkRows);
    EXPECT_TRUE(unaligned_full >= kQ4MvMinN && unaligned_full <= kQ4MvMaxChunkRows &&
                (unaligned_full % 1024) == 0,
                "ratio=1.0 on non-row_align-divisible N must clamp to max_npu_rows");

    // Multi-chunk hybrid planning (max_npu_rows = W.rows) for large-vocab lm_head shapes.
    const int gemma_lm = compute_hybrid_npu_rows(262144, 1280, 0.42, 6.0, kQ4MvRowGroup, 262144);
    EXPECT_TRUE(gemma_lm > kQ4MvMaxChunkRows && gemma_lm < 262144 && (gemma_lm % kQ4MvRowGroup) == 0,
                "Gemma3 262K lm_head multi-chunk hybrid must exceed single-chunk cap");
    const auto gemma_chunks = plan_q4mv_row_chunks(gemma_lm, kQ4MvMaxChunkRows);
    EXPECT_TRUE(gemma_chunks.size() == 2, "Gemma3 42% lm_head should split into 2 chunks");
    const int phi4_lm = compute_hybrid_npu_rows(200064, 3072, 0.42, 6.0, kQ4MvRowGroup, 200064);
    EXPECT_TRUE(phi4_lm > kQ4MvMaxChunkRows && phi4_lm < 200064 && (phi4_lm % kQ4MvRowGroup) == 0,
                "Phi-4 200K lm_head multi-chunk hybrid must exceed single-chunk cap");
    const auto phi4_chunks = plan_q4mv_row_chunks(phi4_lm, kQ4MvMaxChunkRows);
    EXPECT_TRUE(phi4_chunks.size() == 2, "Phi-4 42% lm_head should split into 2 chunks");
}

#if FLM_AIE2_HAS_XRT

void pack_q4nx_vblocks2_ref(const std::vector<float>& W,
                            int N,
                            int K,
                            bool is_signed,
                            uint8_t* dst,
                            std::vector<float>& W_deq) {
    const int n_rb = N / 32;
    const int n_cb = K / 256;
    W_deq.assign(static_cast<size_t>(N) * K, 0.0f);
    for (int rpair = 0; rpair < n_rb / 2; ++rpair) {
        for (int cb = 0; cb < n_cb; ++cb) {
            for (int v = 0; v < 2; ++v) {
                const int rb = rpair * 2 + v;
                uint8_t* blk = dst + (static_cast<size_t>(rpair) * n_cb * 2 + cb * 2 + v) * kQ4MvBlockBytes;
                uint16_t* sc_ptr = reinterpret_cast<uint16_t*>(blk);
                uint16_t* mn_ptr = reinterpret_cast<uint16_t*>(blk + 512);
                uint8_t* qs_ptr = blk + 1024;
                std::memset(blk, 0, kQ4MvBlockBytes);

                uint8_t uvals[32][256];
                for (int g = 0; g < 8; ++g) {
                    for (int r = 0; r < 32; ++r) {
                        const int row = rb * 32 + r;
                        const int k0 = cb * 256 + g * 32;
                        if (is_signed) {
                            float amax = 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                amax = std::max(amax, std::fabs(W[static_cast<size_t>(row) * K + k0 + j]));
                            }
                            const uint16_t sc_bf = float_to_bf16_rne_scalar(amax > 0.0f ? amax / 7.0f : 1.0f);
                            const float sc = bf16_to_float_scalar(sc_bf);
                            sc_ptr[g * 32 + r] = sc_bf;
                            mn_ptr[g * 32 + r] = 0;
                            for (int j = 0; j < 32; ++j) {
                                int q = static_cast<int>(std::llround(W[static_cast<size_t>(row) * K + k0 + j] / sc));
                                q = std::max(-8, std::min(7, q));
                                uvals[r][g * 32 + j] = static_cast<uint8_t>(q & 0x0F);
                                W_deq[static_cast<size_t>(row) * K + k0 + j] = static_cast<float>(q) * sc;
                            }
                        } else {
                            float mn = W[static_cast<size_t>(row) * K + k0];
                            float mx = mn;
                            for (int j = 1; j < 32; ++j) {
                                const float val = W[static_cast<size_t>(row) * K + k0 + j];
                                mn = std::min(mn, val);
                                mx = std::max(mx, val);
                            }
                            const uint16_t mn_bf = float_to_bf16_rne_scalar(mn);
                            const float mn_f = bf16_to_float_scalar(mn_bf);
                            const uint16_t sc_bf = float_to_bf16_rne_scalar(mx > mn_f ? (mx - mn_f) / 15.0f : 1.0f);
                            const float sc = bf16_to_float_scalar(sc_bf);
                            sc_ptr[g * 32 + r] = sc_bf;
                            mn_ptr[g * 32 + r] = mn_bf;
                            for (int j = 0; j < 32; ++j) {
                                int q = static_cast<int>(std::llround((W[static_cast<size_t>(row) * K + k0 + j] - mn_f) / sc));
                                q = std::max(0, std::min(15, q));
                                uvals[r][g * 32 + j] = static_cast<uint8_t>(q);
                                W_deq[static_cast<size_t>(row) * K + k0 + j] = static_cast<float>(q) * sc + mn_f;
                            }
                        }
                    }
                }
                for (int p = 0; p < 2; ++p) {
                    for (int k = 0; k < 256; ++k) {
                        uint8_t* dst8 = qs_ptr + p * 2048 + k * 8;
                        for (int b = 0; b < 8; ++b) {
                            const uint8_t lo = uvals[p * 16 + 2 * b][k];
                            const uint8_t hi = uvals[p * 16 + 2 * b + 1][k];
                            dst8[b] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                        }
                    }
                }
            }
        }
    }
}

void compute_ref_matvec(const std::vector<float>& W_deq,
                        const std::vector<uint16_t>& x_bf,
                        int N,
                        int K,
                        std::vector<float>& y_ref) {
    y_ref.assign(static_cast<size_t>(N), 0.0f);
    std::vector<float> xf(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        xf[k] = bf16_to_float_scalar(x_bf[k]);
    }
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        const float* wr = W_deq.data() + static_cast<size_t>(r) * K;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(wr[k]) * static_cast<double>(xf[k]);
        }
        y_ref[r] = static_cast<float>(acc);
    }
}

double cosine_sim(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
}

void test_shared_x(Q4MatvecEngine& eng) {
    constexpr int K = 256;
    constexpr int short_n = 448;
    constexpr int long_n = 896;
    const uint64_t second_offset = q4mv_weight_bytes(long_n, K);
    const uint64_t third_offset = second_offset + q4mv_weight_bytes(long_n, K);
    auto bo = eng.alloc_weight_bo(third_offset + q4mv_weight_bytes(short_n, K));
    EXPECT_TRUE(bo.valid(), "shared X weight BO");
    if (!bo.valid()) return;

    std::mt19937 rng(8274);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    std::vector<float> weights(long_n * K), dequantized;
    const auto pack = [&](int rows, uint64_t offset, bool is_signed) {
        for (auto& w : weights) w = sample(rng);
        pack_q4nx_vblocks2_ref(weights, rows, K, is_signed, bo.ptr + offset, dequantized);
    };
    pack(long_n, 0, true);
    pack(long_n, second_offset, true);
    pack(short_n, third_offset, false);
    bo.sync_to_device();

    std::array<uint16_t, K> x;
    for (auto& v : x) v = float_to_bf16_rne_scalar(sample(rng));
    std::array<float, long_n> y{}, up{}, gate{};
    std::array<float, short_n> key{}, signed_short{};
    EXPECT_TRUE(eng.matvec_f32(bo, 0, long_n, K, true, x.data(), up.data()), "standalone up");
    EXPECT_TRUE(eng.matvec_f32(bo, second_offset, long_n, K, true, x.data(), gate.data()), "standalone gate");
    EXPECT_TRUE(eng.matvec_f32(bo, third_offset, short_n, K, false, x.data(), key.data()), "standalone affine");
    EXPECT_TRUE(eng.matvec_f32(bo, 0, short_n, K, true, x.data(), signed_short.data()), "standalone short signed");

    eng.reset_stats();
    const auto compare = [&](uint64_t offset, int rows, bool is_signed, const float* expected) {
        Q4MatvecEngine::AsyncOp op;
        const bool ok = eng.start_async(op, bo, offset, rows, K, is_signed, x.data()) &&
                        eng.finish_async(op, y.data());
        EXPECT_TRUE(ok, "shared X async dispatch");
        EXPECT_TRUE(std::memcmp(expected, y.data(), rows * sizeof(float)) == 0, "shared X bit parity");
        std::printf("[aie2_q4mv] shared X %dx%d signed=%d: cos=%.8f\n",
                    rows, K, is_signed, cosine_sim(y.data(), expected, rows));
    };
    {
        auto shared = eng.share_input_x(x.data(), K);
        compare(0, long_n, true, up.data());
        compare(second_offset, long_n, true, gate.data());
        compare(0, short_n, true, signed_short.data());
        compare(third_offset, short_n, false, key.data());
        const auto stats = eng.stats();
        EXPECT_TRUE(stats.x_uploads == 1 && stats.x_header_uploads == 2, "one payload and two header uploads");
    }

    for (auto& v : x) v ^= 0x8000u;
    EXPECT_TRUE(eng.matvec_f32(bo, 0, long_n, K, true, x.data(), y.data()), "dispatch after guard exit");
    EXPECT_TRUE(eng.stats().x_uploads == 2, "guard exit invalidates payload at the same address");
    EXPECT_TRUE(cosine_sim(y.data(), up.data(), long_n) <= -0.999999, "updated X reaches silicon");
}

void test_live_silicon() {
    xrt::device dev(0);
    Q4MatvecEngine eng;
    EXPECT_TRUE(eng.init(&dev, FLM_TEST_XCLBINS_AIE2_DIR, true), "Q4MatvecEngine::init failed");
    EXPECT_TRUE(eng.ready(), "Q4MatvecEngine not ready after init");

    test_shared_x(eng);
    eng.reset_stats();

    std::mt19937 rng(20260412);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // 1. Two distinct persistent WeightBos + non-zero offsets + Q4_0 & Q4_1 + F32 & BF16 outputs.
    const size_t bo_a_bytes = q4mv_weight_bytes(7680, 2048) + q4mv_weight_bytes(448, 256) + 71680;
    const size_t bo_b_bytes = q4mv_weight_bytes(2048, 7680);
    Q4MvWeightBo bo_a = eng.alloc_weight_bo(bo_a_bytes);
    Q4MvWeightBo bo_b = eng.alloc_weight_bo(bo_b_bytes);
    EXPECT_TRUE(bo_a.valid() && bo_b.valid(), "alloc_weight_bo failed");

    const uint64_t off_a1 = 71680;
    const uint64_t off_a2 = off_a1 + q4mv_weight_bytes(448, 256);

    auto make_rand = [&](int count) {
        std::vector<float> v(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) v[i] = nd(rng);
        return v;
    };
    auto make_x = [&](int K) {
        std::vector<uint16_t> x(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) x[k] = float_to_bf16_rne_scalar(nd(rng) * 2.0f);
        return x;
    };

    std::vector<float> W1_deq, W2_deq, W3_deq;
    pack_q4nx_vblocks2_ref(make_rand(448 * 256), 448, 256, false, bo_a.ptr + off_a1, W1_deq);
    pack_q4nx_vblocks2_ref(make_rand(7680 * 2048), 7680, 2048, true, bo_a.ptr + off_a2, W2_deq);
    pack_q4nx_vblocks2_ref(make_rand(2048 * 7680), 2048, 7680, true, bo_b.ptr, W3_deq);
    bo_a.sync_to_device();
    bo_b.sync_to_device();

    // Case A: Q4_1 minimum boundary at non-zero offset in bo_a
    {
        auto x = make_x(256);
        std::vector<float> y_ref, y_npu(448);
        compute_ref_matvec(W1_deq, x, 448, 256, y_ref);
        EXPECT_TRUE(eng.matvec_f32(bo_a, off_a1, 448, 256, false, x.data(), y_npu.data()),
                    "live Q4_1 448x256 matvec_f32 failed");
        const double cos_v = cosine_sim(y_npu.data(), y_ref.data(), 448);
        std::printf("[aie2_q4mv] live Q4_1 448x256 off=%llu: cos=%.8f\n",
                    static_cast<unsigned long long>(off_a1), cos_v);
        EXPECT_TRUE(cos_v >= 0.99999, "Q4_1 448x256 cosine too low");
    }

    // Case B: Switch to bo_b (K=7680, Q4_0) and check BF16 output wrapper
    {
        auto x = make_x(7680);
        std::vector<float> y_ref, y_from_bf(2048);
        std::vector<uint16_t> y_bf(2048);
        compute_ref_matvec(W3_deq, x, 2048, 7680, y_ref);
        EXPECT_TRUE(eng.matvec_bf16(bo_b, 0, 2048, 7680, true, x.data(), y_bf.data()),
                    "live Q4_0 2048x7680 matvec_bf16 failed");
        for (int i = 0; i < 2048; ++i) y_from_bf[i] = bf16_to_float_scalar(y_bf[i]);
        const double cos_v = cosine_sim(y_from_bf.data(), y_ref.data(), 2048);
        std::printf("[aie2_q4mv] live Q4_0 2048x7680 (bo_b bf16): cos=%.8f\n", cos_v);
        EXPECT_TRUE(cos_v >= 0.9999, "Q4_0 2048x7680 bf16 cosine too low");
    }

    // Case C: Concurrent async hybrid execution on bo_a (3136 rows on NPU + 4544 rows on CPU)
    {
        auto x = make_x(2048);
        std::vector<float> y_ref, y_hyb(7680, 0.0f);
        compute_ref_matvec(W2_deq, x, 7680, 2048, y_ref);

        const int npu_rows = compute_hybrid_npu_rows(7680, 2048, 0.42, 6.0, 64);
        EXPECT_TRUE(npu_rows == 3136, "expected 3136 NPU rows for 7680x2048");

        Q4MatvecEngine::AsyncOp op;
        EXPECT_TRUE(eng.start_async(op, bo_a, off_a2, npu_rows, 2048, true, x.data()),
                    "start_async failed");
        EXPECT_TRUE(op.active() && op.rows() == npu_rows, "AsyncOp state invalid");

        // Concurrently compute upper rows on CPU.
        std::vector<float> xf(2048);
        for (int k = 0; k < 2048; ++k) xf[k] = bf16_to_float_scalar(x[k]);
        for (int r = npu_rows; r < 7680; ++r) {
            double acc = 0.0;
            const float* wr = W2_deq.data() + static_cast<size_t>(r) * 2048;
            for (int k = 0; k < 2048; ++k) acc += static_cast<double>(wr[k]) * static_cast<double>(xf[k]);
            y_hyb[r] = static_cast<float>(acc);
        }

        EXPECT_TRUE(eng.finish_async(op, y_hyb.data()), "finish_async failed");
        EXPECT_TRUE(!op.active(), "AsyncOp still active after finish");

        const double cos_v = cosine_sim(y_hyb.data(), y_ref.data(), 7680);
        std::printf("[aie2_q4mv] live hybrid async 7680x2048 (npu=%d + cpu=%d): cos=%.8f\n",
                    npu_rows, 7680 - npu_rows, cos_v);
        EXPECT_TRUE(cos_v >= 0.99999, "hybrid async cosine too low");

        // Case C2: Zero-copy finish_async_view direct read from y_map_ (used by SwiGLU/GeGLU epilogue)
        {
            Q4MatvecEngine::AsyncOp op_view;
            EXPECT_TRUE(eng.start_async(op_view, bo_a, off_a2, npu_rows, 2048, true, x.data()),
                        "start_async for finish_async_view failed");
            std::vector<float> y_view(static_cast<size_t>(npu_rows), 0.0f);
            int seen_rows = 0;
            EXPECT_TRUE(eng.finish_async_view(op_view, [&](const float* y_ptr, int rows) {
                seen_rows = rows;
                std::memcpy(y_view.data(), y_ptr, static_cast<size_t>(rows) * sizeof(float));
            }), "finish_async_view failed");
            EXPECT_TRUE(!op_view.active() && seen_rows == npu_rows, "finish_async_view rows mismatch");
            const double cos_view = cosine_sim(y_view.data(), y_ref.data(), npu_rows);
            EXPECT_TRUE(cos_view >= 0.99999, "finish_async_view cosine too low");
        }
    }

    // Case D: Abandoned AsyncOp RAII safety + recovery on next call
    {
        auto x = make_x(2048);
        {
            Q4MatvecEngine::AsyncOp abandoned;
            EXPECT_TRUE(eng.start_async(abandoned, bo_a, off_a2, 3136, 2048, true, x.data()),
                        "abandoned start_async failed");
            // Intentionally drop without finish_async; destructor must wait & release mutex cleanly.
        }
        std::vector<float> y_after(448);
        auto x2 = make_x(256);
        EXPECT_TRUE(eng.matvec_f32(bo_a, off_a1, 448, 256, false, x2.data(), y_after.data()),
                    "matvec after abandoned AsyncOp failed");
    }

    // Case E: Multi-chunk (>65536 rows) synchronous dispatch (N = 70144, K = 512, Q4_1)
    {
        const int N_big = 70144;
        const int K_big = 512;
        Q4MvWeightBo bo_big = eng.alloc_weight_bo(q4mv_weight_bytes(N_big, K_big));
        EXPECT_TRUE(bo_big.valid(), "alloc_weight_bo for multi-chunk failed");
        std::vector<float> W_big_deq;
        pack_q4nx_vblocks2_ref(make_rand(N_big * K_big), N_big, K_big, false, bo_big.ptr, W_big_deq);
        bo_big.sync_to_device();

        auto x = make_x(K_big);
        std::vector<float> y_ref, y_npu(static_cast<size_t>(N_big));
        compute_ref_matvec(W_big_deq, x, N_big, K_big, y_ref);
        EXPECT_TRUE(eng.matvec_f32(bo_big, 0, N_big, K_big, false, x.data(), y_npu.data()),
                    "multi-chunk Q4_1 70144x512 failed");
        const double cos_v = cosine_sim(y_npu.data(), y_ref.data(), N_big);
        std::printf("[aie2_q4mv] live multi-chunk Q4_1 70144x512: cos=%.8f\n", cos_v);
        EXPECT_TRUE(cos_v >= 0.99999, "multi-chunk cosine too low");

        // Case E2: Multi-chunk interleaved async hybrid dispatch on same 70144x512 BO
        {
            const auto chunks = plan_q4mv_row_chunks(N_big, kQ4MvMaxChunkRows);
            EXPECT_TRUE(chunks.size() == 2, "expected 2 chunks for 70144 rows");
            std::vector<float> y_async(static_cast<size_t>(N_big), 0.0f);
            const uint64_t bytes_per_64 = q4mv_weight_bytes(kQ4MvRowGroup, K_big);
            for (const auto& [row0, rows] : chunks) {
                const uint64_t off = static_cast<uint64_t>(row0 / kQ4MvRowGroup) * bytes_per_64;
                Q4MatvecEngine::AsyncOp op;
                EXPECT_TRUE(eng.start_async(op, bo_big, off, rows, K_big, false, x.data()),
                            "multi-chunk start_async failed");
                EXPECT_TRUE(eng.finish_async(op, y_async.data() + row0),
                            "multi-chunk finish_async failed");
            }
            const double cos_a = cosine_sim(y_async.data(), y_ref.data(), N_big);
            std::printf("[aie2_q4mv] live multi-chunk async Q4_1 70144x512: cos=%.8f\n", cos_a);
            EXPECT_TRUE(cos_a >= 0.99999, "multi-chunk async cosine too low");
        }
    }

    // Case F: K=8192 boundary (Q4_0 + Q4_1)
    {
        const int N_k8 = 448;
        const int K_k8 = 8192;
        Q4MvWeightBo bo_k8 = eng.alloc_weight_bo(q4mv_weight_bytes(N_k8, K_k8));
        EXPECT_TRUE(bo_k8.valid(), "alloc_weight_bo for 448x8192 failed");
        for (bool is_s : {true, false}) {
            std::vector<float> W_deq;
            pack_q4nx_vblocks2_ref(make_rand(N_k8 * K_k8), N_k8, K_k8, is_s, bo_k8.ptr, W_deq);
            bo_k8.sync_to_device();
            auto x = make_x(K_k8);
            std::vector<float> y_ref, y_npu(static_cast<size_t>(N_k8));
            compute_ref_matvec(W_deq, x, N_k8, K_k8, y_ref);
            EXPECT_TRUE(eng.matvec_f32(bo_k8, 0, N_k8, K_k8, is_s, x.data(), y_npu.data()),
                        "K=8192 boundary matvec failed");
            const double cos_v = cosine_sim(y_npu.data(), y_ref.data(), N_k8);
            std::printf("[aie2_q4mv] live %s 448x8192: cos=%.8f\n", is_s ? "Q4_0" : "Q4_1", cos_v);
            EXPECT_TRUE(cos_v >= 0.99999, "K=8192 boundary cosine too low");
        }
    }

    // Case G: Invalid bounds/offsets must fail cleanly without disturbing state
    {
        auto x = make_x(256);
        std::vector<float> y(448);
        EXPECT_TRUE(!eng.matvec_f32(bo_a, bo_a.bytes, 448, 256, false, x.data(), y.data()),
                    "out-of-bounds offset must fail");
        EXPECT_TRUE(!eng.matvec_f32(bo_a, 32, 448, 256, false, x.data(), y.data()),
                    "unaligned offset must fail");
    }

    // Case H: Reverse co-load order (Q4MV + 4 chat GEMM = 5 slots first, then embedding GEMM claims slot 6)
    {
        GemmEngine chat_gemm;
        GemmEngine emb_gemm;
        EXPECT_TRUE(chat_gemm.init(&dev, FLM_TEST_XCLBINS_AIE2_DIR, false, 0, 0, 4) &&
                    chat_gemm.overlay_count() == 4,
                    "reverse co-load chat 4-overlay init failed");
        EXPECT_TRUE(emb_gemm.init(&dev, FLM_TEST_XCLBINS_AIE2_DIR, false, 1152, 2304, 0) &&
                    emb_gemm.overlay_count() == 1,
                    "reverse co-load embedding 6th-slot fallback failed");
        std::vector<uint16_t> X(64 * 768, float_to_bf16_rne_scalar(0.25f));
        std::vector<uint16_t> B(2304 * 768, float_to_bf16_rne_scalar(0.5f));
        std::vector<uint16_t> Y(64 * 2304, 0);
        EXPECT_TRUE(emb_gemm.gemm_bf16(64, 768, 2304, X.data(), 768, B.data(), 768, Y.data(), 2304),
                    "reverse co-load embedding GEMM failed");
        EXPECT_TRUE(std::fabs(bf16_to_float_scalar(Y[0]) - 96.0f) < 0.5f,
                    "reverse co-load embedding GEMM numerical mismatch");
    }

    // Test Case: Q4_K (4736 B, both plain vblocks=1 and reordered vblocks=4/streams=2) and Q4_0 (16x256 2304 B vblocks=2)
    // repackers executed live on XDNA 1 14-core Q4MatvecEngine.
    {
        constexpr int N = 512;
        constexpr int K = 512;
        constexpr int n_rb = N / 32;
        constexpr int n_cb = K / 256;
        auto x = make_x(K);

        // 1) Q4_K (4736 B) with vblocks=4, streams=2 (matching Qwen3.5 / MiniCPM layout)
        std::vector<uint8_t> src_q4k(static_cast<size_t>(n_rb) * n_cb * 4736u, 0);
        std::vector<float> W_q4k_ref(static_cast<size_t>(N) * K, 0.0f);
        constexpr int vblocks = 4;
        constexpr int streams = 2;
        constexpr int rps = vblocks / streams;
        for (int rb = 0; rb < n_rb; ++rb) {
            for (int cb = 0; cb < n_cb; ++cb) {
                const size_t idx =
                    static_cast<size_t>(rb / vblocks) * vblocks * n_cb +
                    static_cast<size_t>((rb % vblocks) / rps) * rps * n_cb +
                    static_cast<size_t>(cb) * rps + static_cast<size_t>(rb % rps);
                uint8_t* blk = src_q4k.data() + idx * 4736u;
                uint8_t* s8 = blk;
                uint8_t* m8 = blk + 256;
                uint8_t* qs = blk + 512;
                auto* S = reinterpret_cast<uint16_t*>(qs + 4096);
                auto* M = S + 32;
                for (int r = 0; r < 32; ++r) {
                    S[r] = float_to_bf16_rne_scalar(0.002f * static_cast<float>((rb * 7 + r) % 9 + 1));
                    M[r] = float_to_bf16_rne_scalar(-0.004f * static_cast<float>((cb * 5 + r) % 7 + 1));
                }
                for (int g = 0; g < 8; ++g) {
                    for (int r = 0; r < 32; ++r) {
                        s8[g * 32 + r] = static_cast<uint8_t>(((rb * 13 + cb * 7 + g * 5 + r) % 60) + 1);
                        m8[g * 32 + r] = static_cast<uint8_t>(((rb * 11 + cb * 3 + g * 9 + r) % 40) + 1);
                    }
                }
                for (int c = 0; c < 256; ++c) {
                    const int g = c >> 5;
                    for (int r = 0; r < 32; r += 2) {
                        const uint8_t q0 = static_cast<uint8_t>((rb * 3 + cb * 5 + c + r) & 0x0Fu);
                        const uint8_t q1 = static_cast<uint8_t>((rb * 7 + cb * 11 + c + r + 1) & 0x0Fu);
                        qs[c * 16 + (r >> 1)] = static_cast<uint8_t>(q0 | (q1 << 4));
                        const float sc0 = bf16_to_float_scalar(S[r]) * static_cast<float>(s8[g * 32 + r]);
                        const float mn0 = bf16_to_float_scalar(M[r]) * static_cast<float>(m8[g * 32 + r]);
                        const float sc1 = bf16_to_float_scalar(S[r + 1]) * static_cast<float>(s8[g * 32 + r + 1]);
                        const float mn1 = bf16_to_float_scalar(M[r + 1]) * static_cast<float>(m8[g * 32 + r + 1]);
                        W_q4k_ref[static_cast<size_t>(rb * 32 + r) * K + cb * 256 + c] = sc0 * q0 + mn0;
                        W_q4k_ref[static_cast<size_t>(rb * 32 + r + 1) * K + cb * 256 + c] = sc1 * q1 + mn1;
                    }
                }
            }
        }
        Q4MvWeightBo bo_q4k = eng.alloc_weight_bo(q4mv_weight_bytes(N, K));
        EXPECT_TRUE(bo_q4k.valid(), "alloc_weight_bo for repacked Q4_K failed");
        EXPECT_TRUE(repack_q4k_4736_to_q4mv_5120(bo_q4k.ptr, src_q4k.data(), N, K, vblocks, streams),
                    "repack_q4k_4736_to_q4mv_5120 failed");
        bo_q4k.sync_to_device();
        std::vector<float> y_ref, y_npu(N);
        compute_ref_matvec(W_q4k_ref, x, N, K, y_ref);
        EXPECT_TRUE(eng.matvec_f32(bo_q4k, 0, N, K, false, x.data(), y_npu.data()),
                    "live repacked Q4_K matvec_f32 failed");
        const double cos_q4k = cosine_sim(y_npu.data(), y_ref.data(), N);
        std::printf("[aie2_q4mv] live repacked Q4_K (vb=4,s=2) 512x512: cos=%.8f\n", cos_q4k);
        EXPECT_TRUE(cos_q4k >= 0.99999, "repacked Q4_K cosine too low");

        // 2) Q4_0 16x256 (2304 B, vblocks=2, matching Gemma4-12B layout)
        std::vector<uint8_t> src_q40(static_cast<size_t>(N / 16) * n_cb * 2304u, 0);
        std::vector<float> W_q40_ref(static_cast<size_t>(N) * K, 0.0f);
        for (int rb16 = 0; rb16 < N / 16; ++rb16) {
            const int pair16 = rb16 / 2;
            const int half16 = rb16 % 2;
            for (int cb = 0; cb < n_cb; ++cb) {
                uint8_t* blk = src_q40.data() + ((static_cast<size_t>(pair16) * n_cb + cb) * 2u + half16) * 2304u;
                auto* sc = reinterpret_cast<uint16_t*>(blk);
                uint8_t* qs = blk + 256;
                for (int g = 0; g < 8; ++g) {
                    for (int r = 0; r < 16; ++r) {
                        sc[g * 16 + r] = float_to_bf16_rne_scalar(0.015f * static_cast<float>((rb16 * 5 + g + r) % 11 + 1));
                    }
                }
                for (int c = 0; c < 256; ++c) {
                    const int g = c >> 5;
                    for (int r = 0; r < 16; r += 2) {
                        const int q0 = ((rb16 * 3 + cb * 7 + c + r) % 15) - 7;
                        const int q1 = ((rb16 * 5 + cb * 11 + c + r + 1) % 15) - 7;
                        const uint8_t u0 = static_cast<uint8_t>(q0 & 0x0F);
                        const uint8_t u1 = static_cast<uint8_t>(q1 & 0x0F);
                        qs[c * 8 + (r >> 1)] = static_cast<uint8_t>(u0 | (u1 << 4));
                        W_q40_ref[static_cast<size_t>(rb16 * 16 + r) * K + cb * 256 + c] =
                            bf16_to_float_scalar(sc[g * 16 + r]) * static_cast<float>(q0);
                        W_q40_ref[static_cast<size_t>(rb16 * 16 + r + 1) * K + cb * 256 + c] =
                            bf16_to_float_scalar(sc[g * 16 + r + 1]) * static_cast<float>(q1);
                    }
                }
            }
        }
        Q4MvWeightBo bo_q40 = eng.alloc_weight_bo(q4mv_weight_bytes(N, K));
        EXPECT_TRUE(bo_q40.valid(), "alloc_weight_bo for repacked Q4_0 16x256 failed");
        EXPECT_TRUE(repack_q40_16x256_v2_to_q4mv_5120(bo_q40.ptr, src_q40.data(), N, K),
                    "repack_q40_16x256_v2_to_q4mv_5120 failed");
        bo_q40.sync_to_device();
        compute_ref_matvec(W_q40_ref, x, N, K, y_ref);
        EXPECT_TRUE(eng.matvec_f32(bo_q40, 0, N, K, true, x.data(), y_npu.data()),
                    "live repacked Q4_0 16x256 matvec_f32 failed");
        const double cos_q40 = cosine_sim(y_npu.data(), y_ref.data(), N);
        std::printf("[aie2_q4mv] live repacked Q4_0 16x256 512x512: cos=%.8f\n", cos_q40);
        EXPECT_TRUE(cos_q40 >= 0.99999, "repacked Q4_0 16x256 cosine too low");
    }

    const auto st = eng.stats();
    std::printf("[aie2_q4mv] stats: calls=%llu (sync=%llu async=%llu) dispatches=%llu "
                "bytes=%.2f MB total_ms=%.2f sync_ms=%.2f async_wall_ms=%.2f wait_ms=%.2f\n",
                static_cast<unsigned long long>(st.calls),
                static_cast<unsigned long long>(st.sync_calls),
                static_cast<unsigned long long>(st.async_calls),
                static_cast<unsigned long long>(st.dispatches),
                static_cast<double>(st.total_bytes) / (1024.0 * 1024.0),
                st.total_ms,
                st.sync_ms,
                st.async_wall_ms,
                st.wait_ms);
    EXPECT_TRUE(st.calls >= 10 && st.sync_calls >= 6 && st.async_calls == 4 && st.dispatches >= 11,
                "stats accounting mismatch");
    EXPECT_TRUE(st.sync_ms > 0.0 && st.async_wall_ms > 0.0 && st.sync_bytes > 0,
                "sync/async telemetry fields must be populated");
}
#else
void test_cpu_only_stubs() {
    Q4MatvecEngine eng;
    int dummy_dev = 0;
    EXPECT_TRUE(!eng.init(&dummy_dev, FLM_TEST_XCLBINS_AIE2_DIR), "CPU-only init must return false");
    EXPECT_TRUE(!eng.ready(), "CPU-only ready must be false");
    auto bo = eng.alloc_weight_bo(4096);
    EXPECT_TRUE(!bo.valid(), "CPU-only WeightBo must be invalid");
    Q4MatvecEngine::AsyncOp op;
    uint16_t x[256]{};
    float y[448]{};
    EXPECT_TRUE(!eng.start_async(op, bo, 0, 448, 256, true, x), "CPU-only start_async must return false");
    EXPECT_TRUE(!eng.finish_async(op, y), "CPU-only finish_async must return false");
    EXPECT_TRUE(!eng.matvec_f32(bo, 0, 448, 256, true, x, y), "CPU-only matvec_f32 must return false");
}
#endif

} // namespace

int main() {
    HybridSplitTuner fast, slow;
    for (int i = 0; i < 500; ++i) {
        fast.observe(1.0, 0.0);
        slow.observe(1.0, 0.5);
    }
    EXPECT_TRUE(fast.ratio() == 0.70, "raise NPU split when CPU dominates");
    EXPECT_TRUE(slow.ratio() == 0.20, "lower NPU split when device wait dominates");
    for (int i = 0; i < 500; ++i) fast.observe(1.0, 0.5);
    EXPECT_TRUE(fast.ratio() == 0.20, "adapt to workload changes");

    test_shipped_overlay_and_patch_table();
    test_shape_and_chunk_planners();
    test_pack_x_header_and_hybrid_planner();

    // Regressions: non-finite hybrid inputs, near-INT_MAX row_align, and malformed patch slot indices.
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        EXPECT_TRUE(compute_hybrid_npu_rows(7680, 2048, qnan, 6.0) == 0,
                    "compute_hybrid_npu_rows must return 0 on NaN npu_ratio");
        EXPECT_TRUE(compute_hybrid_npu_rows(7680, 2048, 0.42, qnan) == 0,
                    "compute_hybrid_npu_rows must return 0 on NaN min_mb");
        EXPECT_TRUE(compute_hybrid_npu_rows(7680, 2048, pinf, 6.0) == 0,
                    "compute_hybrid_npu_rows must return 0 on +Inf npu_ratio");
        EXPECT_TRUE(compute_hybrid_npu_rows(7680, 2048, 0.42, 6.0, std::numeric_limits<int>::max() - 10) == 0,
                    "compute_hybrid_npu_rows must handle near-INT_MAX row_align without overflow");

        // Malformed patch table where off2_idx is in-bounds but len_idx/off1_idx are out-of-bounds.
        Q4MvPatchTable bad_tbl{};
        bad_tbl.valid = true;
        for (int s = 0; s < kQ4MvStreams; ++s) {
            bad_tbl.y_slots[s] = {100, 1, 2};
            bad_tbl.w_slots[s] = {3, 100, 5};
        }
        std::vector<uint32_t> tpl(16, 0);
        std::vector<uint32_t> out;
        EXPECT_TRUE(!patch_q4mv_insts(tpl, bad_tbl, 448, 256, 0, 0, out),
                    "patch_q4mv_insts must reject out-of-bounds len_idx/off1_idx");
    }
    // CPU-only validation of Q4_K (4736 B) and Q4_0 16x256 (2304 B) -> 5120 B vblocks=2 repackers.
    {
        std::vector<uint8_t> dst(q4mv_weight_bytes(64, 256), 0);
        std::vector<uint8_t> src_q4k(2u * 4736u, 0);
        // Set rb=0 (half=0), r=3, g=2, c=64: S=0.5, s8=4 -> scale=2.0; M=-0.25, m8=6 -> min=-1.5; q=9
        {
            uint8_t* blk = src_q4k.data();
            auto* S = reinterpret_cast<uint16_t*>(blk + 512 + 4096);
            auto* M = S + 32;
            S[3] = float_to_bf16_rne_scalar(0.5f);
            M[3] = float_to_bf16_rne_scalar(-0.25f);
            blk[2 * 32 + 3] = 4;
            blk[256 + 2 * 32 + 3] = 6;
            blk[512 + 64 * 16 + (3 >> 1)] = static_cast<uint8_t>(9u << 4);
        }
        EXPECT_TRUE(repack_q4k_4736_to_q4mv_5120(dst.data(), src_q4k.data(), 64, 256, 1, 1),
                    "CPU repack_q4k_4736_to_q4mv_5120 failed");
        const auto* dst_sc = reinterpret_cast<const uint16_t*>(dst.data());
        const auto* dst_mn = dst_sc + 256;
        EXPECT_TRUE(std::fabs(bf16_to_float_scalar(dst_sc[2 * 32 + 3]) - 2.0f) < 1e-3f,
                    "Q4_K repacked scale mismatch");
        EXPECT_TRUE(std::fabs(bf16_to_float_scalar(dst_mn[2 * 32 + 3]) - (-1.5f)) < 1e-3f,
                    "Q4_K repacked min mismatch");
        EXPECT_TRUE(((dst[1024 + 64 * 8 + (3 >> 1)] >> 4) & 0x0Fu) == 9u,
                    "Q4_K repacked strip0 nibble mismatch");
        EXPECT_TRUE(!repack_q4k_4736_to_q4mv_5120(dst.data(), src_q4k.data(), 32, 256, 1, 1),
                    "Q4_K repack must reject N % 64 != 0");

        std::vector<uint8_t> src_q40(4u * 2304u, 0);
        // Set rb32=1 (half=1), strip1 (rb16=3), r=1 (row 17), g=5, c=160: scale=1.25, nibble=0xB
        {
            uint8_t* blk1 = src_q40.data() + 3u * 2304u;
            auto* sc = reinterpret_cast<uint16_t*>(blk1);
            sc[5 * 16 + 1] = float_to_bf16_rne_scalar(1.25f);
            blk1[256 + 160 * 8 + 0] = static_cast<uint8_t>(0xBu << 4);
        }
        EXPECT_TRUE(repack_q40_16x256_v2_to_q4mv_5120(dst.data(), src_q40.data(), 64, 256),
                    "CPU repack_q40_16x256_v2_to_q4mv_5120 failed");
        const uint8_t* half1 = dst.data() + 5120u;
        const auto* h1_sc = reinterpret_cast<const uint16_t*>(half1);
        EXPECT_TRUE(std::fabs(bf16_to_float_scalar(h1_sc[5 * 32 + 17]) - 1.25f) < 1e-6f,
                    "Q4_0 16x256 repacked scale mismatch");
        EXPECT_TRUE(((half1[3072 + 160 * 8 + 0] >> 4) & 0x0Fu) == 0xBu,
                    "Q4_0 16x256 repacked strip1 nibble mismatch");
        EXPECT_TRUE(!repack_q40_16x256_v2_to_q4mv_5120(dst.data(), src_q40.data(), 64, 128),
                    "Q4_0 16x256 repack must reject K % 256 != 0");
    }
    // HybridSplitTuner initial ratio seeding, clamping, and convergence direction.
    {
        HybridSplitTuner def_t;
        EXPECT_TRUE(std::fabs(def_t.ratio() - HybridSplitTuner::initial_ratio) < 1e-9,
                    "HybridSplitTuner default initial_ratio mismatch");
        HybridSplitTuner bal_t(0.55);
        EXPECT_TRUE(std::fabs(bal_t.ratio() - 0.55) < 1e-9,
                    "HybridSplitTuner custom balanced initial ratio mismatch");
        HybridSplitTuner clamped_hi(0.95);
        EXPECT_TRUE(std::fabs(clamped_hi.ratio() - 0.70) < 1e-9,
                    "HybridSplitTuner must clamp high initial ratio to 0.70");
        HybridSplitTuner clamped_nan(std::numeric_limits<double>::quiet_NaN());
        EXPECT_TRUE(std::fabs(clamped_nan.ratio() - HybridSplitTuner::initial_ratio) < 1e-9,
                    "HybridSplitTuner must reject NaN initial ratio");
        bal_t.observe(1.0, 0.0);
        EXPECT_TRUE(bal_t.ratio() > 0.55, "HybridSplitTuner should raise NPU share on zero device wait");
        bal_t.observe(1.0, 0.5);
        bal_t.observe(1.0, 0.5);
        EXPECT_TRUE(bal_t.ratio() < 0.55, "HybridSplitTuner should lower NPU share on heavy device wait");
    }
#if FLM_AIE2_HAS_XRT
    test_live_silicon();
#else
    test_cpu_only_stubs();
#endif
    if (g_failures != 0) {
        std::fprintf(stderr, "aie2_q4mv tests FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("aie2_q4mv tests PASSED\n");
    return 0;
}
