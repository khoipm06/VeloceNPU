/// \file test_aie2_q4nx_host.cpp
/// \brief Portable + CPUID-guarded AVX-512 tests for flm::q4nx shared host primitives.

#include "modules/aie2_q4nx_host.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using namespace flm::q4nx;

int g_failures = 0;

void check_true(bool cond, const std::string& label) {
    if (!cond) {
        std::cerr << "FAIL [" << label << "]\n";
        ++g_failures;
    }
}

bool host_has_avx512() {
#if defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("fma");
#else
    return false;
#endif
#else
    return false;
#endif
}

int run_avx512_helper_process() {
#ifndef FLM_AVX512_HELPER_EXE
    std::cerr << "FAIL [FLM_AVX512_HELPER_EXE macro not defined]\n";
    return EXIT_FAILURE;
#else
    const char* exe = FLM_AVX512_HELPER_EXE;
    std::cout.flush();
    std::cerr.flush();
#ifdef _WIN32
    const char* const argv[] = {exe, nullptr};
    const intptr_t rc = _spawnv(_P_WAIT, exe, argv);
    return (rc == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
#else
    const pid_t pid = fork();
    if (pid < 0) {
        std::cerr << "FAIL [fork for AVX-512 helper failed]\n";
        return EXIT_FAILURE;
    }
    if (pid == 0) {
        char* const argv[] = {const_cast<char*>(exe), nullptr};
        execv(exe, argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return EXIT_FAILURE;
    }
    return (WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS) ? EXIT_SUCCESS : EXIT_FAILURE;
#endif
#endif
}

void test_detect_q4_signed() {
    std::vector<uint8_t> buf(2 * QB_BYTES, 0);
    qmat m{};
    m.base = buf.data();
    m.rows = 64;
    m.cols = 256;
    m.vblocks = 2;

    // All zeros -> falls back to caller's default.
    check_true(detect_q4_signed(m, true) == true, "detect_q4_signed zero fallback true");
    check_true(detect_q4_signed(m, false) == false, "detect_q4_signed zero fallback false");

    // Q4_0: all-zero mins, negative scales.
    uint16_t* sc = reinterpret_cast<uint16_t*>(buf.data());
    uint16_t* mn = sc + 8 * 32;
    sc[0] = f2bf(0.01f);
    sc[1] = f2bf(-0.02f);
    check_true(detect_q4_signed(m, false) == true, "detect_q4_signed detects Q4_0 signed");

    // Q4_1: non-zero mins (even with positive scales).
    sc[1] = f2bf(0.02f);
    mn[3] = f2bf(-0.05f);
    check_true(detect_q4_signed(m, true) == false, "detect_q4_signed detects Q4_1 unsigned");
}

void test_rms_rope_swiglu_residual() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // RMSNorm (eps = 1e-5 and 1e-6), including in-place aliasing.
    for (float eps : {1e-5f, 1e-6f}) {
        const int D = 64;
        std::vector<uint16_t> x(D), w(D), y(D), y_inplace(D);
        for (int i = 0; i < D; ++i) {
            x[i] = f2bf(dist(rng));
            w[i] = f2bf(0.5f + 0.5f * dist(rng));
        }
        y_inplace = x;
        rms_norm_vec(y.data(), x.data(), w.data(), D, eps);
        rms_norm_vec(y_inplace.data(), y_inplace.data(), w.data(), D, eps);
        check_true(y == y_inplace, "rms_norm_vec in-place matches out-of-place");

        double ss = 0.0;
        for (int i = 0; i < D; ++i) {
            double v = bf2f(x[i]);
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / D + eps);
        double max_err = 0.0;
        for (int i = 0; i < D; ++i) {
            const double ref = bf2f(w[i]) * (bf2f(x[i]) * inv);
            max_err = std::max(max_err, std::fabs(bf2f(y[i]) - ref));
        }
        check_true(max_err < 0.02, "rms_norm_vec matches FP64 reference");
    }

    // RoPE preserves head L2 norm closely and matches 90-degree rotation.
    {
        const int DH = 64;
        std::vector<uint16_t> h(DH);
        for (int i = 0; i < DH; ++i) h[i] = f2bf(dist(rng));
        double norm_before = 0.0;
        for (int i = 0; i < DH; ++i) norm_before += bf2f(h[i]) * bf2f(h[i]);
        std::vector<float> cosv(DH / 2), sinv(DH / 2);
        for (int i = 0; i < DH / 2; ++i) {
            const float a = 0.37f * (i + 1);
            cosv[i] = std::cos(a);
            sinv[i] = std::sin(a);
        }
        rope_head(h.data(), cosv.data(), sinv.data(), DH);
        double norm_after = 0.0;
        for (int i = 0; i < DH; ++i) norm_after += bf2f(h[i]) * bf2f(h[i]);
        check_true(std::fabs(norm_after - norm_before) / (norm_before + 1e-12) < 0.01,
                   "rope_head preserves L2 norm");
    }

    // SwiGLU & residual add.
    {
        const int N = 128;
        std::vector<uint16_t> g(N), u(N), out(N), res(N);
        for (int i = 0; i < N; ++i) {
            g[i] = f2bf(dist(rng));
            u[i] = f2bf(dist(rng));
            res[i] = f2bf(dist(rng));
        }
        swiglu_bf16(out.data(), g.data(), u.data(), N);
        bool ok = true;
        for (int i = 0; i < N; ++i) {
            const float gf = bf2f(g[i]);
            const float expected = bf2f(f2bf(gf / (1.0f + std::exp(-gf)))) * bf2f(u[i]);
            if (std::fabs(bf2f(out[i]) - bf2f(f2bf(expected))) > 1e-5f) ok = false;
        }
        check_true(ok, "swiglu_bf16 matches scalar definition");

        auto res_copy = res;
        residual_add(res.data(), out.data(), N);
        bool add_ok = true;
        for (int i = 0; i < N; ++i) {
            if (res[i] != f2bf(bf2f(res_copy[i]) + bf2f(out[i]))) add_ok = false;
        }
        check_true(add_ok, "residual_add exact");
    }
}

void test_gqa_attention_and_striped_kv() {
    const uint32_t MAX_L = 16;
    const uint32_t num_heads = 16;
    const uint32_t num_kv_heads = 8;
    const uint32_t DH = 64;
    const uint32_t DQ = num_heads * DH;
    const uint32_t DK = num_kv_heads * DH;
    const size_t band = static_cast<size_t>(MAX_L) * (DK / 2);
    const size_t K03 = 0, K47 = band, V03 = 2 * band, V47 = 3 * band;

    // Verify striped_kv_index is a bijection onto [0, 4 * band).
    std::vector<int> hits(4 * band, 0);
    for (int iv = 0; iv < 2; ++iv) {
        for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            for (uint32_t pos = 0; pos < MAX_L; ++pos) {
                for (uint32_t d = 0; d < DH; ++d) {
                    const size_t idx = striped_kv_index(iv == 1, kh, pos, d, num_kv_heads, DH, K03, K47, V03, V47);
                    check_true(idx < hits.size(), "striped_kv_index in bounds");
                    hits[idx] += 1;
                }
            }
        }
    }
    bool bijective = true;
    for (int h : hits) if (h != 1) bijective = false;
    check_true(bijective, "striped_kv_index bijective over 4-band cache");

    // Verify causal GQA attention against independent FP64 reference across pos0=3, n=4.
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> kv(4 * band, 0);
    const int pos0 = 3;
    const int n = 4;
    const int total = pos0 + n;

    // Populate K/V for positions 0..total-1 and also poison future positions total..MAX_L-1 with NaNs
    // to prove the causal mask never reads past pos = pos0 + t.
    for (uint32_t pos = 0; pos < MAX_L; ++pos) {
        for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            for (uint32_t d = 0; d < DH; ++d) {
                const uint16_t val_k = (static_cast<int>(pos) < total) ? f2bf(dist(rng)) : 0x7FC0u;
                const uint16_t val_v = (static_cast<int>(pos) < total) ? f2bf(dist(rng)) : 0x7FC0u;
                kv[striped_kv_index(false, kh, pos, d, num_kv_heads, DH, K03, K47, V03, V47)] = val_k;
                kv[striped_kv_index(true, kh, pos, d, num_kv_heads, DH, K03, K47, V03, V47)] = val_v;
            }
        }
    }
    std::vector<uint16_t> q(static_cast<size_t>(n) * DQ);
    for (auto& e : q) e = f2bf(dist(rng));
    std::vector<uint16_t> out(static_cast<size_t>(n) * DQ, 0);

    gqa_attention_host(out.data(), q.data(), kv.data(), n, pos0, num_heads, num_kv_heads, DH, K03, K47, V03, V47);

    double dot = 0.0, na = 0.0, nb = 0.0;
    const uint32_t rep = num_heads / num_kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(DH));
    for (int t = 0; t < n; ++t) {
        const int pos = pos0 + t;
        for (uint32_t hd = 0; hd < num_heads; ++hd) {
            const uint32_t kh = hd / rep;
            std::vector<double> sc(pos + 1);
            double mx = -1e30;
            for (int j = 0; j <= pos; ++j) {
                double s = 0.0;
                for (uint32_t d = 0; d < DH; ++d) {
                    const uint16_t qv = q[static_cast<size_t>(t) * DQ + hd * DH + d];
                    const uint16_t kv_val = kv[striped_kv_index(false, kh, static_cast<uint32_t>(j), d, num_kv_heads, DH, K03, K47, V03, V47)];
                    s += static_cast<double>(bf2f(qv)) * static_cast<double>(bf2f(kv_val));
                }
                sc[j] = s * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0.0;
            for (int j = 0; j <= pos; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
            for (uint32_t d = 0; d < DH; ++d) {
                double acc = 0.0;
                for (int j = 0; j <= pos; ++j) {
                    const uint16_t vv = kv[striped_kv_index(true, kh, static_cast<uint32_t>(j), d, num_kv_heads, DH, K03, K47, V03, V47)];
                    acc += (sc[j] / sum) * static_cast<double>(bf2f(vv));
                }
                const uint16_t raw_got = out[static_cast<size_t>(t) * DQ + hd * DH + d];
                check_true((raw_got & 0x7F80u) != 0x7F80u, "gqa_attention_host output is finite (causal mask held)");
                const double got = static_cast<double>(bf2f(raw_got));
                dot += got * acc;
                na += got * got;
                nb += acc * acc;
            }
        }
    }
    const double cos = dot / (std::sqrt(na * nb) + 1e-30);
    check_true(cos >= 0.99999,
               "gqa_attention_host causal attention matches FP64 reference (cos=" + std::to_string(cos) + ")");

    // Verify bidirectional full and symmetric sliding-window attention (e.g. EmbeddingGemma W=257 -> radius=256).
    {
        const int L = 11;
        const uint32_t nh = 3, nkv = 1, dh = 256;
        const float scale_b = 0.0625f;
        std::vector<uint16_t> qb(static_cast<size_t>(L) * nh * dh);
        std::vector<uint16_t> kb(static_cast<size_t>(L) * nkv * dh);
        std::vector<uint16_t> vb(static_cast<size_t>(L) * nkv * dh);
        for (auto& e : qb) e = f2bf(dist(rng));
        for (auto& e : kb) e = f2bf(dist(rng));
        for (auto& e : vb) e = f2bf(dist(rng));

        for (int radius : {0, 3}) {
            std::vector<uint16_t> ob(static_cast<size_t>(L) * nh * dh, 0);
            gqa_bidirectional_attention_host(ob.data(), qb.data(), kb.data(), vb.data(), L, nh, nkv, dh, scale_b, radius);

            double bdot = 0.0, bna = 0.0, bnb = 0.0;
            for (int t = 0; t < L; ++t) {
                const int lo = radius > 0 ? std::max(0, t - radius) : 0;
                const int hi = radius > 0 ? std::min(L - 1, t + radius) : (L - 1);
                for (uint32_t hd = 0; hd < nh; ++hd) {
                    std::vector<double> sc(L, 0.0);
                    double mx = -1e30;
                    for (int j = lo; j <= hi; ++j) {
                        double s = 0.0;
                        for (uint32_t d = 0; d < dh; ++d) {
                            s += static_cast<double>(bf2f(qb[static_cast<size_t>(t) * nh * dh + hd * dh + d])) *
                                 static_cast<double>(bf2f(kb[static_cast<size_t>(j) * nkv * dh + d]));
                        }
                        sc[j] = s * scale_b;
                        mx = std::max(mx, sc[j]);
                    }
                    double sum = 0.0;
                    for (int j = lo; j <= hi; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    for (uint32_t d = 0; d < dh; ++d) {
                        double acc = 0.0;
                        for (int j = lo; j <= hi; ++j) {
                            acc += (sc[j] / sum) * static_cast<double>(bf2f(vb[static_cast<size_t>(j) * nkv * dh + d]));
                        }
                        const double got = static_cast<double>(bf2f(ob[static_cast<size_t>(t) * nh * dh + hd * dh + d]));
                        bdot += got * acc; bna += got * got; bnb += acc * acc;
                    }
                }
            }
            const double bcos = bdot / (std::sqrt(bna * bnb) + 1e-30);
            check_true(bcos >= 0.99999,
                       "gqa_bidirectional_attention_host radius=" + std::to_string(radius) + " cos=" + std::to_string(bcos));

            // Prove sliding window strictly ignores keys/values outside [t - radius, t + radius].
            if (radius > 0) {
                auto kb_poison = kb;
                auto vb_poison = vb;
                std::fill_n(kb_poison.data() + static_cast<size_t>(L - 1) * dh, dh, 0x7FC0u);
                std::fill_n(vb_poison.data() + static_cast<size_t>(L - 1) * dh, dh, 0x7FC0u);
                std::vector<uint16_t> ob_poison(static_cast<size_t>(L) * nh * dh, 0);
                gqa_bidirectional_attention_host(ob_poison.data(), qb.data(), kb_poison.data(), vb_poison.data(),
                                                 L, nh, nkv, dh, scale_b, radius);
                bool row0_identical = true;
                for (uint32_t c = 0; c < nh * dh; ++c) {
                    if (ob_poison[c] != ob[c]) { row0_identical = false; break; }
                }
                check_true(row0_identical, "sliding bidirectional attention row 0 unaffected by out-of-window NaN");
            }
        }
    }

    // Verify dense_bf16_matmul with strided inputs/outputs and canary preservation.
    {
        const int M = 19, K = 73, N = 37;
        const int ldx = K + 5, ldw = K + 7, ldy = N + 9;
        const uint16_t kCanary = 0xCAFE;
        std::vector<uint16_t> x(static_cast<size_t>(M) * ldx, 0x7FC0u);
        std::vector<uint16_t> w(static_cast<size_t>(N) * ldw, 0x7FC0u);
        std::vector<uint16_t> y(static_cast<size_t>(M) * ldy, kCanary);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                x[static_cast<size_t>(m) * ldx + k] = f2bf(dist(rng));
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                w[static_cast<size_t>(n) * ldw + k] = f2bf(dist(rng));
        dense_bf16_matmul(y.data(), ldy, w.data(), ldw, x.data(), ldx, M, K, N);

        double ddot = 0.0, dna = 0.0, dnb = 0.0;
        bool canary_ok = true;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += static_cast<double>(bf2f(x[static_cast<size_t>(m) * ldx + k])) *
                           static_cast<double>(bf2f(w[static_cast<size_t>(n) * ldw + k]));
                }
                const double got = static_cast<double>(bf2f(y[static_cast<size_t>(m) * ldy + n]));
                ddot += got * ref; dna += got * got; dnb += ref * ref;
            }
            for (int n = N; n < ldy; ++n) {
                if (y[static_cast<size_t>(m) * ldy + n] != kCanary) canary_ok = false;
            }
        }
        const double dcos = ddot / (std::sqrt(dna * dnb) + 1e-30);
        check_true(dcos >= 0.99999, "dense_bf16_matmul matches FP64 reference (cos=" + std::to_string(dcos) + ")");
        check_true(canary_ok, "dense_bf16_matmul preserves ldy stride canary");
    }
}

void test_scalar_q4nx_fallbacks() {
    // Exercise the non-AVX-512 scalar fallback implementations of dequant_block_row,
    // dequant_submatrix_bf16, matmul_vec_fused, matmul_vec_swiglu_fused, and matmul.
    auto fill_qmat = [](qmat& m, std::vector<uint8_t>& buf, int rows, int cols,
                        bool is_signed, int slice_rb, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> scale_dist(0.01f, 0.08f);
        std::uniform_real_distribution<float> min_dist(-0.25f, 0.25f);
        std::uniform_int_distribution<int> byte_dist(0, 255);

        m.rows = rows;
        m.cols = cols;
        m.is_signed = is_signed;
        m.vblocks = 2;
        m.slice_rb = slice_rb;

        const int rbs = rows / QB_ROWS;
        const int cbs = cols / QB_COLS;
        const int per_slice = slice_rb > 0 ? slice_rb : rbs;
        const size_t one_slice = static_cast<size_t>(per_slice) * cbs * QB_BYTES;
        m.slice_stride = slice_rb > 0 ? 2 * one_slice : 0;
        buf.assign(slice_rb > 0 ? static_cast<size_t>(rbs / per_slice) * 2 * one_slice : one_slice, 0);
        m.base = buf.data();
        for (int rb = 0; rb < rbs; ++rb) {
            for (int cb = 0; cb < cbs; ++cb) {
                uint8_t* blk = const_cast<uint8_t*>(m.block(rb, cb));
                uint16_t* sc = reinterpret_cast<uint16_t*>(blk);
                uint16_t* mn = sc + 8 * 32;
                uint8_t* qs = blk + 1024;
                for (int i = 0; i < 8 * 32; ++i) {
                    float sv = scale_dist(rng);
                    if (is_signed && (i & 1)) sv = -sv;
                    sc[i] = f2bf(sv);
                    mn[i] = is_signed ? f2bf(0.0f) : f2bf(min_dist(rng));
                }
                for (int i = 0; i < 4096; ++i) qs[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    };

    // Independent nibble-level FP64 oracle for one Q4NX matrix W[rows, cols].
    auto dequant_oracle = [](const qmat& m) {
        std::vector<double> w(static_cast<size_t>(m.rows) * m.cols, 0.0);
        const int rbs = m.rows / QB_ROWS;
        const int cbs = m.cols / QB_COLS;
        for (int rb = 0; rb < rbs; ++rb) {
            for (int cb = 0; cb < cbs; ++cb) {
                const uint8_t* blk = m.block(rb, cb);
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
                const uint16_t* mn = sc + 8 * 32;
                const uint8_t* qs = blk + 1024;
                for (int g = 0; g < 8; ++g) {
                    for (int c = g * QB_GROUP; c < (g + 1) * QB_GROUP; ++c) {
                        const int col = cb * QB_COLS + c;
                        for (int p = 0; p < 2; ++p) {
                            const uint8_t* b8 = qs + (static_cast<size_t>(p) * QB_COLS + c) * 8;
                            for (int j = 0; j < 8; ++j) {
                                int qlo = b8[j] & 0x0F;
                                int qhi = (b8[j] >> 4) & 0x0F;
                                if (m.is_signed) {
                                    qlo = (qlo ^ 8) - 8;
                                    qhi = (qhi ^ 8) - 8;
                                }
                                const int r0 = p * 16 + 2 * j;
                                const int r1 = r0 + 1;
                                const double v0 = m.is_signed
                                    ? static_cast<double>(bf2f(sc[g * 32 + r0])) * qlo
                                    : static_cast<double>(bf2f(sc[g * 32 + r0])) * qlo + static_cast<double>(bf2f(mn[g * 32 + r0]));
                                const double v1 = m.is_signed
                                    ? static_cast<double>(bf2f(sc[g * 32 + r1])) * qhi
                                    : static_cast<double>(bf2f(sc[g * 32 + r1])) * qhi + static_cast<double>(bf2f(mn[g * 32 + r1]));
                                w[static_cast<size_t>(rb * QB_ROWS + r0) * m.cols + col] = v0;
                                w[static_cast<size_t>(rb * QB_ROWS + r1) * m.cols + col] = v1;
                            }
                        }
                    }
                }
            }
        }
        return w;
    };

    std::mt19937 rng(2026);
    std::normal_distribution<float> xdist(0.0f, 0.5f);
    for (bool is_signed : {true, false}) {
        const std::string kind = is_signed ? "scalar_q4_0" : "scalar_q4_1";
        const int rows = 128, cols = 256;
        qmat W{};
        std::vector<uint8_t> storage;
        fill_qmat(W, storage, rows, cols, is_signed, 2, is_signed ? 11 : 22);
        const auto w_ref = dequant_oracle(W);

        // 1. Strided dequant_submatrix_bf16 + canary
        const int stride = cols + 32;
        const uint16_t kCanary = 0xBEEF;
        std::vector<uint16_t> sub(static_cast<size_t>(rows) * stride, kCanary);
        dequant_submatrix_bf16(sub.data(), W, 0, 0, rows, cols, stride);
        bool sub_ok = true;
        for (int r = 0; r < rows && sub_ok; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (sub[static_cast<size_t>(r) * stride + c] != f2bf(static_cast<float>(w_ref[static_cast<size_t>(r) * cols + c]))) {
                    sub_ok = false;
                    break;
                }
            }
            for (int c = cols; c < stride && sub_ok; ++c) {
                if (sub[static_cast<size_t>(r) * stride + c] != kCanary) sub_ok = false;
            }
        }
        check_true(sub_ok, kind + ": dequant_submatrix_bf16 exact and canary intact");

        // 2. matmul (L = 1 fused + L = 3 strided)
        for (int L : {1, 3}) {
            const int ldx = cols + 8, ldy = rows + 4;
            std::vector<uint16_t> x(static_cast<size_t>(L) * ldx, 0x7FC0u);
            std::vector<uint16_t> y(static_cast<size_t>(L) * ldy, kCanary);
            for (int l = 0; l < L; ++l)
                for (int k = 0; k < cols; ++k)
                    x[static_cast<size_t>(l) * ldx + k] = f2bf(xdist(rng));
            matmul(y.data(), ldy, W, x.data(), ldx, L);
            double dot = 0.0, na = 0.0, nb = 0.0;
            bool can_ok = true;
            for (int l = 0; l < L; ++l) {
                for (int r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < cols; ++k) {
                        acc += static_cast<double>(bf2f(x[static_cast<size_t>(l) * ldx + k])) *
                               w_ref[static_cast<size_t>(r) * cols + k];
                    }
                    const double got = static_cast<double>(bf2f(y[static_cast<size_t>(l) * ldy + r]));
                    dot += got * acc; na += got * got; nb += acc * acc;
                }
                if (L > 1) {
                    for (int r = rows; r < ldy; ++r) {
                        if (y[static_cast<size_t>(l) * ldy + r] != kCanary) can_ok = false;
                    }
                }
            }
            const double mcos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(mcos >= 0.99999, kind + ": matmul L=" + std::to_string(L) + " cos=" + std::to_string(mcos));
            check_true(can_ok, kind + ": matmul L=" + std::to_string(L) + " canary intact");
        }

        // 3. matmul_vec_swiglu_fused scalar fallback
        qmat Wg{};
        std::vector<uint8_t> storage_g;
        fill_qmat(Wg, storage_g, rows, cols, is_signed, 2, is_signed ? 33 : 44);
        std::vector<uint16_t> x1(cols), out_fused(rows), u_ref(rows), g_ref(rows), out_ref(rows);
        for (auto& v : x1) v = f2bf(xdist(rng));
        matmul_vec_fused(u_ref.data(), W, x1.data());
        matmul_vec_fused(g_ref.data(), Wg, x1.data());
        swiglu_bf16(out_ref.data(), g_ref.data(), u_ref.data(), static_cast<size_t>(rows));
        matmul_vec_swiglu_fused(out_fused.data(), W, Wg, x1.data());
        check_true(out_fused == out_ref, kind + ": matmul_vec_swiglu_fused bit-exact vs unfused");

        // 4. Scalar range helpers (partial split with canary preservation)
        std::vector<uint16_t> y_rng(rows, kCanary), sg_rng(rows, kCanary);
        std::vector<float> yf_rng(rows, -999.0f);
        matmul_vec_fused_range(y_rng.data(), W, x1.data(), 1, 3);
        matmul_vec_fused_f32_range(yf_rng.data(), W, x1.data(), 1, 3);
        matmul_vec_swiglu_fused_range(sg_rng.data(), W, Wg, x1.data(), 1, 3);
        bool rng_ok = true;
        for (int i = 0; i < rows; ++i) {
            if (i >= 32 && i < 96) {
                if (y_rng[i] != u_ref[i] || f2bf(yf_rng[i]) != u_ref[i] || sg_rng[i] != out_ref[i]) {
                    rng_ok = false;
                }
            } else {
                if (y_rng[i] != kCanary || yf_rng[i] != -999.0f || sg_rng[i] != kCanary) {
                    rng_ok = false;
                }
            }
        }
        check_true(rng_ok, kind + ": scalar range helpers match full + preserve canaries");

        // 5. Scalar matmul_vec_pick_bf16 bit-exact parity vs full matmul_vec_fused
        {
            const int picks[] = {0, 15, 31, 64, rows - 1, 15, -3, rows};
            float got_pick[8];
            std::fill_n(got_pick, 8, -123.0f);
            matmul_vec_pick_bf16(got_pick, W, x1.data(), picks, 8);
            bool pick_ok = true;
            for (int i = 0; i < 8; ++i) {
                const float exp = (picks[i] >= 0 && picks[i] < rows) ? bf2f(u_ref[picks[i]]) : 0.0f;
                if (got_pick[i] != exp) pick_ok = false;
            }
            check_true(pick_ok, kind + ": scalar matmul_vec_pick_bf16 bit-exact vs full matmul_vec_fused");
        }
    }
}

void test_mapped_q4nx_and_embedding() {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "flm_test_mapped_q4nx_012";
    const fs::path valid_p = base.string() + "_valid.q4nx";
    const fs::path trunc_p = base.string() + "_trunc.q4nx";
    const fs::path badjson_p = base.string() + "_badjson.q4nx";

    struct Cleanup {
        std::vector<fs::path> paths;
        ~Cleanup() {
            std::error_code ec;
            for (const auto& p : paths) fs::remove(p, ec);
        }
    } cleanup{{valid_p, trunc_p, badjson_p}};

    const int vocab = 17;
    const int d_model = 64;
    const size_t emb_bytes = static_cast<size_t>(vocab) * d_model * sizeof(uint16_t);
    const size_t w_bytes = 256;

    std::vector<uint16_t> emb_data(static_cast<size_t>(vocab) * d_model);
    for (size_t i = 0; i < emb_data.size(); ++i) {
        emb_data[i] = static_cast<uint16_t>(0x3C00u + (i & 0x0FFFu));
    }
    std::vector<uint8_t> w_data(w_bytes);
    for (size_t i = 0; i < w_bytes; ++i) {
        w_data[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    }

    nlohmann::json hdr;
    hdr["__metadata__"] = {{"format", "q4nx"}};
    hdr["token_embd.weight"] = {
        {"dtype", "BF16"},
        {"shape", {vocab, d_model}},
        {"data_offsets", {0, emb_bytes}}
    };
    hdr["blk.0.attn_q.weight"] = {
        {"dtype", "Q4NX"},
        {"shape", {32, 256}},
        {"data_offsets", {emb_bytes, emb_bytes + w_bytes}}
    };
    hdr["token_embd_fp16.weight"] = {
        {"dtype", "F16"},
        {"shape", {vocab, d_model}},
        {"data_offsets", {0, emb_bytes}}
    };
    const std::string hdr_str = hdr.dump();
    const uint64_t hdr_len = hdr_str.size();

    {
        std::ofstream ofs(valid_p, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
        ofs.write(reinterpret_cast<const char*>(emb_data.data()), static_cast<std::streamsize>(emb_bytes));
        ofs.write(reinterpret_cast<const char*>(w_data.data()), static_cast<std::streamsize>(w_bytes));
    }

    MappedEmbedding emb;
    {
        MappedQ4nxReader reader;
        check_true(reader.open(valid_p.string()), "MappedQ4nxReader::open valid file");
        check_true(reader.valid() && reader.tensor_count() == 3, "MappedQ4nxReader tensor count == 3");
        check_true(reader.has_tensor("token_embd.weight"), "has token_embd.weight");
        check_true(reader.has_tensor("blk.0.attn_q.weight"), "has blk.0.attn_q.weight");
        check_true(!reader.has_tensor("missing.weight"), "does not have missing.weight");

        reader.prefetch_tensor("blk.0.attn_q.weight");
        const auto* ws = reader.view("blk.0.attn_q.weight");
        check_true(ws != nullptr && ws->byte_size == w_bytes && ws->dtype == "Q4NX", "view blk.0.attn_q metadata");
        check_true(ws != nullptr && std::memcmp(ws->data, w_data.data(), w_bytes) == 0, "view blk.0.attn_q bytes");

        // Mismatched dims and non-BF16 dtypes must fail cleanly.
        MappedEmbedding bad_emb;
        check_true(!reader.open_embedding("token_embd.weight", vocab + 1, d_model, bad_emb),
                   "open_embedding rejects size mismatch");
        check_true(!reader.open_embedding("token_embd_fp16.weight", vocab, d_model, bad_emb) && !bad_emb.valid(),
                   "open_embedding rejects non-BF16 dtype");
        check_true(reader.open_embedding("token_embd.weight", vocab, d_model, emb),
                   "open_embedding succeeds on exact match");
    }
    // Reader is now closed/unmapped; MappedEmbedding must remain valid independently.
    check_true(emb.valid() && emb.vocab_size() == vocab && emb.d_model() == d_model,
               "MappedEmbedding remains valid after reader close");
    const int toks[] = {-1, 0, 5, 16, 99};
    emb.prefetch_tokens(toks, 5);
    check_true(emb.row_ptr(-1) == nullptr && emb.row_ptr(vocab) == nullptr, "MappedEmbedding rejects out-of-range");
    std::vector<uint16_t> row(d_model, 0);
    for (int t : {0, 5, 16}) {
        check_true(emb.lookup(t, row.data()), "MappedEmbedding::lookup succeeds");
        check_true(std::memcmp(row.data(), emb_data.data() + static_cast<size_t>(t) * d_model,
                               static_cast<size_t>(d_model) * sizeof(uint16_t)) == 0,
                   "MappedEmbedding::lookup exact row bytes");
    }

    // Truncated file (claims full data_offsets in header but file is cut short) must fail cleanly.
    {
        std::ofstream ofs(trunc_p, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
        ofs.write(reinterpret_cast<const char*>(emb_data.data()), 16);
    }
    {
        MappedQ4nxReader r;
        check_true(!r.open(trunc_p.string()) && !r.valid(), "MappedQ4nxReader rejects truncated payload");
        MappedEmbedding e;
        check_true(!e.open(trunc_p.string(), 8 + hdr_len, vocab, d_model) && !e.valid(),
                   "MappedEmbedding rejects truncated file");
    }

    // Malformed JSON header must fail cleanly.
    {
        const std::string bad = "{not-valid-json";
        const uint64_t blen = bad.size();
        std::ofstream ofs(badjson_p, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&blen), sizeof(blen));
        ofs.write(bad.data(), static_cast<std::streamsize>(blen));
    }
    {
        MappedQ4nxReader r;
        check_true(!r.open(badjson_p.string()), "MappedQ4nxReader rejects invalid JSON");
        check_true(!r.open((base.string() + "_nonexistent.q4nx")), "MappedQ4nxReader rejects missing file");
    }

    // Zero-copy Q4NX vblocks=2 and interleaved up/gate reorder helpers.
    {
        const int rows = 128, cols = 512;
        const size_t one_bytes = static_cast<size_t>(rows / QB_ROWS) * (cols / QB_COLS) * QB_BYTES;
        std::vector<uint8_t> plain_up(one_bytes), plain_gate(one_bytes);
        for (size_t i = 0; i < one_bytes; ++i) {
            plain_up[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
            plain_gate[i] = static_cast<uint8_t>((i * 73u + 29u) & 0xFFu);
        }
        std::vector<uint8_t> v2_out(one_bytes, 0);
        check_true(reorder_q4nx_vblocks2(v2_out.data(), plain_up.data(), one_bytes, cols),
                   "reorder_q4nx_vblocks2 succeeds");
        check_true(!reorder_q4nx_vblocks2(v2_out.data(), plain_up.data(), one_bytes - QB_BYTES, cols),
                   "reorder_q4nx_vblocks2 rejects odd row-block count");
        qmat m_plain{plain_up.data(), rows, cols, true, 1, 0, 0};
        qmat m_v2{v2_out.data(), rows, cols, true, 2, 0, 0};
        bool blk_ok = true;
        for (int rb = 0; rb < rows / QB_ROWS && blk_ok; ++rb) {
            for (int cb = 0; cb < cols / QB_COLS && blk_ok; ++cb) {
                if (std::memcmp(m_plain.block(rb, cb), m_v2.block(rb, cb), QB_BYTES) != 0) blk_ok = false;
            }
        }
        check_true(blk_ok, "reorder_q4nx_vblocks2 matches plain vblocks=1 blocks");

        const int slice_rows = 64;
        std::vector<uint8_t> ug_out(2 * one_bytes, 0);
        check_true(reorder_q4nx_up_gate_vblocks2(ug_out.data(), plain_up.data(), plain_gate.data(),
                                                 one_bytes, cols, rows, slice_rows),
                   "reorder_q4nx_up_gate_vblocks2 succeeds");
        check_true(!reorder_q4nx_up_gate_vblocks2(ug_out.data(), plain_up.data(), plain_gate.data(),
                                                  one_bytes, cols, rows, 32),
                   "reorder_q4nx_up_gate_vblocks2 rejects slice_rows not multiple of 64");
        const size_t sb = one_bytes / (rows / slice_rows);
        qmat m_up{ug_out.data(), rows, cols, true, 2, slice_rows / QB_ROWS, 2 * sb};
        qmat m_gt{ug_out.data() + sb, rows, cols, true, 2, slice_rows / QB_ROWS, 2 * sb};
        qmat m_gt_plain{plain_gate.data(), rows, cols, true, 1, 0, 0};
        bool ug_ok = true;
        for (int rb = 0; rb < rows / QB_ROWS && ug_ok; ++rb) {
            for (int cb = 0; cb < cols / QB_COLS && ug_ok; ++cb) {
                if (std::memcmp(m_plain.block(rb, cb), m_up.block(rb, cb), QB_BYTES) != 0 ||
                    std::memcmp(m_gt_plain.block(rb, cb), m_gt.block(rb, cb), QB_BYTES) != 0) {
                    ug_ok = false;
                }
            }
        }
        check_true(ug_ok, "reorder_q4nx_up_gate_vblocks2 matches interleaved up/gate qmat views");

        // Non-positive L guard in scalar matmul.
        uint16_t sentinel = 0xCAFE;
        matmul(&sentinel, rows, m_v2, &sentinel, cols, 0);
        matmul(&sentinel, rows, m_v2, &sentinel, cols, -3);
        check_true(sentinel == 0xCAFE, "scalar matmul ignores L <= 0 cleanly");
    }
}

void test_repack_32x128_and_16x128() {
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.25f);
    std::uniform_real_distribution<float> mn_dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    auto fill_raw_32x128 = [&](int rows, int cols) {
        const int rbs = rows / QB32x128_ROWS;
        const int cbs = cols / QB32x128_COLS;
        std::vector<uint8_t> buf(static_cast<size_t>(rbs) * cbs * QB32x128_BYTES);
        for (int rb = 0; rb < rbs; ++rb) {
            for (int cb = 0; cb < cbs; ++cb) {
                uint8_t* blk = buf.data() + (static_cast<size_t>(rb) * cbs + cb) * QB32x128_BYTES;
                uint16_t* sc = reinterpret_cast<uint16_t*>(blk);
                uint16_t* mn = sc + 4 * 32;
                uint8_t* qs = blk + 512;
                for (int i = 0; i < 4 * 32; ++i) {
                    sc[i] = f2bf(sc_dist(rng));
                    mn[i] = f2bf(mn_dist(rng));
                }
                for (int i = 0; i < 2048; ++i) qs[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
        return buf;
    };

    auto dequant_raw_32x128_oracle = [](const uint8_t* src, int rows, int cols) {
        std::vector<uint16_t> out(static_cast<size_t>(rows) * cols, 0);
        const int rbs = rows / QB32x128_ROWS;
        const int cbs = cols / QB32x128_COLS;
        for (int rb = 0; rb < rbs; ++rb) {
            for (int cb = 0; cb < cbs; ++cb) {
                const uint8_t* blk = src + (static_cast<size_t>(rb) * cbs + cb) * QB32x128_BYTES;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
                const uint16_t* mn = sc + 4 * 32;
                const uint8_t* qs = blk + 512;
                for (int g = 0; g < 4; ++g) {
                    for (int c = g * 32; c < (g + 1) * 32; ++c) {
                        for (int p = 0; p < 2; ++p) {
                            const uint8_t* b8 = qs + (static_cast<size_t>(p) * 128 + c) * 8;
                            for (int j = 0; j < 8; ++j) {
                                const int r0 = p * 16 + 2 * j;
                                const int r1 = r0 + 1;
                                const int qlo = b8[j] & 0x0F;
                                const int qhi = (b8[j] >> 4) & 0x0F;
                                out[static_cast<size_t>(rb * 32 + r0) * cols + cb * 128 + c] =
                                    f2bf(bf2f(sc[g * 32 + r0]) * static_cast<float>(qlo) + bf2f(mn[g * 32 + r0]));
                                out[static_cast<size_t>(rb * 32 + r1) * cols + cb * 128 + c] =
                                    f2bf(bf2f(sc[g * 32 + r1]) * static_cast<float>(qhi) + bf2f(mn[g * 32 + r1]));
                            }
                        }
                    }
                }
            }
        }
        return out;
    };

    // 1. 32x128 -> 32x256 (exact + padded odd row-block & odd col128-block)
    for (const auto& cfg : std::vector<std::array<int, 4>>{{64, 256, 64, 256}, {96, 384, 128, 512}}) {
        const int sr = cfg[0], sc = cfg[1], dr = cfg[2], dc = cfg[3];
        const auto raw = fill_raw_32x128(sr, sc);
        const auto oracle = dequant_raw_32x128_oracle(raw.data(), sr, sc);
        std::vector<uint8_t> dst(static_cast<size_t>(dr / QB_ROWS) * (dc / QB_COLS) * QB_BYTES, 0xAA);
        check_true(repack_q4nx_32x128_to_32x256_vblocks2(dst.data(), raw.data(), sr, sc, dr, dc),
                   "repack_q4nx_32x128_to_32x256_vblocks2 succeeds");
        qmat m{dst.data(), dr, dc, false, 2, 0, 0};
        std::vector<uint16_t> got(static_cast<size_t>(dr) * dc, 0xBEEF);
        dequant_submatrix_bf16(got.data(), m, 0, 0, dr, dc, dc);
        bool ok = true;
        for (int r = 0; r < dr && ok; ++r) {
            for (int c = 0; c < dc; ++c) {
                const uint16_t exp = (r < sr && c < sc) ? oracle[static_cast<size_t>(r) * sc + c] : 0u;
                if (got[static_cast<size_t>(r) * dc + c] != exp) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "repack_q4nx_32x128_to_32x256_vblocks2 bit-exact + zero-padded");
    }
    // Invalid dimensions must fail cleanly.
    uint8_t dummy = 0;
    check_true(!repack_q4nx_32x128_to_32x256_vblocks2(&dummy, &dummy, 32, 256, 32, 256),
               "repack_32x128 rejects dst_rows not multiple of 64");
    check_true(!repack_q4nx_32x128_to_32x256_vblocks2(&dummy, &dummy, 64, 128, 64, 128),
               "repack_32x128 rejects dst_cols not multiple of 256");

    auto fill_raw_16x128 = [&](int rows, int cols) {
        const int rbs = rows / QB16x128_ROWS;
        const int cbs = cols / QB16x128_COLS;
        std::vector<uint8_t> buf(static_cast<size_t>(rbs) * cbs * QB16x128_BYTES);
        for (int rb = 0; rb < rbs; ++rb) {
            for (int cb = 0; cb < cbs; ++cb) {
                uint8_t* blk = buf.data() + (static_cast<size_t>(rb) * cbs + cb) * QB16x128_BYTES;
                uint16_t* sc = reinterpret_cast<uint16_t*>(blk);
                uint16_t* mn = sc + 4 * 16;
                uint8_t* qs = blk + 256;
                for (int i = 0; i < 4 * 16; ++i) {
                    sc[i] = f2bf(sc_dist(rng));
                    mn[i] = f2bf(mn_dist(rng));
                }
                for (int i = 0; i < 1024; ++i) qs[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
        return buf;
    };

    auto dequant_raw_16x128_oracle = [](const uint8_t* src, int rows, int cols) {
        std::vector<uint16_t> out(static_cast<size_t>(rows) * cols, 0);
        const int rbs = rows / QB16x128_ROWS;
        const int cbs = cols / QB16x128_COLS;
        for (int rb = 0; rb < rbs; ++rb) {
            for (int cb = 0; cb < cbs; ++cb) {
                const uint8_t* blk = src + (static_cast<size_t>(rb) * cbs + cb) * QB16x128_BYTES;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
                const uint16_t* mn = sc + 4 * 16;
                const uint8_t* qs = blk + 256;
                for (int g = 0; g < 4; ++g) {
                    for (int c = g * 32; c < (g + 1) * 32; ++c) {
                        const uint8_t* b8 = qs + static_cast<size_t>(c) * 8;
                        for (int j = 0; j < 8; ++j) {
                            const int r0 = 2 * j;
                            const int r1 = r0 + 1;
                            const int qlo = b8[j] & 0x0F;
                            const int qhi = (b8[j] >> 4) & 0x0F;
                            out[static_cast<size_t>(rb * 16 + r0) * cols + cb * 128 + c] =
                                f2bf(bf2f(sc[g * 16 + r0]) * static_cast<float>(qlo) + bf2f(mn[g * 16 + r0]));
                            out[static_cast<size_t>(rb * 16 + r1) * cols + cb * 128 + c] =
                                f2bf(bf2f(sc[g * 16 + r1]) * static_cast<float>(qhi) + bf2f(mn[g * 16 + r1]));
                        }
                    }
                }
            }
        }
        return out;
    };

    // 2. 16x128 -> 32x256 (exact + Gemma3-style padded odd 16-row & odd 128-col blocks)
    for (const auto& cfg : std::vector<std::array<int, 4>>{{64, 256, 64, 256}, {80, 384, 128, 512}}) {
        const int sr = cfg[0], sc = cfg[1], dr = cfg[2], dc = cfg[3];
        const auto raw = fill_raw_16x128(sr, sc);
        const auto oracle = dequant_raw_16x128_oracle(raw.data(), sr, sc);
        std::vector<uint8_t> dst(static_cast<size_t>(dr / QB_ROWS) * (dc / QB_COLS) * QB_BYTES, 0xAA);
        check_true(repack_q4nx_16x128_to_32x256_vblocks2(dst.data(), raw.data(), sr, sc, dr, dc),
                   "repack_q4nx_16x128_to_32x256_vblocks2 succeeds");
        qmat m{dst.data(), dr, dc, false, 2, 0, 0};
        std::vector<uint16_t> got(static_cast<size_t>(dr) * dc, 0xBEEF);
        dequant_submatrix_bf16(got.data(), m, 0, 0, dr, dc, dc);
        bool ok = true;
        for (int r = 0; r < dr && ok; ++r) {
            for (int c = 0; c < dc; ++c) {
                const uint16_t exp = (r < sr && c < sc) ? oracle[static_cast<size_t>(r) * sc + c] : 0u;
                if (got[static_cast<size_t>(r) * dc + c] != exp) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "repack_q4nx_16x128_to_32x256_vblocks2 bit-exact + zero-padded");
    }

    // 3. Interleaved 16x128 up+gate repacker (Gemma3-style slice_rows=256, odd col128 padded to 256)
    {
        const int rows = 512, sc = 384, dc = 512, slice_rows = 256;
        const auto raw_up = fill_raw_16x128(rows, sc);
        const auto raw_gt = fill_raw_16x128(rows, sc);
        const auto ora_up = dequant_raw_16x128_oracle(raw_up.data(), rows, sc);
        const auto ora_gt = dequant_raw_16x128_oracle(raw_gt.data(), rows, sc);
        const size_t slice_dst_bytes = static_cast<size_t>(slice_rows / QB_ROWS) * (dc / QB_COLS) * QB_BYTES;
        std::vector<uint8_t> dst(static_cast<size_t>(rows / slice_rows) * 2 * slice_dst_bytes, 0x55);
        check_true(repack_q4nx_16x128_up_gate_vblocks2(dst.data(), raw_up.data(), raw_gt.data(), rows, sc, dc, slice_rows),
                   "repack_q4nx_16x128_up_gate_vblocks2 succeeds");
        qmat w_up{dst.data(), rows, dc, false, 2, slice_rows / QB_ROWS, 2 * slice_dst_bytes};
        qmat w_gt{dst.data() + slice_dst_bytes, rows, dc, false, 2, slice_rows / QB_ROWS, 2 * slice_dst_bytes};
        std::vector<uint16_t> got_up(static_cast<size_t>(rows) * dc), got_gt(static_cast<size_t>(rows) * dc);
        dequant_submatrix_bf16(got_up.data(), w_up, 0, 0, rows, dc, dc);
        dequant_submatrix_bf16(got_gt.data(), w_gt, 0, 0, rows, dc, dc);
        bool ok = true;
        for (int r = 0; r < rows && ok; ++r) {
            for (int c = 0; c < dc; ++c) {
                const uint16_t eu = (c < sc) ? ora_up[static_cast<size_t>(r) * sc + c] : 0u;
                const uint16_t eg = (c < sc) ? ora_gt[static_cast<size_t>(r) * sc + c] : 0u;
                if (got_up[static_cast<size_t>(r) * dc + c] != eu ||
                    got_gt[static_cast<size_t>(r) * dc + c] != eg) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "repack_q4nx_16x128_up_gate_vblocks2 interleaved views bit-exact + zero-padded");
    }
}

void test_geglu_partial_rope_bias_and_linear_gqa() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. gelu_tanh_f32 extreme & finite checks + geglu_bf16
    check_true(gelu_tanh_f32(-1e20f) == 0.0f && std::isfinite(gelu_tanh_f32(-1e20f)), "gelu_tanh_f32(-1e20) == 0");
    check_true(gelu_tanh_f32(1e20f) == 1e20f && std::isfinite(gelu_tanh_f32(1e20f)), "gelu_tanh_f32(+1e20) == x");
    check_true(gelu_tanh_f32(0.0f) == 0.0f, "gelu_tanh_f32(0) == 0");
    {
        const double x = 0.75;
        const double ref = 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979323846) * (x + 0.044715 * x * x * x)));
        check_true(std::fabs(gelu_tanh_f32(static_cast<float>(x)) - ref) < 1e-6, "gelu_tanh_f32(0.75) accurate");
        // Negative tail where (1 + tanh(u)) suffers catastrophic cancellation in FP32.
        for (double nx : {-4.375, -5.03125, -5.53125, -8.0}) {
            const double u = std::sqrt(2.0 / 3.14159265358979323846) * (nx + 0.044715 * nx * nx * nx);
            const double nref = nx / (1.0 + std::exp(-2.0 * u));
            const float got = gelu_tanh_f32(static_cast<float>(nx));
            const double rel = std::fabs(static_cast<double>(got) - nref) / std::fabs(nref);
            check_true(std::isfinite(got) && rel < 1e-4,
                       "gelu_tanh_f32 negative-tail relative accuracy at x=" + std::to_string(nx));
        }
        // Just inside clamping bounds must remain finite (no exp overflow).
        check_true(std::isfinite(gelu_tanh_f32(-9.9999f)) && std::isfinite(gelu_tanh_f32(9.9999f)),
                   "gelu_tanh_f32 near clamp bounds remains finite");
    }
    {
        const int n = 128;
        std::vector<uint16_t> gate(n), up(n), out(n);
        for (int i = 0; i < n; ++i) {
            gate[i] = f2bf(dist(rng));
            up[i] = f2bf(dist(rng));
        }
        geglu_bf16(out.data(), gate.data(), up.data(), static_cast<size_t>(n));
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            const uint16_t exp = f2bf(bf2f(f2bf(gelu_tanh_f32(bf2f(gate[i])))) * bf2f(up[i]));
            if (out[i] != exp) ok = false;
        }
        check_true(ok, "geglu_bf16 exact vs scalar reference");
    }

    // 2. add_bias_rows_bf16 with strided rows + canary check
    {
        const int rows = 5, cols = 37, ldy = 48;
        const uint16_t kCanary = 0xBEEF;
        std::vector<uint16_t> y(static_cast<size_t>(rows) * ldy, kCanary);
        std::vector<uint16_t> ref = y;
        std::vector<uint16_t> bias(cols);
        for (int c = 0; c < cols; ++c) bias[c] = f2bf(dist(rng));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint16_t v = f2bf(dist(rng));
                y[static_cast<size_t>(r) * ldy + c] = v;
                ref[static_cast<size_t>(r) * ldy + c] = f2bf(bf2f(v) + bf2f(bias[c]));
            }
        }
        add_bias_rows_bf16(y.data(), ldy, bias.data(), rows, cols);
        check_true(y == ref, "add_bias_rows_bf16 matches reference and preserves stride canaries");
    }

    // 3. rope_head_partial (Phi-4: dh=128, rotary_dim=96, scaled cos/sin)
    {
        const int dh = 128, rotary_dim = 96, half = rotary_dim / 2;
        const float rope_scale = 1.1902380714238083f;
        std::vector<uint16_t> h(dh), h_orig(dh);
        std::vector<float> cosv(half), sinv(half);
        for (int i = 0; i < dh; ++i) h[i] = h_orig[i] = f2bf(dist(rng));
        for (int i = 0; i < half; ++i) {
            const float ang = 0.03f * static_cast<float>(i + 1) * 7.0f;
            cosv[i] = std::cos(ang) * rope_scale;
            sinv[i] = std::sin(ang) * rope_scale;
        }
        rope_head_partial(h.data(), cosv.data(), sinv.data(), dh, rotary_dim);
        bool ok = true;
        for (int i = 0; i < half; ++i) {
            const float a = bf2f(h_orig[i]);
            const float b = bf2f(h_orig[i + half]);
            const uint16_t e0 = f2bf(a * cosv[i] - b * sinv[i]);
            const uint16_t e1 = f2bf(b * cosv[i] + a * sinv[i]);
            if (h[i] != e0 || h[i + half] != e1) ok = false;
        }
        for (int i = rotary_dim; i < dh; ++i) {
            if (h[i] != h_orig[i]) ok = false;
        }
        check_true(ok, "rope_head_partial rotates [0..96) and leaves [96..128) untouched");
    }

    // 4. gqa_attention_linear_host: global GQA (nkv=2) AND circular sliding-window MQA (nkv=1, wrap-around)
    auto verify_linear_gqa = [&](uint32_t nh, uint32_t nkv, uint32_t dh, int total_len, int window_size, const char* label) {
        const uint32_t dq = nh * dh;
        const uint32_t dk = nkv * dh;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int cache_cap = (window_size > 0) ? window_size : total_len;
        std::vector<uint16_t> q_all(static_cast<size_t>(total_len) * dq);
        std::vector<uint16_t> k_all(static_cast<size_t>(total_len) * dk);
        std::vector<uint16_t> v_all(static_cast<size_t>(total_len) * dk);
        for (auto& x : q_all) x = f2bf(dist(rng) * 0.5f);
        for (auto& x : k_all) x = f2bf(dist(rng) * 0.5f);
        for (auto& x : v_all) x = f2bf(dist(rng) * 0.5f);

        std::vector<uint16_t> k_cache(static_cast<size_t>(cache_cap) * dk, 0);
        std::vector<uint16_t> v_cache(static_cast<size_t>(cache_cap) * dk, 0);
        std::vector<uint16_t> out(static_cast<size_t>(total_len) * dq, 0);

        // Run first half as a batch prefill, then remaining tokens one-by-one (testing circular overwrite for window_size > 0).
        const int split = std::min(total_len, std::max(1, window_size > 0 ? window_size - 1 : total_len - 2));
        for (int p = 0; p < split; ++p) {
            const int slot = (window_size > 0) ? (p % window_size) : p;
            std::memcpy(k_cache.data() + static_cast<size_t>(slot) * dk, k_all.data() + static_cast<size_t>(p) * dk, dk * sizeof(uint16_t));
            std::memcpy(v_cache.data() + static_cast<size_t>(slot) * dk, v_all.data() + static_cast<size_t>(p) * dk, dk * sizeof(uint16_t));
        }
        gqa_attention_linear_host(out.data(), q_all.data(), k_cache.data(), v_cache.data(), split, 0, nh, nkv, dh, scale, window_size);
        for (int p = split; p < total_len; ++p) {
            const int slot = (window_size > 0) ? (p % window_size) : p;
            std::memcpy(k_cache.data() + static_cast<size_t>(slot) * dk, k_all.data() + static_cast<size_t>(p) * dk, dk * sizeof(uint16_t));
            std::memcpy(v_cache.data() + static_cast<size_t>(slot) * dk, v_all.data() + static_cast<size_t>(p) * dk, dk * sizeof(uint16_t));
            gqa_attention_linear_host(out.data() + static_cast<size_t>(p) * dq,
                                      q_all.data() + static_cast<size_t>(p) * dq,
                                      k_cache.data(), v_cache.data(), 1, p, nh, nkv, dh, scale, window_size);
        }

        // Independent FP64 causal / sliding-window oracle directly over k_all/v_all.
        const uint32_t rep = nh / nkv;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int p = 0; p < total_len; ++p) {
            const int j_lo = (window_size > 0) ? std::max(0, p - window_size + 1) : 0;
            for (uint32_t hd = 0; hd < nh; ++hd) {
                const uint32_t kh = hd / rep;
                std::vector<double> sc(static_cast<size_t>(p - j_lo + 1), 0.0);
                double mx = -1e300;
                for (int j = j_lo; j <= p; ++j) {
                    double d = 0.0;
                    for (uint32_t c = 0; c < dh; ++c) {
                        d += static_cast<double>(bf2f(q_all[static_cast<size_t>(p) * dq + hd * dh + c])) *
                             static_cast<double>(bf2f(k_all[static_cast<size_t>(j) * dk + kh * dh + c]));
                    }
                    sc[static_cast<size_t>(j - j_lo)] = d * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(j - j_lo)]);
                }
                double sum = 0.0;
                for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                for (uint32_t c = 0; c < dh; ++c) {
                    double acc = 0.0;
                    for (int j = j_lo; j <= p; ++j) {
                        acc += (sc[static_cast<size_t>(j - j_lo)] / sum) *
                               static_cast<double>(bf2f(v_all[static_cast<size_t>(j) * dk + kh * dh + c]));
                    }
                    const double got = static_cast<double>(bf2f(out[static_cast<size_t>(p) * dq + hd * dh + c]));
                    dot += got * acc; na += got * got; nb += acc * acc;
                }
            }
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        check_true(cos >= 0.9999, std::string(label) + " cosine=" + std::to_string(cos));
    };

    verify_linear_gqa(16, 2, 64, 7, 0, "gqa_attention_linear_host global nkv=2");
    verify_linear_gqa(4, 1, 32, 9, 4, "gqa_attention_linear_host sliding ring nkv=1 window=4");

    // 5. gqa_attention_sliding_prefill_host: multi-token chunks crossing window_size & 2*window_size
    {
        const uint32_t nh = 4, nkv = 1, dh = 32;
        const uint32_t dq = nh * dh, dk = nkv * dh;
        const int window_size = 4;
        const int total_len = 15; // chunks {3, 6, 4, 2}: crosses W=4, >W single chunk, 2W, 3W
        const std::vector<int> chunks = {3, 6, 4, 2};
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        std::vector<uint16_t> q_all(static_cast<size_t>(total_len) * dq);
        std::vector<uint16_t> k_all(static_cast<size_t>(total_len) * dk);
        std::vector<uint16_t> v_all(static_cast<size_t>(total_len) * dk);
        for (auto& x : q_all) x = f2bf(dist(rng) * 0.5f);
        for (auto& x : k_all) x = f2bf(dist(rng) * 0.5f);
        for (auto& x : v_all) x = f2bf(dist(rng) * 0.5f);

        std::vector<uint16_t> ring_k(static_cast<size_t>(window_size) * dk, 0);
        std::vector<uint16_t> ring_v(static_cast<size_t>(window_size) * dk, 0);
        std::vector<uint16_t> out(static_cast<size_t>(total_len) * dq, 0);

        int pos0 = 0;
        for (int n : chunks) {
            gqa_attention_sliding_prefill_host(
                out.data() + static_cast<size_t>(pos0) * dq,
                q_all.data() + static_cast<size_t>(pos0) * dq,
                ring_k.data(), ring_v.data(),
                k_all.data() + static_cast<size_t>(pos0) * dk,
                v_all.data() + static_cast<size_t>(pos0) * dk,
                n, pos0, nh, nkv, dh, scale, window_size);
            for (int t = 0; t < n; ++t) {
                const int slot = (pos0 + t) % window_size;
                std::memcpy(ring_k.data() + static_cast<size_t>(slot) * dk,
                            k_all.data() + static_cast<size_t>(pos0 + t) * dk, dk * sizeof(uint16_t));
                std::memcpy(ring_v.data() + static_cast<size_t>(slot) * dk,
                            v_all.data() + static_cast<size_t>(pos0 + t) * dk, dk * sizeof(uint16_t));
            }
            pos0 += n;
        }

        const uint32_t rep = nh / nkv;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int p = 0; p < total_len; ++p) {
            const int j_lo = std::max(0, p - window_size + 1);
            for (uint32_t hd = 0; hd < nh; ++hd) {
                const uint32_t kh = hd / rep;
                std::vector<double> sc(static_cast<size_t>(p - j_lo + 1), 0.0);
                double mx = -1e300;
                for (int j = j_lo; j <= p; ++j) {
                    double d = 0.0;
                    for (uint32_t c = 0; c < dh; ++c) {
                        d += static_cast<double>(bf2f(q_all[static_cast<size_t>(p) * dq + hd * dh + c])) *
                             static_cast<double>(bf2f(k_all[static_cast<size_t>(j) * dk + kh * dh + c]));
                    }
                    sc[static_cast<size_t>(j - j_lo)] = d * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(j - j_lo)]);
                }
                double sum = 0.0;
                for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                for (uint32_t c = 0; c < dh; ++c) {
                    double acc = 0.0;
                    for (int j = j_lo; j <= p; ++j) {
                        acc += (sc[static_cast<size_t>(j - j_lo)] / sum) *
                               static_cast<double>(bf2f(v_all[static_cast<size_t>(j) * dk + kh * dh + c]));
                    }
                    const double got = static_cast<double>(bf2f(out[static_cast<size_t>(p) * dq + hd * dh + c]));
                    dot += got * acc; na += got * got; nb += acc * acc;
                }
            }
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        check_true(cos >= 0.9999, "gqa_attention_sliding_prefill_host multi-chunk wrap cosine=" + std::to_string(cos));
    }
}

} // namespace

int main() {
    test_detect_q4_signed();
    test_rms_rope_swiglu_residual();
    test_gqa_attention_and_striped_kv();
    test_scalar_q4nx_fallbacks();
    test_mapped_q4nx_and_embedding();
    test_repack_32x128_and_16x128();
    test_geglu_partial_rope_bias_and_linear_gqa();

    // Regressions: invalid head ratios, zero/negative norms, invalid qmat vblocks/nulls, and offset wrap.
    {
        uint16_t dummy[16] = {};
        rms_norm_vec(dummy, dummy, dummy, 0, 1e-6f);
        rms_norm_vec(dummy, dummy, dummy, -4, 1e-6f);
        check_true(dummy[0] == 0, "rms_norm_vec n<=0 is a safe no-op");

        // num_heads < num_kv_heads and non-divisible ratios must not divide by zero.
        gqa_bidirectional_attention_host(dummy, dummy, dummy, dummy, 1, 2, 4, 4, 0.5f, 0);
        gqa_attention_host(dummy, dummy, dummy, 1, 0, 2, 4, 4, 0, 0, 0, 0);
        gqa_attention_linear_host(dummy, dummy, dummy, dummy, 1, 0, 2, 4, 4, 0.5f, 0);
        gqa_attention_sliding_prefill_host(dummy, dummy, dummy, dummy, dummy, dummy, 1, 0, 2, 4, 4, 0.5f, 4);
        gqa_attention_linear_host(dummy, dummy, dummy, dummy, 1, 0, 5, 2, 4, 0.5f, 0);
        check_true(true, "GQA helpers safely reject invalid num_heads/num_kv_heads ratios");

        qmat bad_q{};
        bad_q.base = reinterpret_cast<const uint8_t*>(dummy);
        bad_q.rows = 32;
        bad_q.cols = 256;
        bad_q.vblocks = 0;
        check_true(detect_q4_signed(bad_q, true) == true, "detect_q4_signed rejects vblocks <= 0");
        matmul_vec_fused_range(dummy, bad_q, dummy, 0, 1);
        matmul_vec_swiglu_fused_range(dummy, bad_q, bad_q, dummy, 0, 1);
        matmul_vec_geglu_fused_range(dummy, bad_q, bad_q, dummy, 0, 1);
        dequant_submatrix_bf16(dummy, bad_q, 0, 0, 32, 256);
        check_true(true, "qmat helpers safely reject invalid vblocks/null base");

        MappedEmbedding wrap_emb;
        check_true(!wrap_emb.open("/dev/null", std::numeric_limits<size_t>::max() - 16, 4, 64),
                   "MappedEmbedding::open rejects file_offset + bytes overflow");

        // striped_kv_index must safely return 0 on num_kv_heads < 2 instead of SIGFPE.
        check_true(striped_kv_index(false, 0, 0, 0, 1, 64, 0, 0, 0, 0) == 0,
                   "striped_kv_index rejects num_kv_heads < 2");

        // Bitwise finiteness helper must reject NaN/Inf even under -ffast-math.
        check_true(host_is_finite_f32(0.42f), "host_is_finite_f32 accepts finite float");
        check_true(!host_is_finite_f32(std::numeric_limits<float>::quiet_NaN()),
                   "host_is_finite_f32 rejects NaN");
        check_true(!host_is_finite_f32(std::numeric_limits<float>::infinity()),
                   "host_is_finite_f32 rejects +Inf");
        check_true(!host_is_finite_f32(-std::numeric_limits<float>::infinity()),
                   "host_is_finite_f32 rejects -Inf");
        check_true(host_is_finite_f64(0.42), "host_is_finite_f64 accepts finite double");
        check_true(!host_is_finite_f64(std::numeric_limits<double>::quiet_NaN()),
                   "host_is_finite_f64 rejects NaN");
        check_true(!host_is_finite_f64(std::numeric_limits<double>::infinity()),
                   "host_is_finite_f64 rejects +Inf");

        // Host KV bounds helpers for striped and split layouts.
        check_true(host_kv_layer_max_rows(4096, true, 128, 128, 1024, 2048, 3072, 0) == 16,
                   "striped KV capacity == 16 rows");
        check_true(host_kv_layer_fits(4096, true, 128, 128, 1024, 2048, 3072, 0, 16),
                   "striped KV fits 16 rows");
        check_true(!host_kv_layer_fits(4096, true, 128, 128, 1024, 2048, 3072, 0, 17),
                   "striped KV rejects 17 rows");
        check_true(!host_kv_layer_fits(2048, true, 128, 128, 1024, 2048, 3072, 0, 1),
                   "striped KV rejects plane offset > buf_elems");
        check_true(host_kv_layer_max_rows(2048, false, 64, 64, 0, 0, 0, 1024) == 16,
                   "split KV capacity == 16 rows");
        check_true(!host_kv_layer_fits(2048, false, 64, 64, 0, 0, 0, 1024, 17),
                   "split KV rejects 17 rows");
        check_true(!host_kv_layer_fits(1000, false, 64, 64, 0, 0, 0, 1024, 1),
                   "split KV rejects v_offset > buf_elems");
        // Non-overlap bounds: K plane must not cross v_offset, and striped bands must not collide.
        check_true(host_kv_layer_max_rows(20 * 256, false, 256, 256, 0, 0, 0, 4 * 256) == 4,
                   "split KV caps K rows at v_offset / DK");
        check_true(host_kv_layer_max_rows(4096, true, 128, 128, 256, 2048, 3072, 0) == 4,
                   "striped KV caps rows at narrowest inter-plane gap");
        check_true(host_kv_layer_max_rows(4096, true, 128, 128, 1024, 1024, 3072, 0) == 0,
                   "striped KV rejects duplicate plane offsets");

        // qmat::valid() must reject vblocks not dividing row_blocks / slice_rb or undersized slice_stride.
        {
            std::vector<uint8_t> small_buf(2 * QB_BYTES, 0);
            qmat odd_vb2{small_buf.data(), 32, 512, true, 2, 0, 0};
            check_true(!odd_vb2.valid(), "qmat::valid rejects rows=32 with vblocks=2");
            std::vector<uint16_t> x512(512, 0), y32(32, 0);
            matmul_vec_fused(y32.data(), odd_vb2, x512.data());
            dequant_submatrix_bf16(y32.data(), odd_vb2, 0, 0, 32, 512);

            qmat bad_slice_div{small_buf.data(), 96, 256, true, 1, 2, 2 * QB_BYTES};
            check_true(!bad_slice_div.valid(), "qmat::valid rejects row_blocks not divisible by slice_rb");
            qmat bad_slice_vb{small_buf.data(), 64, 256, true, 2, 1, QB_BYTES};
            check_true(!bad_slice_vb.valid(), "qmat::valid rejects slice_rb not divisible by vblocks");
            qmat bad_slice_stride{small_buf.data(), 64, 512, true, 2, 2, QB_BYTES};
            check_true(!bad_slice_stride.valid(), "qmat::valid rejects undersized slice_stride");
        }

        // Signed int overflow guard on pos0 + n across all causal GQA host helpers,
        // plus null/stride guards in dense_bf16_matmul.
        {
            const int near_max = std::numeric_limits<int>::max() - 1;
            gqa_attention_host(dummy, dummy, dummy, 4, near_max, 2, 2, 4, 0, 16, 32, 48);
            gqa_attention_striped_segmented_host(dummy, dummy, dummy, dummy, dummy, 0, 4, near_max, 2, 2, 4, 0, 16, 32, 48);
            gqa_attention_linear_host(dummy, dummy, dummy, dummy, 4, near_max, 2, 2, 4, 0.5f, 0);
            gqa_attention_linear_host(dummy, dummy, dummy, dummy, 4, near_max, 2, 2, 4, 0.5f, 8);
            gqa_attention_sliding_prefill_host(dummy, dummy, dummy, dummy, dummy, dummy, 4, near_max, 2, 2, 4, 0.5f, 8);
            dense_bf16_matmul(nullptr, 4, dummy, 4, dummy, 4, 1, 4, 4);
            dense_bf16_matmul(dummy, 2, dummy, 4, dummy, 4, 1, 4, 4);
            check_true(true, "GQA pos0+n overflow and dense_bf16_matmul null/stride safely rejected");
        }

        // Segmented causal GQA: bit-exact match vs standalone gqa_attention_host + zero cross-prompt leakage.
        {
            const uint32_t nh = 8, nkv = 4, dh = 16;
            const uint32_t dq = nh * dh, dk = nkv * dh;
            const int prefix_len = 5;
            const int len_a = 4, len_b = 6;
            const int max_l = 32;
            const size_t band = static_cast<size_t>(max_l) * (dk / 2);
            const size_t k03 = 0, k47 = band, v03 = band * 2, v47 = band * 3;
            std::vector<uint16_t> kv_prefix(band * 4, 0);

            std::mt19937 rng(7331);
            std::normal_distribution<float> dist(0.0f, 0.6f);
            auto rand_buf = [&](size_t n) {
                std::vector<uint16_t> v(n);
                for (auto& e : v) e = f2bf(dist(rng));
                return v;
            };
            // Populate shared prefix [0, prefix_len) into kv_prefix.
            auto k_pre = rand_buf(static_cast<size_t>(prefix_len) * dk);
            auto v_pre = rand_buf(static_cast<size_t>(prefix_len) * dk);
            for (int p = 0; p < prefix_len; ++p) {
                for (uint32_t kh = 0; kh < nkv; ++kh) {
                    const size_t ko = striped_kv_index(false, kh, static_cast<uint32_t>(p), 0, nkv, dh, k03, k47, v03, v47);
                    const size_t vo = striped_kv_index(true, kh, static_cast<uint32_t>(p), 0, nkv, dh, k03, k47, v03, v47);
                    std::memcpy(kv_prefix.data() + ko, k_pre.data() + static_cast<size_t>(p) * dk + kh * dh, dh * sizeof(uint16_t));
                    std::memcpy(kv_prefix.data() + vo, v_pre.data() + static_cast<size_t>(p) * dk + kh * dh, dh * sizeof(uint16_t));
                }
            }
            const int total_rows = len_a + len_b;
            auto q_all = rand_buf(static_cast<size_t>(total_rows) * dq);
            auto k_all = rand_buf(static_cast<size_t>(total_rows) * dk);
            auto v_all = rand_buf(static_cast<size_t>(total_rows) * dk);

            // Batched segmented outputs for prompt A (rows 0..len_a) and prompt B (rows len_a..total_rows).
            std::vector<uint16_t> out_batch(static_cast<size_t>(total_rows) * dq, 0);
            gqa_attention_striped_segmented_host(out_batch.data(), q_all.data(), k_all.data(), v_all.data(),
                                                 kv_prefix.data(), 0, len_a, prefix_len, nh, nkv, dh, k03, k47, v03, v47);
            gqa_attention_striped_segmented_host(out_batch.data(), q_all.data(), k_all.data(), v_all.data(),
                                                 kv_prefix.data(), len_a, len_b, prefix_len, nh, nkv, dh, k03, k47, v03, v47);

            // Standalone reference for prompt A and prompt B independently on copies of kv_prefix.
            auto run_ref = [&](int row0, int seg_len) {
                std::vector<uint16_t> kv_copy = kv_prefix;
                for (int t = 0; t < seg_len; ++t) {
                    const uint32_t pos = static_cast<uint32_t>(prefix_len + t);
                    for (uint32_t kh = 0; kh < nkv; ++kh) {
                        const size_t ko = striped_kv_index(false, kh, pos, 0, nkv, dh, k03, k47, v03, v47);
                        const size_t vo = striped_kv_index(true, kh, pos, 0, nkv, dh, k03, k47, v03, v47);
                        std::memcpy(kv_copy.data() + ko, k_all.data() + static_cast<size_t>(row0 + t) * dk + kh * dh, dh * sizeof(uint16_t));
                        std::memcpy(kv_copy.data() + vo, v_all.data() + static_cast<size_t>(row0 + t) * dk + kh * dh, dh * sizeof(uint16_t));
                    }
                }
                std::vector<uint16_t> out_ref(static_cast<size_t>(seg_len) * dq, 0);
                gqa_attention_host(out_ref.data(), q_all.data() + static_cast<size_t>(row0) * dq,
                                   kv_copy.data(), seg_len, prefix_len, nh, nkv, dh, k03, k47, v03, v47);
                return out_ref;
            };
            const auto ref_a = run_ref(0, len_a);
            const auto ref_b = run_ref(len_a, len_b);
            check_true(std::memcmp(out_batch.data(), ref_a.data(), ref_a.size() * sizeof(uint16_t)) == 0,
                       "gqa_attention_striped_segmented_host prompt A bit-exact vs standalone");
            check_true(std::memcmp(out_batch.data() + static_cast<size_t>(len_a) * dq, ref_b.data(), ref_b.size() * sizeof(uint16_t)) == 0,
                       "gqa_attention_striped_segmented_host prompt B bit-exact vs standalone (no prompt A leakage)");
        }

        // Verify fill_rope_tables across unit scale, non-unit scale (Phi-4 LongRoPE), OpenMP threshold, and no-op bounds.
        {
            const int half_d = 64;
            const int n_tok = 96;  // 96 * 64 = 6144 >= 4096 OpenMP threshold
            const int pos0 = 17;
            std::vector<float> inv_freq(half_d);
            for (int j = 0; j < half_d; ++j) {
                inv_freq[j] = std::pow(10000.0f, -2.0f * j / static_cast<float>(half_d * 2));
            }
            std::vector<float> ct, st;
            fill_rope_tables(ct, st, nullptr, half_d, pos0, n_tok);
            check_true(ct.empty() && st.empty(), "fill_rope_tables null inv_freq no-op");

            for (float sc : {1.0f, 1.07312f}) {
                fill_rope_tables(ct, st, inv_freq.data(), half_d, pos0, n_tok, sc);
                bool ok = (static_cast<int>(ct.size()) >= n_tok * half_d &&
                           static_cast<int>(st.size()) >= n_tok * half_d);
                for (int t = 0; t < n_tok && ok; ++t) {
                    const float p = static_cast<float>(pos0 + t);
                    for (int j = 0; j < half_d; ++j) {
                        const float ang = inv_freq[j] * p;
                        const float rc = std::cos(ang) * sc;
                        const float rs = std::sin(ang) * sc;
                        if (std::fabs(ct[static_cast<size_t>(t) * half_d + j] - rc) > 1e-6f ||
                            std::fabs(st[static_cast<size_t>(t) * half_d + j] - rs) > 1e-6f) {
                            ok = false;
                            break;
                        }
                    }
                }
                check_true(ok, "fill_rope_tables matches scalar cos/sin for scale=" + std::to_string(sc));
            }
        }
    }

    if (host_has_avx512()) {
        if (run_avx512_helper_process() != EXIT_SUCCESS) {
            ++g_failures;
        }
    } else {
        std::cout << "test_aie2_q4nx_host: AVX-512 checks skipped on this CPU (portable checks ran)\n";
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "test_aie2_q4nx_host: all checks passed\n";
    return EXIT_SUCCESS;
}
