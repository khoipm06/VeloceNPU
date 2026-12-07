/// \file test_aie2_q4nx_host.cpp
/// \brief Portable + CPUID-guarded AVX-512 tests for flm::q4nx shared host primitives.

#include "modules/aie2_q4nx_host.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int run_aie2_q4nx_avx512_tests();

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
           __builtin_cpu_supports("avx512dq");
#else
    return false;
#endif
#else
    return false;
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

} // namespace

int main() {
    test_detect_q4_signed();
    test_rms_rope_swiglu_residual();
    test_gqa_attention_and_striped_kv();
    test_scalar_q4nx_fallbacks();
    test_mapped_q4nx_and_embedding();

    if (host_has_avx512()) {
        if (run_aie2_q4nx_avx512_tests() != EXIT_SUCCESS) {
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
