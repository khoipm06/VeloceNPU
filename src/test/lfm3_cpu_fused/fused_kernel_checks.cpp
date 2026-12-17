/// \file fused_kernel_checks.cpp
/// \brief Numerical equivalence tests for lfm3_cpu::matmul_vec_fused and dequant_submatrix_bf16.

#include "lfm3_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace lfm3_cpu;

namespace {

int g_failures = 0;

void check_true(bool cond, const std::string& label) {
    if (!cond) {
        std::cerr << "FAIL [" << label << "]\n";
        ++g_failures;
    }
}

/// Build a synthetic qmat in valid Q4NX device layout (plain, interleaved vblocks=2, or sliced band).
std::vector<uint8_t> make_synthetic_q4nx(qmat& m, int rows, int cols, bool is_signed, int vblocks, int slice_rb, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> scale_dist(0.005f, 0.08f);
    std::uniform_real_distribution<float> min_dist(-0.3f, 0.3f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    m.rows = rows;
    m.cols = cols;
    m.is_signed = is_signed;
    m.vblocks = vblocks;
    m.slice_rb = slice_rb;

    const int rbs = rows / QB_ROWS;
    const int cbs = cols / QB_COLS;
    size_t total_bytes = 0;
    if (slice_rb > 0) {
        const int num_slices = rbs / slice_rb;
        const size_t one_slice = static_cast<size_t>(slice_rb) * cbs * QB_BYTES;
        m.slice_stride = 2 * one_slice; // interleaved up/gate band
        total_bytes = static_cast<size_t>(num_slices) * m.slice_stride;
    } else {
        m.slice_stride = 0;
        total_bytes = static_cast<size_t>(rbs) * cbs * QB_BYTES;
    }

    std::vector<uint8_t> buf(total_bytes, 0);
    m.base = buf.data();

    for (int rb = 0; rb < rbs; ++rb) {
        for (int cb = 0; cb < cbs; ++cb) {
            uint8_t* blk = const_cast<uint8_t*>(m.block(rb, cb));
            uint16_t* sc = reinterpret_cast<uint16_t*>(blk);
            uint16_t* mn = sc + 8 * 32;
            uint8_t* qs = blk + 1024;
            for (int i = 0; i < 8 * 32; ++i) {
                sc[i] = f2bf(scale_dist(rng));
                mn[i] = is_signed ? f2bf(0.0f) : f2bf(min_dist(rng));
            }
            for (int i = 0; i < 4096; ++i) {
                qs[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }
    return buf;
}

/// Reference unfused matmul using dequant_block_row directly (the pre-fusion oracle).
void matmul_reference(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int L) {
    const int K = W.cols;
    const int rbs = W.rows / QB_ROWS;
    std::vector<float> dst(static_cast<size_t>(K) * QB_ROWS + 16);
    for (int rb = 0; rb < rbs; ++rb) {
        dequant_block_row(dst.data(), W, rb);
        for (int l = 0; l < L; ++l) {
            for (int r = 0; r < QB_ROWS; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf2f(x[static_cast<size_t>(l) * ldx + k]) * dst[static_cast<size_t>(k) * QB_ROWS + r];
                }
                y[static_cast<size_t>(l) * ldy + rb * QB_ROWS + r] = f2bf(acc);
            }
        }
    }
}

void test_f2bf_512_edge_bits() {
    const uint32_t test_bits[16] = {
        0x7F800001u, // smallest +sNaN
        0x7F800002u, // +sNaN
        0x7FFF8000u, // +qNaN carry-wrap boundary
        0x7FFFFFFFu, // max +qNaN
        0xFF800001u, // -sNaN
        0xFFFF8000u, // -qNaN wrap-to-zero boundary
        0xFFFFFFFFu, // max -qNaN
        0x7F800000u, // +Inf
        0xFF800000u, // -Inf
        0x7F7FFFFFu, // FLT_MAX -> +Inf
        0x00000000u, // +0.0
        0x80000000u, // -0.0
        0x3F800000u, // 1.0
        0x3F808000u, // tie-to-even (even LSB)
        0x3F818000u, // tie-to-even (odd LSB)
        0xBF818000u, // negative tie-to-even (odd LSB)
    };
    alignas(64) float fv[16];
    std::memcpy(fv, test_bits, sizeof(fv));
    const __m256i res = f2bf_512(_mm512_load_ps(fv));
    uint16_t got[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(got), res);
    for (int i = 0; i < 16; ++i) {
        const uint16_t ref = f2bf(fv[i]);
        const bool is_nan = (test_bits[i] & 0x7FFFFFFFu) > 0x7F800000u;
        const bool got_nan = (got[i] & 0x7FFFu) > 0x7F80u;
        check_true(is_nan ? got_nan : (got[i] == ref),
                   "f2bf_512 edge bits lane " + std::to_string(i));
    }
}

void verify_qmat_case(int rows, int cols, bool is_signed, int vblocks, int slice_rb, const std::string& tag) {
    qmat W{};
    auto storage = make_synthetic_q4nx(W, rows, cols, is_signed, vblocks, slice_rb, 100 + rows + cols);

    std::mt19937 rng(777 + rows);
    std::normal_distribution<float> xdist(0.0f, 0.5f);

    // 1. Verify L == 1 fused matvec vs reference.
    std::vector<uint16_t> x(static_cast<size_t>(cols));
    for (auto& e : x) e = f2bf(xdist(rng));
    std::vector<uint16_t> y_fused(static_cast<size_t>(rows), 0);
    std::vector<uint16_t> y_ref(static_cast<size_t>(rows), 0);

    matmul(y_fused.data(), rows, W, x.data(), cols, 1);
    matmul_reference(y_ref.data(), rows, W, x.data(), cols, 1);

    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    size_t exact = 0;
    for (int i = 0; i < rows; ++i) {
        const double a = bf2f(y_fused[i]);
        const double b = bf2f(y_ref[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_abs = std::max(max_abs, std::fabs(a - b));
        if (y_fused[i] == y_ref[i]) ++exact;
    }
    const double cos = dot / (std::sqrt(na * nb) + 1e-30);
    const double exact_pct = 100.0 * static_cast<double>(exact) / static_cast<double>(rows);
    std::cout << "  " << tag << " (L=1 fused): cosine=" << cos << " max_abs=" << max_abs
              << " bf16_exact=" << exact_pct << "%\n";
    check_true(cos >= 0.999999, tag + ": L=1 cosine >= 0.999999");
    check_true(exact_pct >= 99.0, tag + ": L=1 bf16_exact >= 99.0%");

    // 2. Verify dequant_submatrix_bf16 bit-exact equivalence against dequant_block_row + f2bf.
    std::vector<uint16_t> sub(static_cast<size_t>(rows) * cols, 0);
    dequant_submatrix_bf16(sub.data(), W, 0, 0, rows, cols);
    std::vector<float> row_f(static_cast<size_t>(cols) * QB_ROWS + 16);
    bool sub_exact = true;
    for (int rb = 0; rb < rows / QB_ROWS; ++rb) {
        dequant_block_row(row_f.data(), W, rb);
        for (int r = 0; r < QB_ROWS; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint16_t ref_bf = f2bf(row_f[static_cast<size_t>(c) * QB_ROWS + r]);
                const uint16_t got_bf = sub[static_cast<size_t>(rb * QB_ROWS + r) * cols + c];
                if (got_bf != ref_bf) {
                    sub_exact = false;
                    break;
                }
            }
            if (!sub_exact) break;
        }
        if (!sub_exact) break;
    }
    check_true(sub_exact, tag + ": dequant_submatrix_bf16 bit-exact vs dequant_block_row");

    // 2b. Verify non-zero (n0, k0) submatrix slice equivalence.
    if (rows >= 2 * QB_ROWS && cols >= 2 * QB_COLS) {
        const int n0 = QB_ROWS;
        const int k0 = QB_COLS;
        const int n_tile = rows - QB_ROWS;
        const int k_tile = cols - QB_COLS;
        std::vector<uint16_t> slice_got(static_cast<size_t>(n_tile) * k_tile, 0);
        dequant_submatrix_bf16(slice_got.data(), W, n0, k0, n_tile, k_tile);
        bool slice_exact = true;
        for (int r = 0; r < n_tile && slice_exact; ++r) {
            for (int c = 0; c < k_tile; ++c) {
                if (slice_got[static_cast<size_t>(r) * k_tile + c] !=
                    sub[static_cast<size_t>(n0 + r) * cols + (k0 + c)]) {
                    slice_exact = false;
                    break;
                }
            }
        }
        check_true(slice_exact, tag + ": dequant_submatrix_bf16 non-zero (n0, k0) slice bit-exact");

        // 2c. Verify explicit dst_stride > k_tile preserves trailing canary padding.
        const int padded_stride = k_tile + 128;
        const uint16_t kCanary = 0xCAFE;
        std::vector<uint16_t> strided_got(static_cast<size_t>(n_tile) * padded_stride, kCanary);
        dequant_submatrix_bf16(strided_got.data(), W, n0, k0, n_tile, k_tile, padded_stride);
        bool strided_ok = true;
        for (int r = 0; r < n_tile && strided_ok; ++r) {
            for (int c = 0; c < k_tile; ++c) {
                if (strided_got[static_cast<size_t>(r) * padded_stride + c] !=
                    sub[static_cast<size_t>(n0 + r) * cols + (k0 + c)]) {
                    strided_ok = false;
                    break;
                }
            }
            for (int c = k_tile; c < padded_stride && strided_ok; ++c) {
                if (strided_got[static_cast<size_t>(r) * padded_stride + c] != kCanary) {
                    strided_ok = false;
                    break;
                }
            }
        }
        check_true(strided_ok, tag + ": dequant_submatrix_bf16 strided slice and canary intact");
    }

    // 3. Verify L = 5 path (covers both 4-row unroll + 1-row tail with thread_local buffers).
    const int L = 5;
    std::vector<uint16_t> x5(static_cast<size_t>(L) * cols);
    for (auto& e : x5) e = f2bf(xdist(rng));
    std::vector<uint16_t> y5_got(static_cast<size_t>(L) * rows, 0);
    std::vector<uint16_t> y5_ref(static_cast<size_t>(L) * rows, 0);
    matmul(y5_got.data(), rows, W, x5.data(), cols, L);
    matmul_reference(y5_ref.data(), rows, W, x5.data(), cols, L);
    double d5 = 0.0, a5 = 0.0, b5 = 0.0;
    for (size_t i = 0; i < y5_got.size(); ++i) {
        const double u = bf2f(y5_got[i]);
        const double v = bf2f(y5_ref[i]);
        d5 += u * v;
        a5 += u * u;
        b5 += v * v;
    }
    const double cos5 = d5 / (std::sqrt(a5 * b5) + 1e-30);
    check_true(cos5 >= 0.999999, tag + ": L=5 cosine >= 0.999999");
}

void test_lfm3_rmsnorm_and_elemwise() {
    // Null and non-positive bounds safety checks
    {
        uint16_t y[4] = {0xBEEFu, 0, 0, 0};
        rms_norm_vec(y, y, y, 0, 1e-6f);
        rms_norm_vec(y, y, y, -4, 1e-6f);
        rms_norm_vec(nullptr, y, y, 4, 1e-6f);
        rms_norm_rows(y, y, y, 0, 4, 1e-6f);
        rms_norm_rows(y, y, y, 2, 0, 1e-6f);
        rms_norm_residual_rows(y, y, y, 0, 4, 1e-6f);
        rms_norm_residual_rows(y, y, y, 2, -1, 1e-6f);
        mul_bf16_array(y, y, y, 0);
        mul_bf16_array(nullptr, y, y, 4);
        check_true(y[0] == 0xBEEFu, "lfm3_cpu rms_norm*/mul_bf16_array invalid-arg no-op");
    }

    // Exercise 32-wide, 16-wide, and scalar tail paths (n = 53 = 32 + 16 + 5) across >=16 rows (OMP path)
    std::mt19937 rng(0x4C464D33u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    constexpr int rows = 19;
    constexpr int n = 53;
    constexpr float eps = 1e-5f;

    std::vector<uint16_t> x(static_cast<size_t>(rows) * n);
    std::vector<uint16_t> w(n);
    std::vector<uint16_t> res_init(static_cast<size_t>(rows) * n);
    for (auto& v : x) v = f2bf(dist(rng));
    for (auto& v : w) v = f2bf(dist(rng));
    for (auto& v : res_init) v = f2bf(dist(rng));

    // Scalar reference for rms_norm_rows & rms_norm_residual_rows
    std::vector<uint16_t> norm_ref(static_cast<size_t>(rows) * n);
    std::vector<uint16_t> res_ref = res_init;
    for (int t = 0; t < rows; ++t) {
        const uint16_t* xr = x.data() + static_cast<size_t>(t) * n;
        uint16_t* nr = norm_ref.data() + static_cast<size_t>(t) * n;
        uint16_t* rr = res_ref.data() + static_cast<size_t>(t) * n;
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float vf = bf2f(xr[i]);
            ss += vf * vf;
        }
        const float r = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) {
            const uint16_t normed = f2bf(bf2f(xr[i]) * r);
            const uint16_t post = f2bf(bf2f(w[i]) * bf2f(normed));
            nr[i] = post;
            rr[i] = f2bf(bf2f(rr[i]) + bf2f(post));
        }
    }

    std::vector<uint16_t> norm_got(static_cast<size_t>(rows) * n, 0);
    rms_norm_rows(norm_got.data(), x.data(), w.data(), rows, n, eps);
    float max_norm_diff = 0.0f;
    for (size_t i = 0; i < norm_got.size(); ++i) {
        max_norm_diff = std::max(max_norm_diff, std::fabs(bf2f(norm_got[i]) - bf2f(norm_ref[i])));
    }
    check_true(max_norm_diff <= 0.02f, "lfm3_cpu::rms_norm_rows matches scalar reference (32+16+tail)");

    // In-place aliasing check on rms_norm_vec
    std::vector<uint16_t> inplace(x.begin(), x.begin() + n);
    rms_norm_vec(inplace.data(), inplace.data(), w.data(), n, eps);
    bool inplace_exact = true;
    for (int i = 0; i < n; ++i) {
        if (inplace[i] != norm_got[i]) {
            inplace_exact = false;
            break;
        }
    }
    check_true(inplace_exact, "lfm3_cpu::rms_norm_vec in-place aliasing matches out-of-place");

    std::vector<uint16_t> res_got = res_init;
    rms_norm_residual_rows(res_got.data(), x.data(), w.data(), rows, n, eps);
    float max_res_diff = 0.0f;
    for (size_t i = 0; i < res_got.size(); ++i) {
        max_res_diff = std::max(max_res_diff, std::fabs(bf2f(res_got[i]) - bf2f(res_ref[i])));
    }
    check_true(max_res_diff <= 0.03f, "lfm3_cpu::rms_norm_residual_rows matches scalar reference");

    // mul_bf16_array exact parity (both small tail and >65536 OMP path)
    constexpr size_t mul_n = 65541;
    std::vector<uint16_t> ma(mul_n), mb(mul_n), mgot(mul_n, 0);
    for (size_t i = 0; i < mul_n; ++i) {
        ma[i] = x[i % x.size()];
        mb[i] = res_init[i % res_init.size()];
    }
    mul_bf16_array(mgot.data(), ma.data(), mb.data(), mul_n);
    bool mul_ok = true;
    for (size_t i = 0; i < mul_n; ++i) {
        const uint16_t ref = f2bf(bf2f(ma[i]) * bf2f(mb[i]));
        if (mgot[i] != ref) {
            mul_ok = false;
            break;
        }
    }
    check_true(mul_ok, "lfm3_cpu::mul_bf16_array exact bit parity across OMP and tail elements");
}

void test_lfm3_dspark_primitives() {
    // 1. f32_to_bf16_16 & round_bf16_f32_16 edge-bit parity (NaN preservation, ties-to-even, +/-Inf, +/-0).
    const uint32_t bits[16] = {
        0x7F800001u, 0x7FFF8000u, 0xFF800001u, 0xFFFF8000u,
        0x7F800000u, 0xFF800000u, 0x7F7FFFFFu, 0x00000000u,
        0x80000000u, 0x3F800000u, 0x3F808000u, 0x3F818000u,
        0xBF818000u, 0x40490FDBu, 0xBE800000u, 0xC2C80000u,
    };
    alignas(64) float fv[16];
    std::memcpy(fv, bits, sizeof(fv));
    uint16_t got_u16[16] = {};
    f32_to_bf16_16(got_u16, _mm512_load_ps(fv));
    alignas(64) float got_rf[16] = {};
    _mm512_store_ps(got_rf, round_bf16_f32_16(_mm512_load_ps(fv)));
    for (int i = 0; i < 16; ++i) {
        const bool is_nan = (bits[i] & 0x7FFFFFFFu) > 0x7F800000u;
        const uint16_t ref = f2bf(fv[i]);
        uint32_t rf_bits = 0;
        std::memcpy(&rf_bits, &got_rf[i], sizeof(rf_bits));
        if (is_nan) {
            check_true((got_u16[i] & 0x7FFFu) > 0x7F80u, "f32_to_bf16_16 preserves NaN lane " + std::to_string(i));
            check_true((rf_bits & 0x7FFFFFFFu) > 0x7F800000u, "round_bf16_f32_16 preserves NaN lane " + std::to_string(i));
        } else {
            check_true(got_u16[i] == ref, "f32_to_bf16_16 exact lane " + std::to_string(i));
            check_true(rf_bits == (static_cast<uint32_t>(ref) << 16), "round_bf16_f32_16 exact lane " + std::to_string(i));
        }
    }

    // 2. matmul_dense (attention gate projection) across L=1 and L=8 (DSpark verify block size).
    {
        constexpr int N = 16, K = 256, L = 8;
        std::mt19937 rng(0xD59A2Cu);
        std::normal_distribution<float> dist(0.0f, 0.4f);
        std::vector<uint16_t> W(static_cast<size_t>(N) * K);
        std::vector<uint16_t> X(static_cast<size_t>(L) * K);
        for (auto& v : W) v = f2bf(dist(rng));
        for (auto& v : X) v = f2bf(dist(rng));

        std::vector<uint16_t> Y(static_cast<size_t>(L) * N, 0);
        matmul_dense(Y.data(), N, W.data(), N, K, X.data(), K, L);

        double max_abs = 0.0;
        for (int l = 0; l < L; ++l) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf2f(X[static_cast<size_t>(l) * K + k]) * bf2f(W[static_cast<size_t>(n) * K + k]);
                }
                max_abs = std::max<double>(max_abs, std::fabs(bf2f(Y[static_cast<size_t>(l) * N + n]) - bf2f(f2bf(acc))));
            }
        }
        check_true(max_abs <= 0.0625, "lfm3_cpu::matmul_dense L=8 matches scalar FP32 reference");
    }

    // 3. rope_head (DH=128) norm preservation and exact rotation parity.
    {
        constexpr int DH = 128;
        std::mt19937 rng(0x524F5045u);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<uint16_t> q(DH), q_ref(DH);
        std::vector<float> cs(DH / 2), sn(DH / 2);
        for (int i = 0; i < DH; ++i) q[i] = q_ref[i] = f2bf(dist(rng));
        for (int i = 0; i < DH / 2; ++i) {
            const float angle = 17.0f * std::pow(1000000.0f, -2.0f * static_cast<float>(i) / static_cast<float>(DH));
            cs[i] = std::cos(angle);
            sn[i] = std::sin(angle);
        }
        rope_head(q.data(), cs.data(), sn.data(), DH);
        double max_diff = 0.0;
        for (int i = 0; i < DH / 2; ++i) {
            const float a = bf2f(q_ref[i]);
            const float b = bf2f(q_ref[i + DH / 2]);
            const float r0 = bf2f(f2bf(a * cs[i] - b * sn[i]));
            const float r1 = bf2f(f2bf(b * cs[i] + a * sn[i]));
            max_diff = std::max<double>(max_diff, std::fabs(bf2f(q[i]) - r0));
            max_diff = std::max<double>(max_diff, std::fabs(bf2f(q[i + DH / 2]) - r1));
        }
        check_true(max_diff <= 0.02, "lfm3_cpu::rope_head DH=128 matches scalar rotation");
    }

    // 4. matmul_vec_swiglu_fused parity for both Q4_0 signed and Q4_1 unsigned sliced up/gate weights.
    for (bool is_signed : {true, false}) {
        constexpr int rows = 256, cols = 512;
        qmat W_gate{}, W_up{};
        auto buf_g = make_synthetic_q4nx(W_gate, rows, cols, is_signed, 2, 0, is_signed ? 4101u : 4201u);
        auto buf_u = make_synthetic_q4nx(W_up, rows, cols, is_signed, 2, 0, is_signed ? 4102u : 4202u);

        std::mt19937 rng(is_signed ? 5101u : 5201u);
        std::normal_distribution<float> xdist(0.0f, 0.35f);
        std::vector<uint16_t> x(cols);
        for (auto& e : x) e = f2bf(xdist(rng));

        std::vector<uint16_t> y_fused(rows, 0), g_ref(rows, 0), u_ref(rows, 0);
        matmul_vec_swiglu_fused(y_fused.data(), W_up, W_gate, x.data());
        matmul_reference(g_ref.data(), rows, W_gate, x.data(), cols, 1);
        matmul_reference(u_ref.data(), rows, W_up, x.data(), cols, 1);

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < rows; ++i) {
            const float gv = bf2f(g_ref[i]);
            const float uv = bf2f(u_ref[i]);
            const double ref = static_cast<double>(siluf(gv) * uv);
            const double got = static_cast<double>(bf2f(y_fused[i]));
            dot += got * ref;
            na += got * got;
            nb += ref * ref;
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        check_true(cos >= 0.99999,
                   std::string("lfm3_cpu::matmul_vec_swiglu_fused ") + (is_signed ? "Q4_0" : "Q4_1") + " cosine >= 0.99999");
    }
}

void test_gqa_decode_grouped_and_prefill() {
    auto scalar_gqa_ref = [](std::vector<uint16_t>& out,
                             const std::vector<uint16_t>& q,
                             const std::vector<const uint16_t*>& k_heads,
                             const std::vector<const uint16_t*>& v_heads,
                             size_t kv_stride,
                             int count,
                             uint32_t nh,
                             uint32_t nkv,
                             uint32_t DH,
                             float scale,
                             const uint16_t* gate) {
        const uint32_t rep = nh / nkv;
        out.assign(static_cast<size_t>(nh) * DH, 0);
        std::vector<float> scores(static_cast<size_t>(count));
        std::vector<float> acc(DH);
        for (uint32_t hd = 0; hd < nh; ++hd) {
            const uint32_t kh = hd / rep;
            const uint16_t* qh = q.data() + static_cast<size_t>(hd) * DH;
            float mx = -3.4e38f;
            for (int i = 0; i < count; ++i) {
                const uint16_t* ki = k_heads[kh] + static_cast<size_t>(i) * kv_stride;
                float s = 0.0f;
                for (uint32_t d = 0; d < DH; ++d) s += bf2f(qh[d]) * bf2f(ki[d]);
                s *= scale;
                scores[static_cast<size_t>(i)] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int i = 0; i < count; ++i) {
                scores[static_cast<size_t>(i)] = std::exp(scores[static_cast<size_t>(i)] - mx);
                sum += scores[static_cast<size_t>(i)];
            }
            const float inv = 1.0f / sum;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int i = 0; i < count; ++i) {
                const float p = scores[static_cast<size_t>(i)] * inv;
                const uint16_t* vi = v_heads[kh] + static_cast<size_t>(i) * kv_stride;
                for (uint32_t d = 0; d < DH; ++d) acc[d] += p * bf2f(vi[d]);
            }
            const float g = gate ? bf2f(gate[hd]) : 1.0f;
            for (uint32_t d = 0; d < DH; ++d) {
                const uint16_t a = f2bf(acc[d]);
                out[static_cast<size_t>(hd) * DH + d] = gate ? f2bf(bf2f(a) * g) : a;
            }
        }
    };

    struct DecodeCase {
        uint32_t nh, nkv, DH;
        int count;
        bool gated;
        const char* name;
    };
    const DecodeCase cases[] = {
        {16, 4, 128, 301, true,  "lfm3_nkv4_rep4_dh128_splitk_gated"},
        {14, 2, 128, 263, false, "qwen2_nkv2_rep7_dh128_splitk"},
        {32, 8,  64, 129, false, "lfm2_nkv8_rep4_dh64"},
        {24, 8, 128,  97, false, "phi4_nkv8_rep3_dh128"},
        { 8, 4,  64,  64, true,  "edge_nkv4_rep2_dh64_c64_gated"},
    };
    std::mt19937 rng(0x67716131u);
    std::normal_distribution<float> dist(0.0f, 0.45f);
    std::uniform_real_distribution<float> gdist(0.05f, 0.95f);

    for (const auto& tc : cases) {
        const size_t kv_stride = static_cast<size_t>(tc.nkv) * tc.DH + 16u;
        std::vector<uint16_t> q(static_cast<size_t>(tc.nh) * tc.DH);
        std::vector<uint16_t> k_buf(static_cast<size_t>(tc.count) * kv_stride);
        std::vector<uint16_t> v_buf(static_cast<size_t>(tc.count) * kv_stride);
        std::vector<uint16_t> gate(tc.nh);
        for (auto& e : q) e = f2bf(dist(rng));
        for (auto& e : k_buf) e = f2bf(dist(rng));
        for (auto& e : v_buf) e = f2bf(dist(rng));
        for (auto& e : gate) e = f2bf(gdist(rng));

        std::vector<const uint16_t*> k_heads(tc.nkv), v_heads(tc.nkv);
        for (uint32_t kh = 0; kh < tc.nkv; ++kh) {
            k_heads[kh] = k_buf.data() + static_cast<size_t>(kh) * tc.DH;
            v_heads[kh] = v_buf.data() + static_cast<size_t>(kh) * tc.DH;
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(tc.DH));
        std::vector<uint16_t> ref;
        scalar_gqa_ref(ref, q, k_heads, v_heads, kv_stride, tc.count, tc.nh, tc.nkv, tc.DH, scale,
                       tc.gated ? gate.data() : nullptr);

#if FLM_Q4NX_HAS_RUNTIME_BF16
        if (flm::q4nx::host_has_avx512_bf16()) {
            std::vector<uint16_t> got(static_cast<size_t>(tc.nh) * tc.DH, 0);
            const bool ran = flm::q4nx::gqa_decode_grouped_strided_host(
                got.data(), q.data(), k_heads.data(), v_heads.data(), kv_stride,
                tc.count, tc.nh, tc.nkv, tc.DH, scale, tc.gated ? gate.data() : nullptr);
            check_true(ran, std::string("gqa_decode_grouped_strided_host ran: ") + tc.name);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double a = bf2f(got[i]), b = bf2f(ref[i]);
                dot += a * b; na += a * a; nb += b * b;
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(cos >= 0.99999, std::string("gqa_decode_grouped_strided_host cosine >= 0.99999: ") + tc.name);
        }
#endif
    }

    // Verify gqa_attention_host nkv < host_threads() prefill path (nkv=2, nh=8, DH=64, pos0=17, n=19).
    {
        constexpr uint32_t nh = 8, nkv = 2, DH = 64, ML = 64;
        constexpr int pos0 = 17, n = 19, total = pos0 + n;
        const size_t band_elems = static_cast<size_t>(ML) * (nkv / 2) * DH;
        const size_t K03 = 0, K47 = band_elems, V03 = 2 * band_elems, V47 = 3 * band_elems;
        std::vector<uint16_t> kv(4 * band_elems);
        std::vector<uint16_t> q(static_cast<size_t>(n) * nh * DH);
        for (auto& e : kv) e = f2bf(dist(rng));
        for (auto& e : q) e = f2bf(dist(rng));
        std::vector<uint16_t> got(static_cast<size_t>(n) * nh * DH, 0);
        flm::q4nx::gqa_attention_host(got.data(), q.data(), kv.data(), n, pos0, nh, nkv, DH, K03, K47, V03, V47);

        const size_t kv_stride = static_cast<size_t>(nkv / 2) * DH;
        const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
        std::vector<const uint16_t*> kh_p(nkv), vh_p(nkv);
        for (uint32_t kh = 0; kh < nkv; ++kh) {
            kh_p[kh] = kv.data() + flm::q4nx::striped_kv_index(false, kh, 0, 0, nkv, DH, K03, K47, V03, V47);
            vh_p[kh] = kv.data() + flm::q4nx::striped_kv_index(true, kh, 0, 0, nkv, DH, K03, K47, V03, V47);
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int t = 0; t < n; ++t) {
            std::vector<uint16_t> q_row(q.begin() + static_cast<size_t>(t) * nh * DH,
                                        q.begin() + static_cast<size_t>(t + 1) * nh * DH);
            std::vector<uint16_t> ref_row;
            scalar_gqa_ref(ref_row, q_row, kh_p, vh_p, kv_stride, pos0 + t + 1, nh, nkv, DH, scale, nullptr);
            for (size_t i = 0; i < ref_row.size(); ++i) {
                const double a = bf2f(got[static_cast<size_t>(t) * nh * DH + i]);
                const double b = bf2f(ref_row[i]);
                dot += a * b; na += a * a; nb += b * b;
            }
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        check_true(cos >= 0.9999, "gqa_attention_host nkv=2 packed prefill cosine >= 0.9999");
    }

    // Verify DH=256 2-query BF16 paths (Gemma 3 / EmbedGemma / EmbedGemma 2 geometry: nkv=1, nh=4, DH=256)
    // across multi-strip L=131 (> 2*64 pairs so strip-blocked gqa_v_accum_2q_pairs_bf16 executes >=2 strips).
    {
        constexpr uint32_t nh = 4, nkv = 1, DH = 256;
        constexpr int L = 131;
        const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
        std::vector<uint16_t> q(static_cast<size_t>(L) * nh * DH);
        std::vector<uint16_t> k(static_cast<size_t>(L) * nkv * DH);
        std::vector<uint16_t> v(static_cast<size_t>(L) * nkv * DH);
        for (auto& e : q) e = f2bf(dist(rng));
        for (auto& e : k) e = f2bf(dist(rng));
        for (auto& e : v) e = f2bf(dist(rng));

        // 1) Bidirectional attention (EmbedGemma / EmbedGemma 2)
        std::vector<uint16_t> got_bi(static_cast<size_t>(L) * nh * DH, 0);
        flm::q4nx::gqa_bidirectional_attention_host(got_bi.data(), q.data(), k.data(), v.data(),
                                                    L, nh, nkv, DH, scale, /*window_radius=*/0);
        std::vector<const uint16_t*> kh_p = {k.data()};
        std::vector<const uint16_t*> vh_p = {v.data()};
        double dot_bi = 0.0, na_bi = 0.0, nb_bi = 0.0;
        for (int t = 0; t < L; ++t) {
            std::vector<uint16_t> q_row(q.begin() + static_cast<size_t>(t) * nh * DH,
                                        q.begin() + static_cast<size_t>(t + 1) * nh * DH);
            std::vector<uint16_t> ref_row;
            scalar_gqa_ref(ref_row, q_row, kh_p, vh_p, DH, L, nh, nkv, DH, scale, nullptr);
            for (size_t i = 0; i < ref_row.size(); ++i) {
                const double a = bf2f(got_bi[static_cast<size_t>(t) * nh * DH + i]);
                const double b = bf2f(ref_row[i]);
                dot_bi += a * b; na_bi += a * a; nb_bi += b * b;
            }
        }
        const double cos_bi = dot_bi / (std::sqrt(na_bi * nb_bi) + 1e-30);
        check_true(cos_bi >= 0.9999, "gqa_bidirectional_attention_host DH=256 nkv=1 L=131 cosine >= 0.9999");

        // 2) Causal linear-KV attention (Gemma 3 text)
        std::vector<uint16_t> got_c(static_cast<size_t>(L) * nh * DH, 0);
        flm::q4nx::gqa_attention_linear_host(got_c.data(), q.data(), k.data(), v.data(),
                                             L, /*pos0=*/0, nh, nkv, DH, scale);
        double dot_c = 0.0, na_c = 0.0, nb_c = 0.0;
        for (int t = 0; t < L; ++t) {
            std::vector<uint16_t> q_row(q.begin() + static_cast<size_t>(t) * nh * DH,
                                        q.begin() + static_cast<size_t>(t + 1) * nh * DH);
            std::vector<uint16_t> ref_row;
            scalar_gqa_ref(ref_row, q_row, kh_p, vh_p, DH, t + 1, nh, nkv, DH, scale, nullptr);
            for (size_t i = 0; i < ref_row.size(); ++i) {
                const double a = bf2f(got_c[static_cast<size_t>(t) * nh * DH + i]);
                const double b = bf2f(ref_row[i]);
                dot_c += a * b; na_c += a * a; nb_c += b * b;
            }
        }
        const double cos_c = dot_c / (std::sqrt(na_c * nb_c) + 1e-30);
        check_true(cos_c >= 0.9999, "gqa_attention_linear_host DH=256 nkv=1 L=131 cosine >= 0.9999");
    }

    // Verify DH=512 2-query BF16 bidirectional attention (EmbedGemma 2 global geometry: nkv=1, nh=4, DH=512,
    // L=73 > 2*32 pairs so strip-blocked gqa_v_accum_2q_pairs_bf16 executes >=2 strips, plus windowed mode).
    {
        constexpr uint32_t nh = 4, nkv = 1, DH = 512;
        constexpr int L = 73;
        const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
        std::vector<uint16_t> q(static_cast<size_t>(L) * nh * DH);
        std::vector<uint16_t> k(static_cast<size_t>(L) * nkv * DH);
        std::vector<uint16_t> v(static_cast<size_t>(L) * nkv * DH);
        for (auto& e : q) e = f2bf(dist(rng));
        for (auto& e : k) e = f2bf(dist(rng));
        for (auto& e : v) e = f2bf(dist(rng));

        for (int radius : {0, 16}) {
            std::vector<uint16_t> got(static_cast<size_t>(L) * nh * DH, 0);
            flm::q4nx::gqa_bidirectional_attention_host(got.data(), q.data(), k.data(), v.data(),
                                                        L, nh, nkv, DH, scale, radius);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int t = 0; t < L; ++t) {
                const int lo = radius > 0 ? std::max(0, t - radius) : 0;
                const int hi = radius > 0 ? std::min(L - 1, t + radius) : (L - 1);
                const int count = hi - lo + 1;
                std::vector<const uint16_t*> kh_p = {k.data() + static_cast<size_t>(lo) * DH};
                std::vector<const uint16_t*> vh_p = {v.data() + static_cast<size_t>(lo) * DH};
                std::vector<uint16_t> q_row(q.begin() + static_cast<size_t>(t) * nh * DH,
                                            q.begin() + static_cast<size_t>(t + 1) * nh * DH);
                std::vector<uint16_t> ref_row;
                scalar_gqa_ref(ref_row, q_row, kh_p, vh_p, DH, count, nh, nkv, DH, scale, nullptr);
                for (size_t i = 0; i < ref_row.size(); ++i) {
                    const double a = bf2f(got[static_cast<size_t>(t) * nh * DH + i]);
                    const double b = bf2f(ref_row[i]);
                    dot += a * b; na += a * a; nb += b * b;
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(cos >= 0.9999,
                       "gqa_bidirectional_attention_host DH=512 nkv=1 L=73 radius=" + std::to_string(radius) + " cosine >= 0.9999");
        }
    }

    // Verify DH=64 4-query BF16 bidirectional attention across both bulk + remainder KV heads
    // (Whisper geometry: nh=20, nkv=20, L=263 >= 256 so 16 bulk + 4 remainder heads exercise both paths).
    {
        constexpr uint32_t nh = 20, nkv = 20, DH = 64;
        constexpr int L = 263;
        const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
        std::vector<uint16_t> q(static_cast<size_t>(L) * nh * DH);
        std::vector<uint16_t> k(static_cast<size_t>(L) * nkv * DH);
        std::vector<uint16_t> v(static_cast<size_t>(L) * nkv * DH);
        for (auto& e : q) e = f2bf(dist(rng));
        for (auto& e : k) e = f2bf(dist(rng));
        for (auto& e : v) e = f2bf(dist(rng));

        std::vector<uint16_t> got(static_cast<size_t>(L) * nh * DH, 0);
        flm::q4nx::gqa_bidirectional_attention_host(got.data(), q.data(), k.data(), v.data(),
                                                    L, nh, nkv, DH, scale, /*window_radius=*/0);
        std::vector<const uint16_t*> kh_p(nkv), vh_p(nkv);
        for (uint32_t kh = 0; kh < nkv; ++kh) {
            kh_p[kh] = k.data() + static_cast<size_t>(kh) * DH;
            vh_p[kh] = v.data() + static_cast<size_t>(kh) * DH;
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int t : {0, 1, 2, 3, 127, 259, 260, 261, 262}) {
            std::vector<uint16_t> q_row(q.begin() + static_cast<size_t>(t) * nh * DH,
                                        q.begin() + static_cast<size_t>(t + 1) * nh * DH);
            std::vector<uint16_t> ref_row;
            scalar_gqa_ref(ref_row, q_row, kh_p, vh_p, nkv * DH, L, nh, nkv, DH, scale, nullptr);
            for (size_t i = 0; i < ref_row.size(); ++i) {
                const double a = bf2f(got[static_cast<size_t>(t) * nh * DH + i]);
                const double b = bf2f(ref_row[i]);
                dot += a * b; na += a * a; nb += b * b;
            }
        }
        const double cos = dot / (std::sqrt(na * nb) + 1e-30);
        check_true(cos >= 0.9999, "gqa_bidirectional_attention_host DH=64 nh=nkv=20 L=263 (4q + remainder) cosine >= 0.9999");
    }

    // Verify flm::q4nx::choose_npu_prefix_rows boundary logic.
    {
        using flm::q4nx::choose_npu_prefix_rows;
        check_true(choose_npu_prefix_rows(64, 96, true, true) == 0, "choose_npu_prefix_rows below min_tok -> 0");
        check_true(choose_npu_prefix_rows(276, 32, true, true) == 276, "choose_npu_prefix_rows honors low min_tok override");
        check_true(choose_npu_prefix_rows(128, 96, true, true) == 128, "choose_npu_prefix_rows exact 128 -> 128");
        check_true(choose_npu_prefix_rows(139, 96, true, true) == 128, "choose_npu_prefix_rows 139 (128+11) -> 128");
        check_true(choose_npu_prefix_rows(176, 96, true, true) == 128, "choose_npu_prefix_rows 176 (128+48) -> 128");
        check_true(choose_npu_prefix_rows(177, 96, true, true) == 177, "choose_npu_prefix_rows 177 -> full 256 overlay");
        check_true(choose_npu_prefix_rows(139, 96, true, false) == 139, "choose_npu_prefix_rows 139 without M=128 overlay -> full");
        check_true(choose_npu_prefix_rows(256, 96, true, true) == 256, "choose_npu_prefix_rows exact 256 -> 256");
        check_true(choose_npu_prefix_rows(276, 96, true, true) == 256, "choose_npu_prefix_rows 276 (VLM 256+20) -> 256");
        check_true(choose_npu_prefix_rows(320, 96, true, true) == 256, "choose_npu_prefix_rows 320 (256+64) -> 256");
        check_true(choose_npu_prefix_rows(321, 96, true, true) == 321, "choose_npu_prefix_rows 321 (256+65) -> full");
        check_true(choose_npu_prefix_rows(2856, 96, true, true) == 2816, "choose_npu_prefix_rows 2856 (11*256+40) -> 2816");
        check_true(choose_npu_prefix_rows(280, 96, false, true) == 256, "choose_npu_prefix_rows m128-only 280 (2*128+24) -> 256");
        check_true(choose_npu_prefix_rows(310, 96, false, true) == 310, "choose_npu_prefix_rows m128-only 310 (2*128+54) -> full");
    }
}

} // namespace

int run_lfm3_fused_avx512_tests() {
    test_f2bf_512_edge_bits();
    test_lfm3_rmsnorm_and_elemwise();
    test_lfm3_dspark_primitives();
    test_gqa_decode_grouped_and_prefill();
    verify_qmat_case(256, 512, true, 2, 0, "q4_0_interleaved_v2");
    verify_qmat_case(512, 1024, true, 2, 16, "q4_0_upgate_sliced");
    verify_qmat_case(256, 512, false, 1, 0, "q4_1_lm_head_plain");
    verify_qmat_case(128, 768, false, 2, 0, "q4_1_v2_non_power2_k");

    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "test_lfm3_cpu_fused: all checks passed\n";
    return EXIT_SUCCESS;
}

int main() {
    return run_lfm3_fused_avx512_tests();
}
