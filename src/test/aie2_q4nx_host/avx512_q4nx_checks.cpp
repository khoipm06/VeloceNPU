/// \file avx512_q4nx_checks.cpp
/// \brief AVX-512 Q4NX kernel equivalence checks for flm::q4nx (Q4_0 signed + Q4_1 unsigned + strided dequant).

#include "modules/aie2_q4nx_host.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace flm::q4nx;

namespace {

int g_failures = 0;

void check_true(bool cond, const std::string& label) {
    if (!cond) {
        std::cerr << "FAIL [" << label << "]\n";
        ++g_failures;
    }
}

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
        m.slice_stride = 2 * one_slice;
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
                float sv = scale_dist(rng);
                if (is_signed && (i & 1)) sv = -sv;
                sc[i] = f2bf(sv);
                mn[i] = is_signed ? f2bf(0.0f) : f2bf(min_dist(rng));
            }
            for (int i = 0; i < 4096; ++i) {
                qs[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }
    return buf;
}

void matmul_ref(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int L) {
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

void verify_case(int rows, int cols, bool is_signed, int vblocks, int slice_rb, const std::string& tag) {
    qmat W{};
    auto storage = make_synthetic_q4nx(W, rows, cols, is_signed, vblocks, slice_rb, 300 + rows + cols);
    check_true(detect_q4_signed(W, !is_signed) == is_signed, tag + ": detect_q4_signed matches");

    std::mt19937 rng(900 + rows);
    std::normal_distribution<float> xdist(0.0f, 0.5f);

    // L=1 fused decode
    std::vector<uint16_t> x(cols), y_got(rows), y_ref(rows);
    for (auto& e : x) e = f2bf(xdist(rng));
    matmul(y_got.data(), rows, W, x.data(), cols, 1);
    matmul_ref(y_ref.data(), rows, W, x.data(), cols, 1);
    double dot = 0.0, na = 0.0, nb = 0.0;
    size_t exact = 0;
    for (int i = 0; i < rows; ++i) {
        const double a = bf2f(y_got[i]), b = bf2f(y_ref[i]);
        dot += a * b; na += a * a; nb += b * b;
        if (y_got[i] == y_ref[i]) ++exact;
    }
    const double cos = dot / (std::sqrt(na * nb) + 1e-30);
    check_true(cos >= 0.999999, tag + ": L=1 fused cosine >= 0.999999");
    check_true(100.0 * exact / rows >= 99.0, tag + ": L=1 bf16 exact >= 99%");

    // Strided submatrix BF16 dequant with canary preservation
    const int dst_stride = cols + 256;
    const uint16_t kCanary = 0xBEEF;
    std::vector<uint16_t> sub(static_cast<size_t>(rows) * dst_stride, kCanary);
    dequant_submatrix_bf16(sub.data(), W, 0, 0, rows, cols, dst_stride);
    std::vector<float> row_f(static_cast<size_t>(cols) * QB_ROWS + 16);
    bool exact_ok = true;
    for (int rb = 0; rb < rows / QB_ROWS && exact_ok; ++rb) {
        dequant_block_row(row_f.data(), W, rb);
        for (int r = 0; r < QB_ROWS && exact_ok; ++r) {
            const size_t row_off = static_cast<size_t>(rb * QB_ROWS + r) * dst_stride;
            for (int c = 0; c < cols; ++c) {
                if (sub[row_off + c] != f2bf(row_f[static_cast<size_t>(c) * QB_ROWS + r])) {
                    exact_ok = false;
                    break;
                }
            }
            for (int c = cols; c < dst_stride && exact_ok; ++c) {
                if (sub[row_off + c] != kCanary) exact_ok = false;
            }
        }
    }
    check_true(exact_ok, tag + ": strided dequant_submatrix_bf16 bit-exact and canary intact");
}

void verify_swiglu_fused_case(int rows, int cols, bool is_signed, int vblocks, int slice_rb, const std::string& tag) {
    // Allocate a single interleaved buffer holding W_up and W_gate slices just like lfm2/llama/qwen3/lfm3.
    const int rbs = rows / QB_ROWS;
    const int cbs = cols / QB_COLS;
    const int per_slice = slice_rb > 0 ? slice_rb : rbs;
    const int num_slices = rbs / per_slice;
    const size_t slice_bytes = static_cast<size_t>(per_slice) * cbs * QB_BYTES;
    std::vector<uint8_t> buf(static_cast<size_t>(num_slices) * 2 * slice_bytes, 0);

    qmat W_up{buf.data(), rows, cols, is_signed, vblocks, slice_rb, slice_rb > 0 ? 2 * slice_bytes : 0};
    qmat W_gate{buf.data() + slice_bytes, rows, cols, is_signed, vblocks, slice_rb, slice_rb > 0 ? 2 * slice_bytes : 0};

    std::mt19937 rng(4242 + rows + cols + (is_signed ? 1 : 2));
    std::uniform_real_distribution<float> scale_dist(0.005f, 0.08f);
    std::uniform_real_distribution<float> min_dist(-0.3f, 0.3f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (qmat* m : {&W_up, &W_gate}) {
        for (int rb = 0; rb < rbs; ++rb) {
            for (int cb = 0; cb < cbs; ++cb) {
                uint8_t* blk = const_cast<uint8_t*>(m->block(rb, cb));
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
    }

    std::normal_distribution<float> xdist(0.0f, 0.7f);
    std::vector<uint16_t> x(cols);
    for (auto& e : x) e = f2bf(xdist(rng));

    std::vector<uint16_t> up_ref(rows), gate_ref(rows), out_ref(rows), out_fused(rows);
    matmul_vec_fused(up_ref.data(), W_up, x.data());
    matmul_vec_fused(gate_ref.data(), W_gate, x.data());
    swiglu_bf16(out_ref.data(), gate_ref.data(), up_ref.data(), static_cast<size_t>(rows));
    matmul_vec_swiglu_fused(out_fused.data(), W_up, W_gate, x.data());

    size_t exact = 0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < rows; ++i) {
        if (out_fused[i] == out_ref[i]) ++exact;
        const double a = bf2f(out_fused[i]), b = bf2f(out_ref[i]);
        dot += a * b; na += a * a; nb += b * b;
    }
    const double cos = dot / (std::sqrt(na * nb) + 1e-30);
    check_true(exact == static_cast<size_t>(rows), tag + ": matmul_vec_swiglu_fused bit-exact vs unfused");
    check_true(cos >= 0.999999, tag + ": matmul_vec_swiglu_fused cosine >= 0.999999");
}

} // namespace

int run_aie2_q4nx_avx512_tests() {
    verify_case(256, 512, true, 2, 0, "lfm2_q4_0_v2");
    verify_case(512, 1024, true, 2, 16, "lfm2_q4_0_upgate_sliced");
    verify_case(256, 768, false, 2, 0, "llama_q4_1_v2");
    verify_case(512, 1024, false, 2, 16, "qwen3_q4_1_upgate_sliced");

    verify_swiglu_fused_case(512, 512, true, 2, 16, "lfm2_q4_0_swiglu_fused");
    verify_swiglu_fused_case(1024, 512, false, 2, 16, "qwen3_q4_1_swiglu_fused");
    verify_swiglu_fused_case(256, 768, false, 2, 0, "contiguous_q4_1_swiglu_fused");

    // Verify vblocks=1, odd row-block counts, power-of-two 2048 dst_stride L1-staged dequant,
    // partial row-range helpers with canary preservation, and cb-tiled multi-token matmul (L = 2..31).
    verify_case(160, 512, true, 1, 0, "odd_rb_q4_0_v1");
    verify_case(160, 768, false, 1, 0, "odd_rb_q4_1_v1");
    for (bool is_signed : {true, false}) {
        const std::string tag = is_signed ? "q4_0_ext" : "q4_1_ext";
        qmat W{};
        auto storage = make_synthetic_q4nx(W, 256, 1024, is_signed, 2, 0, is_signed ? 1101 : 1202);

        // Power-of-two dst_stride = 2048 (4096 B/row) specifically exercises L1D 4K set aliasing fix.
        {
            const int dst_stride = 2048;
            const uint16_t kCanary = 0xCAFE;
            constexpr size_t elements = 256 * dst_stride;
            std::vector<uint16_t> storage_with_alignment(elements + 32, kCanary);
            void* aligned = storage_with_alignment.data();
            size_t bytes = storage_with_alignment.size() * sizeof(uint16_t);
            auto* sub = static_cast<uint16_t*>(std::align(64, elements * sizeof(uint16_t), aligned, bytes));
            for (int n = 0; n < 256; n += 2 * QB_ROWS) {
                dequant_submatrix_bf16(sub + static_cast<size_t>(n) * dst_stride, W,
                                       n, 0, 2 * QB_ROWS, 1024, dst_stride, true);
            }
            std::vector<float> row_f(static_cast<size_t>(1024) * QB_ROWS + 16);
            bool ok = true;
            for (int rb = 0; rb < 256 / QB_ROWS && ok; ++rb) {
                dequant_block_row(row_f.data(), W, rb);
                for (int r = 0; r < QB_ROWS && ok; ++r) {
                    const size_t ro = static_cast<size_t>(rb * QB_ROWS + r) * dst_stride;
                    for (int c = 0; c < 1024; ++c) {
                        if (sub[ro + c] != f2bf(row_f[static_cast<size_t>(c) * QB_ROWS + r])) {
                            ok = false;
                            break;
                        }
                    }
                    for (int c = 1024; c < dst_stride && ok; ++c) {
                        if (sub[ro + c] != kCanary) ok = false;
                    }
                }
            }
            check_true(ok, tag + ": partitioned streaming dequantization is bit-exact with strided padding");
        }

        // Multi-token cb-tiled matmul (L = 2, 3, 4, 7, 16, 31) with strided ldx/ldy.
        std::mt19937 rng(is_signed ? 5501 : 5502);
        std::normal_distribution<float> xdist(0.0f, 0.5f);
        for (int L : {2, 3, 4, 7, 16, 31}) {
            const int ldx = 1024 + 16;
            const int ldy = 256 + 16;
            const uint16_t kCanary = 0x5A5A;
            std::vector<uint16_t> x(static_cast<size_t>(L) * ldx, 0);
            for (int l = 0; l < L; ++l) {
                for (int k = 0; k < 1024; ++k) x[static_cast<size_t>(l) * ldx + k] = f2bf(xdist(rng));
            }
            std::vector<uint16_t> y_got(static_cast<size_t>(L) * ldy, kCanary);
            std::vector<uint16_t> y_ref(static_cast<size_t>(L) * ldy, kCanary);
            matmul(y_got.data(), ldy, W, x.data(), ldx, L);
            matmul_ref(y_ref.data(), ldy, W, x.data(), ldx, L);
            double dot = 0.0, na = 0.0, nb = 0.0;
            bool canary_ok = true;
            for (int l = 0; l < L; ++l) {
                for (int r = 0; r < 256; ++r) {
                    const double a = bf2f(y_got[static_cast<size_t>(l) * ldy + r]);
                    const double b = bf2f(y_ref[static_cast<size_t>(l) * ldy + r]);
                    dot += a * b; na += a * a; nb += b * b;
                }
                for (int r = 256; r < ldy; ++r) {
                    if (y_got[static_cast<size_t>(l) * ldy + r] != kCanary) canary_ok = false;
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(cos >= 0.999999, tag + ": cb-tiled matmul L=" + std::to_string(L) + " cos>=0.999999");
            check_true(canary_ok, tag + ": cb-tiled matmul L=" + std::to_string(L) + " canary intact");
        }

        // Partial row-range helpers (even and odd split boundaries + canary preservation).
        {
            qmat Wg{};
            auto storage_g = make_synthetic_q4nx(Wg, 256, 1024, is_signed, 2, 0, is_signed ? 2101 : 2202);
            std::vector<uint16_t> x1(1024);
            for (auto& v : x1) v = f2bf(xdist(rng));
            std::vector<uint16_t> y_full(256), sg_full(256);
            matmul_vec_fused(y_full.data(), W, x1.data());
            matmul_vec_swiglu_fused(sg_full.data(), W, Wg, x1.data());

            for (const auto& [rb0, rb1] : std::vector<std::pair<int, int>>{{2, 6}, {1, 6}, {3, 8}}) {
                const uint16_t kCanary = 0xDEAD;
                std::vector<uint16_t> y_part(256, kCanary), sg_part(256, kCanary);
                std::vector<float> yf_part(256, -777.0f);
                matmul_vec_fused_range(y_part.data(), W, x1.data(), rb0, rb1);
                matmul_vec_fused_f32_range(yf_part.data(), W, x1.data(), rb0, rb1);
                matmul_vec_swiglu_fused_range(sg_part.data(), W, Wg, x1.data(), rb0, rb1);
                bool ok = true;
                for (int i = 0; i < 256; ++i) {
                    if (i >= rb0 * 32 && i < rb1 * 32) {
                        if (y_part[i] != y_full[i] || f2bf(yf_part[i]) != y_full[i] || sg_part[i] != sg_full[i]) {
                            ok = false;
                        }
                    } else {
                        if (y_part[i] != kCanary || yf_part[i] != -777.0f || sg_part[i] != kCanary) {
                            ok = false;
                        }
                    }
                }
                check_true(ok, tag + ": range [" + std::to_string(rb0) + "," + std::to_string(rb1) + ") exact + canary");
            }
        }
    }

    // Verify AVX-512 bf16_dot_f32, bf16_axpy_f32, rms_norm_vec, residual_add, rope_head across tail lengths.
    {
        std::mt19937 rng(777);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int n : {1, 7, 15, 16, 17, 31, 32, 33, 64, 128, 256}) {
            std::vector<float> a(n), acc_got(n, 0.25f), acc_ref(n, 0.25f);
            std::vector<uint16_t> b(n), c(n), w(n), y_got(n);
            for (int i = 0; i < n; ++i) {
                a[i] = dist(rng);
                b[i] = f2bf(dist(rng));
                c[i] = f2bf(dist(rng));
                w[i] = f2bf(0.5f + 0.5f * dist(rng));
            }
            const float dot_got = bf16_dot_f32(a.data(), b.data(), n);
            double dot_ref = 0.0;
            for (int i = 0; i < n; ++i) dot_ref += static_cast<double>(a[i]) * static_cast<double>(bf2f(b[i]));
            check_true(std::fabs(dot_got - dot_ref) <= 1e-4 * (std::fabs(dot_ref) + 1.0),
                       "avx512 bf16_dot_f32 n=" + std::to_string(n));

            bf16_axpy_f32(acc_got.data(), 0.37f, b.data(), n);
            bool axpy_ok = true;
            for (int i = 0; i < n; ++i) {
                acc_ref[i] += 0.37f * bf2f(b[i]);
                if (std::fabs(acc_got[i] - acc_ref[i]) > 1e-5f) axpy_ok = false;
            }
            check_true(axpy_ok, "avx512 bf16_axpy_f32 n=" + std::to_string(n));

            auto c_add = c;
            residual_add(c_add.data(), b.data(), static_cast<size_t>(n));
            bool add_ok = true;
            for (int i = 0; i < n; ++i) {
                if (c_add[i] != f2bf(bf2f(c[i]) + bf2f(b[i]))) add_ok = false;
            }
            check_true(add_ok, "avx512 residual_add exact n=" + std::to_string(n));

            rms_norm_vec(y_got.data(), b.data(), w.data(), n, 1e-6f);
            double ss = 0.0;
            for (int i = 0; i < n; ++i) { double v = bf2f(b[i]); ss += v * v; }
            const double inv = 1.0 / std::sqrt(ss / n + 1e-6);
            double max_e = 0.0;
            for (int i = 0; i < n; ++i) {
                max_e = std::max(max_e, std::fabs(bf2f(y_got[i]) - bf2f(w[i]) * (bf2f(b[i]) * inv)));
            }
            check_true(max_e < 0.03, "avx512 rms_norm_vec n=" + std::to_string(n));
        }

        // Verify AVX-512 rope_head across DH = 64, 128, 256, and non-32-multiple DH = 36.
        for (int dh : {36, 64, 128, 256}) {
            std::vector<uint16_t> h_got(dh), h_ref(dh);
            for (int i = 0; i < dh; ++i) h_got[i] = h_ref[i] = f2bf(dist(rng));
            std::vector<float> cosv(dh / 2), sinv(dh / 2);
            for (int i = 0; i < dh / 2; ++i) {
                cosv[i] = std::cos(0.21f * (i + 1));
                sinv[i] = std::sin(0.21f * (i + 1));
            }
            rope_head(h_got.data(), cosv.data(), sinv.data(), dh);
            for (int i = 0; i < dh / 2; ++i) {
                const float a = bf2f(h_ref[i]), b = bf2f(h_ref[i + dh / 2]);
                h_ref[i] = f2bf(a * cosv[i] - b * sinv[i]);
                h_ref[i + dh / 2] = f2bf(b * cosv[i] + a * sinv[i]);
            }
            double max_e = 0.0;
            for (int i = 0; i < dh; ++i) max_e = std::max(max_e, static_cast<double>(std::fabs(bf2f(h_got[i]) - bf2f(h_ref[i]))));
            check_true(max_e < 0.02, "avx512 rope_head dh=" + std::to_string(dh));
        }
    }

    // Regression: under -O3 -ffast-math -mavx512f, large negative gates (v < -88.7)
    // must not overflow exp(-v) into +inf / NaN via reciprocal approximation.
    {
        const size_t n = 4096;
        std::vector<uint16_t> gate(n), up(n), out(n);
        for (size_t i = 0; i < n; ++i) {
            const float g = -250.0f + static_cast<float>(i % 500);
            gate[i] = f2bf(g);
            up[i] = f2bf(3.5f);
        }
        swiglu_bf16(out.data(), gate.data(), up.data(), n);
        bool finite_ok = true;
        for (size_t i = 0; i < n; ++i) {
            if ((out[i] & 0x7F80u) == 0x7F80u) {
                finite_ok = false;
                break;
            }
            const float g = bf2f(gate[i]);
            if (g <= -88.0f && out[i] != 0u && out[i] != 0x8000u) {
                finite_ok = false;
                break;
            }
        }
        check_true(finite_ok, "swiglu_bf16 finite under -ffast-math for extreme negative/positive gates");
    }

    // Directly exercise the non-AVX512-BF16 AVX-512F fallback kernels (dequant_block_to_tile_avx512,
    // matmul_vec_row_block_avx512, matmul_vec_row_pair_avx512) even on AVX-512-BF16 CPUs, plus L <= 0 guard.
    for (bool is_signed : {true, false}) {
        const std::string tag = is_signed ? "avx512f_fallback_q4_0" : "avx512f_fallback_q4_1";
        qmat W{};
        auto storage = make_synthetic_q4nx(W, 128, 512, is_signed, 2, 0, is_signed ? 8801 : 8802);

        uint16_t sentinel = 0xCAFE;
        matmul(&sentinel, W.rows, W, &sentinel, W.cols, 0);
        matmul(&sentinel, W.rows, W, &sentinel, W.cols, -2);
        check_true(sentinel == 0xCAFE, tag + ": avx512 matmul ignores L <= 0");

        alignas(64) uint16_t tile_avx[QB_ROWS][QB_COLS];
        dequant_block_to_tile_avx512(tile_avx, W.block(0, 0), is_signed);
        std::vector<float> row_f(static_cast<size_t>(W.cols) * QB_ROWS + 16);
        dequant_block_row(row_f.data(), W, 0);
        bool tile_ok = true;
        for (int r = 0; r < QB_ROWS && tile_ok; ++r) {
            for (int c = 0; c < QB_COLS; ++c) {
                if (tile_avx[r][c] != f2bf(row_f[static_cast<size_t>(c) * QB_ROWS + r])) {
                    tile_ok = false;
                    break;
                }
            }
        }
        check_true(tile_ok, tag + ": dequant_block_to_tile_avx512 bit-exact vs FP32 reference");

        std::mt19937 rng(is_signed ? 8901 : 8902);
        std::normal_distribution<float> xdist(0.0f, 0.5f);
        std::vector<uint16_t> x(static_cast<size_t>(W.cols));
        for (auto& v : x) v = f2bf(xdist(rng));
        std::vector<float> xf, x_gsum;
        prep_x_f32_and_gsums(xf, x_gsum, x.data(), W.cols, true);

        std::vector<float> y_ref_f32(64, 0.0f);
        for (int rb = 0; rb < 2; ++rb) {
            dequant_block_row(row_f.data(), W, rb);
            for (int r = 0; r < QB_ROWS; ++r) {
                float acc = 0.0f;
                for (int k = 0; k < W.cols; ++k) {
                    acc += bf2f(x[k]) * row_f[static_cast<size_t>(k) * QB_ROWS + r];
                }
                y_ref_f32[static_cast<size_t>(rb) * QB_ROWS + r] = acc;
            }
        }

        __m512 a0, a1, p00, p01, p10, p11;
        matmul_vec_row_block_avx512(W, 0, xf.data(), x_gsum.data(), a0, a1);
        matmul_vec_row_pair_avx512(W, 0, 1, xf.data(), x_gsum.data(), p00, p01, p10, p11);
        float out_single[32], out_pair[64];
        _mm512_storeu_ps(out_single, a0);
        _mm512_storeu_ps(out_single + 16, a1);
        _mm512_storeu_ps(out_pair, p00);
        _mm512_storeu_ps(out_pair + 16, p01);
        _mm512_storeu_ps(out_pair + 32, p10);
        _mm512_storeu_ps(out_pair + 48, p11);

        double max_err1 = 0.0, max_err2 = 0.0;
        double dot1 = 0.0, na1 = 0.0, nb1 = 0.0;
        double dot2 = 0.0, na2 = 0.0, nb2 = 0.0;
        for (int i = 0; i < 32; ++i) {
            max_err1 = std::max(max_err1, std::fabs(static_cast<double>(out_single[i]) - y_ref_f32[i]));
            const double g = bf2f(f2bf(out_single[i])), r = bf2f(f2bf(y_ref_f32[i]));
            dot1 += g * r; na1 += g * g; nb1 += r * r;
        }
        for (int i = 0; i < 64; ++i) {
            max_err2 = std::max(max_err2, std::fabs(static_cast<double>(out_pair[i]) - y_ref_f32[i]));
            const double g = bf2f(f2bf(out_pair[i])), r = bf2f(f2bf(y_ref_f32[i]));
            dot2 += g * r; na2 += g * g; nb2 += r * r;
        }
        check_true(max_err1 < 1e-4 && dot1 / (std::sqrt(na1 * nb1) + 1e-30) >= 0.999999,
                   tag + ": matmul_vec_row_block_avx512 matches FP32 reference");
        check_true(max_err2 < 1e-4 && dot2 / (std::sqrt(na2 * nb2) + 1e-30) >= 0.999999,
                   tag + ": matmul_vec_row_pair_avx512 matches FP32 reference");

        // AVX-512 fused GeGLU full & partial range vs unfused matmul_vec_fused + geglu_bf16.
        qmat Wg{};
        auto storage_g = make_synthetic_q4nx(Wg, 128, 512, is_signed, 2, 0, is_signed ? 8911 : 8912);
        std::vector<uint16_t> u_ref(128), g_ref(128), out_ref(128), out_fused(128), out_rng(128, 0xBEEFu);
        matmul_vec_fused(u_ref.data(), W, x.data());
        matmul_vec_fused(g_ref.data(), Wg, x.data());
        geglu_bf16(out_ref.data(), g_ref.data(), u_ref.data(), 128);
        matmul_vec_geglu_fused(out_fused.data(), W, Wg, x.data());
        matmul_vec_geglu_fused_range(out_rng.data(), W, Wg, x.data(), 1, 3);
        bool rng_ok = (out_fused == out_ref);
        for (int i = 0; i < 128 && rng_ok; ++i) {
            const uint16_t exp = (i >= 32 && i < 96) ? out_ref[i] : 0xBEEFu;
            if (out_rng[i] != exp) rng_ok = false;
        }
        check_true(rng_ok, tag + ": AVX-512 matmul_vec_geglu_fused + range bit-exact vs unfused");

        // AVX-512 matmul_vec_pick_bf16 bit-exact vs full matmul_vec_fused across unique/duplicate/same-block/oob IDs.
        {
            const int picks[] = {0, 31, 32, 33, 127, 32, -1, 128};
            float got_pick[8];
            std::fill_n(got_pick, 8, -123.0f);
            matmul_vec_pick_bf16(got_pick, W, x.data(), picks, 8);
            bool pick_ok = true;
            for (int i = 0; i < 8; ++i) {
                const int pid = picks[i];
                const float exp = (pid >= 0 && static_cast<size_t>(pid) < u_ref.size())
                    ? bf2f(u_ref[static_cast<size_t>(pid)])
                    : 0.0f;
                if (got_pick[i] != exp) {
                    pick_ok = false;
                    break;
                }
            }
            check_true(pick_ok, tag + ": AVX-512 matmul_vec_pick_bf16 bit-exact vs full matmul_vec_fused");
        }
    }

    // Verify exp_ps_avx512 accuracy and underflow/extreme-value safety.
    {
        alignas(64) float inp[16], out[16];
        bool exp_ok = true;
        for (int step = 0; step < 6; ++step) {
            for (int i = 0; i < 16; ++i) {
                inp[i] = -static_cast<float>(step * 16 + i) * 0.9f;
            }
            _mm512_store_ps(out, exp_ps_avx512(_mm512_load_ps(inp)));
            for (int i = 0; i < 16; ++i) {
                const double ref = std::exp(static_cast<double>(inp[i]));
                if (inp[i] <= -87.34f) {
                    if (out[i] != 0.0f) exp_ok = false;
                } else {
                    const double rel = std::fabs(static_cast<double>(out[i]) - ref) / (ref + 1e-38);
                    if (!std::isfinite(out[i]) || rel > 2e-6) exp_ok = false;
                }
            }
        }
        // Extreme values must stay finite (zero on huge negative, 1.0 at 0).
        for (int i = 0; i < 16; ++i) inp[i] = (i == 0) ? 0.0f : ((i & 1) ? -1e20f : -100.0f);
        _mm512_store_ps(out, exp_ps_avx512(_mm512_load_ps(inp)));
        if (out[0] != 1.0f) exp_ok = false;
        for (int i = 1; i < 16; ++i) if (out[i] != 0.0f) exp_ok = false;
        check_true(exp_ok, "exp_ps_avx512 matches FP64 std::exp (<2e-6 rel) and flushes underflow cleanly");

        // Verify 16-wide sigmoid_ps_avx512, silu_ps_avx512, gelu_tanh_ps_avx512 + BF16 wrappers
        // across extremes (<= -88, -10, 0, +10, >= +88), non-multiple-of-16 tails, and in-place aliasing.
        alignas(64) const float edge_in[16] = {
            -200.0f, -88.0f, -87.5f, -15.0f, -10.0f, -3.5f, -1.0f, -0.0f,
            0.0f, 0.25f, 1.0f, 3.5f, 10.0f, 15.0f, 88.0f, 200.0f
        };
        alignas(64) float sig_out[16], silu_out[16], gelu_out[16];
        _mm512_store_ps(sig_out, sigmoid_ps_avx512(_mm512_load_ps(edge_in)));
        _mm512_store_ps(silu_out, silu_ps_avx512(_mm512_load_ps(edge_in)));
        _mm512_store_ps(gelu_out, gelu_tanh_ps_avx512(_mm512_load_ps(edge_in)));
        bool act_ok = true;
        for (int i = 0; i < 16; ++i) {
            const float x = edge_in[i];
            const float r_sig  = sigmoidf(x);
            const float r_silu = siluf(x);
            const float r_gelu = gelu_tanh_f32(x);
            if (!std::isfinite(sig_out[i]) || std::fabs(sig_out[i] - r_sig) > 2e-6f) act_ok = false;
            if (!std::isfinite(silu_out[i]) || std::fabs(silu_out[i] - r_silu) > 2e-6f * (std::fabs(r_silu) + 1.0f)) act_ok = false;
            if (!std::isfinite(gelu_out[i]) || std::fabs(gelu_out[i] - r_gelu) > 5e-6f * (std::fabs(r_gelu) + 1.0f)) act_ok = false;
        }
        check_true(act_ok, "sigmoid_ps/silu_ps/gelu_tanh_ps_avx512 match scalar across extremes");

        const size_t n_act = 20013;  // crosses OpenMP threshold (>= 16384) with non-16 tail
        std::vector<uint16_t> gate_v(n_act), up_v(n_act), bias_v(n_act);
        std::vector<uint16_t> sw_got(n_act), ge_got(n_act), si_got(n_act), bg_got(n_act), sig_got(n_act), sig_ip(n_act);
        std::mt19937 act_rng(20261216);
        std::uniform_real_distribution<float> act_dist(-14.0f, 14.0f);
        for (size_t i = 0; i < n_act; ++i) {
            gate_v[i] = f2bf(act_dist(act_rng));
            up_v[i]   = f2bf(act_dist(act_rng));
            bias_v[i] = f2bf(act_dist(act_rng) * 0.25f);
        }
        sw_got = gate_v;  // test in-place aliasing out == gate
        swiglu_bf16(sw_got.data(), sw_got.data(), up_v.data(), n_act);
        geglu_bf16(ge_got.data(), gate_v.data(), up_v.data(), n_act);
        si_got = gate_v;
        silu_inplace_bf16(si_got.data(), n_act);
        sigmoid_bf16(sig_got.data(), gate_v.data(), n_act);
        sig_ip = gate_v;
        sigmoid_bf16(sig_ip.data(), sig_ip.data(), n_act);
        bg_got = gate_v;
        bias_gelu_tanh_bf16(bg_got.data(), bias_v.data(), static_cast<int>(n_act));

        auto signed_bf16_ulp = [](uint16_t a, uint16_t b) -> int {
            auto to_ord = [](uint16_t h) -> int {
                return (h & 0x8000u) ? -static_cast<int>(h & 0x7FFFu) : static_cast<int>(h);
            };
            return std::abs(to_ord(a) - to_ord(b));
        };
        auto sigmoid_fp64 = [](double x) -> double {
            if (x <= -88.0) return 0.0;
            if (x >= 88.0) return 1.0;
            return 1.0 / (1.0 + std::exp(-x));
        };
        auto silu_fp64 = [](double x) -> double {
            if (x <= -88.0) return 0.0;
            if (x >= 88.0) return x;
            return x / (1.0 + std::exp(-x));
        };
        auto gelu_fp64 = [](double x) -> double {
            if (x <= -10.0) return 0.0;
            if (x >= 10.0) return x;
            constexpr double kSqrt2OverPi = 0.7978845608028654;
            const double inner = kSqrt2OverPi * (x + 0.044715 * x * x * x);
            return x / (1.0 + std::exp(-2.0 * inner));
        };

        bool bf16_act_ok = true;
        for (size_t i = 0; i < n_act; ++i) {
            const double gf = static_cast<double>(bf2f(gate_v[i]));
            const double uf = static_cast<double>(bf2f(up_v[i]));
            const double bf = static_cast<double>(bf2f(bias_v[i]));
            const uint16_t sig_ref = f2bf(static_cast<float>(sigmoid_fp64(gf)));
            const uint16_t si_ref = f2bf(static_cast<float>(silu_fp64(gf)));
            const uint16_t bg_ref = f2bf(static_cast<float>(gelu_fp64(gf + bf)));
            const uint16_t sw_ref = f2bf(static_cast<float>(static_cast<double>(bf2f(si_ref)) * uf));
            const uint16_t ge_ref = f2bf(static_cast<float>(static_cast<double>(bf2f(f2bf(static_cast<float>(gelu_fp64(gf))))) * uf));
            // Single-rounded BF16 activations stay within <=1 ULP of FP64 exact; double-rounded
            // SwiGLU/GeGLU (`bf16(bf16(act(g)) * u)`) can shift by <=2 BF16 ULPs when `act(g)`
            // sits within 1 FP32 ULP of an exact BF16 halfway tie (e.g. silu(5.9375) = 5.9218744 vs 5.921875).
            if (sig_got[i] != sig_ip[i] || signed_bf16_ulp(sig_got[i], sig_ref) > 1 ||
                signed_bf16_ulp(si_got[i], si_ref) > 1 || signed_bf16_ulp(bg_got[i], bg_ref) > 1 ||
                signed_bf16_ulp(sw_got[i], sw_ref) > 2 || signed_bf16_ulp(ge_got[i], ge_ref) > 2) {
                bf16_act_ok = false;
                break;
            }
        }
        check_true(bf16_act_ok, "swiglu_bf16/geglu_bf16 (<=2 ULP) and sigmoid/silu_inplace/bias_gelu_tanh (<=1 ULP) vs FP64");
    }

    // Verify bf16_dot_bf16_f32 and AVX-512 BF16 dense_bf16_matmul across odd & aligned dims with strided canaries.
    {
        std::mt19937 rng(9876);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        for (int n : {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 128, 256, 513}) {
            std::vector<uint16_t> a(n), b(n);
            for (int i = 0; i < n; ++i) {
                a[i] = f2bf(dist(rng));
                b[i] = f2bf(dist(rng));
            }
            const float got = bf16_dot_bf16_f32(a.data(), b.data(), n);
            double ref = 0.0;
            for (int i = 0; i < n; ++i) ref += static_cast<double>(bf2f(a[i])) * static_cast<double>(bf2f(b[i]));
            check_true(std::fabs(got - ref) <= 1e-4 * (std::fabs(ref) + 1.0),
                       "avx512 bf16_dot_bf16_f32 n=" + std::to_string(n));
        }

        const std::vector<std::array<int, 3>> shapes = {
            {1, 1, 1}, {3, 15, 3}, {5, 31, 7}, {19, 73, 37}, {33, 128, 65}
        };
        for (const auto& s : shapes) {
            const int M = s[0], K = s[1], N = s[2];
            const int ldx = K + 5, ldw = K + 7, ldy = N + 9;
            const uint16_t kCanary = 0xCAFE;
            std::vector<uint16_t> x(static_cast<size_t>(M) * ldx, 0x7FC0u);
            std::vector<uint16_t> w(static_cast<size_t>(N) * ldw, 0x7FC0u);
            std::vector<uint16_t> y(static_cast<size_t>(M) * ldy, kCanary);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < K; ++k) x[static_cast<size_t>(m) * ldx + k] = f2bf(dist(rng));
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < K; ++k) w[static_cast<size_t>(n) * ldw + k] = f2bf(dist(rng));
            dense_bf16_matmul(y.data(), ldy, w.data(), ldw, x.data(), ldx, M, K, N);

            double dot = 0.0, na = 0.0, nb = 0.0;
            bool can_ok = true;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += static_cast<double>(bf2f(x[static_cast<size_t>(m) * ldx + k])) *
                               static_cast<double>(bf2f(w[static_cast<size_t>(n) * ldw + k]));
                    }
                    const double got = static_cast<double>(bf2f(y[static_cast<size_t>(m) * ldy + n]));
                    dot += got * ref; na += got * got; nb += ref * ref;
                }
                for (int n = N; n < ldy; ++n) {
                    if (y[static_cast<size_t>(m) * ldy + n] != kCanary) can_ok = false;
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(cos >= 0.9999 || (na == 0.0 && nb == 0.0),
                       "avx512 dense_bf16_matmul " + std::to_string(M) + "x" + std::to_string(K) + "x" + std::to_string(N));
            check_true(can_ok, "avx512 dense_bf16_matmul canary intact");
        }
    }

    // Verify L2-packed v_pair AVX-512 BF16 GQA fast paths (L >= 16, odd lengths, DH = 64/128/256,
    // nkv >= nthr and nkv < nthr, bidirectional full & windowed + NaN poisoning, striped causal, linear global).
    {
        std::mt19937 rng(202607);
        std::normal_distribution<float> dist(0.0f, 0.4f);

        // 1. Bidirectional full & sliding-window across DH={64,128,256,512}, bulk_kv & shared-pack, rad={0,1,3,4,5}
        for (const auto& cfg : std::vector<std::array<int, 5>>{
                 {23, 16, 16, 64, 0}, {19, 16, 8, 128, 0}, {21, 3, 1, 256, 4}, {18, 4, 2, 64, 3},
                 {19, 16, 16, 64, 1}, {21, 8, 1, 128, 1}, {23, 4, 1, 512, 5}}) {
            const int L = cfg[0], rad = cfg[4];
            const uint32_t nh = static_cast<uint32_t>(cfg[1]);
            const uint32_t nkv = static_cast<uint32_t>(cfg[2]);
            const uint32_t dh = static_cast<uint32_t>(cfg[3]);
            const uint32_t rep = nh / nkv;
            const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
            std::vector<uint16_t> q(static_cast<size_t>(L) * nh * dh);
            std::vector<uint16_t> k(static_cast<size_t>(L) * nkv * dh);
            std::vector<uint16_t> v(static_cast<size_t>(L) * nkv * dh);
            for (auto& e : q) e = f2bf(dist(rng));
            for (auto& e : k) e = f2bf(dist(rng));
            for (auto& e : v) e = f2bf(dist(rng));
            std::vector<uint16_t> out(q.size(), 0);
            gqa_bidirectional_attention_host(out.data(), q.data(), k.data(), v.data(), L, nh, nkv, dh, scale, rad);

            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int t = 0; t < L; ++t) {
                const int lo = rad > 0 ? std::max(0, t - rad) : 0;
                const int hi = rad > 0 ? std::min(L - 1, t + rad) : (L - 1);
                for (uint32_t hd = 0; hd < nh; ++hd) {
                    const uint32_t kh = hd / rep;
                    std::vector<double> sc(static_cast<size_t>(hi - lo + 1));
                    double mx = -1e300;
                    for (int j = lo; j <= hi; ++j) {
                        double s = 0.0;
                        for (uint32_t d = 0; d < dh; ++d) {
                            s += static_cast<double>(bf2f(q[static_cast<size_t>(t) * nh * dh + hd * dh + d])) *
                                 static_cast<double>(bf2f(k[static_cast<size_t>(j) * nkv * dh + kh * dh + d]));
                        }
                        sc[static_cast<size_t>(j - lo)] = s * scale;
                        mx = std::max(mx, sc[static_cast<size_t>(j - lo)]);
                    }
                    double sum = 0.0;
                    for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                    for (uint32_t d = 0; d < dh; ++d) {
                        double acc = 0.0;
                        for (int j = lo; j <= hi; ++j) {
                            acc += (sc[static_cast<size_t>(j - lo)] / sum) *
                                   static_cast<double>(bf2f(v[static_cast<size_t>(j) * nkv * dh + kh * dh + d]));
                        }
                        const double got = static_cast<double>(bf2f(out[static_cast<size_t>(t) * nh * dh + hd * dh + d]));
                        dot += got * acc; na += got * got; nb += acc * acc;
                    }
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(cos >= 0.9999,
                       "avx512 packed gqa_bidirectional L=" + std::to_string(L) + " dh=" + std::to_string(dh) +
                       " rad=" + std::to_string(rad) + " cos=" + std::to_string(cos));
            if (rad > 0) {
                // Out-of-window NaN poisoning at tail must not leak into rows [0, 1] (exercising 2q window step).
                auto k_p = k, v_p = v;
                std::fill_n(k_p.data() + static_cast<size_t>(L - 1) * nkv * dh, nkv * dh, 0x7FC0u);
                std::fill_n(v_p.data() + static_cast<size_t>(L - 1) * nkv * dh, nkv * dh, 0x7FC0u);
                std::vector<uint16_t> out_p(q.size(), 0);
                gqa_bidirectional_attention_host(out_p.data(), q.data(), k_p.data(), v_p.data(), L, nh, nkv, dh, scale, rad);
                bool head_ok = true;
                for (uint32_t c = 0; c < 2u * nh * dh; ++c) {
                    if (out_p[c] != out[c]) { head_ok = false; break; }
                }
                check_true(head_ok, "avx512 packed sliding bidirectional rows 0..1 immune to tail out-of-window NaN");
                // Symmetric poisoning at k=0 must not leak into the final two rows [L-2, L-1].
                auto k_p0 = k, v_p0 = v;
                std::fill_n(k_p0.data(), nkv * dh, 0x7FC0u);
                std::fill_n(v_p0.data(), nkv * dh, 0x7FC0u);
                std::vector<uint16_t> out_p0(q.size(), 0);
                gqa_bidirectional_attention_host(out_p0.data(), q.data(), k_p0.data(), v_p0.data(), L, nh, nkv, dh, scale, rad);
                bool tail_ok = true;
                const size_t tail_off = static_cast<size_t>(L - 2) * nh * dh;
                for (size_t c = tail_off; c < out.size(); ++c) {
                    if (out_p0[c] != out[c]) { tail_ok = false; break; }
                }
                check_true(tail_ok, "avx512 packed sliding bidirectional rows L-2..L-1 immune to head out-of-window NaN");
            }
        }

        // 2. Striped causal GQA fast path (4q DH=64 bulk & shared-pack + 2q DH=128) + future NaN poisoning
        for (const auto& scfg : std::vector<std::array<uint32_t, 3>>{
                 {16u, 8u, 64u}, {8u, 2u, 64u}, {16u, 8u, 128u}}) {
            const uint32_t nh = scfg[0], nkv = scfg[1], dh = scfg[2], max_l = 32;
            const int pos0 = 5, n = 23, total = pos0 + n;
            const uint32_t dq = nh * dh, dk = nkv * dh;
            const size_t band = static_cast<size_t>(max_l) * (dk / 2);
            const size_t k03 = 0, k47 = band, v03 = 2 * band, v47 = 3 * band;
            std::vector<uint16_t> kv(4 * band, 0x7FC0u);
            for (int pos = 0; pos < total; ++pos) {
                for (uint32_t kh = 0; kh < nkv; ++kh) {
                    for (uint32_t d = 0; d < dh; ++d) {
                        kv[striped_kv_index(false, kh, static_cast<uint32_t>(pos), d, nkv, dh, k03, k47, v03, v47)] = f2bf(dist(rng));
                        kv[striped_kv_index(true, kh, static_cast<uint32_t>(pos), d, nkv, dh, k03, k47, v03, v47)] = f2bf(dist(rng));
                    }
                }
            }
            std::vector<uint16_t> q(static_cast<size_t>(n) * dq), out(static_cast<size_t>(n) * dq, 0);
            for (auto& e : q) e = f2bf(dist(rng));
            gqa_attention_host(out.data(), q.data(), kv.data(), n, pos0, nh, nkv, dh, k03, k47, v03, v47);

            const double scale = 1.0 / std::sqrt(static_cast<double>(dh));
            double dot = 0.0, na = 0.0, nb = 0.0;
            bool finite_ok = true;
            for (int t = 0; t < n; ++t) {
                const int pos = pos0 + t;
                for (uint32_t hd = 0; hd < nh; ++hd) {
                    const uint32_t kh = hd / (nh / nkv);
                    std::vector<double> sc(static_cast<size_t>(pos + 1));
                    double mx = -1e300;
                    for (int j = 0; j <= pos; ++j) {
                        double s = 0.0;
                        for (uint32_t d = 0; d < dh; ++d) {
                            s += static_cast<double>(bf2f(q[static_cast<size_t>(t) * dq + hd * dh + d])) *
                                 static_cast<double>(bf2f(kv[striped_kv_index(false, kh, static_cast<uint32_t>(j), d, nkv, dh, k03, k47, v03, v47)]));
                        }
                        sc[static_cast<size_t>(j)] = s * scale;
                        mx = std::max(mx, sc[static_cast<size_t>(j)]);
                    }
                    double sum = 0.0;
                    for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                    for (uint32_t d = 0; d < dh; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j <= pos; ++j) {
                            acc += (sc[static_cast<size_t>(j)] / sum) *
                                   static_cast<double>(bf2f(kv[striped_kv_index(true, kh, static_cast<uint32_t>(j), d, nkv, dh, k03, k47, v03, v47)]));
                        }
                        const uint16_t raw = out[static_cast<size_t>(t) * dq + hd * dh + d];
                        if ((raw & 0x7F80u) == 0x7F80u) finite_ok = false;
                        const double got = static_cast<double>(bf2f(raw));
                        dot += got * acc; na += got * got; nb += acc * acc;
                    }
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(finite_ok && cos >= 0.9999,
                       "avx512 packed gqa_attention_host dh=" + std::to_string(dh) + " cos=" + std::to_string(cos));
        }

        // 3. Linear global GQA fast path (4q DH=64 + 2q DH=128, n=23, pos0=4, odd total=27)
        for (uint32_t dh : {64u, 128u}) {
            const uint32_t nh = 16, nkv = 2;
            const int pos0 = 4, n = 23, total = pos0 + n;
            const uint32_t dq = nh * dh, dk = nkv * dh;
            const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
            std::vector<uint16_t> q(static_cast<size_t>(n) * dq);
            std::vector<uint16_t> kc(static_cast<size_t>(total + 4) * dk, 0x7FC0u);
            std::vector<uint16_t> vc(static_cast<size_t>(total + 4) * dk, 0x7FC0u);
            for (auto& e : q) e = f2bf(dist(rng));
            for (size_t i = 0; i < static_cast<size_t>(total) * dk; ++i) {
                kc[i] = f2bf(dist(rng));
                vc[i] = f2bf(dist(rng));
            }
            std::vector<uint16_t> out(q.size(), 0);
            gqa_attention_linear_host(out.data(), q.data(), kc.data(), vc.data(), n, pos0, nh, nkv, dh, scale, 0);

            double dot = 0.0, na = 0.0, nb = 0.0;
            bool finite_ok = true;
            for (int t = 0; t < n; ++t) {
                const int pos = pos0 + t;
                for (uint32_t hd = 0; hd < nh; ++hd) {
                    const uint32_t kh = hd / (nh / nkv);
                    std::vector<double> sc(static_cast<size_t>(pos + 1));
                    double mx = -1e300;
                    for (int j = 0; j <= pos; ++j) {
                        double s = 0.0;
                        for (uint32_t d = 0; d < dh; ++d) {
                            s += static_cast<double>(bf2f(q[static_cast<size_t>(t) * dq + hd * dh + d])) *
                                 static_cast<double>(bf2f(kc[static_cast<size_t>(j) * dk + kh * dh + d]));
                        }
                        sc[static_cast<size_t>(j)] = s * scale;
                        mx = std::max(mx, sc[static_cast<size_t>(j)]);
                    }
                    double sum = 0.0;
                    for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                    for (uint32_t d = 0; d < dh; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j <= pos; ++j) {
                            acc += (sc[static_cast<size_t>(j)] / sum) *
                                   static_cast<double>(bf2f(vc[static_cast<size_t>(j) * dk + kh * dh + d]));
                        }
                        const uint16_t raw = out[static_cast<size_t>(t) * dq + hd * dh + d];
                        if ((raw & 0x7F80u) == 0x7F80u) finite_ok = false;
                        const double got = static_cast<double>(bf2f(raw));
                        dot += got * acc; na += got * got; nb += acc * acc;
                    }
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(finite_ok && cos >= 0.9999,
                       "avx512 packed gqa_attention_linear_host global cos=" + std::to_string(cos));
        }

        // 4. Wrap-safe sliding-window prefill fast path across DH={64,128,256,512}, pos0=0 & wrapped pos0>W, W=2 & W=11
        for (const auto& swcfg : std::vector<std::array<int, 6>>{
                 {0, 23, 4, 1, 256, 11}, {13, 21, 4, 1, 256, 11}, {9, 19, 8, 2, 64, 2},
                 {15, 20, 4, 2, 128, 9}, {7, 17, 4, 1, 512, 8}}) {
            const int pos0 = swcfg[0], n = swcfg[1], W = swcfg[5];
            const uint32_t nh = static_cast<uint32_t>(swcfg[2]);
            const uint32_t nkv = static_cast<uint32_t>(swcfg[3]);
            const uint32_t dh = static_cast<uint32_t>(swcfg[4]);
            const uint32_t dq = nh * dh, dk = nkv * dh;
            const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
            const int total = pos0 + n;
            std::vector<uint16_t> full_k(static_cast<size_t>(total) * dk);
            std::vector<uint16_t> full_v(static_cast<size_t>(total) * dk);
            for (auto& e : full_k) e = f2bf(dist(rng));
            for (auto& e : full_v) e = f2bf(dist(rng));
            // Populate circular ring with history [0, pos0) and poison unused ring slots with NaN.
            std::vector<uint16_t> rk(static_cast<size_t>(W) * dk, 0x7FC0u);
            std::vector<uint16_t> rv(static_cast<size_t>(W) * dk, 0x7FC0u);
            for (int j = std::max(0, pos0 - W); j < pos0; ++j) {
                const int slot = j % W;
                std::memcpy(rk.data() + static_cast<size_t>(slot) * dk,
                            full_k.data() + static_cast<size_t>(j) * dk, dk * sizeof(uint16_t));
                std::memcpy(rv.data() + static_cast<size_t>(slot) * dk,
                            full_v.data() + static_cast<size_t>(j) * dk, dk * sizeof(uint16_t));
            }
            std::vector<uint16_t> nk(full_k.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(pos0) * dk), full_k.end());
            std::vector<uint16_t> nv(full_v.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(pos0) * dk), full_v.end());
            std::vector<uint16_t> q(static_cast<size_t>(n) * dq), out(static_cast<size_t>(n) * dq, 0);
            for (auto& e : q) e = f2bf(dist(rng));

            gqa_attention_sliding_prefill_host(out.data(), q.data(), rk.data(), rv.data(),
                                               nk.data(), nv.data(), n, pos0, nh, nkv, dh, scale, W);

            double dot = 0.0, na = 0.0, nb = 0.0;
            bool finite_ok = true;
            for (int t = 0; t < n; ++t) {
                const int pos = pos0 + t;
                const int j_lo = std::max(0, pos - W + 1);
                for (uint32_t hd = 0; hd < nh; ++hd) {
                    const uint32_t kh = hd / (nh / nkv);
                    std::vector<double> sc(static_cast<size_t>(pos - j_lo + 1));
                    double mx = -1e300;
                    for (int j = j_lo; j <= pos; ++j) {
                        double s = 0.0;
                        for (uint32_t d = 0; d < dh; ++d) {
                            s += static_cast<double>(bf2f(q[static_cast<size_t>(t) * dq + hd * dh + d])) *
                                 static_cast<double>(bf2f(full_k[static_cast<size_t>(j) * dk + kh * dh + d]));
                        }
                        sc[static_cast<size_t>(j - j_lo)] = s * scale;
                        mx = std::max(mx, sc[static_cast<size_t>(j - j_lo)]);
                    }
                    double sum = 0.0;
                    for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                    for (uint32_t d = 0; d < dh; ++d) {
                        double acc = 0.0;
                        for (int j = j_lo; j <= pos; ++j) {
                            acc += (sc[static_cast<size_t>(j - j_lo)] / sum) *
                                   static_cast<double>(bf2f(full_v[static_cast<size_t>(j) * dk + kh * dh + d]));
                        }
                        const uint16_t raw = out[static_cast<size_t>(t) * dq + hd * dh + d];
                        if ((raw & 0x7F80u) == 0x7F80u) finite_ok = false;
                        const double got = static_cast<double>(bf2f(raw));
                        dot += got * acc; na += got * got; nb += acc * acc;
                    }
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(finite_ok && cos >= 0.9999,
                       "avx512 packed gqa_attention_sliding_prefill_host pos0=" + std::to_string(pos0) +
                       " W=" + std::to_string(W) + " dh=" + std::to_string(dh) + " cos=" + std::to_string(cos));

            // Out-of-window NaN poisoning on last new token must not affect rows 0..1 (2q sliding window).
            auto nk_p = nk, nv_p = nv;
            std::fill_n(nk_p.data() + static_cast<size_t>(n - 1) * dk, dk, 0x7FC0u);
            std::fill_n(nv_p.data() + static_cast<size_t>(n - 1) * dk, dk, 0x7FC0u);
            std::vector<uint16_t> out_p(out.size(), 0);
            gqa_attention_sliding_prefill_host(out_p.data(), q.data(), rk.data(), rv.data(),
                                               nk_p.data(), nv_p.data(), n, pos0, nh, nkv, dh, scale, W);
            bool rows01_ok = true;
            for (size_t c = 0; c < static_cast<size_t>(2) * dq; ++c) {
                if (out_p[c] != out[c]) { rows01_ok = false; break; }
            }
            check_true(rows01_ok, "avx512 packed sliding prefill rows 0..1 immune to future out-of-window NaN");
        }

        // 5. Striped segmented causal GQA fast path (Qwen3-Reranker batched prefix + segment, DH=64 4q & DH=128 2q)
        for (const auto& rcfg : std::vector<std::array<int, 5>>{
                 {7, 3, 19, 16, 64}, {9, 5, 17, 16, 128}, {0, 2, 18, 8, 128}}) {
            const int prefix_len = rcfg[0], seg_row0 = rcfg[1], seg_len = rcfg[2];
            const uint32_t nh = static_cast<uint32_t>(rcfg[3]);
            const uint32_t nkv = 8u;
            const uint32_t dh = static_cast<uint32_t>(rcfg[4]);
            const uint32_t dq = nh * dh, dk = nkv * dh;
            const int max_l = 32;
            const int batch_rows = seg_row0 + seg_len + 4;
            const size_t band = static_cast<size_t>(max_l) * (dk / 2);
            const size_t k03 = 0, k47 = band, v03 = 2 * band, v47 = 3 * band;
            std::vector<uint16_t> kv_pref(4 * band, 0x7FC0u);
            for (int pos = 0; pos < prefix_len; ++pos) {
                for (uint32_t kh = 0; kh < nkv; ++kh) {
                    for (uint32_t d = 0; d < dh; ++d) {
                        kv_pref[striped_kv_index(false, kh, static_cast<uint32_t>(pos), d, nkv, dh, k03, k47, v03, v47)] = f2bf(dist(rng));
                        kv_pref[striped_kv_index(true, kh, static_cast<uint32_t>(pos), d, nkv, dh, k03, k47, v03, v47)] = f2bf(dist(rng));
                    }
                }
            }
            // Poison neighbor segments with NaN to prove zero cross-segment reads.
            std::vector<uint16_t> q(static_cast<size_t>(batch_rows) * dq, 0x7FC0u);
            std::vector<uint16_t> k_seg(static_cast<size_t>(batch_rows) * dk, 0x7FC0u);
            std::vector<uint16_t> v_seg(static_cast<size_t>(batch_rows) * dk, 0x7FC0u);
            std::vector<uint16_t> out(static_cast<size_t>(batch_rows) * dq, 0xCAFEu);
            for (int t = 0; t < seg_len; ++t) {
                for (uint32_t c = 0; c < dq; ++c) q[static_cast<size_t>(seg_row0 + t) * dq + c] = f2bf(dist(rng));
                for (uint32_t c = 0; c < dk; ++c) {
                    k_seg[static_cast<size_t>(seg_row0 + t) * dk + c] = f2bf(dist(rng));
                    v_seg[static_cast<size_t>(seg_row0 + t) * dk + c] = f2bf(dist(rng));
                }
            }
            gqa_attention_striped_segmented_host(
                out.data(), q.data(), k_seg.data(), v_seg.data(),
                prefix_len > 0 ? kv_pref.data() : nullptr,
                seg_row0, seg_len, prefix_len, nh, nkv, dh, k03, k47, v03, v47);

            const double scale = 1.0 / std::sqrt(static_cast<double>(dh));
            double dot = 0.0, na = 0.0, nb = 0.0;
            bool finite_ok = true;
            for (int t = 0; t < seg_len; ++t) {
                const int count = prefix_len + t + 1;
                for (uint32_t hd = 0; hd < nh; ++hd) {
                    const uint32_t kh = hd / (nh / nkv);
                    std::vector<double> sc(static_cast<size_t>(count));
                    double mx = -1e300;
                    for (int j = 0; j < count; ++j) {
                        double s = 0.0;
                        for (uint32_t d = 0; d < dh; ++d) {
                            const uint16_t kv_v = (j < prefix_len)
                                ? kv_pref[striped_kv_index(false, kh, static_cast<uint32_t>(j), d, nkv, dh, k03, k47, v03, v47)]
                                : k_seg[static_cast<size_t>(seg_row0 + (j - prefix_len)) * dk + kh * dh + d];
                            s += static_cast<double>(bf2f(q[static_cast<size_t>(seg_row0 + t) * dq + hd * dh + d])) *
                                 static_cast<double>(bf2f(kv_v));
                        }
                        sc[static_cast<size_t>(j)] = s * scale;
                        mx = std::max(mx, sc[static_cast<size_t>(j)]);
                    }
                    double sum = 0.0;
                    for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                    for (uint32_t d = 0; d < dh; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j < count; ++j) {
                            const uint16_t vv = (j < prefix_len)
                                ? kv_pref[striped_kv_index(true, kh, static_cast<uint32_t>(j), d, nkv, dh, k03, k47, v03, v47)]
                                : v_seg[static_cast<size_t>(seg_row0 + (j - prefix_len)) * dk + kh * dh + d];
                            acc += (sc[static_cast<size_t>(j)] / sum) * static_cast<double>(bf2f(vv));
                        }
                        const uint16_t raw = out[static_cast<size_t>(seg_row0 + t) * dq + hd * dh + d];
                        if ((raw & 0x7F80u) == 0x7F80u) finite_ok = false;
                        const double got = static_cast<double>(bf2f(raw));
                        dot += got * acc; na += got * got; nb += acc * acc;
                    }
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(finite_ok && cos >= 0.9999,
                       "avx512 packed gqa_attention_striped_segmented_host pref=" + std::to_string(prefix_len) +
                       " dh=" + std::to_string(dh) + " cos=" + std::to_string(cos));
            // Verify sentinel rows outside [seg_row0, seg_row0 + seg_len) were untouched.
            bool canary_ok = true;
            for (int r = 0; r < batch_rows; ++r) {
                if (r >= seg_row0 && r < seg_row0 + seg_len) continue;
                for (uint32_t c = 0; c < dq; ++c) {
                    if (out[static_cast<size_t>(r) * dq + c] != 0xCAFEu) { canary_ok = false; break; }
                }
            }
            check_true(canary_ok, "avx512 packed striped segmented attention preserves neighbor canaries");
        }

        // 6. Grouped-Q split-K L=1 decode fast path for DH=256 (global + wrapped sliding-window ring, Gemma3/Gemma4)
        for (const auto& dcfg : std::vector<std::array<int, 3>>{
                 {300, 0, 256}, {600, 0, 256}, {200, 512, 256}, {700, 512, 256}}) {
            const int pos0 = dcfg[0], W = dcfg[1];
            const uint32_t dh = static_cast<uint32_t>(dcfg[2]);
            const uint32_t nh = 4, nkv = 1, dq = nh * dh, dk = nkv * dh;
            const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
            const int cap = (W > 0) ? W : (pos0 + 4);
            std::vector<uint16_t> kc(static_cast<size_t>(cap) * dk, 0x7FC0u);
            std::vector<uint16_t> vc(static_cast<size_t>(cap) * dk, 0x7FC0u);
            const int active = (W > 0) ? std::min(pos0 + 1, W) : (pos0 + 1);
            for (int j = 0; j < active; ++j) {
                for (uint32_t c = 0; c < dk; ++c) {
                    kc[static_cast<size_t>(j) * dk + c] = f2bf(dist(rng));
                    vc[static_cast<size_t>(j) * dk + c] = f2bf(dist(rng));
                }
            }
            std::vector<uint16_t> q(dq), out(dq, 0);
            for (auto& e : q) e = f2bf(dist(rng));
            gqa_attention_linear_host(out.data(), q.data(), kc.data(), vc.data(), 1, pos0, nh, nkv, dh, scale, W);

            const int j_lo = (W > 0) ? std::max(0, pos0 - W + 1) : 0;
            const int count = pos0 - j_lo + 1;
            double dot = 0.0, na = 0.0, nb = 0.0;
            bool finite_ok = true;
            for (uint32_t hd = 0; hd < nh; ++hd) {
                std::vector<double> sc(static_cast<size_t>(count));
                double mx = -1e300;
                for (int k_i = 0; k_i < count; ++k_i) {
                    const int slot = (W > 0) ? ((j_lo + k_i) % W) : (j_lo + k_i);
                    double s = 0.0;
                    for (uint32_t d = 0; d < dh; ++d) {
                        s += static_cast<double>(bf2f(q[hd * dh + d])) *
                             static_cast<double>(bf2f(kc[static_cast<size_t>(slot) * dk + d]));
                    }
                    sc[static_cast<size_t>(k_i)] = s * scale;
                    mx = std::max(mx, sc[static_cast<size_t>(k_i)]);
                }
                double sum = 0.0;
                for (double& s : sc) { s = std::exp(s - mx); sum += s; }
                for (uint32_t d = 0; d < dh; ++d) {
                    double acc = 0.0;
                    for (int k_i = 0; k_i < count; ++k_i) {
                        const int slot = (W > 0) ? ((j_lo + k_i) % W) : (j_lo + k_i);
                        acc += (sc[static_cast<size_t>(k_i)] / sum) *
                               static_cast<double>(bf2f(vc[static_cast<size_t>(slot) * dk + d]));
                    }
                    const uint16_t raw = out[hd * dh + d];
                    if ((raw & 0x7F80u) == 0x7F80u) finite_ok = false;
                    const double got = static_cast<double>(bf2f(raw));
                    dot += got * acc; na += got * got; nb += acc * acc;
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(finite_ok && cos >= 0.99999,
                       "avx512 grouped split-K L=1 decode DH=256 pos0=" + std::to_string(pos0) +
                       " W=" + std::to_string(W) + " cos=" + std::to_string(cos));
        }

        // 7. Multi-segment packed strided-QKV vision MHA (Qwen3.5-VL / Qwen3.6-MoE / Qwen4-MoE)
        //    covering DH=64 (4q), DH=72 (non-power-of-two Qwen-VL), DH=128 (2q), and H_pad > H_real zero-padding.
        for (const auto& vcfg : std::vector<std::array<int, 3>>{{4, 64, 16}, {4, 72, 16}, {3, 128, 32}}) {
            const int nh = vcfg[0], dh = vcfg[1], pad_extra = vcfg[2];
            const int H_real = nh * dh;
            const int H_pad = H_real + pad_extra;
            const int stride_qkv = 3 * H_pad;
            const std::vector<int> cu = {0, 19, 25, 44};
            const int total_seq = cu.back();
            std::vector<uint16_t> qkv(static_cast<size_t>(total_seq) * stride_qkv, 0x7FC0u);
            for (int s = 0; s < total_seq; ++s) {
                for (int c = 0; c < 3 * H_real; ++c) {
                    qkv[static_cast<size_t>(s) * stride_qkv + c] = f2bf(dist(rng));
                }
            }
            std::vector<uint16_t> out(static_cast<size_t>(total_seq) * H_pad, 0xCAFEu);
            gqa_bidirectional_qkv_strided_host(out.data(), qkv.data(), cu, nh, dh, H_real, H_pad);

            const double scale = 1.0 / std::sqrt(static_cast<double>(dh));
            double dot = 0.0, na = 0.0, nb = 0.0;
            bool finite_ok = true, pad_zero_ok = true;
            for (size_t seg = 0; seg + 1 < cu.size(); ++seg) {
                const int s0 = cu[seg], s1 = cu[seg + 1], len = s1 - s0;
                for (int h = 0; h < nh; ++h) {
                    for (int qi = 0; qi < len; ++qi) {
                        std::vector<double> sc(static_cast<size_t>(len));
                        double mx = -1e300;
                        for (int ki = 0; ki < len; ++ki) {
                            double dsum = 0.0;
                            for (int d = 0; d < dh; ++d) {
                                dsum += static_cast<double>(bf2f(qkv[static_cast<size_t>(s0 + qi) * stride_qkv + h * dh + d])) *
                                        static_cast<double>(bf2f(qkv[static_cast<size_t>(s0 + ki) * stride_qkv + H_real + h * dh + d]));
                            }
                            sc[static_cast<size_t>(ki)] = dsum * scale;
                            mx = std::max(mx, sc[static_cast<size_t>(ki)]);
                        }
                        double sum = 0.0;
                        for (double& v : sc) { v = std::exp(v - mx); sum += v; }
                        for (int d = 0; d < dh; ++d) {
                            double acc = 0.0;
                            for (int ki = 0; ki < len; ++ki) {
                                acc += (sc[static_cast<size_t>(ki)] / sum) *
                                       static_cast<double>(bf2f(qkv[static_cast<size_t>(s0 + ki) * stride_qkv + 2 * H_real + h * dh + d]));
                            }
                            const uint16_t raw = out[static_cast<size_t>(s0 + qi) * H_pad + h * dh + d];
                            if ((raw & 0x7F80u) == 0x7F80u) finite_ok = false;
                            const double got = static_cast<double>(bf2f(raw));
                            dot += got * acc; na += got * got; nb += acc * acc;
                        }
                    }
                }
            }
            for (int s = 0; s < total_seq; ++s) {
                for (int c = H_real; c < H_pad; ++c) {
                    if (out[static_cast<size_t>(s) * H_pad + c] != 0u) pad_zero_ok = false;
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(finite_ok && pad_zero_ok && cos >= 0.9999,
                       "avx512 packed gqa_bidirectional_qkv_strided_host dh=" + std::to_string(dh) +
                       " cos=" + std::to_string(cos));
        }

        // 8. Separate-pointer strided segmented bidirectional MHA (Qwen2-VL / SigLIP / Gemma4e)
        //    with non-uniform strides, custom scale = 1.0f, and zero_tail_cols = false preserving sentinel tail.
        {
            const int nh = 3, dh = 256;
            const size_t valid = static_cast<size_t>(nh * dh);
            const size_t ldq = valid + 16, ldk = valid + 32, ldv = valid + 48, ldo = valid + 24;
            const int starts[2] = {0, 18};
            const int lens[2] = {18, 17};
            const int total_seq = 35;
            std::vector<uint16_t> q(static_cast<size_t>(total_seq) * ldq, 0x7FC0u);
            std::vector<uint16_t> k(static_cast<size_t>(total_seq) * ldk, 0x7FC0u);
            std::vector<uint16_t> v(static_cast<size_t>(total_seq) * ldv, 0x7FC0u);
            for (int s = 0; s < total_seq; ++s) {
                for (size_t c = 0; c < valid; ++c) {
                    q[static_cast<size_t>(s) * ldq + c] = f2bf(dist(rng) * 0.25f);
                    k[static_cast<size_t>(s) * ldk + c] = f2bf(dist(rng) * 0.25f);
                    v[static_cast<size_t>(s) * ldv + c] = f2bf(dist(rng) * 0.25f);
                }
            }
            std::vector<uint16_t> out(static_cast<size_t>(total_seq) * ldo, 0xBEEFu);
            gqa_bidirectional_segmented_strided_host(
                out.data(), ldo, q.data(), ldq, k.data(), ldk, v.data(), ldv,
                starts, lens, 2, nh, dh, 1.0f, false);

            double dot = 0.0, na = 0.0, nb = 0.0;
            bool finite_ok = true, tail_preserved = true;
            for (int seg = 0; seg < 2; ++seg) {
                const int s0 = starts[seg], len = lens[seg];
                for (int h = 0; h < nh; ++h) {
                    for (int qi = 0; qi < len; ++qi) {
                        std::vector<double> sc(static_cast<size_t>(len));
                        double mx = -1e300;
                        for (int ki = 0; ki < len; ++ki) {
                            double dsum = 0.0;
                            for (int d = 0; d < dh; ++d) {
                                dsum += static_cast<double>(bf2f(q[static_cast<size_t>(s0 + qi) * ldq + h * dh + d])) *
                                        static_cast<double>(bf2f(k[static_cast<size_t>(s0 + ki) * ldk + h * dh + d]));
                            }
                            sc[static_cast<size_t>(ki)] = dsum;
                            mx = std::max(mx, sc[static_cast<size_t>(ki)]);
                        }
                        double sum = 0.0;
                        for (double& x : sc) { x = std::exp(x - mx); sum += x; }
                        for (int d = 0; d < dh; ++d) {
                            double acc = 0.0;
                            for (int ki = 0; ki < len; ++ki) {
                                acc += (sc[static_cast<size_t>(ki)] / sum) *
                                       static_cast<double>(bf2f(v[static_cast<size_t>(s0 + ki) * ldv + h * dh + d]));
                            }
                            const uint16_t raw = out[static_cast<size_t>(s0 + qi) * ldo + h * dh + d];
                            if ((raw & 0x7F80u) == 0x7F80u) finite_ok = false;
                            const double got = static_cast<double>(bf2f(raw));
                            dot += got * acc; na += got * got; nb += acc * acc;
                        }
                    }
                }
            }
            for (int s = 0; s < total_seq; ++s) {
                for (size_t c = valid; c < ldo; ++c) {
                    if (out[static_cast<size_t>(s) * ldo + c] != 0xBEEFu) tail_preserved = false;
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(finite_ok && tail_preserved && cos >= 0.9999,
                       "avx512 packed gqa_bidirectional_segmented_strided_host dh=256 cos=" + std::to_string(cos));
        }

        // 9. Packed 2-query DH=512 global causal prefill in gqa_attention_linear_host (Gemma4e global layers).
        {
            const uint32_t nh = 4, nkv = 2, dh = 512;
            const int pos0 = 3, n = 19, total = pos0 + n;
            const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
            std::vector<uint16_t> q(static_cast<size_t>(n) * nh * dh);
            std::vector<uint16_t> kc(static_cast<size_t>(total) * nkv * dh);
            std::vector<uint16_t> vc(static_cast<size_t>(total) * nkv * dh);
            for (auto& x : q) x = f2bf(dist(rng));
            for (auto& x : kc) x = f2bf(dist(rng));
            for (auto& x : vc) x = f2bf(dist(rng));
            std::vector<uint16_t> out(static_cast<size_t>(n) * nh * dh, 0xCAFEu);
            gqa_attention_linear_host(out.data(), q.data(), kc.data(), vc.data(), n, pos0, nh, nkv, dh, scale, 0);

            double dot = 0.0, na = 0.0, nb = 0.0;
            bool finite_ok = true;
            for (int t = 0; t < n; ++t) {
                const int cnt = pos0 + t + 1;
                for (uint32_t h = 0; h < nh; ++h) {
                    const uint32_t kh = h / (nh / nkv);
                    std::vector<double> sc(static_cast<size_t>(cnt));
                    double mx = -1e300;
                    for (int j = 0; j < cnt; ++j) {
                        double dsum = 0.0;
                        for (uint32_t d = 0; d < dh; ++d) {
                            dsum += static_cast<double>(bf2f(q[static_cast<size_t>(t) * nh * dh + h * dh + d])) *
                                    static_cast<double>(bf2f(kc[static_cast<size_t>(j) * nkv * dh + kh * dh + d]));
                        }
                        sc[static_cast<size_t>(j)] = dsum * scale;
                        mx = std::max(mx, sc[static_cast<size_t>(j)]);
                    }
                    double sum = 0.0;
                    for (double& x : sc) { x = std::exp(x - mx); sum += x; }
                    for (uint32_t d = 0; d < dh; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j < cnt; ++j) {
                            acc += (sc[static_cast<size_t>(j)] / sum) *
                                   static_cast<double>(bf2f(vc[static_cast<size_t>(j) * nkv * dh + kh * dh + d]));
                        }
                        const uint16_t raw = out[static_cast<size_t>(t) * nh * dh + h * dh + d];
                        if ((raw & 0x7F80u) == 0x7F80u) finite_ok = false;
                        const double got = static_cast<double>(bf2f(raw));
                        dot += got * acc; na += got * got; nb += acc * acc;
                    }
                }
            }
            const double cos = dot / (std::sqrt(na * nb) + 1e-30);
            check_true(finite_ok && cos >= 0.9999,
                       "avx512 packed gqa_attention_linear_host dh=512 cos=" + std::to_string(cos));
        }
    }

    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main() {
    return run_aie2_q4nx_avx512_tests();
}
