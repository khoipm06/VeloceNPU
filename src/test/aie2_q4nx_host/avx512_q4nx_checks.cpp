/// \file avx512_q4nx_checks.cpp
/// \brief AVX-512 Q4NX kernel equivalence checks for flm::q4nx (Q4_0 signed + Q4_1 unsigned + strided dequant).

#include "modules/aie2_q4nx_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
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

} // namespace

int run_aie2_q4nx_avx512_tests() {
    verify_case(256, 512, true, 2, 0, "lfm2_q4_0_v2");
    verify_case(512, 1024, true, 2, 16, "lfm2_q4_0_upgate_sliced");
    verify_case(256, 768, false, 2, 0, "llama_q4_1_v2");
    verify_case(512, 1024, false, 2, 16, "qwen3_q4_1_upgate_sliced");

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

    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
