/// \file test_aie2_asr_hooks.cpp
/// \brief Scalar tests + CPUID-guarded AVX-512 launcher for AIE2 ASR hooks (Parakeet-TDT & Cohere ASR).

#include "parakeet_tdt_npu_aie2.hpp"
#include "gemma_npu_aie2.hpp"
#include "qwen3_asr_npu_aie2.hpp"
#include "hunyuan_npu_aie2.hpp"
#include "qwen2vl_npu_aie2.hpp"
#include "qwen3vl_npu_aie2.hpp"
#include "qwen3_5vl_npu_aie2.hpp"
#include "minicpm_ocr_npu_aie2.hpp"
#include "minicpm_v_4_7_npu_aie2.hpp"
#include "minicpm_v_4_7_bf16_npu_aie2.hpp"
#include "minicpm_v_4_7_q80_npu_aie2.hpp"
#include "d1o_npu_aie2.hpp"
#include "d3_npu_aie2.hpp"
#include "gemma4_12b_npu_aie2.hpp"
#include "gemma4e_npu_aie2.hpp"
#include "gemma4e_dflash_aie2.hpp"
#include "qwen3_8mtp_npu_aie2.hpp"
#include "hy_mem_npu_aie2.hpp"
#include "inkling2_npu_aie2.hpp"
#include "minicpm5_moe_npu_aie2.hpp"
#include "minicpm_v_4_7_moe_npu_aie2.hpp"
#include "qwen3_6_moe_npu_aie2.hpp"
#include "qwen4_moe_npu_aie2.hpp"
#include "gpt_oss_npu_aie2.hpp"
#include "d1_npu_aie2.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

void check_true(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "FAIL [" << label << "]\n";
        ++g_failures;
    }
}

/// Scalar reference packer matching parakeet_tdt_cpu::pack_bf16 layout `[Np/16][K][16]`.
parakeet_tdt_cpu::packed_bf16 pack_bf16_scalar(const uint16_t* B, size_t ldb, int N, int K) {
    parakeet_tdt_cpu::packed_bf16 p;
    p.N = N;
    p.K = K;
    p.Np = parakeet_tdt_cpu::round_up(N, parakeet_tdt_cpu::PANEL);
    p.d.assign(static_cast<size_t>(p.Np) * K, 0);
    for (int n = 0; n < N; ++n) {
        const int strip = n / 16;
        const int lane = n % 16;
        for (int k = 0; k < K; ++k) {
            p.d[(static_cast<size_t>(strip) * K + k) * 16 + lane] = B[static_cast<size_t>(n) * ldb + k];
        }
    }
    return p;
}

void test_parakeet_tile_unpack_scalar() {
    // Non-multiple-of-16 N and non-aligned K with custom ldb and dst_stride padding.
    constexpr int N = 73;
    constexpr int K = 53;
    constexpr int ldb = 61;
    std::vector<uint16_t> raw(static_cast<size_t>(N) * ldb, 0xDEADu);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            raw[static_cast<size_t>(n) * ldb + k] = static_cast<uint16_t>((n * 257 + k * 13 + 7) & 0xFFFFu);
        }
    }
    const auto packed = pack_bf16_scalar(raw.data(), ldb, N, K);

    struct Slice {
        int n0, k0, nv, kv, stride;
    };
    const Slice slices[] = {
        {0, 0, N, K, K},
        {0, 0, 16, 16, 32},
        {13, 5, 23, 19, 24},   // straddles strip boundaries (13..15, 16..31, 32..35)
        {59, 31, 14, 22, 32},  // ends exactly at N=73 inside partial last strip
        {15, 0, 2, 1, 8},      // 2-row cross-strip boundary
    };

    for (const auto& s : slices) {
        constexpr uint16_t kSentinel = 0xBEEFu;
        std::vector<uint16_t> out(static_cast<size_t>(s.nv) * s.stride, kSentinel);
        parakeet_tdt_aie2_enc::unpack_packed_bf16_tile(packed, out.data(), s.stride, s.n0, s.k0, s.nv, s.kv);
        bool ok = true;
        for (int r = 0; r < s.nv && ok; ++r) {
            for (int c = 0; c < s.kv; ++c) {
                const uint16_t exp = raw[static_cast<size_t>(s.n0 + r) * ldb + (s.k0 + c)];
                if (out[static_cast<size_t>(r) * s.stride + c] != exp) {
                    ok = false;
                    break;
                }
            }
            for (int c = s.kv; c < s.stride; ++c) {
                if (out[static_cast<size_t>(r) * s.stride + c] != kSentinel) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "parakeet_tdt_aie2_enc::unpack_packed_bf16_tile exact roundtrip & stride preservation");
    }
}

void test_gemma_vision_tile_unpack_scalar() {
    // Pack a [N_pad][K_pad] matrix into Gemma3 SigLIP's [N_pad/64][K_pad/256][64][256] layout.
    constexpr int N_pad = 192;  // 3 N-blocks of 64
    constexpr int K_pad = 512;  // 2 K-blocks of 256
    std::vector<uint16_t> raw(static_cast<size_t>(N_pad) * K_pad);
    std::vector<uint16_t> blocked(static_cast<size_t>(N_pad) * K_pad, 0);
    for (int n = 0; n < N_pad; ++n) {
        const int nb = n / 64, dn = n % 64;
        for (int k = 0; k < K_pad; ++k) {
            const int kb = k / 256, dk = k % 256;
            const uint16_t v = static_cast<uint16_t>((n * 521 + k * 17 + 3) & 0xFFFFu);
            raw[static_cast<size_t>(n) * K_pad + k] = v;
            blocked[((static_cast<size_t>(nb) * (K_pad / 256) + kb) * 64 + dn) * 256 + dk] = v;
        }
    }

    struct Slice {
        int n0, k0, nv, kv, stride;
    };
    const Slice slices[] = {
        {0, 0, N_pad, K_pad, K_pad},
        {60, 250, 72, 20, 32},   // straddles both 64-row and 256-col block boundaries
        {127, 255, 65, 257, 260},
        {0, 0, 1, 1, 8},
    };
    for (const auto& s : slices) {
        constexpr uint16_t kSentinel = 0xCAFEu;
        std::vector<uint16_t> out(static_cast<size_t>(s.nv) * s.stride, kSentinel);
        flm::gemma_aie2::unpack_vision_blocked_bf16_tile(
            blocked.data(), K_pad, out.data(), s.stride, s.n0, s.k0, s.nv, s.kv);
        bool ok = true;
        for (int r = 0; r < s.nv && ok; ++r) {
            for (int c = 0; c < s.kv; ++c) {
                if (out[static_cast<size_t>(r) * s.stride + c] != raw[static_cast<size_t>(s.n0 + r) * K_pad + (s.k0 + c)]) {
                    ok = false;
                    break;
                }
            }
            for (int c = s.kv; c < s.stride; ++c) {
                if (out[static_cast<size_t>(r) * s.stride + c] != kSentinel) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::gemma_aie2::unpack_vision_blocked_bf16_tile exact roundtrip & stride preservation");
    }
}

void test_qwen3_asr_q8_0_dequant_scalar() {
    using namespace flm::qwen3_asr_aie2;
    constexpr int N = 64;   // 2 row blocks of 32
    constexpr int K = 512;  // 2 col blocks of 256
    constexpr int row_blocks = N / kQ8RowsPerBlock;
    constexpr int col_blocks = K / kQ8ColsPerBlock;

    std::vector<uint8_t> blocks(static_cast<size_t>(row_blocks) * col_blocks * kQ8BlockBytes, 0);
    std::vector<uint16_t> expected(static_cast<size_t>(N) * K, 0);

    for (int rb = 0; rb < row_blocks; ++rb) {
        for (int cb = 0; cb < col_blocks; ++cb) {
            uint8_t* blk = blocks.data() + (static_cast<size_t>(rb) * col_blocks + cb) * kQ8BlockBytes;
            auto* scales = reinterpret_cast<uint16_t*>(blk);
            auto* qs = reinterpret_cast<int8_t*>(blk + kQ8ScaleBytes);
            for (int g = 0; g < kQ8ColsPerBlock / kQ8Group; ++g) {
                for (int r = 0; r < kQ8RowsPerBlock; ++r) {
                    const float sc_raw = 0.0078125f * static_cast<float>(1 + ((rb * 31 + cb * 17 + g * 7 + r) % 29));
                    const uint16_t sc_bf = f32_to_bf16_rne(sc_raw);
                    scales[g * kQ8RowsPerBlock + r] = sc_bf;
                    const float sc = bf16_to_f32(sc_bf);
                    for (int cc = 0; cc < kQ8Group; ++cc) {
                        const int c = g * kQ8Group + cc;
                        const int qv = ((rb * 53 + cb * 23 + c * 11 + r * 5) % 256) - 128;  // covers [-128, 127]
                        qs[static_cast<size_t>(c) * kQ8RowsPerBlock + r] = static_cast<int8_t>(qv);
                        const int n_idx = rb * kQ8RowsPerBlock + r;
                        const int k_idx = cb * kQ8ColsPerBlock + c;
                        expected[static_cast<size_t>(n_idx) * K + k_idx] = f32_to_bf16_rne(sc * static_cast<float>(qv));
                    }
                }
            }
        }
    }

    struct Slice {
        int n0, k0, nv, kv, stride;
    };
    const Slice slices[] = {
        {0, 0, N, K, K},
        {29, 250, 9, 17, 24},    // straddles 32-row, 256-col, and 32-col group boundaries
        {31, 31, 33, 257, 264},  // straddles multiple row/col/group boundaries with stride padding
        {0, 0, 1, 1, 8},
    };
    for (const auto& s : slices) {
        constexpr uint16_t kSentinel = 0x5A5Au;
        std::vector<uint16_t> out(static_cast<size_t>(s.nv) * s.stride, kSentinel);
        dequant_q8_0_submatrix_bf16(out.data(), s.stride, blocks.data(), K, s.n0, s.k0, s.nv, s.kv);
        bool ok = true;
        for (int r = 0; r < s.nv && ok; ++r) {
            for (int c = 0; c < s.kv; ++c) {
                if (out[static_cast<size_t>(r) * s.stride + c] != expected[static_cast<size_t>(s.n0 + r) * K + (s.k0 + c)]) {
                    ok = false;
                    break;
                }
            }
            for (int c = s.kv; c < s.stride; ++c) {
                if (out[static_cast<size_t>(r) * s.stride + c] != kSentinel) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::qwen3_asr_aie2::dequant_q8_0_submatrix_bf16 exact roundtrip & stride preservation");
    }
}

void test_hunyuan_q4k_and_rope_qk_rms_scalar() {
    using namespace flm::hunyuan_aie2;
    constexpr int N = 64;   // 2 row blocks of 32
    constexpr int K = 512;  // 2 col blocks of 256
    constexpr int row_blocks = N / kQ4kRows;
    constexpr int col_blocks = K / kQ4kCols;

    std::vector<uint8_t> blocks(static_cast<size_t>(row_blocks) * col_blocks * kQ4kChunkBytes, 0);
    std::vector<uint16_t> expected(static_cast<size_t>(N) * K, 0);

    for (int rb = 0; rb < row_blocks; ++rb) {
        for (int cb = 0; cb < col_blocks; ++cb) {
            uint8_t* chunk = blocks.data() + (static_cast<size_t>(rb) * col_blocks + cb) * kQ4kChunkBytes;
            uint8_t* s8 = chunk;
            uint8_t* m8 = chunk + kQ4kScaleBytes;
            uint8_t* quants = m8 + kQ4kMinBytes;
            auto* S = reinterpret_cast<uint16_t*>(quants + kQ4kNibbleBytes);
            auto* M = S + kQ4kRows;
            for (int r = 0; r < kQ4kRows; ++r) {
                S[r] = f32_to_bf16_rne(0.015625f * static_cast<float>(1 + ((rb * 19 + cb * 7 + r) % 13)));
                M[r] = f32_to_bf16_rne(-0.0078125f * static_cast<float>(1 + ((rb * 11 + cb * 5 + r) % 9)));
            }
            for (int g = 0; g < kQ4kGroups; ++g) {
                for (int r = 0; r < kQ4kRows; ++r) {
                    s8[g * kQ4kRows + r] = static_cast<uint8_t>(1 + ((rb * 7 + cb * 3 + g * 5 + r) % 63));
                    m8[g * kQ4kRows + r] = static_cast<uint8_t>((rb * 5 + cb * 11 + g * 3 + r) % 31);
                }
            }
            for (int c = 0; c < kQ4kCols; ++c) {
                const int g = c / kQ4kGroup;
                uint8_t* col = quants + static_cast<size_t>(c) * (kQ4kRows / 2);
                for (int r = 0; r < kQ4kRows; r += 2) {
                    const uint8_t q0 = static_cast<uint8_t>((rb * 3 + cb * 7 + c * 5 + r) & 0x0Fu);
                    const uint8_t q1 = static_cast<uint8_t>((rb * 5 + cb * 11 + c * 3 + r + 1) & 0x0Fu);
                    col[r >> 1] = static_cast<uint8_t>(q0 | (q1 << 4));
                    const float sc0 = bf16_to_f32(S[r]) * static_cast<float>(s8[g * kQ4kRows + r]);
                    const float mv0 = bf16_to_f32(M[r]) * static_cast<float>(m8[g * kQ4kRows + r]);
                    const float sc1 = bf16_to_f32(S[r + 1]) * static_cast<float>(s8[g * kQ4kRows + r + 1]);
                    const float mv1 = bf16_to_f32(M[r + 1]) * static_cast<float>(m8[g * kQ4kRows + r + 1]);
                    const int k_idx = cb * kQ4kCols + c;
                    expected[static_cast<size_t>(rb * kQ4kRows + r) * K + k_idx] =
                        f32_to_bf16_rne(sc0 * static_cast<float>(q0) + mv0);
                    expected[static_cast<size_t>(rb * kQ4kRows + r + 1) * K + k_idx] =
                        f32_to_bf16_rne(sc1 * static_cast<float>(q1) + mv1);
                }
            }
        }
    }

    struct Slice {
        int n0, k0, nv, kv, stride;
    };
    const Slice slices[] = {
        {0, 0, N, K, K},
        {29, 250, 9, 17, 24},
        {31, 31, 33, 257, 264},
        {1, 0, 1, 1, 8},
    };
    for (const auto& s : slices) {
        constexpr uint16_t kSentinel = 0xA5A5u;
        std::vector<uint16_t> out(static_cast<size_t>(s.nv) * s.stride, kSentinel);
        dequant_q4k_submatrix_bf16(out.data(), s.stride, blocks.data(), K, s.n0, s.k0, s.nv, s.kv);
        bool ok = true;
        for (int r = 0; r < s.nv && ok; ++r) {
            for (int c = 0; c < s.kv; ++c) {
                if (out[static_cast<size_t>(r) * s.stride + c] != expected[static_cast<size_t>(s.n0 + r) * K + (s.k0 + c)]) {
                    ok = false;
                    break;
                }
            }
            for (int c = s.kv; c < s.stride; ++c) {
                if (out[static_cast<size_t>(r) * s.stride + c] != kSentinel) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::hunyuan_aie2::dequant_q4k_submatrix_bf16 exact roundtrip & stride preservation");
    }

    // Verify RoPE-before-RMSNorm vs RMSNorm-before-RoPE produces exact expected HunYuanAttention output
    // when norm_w is non-uniform (non-commuting with rotation).
    constexpr int DH = 8;
    std::vector<uint16_t> head(DH), norm_w(DH);
    std::vector<float> inv_freq(DH / 2);
    for (int i = 0; i < DH; ++i) {
        head[i] = f32_to_bf16_rne(0.25f * static_cast<float>(i + 1) * ((i & 1) ? -1.0f : 1.0f));
        norm_w[i] = f32_to_bf16_rne(0.5f + 0.35f * static_cast<float>(i));
    }
    for (int i = 0; i < DH / 2; ++i) {
        inv_freq[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(DH));
    }
    std::vector<uint16_t> got = head;
    rope_then_qk_rms_head_scalar(got.data(), norm_w.data(), DH, /*pos=*/7, inv_freq.data(), 1e-5f);

    // Reference: explicit RoPE first, then HunYuanRMSNorm.
    std::vector<uint16_t> ref = head;
    for (int i = 0; i < DH / 2; ++i) {
        const float ang = inv_freq[i] * 7.0f;
        const float lv = bf16_to_f32(ref[i]), rv = bf16_to_f32(ref[i + DH / 2]);
        ref[i] = f32_to_bf16_rne(lv * std::cos(ang) - rv * std::sin(ang));
        ref[i + DH / 2] = f32_to_bf16_rne(lv * std::sin(ang) + rv * std::cos(ang));
    }
    hunyuan_rms_norm_scalar(ref.data(), ref.data(), norm_w.data(), DH, 1e-5f);
    check_true(got == ref, "flm::hunyuan_aie2::rope_then_qk_rms_head_scalar exact order");
}

void test_qwen2vl_window_rope_and_mrope_scalar() {
    using namespace flm::qwen2vl_aie2;
    // Two images: 10x6 (5x3 merged blocks: non-multiple of 4-block window) + 8x8 (4x4 = 1 full 64-tok window).
    const std::vector<std::pair<int, int>> hw = {{10, 6}, {8, 8}};
    std::vector<int> win_idx, cu_win, cu_full;
    std::vector<float> cos_e, sin_e;
    build_vision_window_and_rope(hw, /*merge=*/2, /*patch=*/14, /*win_px=*/112, /*hd=*/80,
                                 win_idx, cu_win, cu_full, cos_e, sin_e);

    const int total = 10 * 6 + 8 * 8;
    check_true(static_cast<int>(win_idx.size()) == total, "qwen2vl window_index total length");
    check_true(cu_full.size() == 3 && cu_full[0] == 0 && cu_full[1] == 60 && cu_full[2] == total,
               "qwen2vl cu_full_seqlens exact image boundaries");
    // Image 1: 5x3 blocks -> windows of (4x3=12)*4=48 and (1x3=3)*4=12. Image 2: (4x4=16)*4=64.
    const std::vector<int> exp_cu_win = {0, 48, 60, 124};
    check_true(cu_win == exp_cu_win, "qwen2vl cu_window_seqlens exact non-aligned window boundaries");

    // Verify window_index is a valid bijection over [0, total).
    std::vector<int> seen(static_cast<size_t>(total), 0);
    for (int idx : win_idx) {
        if (idx >= 0 && idx < total) seen[static_cast<size_t>(idx)] += 1;
    }
    bool perm_ok = true;
    for (int c : seen) {
        if (c != 1) { perm_ok = false; break; }
    }
    check_true(perm_ok, "qwen2vl window_index is a bijection");

    // Verify 3-axis M-RoPE section split [16, 24, 24] for DH=128.
    std::vector<float> inv_freq(64), c_out(64), s_out(64);
    for (int j = 0; j < 64; ++j) inv_freq[static_cast<size_t>(j)] = 0.01f * static_cast<float>(j + 1);
    fill_mrope_cos_sin(c_out.data(), s_out.data(), /*t=*/2, /*h=*/5, /*w=*/9, 64, inv_freq.data());
    bool mrope_ok = true;
    for (int j = 0; j < 64; ++j) {
        const int axis = (j < 16) ? 2 : (j < 40 ? 5 : 9);
        const float ec = std::cos(inv_freq[static_cast<size_t>(j)] * static_cast<float>(axis));
        const float es = std::sin(inv_freq[static_cast<size_t>(j)] * static_cast<float>(axis));
        if (std::fabs(c_out[static_cast<size_t>(j)] - ec) > 1e-6f ||
            std::fabs(s_out[static_cast<size_t>(j)] - es) > 1e-6f) {
            mrope_ok = false;
            break;
        }
    }
    check_true(mrope_ok, "flm::qwen2vl_aie2::fill_mrope_cos_sin [16, 24, 24] split");
}

void test_qwen3vl_tile_mrope_and_deepstack_scalar() {
    using namespace flm::qwen3vl_aie2;
    constexpr int N = 128;
    constexpr int K = 1024;
    std::vector<uint16_t> blocked(static_cast<size_t>(N) * K, 0);
    auto expected_val = [](int n, int k) -> uint16_t {
        return static_cast<uint16_t>(((n * 197 + k * 23 + 11) & 0x7fffU) | 0x3800U);
    };
    const int k_blocks = K / kVisBlockK;
    for (int n = 0; n < N; ++n) {
        const int nb = n / kVisBlockN;
        const int r = n % kVisBlockN;
        for (int k = 0; k < K; ++k) {
            const int kb = k / kVisBlockK;
            const int c = k % kVisBlockK;
            blocked[(static_cast<size_t>(nb) * k_blocks + kb) * (kVisBlockN * kVisBlockK) +
                    static_cast<size_t>(r) * kVisBlockK + c] = expected_val(n, k);
        }
    }
    constexpr int n0 = 40, k0 = 480, nv = 48, kv = 70, stride = 96;
    std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xBEEFU);
    unpack_vision_blocked_bf16_tile(blocked.data(), K, dst.data(), stride, n0, k0, nv, kv);
    bool tile_ok = true;
    for (int r = 0; r < nv && tile_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != expected_val(n0 + r, k0 + c)) {
                tile_ok = false;
                break;
            }
        }
        for (int c = kv; c < stride; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != 0xBEEFU) {
                tile_ok = false;
                break;
            }
        }
    }
    check_true(tile_ok, "flm::qwen3vl_aie2::unpack_vision_blocked_bf16_tile strided cross-block parity");

    // Verify interleaved 3-axis M-RoPE (first 60 bins interleaved t,h,w; bins 60..63 use t).
    std::vector<float> inv_freq(64), c_out(64), s_out(64);
    for (int j = 0; j < 64; ++j) inv_freq[static_cast<size_t>(j)] = 0.01f * static_cast<float>(j + 1);
    fill_interleaved_mrope_cos_sin(c_out.data(), s_out.data(), /*t=*/3, /*h=*/7, /*w=*/11, 64, inv_freq.data());
    bool mrope_ok = true;
    for (int j = 0; j < 64; ++j) {
        int axis = 3;
        if (j < 60) {
            const int mod = j % 3;
            axis = (mod == 0) ? 3 : (mod == 1 ? 7 : 11);
        }
        const float ec = std::cos(inv_freq[static_cast<size_t>(j)] * static_cast<float>(axis));
        const float es = std::sin(inv_freq[static_cast<size_t>(j)] * static_cast<float>(axis));
        if (std::fabs(c_out[static_cast<size_t>(j)] - ec) > 1e-6f ||
            std::fabs(s_out[static_cast<size_t>(j)] - es) > 1e-6f) {
            mrope_ok = false;
            break;
        }
    }
    check_true(mrope_ok, "flm::qwen3vl_aie2::fill_interleaved_mrope_cos_sin parity");

    // Verify deepstack residual injection applies only to vision_mask rows and bounds-checks cleanly.
    auto f2bf = [](float f) -> uint16_t {
        uint32_t u = std::bit_cast<uint32_t>(f);
        u += 0x7fffU + ((u >> 16) & 1U);
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf2f = [](uint16_t b) -> float {
        return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    };
    constexpr int D = 4;
    std::vector<bool> mask = {false, true, false, true};
    std::vector<uint16_t> x(4 * D, f2bf(1.5f));
    std::vector<uint16_t> ds = {
        f2bf(2.0f), f2bf(-0.5f), f2bf(0.25f), f2bf(4.0f),
        f2bf(-1.5f), f2bf(3.0f), f2bf(0.5f), f2bf(1.0f),
    };
    const size_t consumed = apply_deepstack_residual_bf16(x.data(), mask, ds.data(), ds.size(), D);
    check_true(consumed == 2, "qwen3vl deepstack consumed count == 2");
    check_true(std::fabs(bf2f(x[0 * D + 0]) - 1.5f) < 1e-5f, "qwen3vl deepstack leaves non-vision row 0 untouched");
    check_true(std::fabs(bf2f(x[1 * D + 0]) - 3.5f) < 1e-5f &&
               std::fabs(bf2f(x[1 * D + 1]) - 1.0f) < 1e-5f, "qwen3vl deepstack adds vision row 1");
    check_true(std::fabs(bf2f(x[2 * D + 2]) - 1.5f) < 1e-5f, "qwen3vl deepstack leaves non-vision row 2 untouched");
    check_true(std::fabs(bf2f(x[3 * D + 0]) - 0.0f) < 1e-5f &&
               std::fabs(bf2f(x[3 * D + 1]) - 4.5f) < 1e-5f, "qwen3vl deepstack adds vision row 3");
    bool threw_oob = false;
    try {
        (void)apply_deepstack_residual_bf16(x.data(), mask, ds.data(), /*too small*/ static_cast<size_t>(D), D);
    } catch (const std::runtime_error&) {
        threw_oob = true;
    }
    check_true(threw_oob, "qwen3vl deepstack throws on out-of-bounds feature buffer");
}

void test_minicpm_ocr_dequant_and_vision_copy_scalar() {
    using namespace flm::minicpm_ocr_aie2;
    auto f2bf = [](float f) -> uint16_t {
        uint32_t u = std::bit_cast<uint32_t>(f);
        u += 0x7fffU + ((u >> 16) & 1U);
        return static_cast<uint16_t>(u >> 16);
    };
    auto bf2f = [](uint16_t b) -> float {
        return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    };

    // 1. Q4_K BODY_LAYOUT (vblocks=2, streams=1): 64x512 across 2 row-blocks and 2 col-blocks.
    constexpr int N = 64, K = 512, bpr = K / kQbCols;
    std::vector<uint8_t> w_q4k(static_cast<size_t>(N / kQbRows) * bpr * kQ4kChunkBytes, 0);
    std::vector<float> ref_q4k(static_cast<size_t>(N) * K, 0.0f);
    for (int rb = 0; rb < N / kQbRows; ++rb) {
        for (int cb = 0; cb < bpr; ++cb) {
            uint8_t* blk = w_q4k.data() + block_offset(rb, cb, bpr, kQ4kChunkBytes, /*vblocks=*/2, /*streams=*/1);
            uint8_t* s8 = blk;
            uint8_t* m8 = blk + kQbGroups * kQbRows;
            uint8_t* qs = blk + 2 * kQbGroups * kQbRows;
            uint16_t* S = reinterpret_cast<uint16_t*>(qs + kQbCols * (kQbRows / 2));
            uint16_t* negM = S + kQbRows;
            for (int r = 0; r < kQbRows; ++r) {
                S[r] = f2bf(0.0625f * static_cast<float>((rb * 3 + r % 5) + 1));
                negM[r] = f2bf(-0.03125f * static_cast<float>((cb + r % 4) + 1));
                for (int g = 0; g < kQbGroups; ++g) {
                    s8[g * kQbRows + r] = static_cast<uint8_t>((g + r + cb) % 7 + 1);
                    m8[g * kQbRows + r] = static_cast<uint8_t>((g * 2 + r + rb) % 5);
                }
            }
            for (int c = 0; c < kQbCols; ++c) {
                const int g = c >> 5;
                for (int r = 0; r < kQbRows; r += 2) {
                    const uint8_t q0 = static_cast<uint8_t>((c + r + rb) & 0x0F);
                    const uint8_t q1 = static_cast<uint8_t>((c + r + 1 + cb) & 0x0F);
                    qs[static_cast<size_t>(c) * (kQbRows / 2) + (r >> 1)] = static_cast<uint8_t>(q0 | (q1 << 4));
                    ref_q4k[static_cast<size_t>(rb * kQbRows + r) * K + cb * kQbCols + c] =
                        bf2f(S[r]) * static_cast<float>(s8[g * kQbRows + r]) * static_cast<float>(q0) +
                        bf2f(negM[r]) * static_cast<float>(m8[g * kQbRows + r]);
                    ref_q4k[static_cast<size_t>(rb * kQbRows + r + 1) * K + cb * kQbCols + c] =
                        bf2f(S[r + 1]) * static_cast<float>(s8[g * kQbRows + r + 1]) * static_cast<float>(q1) +
                        bf2f(negM[r + 1]) * static_cast<float>(m8[g * kQbRows + r + 1]);
                }
            }
        }
    }
    constexpr int n0 = 18, k0 = 240, nv = 28, kv = 40, stride = 64;
    std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xCAFEU);
    dequant_layout_submatrix_bf16(w_q4k.data(), K, /*is_q80=*/false, 2, 1, dst.data(), stride, n0, k0, nv, kv);
    bool q4k_ok = true;
    for (int r = 0; r < nv && q4k_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != f2bf(ref_q4k[static_cast<size_t>(n0 + r) * K + (k0 + c)])) {
                q4k_ok = false;
                break;
            }
        }
        for (int c = kv; c < stride; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != 0xCAFEU) {
                q4k_ok = false;
                break;
            }
        }
    }
    check_true(q4k_ok, "flm::minicpm_ocr_aie2::dequant_layout_submatrix_bf16 Q4_K BODY_LAYOUT parity");

    // 2. Q8_0 LM_HEAD_LAYOUT (vblocks=4, streams=2): 128x512 across both interleaved streams.
    constexpr int N8 = 128;
    std::vector<uint8_t> w_q80(static_cast<size_t>(N8 / kQbRows) * bpr * kQ80ChunkBytes, 0);
    std::vector<float> ref_q80(static_cast<size_t>(N8) * K, 0.0f);
    for (int rb = 0; rb < N8 / kQbRows; ++rb) {
        for (int cb = 0; cb < bpr; ++cb) {
            uint8_t* blk = w_q80.data() + block_offset(rb, cb, bpr, kQ80ChunkBytes, /*vblocks=*/4, /*streams=*/2);
            uint16_t* sc = reinterpret_cast<uint16_t*>(blk);
            int8_t* qs = reinterpret_cast<int8_t*>(blk + kQbGroups * kQbRows * sizeof(uint16_t));
            for (int g = 0; g < kQbGroups; ++g) {
                for (int r = 0; r < kQbRows; ++r) {
                    sc[g * kQbRows + r] = f2bf(0.03125f * static_cast<float>((rb + cb + g + r) % 7 + 1));
                }
            }
            for (int c = 0; c < kQbCols; ++c) {
                const int g = c >> 5;
                for (int r = 0; r < kQbRows; ++r) {
                    const int8_t q = static_cast<int8_t>(((c * 3 + r * 5 + rb) % 121) - 60);
                    qs[static_cast<size_t>(c) * kQbRows + r] = q;
                    ref_q80[static_cast<size_t>(rb * kQbRows + r) * K + cb * kQbCols + c] =
                        bf2f(sc[g * kQbRows + r]) * static_cast<float>(q);
                }
            }
        }
    }
    std::fill(dst.begin(), dst.end(), 0xBEEFU);
    dequant_layout_submatrix_bf16(w_q80.data(), K, /*is_q80=*/true, 4, 2, dst.data(), stride, /*n0=*/50, k0, nv, kv);
    bool q80_ok = true;
    for (int r = 0; r < nv && q80_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != f2bf(ref_q80[static_cast<size_t>(50 + r) * K + (k0 + c)])) {
                q80_ok = false;
                break;
            }
        }
    }
    check_true(q80_ok, "flm::minicpm_ocr_aie2::dequant_layout_submatrix_bf16 Q8_0 LM_HEAD_LAYOUT parity");

    // 3. Row-major vision BF16 submatrix copy (including non-multiple K=588).
    constexpr int VN = 24, VK = 588;
    std::vector<uint16_t> vw(static_cast<size_t>(VN) * VK);
    for (int r = 0; r < VN; ++r) {
        for (int c = 0; c < VK; ++c) {
            vw[static_cast<size_t>(r) * VK + c] = static_cast<uint16_t>(((r * 97 + c * 13) & 0x7fffU) | 0x3800U);
        }
    }
    std::vector<uint16_t> vdst(10 * 32, 0xAAAAU);
    copy_vision_row_major_bf16_tile(vw.data(), VK, vdst.data(), 32, /*n0=*/7, /*k0=*/564, /*nv=*/10, /*kv=*/24);
    bool vis_ok = true;
    for (int r = 0; r < 10 && vis_ok; ++r) {
        for (int c = 0; c < 24; ++c) {
            if (vdst[static_cast<size_t>(r) * 32 + c] != vw[static_cast<size_t>(7 + r) * VK + (564 + c)]) {
                vis_ok = false;
                break;
            }
        }
        for (int c = 24; c < 32; ++c) {
            if (vdst[static_cast<size_t>(r) * 32 + c] != 0xAAAAU) {
                vis_ok = false;
                break;
            }
        }
    }
    check_true(vis_ok, "flm::minicpm_ocr_aie2::copy_vision_row_major_bf16_tile parity");
}

void test_minicpm_v_dequant_and_vision_copy_scalar() {
    using namespace flm::minicpm_v_aie2;
    auto bf_to_f = [](uint16_t b) -> float {
        return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    };
    auto f_to_bf = [](float f) -> uint16_t {
        uint32_t u = std::bit_cast<uint32_t>(f);
        u += 0x7fffU + ((u >> 16) & 1U);
        return static_cast<uint16_t>(u >> 16);
    };

    // Q4_K BODY_LAYOUT (vblocks=2, streams=1)
    constexpr int K = 512;
    constexpr int N = 64;
    constexpr int blocks_per_row = K / kQbCols;
    std::vector<uint8_t> w_q4k(static_cast<size_t>((N / kQbRows) * blocks_per_row) * kQ4kChunkBytes, 0);
    std::vector<float> ref_q4k(static_cast<size_t>(N) * K, 0.0f);
    for (int rb = 0; rb < N / kQbRows; ++rb) {
        for (int cb = 0; cb < blocks_per_row; ++cb) {
            uint8_t* blk = w_q4k.data() + block_offset(rb, cb, blocks_per_row, kQ4kChunkBytes, /*vblocks=*/2, /*streams=*/1);
            uint8_t* s8 = blk;
            uint8_t* m8 = blk + kQbGroups * kQbRows;
            uint8_t* qs = blk + 2 * kQbGroups * kQbRows;
            uint16_t* S = reinterpret_cast<uint16_t*>(qs + kQbCols * (kQbRows / 2));
            uint16_t* negM = S + kQbRows;
            for (int r = 0; r < kQbRows; ++r) {
                S[r] = f_to_bf(0.025f * static_cast<float>((r % 5) + 1));
                negM[r] = f_to_bf(-0.04f * static_cast<float>((r % 3) + 1));
                for (int g = 0; g < kQbGroups; ++g) {
                    s8[g * kQbRows + r] = static_cast<uint8_t>((rb * 7 + cb * 3 + g + r) % 7 + 1);
                    m8[g * kQbRows + r] = static_cast<uint8_t>((rb * 5 + cb * 2 + g + r) % 5 + 1);
                }
            }
            for (int c = 0; c < kQbCols; ++c) {
                for (int r = 0; r < kQbRows; ++r) {
                    const uint8_t q = static_cast<uint8_t>((rb * 13 + cb * 11 + r * 3 + c * 5) & 0x0FU);
                    uint8_t& byte = qs[static_cast<size_t>(c) * (kQbRows / 2) + (r >> 1)];
                    if ((r & 1) == 0) byte = static_cast<uint8_t>((byte & 0xF0U) | q);
                    else byte = static_cast<uint8_t>((byte & 0x0FU) | (q << 4));
                    const int g = c >> 5;
                    const float val = static_cast<float>(q) * (bf_to_f(S[r]) * static_cast<float>(s8[g * kQbRows + r]))
                                    + (bf_to_f(negM[r]) * static_cast<float>(m8[g * kQbRows + r]));
                    ref_q4k[static_cast<size_t>(rb * kQbRows + r) * K + (cb * kQbCols + c)] = bf_to_f(f_to_bf(val));
                }
            }
        }
    }
    constexpr int n0 = 15, k0 = 240, nv = 25, kv = 40, stride = 64;
    std::vector<uint16_t> dst_q4k(static_cast<size_t>(nv) * stride, 0);
    dequant_layout_submatrix_bf16(w_q4k.data(), K, /*is_q80=*/false, 2, 1, dst_q4k.data(), stride, n0, k0, nv, kv);
    bool q4k_ok = true;
    for (int r = 0; r < nv && q4k_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (bf_to_f(dst_q4k[static_cast<size_t>(r) * stride + c]) != ref_q4k[static_cast<size_t>(n0 + r) * K + (k0 + c)]) {
                q4k_ok = false;
                break;
            }
        }
    }
    check_true(q4k_ok, "flm::minicpm_v_aie2::dequant_layout_submatrix_bf16 Q4_K parity");

    // Q8_0 LM_HEAD_LAYOUT (vblocks=4, streams=2)
    constexpr int N8 = 128;
    std::vector<uint8_t> w_q80(static_cast<size_t>((N8 / kQbRows) * blocks_per_row) * kQ80ChunkBytes, 0);
    std::vector<float> ref_q80(static_cast<size_t>(N8) * K, 0.0f);
    for (int rb = 0; rb < N8 / kQbRows; ++rb) {
        for (int cb = 0; cb < blocks_per_row; ++cb) {
            uint8_t* blk = w_q80.data() + block_offset(rb, cb, blocks_per_row, kQ80ChunkBytes, /*vblocks=*/4, /*streams=*/2);
            uint16_t* sc_ptr = reinterpret_cast<uint16_t*>(blk);
            int8_t* qs = reinterpret_cast<int8_t*>(blk + kQbGroups * kQbRows * sizeof(uint16_t));
            for (int r = 0; r < kQbRows; ++r) {
                for (int g = 0; g < kQbGroups; ++g) {
                    sc_ptr[g * kQbRows + r] = f_to_bf(0.01f * static_cast<float>(((rb + cb + g + r) % 7) + 1));
                }
            }
            for (int c = 0; c < kQbCols; ++c) {
                for (int r = 0; r < kQbRows; ++r) {
                    const int8_t q = static_cast<int8_t>(((rb * 19 + cb * 7 + r * 5 + c) % 127) - 63);
                    qs[static_cast<size_t>(c) * kQbRows + r] = q;
                    const int g = c >> 5;
                    const float val = static_cast<float>(q) * bf_to_f(sc_ptr[g * kQbRows + r]);
                    ref_q80[static_cast<size_t>(rb * kQbRows + r) * K + (cb * kQbCols + c)] = bf_to_f(f_to_bf(val));
                }
            }
        }
    }
    constexpr int n0_8 = 58, k0_8 = 248, nv_8 = 20, kv_8 = 24;
    std::vector<uint16_t> dst_q80(static_cast<size_t>(nv_8) * stride, 0);
    dequant_layout_submatrix_bf16(w_q80.data(), K, /*is_q80=*/true, 4, 2, dst_q80.data(), stride, n0_8, k0_8, nv_8, kv_8);
    bool q80_ok = true;
    for (int r = 0; r < nv_8 && q80_ok; ++r) {
        for (int c = 0; c < kv_8; ++c) {
            if (bf_to_f(dst_q80[static_cast<size_t>(r) * stride + c]) != ref_q80[static_cast<size_t>(n0_8 + r) * K + (k0_8 + c)]) {
                q80_ok = false;
                break;
            }
        }
    }
    check_true(q80_ok, "flm::minicpm_v_aie2::dequant_layout_submatrix_bf16 Q8_0 parity");

    // Vision row-major BF16 tile copy (arbitrary K=588)
    constexpr int VN = 20, VK = 588;
    std::vector<uint16_t> vw(static_cast<size_t>(VN) * VK);
    for (int r = 0; r < VN; ++r) {
        for (int c = 0; c < VK; ++c) {
            vw[static_cast<size_t>(r) * VK + c] = static_cast<uint16_t>(((r * 83 + c * 17) & 0x7fffU) | 0x3800U);
        }
    }
    std::vector<uint16_t> vdst(10 * 32, 0x5555U);
    copy_vision_row_major_bf16_tile(vw.data(), VK, vdst.data(), 32, /*n0=*/5, /*k0=*/564, /*nv=*/10, /*kv=*/24);
    bool vis_ok = true;
    for (int r = 0; r < 10 && vis_ok; ++r) {
        for (int c = 0; c < 24; ++c) {
            if (vdst[static_cast<size_t>(r) * 32 + c] != vw[static_cast<size_t>(5 + r) * VK + (564 + c)]) {
                vis_ok = false;
                break;
            }
        }
        for (int c = 24; c < 32; ++c) {
            if (vdst[static_cast<size_t>(r) * 32 + c] != 0x5555U) {
                vis_ok = false;
                break;
            }
        }
    }
    check_true(vis_ok, "flm::minicpm_v_aie2::copy_vision_row_major_bf16_tile parity");
}

void test_minicpm_v_bf16_unpack_scalar() {
    using namespace flm::minicpm_v_bf16_aie2;

    // Interleaved 32x64 column-major BF16 (BODY_LAYOUT: vblocks=2)
    constexpr int K = 256;
    constexpr int N = 128;
    constexpr int vblocks = 2;
    constexpr int col_blocks = K / kBf16BlockCols;
    std::vector<uint16_t> packed(static_cast<size_t>(N) * K, 0);
    std::vector<uint16_t> ref(static_cast<size_t>(N) * K, 0);
    for (int rb = 0; rb < N / kBf16BlockRows; ++rb) {
        const size_t band_base =
            (static_cast<size_t>(rb / vblocks) * col_blocks * vblocks + (rb % vblocks)) * kBf16BlockElems;
        for (int cb = 0; cb < col_blocks; ++cb) {
            uint16_t* blk = packed.data() + band_base + static_cast<size_t>(cb) * vblocks * kBf16BlockElems;
            for (int c = 0; c < kBf16BlockCols; ++c) {
                for (int r = 0; r < kBf16BlockRows; ++r) {
                    const uint16_t v = static_cast<uint16_t>((((rb * 37 + cb * 19 + r * 7 + c * 3) & 0x3fffU) | 0x3800U));
                    blk[static_cast<size_t>(c) * kBf16BlockRows + r] = v;
                    ref[static_cast<size_t>(rb * kBf16BlockRows + r) * K + (cb * kBf16BlockCols + c)] = v;
                }
            }
        }
    }
    constexpr int n0 = 25, k0 = 55, nv = 45, kv = 80, stride = 96;
    std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xCAFEU);
    unpack_bf16_layout_submatrix(
        reinterpret_cast<const uint8_t*>(packed.data()), K, vblocks, dst.data(), stride, n0, k0, nv, kv);
    bool body_ok = true;
    for (int r = 0; r < nv && body_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != ref[static_cast<size_t>(n0 + r) * K + (k0 + c)]) {
                body_ok = false;
                break;
            }
        }
        for (int c = kv; c < stride; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != 0xCAFEU) {
                body_ok = false;
                break;
            }
        }
    }
    check_true(body_ok, "flm::minicpm_v_bf16_aie2::unpack_bf16_layout_submatrix vblocks=2 parity");

    // Plain row-major BF16 (LM_HEAD_LAYOUT: vblocks=1)
    std::vector<uint16_t> dst_rm(static_cast<size_t>(nv) * stride, 0xBEEFU);
    unpack_bf16_layout_submatrix(
        reinterpret_cast<const uint8_t*>(ref.data()), K, /*vblocks=*/1, dst_rm.data(), stride, n0, k0, nv, kv);
    bool rm_ok = true;
    for (int r = 0; r < nv && rm_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (dst_rm[static_cast<size_t>(r) * stride + c] != ref[static_cast<size_t>(n0 + r) * K + (k0 + c)]) {
                rm_ok = false;
                break;
            }
        }
    }
    check_true(rm_ok, "flm::minicpm_v_bf16_aie2::unpack_bf16_layout_submatrix vblocks=1 row-major parity");
}

void test_minicpm_v_q80_dequant_scalar() {
    using namespace flm::minicpm_v_q80_aie2;
    auto bf_to_f = [](uint16_t b) -> float {
        return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    };
    auto f_to_bf = [](float f) -> uint16_t {
        uint32_t u = std::bit_cast<uint32_t>(f);
        u += 0x7fffU + ((u >> 16) & 1U);
        return static_cast<uint16_t>(u >> 16);
    };

    constexpr int K = 512;
    constexpr int N = 64;
    constexpr int blocks_per_row = K / kQbCols;
    for (int vblocks : {2, 1}) {
        std::vector<uint8_t> w(static_cast<size_t>((N / kQbRows) * blocks_per_row) * kQ80ChunkBytes, 0);
        std::vector<float> ref(static_cast<size_t>(N) * K, 0.0f);
        for (int rb = 0; rb < N / kQbRows; ++rb) {
            for (int cb = 0; cb < blocks_per_row; ++cb) {
                uint8_t* blk = w.data() + block_offset(rb, cb, blocks_per_row, kQ80ChunkBytes, vblocks, /*streams=*/1);
                uint16_t* sc_ptr = reinterpret_cast<uint16_t*>(blk);
                int8_t* qs = reinterpret_cast<int8_t*>(blk + kQbGroups * kQbRows * sizeof(uint16_t));
                for (int r = 0; r < kQbRows; ++r) {
                    for (int g = 0; g < kQbGroups; ++g) {
                        sc_ptr[g * kQbRows + r] = f_to_bf(0.015f * static_cast<float>(((rb * 3 + cb + g + r) % 7) + 1));
                    }
                }
                for (int c = 0; c < kQbCols; ++c) {
                    for (int r = 0; r < kQbRows; ++r) {
                        const int8_t q = static_cast<int8_t>(((rb * 23 + cb * 11 + r * 3 + c * 5) % 127) - 63);
                        qs[static_cast<size_t>(c) * kQbRows + r] = q;
                        const int g = c >> 5;
                        const float val = static_cast<float>(q) * bf_to_f(sc_ptr[g * kQbRows + r]);
                        ref[static_cast<size_t>(rb * kQbRows + r) * K + (cb * kQbCols + c)] = bf_to_f(f_to_bf(val));
                    }
                }
            }
        }
        constexpr int n0 = 19, k0 = 244, nv = 22, kv = 36, stride = 64;
        std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0);
        dequant_q80_submatrix_bf16(w.data(), K, vblocks, /*streams=*/1, dst.data(), stride, n0, k0, nv, kv);
        bool ok = true;
        for (int r = 0; r < nv && ok; ++r) {
            for (int c = 0; c < kv; ++c) {
                if (bf_to_f(dst[static_cast<size_t>(r) * stride + c]) != ref[static_cast<size_t>(n0 + r) * K + (k0 + c)]) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, vblocks == 2 ? "flm::minicpm_v_q80_aie2::dequant_q80_submatrix_bf16 vblocks=2 parity"
                                    : "flm::minicpm_v_q80_aie2::dequant_q80_submatrix_bf16 vblocks=1 parity");
    }
}

void test_qwen3_5vl_dequant_and_vision_unpack_scalar() {
    using namespace flm::qwen3_5vl_aie2;
    auto bf_to_f = [](uint16_t b) -> float {
        return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    };
    auto f_to_bf = [](float f) -> uint16_t {
        uint32_t u = std::bit_cast<uint32_t>(f);
        u += 0x7fffU + ((u >> 16) & 1U);
        return static_cast<uint16_t>(u >> 16);
    };

    // 1. Q4_K (vblocks=2, streams=1) body weight submatrix parity
    constexpr int K = 512;
    constexpr int N = 64;
    constexpr int blocks_per_row = K / kQbCols;
    {
        std::vector<uint8_t> w(static_cast<size_t>((N / kQbRows) * blocks_per_row) * kQ4kChunkBytes, 0);
        std::vector<float> ref(static_cast<size_t>(N) * K, 0.0f);
        for (int rb = 0; rb < N / kQbRows; ++rb) {
            for (int cb = 0; cb < blocks_per_row; ++cb) {
                uint8_t* blk = w.data() + block_offset(rb, cb, blocks_per_row, kQ4kChunkBytes, /*vblocks=*/2, /*streams=*/1);
                uint8_t* s8 = blk;
                uint8_t* m8 = blk + kQbGroups * kQbRows;
                uint8_t* qs = blk + 2 * kQbGroups * kQbRows;
                uint16_t* S = reinterpret_cast<uint16_t*>(qs + kQbCols * (kQbRows / 2));
                uint16_t* negM = S + kQbRows;
                for (int r = 0; r < kQbRows; ++r) {
                    S[r] = f_to_bf(0.02f * static_cast<float>(((rb * 5 + r) % 7) + 1));
                    negM[r] = f_to_bf(-0.01f * static_cast<float>(((cb * 3 + r) % 5) + 1));
                    for (int g = 0; g < kQbGroups; ++g) {
                        s8[g * kQbRows + r] = static_cast<uint8_t>((rb + cb + g + r) % 15 + 1);
                        m8[g * kQbRows + r] = static_cast<uint8_t>((rb * 2 + g + r) % 9);
                    }
                }
                for (int c = 0; c < kQbCols; ++c) {
                    const int g = c >> 5;
                    for (int r = 0; r < kQbRows; ++r) {
                        const uint8_t q = static_cast<uint8_t>((rb * 7 + cb * 3 + r * 5 + c) & 0x0FU);
                        const size_t idx = static_cast<size_t>(c) * (kQbRows / 2) + (r >> 1);
                        if ((r & 1) == 0) qs[idx] = static_cast<uint8_t>((qs[idx] & 0xF0U) | q);
                        else qs[idx] = static_cast<uint8_t>((qs[idx] & 0x0FU) | (q << 4));
                        const float sc = bf_to_f(S[r]) * static_cast<float>(s8[g * kQbRows + r]);
                        const float mn = bf_to_f(negM[r]) * static_cast<float>(m8[g * kQbRows + r]);
                        ref[static_cast<size_t>(rb * kQbRows + r) * K + (cb * kQbCols + c)] =
                            bf_to_f(f_to_bf(static_cast<float>(q) * sc + mn));
                    }
                }
            }
        }
        constexpr int n0 = 17, k0 = 240, nv = 24, kv = 40, stride = 64;
        std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0);
        dequant_layout_submatrix_bf16(w.data(), K, /*is_q80=*/false, 2, 1, dst.data(), stride, n0, k0, nv, kv);
        bool ok = true;
        for (int r = 0; r < nv && ok; ++r) {
            for (int c = 0; c < kv; ++c) {
                if (bf_to_f(dst[static_cast<size_t>(r) * stride + c]) != ref[static_cast<size_t>(n0 + r) * K + (k0 + c)]) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::qwen3_5vl_aie2::dequant_layout_submatrix_bf16 Q4_K vblocks=2 parity");
    }

    // 2. Q8_0 (vblocks=4, streams=2) lm_head weight submatrix parity
    {
        constexpr int N_lm = 128;
        std::vector<uint8_t> w(static_cast<size_t>((N_lm / kQbRows) * blocks_per_row) * kQ80ChunkBytes, 0);
        std::vector<float> ref(static_cast<size_t>(N_lm) * K, 0.0f);
        for (int rb = 0; rb < N_lm / kQbRows; ++rb) {
            for (int cb = 0; cb < blocks_per_row; ++cb) {
                uint8_t* blk = w.data() + block_offset(rb, cb, blocks_per_row, kQ80ChunkBytes, /*vblocks=*/4, /*streams=*/2);
                uint16_t* sc_ptr = reinterpret_cast<uint16_t*>(blk);
                int8_t* qs = reinterpret_cast<int8_t*>(blk + kQbGroups * kQbRows * sizeof(uint16_t));
                for (int r = 0; r < kQbRows; ++r) {
                    for (int g = 0; g < kQbGroups; ++g) {
                        sc_ptr[g * kQbRows + r] = f_to_bf(0.0125f * static_cast<float>(((rb * 3 + cb + g + r) % 7) + 1));
                    }
                }
                for (int c = 0; c < kQbCols; ++c) {
                    for (int r = 0; r < kQbRows; ++r) {
                        const int8_t q = static_cast<int8_t>(((rb * 19 + cb * 13 + r * 3 + c * 7) % 127) - 63);
                        qs[static_cast<size_t>(c) * kQbRows + r] = q;
                        const float val = static_cast<float>(q) * bf_to_f(sc_ptr[(c >> 5) * kQbRows + r]);
                        ref[static_cast<size_t>(rb * kQbRows + r) * K + (cb * kQbCols + c)] = bf_to_f(f_to_bf(val));
                    }
                }
            }
        }
        constexpr int n0 = 52, k0 = 248, nv = 30, kv = 32, stride = 48;
        std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0);
        dequant_layout_submatrix_bf16(w.data(), K, /*is_q80=*/true, 4, 2, dst.data(), stride, n0, k0, nv, kv);
        bool ok = true;
        for (int r = 0; r < nv && ok; ++r) {
            for (int c = 0; c < kv; ++c) {
                if (bf_to_f(dst[static_cast<size_t>(r) * stride + c]) != ref[static_cast<size_t>(n0 + r) * K + (k0 + c)]) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::qwen3_5vl_aie2::dequant_layout_submatrix_bf16 Q8_0 lm_head {4,2} parity");
    }

    // 3. Vision (tile_n, tile_k) blocked BF16 weight unpack parity + stride guard
    {
        constexpr int VN = 128, VK = 256, tile_n = 32, tile_k = 64;
        const int k_blocks = VK / tile_k;
        std::vector<uint16_t> ref(static_cast<size_t>(VN) * VK, 0);
        std::vector<uint16_t> blocked(static_cast<size_t>(VN) * VK, 0);
        for (int r = 0; r < VN; ++r) {
            for (int c = 0; c < VK; ++c) {
                const uint16_t v = static_cast<uint16_t>(0x3C00U + ((r * 37 + c * 13) & 0x03FFU));
                ref[static_cast<size_t>(r) * VK + c] = v;
                const size_t off = ((static_cast<size_t>(r / tile_n) * k_blocks + (c / tile_k)) * tile_n + (r % tile_n)) * tile_k + (c % tile_k);
                blocked[off] = v;
            }
        }
        constexpr int n0 = 27, k0 = 58, nv = 41, kv = 75, stride = 96;
        std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xCAFEU);
        unpack_vision_blocked_bf16_tile(blocked.data(), VK, tile_n, tile_k, dst.data(), stride, n0, k0, nv, kv);
        bool ok = true;
        for (int r = 0; r < nv && ok; ++r) {
            for (int c = 0; c < kv; ++c) {
                if (dst[static_cast<size_t>(r) * stride + c] != ref[static_cast<size_t>(n0 + r) * VK + (k0 + c)]) {
                    ok = false;
                    break;
                }
            }
            for (int c = kv; c < stride; ++c) {
                if (dst[static_cast<size_t>(r) * stride + c] != 0xCAFEU) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::qwen3_5vl_aie2::unpack_vision_blocked_bf16_tile parity");
    }
}

void test_d1o_bfp16_and_exact_split_scalar() {
    // 1. BFP16 block decode roundtrip (exact inverse of encode_block: mantissa * 2^(exp - 133))
    {
        constexpr int K = 32;
        uint8_t row_bfp16[(K / 8) * 9] = {};
        std::vector<float> expected(K, 0.0f);
        // Block 0: exp=133 -> scale=1.0, mantissas [-64, -1, 0, 1, 7, 32, 64, 127]
        row_bfp16[0] = 133;
        const int8_t q0[8] = {-64, -1, 0, 1, 7, 32, 64, 127};
        for (int i = 0; i < 8; ++i) {
            row_bfp16[1 + i] = static_cast<uint8_t>(q0[i]);
            expected[i] = static_cast<float>(q0[i]);
        }
        // Block 1: exp=127 -> scale=2^-6 = 1/64
        row_bfp16[9] = 127;
        for (int i = 0; i < 8; ++i) {
            const int8_t q = static_cast<int8_t>((i - 3) * 16);
            row_bfp16[10 + i] = static_cast<uint8_t>(q);
            expected[8 + i] = std::ldexp(static_cast<float>(q), 127 - 133);
        }
        // Block 2: zero block
        row_bfp16[18] = 0;
        // Block 3: exp=135 -> scale=4.0
        row_bfp16[27] = 135;
        for (int i = 0; i < 8; ++i) {
            const int8_t q = static_cast<int8_t>(i * 8 - 28);
            row_bfp16[28 + i] = static_cast<uint8_t>(q);
            expected[24 + i] = std::ldexp(static_cast<float>(q), 135 - 133);
        }
        // Test unscrambling with a non-trivial bijection perm
        std::vector<int32_t> perm(K);
        for (int k = 0; k < K; ++k) perm[k] = (k * 7 + 5) % K;
        std::vector<uint16_t> out(K, 0xBEEFU);
        flm::d1o_aie2::decode_bfp16_row_to_bf16(row_bfp16, K, perm.data(), out.data());
        bool ok = true;
        for (int k = 0; k < K; ++k) {
            const float got = flm::d1o_aie2::bf16_to_f32_scalar(out[perm[k]]);
            if (std::fabs(got - expected[k]) > 1e-5f) {
                ok = false;
                break;
            }
        }
        check_true(ok, "flm::d1o_aie2::decode_bfp16_row_to_bf16 with perm unscrambling");
    }

    // 2. Exact FP32 -> (hi_bf16, lo_bf16) split preserves >15 bits precision
    {
        constexpr int K = 64;
        std::vector<float> src(K);
        for (int k = 0; k < K; ++k) {
            src[k] = std::sin(0.17f * static_cast<float>(k + 1)) * 0.37f + 0.0012345f * static_cast<float>(k - 32);
        }
        std::vector<uint16_t> hi(K), lo(K);
        flm::d1o_aie2::split_exact_f32_row_bf16(src.data(), K, hi.data(), lo.data());
        bool ok = true;
        for (int k = 0; k < K; ++k) {
            const float recon = flm::d1o_aie2::bf16_to_f32_scalar(hi[k]) + flm::d1o_aie2::bf16_to_f32_scalar(lo[k]);
            if (std::fabs(recon - src[k]) > 5e-5f * (1.0f + std::fabs(src[k]))) {
                ok = false;
                break;
            }
        }
        check_true(ok, "flm::d1o_aie2::split_exact_f32_row_bf16 16-bit reconstruction");
    }

    // 3. Dual-strip exact BFP16 decode + re-split parity
    {
        constexpr int K = 16;
        uint8_t dual[(2 * K / 8) * 9] = {};
        // Primary strip: block 0 exp=127 (scale 1/64), q=64 -> 1.0f; block 1 exp=127, q=-32 -> -0.5f
        dual[0] = 127;
        for (int i = 0; i < 8; ++i) dual[1 + i] = static_cast<uint8_t>(int8_t{64});
        dual[9] = 127;
        for (int i = 0; i < 8; ++i) dual[10 + i] = static_cast<uint8_t>(int8_t{-32});
        // Residual strip: block 0 exp=119 (scale 2^-14), q=16 -> 2^-10 = 1/1024; block 1 q=-8 -> -1/2048
        dual[18] = 119;
        for (int i = 0; i < 8; ++i) dual[19 + i] = static_cast<uint8_t>(int8_t{16});
        dual[27] = 119;
        for (int i = 0; i < 8; ++i) dual[28 + i] = static_cast<uint8_t>(int8_t{-8});
        std::vector<uint16_t> hi(K), lo(K);
        flm::d1o_aie2::decode_exact_bfp16_row_split_bf16(dual, K, hi.data(), lo.data());
        bool ok = true;
        for (int k = 0; k < K; ++k) {
            const float exp = (k < 8) ? (1.0f + 1.0f / 1024.0f) : (-0.5f - 1.0f / 2048.0f);
            const float recon = flm::d1o_aie2::bf16_to_f32_scalar(hi[k]) + flm::d1o_aie2::bf16_to_f32_scalar(lo[k]);
            if (std::fabs(recon - exp) > 1e-5f) {
                ok = false;
                break;
            }
        }
        check_true(ok, "flm::d1o_aie2::decode_exact_bfp16_row_split_bf16 parity");
    }

    // 4. SwiGLU slice unpack (raw BF16)
    {
        constexpr int H = 16, K = 16;
        std::vector<uint16_t> W1(H * K), W3(H * K);
        for (int i = 0; i < H * K; ++i) {
            W1[i] = static_cast<uint16_t>(0x3F80U + (i & 31));
            W3[i] = static_cast<uint16_t>(0x4000U + (i & 31));
        }
        std::vector<uint16_t> d1(8 * K), d3(8 * K);
        flm::d1o_aie2::unpack_swiglu_rows_bf16(W1.data(), W3.data(), false, 4, 12, K, nullptr, d1.data(), d3.data());
        bool ok = true;
        for (int r = 0; r < 8 && ok; ++r) {
            for (int k = 0; k < K; ++k) {
                if (d1[r * K + k] != W1[(4 + r) * K + k] || d3[r * K + k] != W3[(4 + r) * K + k]) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::d1o_aie2::unpack_swiglu_rows_bf16 slice parity");
    }
}

void test_d3_q4k_and_vision_unpack_scalar() {
    // 1. Q4_K (vblocks=2, streams=1) dequantization parity across block boundaries
    {
        constexpr int N = 64;
        constexpr int K = 512;
        constexpr int blocks_per_row = K / flm::d3_aie2::kQbCols;
        std::vector<uint8_t> w(static_cast<size_t>((N / flm::d3_aie2::kQbRows) * blocks_per_row) * flm::d3_aie2::kQ4kChunkBytes, 0);
        auto bf_to_f = [](uint16_t b) -> float { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); };
        auto f_to_bf = [](float f) -> uint16_t {
            uint32_t u = std::bit_cast<uint32_t>(f);
            u += 0x7fffU + ((u >> 16) & 1U);
            return static_cast<uint16_t>(u >> 16);
        };
        std::vector<uint16_t> expected(static_cast<size_t>(N) * K, 0);
        for (int rb = 0; rb < N / flm::d3_aie2::kQbRows; ++rb) {
            for (int cb = 0; cb < blocks_per_row; ++cb) {
                uint8_t* blk = w.data() + flm::d3_aie2::block_offset(rb, cb, blocks_per_row, flm::d3_aie2::kQ4kChunkBytes, 2, 1);
                uint8_t* s8 = blk;
                uint8_t* m8 = blk + flm::d3_aie2::kQbGroups * flm::d3_aie2::kQbRows;
                uint8_t* qs = blk + 2 * flm::d3_aie2::kQbGroups * flm::d3_aie2::kQbRows;
                uint16_t* S = reinterpret_cast<uint16_t*>(qs + flm::d3_aie2::kQbCols * (flm::d3_aie2::kQbRows / 2));
                uint16_t* negM = S + flm::d3_aie2::kQbRows;
                for (int r = 0; r < flm::d3_aie2::kQbRows; ++r) {
                    S[r] = f_to_bf(0.01f * static_cast<float>(rb * 5 + (r % 7) + 1));
                    negM[r] = f_to_bf(-0.02f * static_cast<float>(cb * 3 + (r % 5) + 1));
                    for (int g = 0; g < flm::d3_aie2::kQbGroups; ++g) {
                        s8[g * flm::d3_aie2::kQbRows + r] = static_cast<uint8_t>((rb * 7 + cb * 3 + g + r) % 15 + 1);
                        m8[g * flm::d3_aie2::kQbRows + r] = static_cast<uint8_t>((rb * 3 + cb * 5 + g * 2 + r) % 11);
                    }
                }
                for (int c = 0; c < flm::d3_aie2::kQbCols; ++c) {
                    for (int r = 0; r < flm::d3_aie2::kQbRows; ++r) {
                        const uint8_t q = static_cast<uint8_t>((rb * 13 + cb * 7 + c * 3 + r) & 0x0FU);
                        const int byte_idx = r >> 1;
                        if ((r & 1) == 0) {
                            qs[static_cast<size_t>(c) * (flm::d3_aie2::kQbRows / 2) + byte_idx] = q;
                        } else {
                            qs[static_cast<size_t>(c) * (flm::d3_aie2::kQbRows / 2) + byte_idx] |= static_cast<uint8_t>(q << 4);
                        }
                        const int g = c >> 5;
                        const float val = static_cast<float>(q) * bf_to_f(S[r]) * static_cast<float>(s8[g * flm::d3_aie2::kQbRows + r]) +
                                          bf_to_f(negM[r]) * static_cast<float>(m8[g * flm::d3_aie2::kQbRows + r]);
                        expected[static_cast<size_t>(rb * flm::d3_aie2::kQbRows + r) * K + cb * flm::d3_aie2::kQbCols + c] = f_to_bf(val);
                    }
                }
            }
        }
        constexpr int n0 = 19, k0 = 200, nv = 37, kv = 270, stride = 288;
        std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xCAFEU);
        flm::d3_aie2::dequant_q4k_submatrix_bf16(w.data(), K, dst.data(), stride, n0, k0, nv, kv);
        bool ok = true;
        for (int r = 0; r < nv && ok; ++r) {
            for (int c = 0; c < kv; ++c) {
                if (dst[static_cast<size_t>(r) * stride + c] != expected[static_cast<size_t>(n0 + r) * K + (k0 + c)]) {
                    ok = false;
                    break;
                }
            }
            for (int c = kv; c < stride; ++c) {
                if (dst[static_cast<size_t>(r) * stride + c] != 0xCAFEU) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::d3_aie2::dequant_q4k_submatrix_bf16 parity");
    }

    // 2. Blocked vision BF16 tile unpack parity
    {
        constexpr int N_pad = 128, K_pad = 128, tk = 64, tn = 64;
        std::vector<uint16_t> raw(N_pad * K_pad), blocked(N_pad * K_pad, 0);
        for (int n = 0; n < N_pad; ++n) {
            for (int k = 0; k < K_pad; ++k) {
                const uint16_t v = static_cast<uint16_t>((n * 313 + k * 29 + 11) & 0xFFFFU);
                raw[static_cast<size_t>(n) * K_pad + k] = v;
                const int nb = n / tn, kb = k / tk;
                blocked[(static_cast<size_t>(nb) * (K_pad / tk) + kb) * (tn * tk) + (n % tn) * tk + (k % tk)] = v;
            }
        }
        constexpr int n0 = 50, k0 = 40, nv = 45, kv = 55, stride = 64;
        std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xBEEFU);
        flm::d3_aie2::unpack_vision_blocked_bf16_tile(blocked.data(), K_pad, tk, tn, dst.data(), stride, n0, k0, nv, kv);
        bool ok = true;
        for (int r = 0; r < nv && ok; ++r) {
            for (int c = 0; c < kv; ++c) {
                if (dst[static_cast<size_t>(r) * stride + c] != raw[static_cast<size_t>(n0 + r) * K_pad + (k0 + c)]) {
                    ok = false;
                    break;
                }
            }
            for (int c = kv; c < stride; ++c) {
                if (dst[static_cast<size_t>(r) * stride + c] != 0xBEEFU) {
                    ok = false;
                    break;
                }
            }
        }
        check_true(ok, "flm::d3_aie2::unpack_vision_blocked_bf16_tile parity");
    }
}

void test_gemma4_12b_q40_q80_and_softcap_scalar() {
    using namespace flm::gemma4_12b_aie2;
    constexpr int K = 512;
    constexpr int bpr = K / kQ40Cols;

    // 1. Q4_0 16x256 body layout (vblocks=2): verify submatrix dequant across block & nibble boundaries.
    constexpr int N4 = 64;
    std::vector<uint8_t> w_q40(static_cast<size_t>((N4 / kQ40Rows) * bpr) * kQ40BlockBytes, 0);
    std::vector<float> ref_q40(static_cast<size_t>(N4) * K, 0.0f);
    for (int rb = 0; rb < N4 / kQ40Rows; ++rb) {
        for (int cb = 0; cb < bpr; ++cb) {
            uint8_t* blk = w_q40.data() + q40_block_offset(rb, cb, bpr);
            auto* sc = reinterpret_cast<uint16_t*>(blk);
            uint8_t* qs = blk + kQ40ScaleBytes;
            for (int g = 0; g < kQ40Groups; ++g) {
                for (int r = 0; r < kQ40Rows; ++r) {
                    sc[g * kQ40Rows + r] = scalar_f32_to_bf16(0.0625f * static_cast<float>((rb + cb + g + r) % 7 + 1));
                }
            }
            for (int c = 0; c < kQ40Cols; ++c) {
                const int g = c >> 5;
                for (int rr = 0; rr < kQ40Rows / 2; ++rr) {
                    const int lo = ((rb * 3 + cb * 5 + c + rr * 2) % 15) - 7;
                    const int hi = ((rb * 7 + cb * 2 + c + rr * 2 + 1) % 15) - 7;
                    qs[static_cast<size_t>(c) * (kQ40Rows / 2) + rr] =
                        static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
                    ref_q40[static_cast<size_t>(rb * kQ40Rows + 2 * rr) * K + cb * kQ40Cols + c] =
                        static_cast<float>(lo) * scalar_bf16_to_f32(sc[g * kQ40Rows + 2 * rr]);
                    ref_q40[static_cast<size_t>(rb * kQ40Rows + 2 * rr + 1) * K + cb * kQ40Cols + c] =
                        static_cast<float>(hi) * scalar_bf16_to_f32(sc[g * kQ40Rows + 2 * rr + 1]);
                }
            }
        }
    }
    constexpr int n0 = 13, k0 = 244, nv = 35, kv = 40, stride = 64;
    std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xCAFEU);
    dequant_q40_16x256_submatrix_bf16(w_q40.data(), K, dst.data(), stride, n0, k0, nv, kv);
    bool q40_ok = true;
    for (int r = 0; r < nv && q40_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] !=
                scalar_f32_to_bf16(ref_q40[static_cast<size_t>(n0 + r) * K + (k0 + c)])) {
                q40_ok = false;
                break;
            }
        }
        for (int c = kv; c < stride; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != 0xCAFEU) {
                q40_ok = false;
                break;
            }
        }
    }
    check_true(q40_ok, "flm::gemma4_12b_aie2::dequant_q40_16x256_submatrix_bf16 parity");

    // 2. Q8_0 16x256 lm_head layout (vblocks=4, 2 streams): verify both stream halves & group wrap.
    constexpr int N8 = 128;
    std::vector<uint8_t> w_q80(static_cast<size_t>((N8 / kQ80Rows) * bpr) * kQ80BlockBytes, 0);
    std::vector<float> ref_q80(static_cast<size_t>(N8) * K, 0.0f);
    for (int rb = 0; rb < N8 / kQ80Rows; ++rb) {
        for (int cb = 0; cb < bpr; ++cb) {
            uint8_t* blk = w_q80.data() + q80_lm_head_block_offset(rb, cb, bpr);
            auto* sc = reinterpret_cast<uint16_t*>(blk);
            auto* qs = reinterpret_cast<int8_t*>(blk + kQ80ScaleBytes);
            for (int g = 0; g < kQ80Groups; ++g) {
                for (int r = 0; r < kQ80Rows; ++r) {
                    sc[g * kQ80Rows + r] = scalar_f32_to_bf16(0.03125f * static_cast<float>((rb + cb + g + r) % 9 + 1));
                }
            }
            for (int c = 0; c < kQ80Cols; ++c) {
                const int g = c >> 5;
                for (int r = 0; r < kQ80Rows; ++r) {
                    const int8_t q = static_cast<int8_t>(((rb * 11 + cb * 17 + c * 3 + r * 5) % 241) - 120);
                    qs[static_cast<size_t>(c) * kQ80Rows + r] = q;
                    ref_q80[static_cast<size_t>(rb * kQ80Rows + r) * K + cb * kQ80Cols + c] =
                        static_cast<float>(q) * scalar_bf16_to_f32(sc[g * kQ80Rows + r]);
                }
            }
        }
    }
    std::fill(dst.begin(), dst.end(), 0xBEEFU);
    dequant_q80_16x256_submatrix_bf16(w_q80.data(), K, dst.data(), stride, /*n0=*/45, k0, nv, kv);
    bool q80_ok = true;
    for (int r = 0; r < nv && q80_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] !=
                scalar_f32_to_bf16(ref_q80[static_cast<size_t>(45 + r) * K + (k0 + c)])) {
                q80_ok = false;
                break;
            }
        }
        for (int c = kv; c < stride; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != 0xBEEFU) {
                q80_ok = false;
                break;
            }
        }
    }
    check_true(q80_ok, "flm::gemma4_12b_aie2::dequant_q80_16x256_submatrix_bf16 parity");

    // 3. Logit softcapping: disabled when cap <= 0, bounded by +-cap when cap > 0.
    check_true(apply_logit_softcap(42.5f, 0.0f) == 42.5f, "gemma4_12b_aie2 softcap disabled");
    const float capped = apply_logit_softcap(30.0f, 30.0f);
    check_true(std::fabs(capped - 30.0f * std::tanh(1.0f)) < 1e-5f, "gemma4_12b_aie2 softcap exact");
}

void test_gemma4e_blocked_tile_pos_and_postop_scalar() {
    using namespace flm::gemma4e_aie2;
    // 1. Blocked BF16 [N/tile_n, K/tile_k, tile_n, tile_k] submatrix unpack across multiple tiles.
    constexpr int N = 48, K = 64, tile_n = 16, tile_k = 32;
    std::vector<uint16_t> dense(static_cast<size_t>(N) * K);
    std::vector<uint16_t> blocked(static_cast<size_t>(N) * K);
    const int k_blocks = K / tile_k;
    const size_t tile_elems = static_cast<size_t>(tile_n) * tile_k;
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const uint16_t val = static_cast<uint16_t>(0x3800U + ((n * 73 + k * 19) & 0x07ffU));
            dense[static_cast<size_t>(n) * K + k] = val;
            const int nb = n / tile_n, rn = n % tile_n;
            const int kb = k / tile_k, ck = k % tile_k;
            blocked[(static_cast<size_t>(nb) * k_blocks + kb) * tile_elems + static_cast<size_t>(rn) * tile_k + ck] = val;
        }
    }
    constexpr int n0 = 10, k0 = 20, nv = 24, kv = 36, stride = 48;
    std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xCAFEU);
    unpack_blocked_bf16_tile(blocked.data(), K, tile_k, tile_n, dst.data(), stride, n0, k0, nv, kv);
    bool tile_ok = true;
    for (int r = 0; r < nv && tile_ok; ++r) {
        for (int c = 0; c < kv; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != dense[static_cast<size_t>(n0 + r) * K + (k0 + c)]) {
                tile_ok = false;
                break;
            }
        }
        for (int c = kv; c < stride; ++c) {
            if (dst[static_cast<size_t>(r) * stride + c] != 0xCAFEU) {
                tile_ok = false;
                break;
            }
        }
    }
    check_true(tile_ok, "flm::gemma4e_aie2::unpack_blocked_bf16_tile parity");

    // 2. 2D vision position table unpack + transpose: [2][H/tile_n, POS/tile_k, tile_n, tile_k] -> [2][POS][H].
    constexpr int POS = 64, H = 32;
    std::vector<uint16_t> pos_blocked(2 * static_cast<size_t>(POS) * H, 0);
    std::vector<uint16_t> pos_ref(2 * static_cast<size_t>(POS) * H, 0);
    const int pos_kb = POS / tile_k;
    for (int axis = 0; axis < 2; ++axis) {
        for (int h = 0; h < H; ++h) {
            for (int p = 0; p < POS; ++p) {
                const uint16_t val = static_cast<uint16_t>(0x3C00U + ((axis * 500 + h * 11 + p * 3) & 0x03ffU));
                pos_ref[(static_cast<size_t>(axis) * POS + p) * H + h] = val;
                const int nb = h / tile_n, rn = h % tile_n;
                const int kb = p / tile_k, ck = p % tile_k;
                pos_blocked[static_cast<size_t>(axis) * POS * H +
                            (static_cast<size_t>(nb) * pos_kb + kb) * tile_elems +
                            static_cast<size_t>(rn) * tile_k + ck] = val;
            }
        }
    }
    std::vector<uint16_t> pos_out(2 * static_cast<size_t>(POS) * H, 0);
    unpack_position_table_2d(pos_blocked.data(), POS, H, tile_k, tile_n, pos_out.data());
    check_true(pos_out == pos_ref, "flm::gemma4e_aie2::unpack_position_table_2d parity");

    // 3. Blocked post-ops (None, GeluTanh, Silu) + clamp + logit softcap.
    check_true(apply_blocked_postop(5.0f, BlockedAct::None, true, -2.0f, 3.0f) == 3.0f, "gemma4e_aie2 clamp hi");
    check_true(apply_blocked_postop(-9.0f, BlockedAct::None, true, -2.0f, 3.0f) == -2.0f, "gemma4e_aie2 clamp lo");
    const float gelu1 = apply_blocked_postop(1.0f, BlockedAct::GeluTanh, false, 0.0f, 0.0f);
    check_true(std::fabs(gelu1 - 0.841192f) < 1e-4f, "gemma4e_aie2 gelu_tanh(1.0)");
    const float silu1 = apply_blocked_postop(1.0f, BlockedAct::Silu, false, 0.0f, 0.0f);
    check_true(std::fabs(silu1 - (1.0f / (1.0f + std::exp(-1.0f)))) < 1e-5f, "gemma4e_aie2 silu(1.0)");
    check_true(apply_logit_softcap(12.0f, 0.0f) == 12.0f, "gemma4e_aie2 softcap disabled");
    check_true(std::fabs(apply_logit_softcap(30.0f, 30.0f) - 30.0f * std::tanh(1.0f)) < 1e-5f, "gemma4e_aie2 softcap");
}

void test_qwen3_8mtp_q4nx_dequant_and_vision_postop_scalar() {
    using namespace flm::qwen3_8mtp_aie2;

    // 1. Q4_K (4736 B): 2x2 chunks -> 64x512, verify strided submatrix spanning chunk boundaries.
    constexpr int nrb = 2, ncb = 2;
    {
        constexpr int block_bytes = 4736;
        std::vector<uint8_t> blocks(static_cast<size_t>(nrb) * ncb * block_bytes, 0);
        auto ref_val = [&](int r, int c) -> float {
            const int rb = r / 32, lr = r % 32;
            const int cb = c / 256, lc = c % 256;
            const int g = lc >> 5;
            const uint8_t* b = blocks.data() + (static_cast<size_t>(rb) * ncb + cb) * block_bytes;
            const uint8_t s8 = b[g * 32 + lr];
            const uint8_t m8 = b[256 + g * 32 + lr];
            uint16_t S, M;
            std::memcpy(&S, b + 512 + 4096 + lr * 2, 2);
            std::memcpy(&M, b + 512 + 4096 + 64 + lr * 2, 2);
            const uint8_t byte = b[512 + lc * 16 + (lr >> 1)];
            const uint8_t q = (lr & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0F);
            return bf16_to_f32_scalar(S) * static_cast<float>(s8) * static_cast<float>(q) +
                   bf16_to_f32_scalar(M) * static_cast<float>(m8);
        };
        for (int rb = 0; rb < nrb; ++rb) {
            for (int cb = 0; cb < ncb; ++cb) {
                uint8_t* b = blocks.data() + (static_cast<size_t>(rb) * ncb + cb) * block_bytes;
                for (int i = 0; i < 256; ++i) {
                    b[i] = static_cast<uint8_t>((i + rb * 3 + cb * 5) & 7);
                    b[256 + i] = static_cast<uint8_t>((i + rb + cb * 2) & 3);
                }
                for (int r = 0; r < 32; ++r) {
                    const uint16_t S = f32_to_bf16_rne(0.125f * static_cast<float>((r % 5) + 1));
                    const uint16_t M = f32_to_bf16_rne(-0.25f * static_cast<float>((r % 3) + 1));
                    std::memcpy(b + 512 + 4096 + r * 2, &S, 2);
                    std::memcpy(b + 512 + 4096 + 64 + r * 2, &M, 2);
                }
                for (int i = 0; i < 4096; ++i) {
                    b[512 + i] = static_cast<uint8_t>((i * 7 + rb * 11 + cb * 13) & 0xFF);
                }
            }
        }
        const int n0 = 29, k0 = 250, nv = 10, kv = 14, stride = 20;
        std::vector<uint16_t> dst(static_cast<size_t>(nv) * stride, 0xFFFF);
        dequant_q4nx_submatrix_bf16(blocks.data(), Q4nxFmt::Q4K, nrb, ncb, block_bytes, dst.data(), stride, n0, k0, nv, kv);
        for (int rn = 0; rn < nv; ++rn) {
            for (int rk = 0; rk < kv; ++rk) {
                const uint16_t want = f32_to_bf16_rne(ref_val(n0 + rn, k0 + rk));
                check_true(dst[static_cast<size_t>(rn) * stride + rk] == want, "qwen3_8mtp Q4_K strided dequant");
            }
        }
    }

    // 2. Q4_1 (5120 B) and Q8_0 (8704 B) exactness + OOB zero-pad safety.
    {
        constexpr int block_bytes = 5120;
        std::vector<uint8_t> b(block_bytes, 0);
        for (int i = 0; i < 256; ++i) {
            const uint16_t d = f32_to_bf16_rne(0.5f);
            const uint16_t m = f32_to_bf16_rne(-1.0f);
            std::memcpy(b.data() + i * 2, &d, 2);
            std::memcpy(b.data() + 512 + i * 2, &m, 2);
        }
        b[1024 + 3 * 16 + 2] = 0x73;
        std::vector<uint16_t> dst(4 * 8, 0xFFFF);
        dequant_q4nx_submatrix_bf16(b.data(), Q4nxFmt::Q41, 1, 1, block_bytes, dst.data(), 8, 4, 3, 2, 1);
        check_true(dst[0] == f32_to_bf16_rne(0.5f), "qwen3_8mtp Q4_1 even nibble");
        check_true(dst[8] == f32_to_bf16_rne(2.5f), "qwen3_8mtp Q4_1 odd nibble");
    }
    {
        constexpr int block_bytes = 8704;
        std::vector<uint8_t> b(block_bytes, 0);
        for (int i = 0; i < 256; ++i) {
            const uint16_t d = f32_to_bf16_rne(0.25f);
            std::memcpy(b.data() + i * 2, &d, 2);
        }
        reinterpret_cast<int8_t*>(b.data() + 512)[255 * 32 + 31] = -8;
        std::vector<uint16_t> dst(2 * 4, 0xFFFF);
        dequant_q4nx_submatrix_bf16(b.data(), Q4nxFmt::Q80, 1, 1, block_bytes, dst.data(), 4, 31, 255, 2, 2);
        check_true(dst[0] == f32_to_bf16_rne(-2.0f), "qwen3_8mtp Q8_0 valid cell");
        check_true(dst[1] == 0 && dst[4] == 0 && dst[5] == 0, "qwen3_8mtp Q8_0 OOB zeroed");
    }

    // 3. Exact vision activations: None, Silu, GeluTanh vs GeluErf distinction.
    check_true(std::fabs(apply_vision_postop(1.5f, VisionAct::None) - 1.5f) < 1e-6f, "qwen3_8mtp vision none");
    check_true(std::fabs(apply_vision_postop(0.0f, VisionAct::Silu)) < 1e-6f, "qwen3_8mtp vision silu(0)");
    const float g_tanh = apply_vision_postop(0.5f, VisionAct::GeluTanh);
    const float g_erf  = apply_vision_postop(0.5f, VisionAct::GeluErf);
    check_true(std::fabs(g_erf - 0.34573123f) < 1e-5f, "qwen3_8mtp vision gelu_erf(0.5)");
    check_true(std::fabs(g_tanh - g_erf) > 1e-5f && std::fabs(g_tanh - g_erf) < 1e-3f,
               "qwen3_8mtp vision gelu_tanh distinct from gelu_erf");
}

void test_hy_mem_q4k_relayout_expert_channels_and_lm_head_scalar() {
    using namespace flm::hy_mem_aie2;

    // 1. Verify unrelayout_q4k_block is exact inverse of forward relayout.
    std::vector<uint8_t> plain_ref(kQ4kBlockBytes);
    for (size_t i = 0; i < kQ4kBlockBytes; ++i) {
        plain_ref[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
    }
    std::vector<uint8_t> relaid(kQ4kBlockBytes, 0);
    std::memcpy(relaid.data() + 256, plain_ref.data() + 256, 256);
    std::memcpy(relaid.data() + 4608, plain_ref.data() + 4608, kQ4kBlockBytes - 4608);
    for (int k = 0; k < 16; ++k) {
        for (int t = 0; t < 2; ++t) {
            for (int c = 0; c < 16; ++c) {
                std::memcpy(relaid.data() + 512 + (k * 2 + t) * 128 + c * 8,
                            plain_ref.data() + 512 + (k * 16 + c) * 16 + t * 8,
                            8);
            }
        }
    }
    for (int h = 0; h < 2; ++h) {
        for (int t = 0; t < 2; ++t) {
            for (int a = 0; a < 4; ++a) {
                std::memcpy(relaid.data() + ((h * 2 + t) * 4 + a) * 16,
                            plain_ref.data() + (4 * h + a) * 32 + 16 * t,
                            16);
            }
        }
    }
    std::vector<uint8_t> roundtrip(kQ4kBlockBytes, 0);
    unrelayout_q4k_block(roundtrip.data(), relaid.data());
    check_true(roundtrip == plain_ref, "hy_mem unrelayout_q4k_block exact inverse");

    // 2. Verify pairs & expert_channels block indexing and dequant_hy_mem_q4k_submatrix_bf16.
    constexpr int K = 512, N = 128;  // bpr = 2, nrb = 4
    constexpr int bpr = K / kQ4kCols;
    constexpr int nrb = N / kQ4kRows;
    const size_t total_blocks = static_cast<size_t>(nrb) * bpr;
    const size_t ch_bytes = (total_blocks / 2) * kQ4kBlockBytes;
    std::vector<uint8_t> pairs_buf(total_blocks * kQ4kBlockBytes, 0);
    std::vector<uint8_t> exp_buf(total_blocks * kQ4kBlockBytes, 0);

    for (int rb = 0; rb < nrb; ++rb) {
        for (int cb = 0; cb < bpr; ++cb) {
            std::vector<uint8_t> blk(kQ4kBlockBytes, 0);
            for (int i = 0; i < 256; ++i) {
                blk[i] = static_cast<uint8_t>(1 + ((rb + cb + i) & 3));
                blk[256 + i] = static_cast<uint8_t>((rb + cb) & 1);
            }
            for (int r = 0; r < 32; ++r) {
                const uint16_t S = f32_to_bf16_rne(0.25f);
                const uint16_t M = f32_to_bf16_rne(-0.5f);
                std::memcpy(blk.data() + 4608 + r * 2, &S, 2);
                std::memcpy(blk.data() + 4672 + r * 2, &M, 2);
            }
            for (int i = 0; i < 4096; ++i) {
                blk[512 + i] = static_cast<uint8_t>(((rb * 19 + cb * 7 + i) & 0xFF));
            }
            std::memcpy(pairs_buf.data() + hy_mem_q4k_block_offset(rb, cb, bpr, false, 0, 0), blk.data(), kQ4kBlockBytes);
            std::memcpy(exp_buf.data() + hy_mem_q4k_block_offset(rb, cb, bpr, true, ch_bytes, 0), blk.data(), kQ4kBlockBytes);
        }
    }
    std::vector<uint16_t> out_pairs(40 * 32, 0xFFFF);
    std::vector<uint16_t> out_exp(40 * 32, 0xEEEE);
    dequant_hy_mem_q4k_submatrix_bf16(pairs_buf.data(), K, N, false, false, 0, 0, out_pairs.data(), 32, 60, 248, 40, 20);
    dequant_hy_mem_q4k_submatrix_bf16(exp_buf.data(), K, N, true, false, ch_bytes, 0, out_exp.data(), 32, 60, 248, 40, 20);
    for (int rn = 0; rn < 40; ++rn) {
        for (int rk = 0; rk < 20; ++rk) {
            check_true(out_pairs[static_cast<size_t>(rn) * 32 + rk] == out_exp[static_cast<size_t>(rn) * 32 + rk],
                       "hy_mem pairs vs expert_channels submatrix parity");
        }
    }

    // 3. Verify lm_head Q8_0 2-stream block addressing and dequant.
    std::vector<uint8_t> lmh(total_blocks * kQ80BlockBytes, 0);
    {
        uint8_t* blk = lmh.data() + hy_mem_lm_head_block_offset(3, 1, bpr);
        for (int i = 0; i < 256; ++i) {
            const uint16_t d = f32_to_bf16_rne(0.5f);
            std::memcpy(blk + i * 2, &d, 2);
        }
        reinterpret_cast<int8_t*>(blk + 512)[10 * 32 + 5] = -6;  // row 3*32+5=101, col 256+10=266 -> -3.0f
    }
    std::vector<uint16_t> lm_out(4 * 4, 0xFFFF);
    dequant_hy_mem_lm_head_submatrix_bf16(lmh.data(), K, N, lm_out.data(), 4, 101, 266, 1, 1);
    check_true(lm_out[0] == f32_to_bf16_rne(-3.0f), "hy_mem lm_head Q8_0 2-stream dequant");
}

void test_inkling2_qmat_vision_tile_and_situ_scalar() {
    using namespace flm::inkling2_aie2;

    // 1. Q4_K plain submatrix dequant across chunk boundaries.
    constexpr int N = 64, K = 512;
    std::vector<uint8_t> buf(static_cast<size_t>(N / 32) * (K / 256) * kQ4kBytes, 0);
    {
        uint8_t* blk = buf.data() + (1 * 2 + 1) * kQ4kBytes;  // rb=1 (rows 32..63), cb=1 (cols 256..511)
        blk[0 * 32 + 5] = 2;       // g=0, r=5 -> s8=2
        blk[256 + 0 * 32 + 5] = 1; // g=0, r=5 -> m8=1
        const uint16_t S = f32_to_bf16_rne(0.25f);
        const uint16_t M = f32_to_bf16_rne(-1.0f);
        std::memcpy(blk + 4608 + 5 * 2, &S, 2);
        std::memcpy(blk + 4672 + 5 * 2, &M, 2);
        blk[512 + 7 * 16 + 2] = 0x60;  // col 256+7=263, r=5 (odd -> hi nibble = 6) => 0.25*2*6 - 1 = 2.0f
    }
    std::vector<uint16_t> qout(4 * 4, 0xFFFF);
    dequant_inkling2_qmat_submatrix_bf16(buf.data(), Q4nxFmt::Q4K, N, K, qout.data(), 4, 37, 263, 1, 1);
    check_true(qout[0] == f32_to_bf16_rne(2.0f), "inkling2 Q4_K submatrix dequant");

    // 2. Vision 64x512 BF16 tile unpack spanning both N=64 and K=512 tile boundaries + OOB zeroing.
    constexpr int VN = 70, VK = 520;
    const int nb = (VN + kVisTileN - 1) / kVisTileN;
    const int kb = (VK + kVisTileK - 1) / kVisTileK;
    std::vector<uint16_t> tiles(static_cast<size_t>(nb) * kb * kVisTileElem, 0);
    for (int n = 0; n < VN; ++n) {
        for (int k = 0; k < VK; ++k) {
            const uint16_t val = static_cast<uint16_t>((n * 131 + k * 17 + 3) & 0x7FFF);
            tiles[(static_cast<size_t>(n / kVisTileN) * kb + (k / kVisTileK)) * kVisTileElem +
                  static_cast<size_t>(n % kVisTileN) * kVisTileK + (k % kVisTileK)] = val;
        }
    }
    std::vector<uint16_t> vout(12 * 16, 0xFFFF);
    unpack_inkling2_vision_tile_bf16(tiles.data(), VN, VK, vout.data(), 16, 62, 510, 10, 12);
    for (int rn = 0; rn < 10; ++rn) {
        for (int rk = 0; rk < 12; ++rk) {
            const int n = 62 + rn, k = 510 + rk;
            const uint16_t want = (n < VN && k < VK) ? static_cast<uint16_t>((n * 131 + k * 17 + 3) & 0x7FFF) : 0;
            check_true(vout[static_cast<size_t>(rn) * 16 + rk] == want, "inkling2 vision 64x512 tile unpack");
        }
    }

    // 3. SiTU & exact erf GELU scalar parity.
    check_true(std::fabs(situ_scalar(0.0f, 1.0f)) < 1e-6f, "inkling2 situ(0, 1) == 0");
    const float s_ref = 4.0f * std::tanh(0.5f) / (1.0f + std::exp(-2.0f)) * 25.0f * std::tanh(3.0f / 25.0f);
    check_true(std::fabs(situ_scalar(2.0f, 3.0f) - s_ref) < 1e-5f, "inkling2 situ(2, 3)");
    check_true(std::fabs(gelu_erf_scalar(0.5f) - 0.34573123f) < 1e-5f, "inkling2 vision gelu_erf(0.5)");
}

void test_minicpm5_moe_q4k_relayout_expert_channels_and_lm_head_scalar() {
    using namespace flm::minicpm5_moe_aie2;

    // 1. Roundtrip unrelayout_q4k_block against forward relayout formula.
    std::vector<uint8_t> plain(kQ4kBlockBytes);
    for (size_t i = 0; i < plain.size(); ++i) {
        plain[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
    }
    std::vector<uint8_t> relaid(kQ4kBlockBytes, 0);
    std::memcpy(relaid.data() + 256, plain.data() + 256, 256);
    std::memcpy(relaid.data() + 4608, plain.data() + 4608, kQ4kBlockBytes - 4608);
    for (int k = 0; k < 16; ++k) {
        for (int t = 0; t < 2; ++t) {
            for (int c = 0; c < 16; ++c) {
                std::memcpy(relaid.data() + 512 + (k * 2 + t) * 128 + c * 8,
                            plain.data() + 512 + (k * 16 + c) * 16 + t * 8,
                            8);
            }
        }
    }
    for (int h = 0; h < 2; ++h) {
        for (int t = 0; t < 2; ++t) {
            for (int a = 0; a < 4; ++a) {
                std::memcpy(relaid.data() + ((h * 2 + t) * 4 + a) * 16,
                            plain.data() + (4 * h + a) * 32 + 16 * t,
                            16);
            }
        }
    }
    std::vector<uint8_t> recovered(kQ4kBlockBytes, 0);
    unrelayout_q4k_block(recovered.data(), relaid.data());
    check_true(recovered == plain, "minicpm5_moe unrelayout_q4k_block exact inverse");

    // 2. Expert-channel Q4_K submatrix dequant with part_offset and OOB zeroing.
    constexpr int K = 512;
    constexpr int N = 128;
    constexpr size_t kPartOffset = 2 * kQ4kBlockBytes;
    constexpr size_t kChannelBytes = kPartOffset + 4 * kQ4kBlockBytes;
    std::vector<uint8_t> exp_buf(2 * kChannelBytes, 0);
    std::vector<uint8_t> blk(kQ4kBlockBytes, 0);
    const uint16_t bf_half = f32_to_bf16_rne(0.5f);
    const uint16_t bf_neg1 = f32_to_bf16_rne(-1.0f);
    for (int r = 0; r < 32; ++r) {
        std::memcpy(blk.data() + 4608 + r * 2, &bf_half, 2);
        std::memcpy(blk.data() + 4672 + r * 2, &bf_neg1, 2);
        blk[3 * 32 + r] = 2;       // group 3 -> sc = 1.0
        blk[256 + 3 * 32 + r] = 1; // mn = -1.0
    }
    // c = 100 (group 3), r = 7 (high nibble) -> nib = 5 -> 1.0 * 5 - 1.0 = 4.0
    blk[512 + 100 * 16 + (7 >> 1)] = static_cast<uint8_t>(5U << 4);
    const size_t off = minicpm5_q4k_block_offset(3, 1, K / kQ4kCols, true, kChannelBytes, kPartOffset);
    std::memcpy(exp_buf.data() + off, blk.data(), kQ4kBlockBytes);

    std::vector<uint16_t> dst(4 * 4, 0xFFFF);
    dequant_minicpm5_q4k_submatrix_bf16(exp_buf.data(), K, N, true, false, kChannelBytes, kPartOffset,
                                        dst.data(), 4, 3 * 32 + 7, 256 + 100, 1, 1);
    check_true(dst[0] == f32_to_bf16_rne(4.0f), "minicpm5_moe expert_channels Q4_K submatrix dequant");

    // 3. LM-head Q8_0 2-stream block offset mapping.
    check_true(minicpm5_lm_head_block_offset(0, 0, 16) == 0, "minicpm5_moe lm_head offset(0,0)");
    check_true(minicpm5_lm_head_block_offset(2, 3, 16) == (32 + 6) * kQ80BlockBytes,
               "minicpm5_moe lm_head offset(2,3)");
    check_true(minicpm5_lm_head_block_offset(5, 1, 16) == (64 + 2 + 1) * kQ80BlockBytes,
               "minicpm5_moe lm_head offset(5,1)");
}

void test_minicpm_v_4_7_moe_q4k_shexp_interleaved_and_vision_scalar() {
    using namespace flm::minicpm_v_moe_aie2;

    // 1. Interleaved 512-row shared-expert up/gate Q4_K submatrix dequant.
    constexpr int K = 512;
    constexpr int N = 1024;
    const int bpr   = K / kQ4kCols;
    const size_t slice_bytes = static_cast<size_t>(512 / kQ4kRows) * bpr * kQ4kBlockBytes;
    std::vector<uint8_t> buf(4 * slice_bytes, 0);
    std::vector<uint8_t> blk(kQ4kBlockBytes, 0);
    const uint16_t bf_one = f32_to_bf16_rne(1.0f);
    const uint16_t bf_neg2 = f32_to_bf16_rne(-2.0f);
    for (int r = 0; r < 32; ++r) {
        std::memcpy(blk.data() + 4608 + r * 2, &bf_one, 2);
        std::memcpy(blk.data() + 4672 + r * 2, &bf_neg2, 2);
        blk[2 * 32 + r] = 1;       // group 2 -> sc = 1.0
        blk[256 + 2 * 32 + r] = 1; // mn = -2.0
    }
    // c = 70 (group 2), r = 5 (high nibble) -> nib = 6 -> 1.0 * 6 - 2.0 = 4.0
    blk[512 + 70 * 16 + (5 >> 1)] = static_cast<uint8_t>(6U << 4);
    // Row 512 + 32*1 + 5 = 549 -> slice 1, sub_rb = 1, is_gate = true
    const size_t off = q4k_shexp_interleaved_block_offset(17, 1, bpr, 512, /*is_gate=*/true, 2);
    std::memcpy(buf.data() + off, blk.data(), kQ4kBlockBytes);

    std::vector<uint16_t> dst(4 * 4, 0xFFFF);
    dequant_q4k_submatrix_bf16(buf.data(), K, N, 2, 512, /*is_gate=*/true,
                               dst.data(), 4, 17 * 32 + 5, 256 + 70, 1, 1);
    check_true(dst[0] == f32_to_bf16_rne(4.0f), "minicpm_v_4_7_moe interleaved shexp gate Q4_K dequant");

    // 2. Routed-expert vblocks=4 offset + LM-head 2-stream Q8_0 offset.
    check_true(q4k_block_offset(5, 1, 2, 4) == (1 * 2 * 4 + 1 * 4 + 1) * kQ4kBlockBytes,
               "minicpm_v_4_7_moe vblocks=4 offset");
    check_true(q80_lm_head_block_offset(3, 2, 8) == (16 + 4 + 1) * kQ80BlockBytes,
               "minicpm_v_4_7_moe lm_head offset(3,2)");

    // 3. Vision row-major BF16 tile copy with OOB zeroing.
    std::vector<uint16_t> vw(4 * 6);
    for (int i = 0; i < 24; ++i) vw[i] = static_cast<uint16_t>(100 + i);
    std::vector<uint16_t> vout(4 * 4, 0xFFFF);
    copy_vision_row_major_bf16_tile(vw.data(), 4, 6, vout.data(), 4, 2, 4, 3, 4);
    check_true(vout[0] == 100 + 2 * 6 + 4, "minicpm_v_4_7_moe vision tile in-bounds");
    check_true(vout[2] == 0, "minicpm_v_4_7_moe vision tile OOB col zero");
    check_true(vout[8] == 0, "minicpm_v_4_7_moe vision tile OOB row zero");
}

void test_qwen3_6_moe_q4k_and_blocked_vision_tile_scalar() {
    using namespace flm::qwen3_6_moe_aie2;

    // 1. Interleaved shared-expert up/gate Q4_K + vblocks=4 + Q8_0 lm_head offsets.
    constexpr int K = 512;
    constexpr int N = 512;
    const int bpr   = K / kQ4kCols;
    const size_t slice_bytes = static_cast<size_t>(512 / kQ4kRows) * bpr * kQ4kBlockBytes;
    std::vector<uint8_t> buf(2 * slice_bytes, 0);
    std::vector<uint8_t> blk(kQ4kBlockBytes, 0);
    const uint16_t bf_one = f32_to_bf16_rne(1.0f);
    for (int r = 0; r < 32; ++r) {
        std::memcpy(blk.data() + 4608 + r * 2, &bf_one, 2);
        blk[1 * 32 + r] = 2; // group 1 -> sc = 2.0, mn = 0
    }
    // c = 40 (group 1), r = 4 (low nibble) -> nib = 3 -> 2.0 * 3 = 6.0
    blk[512 + 40 * 16 + (4 >> 1)] = 3U;
    const size_t off = q4k_shexp_interleaved_block_offset(2, 1, bpr, 512, /*is_gate=*/false, 2);
    std::memcpy(buf.data() + off, blk.data(), kQ4kBlockBytes);
    std::vector<uint16_t> dst(4 * 4, 0xFFFF);
    dequant_q4k_submatrix_bf16(buf.data(), K, N, 2, 512, /*is_gate=*/false,
                               dst.data(), 4, 2 * 32 + 4, 256 + 40, 1, 1);
    check_true(dst[0] == f32_to_bf16_rne(6.0f), "qwen3_6_moe shexp Q4_K submatrix dequant");
    check_true(q80_lm_head_block_offset(4, 1, 8) == (32 + 2) * kQ80BlockBytes,
               "qwen3_6_moe lm_head Q8_0 offset(4,1)");

    // 2. Vision blocked (tile_n=8, tile_k=16) unpack crossing both tile boundaries + OOB zeroing.
    constexpr int VN = 16, VK = 32, TN = 8, TK = 16;
    std::vector<uint16_t> wb(VN * VK, 0);
    for (int r = 0; r < VN; ++r) {
        for (int c = 0; c < VK; ++c) {
            const uint16_t val = static_cast<uint16_t>((r * 37 + c * 5 + 1) & 0x7FFF);
            wb[(static_cast<size_t>(r / TN) * (VK / TK) + (c / TK)) * TN * TK +
               static_cast<size_t>(r % TN) * TK + (c % TK)] = val;
        }
    }
    std::vector<uint16_t> vout(6 * 8, 0xFFFF);
    unpack_vision_blocked_bf16_tile(wb.data(), VN, VK, TN, TK, vout.data(), 8, 6, 14, 6, 8);
    for (int dr = 0; dr < 6; ++dr) {
        for (int dc = 0; dc < 8; ++dc) {
            const int r = 6 + dr, c = 14 + dc;
            const uint16_t want = static_cast<uint16_t>((r * 37 + c * 5 + 1) & 0x7FFF);
            check_true(vout[static_cast<size_t>(dr) * 8 + dc] == want, "qwen3_6_moe vision blocked tile unpack");
        }
    }
}

void test_qwen4_moe_qmat_and_vision_tile_scalar() {
    using namespace flm::qwen4_moe_aie2;

    // 1. Plain row-major [rb][cb] block offset checks for Q4_K and Q8_0.
    check_true(q4m_block_offset(0, 0, 2, true) == 0, "qwen4_moe q4k offset(0,0)");
    check_true(q4m_block_offset(1, 1, 2, true) == 3 * kQ4kBlockBytes, "qwen4_moe q4k offset(1,1)");
    check_true(q4m_block_offset(1, 0, 2, false) == 2 * kQ80BlockBytes, "qwen4_moe q80 offset(1,0)");

    // 2. Q4_K submatrix dequantization across strided [n0..n0+n_valid) x [k0..k0+k_valid).
    const int K = 512, N = 64, bpr = K / kQCols;
    std::vector<uint8_t> q4k_buf(static_cast<size_t>(N / kQRows) * bpr * kQ4kBlockBytes, 0);
    for (int rb = 0; rb < N / kQRows; ++rb) {
        for (int cb = 0; cb < bpr; ++cb) {
            uint8_t* blk = q4k_buf.data() + q4m_block_offset(rb, cb, bpr, true);
            uint16_t S[kQRows], M[kQRows];
            for (int r = 0; r < kQRows; ++r) {
                S[r] = f32_to_bf16_rne(0.25f * static_cast<float>(1 + ((rb * 3 + r) % 4)));
                M[r] = f32_to_bf16_rne(-0.5f * static_cast<float>(1 + ((cb + r) % 3)));
            }
            std::memcpy(blk + 4608, S, sizeof(S));
            std::memcpy(blk + 4672, M, sizeof(M));
            for (int g = 0; g < kQGroups; ++g) {
                for (int r = 0; r < kQRows; ++r) {
                    blk[g * 32 + r]       = static_cast<uint8_t>(1 + ((g + r) % 5));
                    blk[256 + g * 32 + r] = static_cast<uint8_t>((g * 2 + r) % 4);
                }
            }
            for (int c = 0; c < kQCols; ++c) {
                for (int rp = 0; rp < 16; ++rp) {
                    const uint8_t lo = static_cast<uint8_t>((rb * 5 + cb * 3 + c + 2 * rp) & 0x0F);
                    const uint8_t hi = static_cast<uint8_t>((rb * 5 + cb * 3 + c + 2 * rp + 1) & 0x0F);
                    blk[512 + c * 16 + rp] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    }
    const int n0 = 28, k0 = 250, nv = 10, kv = 14, stride = 16;
    std::vector<uint16_t> out(static_cast<size_t>(nv) * stride, 0xFFFF);
    dequant_q4m_qmat_submatrix_bf16(q4k_buf.data(), K, N, true, out.data(), stride, n0, k0, nv, kv);
    for (int dn = 0; dn < nv; ++dn) {
        const int row = n0 + dn, rb = row / kQRows, r = row % kQRows;
        for (int dk = 0; dk < kv; ++dk) {
            const int col = k0 + dk, cb = col / kQCols, c = col % kQCols, g = c >> 5;
            const float Sr  = bf16_to_f32_scalar(f32_to_bf16_rne(0.25f * static_cast<float>(1 + ((rb * 3 + r) % 4))));
            const float Mr  = bf16_to_f32_scalar(f32_to_bf16_rne(-0.5f * static_cast<float>(1 + ((cb + r) % 3))));
            const float sc  = Sr * static_cast<float>(1 + ((g + r) % 5));
            const float mn  = Mr * static_cast<float>((g * 2 + r) % 4);
            const uint8_t q = static_cast<uint8_t>((rb * 5 + cb * 3 + c + r) & 0x0F);
            const uint16_t want = f32_to_bf16_rne(sc * static_cast<float>(q) + mn);
            check_true(out[static_cast<size_t>(dn) * stride + dk] == want, "qwen4_moe q4k submatrix dequant");
        }
    }

    // 3. Q8_0 submatrix dequantization across strided submatrix.
    std::vector<uint8_t> q80_buf(static_cast<size_t>(N / kQRows) * bpr * kQ80BlockBytes, 0);
    for (int rb = 0; rb < N / kQRows; ++rb) {
        for (int cb = 0; cb < bpr; ++cb) {
            uint8_t* blk = q80_buf.data() + q4m_block_offset(rb, cb, bpr, false);
            for (int g = 0; g < kQGroups; ++g) {
                for (int r = 0; r < kQRows; ++r) {
                    const uint16_t d = f32_to_bf16_rne(0.125f * static_cast<float>(1 + ((rb + cb + g + r) % 7)));
                    std::memcpy(blk + (g * kQRows + r) * sizeof(uint16_t), &d, sizeof(uint16_t));
                }
            }
            auto* qs = reinterpret_cast<int8_t*>(blk + 512);
            for (int c = 0; c < kQCols; ++c) {
                for (int r = 0; r < kQRows; ++r) {
                    qs[c * 32 + r] = static_cast<int8_t>(((rb * 7 + cb * 11 + c + r * 3) % 19) - 9);
                }
            }
        }
    }
    std::fill(out.begin(), out.end(), uint16_t{0xFFFF});
    dequant_q4m_qmat_submatrix_bf16(q80_buf.data(), K, N, false, out.data(), stride, n0, k0, nv, kv);
    for (int dn = 0; dn < nv; ++dn) {
        const int row = n0 + dn, rb = row / kQRows, r = row % kQRows;
        for (int dk = 0; dk < kv; ++dk) {
            const int col = k0 + dk, cb = col / kQCols, c = col % kQCols, g = c >> 5;
            const float d  = bf16_to_f32_scalar(f32_to_bf16_rne(0.125f * static_cast<float>(1 + ((rb + cb + g + r) % 7))));
            const int8_t q = static_cast<int8_t>(((rb * 7 + cb * 11 + c + r * 3) % 19) - 9);
            const uint16_t want = f32_to_bf16_rne(d * static_cast<float>(q));
            check_true(out[static_cast<size_t>(dn) * stride + dk] == want, "qwen4_moe q80 submatrix dequant");
        }
    }

    // 4. Out-of-bounds zero fill guard + Vision blocked (tile_n, tile_k) unpack.
    std::fill(out.begin(), out.end(), uint16_t{0x1234});
    dequant_q4m_qmat_submatrix_bf16(nullptr, K, N, false, out.data(), stride, 0, 0, nv, kv);
    check_true(out[0] == 0 && out[static_cast<size_t>(nv - 1) * stride + kv - 1] == 0, "qwen4_moe null base zero fill");

    const int VN = 16, VK = 32, TN = 8, TK = 16;
    std::vector<uint16_t> wb(static_cast<size_t>(VN) * VK, 0);
    for (int r = 0; r < VN; ++r) {
        for (int c = 0; c < VK; ++c) {
            wb[(static_cast<size_t>(r / TN) * (VK / TK) + (c / TK)) * TN * TK +
               static_cast<size_t>(r % TN) * TK + (c % TK)] =
                static_cast<uint16_t>((r * 29 + c * 7 + 3) & 0x7FFF);
        }
    }
    std::vector<uint16_t> vout(6 * 8, 0xFFFF);
    unpack_vision_blocked_bf16_tile(wb.data(), VN, VK, TN, TK, vout.data(), 8, 6, 12, 6, 8);
    for (int dr = 0; dr < 6; ++dr) {
        for (int dc = 0; dc < 8; ++dc) {
            const uint16_t want = static_cast<uint16_t>(((6 + dr) * 29 + (12 + dc) * 7 + 3) & 0x7FFF);
            check_true(vout[static_cast<size_t>(dr) * 8 + dc] == want, "qwen4_moe vision blocked tile unpack");
        }
    }
}

void test_gpt_oss_q41_mxfp4_and_swiglu_scalar() {
    using namespace flm::gpt_oss_aie2;

    // 1. Q4_1 32x128 vblocks=4 & vblocks=2 block offsets + submatrix dequant.
    check_true(q41_block_offset(0, 0, 2, 4) == 0, "gpt_oss q41 offset(0,0)");
    check_true(q41_block_offset(1, 0, 2, 4) == 1 * kQBlockBytes, "gpt_oss q41 offset(1,0) vb=4");
    check_true(q41_block_offset(0, 1, 2, 4) == 4 * kQBlockBytes, "gpt_oss q41 offset(0,1) vb=4");
    check_true(q41_block_offset(2, 0, 2, 2) == 4 * kQBlockBytes, "gpt_oss q41 offset(2,0) vb=2");

    const int K = 256, N = 128, bpr = K / kQCols;
    std::vector<uint8_t> q41_buf(static_cast<size_t>(N / kQRows) * bpr * kQBlockBytes, 0);
    for (int rb = 0; rb < N / kQRows; ++rb) {
        for (int cb = 0; cb < bpr; ++cb) {
            uint8_t* blk = q41_buf.data() + q41_block_offset(rb, cb, bpr, 4);
            for (int g = 0; g < kQGroups; ++g) {
                for (int r = 0; r < kQRows; ++r) {
                    const uint16_t d = f32_to_bf16_rne(0.25f * static_cast<float>(1 + ((rb + cb + g + r) % 4)));
                    const uint16_t m = f32_to_bf16_rne(-0.5f * static_cast<float>((rb + g + r) % 3));
                    std::memcpy(blk + (g * kQRows + r) * sizeof(uint16_t), &d, sizeof(uint16_t));
                    std::memcpy(blk + 256 + (g * kQRows + r) * sizeof(uint16_t), &m, sizeof(uint16_t));
                }
            }
            uint8_t* qs = blk + 512;
            for (int c = 0; c < kQCols; ++c) {
                for (int plane = 0; plane < 2; ++plane) {
                    for (int rp = 0; rp < 8; ++rp) {
                        const int r0 = plane * 16 + 2 * rp;
                        const int r1 = r0 + 1;
                        const uint8_t lo = static_cast<uint8_t>((rb * 3 + cb * 5 + c + r0) & 0x0F);
                        const uint8_t hi = static_cast<uint8_t>((rb * 3 + cb * 5 + c + r1) & 0x0F);
                        qs[(plane * kQCols + c) * 8 + rp] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
            }
        }
    }
    const int n0 = 14, k0 = 122, nv = 22, kv = 12, stride = 16;
    std::vector<uint16_t> out(static_cast<size_t>(nv) * stride, 0xFFFF);
    dequant_q41_32x128_submatrix_bf16(q41_buf.data(), K, N, 4, out.data(), stride, n0, k0, nv, kv);
    for (int dn = 0; dn < nv; ++dn) {
        const int row = n0 + dn, rb = row / kQRows, r = row % kQRows;
        for (int dk = 0; dk < kv; ++dk) {
            const int col = k0 + dk, cb = col / kQCols, c = col % kQCols, g = c >> 5;
            const float d  = bf16_to_f32_scalar(f32_to_bf16_rne(0.25f * static_cast<float>(1 + ((rb + cb + g + r) % 4))));
            const float m  = bf16_to_f32_scalar(f32_to_bf16_rne(-0.5f * static_cast<float>((rb + g + r) % 3)));
            const uint8_t q = static_cast<uint8_t>((rb * 3 + cb * 5 + c + r) & 0x0F);
            const uint16_t want = f32_to_bf16_rne(d * static_cast<float>(q) + m);
            check_true(out[static_cast<size_t>(dn) * stride + dk] == want, "gpt_oss q41 32x128 dequant");
        }
    }

    // 2. MXFP4 UE8M0 half-scale + interleaved gate/up/down expert layout + submatrix dequant.
    check_true(std::fabs(mxfp4_scale_half_f32(128) - 1.0f) < 1e-6f, "gpt_oss mxfp4 scale s=128 -> 1.0");
    check_true(std::fabs(mxfp4_scale_half_f32(127) - 0.5f) < 1e-6f, "gpt_oss mxfp4 scale s=127 -> 0.5");
    check_true(std::fabs(mxfp4_scale_half_f32(130) - 4.0f) < 1e-6f, "gpt_oss mxfp4 scale s=130 -> 4.0");
    check_true(mxfp4_scale_half_f32(0) > 0.0f && mxfp4_scale_half_f32(1) == 2.0f * mxfp4_scale_half_f32(0),
               "gpt_oss mxfp4 subnormal scales s=0,1");

    const int n_exp = 2, nrb = N / kQRows;
    const size_t total_blks = static_cast<size_t>(n_exp) * 3 * nrb * bpr;
    std::vector<uint8_t> mx_buf(total_blks * kQBlockBytes, 0);
    for (int e = 0; e < n_exp; ++e) {
        for (int pk = 0; pk < 3; ++pk) {
            for (int rb = 0; rb < nrb; ++rb) {
                for (int cb = 0; cb < bpr; ++cb) {
                    uint8_t* blk = mx_buf.data() + mxfp4_expert_block_offset(e, pk, rb, cb, bpr, nrb);
                    for (int g = 0; g < kQGroups; ++g) {
                        for (int r = 0; r < kQRows; ++r) {
                            blk[g * kQRows + r] = static_cast<uint8_t>(125 + ((e + pk + rb + cb + g + r) % 6));
                        }
                    }
                    uint8_t* qs = blk + 512;
                    for (int bc = 0; bc < 64; ++bc) {
                        for (int plane = 0; plane < 2; ++plane) {
                            uint8_t* p16 = qs + (plane * 64 + bc) * 16;
                            for (int rp = 0; rp < 8; ++rp) {
                                const int r0 = plane * 16 + 2 * rp;
                                const int r1 = r0 + 1;
                                const uint8_t e0 = static_cast<uint8_t>((e + pk + rb + cb + 2 * bc + r0) & 0x0F);
                                const uint8_t e1 = static_cast<uint8_t>((e + pk + rb + cb + 2 * bc + r1) & 0x0F);
                                const uint8_t o0 = static_cast<uint8_t>((e + pk + rb + cb + 2 * bc + 1 + r0) & 0x0F);
                                const uint8_t o1 = static_cast<uint8_t>((e + pk + rb + cb + 2 * bc + 1 + r1) & 0x0F);
                                p16[rp]     = static_cast<uint8_t>(e0 | (e1 << 4));
                                p16[8 + rp] = static_cast<uint8_t>(o0 | (o1 << 4));
                            }
                        }
                    }
                }
            }
        }
    }
    for (int pk = 0; pk < 3; ++pk) {
        std::fill(out.begin(), out.end(), uint16_t{0xFFFF});
        dequant_mxfp4_32x128_submatrix_bf16(mx_buf.data(), 1, pk, K, N, out.data(), stride, n0, k0, nv, kv);
        for (int dn = 0; dn < nv; ++dn) {
            const int row = n0 + dn, rb = row / kQRows, r = row % kQRows;
            for (int dk = 0; dk < kv; ++dk) {
                const int col = k0 + dk, cb = col / kQCols, c = col % kQCols, g = c >> 5;
                const uint8_t s   = static_cast<uint8_t>(125 + ((1 + pk + rb + cb + g + r) % 6));
                const uint8_t nib = static_cast<uint8_t>((1 + pk + rb + cb + c + r) & 0x0F);
                const uint16_t want = f32_to_bf16_rne(kMxfp4Lut2x[nib] * mxfp4_scale_half_f32(s));
                check_true(out[static_cast<size_t>(dn) * stride + dk] == want, "gpt_oss mxfp4 expert submatrix dequant");
            }
        }
    }

    // 3. GPT-OSS clamped QuickGELU-GLU activation check.
    const float sw_clamp = gpt_oss_swiglu_scalar(20.0f, 15.0f);
    const float sw_want  = (7.0f / (1.0f + std::exp(-1.702f * 7.0f))) * 8.0f;
    check_true(std::fabs(sw_clamp - sw_want) < 1e-4f, "gpt_oss swiglu upper clamp");
    const float sw_neg_u = gpt_oss_swiglu_scalar(1.0f, -20.0f);
    const float sw_neg_w = (1.0f / (1.0f + std::exp(-1.702f))) * (-6.0f);
    check_true(std::fabs(sw_neg_u - sw_neg_w) < 1e-4f, "gpt_oss swiglu up lower clamp");
}

void test_d1_bfp16_w16_q4k_and_attn_masks_scalar() {
    using namespace flm::d1_aie2;

    // 1. BFP16 block scale edge cases (zero < 6, subnormal == 6, normal >= 7) and round-trip unpack.
    check_true(bfp16_scale(0) == 0.0f && bfp16_scale(5) == 0.0f, "d1 bfp16_scale < 6 is zero");
    check_true(bfp16_scale(6) > 0.0f && bfp16_scale(6) == std::bit_cast<float>(0x00400000U),
               "d1 bfp16_scale == 6 is exact 2^-127 subnormal");
    check_true(bfp16_scale(133) == 1.0f, "d1 bfp16_scale(133) == 1.0");
    {
        uint8_t blk[9] = {127, 64, static_cast<uint8_t>(-32), 0, 96, 16, static_cast<uint8_t>(-64), 127, static_cast<uint8_t>(-128)};
        float vals[8];
        unpack_bfp16_block8(blk, vals);
        check_true(std::fabs(vals[0] - 1.0f) < 1e-6f, "d1 bfp16 unpack +1.0");
        check_true(std::fabs(vals[1] - (-0.5f)) < 1e-6f, "d1 bfp16 unpack -0.5");
        check_true(std::fabs(vals[3] - 1.5f) < 1e-6f, "d1 bfp16 unpack +1.5");
        check_true(std::fabs(vals[7] - (-2.0f)) < 1e-6f, "d1 bfp16 unpack -2.0");
    }

    // 2. BFP16 x unpack (pack_group inverse) + w16 plain/GLU/bias unpack.
    constexpr uint32_t Din = 256, Dout = 128;
    std::vector<uint8_t> x_packed(8 * (Din / 8) * kBfpTileBytes, 0);
    {
        // Row r=5, col group kt=3 (cols 24..31): exponent 133 (scale 1.0), mantissa 7 at c=2 -> col 26 = 7.0f
        uint8_t* blk = x_packed.data() + 3 * kBfpTileBytes + 5 * 9;
        blk[0] = 133;
        blk[1 + 2] = 7;
    }
    std::vector<uint16_t> x_out(8 * Din, 0xFFFF);
    unpack_x_bfp16_rows_bf16(x_packed.data(), 8, Din, x_out.data());
    check_true(x_out[5 * Din + 26] == f32_to_bf16(7.0f), "d1 unpack_x_bfp16_rows_bf16 exact value");
    check_true(x_out[5 * Din + 25] == 0, "d1 unpack_x_bfp16_rows_bf16 zero lane");

    // w16 plain + bias extraction: place row 77 (p=0, b=2, j=1, r=5), col 147 (s=0, kh=1, kt=2, c=3) = -3.5f
    std::vector<uint8_t> w16(static_cast<size_t>(Dout / 128) * (Din / 256) * 2 * kW16HalfBytes, 0);
    {
        uint8_t* h = w16.data() + 1 * kW16HalfBytes;  // p=0, s=0, kh=1
        uint8_t* blk = h + (2 * 16 + 2) * 4 * kBfpTileBytes + 1 * kBfpTileBytes + 5 * 9;
        blk[0] = 132;  // scale = 0.5
        blk[1 + 3] = static_cast<uint8_t>(-7);  // -3.5f
        // Bias at s=0, kh=0 for row 77
        uint16_t* bh = reinterpret_cast<uint16_t*>(w16.data() + 4 * 16 * 4 * kBfpTileBytes);
        bh[77] = f32_to_bf16(1.25f);
    }
    std::vector<uint16_t> w_sub(4 * 16, 0xFFFF);
    unpack_w16_submatrix_bf16(w16.data(), Din, w_sub.data(), 16, 76, 140, 4, 16, 0);
    check_true(w_sub[1 * 16 + 7] == f32_to_bf16(-3.5f), "d1 unpack_w16_submatrix_bf16 plain");
    std::vector<float> bias(Dout, 0.0f);
    check_true(extract_w16_bias_f32(w16.data(), Din, Dout, bias.data()), "d1 extract_w16_bias_f32 nonzero");
    check_true(std::fabs(bias[77] - 1.25f) < 1e-6f, "d1 extract_w16_bias_f32 value");

    // Verify w16_glu_packed_row is exact inverse of d1_acc16::glu_row over 0..1023
    for (uint32_t ch = 0; ch < 1024; ++ch) {
        for (int g = 0; g < 2; ++g) {
            const uint32_t pr = w16_glu_packed_row(ch, g == 1);
            const uint32_t grp = pr / 128U, s = grp / 8U, c = grp % 8U, i = pr % 128U;
            check_true((i >= 64U) == (g == 1) && (512U * s + 64U * c + (i % 64U)) == ch,
                       "d1 w16_glu_packed_row inverse");
        }
    }

    // 3. Q4_K reordered plain + GLU up/gate dequant.
    constexpr uint32_t QN = 1024, QK = 256;
    std::vector<uint8_t> w_q4k((QN / 32) * (QK / 256) * kQ4kBlockBytes, 0);
    {
        // Place gate channel 7 (raw_row = 512 + 7 = 519 => rb=16, r=7), col 13: q=5, s8=2, S=0.5, m8=1, negM=-1.0 => 4.0f
        const uint32_t raw_row = q4k_glu_raw_row(7, true);
        check_true(raw_row == 519U, "d1 q4k_glu_raw_row gate channel 7");
        uint8_t* blk = w_q4k.data() + q4k_reordered_block_offset(static_cast<int>(raw_row / 32), 0, 1);
        const int r = static_cast<int>(raw_row % 32);
        blk[0 * 32 + r] = 2;
        blk[256 + 0 * 32 + r] = 1;
        const uint16_t S = f32_to_bf16(0.5f);
        const uint16_t M = f32_to_bf16(-1.0f);
        std::memcpy(blk + 4608 + r * 2, &S, 2);
        std::memcpy(blk + 4672 + r * 2, &M, 2);
        blk[512 + 13 * 16 + (r >> 1)] = static_cast<uint8_t>(5U << ((r & 1) << 2));
    }
    std::vector<uint16_t> q_sub(4 * 8, 0xFFFF);
    dequant_q4k_reordered_submatrix_bf16(w_q4k.data(), QK, q_sub.data(), 8, 6, 10, 4, 8, 2);
    check_true(q_sub[1 * 8 + 3] == f32_to_bf16(4.0f), "d1 dequant_q4k_reordered_submatrix_bf16 GLU gate");

    // 4. Attention mask predicates across all 4 modes + scalar attention sanity.
    {
        AttnMask swa{};
        swa.n = 6; swa.sliding = true; swa.window = 3;
        check_true(d1_attn_allows(4, 2, swa) && d1_attn_allows(4, 4, swa) && !d1_attn_allows(4, 1, swa) && !d1_attn_allows(4, 5, swa),
                   "d1 sliding window mask");

        AttnMask bidir{};
        bidir.n = 5; bidir.has_set = true; bidir.ng = 0; bidir.e[0] = 5;
        check_true(d1_attn_allows(0, 4, bidir) && d1_attn_allows(7, 4, bidir) && !d1_attn_allows(0, 5, bidir),
                   "d1 vision bidirectional mask");

        // Set mask: state [0,2), q1 [2,4), q2 [4,6)
        AttnMask setm{};
        setm.n = 6; setm.has_set = true; setm.tree = false; setm.ng = 2;
        setm.e[0] = 2; setm.e[1] = 4; setm.e[2] = 6;
        check_true(d1_attn_allows(0, 5, setm) && d1_attn_allows(2, 1, setm) && d1_attn_allows(2, 3, setm) &&
                   !d1_attn_allows(2, 4, setm) && !d1_attn_allows(4, 2, setm) && d1_attn_allows(4, 5, setm),
                   "d1 set mask semantics");

        // Tree mask: causal trunk [0,2), causal branches q1 [2,4), q2 [4,6)
        AttnMask treem = setm;
        treem.tree = true;
        check_true(d1_attn_allows(0, 0, treem) && !d1_attn_allows(0, 1, treem) &&
                   d1_attn_allows(2, 1, treem) && !d1_attn_allows(2, 3, treem) &&
                   d1_attn_allows(3, 2, treem) && d1_attn_allows(5, 1, treem) &&
                   !d1_attn_allows(5, 3, treem) && d1_attn_allows(5, 4, treem),
                   "d1 tree mask semantics");

        // Scalar attention output check with tree mask: query 4 (branch 2 start) sees trunk [0,1] + self 4, NOT branch 1 [2,3].
        std::vector<uint16_t> q(6 * 16 * 128, 0), k(6 * 4 * 128, 0), v(6 * 4 * 128, 0), o(6 * 16 * 128, 0xFFFF);
        // Set huge K[3] (branch 1, masked out for q=4) with V[3]=99.0, and uniform K[0,1,4]=0 with V[0]=1, V[1]=2, V[4]=3 -> avg = 2.0f
        k[3 * 4 * 128 + 0] = f32_to_bf16(100.0f);
        q[4 * 16 * 128 + 0] = f32_to_bf16(1.0f);
        v[0 * 4 * 128 + 0] = f32_to_bf16(1.0f);
        v[1 * 4 * 128 + 0] = f32_to_bf16(2.0f);
        v[3 * 4 * 128 + 0] = f32_to_bf16(99.0f);
        v[4 * 4 * 128 + 0] = f32_to_bf16(3.0f);
        d1_attention_scalar(o.data(), q.data(), k.data(), v.data(), 6, 6, treem);
        check_true(std::fabs(bf16_to_f32(o[4 * 16 * 128 + 0]) - 2.0f) < 1e-2f, "d1 tree attention masks sibling branch");

        // Bitwise IEEE-754 finiteness guard immune to -ffast-math / -ffinite-math-only.
        check_true(d1_is_finite_f32(0.0f) && d1_is_finite_f32(-3.4e38f), "d1_is_finite_f32 accepts finite floats");
        check_true(!d1_is_finite_f32(std::bit_cast<float>(0x7FC00000U)), "d1_is_finite_f32 rejects qNaN");
        check_true(!d1_is_finite_f32(std::bit_cast<float>(0x7F800000U)), "d1_is_finite_f32 rejects +Inf");
        check_true(!d1_is_finite_f32(std::bit_cast<float>(0xFF800000U)), "d1_is_finite_f32 rejects -Inf");

        // Non-finite score in an allowed key must zero the head output cleanly instead of propagating NaN.
        std::vector<uint16_t> q_nan = q, k_nan = k, o_nan(6 * 16 * 128, 0xFFFF);
        k_nan[0 * 4 * 128 + 0] = 0x7FC0u;
        q_nan[4 * 16 * 128 + 0] = f32_to_bf16(1.0f);
        d1_attention_scalar(o_nan.data(), q_nan.data(), k_nan.data(), v.data(), 6, 6, treem);
        check_true(o_nan[4 * 16 * 128 + 0] == 0u, "d1_attention_scalar zeroes output on non-finite score");
    }

    // 5. Tanh-GELU check (SigLIP2 V_FC1).
    check_true(std::fabs(gelu_tanh_f32(0.0f)) < 1e-6f, "d1 gelu_tanh(0) == 0");
    check_true(std::fabs(gelu_tanh_f32(1.0f) - 0.841192f) < 1e-4f, "d1 gelu_tanh(1.0)");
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

void test_gemma4e_dflash_swa_and_mtp_ops_scalar() {
    using namespace flm::gemma4e_dflash_aie2;

    // 1. Linear SWA window indexing vs ring SWA vs global attention.
    check_true(swa_kv_row_index(1234, 0, 512) == 1234, "gemma4e_dflash global row index");
    check_true(swa_kv_row_index(1050, 512, 512) == 538, "gemma4e_dflash linear SWA row index");
    check_true(swa_kv_row_index(512, 512, 512) == 0, "gemma4e_dflash linear SWA base row");
    check_true(swa_kv_row_index(1050, 512, -1) == 26, "gemma4e_dflash ring SWA fallback");

    // 2. MTP base_head_norm (RMSNorm eps=1e-6 * final_norm).
    {
        const uint16_t x[4] = {
            scalar_f32_to_bf16(3.0f), scalar_f32_to_bf16(4.0f),
            scalar_f32_to_bf16(0.0f), scalar_f32_to_bf16(0.0f)};
        const uint16_t w[4] = {
            scalar_f32_to_bf16(1.0f), scalar_f32_to_bf16(2.0f),
            scalar_f32_to_bf16(1.0f), scalar_f32_to_bf16(1.0f)};
        uint16_t out[4] = {};
        mtp_base_head_norm_scalar(x, w, out, 4);
        // rms = sqrt((9+16)/4 + 1e-6) = 2.5 -> x0*w0/rms = 1.2, x1*w1/rms = 3.2
        check_true(std::fabs(scalar_bf16_to_f32(out[0]) - 1.2f) < 0.02f, "gemma4e_dflash mtp base_head_norm[0]");
        check_true(std::fabs(scalar_bf16_to_f32(out[1]) - 3.2f) < 0.03f, "gemma4e_dflash mtp base_head_norm[1]");
        check_true(scalar_bf16_to_f32(out[2]) == 0.0f && scalar_bf16_to_f32(out[3]) == 0.0f,
                   "gemma4e_dflash mtp base_head_norm zeros");
    }

    // 3. MTP half-split RoPE across 2 heads (dim=4, half=2: lane 0 rotated 90 deg, lane 1 identity 0 deg).
    {
        const uint16_t q_in[8] = {
            scalar_f32_to_bf16(2.0f), scalar_f32_to_bf16(5.0f),
            scalar_f32_to_bf16(3.0f), scalar_f32_to_bf16(7.0f),
            scalar_f32_to_bf16(-1.0f), scalar_f32_to_bf16(4.0f),
            scalar_f32_to_bf16(6.0f), scalar_f32_to_bf16(-2.0f)};
        const uint16_t cs[4] = {
            scalar_f32_to_bf16(0.0f), scalar_f32_to_bf16(1.0f),  // cos
            scalar_f32_to_bf16(1.0f), scalar_f32_to_bf16(0.0f)}; // sin
        uint16_t q_out[8] = {};
        mtp_apply_rope_scalar(q_in, cs, q_out, 8, 4);
        // Head 0: lane0 (2,3)->(-3,2); lane1 (5,7)->(5,7)
        check_true(std::fabs(scalar_bf16_to_f32(q_out[0]) - (-3.0f)) < 1e-3f, "gemma4e_dflash mtp rope h0 l0");
        check_true(std::fabs(scalar_bf16_to_f32(q_out[1]) - 5.0f) < 1e-3f, "gemma4e_dflash mtp rope h0 l1");
        check_true(std::fabs(scalar_bf16_to_f32(q_out[2]) - 2.0f) < 1e-3f, "gemma4e_dflash mtp rope h0 r0");
        check_true(std::fabs(scalar_bf16_to_f32(q_out[3]) - 7.0f) < 1e-3f, "gemma4e_dflash mtp rope h0 r1");
        // Head 1: lane0 (-1,6)->(-6,-1); lane1 (4,-2)->(4,-2)
        check_true(std::fabs(scalar_bf16_to_f32(q_out[4]) - (-6.0f)) < 1e-3f, "gemma4e_dflash mtp rope h1 l0");
        check_true(std::fabs(scalar_bf16_to_f32(q_out[5]) - 4.0f) < 1e-3f, "gemma4e_dflash mtp rope h1 l1");
        check_true(std::fabs(scalar_bf16_to_f32(q_out[6]) - (-1.0f)) < 1e-3f, "gemma4e_dflash mtp rope h1 r0");
        check_true(std::fabs(scalar_bf16_to_f32(q_out[7]) - (-2.0f)) < 1e-3f, "gemma4e_dflash mtp rope h1 r1");
    }

    // 4. MTP gelu_mul parity.
    {
        const uint16_t g[2] = {scalar_f32_to_bf16(0.0f), scalar_f32_to_bf16(1.0f)};
        const uint16_t u[2] = {scalar_f32_to_bf16(3.0f), scalar_f32_to_bf16(2.0f)};
        uint16_t o[2] = {};
        mtp_gelu_mul_scalar(g, u, o, 2);
        check_true(scalar_bf16_to_f32(o[0]) == 0.0f, "gemma4e_dflash mtp gelu_mul(0)");
        check_true(std::fabs(scalar_bf16_to_f32(o[1]) - (0.841192f * 2.0f)) < 0.02f, "gemma4e_dflash mtp gelu_mul(1)");
    }

    // 5. MTP 4-head GQA 2:1 attention with wrap-around first_slot + empty-KV guard.
    {
        constexpr uint32_t cap = 4;
        constexpr uint32_t d = 2;
        constexpr uint64_t v_off = cap * 2 * d;
        std::vector<uint16_t> kv(2 * v_off, 0);
        // Active tokens: tok=0 -> slot 3, tok=1 -> slot 0 (first_slot=3, valid_length=2).
        // kvhead 0: slot 3 K=(10,0), V=(1,2); slot 0 K=(0,10), V=(3,4).
        // kvhead 1: slot 3 K=(0,10), V=(5,6); slot 0 K=(10,0), V=(7,8).
        auto set_kv = [&](uint64_t base, uint32_t slot, uint32_t kvh, float a, float b) {
            kv[base + (slot * 2 + kvh) * d + 0] = scalar_f32_to_bf16(a);
            kv[base + (slot * 2 + kvh) * d + 1] = scalar_f32_to_bf16(b);
        };
        set_kv(0, 3, 0, 10.0f, 0.0f);
        set_kv(v_off, 3, 0, 1.0f, 2.0f);
        set_kv(0, 0, 0, 0.0f, 10.0f);
        set_kv(v_off, 0, 0, 3.0f, 4.0f);
        set_kv(0, 3, 1, 0.0f, 10.0f);
        set_kv(v_off, 3, 1, 5.0f, 6.0f);
        set_kv(0, 0, 1, 10.0f, 0.0f);
        set_kv(v_off, 0, 1, 7.0f, 8.0f);

        // Q heads: h0=(1,0)->kvh0 slot3 V=(1,2); h1=(0,1)->kvh0 slot0 V=(3,4);
        //          h2=(0,1)->kvh1 slot3 V=(5,6); h3=(1,0)->kvh1 slot0 V=(7,8).
        const uint16_t q[8] = {
            scalar_f32_to_bf16(1.0f), scalar_f32_to_bf16(0.0f),
            scalar_f32_to_bf16(0.0f), scalar_f32_to_bf16(1.0f),
            scalar_f32_to_bf16(0.0f), scalar_f32_to_bf16(1.0f),
            scalar_f32_to_bf16(1.0f), scalar_f32_to_bf16(0.0f)};
        uint16_t out[8] = {};
        mtp_attention_scalar(q, kv.data(), v_off, cap, 2, d, 3, out);
        const float want[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        for (int i = 0; i < 8; ++i) {
            check_true(std::fabs(scalar_bf16_to_f32(out[i]) - want[i]) < 0.02f, "gemma4e_dflash mtp attention GQA");
        }
        uint16_t empty_out[8];
        for (int i = 0; i < 8; ++i) empty_out[i] = 0xBEEF;
        mtp_attention_scalar(q, kv.data(), v_off, cap, 0, d, 0, empty_out);
        for (int i = 0; i < 8; ++i) {
            check_true(empty_out[i] == 0, "gemma4e_dflash mtp attention empty KV zeroed");
        }
    }
}

}  // namespace

int main() {
    test_parakeet_tile_unpack_scalar();
    test_gemma_vision_tile_unpack_scalar();
    test_qwen3_asr_q8_0_dequant_scalar();
    test_hunyuan_q4k_and_rope_qk_rms_scalar();
    test_qwen2vl_window_rope_and_mrope_scalar();
    test_qwen3vl_tile_mrope_and_deepstack_scalar();
    test_minicpm_ocr_dequant_and_vision_copy_scalar();
    test_minicpm_v_dequant_and_vision_copy_scalar();
    test_minicpm_v_bf16_unpack_scalar();
    test_minicpm_v_q80_dequant_scalar();
    test_qwen3_5vl_dequant_and_vision_unpack_scalar();
    test_d1o_bfp16_and_exact_split_scalar();
    test_d3_q4k_and_vision_unpack_scalar();
    test_gemma4_12b_q40_q80_and_softcap_scalar();
    test_gemma4e_blocked_tile_pos_and_postop_scalar();
    test_gemma4e_dflash_swa_and_mtp_ops_scalar();
    test_qwen3_8mtp_q4nx_dequant_and_vision_postop_scalar();
    test_hy_mem_q4k_relayout_expert_channels_and_lm_head_scalar();
    test_inkling2_qmat_vision_tile_and_situ_scalar();
    test_minicpm5_moe_q4k_relayout_expert_channels_and_lm_head_scalar();
    test_minicpm_v_4_7_moe_q4k_shexp_interleaved_and_vision_scalar();
    test_qwen3_6_moe_q4k_and_blocked_vision_tile_scalar();
    test_qwen4_moe_qmat_and_vision_tile_scalar();
    test_gpt_oss_q41_mxfp4_and_swiglu_scalar();
    test_d1_bfp16_w16_q4k_and_attn_masks_scalar();
    if (g_failures != 0) {
        std::cerr << g_failures << " scalar test(s) failed\n";
        return EXIT_FAILURE;
    }
    if (!host_has_avx512()) {
        std::cout << "test_aie2_asr_hooks: scalar checks passed; AVX-512 not supported on this host CPU (runtime AVX-512 checks skipped)\n";
        return EXIT_SUCCESS;
    }
    return run_avx512_helper_process();
}
