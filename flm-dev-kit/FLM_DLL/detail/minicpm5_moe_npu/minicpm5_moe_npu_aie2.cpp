// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM + AVX-512 Q4_K/Q8_0 hybrid adapter for minicpm5_moe_npu.

#include "minicpm5_moe_npu_aie2.hpp"

#include "modules/aie2_q4mv_cache.hpp"
#include "npu_utils/npu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

std::mutex g_minicpm5_moe_aie2_bridge_mtx;
flm::minicpm5_moe_aie2::Aie2Bridge* g_minicpm5_moe_aie2_active_bridge = nullptr;

#if defined(__AVX512F__)
inline __m512 load_bf16_16(const uint16_t* p) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}
#endif

void host_minicpm5_q4k_mm(uint16_t* y_bf16,
                          const uint8_t* base,
                          int K,
                          int N,
                          bool is_expert_channels,
                          bool relaid,
                          size_t channel_bytes,
                          size_t part_offset,
                          const uint16_t* x_bf16,
                          int L) {
    using namespace flm::minicpm5_moe_aie2;
    constexpr int kMaxLBatch = 8;

    const int nrb = N / kQ4kRows;
    const int bpr = K / kQ4kCols;

    const size_t x_cnt = static_cast<size_t>(L) * K;
    static thread_local std::vector<float> xf;
    if (xf.size() < x_cnt) xf.resize(x_cnt);
    size_t xi = 0;
#if defined(__AVX512F__)
    for (; xi + 16 <= x_cnt; xi += 16) {
        const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bf16 + xi));
        _mm512_storeu_ps(xf.data() + xi, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16)));
    }
#endif
    for (; xi < x_cnt; ++xi) {
        xf[xi] = bf16_to_f32_scalar(x_bf16[xi]);
    }

    for (int l0 = 0; l0 < L; l0 += kMaxLBatch) {
        const int lb = std::min(kMaxLBatch, L - l0);

#if defined(__AVX512F__)
        const __m512i kMaskLo = _mm512_set1_epi32(0x0F);

#pragma omp parallel for schedule(static)
        for (int rb = 0; rb < nrb; ++rb) {
            __m512 acc_e[kMaxLBatch];
            __m512 acc_o[kMaxLBatch];
            for (int l = 0; l < lb; ++l) {
                acc_e[l] = _mm512_setzero_ps();
                acc_o[l] = _mm512_setzero_ps();
            }

            alignas(64) uint8_t plain[kQ4kBlockBytes];
            alignas(64) float sc_e_buf[kQ4kGroups][16];
            alignas(64) float sc_o_buf[kQ4kGroups][16];
            alignas(64) float mn_e_buf[kQ4kGroups][16];
            alignas(64) float mn_o_buf[kQ4kGroups][16];

            for (int cb = 0; cb < bpr; ++cb) {
                const uint8_t* blk =
                    base + minicpm5_q4k_block_offset(rb, cb, bpr, is_expert_channels, channel_bytes, part_offset);
                if (relaid) {
                    unrelayout_q4k_block(plain, blk);
                    blk = plain;
                }

                const uint8_t* s8 = blk;
                const uint8_t* m8 = blk + 256;
                const uint8_t* qs = blk + 512;
                const auto* S = reinterpret_cast<const uint16_t*>(blk + 4608);
                const auto* M = reinterpret_cast<const uint16_t*>(blk + 4672);

                float Sf[32], Mf[32];
                for (int r = 0; r < 32; ++r) {
                    Sf[r] = bf16_to_f32_scalar(S[r]);
                    Mf[r] = bf16_to_f32_scalar(M[r]);
                }
                for (int g = 0; g < kQ4kGroups; ++g) {
                    for (int rp = 0; rp < 16; ++rp) {
                        const int r0 = 2 * rp;
                        const int r1 = r0 + 1;
                        sc_e_buf[g][rp] = Sf[r0] * static_cast<float>(s8[g * 32 + r0]);
                        sc_o_buf[g][rp] = Sf[r1] * static_cast<float>(s8[g * 32 + r1]);
                        mn_e_buf[g][rp] = Mf[r0] * static_cast<float>(m8[g * 32 + r0]);
                        mn_o_buf[g][rp] = Mf[r1] * static_cast<float>(m8[g * 32 + r1]);
                    }
                }

                for (int g = 0; g < kQ4kGroups; ++g) {
                    const __m512 sc_e = _mm512_load_ps(sc_e_buf[g]);
                    const __m512 sc_o = _mm512_load_ps(sc_o_buf[g]);
                    const __m512 mn_e = _mm512_load_ps(mn_e_buf[g]);
                    const __m512 mn_o = _mm512_load_ps(mn_o_buf[g]);
                    const int c_base  = g * 32;
                    for (int ci = 0; ci < 32; ++ci) {
                        const int col = cb * kQ4kCols + c_base + ci;
                        const uint8_t* qc = qs + (c_base + ci) * 16;
                        const __m512i bytes =
                            _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qc)));
                        const __m512i q_lo = _mm512_and_si512(bytes, kMaskLo);
                        const __m512i q_hi = _mm512_srli_epi32(bytes, 4);
                        const __m512 w_e = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q_lo), sc_e, mn_e);
                        const __m512 w_o = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q_hi), sc_o, mn_o);
                        for (int l = 0; l < lb; ++l) {
                            const __m512 xv = _mm512_set1_ps(xf[static_cast<size_t>(l0 + l) * K + col]);
                            acc_e[l] = _mm512_fmadd_ps(w_e, xv, acc_e[l]);
                            acc_o[l] = _mm512_fmadd_ps(w_o, xv, acc_o[l]);
                        }
                    }
                }
            }

            alignas(64) float ev[16];
            alignas(64) float od[16];
            for (int l = 0; l < lb; ++l) {
                _mm512_store_ps(ev, acc_e[l]);
                _mm512_store_ps(od, acc_o[l]);
                uint16_t* dst = y_bf16 + static_cast<size_t>(l0 + l) * N + rb * kQ4kRows;
                for (int rp = 0; rp < 16; ++rp) {
                    dst[2 * rp]     = f32_to_bf16_rne(ev[rp]);
                    dst[2 * rp + 1] = f32_to_bf16_rne(od[rp]);
                }
            }
        }
#else
#pragma omp parallel for schedule(static)
        for (int rb = 0; rb < nrb; ++rb) {
            std::vector<uint16_t> tile(static_cast<size_t>(kQ4kRows) * kQ4kCols);
            float acc[kMaxLBatch][kQ4kRows];
            std::memset(acc, 0, sizeof(acc));
            for (int cb = 0; cb < bpr; ++cb) {
                dequant_minicpm5_q4k_submatrix_bf16(
                    base, K, N, is_expert_channels, relaid, channel_bytes, part_offset,
                    tile.data(), kQ4kCols, rb * kQ4kRows, cb * kQ4kCols, kQ4kRows, kQ4kCols);
                for (int l = 0; l < lb; ++l) {
                    const float* xl = xf.data() + static_cast<size_t>(l0 + l) * K + cb * kQ4kCols;
                    for (int r = 0; r < kQ4kRows; ++r) {
                        const uint16_t* wr = tile.data() + r * kQ4kCols;
                        float s = acc[l][r];
                        for (int c = 0; c < kQ4kCols; ++c) {
                            s += bf16_to_f32_scalar(wr[c]) * xl[c];
                        }
                        acc[l][r] = s;
                    }
                }
            }
            for (int l = 0; l < lb; ++l) {
                uint16_t* dst = y_bf16 + static_cast<size_t>(l0 + l) * N + rb * kQ4kRows;
                for (int r = 0; r < kQ4kRows; ++r) {
                    dst[r] = f32_to_bf16_rne(acc[l][r]);
                }
            }
        }
#endif
    }
}

}  // namespace

namespace flm::minicpm5_moe_aie2 {

struct Aie2Bridge::Impl {
    flm::q4nx::Aie2LinearRunner runner;
    flm::q4nx::Q4MvWeightCache decode_weights;
    bool ok = false;
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n)
    : impl_(std::make_unique<Impl>()) {
#if !defined(_WIN32) && !defined(FLM_USE_HRX)
    if (npu && npu->get_device()) {
        impl_->ok = impl_->runner.init(npu, exec_path, "minicpm5_moe_npu", 96, max_k, max_n);
    }
#else
    (void)npu;
    (void)exec_path;
    (void)max_k;
    (void)max_n;
#endif
    std::lock_guard<std::mutex> lk(g_minicpm5_moe_aie2_bridge_mtx);
    g_minicpm5_moe_aie2_active_bridge = this;
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lk(g_minicpm5_moe_aie2_bridge_mtx);
    if (g_minicpm5_moe_aie2_active_bridge == this) {
        g_minicpm5_moe_aie2_active_bridge = nullptr;
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->ok;
}

void Aie2Bridge::q4k_mm(void* y_bf16,
                        const uint8_t* base,
                        int K,
                        int N,
                        bool is_expert_channels,
                        bool relaid,
                        size_t channel_bytes,
                        size_t part_offset,
                        const void* x_bf16,
                        int L) {
    if (!y_bf16 || !base || !x_bf16 || L <= 0 || K <= 0 || N <= 0) {
        return;
    }
    auto* y_ptr       = static_cast<uint16_t*>(y_bf16);
    const auto* x_ptr = static_cast<const uint16_t*>(x_bf16);

    if (L == 1 && impl_ && !is_expert_channels &&
        impl_->decode_weights.try_matvec(impl_->runner, y_ptr, x_ptr, base, N, K, relaid, "minicpm5_moe_q4k",
            [&](uint8_t* dst) {
                if (!relaid) return flm::aie2::repack_q4k_4736_to_q4mv_5120(dst, base, N, K, 2);
                return flm::aie2::repack_q4k_blocks_to_q4mv(dst, N, K, [&](int rb, int cb, uint8_t* plain) {
                    const auto offset = minicpm5_q4k_block_offset(rb, cb, K / kQ4kCols, false, 0, 0);
                    unrelayout_q4k_block(plain, base + offset);
                    return plain;
                });
            })) {
        return;
    }

    flm::aie2::GemmEngine* eng = impl_ ? impl_->runner.gemm_engine() : nullptr;
    if (eng && eng->ready() && L >= 16) {
        const bool ok = eng->gemm_bf16_tiled(
            L, K, N, x_ptr, K, y_ptr, N,
            flm::aie2::TileBFillerStrided(
                [base, K, N, is_expert_channels, relaid, channel_bytes, part_offset](
                    uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_minicpm5_q4k_submatrix_bf16(
                        base, K, N, is_expert_channels, relaid, channel_bytes, part_offset,
                        dst, dst_stride, n0, k0, n_valid, k_valid);
                }));
        if (ok) {
            return;
        }
    }

    host_minicpm5_q4k_mm(y_ptr, base, K, N, is_expert_channels, relaid, channel_bytes, part_offset, x_ptr, L);
}

void Aie2Bridge::lm_head_q80(void* logits_bf16,
                             const uint8_t* lm_head_w,
                             const void* x_bf16,
                             const void* final_norm_bf16,
                             int D,
                             int vocab_size,
                             int /*vocab_padded*/,
                             float rms_eps) {
    if (!logits_bf16 || !lm_head_w || !x_bf16 || !final_norm_bf16 || D <= 0 || vocab_size <= 0) {
        return;
    }
    const auto* x_ptr = static_cast<const uint16_t*>(x_bf16);
    const auto* w_ptr = static_cast<const uint16_t*>(final_norm_bf16);
    auto* out_ptr     = static_cast<uint16_t*>(logits_bf16);

    std::vector<float> xn(static_cast<size_t>(D));
    double ss = 0.0;
    for (int d = 0; d < D; ++d) {
        const float v = bf16_to_f32_scalar(x_ptr[d]);
        xn[d] = v;
        ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + rms_eps);
    for (int d = 0; d < D; ++d) {
        xn[d] = xn[d] * inv * bf16_to_f32_scalar(w_ptr[d]);
    }

    const int bpr = D / kQ4kCols;
    const int nrb = (vocab_size + kQ4kRows - 1) / kQ4kRows;

#if defined(__AVX512F__)
#pragma omp parallel for schedule(static)
    for (int rb = 0; rb < nrb; ++rb) {
        __m512 acc_lo = _mm512_setzero_ps();
        __m512 acc_hi = _mm512_setzero_ps();

        for (int cb = 0; cb < bpr; ++cb) {
            const uint8_t* blk = lm_head_w + minicpm5_lm_head_block_offset(rb, cb, bpr);
            const auto* d_raw  = reinterpret_cast<const uint16_t*>(blk);
            const auto* q8     = reinterpret_cast<const int8_t*>(blk + 512);
            for (int g = 0; g < kQ4kGroups; ++g) {
                const __m512 d_lo = load_bf16_16(d_raw + g * 32);
                const __m512 d_hi = load_bf16_16(d_raw + g * 32 + 16);
                const int c_base  = g * 32;
                for (int ci = 0; ci < 32; ++ci) {
                    const __m512 xv = _mm512_set1_ps(xn[cb * kQ4kCols + c_base + ci]);
                    const int8_t* qc = q8 + (c_base + ci) * 32;
                    const __m512 w_lo = _mm512_mul_ps(
                        d_lo, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qc)))));
                    const __m512 w_hi = _mm512_mul_ps(
                        d_hi, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qc + 16)))));
                    acc_lo = _mm512_fmadd_ps(w_lo, xv, acc_lo);
                    acc_hi = _mm512_fmadd_ps(w_hi, xv, acc_hi);
                }
            }
        }

        alignas(64) float res[32];
        _mm512_store_ps(res, acc_lo);
        _mm512_store_ps(res + 16, acc_hi);
        const int r0 = rb * kQ4kRows;
        const int rn = std::min(kQ4kRows, vocab_size - r0);
        for (int r = 0; r < rn; ++r) {
            out_ptr[r0 + r] = f32_to_bf16_rne(res[r]);
        }
    }
#else
#pragma omp parallel for schedule(static)
    for (int rb = 0; rb < nrb; ++rb) {
        float acc[kQ4kRows] = {};
        uint16_t d_raw[kQ4kGroups * kQ4kRows];
        for (int cb = 0; cb < bpr; ++cb) {
            const uint8_t* blk = lm_head_w + minicpm5_lm_head_block_offset(rb, cb, bpr);
            std::memcpy(d_raw, blk, sizeof(d_raw));
            const auto* q8 = reinterpret_cast<const int8_t*>(blk + 512);
            for (int c = 0; c < kQ4kCols; ++c) {
                const int g = c >> 5;
                const float xv = xn[cb * kQ4kCols + c];
                const int8_t* qc = q8 + c * kQ4kRows;
                for (int r = 0; r < kQ4kRows; ++r) {
                    acc[r] += bf16_to_f32_scalar(d_raw[g * 32 + r]) * static_cast<float>(qc[r]) * xv;
                }
            }
        }
        const int r0 = rb * kQ4kRows;
        const int rn = std::min(kQ4kRows, vocab_size - r0);
        for (int r = 0; r < rn; ++r) {
            out_ptr[r0 + r] = f32_to_bf16_rne(acc[r]);
        }
    }
#endif
}

void Aie2Bridge::clear_decode_weights() {
    if (impl_) impl_->decode_weights.clear();
}

void Aie2Bridge::flush_profile() {
    if (impl_ && impl_->ok) {
        impl_->runner.flush_profile();
    }
}

}  // namespace flm::minicpm5_moe_aie2

extern "C" void minicpm5_moe_npu_flush_profile() {
    std::lock_guard<std::mutex> lk(g_minicpm5_moe_aie2_bridge_mtx);
    if (g_minicpm5_moe_aie2_active_bridge) {
        g_minicpm5_moe_aie2_active_bridge->flush_profile();
    }
}
