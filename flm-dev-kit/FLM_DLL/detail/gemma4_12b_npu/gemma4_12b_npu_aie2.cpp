// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// VeloceNPU AIE2 (NPU1) 16-core BF16 GEMM & fused Q4_0/Q8_0 decode adapter for gemma4_12b_npu.

#include "gemma4_12b_npu_aie2.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "modules/aie2_q4nx_host.hpp"
#include "npu_utils/npu_utils.hpp"

namespace {

std::mutex g_gemma4_12b_aie2_bridge_mtx;
flm::gemma4_12b_aie2::Aie2Bridge* g_gemma4_12b_aie2_active_bridge = nullptr;

bool gemma4_12b_aie2_profile_enabled() {
    const char* env = std::getenv("FLM_AIE2_PROFILE");
    return env && env[0] != '\0' && env[0] != '0';
}

int gemma4_12b_aie2_prefill_min() {
    static const int v = [] {
        if (const char* e = std::getenv("FLM_AIE2_PREFILL_MIN")) {
            const int n = std::atoi(e);
            if (n > 0) return n;
        }
        return 16;
    }();
    return v;
}

inline float bf16_to_f32_fast(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_fast(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

#if defined(__AVX512F__)
inline __m512 load_bf16_16(const uint16_t* p) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

inline void store_bf16_16(uint16_t* p, __m512 v) {
    __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}

/// \brief Unpack 8 packed nibble bytes (16 rows: low=even row, high=odd row, signed 4-bit)
///        into 16 floats in exact row order [r=0..15].
inline __m512 unpack_q40_col16_f32(const uint8_t* p8) {
    uint64_t raw = 0;
    std::memcpy(&raw, p8, 8);
    // Load 8 bytes into the low 64 bits of an XMM register, zero-extended to 16-bit lanes.
    // Interleave lo/hi nibbles for each byte into 16 signed 8-bit values.
    const __m128i bytes = _mm_cvtsi64_si128(static_cast<long long>(raw));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i lo_u = _mm_and_si128(bytes, mask_lo);
    const __m128i hi_u = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
    // Interleave bytes: [lo0, hi0, lo1, hi1, ..., lo7, hi7] -> rows [0..15]
    const __m128i nib_u = _mm_unpacklo_epi8(lo_u, hi_u);
    // Sign-extend 4-bit two's complement: ((n ^ 8) - 8)
    const __m128i sign_bit = _mm_set1_epi8(8);
    const __m128i nib_s = _mm_sub_epi8(_mm_xor_si128(nib_u, sign_bit), sign_bit);
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(nib_s));
}
#endif

/// \brief Parallel Q4_0 submatrix dequantizer into DMA-mapped BF16 B-buffer ([n_valid, dst_stride]).
void dequant_q40_tile_fast(const uint8_t* w_q40,
                           int K,
                           uint16_t* dst,
                           int dst_stride,
                           int n0,
                           int k0,
                           int n_valid,
                           int k_valid) {
    using namespace flm::gemma4_12b_aie2;
    const int blocks_per_row = K / kQ40Cols;
    const int rb_begin = n0 / kQ40Rows;
    const int rb_end = (n0 + n_valid + kQ40Rows - 1) / kQ40Rows;
    const int cb_begin = k0 / kQ40Cols;
    const int cb_end = (k0 + k_valid + kQ40Cols - 1) / kQ40Cols;

#pragma omp parallel for schedule(static) if ((rb_end - rb_begin) * (cb_end - cb_begin) >= 8)
    for (int rb = rb_begin; rb < rb_end; ++rb) {
        const int r_lo = std::max(0, n0 - rb * kQ40Rows);
        const int r_hi = std::min(kQ40Rows, n0 + n_valid - rb * kQ40Rows);
        for (int cb = cb_begin; cb < cb_end; ++cb) {
            const uint8_t* blk = w_q40 + q40_block_offset(rb, cb, blocks_per_row);
            const auto* sc = reinterpret_cast<const uint16_t*>(blk);
            const uint8_t* qs = blk + kQ40ScaleBytes;
            const int c_lo = std::max(0, k0 - cb * kQ40Cols);
            const int c_hi = std::min(kQ40Cols, k0 + k_valid - cb * kQ40Cols);

            for (int r = r_lo; r < r_hi; ++r) {
                uint16_t* dst_row = dst + static_cast<size_t>(rb * kQ40Rows + r - n0) * dst_stride;
                const int rr = r >> 1;
                const bool high_nibble = (r & 1) != 0;
                for (int c = c_lo; c < c_hi; ++c) {
                    const int g = c >> 5;
                    const float s = bf16_to_f32_fast(sc[g * kQ40Rows + r]);
                    const uint8_t b = qs[static_cast<size_t>(c) * (kQ40Rows / 2) + rr];
                    const int nib = high_nibble
                                        ? (static_cast<int>(b >> 4) - ((b & 0x80U) ? 16 : 0))
                                        : (static_cast<int>(b & 0x0FU) - ((b & 0x08U) ? 16 : 0));
                    dst_row[cb * kQ40Cols + c - k0] = f32_to_bf16_fast(static_cast<float>(nib) * s);
                }
            }
        }
    }
}

/// \brief Fused Q4_0 matvec / small-M matmul: streams directly through reordered Q4_0 blocks
///        without allocating an intermediate FP32 weight matrix.
void fused_q40_gemm_host(uint16_t* y,
                         const uint8_t* w_q40,
                         const uint16_t* x,
                         int M,
                         int K,
                         int N) {
    using namespace flm::gemma4_12b_aie2;
    const int blocks_per_row = K / kQ40Cols;
    const int row_blocks = N / kQ40Rows;

    // Pre-convert X[M, K] to FP32 once so inner column loops load plain floats.
    const size_t x_cnt = static_cast<size_t>(M) * K;
    static thread_local std::vector<float> xf;
    if (xf.size() < x_cnt) xf.resize(x_cnt);
    size_t xi = 0;
#if defined(__AVX512F__)
    for (; xi + 16 <= x_cnt; xi += 16) {
        _mm512_storeu_ps(xf.data() + xi, load_bf16_16(x + xi));
    }
#endif
    for (; xi < x_cnt; ++xi) {
        xf[xi] = bf16_to_f32_fast(x[xi]);
    }

#pragma omp parallel for schedule(static)
    for (int rb = 0; rb < row_blocks; ++rb) {
        if (M == 1) {
            const float* xr = xf.data();
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
            for (int cb = 0; cb < blocks_per_row; ++cb) {
                const uint8_t* blk = w_q40 + q40_block_offset(rb, cb, blocks_per_row);
                const auto* sc = reinterpret_cast<const uint16_t*>(blk);
                const uint8_t* qs = blk + kQ40ScaleBytes;
                const float* xb = xr + cb * kQ40Cols;
                for (int g = 0; g < kQ40Groups; ++g) {
                    __m512 grp_acc = _mm512_setzero_ps();
                    const uint8_t* gp = qs + static_cast<size_t>(g) * (kQ40Group * (kQ40Rows / 2));
                    const float* xg = xb + g * kQ40Group;
                    for (int c = 0; c < kQ40Group; ++c) {
                        const __m512 wcol = unpack_q40_col16_f32(gp + static_cast<size_t>(c) * 8);
                        grp_acc = _mm512_fmadd_ps(wcol, _mm512_set1_ps(xg[c]), grp_acc);
                    }
                    acc = _mm512_fmadd_ps(grp_acc, load_bf16_16(sc + g * kQ40Rows), acc);
                }
            }
            store_bf16_16(y + rb * kQ40Rows, acc);
#else
            float acc[kQ40Rows] = {};
            for (int cb = 0; cb < blocks_per_row; ++cb) {
                const uint8_t* blk = w_q40 + q40_block_offset(rb, cb, blocks_per_row);
                const auto* sc = reinterpret_cast<const uint16_t*>(blk);
                const uint8_t* qs = blk + kQ40ScaleBytes;
                const float* xb = xr + cb * kQ40Cols;
                for (int g = 0; g < kQ40Groups; ++g) {
                    float grp[kQ40Rows] = {};
                    const uint8_t* gp = qs + static_cast<size_t>(g) * (kQ40Group * (kQ40Rows / 2));
                    const float* xg = xb + g * kQ40Group;
                    for (int c = 0; c < kQ40Group; ++c) {
                        const uint8_t* p = gp + static_cast<size_t>(c) * 8;
                        const float xv = xg[c];
                        for (int rr = 0; rr < 8; ++rr) {
                            const int b = static_cast<int>(p[rr]);
                            const int lo = (b & 0x0F) - ((b & 0x08) ? 16 : 0);
                            const int hi = (b >> 4) - ((b & 0x80) ? 16 : 0);
                            grp[2 * rr] += static_cast<float>(lo) * xv;
                            grp[2 * rr + 1] += static_cast<float>(hi) * xv;
                        }
                    }
                    for (int r = 0; r < kQ40Rows; ++r) {
                        acc[r] += grp[r] * bf16_to_f32_fast(sc[g * kQ40Rows + r]);
                    }
                }
            }
            for (int r = 0; r < kQ40Rows; ++r) {
                y[rb * kQ40Rows + r] = f32_to_bf16_fast(acc[r]);
            }
#endif
        } else {
            // Small batch (1 < M < prefill_min): reuse each decoded 16-row weight column across all M rows.
            const size_t acc_cnt = static_cast<size_t>(M) * kQ40Rows;
            static thread_local std::vector<float> acc;
            if (acc.size() < acc_cnt) acc.resize(acc_cnt);
            std::memset(acc.data(), 0, acc_cnt * sizeof(float));
            for (int cb = 0; cb < blocks_per_row; ++cb) {
                const uint8_t* blk = w_q40 + q40_block_offset(rb, cb, blocks_per_row);
                const auto* sc = reinterpret_cast<const uint16_t*>(blk);
                const uint8_t* qs = blk + kQ40ScaleBytes;
                for (int g = 0; g < kQ40Groups; ++g) {
                    const uint8_t* gp = qs + static_cast<size_t>(g) * (kQ40Group * (kQ40Rows / 2));
#if defined(__AVX512F__)
                    const __m512 sv = load_bf16_16(sc + g * kQ40Rows);
                    for (int m = 0; m < M; ++m) {
                        const float* xg = xf.data() + static_cast<size_t>(m) * K + cb * kQ40Cols + g * kQ40Group;
                        __m512 grp_acc = _mm512_setzero_ps();
                        for (int c = 0; c < kQ40Group; ++c) {
                            const __m512 wcol = unpack_q40_col16_f32(gp + static_cast<size_t>(c) * 8);
                            grp_acc = _mm512_fmadd_ps(wcol, _mm512_set1_ps(xg[c]), grp_acc);
                        }
                        float* dst_m = acc.data() + static_cast<size_t>(m) * kQ40Rows;
                        _mm512_storeu_ps(dst_m, _mm512_fmadd_ps(grp_acc, sv, _mm512_loadu_ps(dst_m)));
                    }
#else
                    float scales[kQ40Rows];
                    for (int r = 0; r < kQ40Rows; ++r) {
                        scales[r] = bf16_to_f32_fast(sc[g * kQ40Rows + r]);
                    }
                    for (int m = 0; m < M; ++m) {
                        const float* xg = xf.data() + static_cast<size_t>(m) * K + cb * kQ40Cols + g * kQ40Group;
                        float grp[kQ40Rows] = {};
                        for (int c = 0; c < kQ40Group; ++c) {
                            const uint8_t* p = gp + static_cast<size_t>(c) * 8;
                            const float xv = xg[c];
                            for (int rr = 0; rr < 8; ++rr) {
                                const int b = static_cast<int>(p[rr]);
                                const int lo = (b & 0x0F) - ((b & 0x08) ? 16 : 0);
                                const int hi = (b >> 4) - ((b & 0x80) ? 16 : 0);
                                grp[2 * rr] += static_cast<float>(lo) * xv;
                                grp[2 * rr + 1] += static_cast<float>(hi) * xv;
                            }
                        }
                        float* dst_m = acc.data() + static_cast<size_t>(m) * kQ40Rows;
                        for (int r = 0; r < kQ40Rows; ++r) {
                            dst_m[r] += grp[r] * scales[r];
                        }
                    }
#endif
                }
            }
            for (int m = 0; m < M; ++m) {
                uint16_t* yr = y + static_cast<size_t>(m) * N + rb * kQ40Rows;
                const float* src_m = acc.data() + static_cast<size_t>(m) * kQ40Rows;
                for (int r = 0; r < kQ40Rows; ++r) {
                    yr[r] = f32_to_bf16_fast(src_m[r]);
                }
            }
        }
    }
}

/// \brief Host AVX-512 dense BF16 GEMM fallback for small-M multimodal projections.
void host_dense_bf16_gemm(uint16_t* y,
                          const uint16_t* x,
                          const uint16_t* w,
                          const uint16_t* bias,
                          int M,
                          int K,
                          int N) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const uint16_t* xr = x + static_cast<size_t>(m) * K;
            const uint16_t* wr = w + static_cast<size_t>(n) * K;
            float sum = 0.0f;
            int k = 0;
#if defined(__AVX512F__)
            __m512 acc = _mm512_setzero_ps();
#if defined(__AVX512BF16__)
            for (; k + 32 <= K; k += 32) {
                acc = _mm512_dpbf16_ps(acc,
                                       (__m512bh)_mm512_loadu_si512(xr + k),
                                       (__m512bh)_mm512_loadu_si512(wr + k));
            }
#endif
            for (; k + 16 <= K; k += 16) {
                acc = _mm512_fmadd_ps(load_bf16_16(xr + k), load_bf16_16(wr + k), acc);
            }
            sum = _mm512_reduce_add_ps(acc);
#endif
            for (; k < K; ++k) {
                sum += bf16_to_f32_fast(xr[k]) * bf16_to_f32_fast(wr[k]);
            }
            if (bias != nullptr) {
                sum += bf16_to_f32_fast(bias[n]);
            }
            y[static_cast<size_t>(m) * N + n] = f32_to_bf16_fast(sum);
        }
    }
}

}  // namespace

namespace flm::gemma4_12b_aie2 {

struct Aie2Bridge::Impl {
    struct Slot {
        size_t src_off = 0;
        uint64_t bo_off = 0;
    };
    struct LayerQ4Mv {
        flm::aie2::Q4MvWeightBo bo;
        std::vector<Slot> slots;
    };

    // runner MUST precede layers so Q4MvWeightBo handles destroy before XRT hw_context.
    flm::q4nx::Aie2LinearRunner runner;
    std::vector<LayerQ4Mv> layers;
    bool ok = false;
};

Aie2Bridge::Aie2Bridge(npu_xclbin_manager* npu, const std::string& exec_path, int max_k, int max_n)
    : impl_(std::make_unique<Impl>()) {
#if !defined(_WIN32) && !defined(FLM_USE_HRX)
    if (npu && npu->get_device()) {
        impl_->ok = impl_->runner.init(npu, exec_path, "gemma4_12b_npu",
                                       gemma4_12b_aie2_prefill_min(), max_k, max_n, nullptr,
                                       /*enable_decode_npu=*/true);
    }
#else
    (void)npu;
    (void)exec_path;
    (void)max_k;
    (void)max_n;
#endif
    std::lock_guard<std::mutex> lk(g_gemma4_12b_aie2_bridge_mtx);
    g_gemma4_12b_aie2_active_bridge = this;
}

Aie2Bridge::~Aie2Bridge() {
    flush_profile();
    std::lock_guard<std::mutex> lk(g_gemma4_12b_aie2_bridge_mtx);
    if (g_gemma4_12b_aie2_active_bridge == this) {
        g_gemma4_12b_aie2_active_bridge = nullptr;
    }
}

bool Aie2Bridge::ready() const {
    return impl_ && impl_->ok && impl_->runner.gemm_engine() && impl_->runner.gemm_engine()->ready();
}

bool Aie2Bridge::register_layer_q40(int layer_idx,
                                    const uint8_t* proj_weights_base,
                                    const std::vector<std::tuple<size_t, int, int>>& projs) {
    if (!impl_ || layer_idx < 0 || !proj_weights_base || projs.empty() || !impl_->runner.decode_ready()) {
        return false;
    }
    if (static_cast<size_t>(layer_idx) >= impl_->layers.size()) {
        impl_->layers.resize(static_cast<size_t>(layer_idx) + 1u);
    }
    auto& L = impl_->layers[static_cast<size_t>(layer_idx)];
    L = Impl::LayerQ4Mv{};

    uint64_t total_bytes = 0;
    std::vector<uint64_t> offs(projs.size(), static_cast<uint64_t>(-1));
    bool all_packable = true;
    for (size_t i = 0; i < projs.size(); ++i) {
        const int K = std::get<1>(projs[i]);
        const int N = std::get<2>(projs[i]);
        if (K > 0 && N > 0 && (N % flm::aie2::kQ4MvRowGroup) == 0 && (K % flm::aie2::kQ4MvColUnit) == 0) {
            total_bytes = (total_bytes + 63ull) & ~uint64_t{63};
            offs[i] = total_bytes;
            total_bytes += flm::aie2::q4mv_weight_bytes(N, K);
        } else {
            all_packable = false;
        }
    }
    if (total_bytes == 0) {
        return false;
    }
    L.bo = impl_->runner.alloc_weight_bo(static_cast<size_t>(total_bytes));
    if (!L.bo.valid()) {
        return false;
    }
    L.slots.reserve(projs.size());
    for (size_t i = 0; i < projs.size(); ++i) {
        if (offs[i] == static_cast<uint64_t>(-1)) continue;
        const size_t src_off = std::get<0>(projs[i]);
        const int K = std::get<1>(projs[i]);
        const int N = std::get<2>(projs[i]);
        if (flm::aie2::repack_q40_16x256_v2_to_q4mv_5120(L.bo.ptr + offs[i], proj_weights_base + src_off, N, K)) {
            L.slots.push_back(Impl::Slot{src_off, offs[i]});
        } else {
            all_packable = false;
        }
    }
    L.bo.sync_to_device();
    return all_packable;
}

void Aie2Bridge::q40_gemm_layer(int layer_idx,
                                size_t w_offset,
                                void* y_bf16,
                                const uint8_t* fallback_base,
                                const void* x_bf16,
                                int M,
                                int K,
                                int N) {
    if (M <= 0 || K <= 0 || N <= 0 || !y_bf16 || !x_bf16) {
        return;
    }
    if (impl_ && layer_idx >= 0 && static_cast<size_t>(layer_idx) < impl_->layers.size()) {
        const auto& L = impl_->layers[static_cast<size_t>(layer_idx)];
        if (L.bo.valid()) {
            for (const auto& sl : L.slots) {
                if (sl.src_off == w_offset) {
                    flm::q4nx::qmat qm{L.bo.ptr + sl.bo_off, N, K, /*is_signed=*/true, /*vblocks=*/2, 0, 0};
                    impl_->runner.linear_bo(static_cast<uint16_t*>(y_bf16), N, qm, L.bo, sl.bo_off,
                                            static_cast<const uint16_t*>(x_bf16), K, M, "gemma4_12b_q40");
                    return;
                }
            }
        }
    }
    if (fallback_base) {
        q40_gemm(y_bf16, fallback_base + w_offset, x_bf16, M, K, N);
    }
}

void Aie2Bridge::q40_gemm(void* y_bf16,
                          const uint8_t* w_q40,
                          const void* x_bf16,
                          int M,
                          int K,
                          int N) {
    if (M <= 0 || K <= 0 || N <= 0 || !y_bf16 || !w_q40 || !x_bf16) {
        return;
    }
    auto* y_ptr = static_cast<uint16_t*>(y_bf16);
    const auto* x_ptr = static_cast<const uint16_t*>(x_bf16);
    flm::aie2::GemmEngine* eng = impl_ ? impl_->runner.gemm_engine() : nullptr;
    if (eng && eng->ready() && M >= gemma4_12b_aie2_prefill_min() && (K % kQ40Cols) == 0 && (N % (kQ40Rows * kQ40VBlocks)) == 0) {
        const bool ok = eng->gemm_bf16_tiled(
            M, K, N, x_ptr, K, y_ptr, N,
            flm::aie2::TileBFillerStrided(
                [w_q40, K](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_q40_tile_fast(w_q40, K, dst, dst_stride, n0, k0, n_valid, k_valid);
                }));
        if (ok) {
            return;
        }
    }
    fused_q40_gemm_host(y_ptr, w_q40, x_ptr, M, K, N);
}

void Aie2Bridge::dense_bf16_gemm(void* y_bf16,
                                 const void* x_bf16,
                                 const void* w_bf16,
                                 const void* bias_bf16,
                                 int M,
                                 int K,
                                 int N) {
    if (M <= 0 || K <= 0 || N <= 0 || !y_bf16 || !x_bf16 || !w_bf16) {
        return;
    }
    auto* y_ptr = static_cast<uint16_t*>(y_bf16);
    const auto* x_ptr = static_cast<const uint16_t*>(x_bf16);
    const auto* w_ptr = static_cast<const uint16_t*>(w_bf16);
    const auto* b_ptr = static_cast<const uint16_t*>(bias_bf16);

    flm::aie2::GemmEngine* eng = impl_ ? impl_->runner.gemm_engine() : nullptr;
    if (eng && eng->ready() && M >= gemma4_12b_aie2_prefill_min()) {
        if (eng->gemm_bf16(M, K, N, x_ptr, K, w_ptr, K, y_ptr, N)) {
            if (b_ptr != nullptr) {
#pragma omp parallel for schedule(static)
                for (int m = 0; m < M; ++m) {
                    uint16_t* row = y_ptr + static_cast<size_t>(m) * N;
                    for (int n = 0; n < N; ++n) {
                        row[n] = f32_to_bf16_fast(bf16_to_f32_fast(row[n]) + bf16_to_f32_fast(b_ptr[n]));
                    }
                }
            }
            return;
        }
    }
    host_dense_bf16_gemm(y_ptr, x_ptr, w_ptr, b_ptr, M, K, N);
}

void Aie2Bridge::lm_head_q80(void* logits_bf16,
                             const void* x_and_norm_bf16,
                             const uint8_t* w_q80,
                             int D,
                             int vocab_size,
                             float softcap) {
    if (D <= 0 || vocab_size <= 0 || !logits_bf16 || !x_and_norm_bf16 || !w_q80) {
        return;
    }
    auto* logits = static_cast<uint16_t*>(logits_bf16);
    const auto* x_in = static_cast<const uint16_t*>(x_and_norm_bf16);
    const auto* norm_w = x_in + D;

    // Step 1: Final RMSNorm (eps = 1e-6, plain Gemma4 weight without +1), rounded to bf16
    //         just like lm_head_npu_bin/kernel/qmm.cc::rms_norm(x, x, x + MODEL_DIM).
    float sum_sq = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float v = bf16_to_f32_fast(x_in[i]);
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + 1e-6f);
    std::vector<float> norm_x(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) {
        const float v = bf16_to_f32_fast(x_in[i]) * bf16_to_f32_fast(norm_w[i]) * inv_rms;
        norm_x[i] = bf16_to_f32_fast(f32_to_bf16_fast(v));
    }

    // Step 2: Q8_0 matvec over reorder_cpy_lm_head(..., vertical_blocks=4) + optional tanh softcap.
    const int blocks_per_row = D / kQ80Cols;
    const int full_blocks = vocab_size / kQ80Rows;

#pragma omp parallel for schedule(static)
    for (int rb = 0; rb < full_blocks; ++rb) {
        alignas(64) float out16[kQ80Rows];
#if defined(__AVX512F__)
        __m512 acc = _mm512_setzero_ps();
        for (int cb = 0; cb < blocks_per_row; ++cb) {
            const uint8_t* blk = w_q80 + q80_lm_head_block_offset(rb, cb, blocks_per_row);
            const auto* sc = reinterpret_cast<const uint16_t*>(blk);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + kQ80ScaleBytes);
            const float* xb = norm_x.data() + cb * kQ80Cols;
            for (int g = 0; g < kQ80Groups; ++g) {
                __m512 grp_acc = _mm512_setzero_ps();
                const int8_t* gp = qs + static_cast<size_t>(g) * (kQ80Group * kQ80Rows);
                const float* xg = xb + g * kQ80Group;
                for (int c = 0; c < kQ80Group; ++c) {
                    const __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + static_cast<size_t>(c) * kQ80Rows));
                    const __m512 wcol = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q8));
                    grp_acc = _mm512_fmadd_ps(wcol, _mm512_set1_ps(xg[c]), grp_acc);
                }
                acc = _mm512_fmadd_ps(grp_acc, load_bf16_16(sc + g * kQ80Rows), acc);
            }
        }
        _mm512_store_ps(out16, acc);
#else
        for (int r = 0; r < kQ80Rows; ++r) out16[r] = 0.0f;
        for (int cb = 0; cb < blocks_per_row; ++cb) {
            const uint8_t* blk = w_q80 + q80_lm_head_block_offset(rb, cb, blocks_per_row);
            const auto* sc = reinterpret_cast<const uint16_t*>(blk);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + kQ80ScaleBytes);
            const float* xb = norm_x.data() + cb * kQ80Cols;
            for (int g = 0; g < kQ80Groups; ++g) {
                float grp[kQ80Rows] = {};
                const int8_t* gp = qs + static_cast<size_t>(g) * (kQ80Group * kQ80Rows);
                const float* xg = xb + g * kQ80Group;
                for (int c = 0; c < kQ80Group; ++c) {
                    const float xv = xg[c];
                    const int8_t* col = gp + static_cast<size_t>(c) * kQ80Rows;
                    for (int r = 0; r < kQ80Rows; ++r) {
                        grp[r] += static_cast<float>(col[r]) * xv;
                    }
                }
                for (int r = 0; r < kQ80Rows; ++r) {
                    out16[r] += grp[r] * bf16_to_f32_fast(sc[g * kQ80Rows + r]);
                }
            }
        }
#endif
        uint16_t* dst = logits + static_cast<size_t>(rb) * kQ80Rows;
        for (int r = 0; r < kQ80Rows; ++r) {
            dst[r] = f32_to_bf16_fast(apply_logit_softcap(out16[r], softcap));
        }
    }

    // Handle any trailing partial 16-row block if vocab_size is not a multiple of 16.
    const int rem_start = full_blocks * kQ80Rows;
    if (rem_start < vocab_size) {
        const int rem = vocab_size - rem_start;
        float out16[kQ80Rows] = {};
        for (int cb = 0; cb < blocks_per_row; ++cb) {
            const uint8_t* blk = w_q80 + q80_lm_head_block_offset(full_blocks, cb, blocks_per_row);
            const auto* sc = reinterpret_cast<const uint16_t*>(blk);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + kQ80ScaleBytes);
            const float* xb = norm_x.data() + cb * kQ80Cols;
            for (int g = 0; g < kQ80Groups; ++g) {
                float grp[kQ80Rows] = {};
                const int8_t* gp = qs + static_cast<size_t>(g) * (kQ80Group * kQ80Rows);
                const float* xg = xb + g * kQ80Group;
                for (int c = 0; c < kQ80Group; ++c) {
                    const float xv = xg[c];
                    const int8_t* col = gp + static_cast<size_t>(c) * kQ80Rows;
                    for (int r = 0; r < rem; ++r) {
                        grp[r] += static_cast<float>(col[r]) * xv;
                    }
                }
                for (int r = 0; r < rem; ++r) {
                    out16[r] += grp[r] * bf16_to_f32_fast(sc[g * kQ80Rows + r]);
                }
            }
        }
        for (int r = 0; r < rem; ++r) {
            logits[rem_start + r] = f32_to_bf16_fast(apply_logit_softcap(out16[r], softcap));
        }
    }
}

void Aie2Bridge::flush_profile() {
    if (!impl_) {
        return;
    }
    impl_->runner.flush_profile();
}

}  // namespace flm::gemma4_12b_aie2

extern "C" {
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
void gemma4_12b_npu_flush_profile() {
    std::lock_guard<std::mutex> lk(g_gemma4_12b_aie2_bridge_mtx);
    if (g_gemma4_12b_aie2_active_bridge) {
        g_gemma4_12b_aie2_active_bridge->flush_profile();
    }
}
}
