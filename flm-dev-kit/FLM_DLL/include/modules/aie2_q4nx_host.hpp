// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __FLM_AIE2_Q4NX_HOST_HPP__
#define __FLM_AIE2_Q4NX_HOST_HPP__

/// \file aie2_q4nx_host.hpp
/// \brief Reusable Q4NX AVX-512 host kernels, GQA/norm/RoPE helpers, host-backed KV state,
///        and 16-core AIE2 linear-projection runner shared across Q4NX-based engines.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define FLM_Q4NX_HAS_AVX512 1
#include <immintrin.h>
#else
#define FLM_Q4NX_HAS_AVX512 0
#endif

#if FLM_Q4NX_HAS_AVX512 && (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(_M_X64)) && !defined(_WIN32)
#define FLM_Q4NX_HAS_RUNTIME_BF16 1
#else
#define FLM_Q4NX_HAS_RUNTIME_BF16 0
#endif

#include "tensor_utils/mapped_file.hpp"
#include "nlohmann/json.hpp"

#ifndef FLM_Q4NX_HOST_STANDALONE
#include "typedef.hpp"
#include "buffer.hpp"
#include "utils/kv_rows_state.hpp"
#include "npu_utils/npu_utils.hpp"
#include "modules/aie2_gemm.hpp"
#include "modules/aie2_q4mv.hpp"
#endif

namespace flm {
namespace q4nx {

/// \brief Hint Linux THP (`MADV_HUGEPAGE`) on large host weight buffers so CPU reads avoid 4 KB TLB thrashing.
inline void advise_hugepage(void* ptr, size_t bytes) noexcept {
#if !defined(_WIN32) && defined(MADV_HUGEPAGE)
    if (!ptr || bytes < (2ull * 1024ull * 1024ull)) {
        return;
    }
    const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    if (ps == 0) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = (addr + ps - 1u) & ~(ps - 1u);
    if (aligned >= addr + bytes) return;
    const size_t rem = (addr + bytes - aligned) & ~(ps - 1u);
    if (rem >= (2ull * 1024ull * 1024ull)) {
        (void)madvise(reinterpret_cast<void*>(aligned), rem, MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)bytes;
#endif
}

/// \brief Zero-copy read-only file-backed BF16 token embedding table.
/// Maps `[vocab_size, d_model]` directly from the model file so untouched vocabulary rows
/// never consume anonymous heap RAM or startup I/O; falls back cleanly to heap `Embedding`
/// if mapping fails.
class MappedEmbedding {
public:
    MappedEmbedding() = default;

    bool open(const std::string& path, size_t file_offset, int vocab_size, int d_model) {
        close();
        if (path.empty() || vocab_size <= 0 || d_model <= 0) {
            return false;
        }
        const size_t rows = static_cast<size_t>(vocab_size);
        const size_t cols = static_cast<size_t>(d_model);
        if (rows > (static_cast<size_t>(-1) / sizeof(uint16_t)) / cols) {
            return false;
        }
        const size_t bytes = rows * cols * sizeof(uint16_t);
        if (file_offset > static_cast<size_t>(-1) - bytes) {
            return false;
        }
        if (!map_.open(path, file_offset, bytes)) {
            return false;
        }
        vocab_size_ = vocab_size;
        d_model_ = d_model;
        return true;
    }

    void close() noexcept {
        map_ = mapped_file{};
        vocab_size_ = 0;
        d_model_ = 0;
    }

    bool valid() const noexcept {
        return static_cast<bool>(map_) && vocab_size_ > 0 && d_model_ > 0;
    }

    int vocab_size() const noexcept { return vocab_size_; }
    int d_model() const noexcept { return d_model_; }

    const uint16_t* row_ptr(int token_id) const noexcept {
        if (!valid() || token_id < 0 || token_id >= vocab_size_) {
            return nullptr;
        }
        return reinterpret_cast<const uint16_t*>(map_.data()) +
               static_cast<size_t>(token_id) * static_cast<size_t>(d_model_);
    }

    bool lookup(int token_id, uint16_t* dst) const noexcept {
        const uint16_t* src = row_ptr(token_id);
        if (!src || !dst) {
            return false;
        }
        std::memcpy(dst, src, static_cast<size_t>(d_model_) * sizeof(uint16_t));
        return true;
    }

    /// \brief Batch-prefetch pages for a prompt's token IDs in ascending file order before copying rows.
    void prefetch_tokens(const int* tokens, size_t count) const noexcept {
        if (!valid() || !tokens || count == 0) {
            return;
        }
        const size_t row_bytes = static_cast<size_t>(d_model_) * sizeof(uint16_t);
        if (count == 1) {
            const int tok = tokens[0];
            if (tok >= 0 && tok < vocab_size_) {
                map_.will_need(static_cast<size_t>(tok) * row_bytes, row_bytes);
            }
            return;
        }
        std::vector<int> uniq;
        uniq.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const int tok = tokens[i];
            if (tok >= 0 && tok < vocab_size_) {
                uniq.push_back(tok);
            }
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int tok : uniq) {
            map_.will_need(static_cast<size_t>(tok) * row_bytes, row_bytes);
        }
    }

private:
    mapped_file map_;
    int vocab_size_ = 0;
    int d_model_ = 0;
};

/// \brief Zero-syscall memory-mapped Q4NX / SafeTensors reader for fast parallel weight loading.
/// Parses the safetensors JSON header once and exposes bounds-checked read-only views into the
/// mapped file without per-tensor `seekg`/`read` syscalls or intermediate staging buffers.
class MappedQ4nxReader {
public:
    struct TensorSlice {
        const uint8_t* data = nullptr;
        size_t file_offset = 0;
        size_t byte_size = 0;
        std::vector<size_t> shape;
        std::string dtype;
    };

    MappedQ4nxReader() = default;

    bool open(const std::string& path) {
        close();
        if (path.empty()) {
            return false;
        }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            return false;
        }
        const std::streamoff sz_off = ifs.tellg();
        if (sz_off < 8) {
            return false;
        }
        const size_t file_size = static_cast<size_t>(sz_off);
        ifs.seekg(0, std::ios::beg);
        uint64_t header_len = 0;
        if (!ifs.read(reinterpret_cast<char*>(&header_len), sizeof(header_len))) {
            return false;
        }
        constexpr uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;
        if (header_len == 0 || header_len > kMaxHeaderBytes || header_len > file_size - 8) {
            return false;
        }
        std::string header_json(static_cast<size_t>(header_len), '\0');
        if (!ifs.read(header_json.data(), static_cast<std::streamsize>(header_len))) {
            return false;
        }
        ifs.close();

        const nlohmann::json j = nlohmann::json::parse(header_json, nullptr, false);
        if (j.is_discarded() || !j.is_object()) {
            return false;
        }
        if (!map_.open(path, 0, file_size)) {
            return false;
        }

        const size_t data_base = 8 + static_cast<size_t>(header_len);
        const uint8_t* base_ptr = map_.data();
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") {
                continue;
            }
            const auto& val = it.value();
            if (!val.is_object() || !val.contains("dtype") || !val.contains("shape") ||
                !val.contains("data_offsets")) {
                continue;
            }
            const auto& offs = val["data_offsets"];
            if (!offs.is_array() || offs.size() != 2 || !offs[0].is_number_unsigned() ||
                !offs[1].is_number_unsigned() || !val["dtype"].is_string() || !val["shape"].is_array()) {
                close();
                return false;
            }
            const uint64_t rel_beg = offs[0].get<uint64_t>();
            const uint64_t rel_end = offs[1].get<uint64_t>();
            if (rel_end < rel_beg || rel_end > file_size - data_base) {
                close();
                return false;
            }
            TensorSlice slice;
            slice.file_offset = data_base + static_cast<size_t>(rel_beg);
            slice.byte_size = static_cast<size_t>(rel_end - rel_beg);
            slice.data = base_ptr + slice.file_offset;
            slice.dtype = val["dtype"].get<std::string>();
            for (const auto& dim : val["shape"]) {
                if (!dim.is_number_unsigned()) {
                    close();
                    return false;
                }
                const size_t d = dim.get<size_t>();
                slice.shape.push_back(d == 0 ? 1 : d);
            }
            tensors_.emplace(it.key(), std::move(slice));
        }

        path_ = path;
        return true;
    }

    void close() noexcept {
        tensors_.clear();
        path_.clear();
        map_ = mapped_file{};
    }

    bool valid() const noexcept { return static_cast<bool>(map_); }
    size_t tensor_count() const noexcept { return tensors_.size(); }
    const std::string& path() const noexcept { return path_; }

    bool has_tensor(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorSlice* view(const std::string& name) const {
        auto it = tensors_.find(name);
        return it != tensors_.end() ? &it->second : nullptr;
    }

    void prefetch_tensor(const std::string& name) const {
        if (const TensorSlice* s = view(name)) {
            if (s->byte_size > 0) {
                map_.will_need(s->file_offset, s->byte_size);
            }
        }
    }

    /// \brief Open a standalone `MappedEmbedding` on `tensor_name` (validating BF16 dtype and exact
    /// byte size) so the full-file `MappedQ4nxReader` can be unmapped immediately after weight loading.
    bool open_embedding(const std::string& tensor_name,
                        int vocab_size,
                        int d_model,
                        MappedEmbedding& out) const {
        const TensorSlice* s = view(tensor_name);
        if (!s || s->dtype != "BF16" || vocab_size <= 0 || d_model <= 0) {
            return false;
        }
        const size_t rows = static_cast<size_t>(vocab_size);
        const size_t cols = static_cast<size_t>(d_model);
        if (rows > (static_cast<size_t>(-1) / sizeof(uint16_t)) / cols) {
            return false;
        }
        const size_t expected = rows * cols * sizeof(uint16_t);
        if (s->byte_size != expected) {
            return false;
        }
        return out.open(path_, s->file_offset, vocab_size, d_model);
    }

private:
    std::string path_;
    mapped_file map_;
    std::unordered_map<std::string, TensorSlice> tensors_;
};

/// \brief Reorder a plain `vblocks=1` Q4NX weight tensor (`src_bytes` bytes, `cols` input features)
/// directly into native `vblocks=2` interleaved block order at `dst` with zero intermediate copy.
inline bool reorder_q4nx_vblocks2(uint8_t* dst,
                                  const uint8_t* src,
                                  size_t src_bytes,
                                  int cols,
                                  int nthreads = 1) noexcept {
    constexpr size_t kBlkBytes = 5120;
    constexpr int kColUnit = 256;
    if (!dst || !src || cols <= 0 || (cols % kColUnit) != 0) {
        return false;
    }
    const size_t cbs = static_cast<size_t>(cols / kColUnit);
    const size_t pair_bytes = 2ull * cbs * kBlkBytes;
    if (src_bytes == 0 || (src_bytes % pair_bytes) != 0) {
        return false;
    }
    const size_t row_pairs = src_bytes / pair_bytes;
    (void)nthreads;
    #pragma omp parallel for if(nthreads > 1 && row_pairs >= 16) num_threads(nthreads) schedule(static)
    for (int64_t rp_i = 0; rp_i < static_cast<int64_t>(row_pairs); ++rp_i) {
        const size_t rp = static_cast<size_t>(rp_i);
        const size_t r = rp * 2;
        uint8_t* dst_pair = dst + rp * pair_bytes;
        for (size_t c = 0; c < cbs; ++c) {
            std::memcpy(dst_pair + (c * 2) * kBlkBytes,
                        src + (r * cbs + c) * kBlkBytes, kBlkBytes);
            std::memcpy(dst_pair + (c * 2 + 1) * kBlkBytes,
                        src + ((r + 1) * cbs + c) * kBlkBytes, kBlkBytes);
        }
    }
    return true;
}

/// \brief Reorder `up` and `gate` Q4NX tensors into interleaved `slice_rows`-row `[up, gate]` bands,
/// each slice in native `vblocks=2` order, directly from mapped read-only bytes.
inline bool reorder_q4nx_up_gate_vblocks2(uint8_t* dst,
                                          const uint8_t* up_src,
                                          const uint8_t* gate_src,
                                          size_t one_bytes,
                                          int cols,
                                          int out_rows,
                                          int slice_rows) noexcept {
    if (!dst || !up_src || !gate_src || out_rows <= 0 || slice_rows <= 0 ||
        (out_rows % slice_rows) != 0 || (slice_rows % 64) != 0) {
        return false;
    }
    const size_t slices = static_cast<size_t>(out_rows / slice_rows);
    if (one_bytes == 0 || (one_bytes % slices) != 0) {
        return false;
    }
    const size_t sb = one_bytes / slices;
    for (size_t i = 0; i < slices; ++i) {
        if (!reorder_q4nx_vblocks2(dst + (2 * i) * sb, up_src + i * sb, sb, cols) ||
            !reorder_q4nx_vblocks2(dst + (2 * i + 1) * sb, gate_src + i * sb, sb, cols)) {
            return false;
        }
    }
    return true;
}

#if FLM_Q4NX_HAS_AVX512
inline namespace avx512 {
#else
inline namespace scalar {
#endif

inline float bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/// Round FP32 to BF16 (round-to-nearest-even, IEEE NaN-preserving).
inline uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

#ifndef FLM_Q4NX_HOST_STANDALONE
inline uint16_t* u16p(bf16* p) { return reinterpret_cast<uint16_t*>(p); }
inline const uint16_t* u16p(const bf16* p) { return reinterpret_cast<const uint16_t*>(p); }
#endif

#if defined(_WIN32)
#define FLM_AIE2_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define FLM_AIE2_EXPORT __attribute__((visibility("default")))
#else
#define FLM_AIE2_EXPORT
#endif

#if defined(__GNUC__) && !defined(_WIN32)
#define FLM_Q4NX_HIDDEN __attribute__((visibility("hidden")))
#else
#define FLM_Q4NX_HIDDEN
#endif

/// Physical core count for host kernels (override with FLM_PREFILL_THREADS).
FLM_Q4NX_HIDDEN inline int host_threads() {
    static const int nt = [] {
#ifdef _OPENMP
        int n = omp_get_max_threads();
#else
        int n = 1;
#endif
        const int cores = static_cast<int>(std::thread::hardware_concurrency()) / 2;
        if (cores > 0 && n > cores) n = cores;
        if (const char* env = std::getenv("FLM_PREFILL_THREADS")) {
            const int v = std::atoi(env);
            if (v > 0) n = v;
        }
        return n < 1 ? 1 : n;
    }();
    return nt;
}

constexpr int QB_ROWS = 32;
constexpr int QB_COLS = 256;
constexpr int QB_GROUP = 32;
constexpr int QB_BYTES = 5120;

/// \brief Read-only view over a 5120-byte Q4NX block matrix (Q4_0 signed or Q4_1 unsigned).
struct qmat {
    const uint8_t* base = nullptr;
    int rows = 0;          ///< output features N
    int cols = 0;          ///< input features K
    bool is_signed = true; ///< true = Q4_0 signed nibbles (zero mins), false = Q4_1 unsigned nibbles
    int vblocks = 2;       ///< vertical row-block interleave per column block
    int slice_rb = 0;      ///< row blocks per slice (0 = contiguous single slice)
    size_t slice_stride = 0;

    int row_blocks() const { return rows / QB_ROWS; }
    int col_blocks() const { return cols / QB_COLS; }

    const uint8_t* block(int rb, int cb) const {
        const int per_slice = slice_rb ? slice_rb : row_blocks();
        const int s = rb / per_slice;
        const int r = rb % per_slice;
        const size_t idx = static_cast<size_t>(r / vblocks) * vblocks * col_blocks()
                         + static_cast<size_t>(cb) * vblocks
                         + static_cast<size_t>(r % vblocks);
        return base + static_cast<size_t>(s) * slice_stride + idx * QB_BYTES;
    }

    size_t bytes() const {
        return static_cast<size_t>(row_blocks()) * static_cast<size_t>(col_blocks()) * QB_BYTES;
    }

    bool valid() const noexcept {
        if (base == nullptr ||
            rows < QB_ROWS || cols < QB_COLS ||
            (rows % QB_ROWS) != 0 || (cols % QB_COLS) != 0 ||
            vblocks <= 0 || slice_rb < 0) {
            return false;
        }
        const int rbs = row_blocks();
        const int cbs = col_blocks();
        const int per_slice = slice_rb ? slice_rb : rbs;
        if (per_slice < vblocks || (per_slice % vblocks) != 0) {
            return false;
        }
        if (slice_rb > 0) {
            if ((rbs % slice_rb) != 0) {
                return false;
            }
            const size_t min_stride =
                static_cast<size_t>(slice_rb) * static_cast<size_t>(cbs) * QB_BYTES;
            if (slice_stride < min_stride) {
                return false;
            }
        }
        return true;
    }
};

/// \brief Infer whether a loaded Q4NX matrix uses signed Q4_0 or unsigned Q4_1 nibbles.
/// Q4_1 stores non-zero min planes and non-negative scales; legacy Q4_0-in-Q4_1 stores an
/// all-zero min plane and signed scales.
inline bool detect_q4_signed(const qmat& m, bool fallback_signed) {
    if (!m.valid()) {
        return fallback_signed;
    }
    const int rbs = m.row_blocks();
    const int cbs = m.col_blocks();
    int checked = 0;
    bool saw_neg_scale = false;
    for (int rb = 0; rb < rbs && checked < 64; ++rb) {
        for (int cb = 0; cb < cbs && checked < 64; ++cb, ++checked) {
            const uint8_t* blk = m.block(rb, cb);
            const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* mins = scale + 8 * 32;
            for (int i = 0; i < 8 * 32; ++i) {
                if ((mins[i] & 0x7FFFu) != 0u) {
                    return false; // non-zero min plane => Q4_1 unsigned
                }
                if ((scale[i] & 0x8000u) != 0u && (scale[i] & 0x7FFFu) != 0u) {
                    saw_neg_scale = true;
                }
            }
        }
    }
    if (saw_neg_scale) {
        return true; // all-zero mins + negative scales => Q4_0 signed
    }
    return fallback_signed;
}

constexpr int QB32x128_ROWS = 32;
constexpr int QB32x128_COLS = 128;
constexpr int QB32x128_BYTES = 2560; // bf16 scales[4*32] + bf16 mins[4*32] + qs[2][128][8]

constexpr int QB16x128_ROWS = 16;
constexpr int QB16x128_COLS = 128;
constexpr int QB16x128_BYTES = 1280; // bf16 scales[4*16] + bf16 mins[4*16] + qs[128][8]

/// \brief Repack a plain row-major `[rb][cb128]` matrix of 32x128 (2560-byte) Q4NX blocks
/// into standard 32x256 (5120-byte) `vblocks=2` Q4NX blocks, optionally zero-padding rows
/// (multiple of 64) and/or columns (multiple of 256).
inline bool repack_q4nx_32x128_to_32x256_vblocks2(uint8_t* dst,
                                                  const uint8_t* src,
                                                  int src_rows,
                                                  int src_cols,
                                                  int dst_rows = -1,
                                                  int dst_cols = -1) {
    if (!dst || !src || src_rows <= 0 || src_cols <= 0) {
        return false;
    }
    if (dst_rows <= 0) dst_rows = src_rows;
    if (dst_cols <= 0) dst_cols = src_cols;
    if ((src_rows % QB32x128_ROWS) != 0 || (src_cols % QB32x128_COLS) != 0 ||
        dst_rows < src_rows || (dst_rows % (QB_ROWS * 2)) != 0 ||
        dst_cols < src_cols || (dst_cols % QB_COLS) != 0) {
        return false;
    }

    const int src_rbs = src_rows / QB32x128_ROWS;
    const int src_cbs128 = src_cols / QB32x128_COLS;
    const int dst_rbs = dst_rows / QB_ROWS;
    const int dst_cbs256 = dst_cols / QB_COLS;

    for (int rb = 0; rb < dst_rbs; ++rb) {
        for (int cb = 0; cb < dst_cbs256; ++cb) {
            const size_t dst_idx = static_cast<size_t>(rb / 2) * 2 * static_cast<size_t>(dst_cbs256)
                                 + static_cast<size_t>(cb) * 2
                                 + static_cast<size_t>(rb & 1);
            uint8_t* d = dst + dst_idx * QB_BYTES;
            std::memset(d, 0, QB_BYTES);
            if (rb >= src_rbs) {
                continue;
            }
            const int c_even = 2 * cb;
            if (c_even < src_cbs128) {
                const uint8_t* s0 = src + (static_cast<size_t>(rb) * src_cbs128 + c_even) * QB32x128_BYTES;
                std::memcpy(d + 0,    s0 + 0,    256);  // scales g=0..3
                std::memcpy(d + 512,  s0 + 256,  256);  // mins   g=0..3
                std::memcpy(d + 1024, s0 + 512,  1024); // qs p=0, c=0..127
                std::memcpy(d + 3072, s0 + 1536, 1024); // qs p=1, c=0..127
            }
            const int c_odd = 2 * cb + 1;
            if (c_odd < src_cbs128) {
                const uint8_t* s1 = src + (static_cast<size_t>(rb) * src_cbs128 + c_odd) * QB32x128_BYTES;
                std::memcpy(d + 256,  s1 + 0,    256);  // scales g=4..7
                std::memcpy(d + 768,  s1 + 256,  256);  // mins   g=4..7
                std::memcpy(d + 2048, s1 + 512,  1024); // qs p=0, c=128..255
                std::memcpy(d + 4096, s1 + 1536, 1024); // qs p=1, c=128..255
            }
        }
    }
    return true;
}

/// \brief Merge up to four 16x128 (1280-byte) Q4NX blocks `(tl, tr, bl, br)` into one
/// standard 32x256 (5120-byte) Q4NX block. Null quadrants contribute exact zeros.
inline void repack_q4nx_16x128_block_to_32x256(uint8_t* dst,
                                               const uint8_t* tl,
                                               const uint8_t* tr,
                                               const uint8_t* bl,
                                               const uint8_t* br) {
    std::memset(dst, 0, QB_BYTES);
    auto copy_sm = [](uint8_t* d_plane, const uint8_t* s_plane, int g_base, int row_byte_off) {
        for (int g = 0; g < 4; ++g) {
            std::memcpy(d_plane + static_cast<size_t>(g_base + g) * 64 + row_byte_off,
                        s_plane + static_cast<size_t>(g) * 32,
                        32);
        }
    };
    if (tl) {
        copy_sm(dst + 0,   tl + 0,   0, 0);
        copy_sm(dst + 512, tl + 128, 0, 0);
        std::memcpy(dst + 1024, tl + 256, 1024);
    }
    if (tr) {
        copy_sm(dst + 0,   tr + 0,   4, 0);
        copy_sm(dst + 512, tr + 128, 4, 0);
        std::memcpy(dst + 2048, tr + 256, 1024);
    }
    if (bl) {
        copy_sm(dst + 0,   bl + 0,   0, 32);
        copy_sm(dst + 512, bl + 128, 0, 32);
        std::memcpy(dst + 3072, bl + 256, 1024);
    }
    if (br) {
        copy_sm(dst + 0,   br + 0,   4, 32);
        copy_sm(dst + 512, br + 128, 4, 32);
        std::memcpy(dst + 4096, br + 256, 1024);
    }
}

/// \brief Repack a plain row-major `[rb16][cb128]` matrix of 16x128 (1280-byte) Q4NX blocks
/// into standard 32x256 (5120-byte) `vblocks=2` Q4NX blocks, optionally zero-padding rows
/// (multiple of 64) and/or columns (multiple of 256).
inline bool repack_q4nx_16x128_to_32x256_vblocks2(uint8_t* dst,
                                                  const uint8_t* src,
                                                  int src_rows,
                                                  int src_cols,
                                                  int dst_rows = -1,
                                                  int dst_cols = -1) {
    if (!dst || !src || src_rows <= 0 || src_cols <= 0) {
        return false;
    }
    if (dst_rows <= 0) dst_rows = src_rows;
    if (dst_cols <= 0) dst_cols = src_cols;
    if ((src_rows % QB16x128_ROWS) != 0 || (src_cols % QB16x128_COLS) != 0 ||
        dst_rows < src_rows || (dst_rows % (QB_ROWS * 2)) != 0 ||
        dst_cols < src_cols || (dst_cols % QB_COLS) != 0) {
        return false;
    }

    const int src_rb16 = src_rows / QB16x128_ROWS;
    const int src_cb128 = src_cols / QB16x128_COLS;
    const int dst_rb32 = dst_rows / QB_ROWS;
    const int dst_cb256 = dst_cols / QB_COLS;

    auto src_blk = [&](int r16, int c128) -> const uint8_t* {
        if (r16 < 0 || r16 >= src_rb16 || c128 < 0 || c128 >= src_cb128) {
            return nullptr;
        }
        return src + (static_cast<size_t>(r16) * src_cb128 + c128) * QB16x128_BYTES;
    };

    for (int rb = 0; rb < dst_rb32; ++rb) {
        for (int cb = 0; cb < dst_cb256; ++cb) {
            const size_t dst_idx = static_cast<size_t>(rb / 2) * 2 * static_cast<size_t>(dst_cb256)
                                 + static_cast<size_t>(cb) * 2
                                 + static_cast<size_t>(rb & 1);
            repack_q4nx_16x128_block_to_32x256(
                dst + dst_idx * QB_BYTES,
                src_blk(2 * rb,     2 * cb),
                src_blk(2 * rb,     2 * cb + 1),
                src_blk(2 * rb + 1, 2 * cb),
                src_blk(2 * rb + 1, 2 * cb + 1));
        }
    }
    return true;
}

/// \brief Repack separate 16x128 Q4NX `up_proj` and `gate_proj` tensors into interleaved
/// `[up_slice, gate_slice]` pairs of `slice_rows` rows in 32x256 `vblocks=2` layout (optionally
/// zero-padding columns from `src_cols` to `dst_cols`) for fused hybrid/NPU GeGLU or SwiGLU decode.
inline bool repack_q4nx_16x128_up_gate_vblocks2(uint8_t* dst,
                                                const uint8_t* src_up,
                                                const uint8_t* src_gate,
                                                int rows,
                                                int src_cols,
                                                int dst_cols,
                                                int slice_rows) {
    if (!dst || !src_up || !src_gate || rows <= 0 || src_cols <= 0 || dst_cols <= 0 || slice_rows <= 0) {
        return false;
    }
    if ((rows % slice_rows) != 0 || (slice_rows % (QB_ROWS * 2)) != 0 ||
        (src_cols % QB16x128_COLS) != 0 || dst_cols < src_cols || (dst_cols % QB_COLS) != 0) {
        return false;
    }
    const int num_slices = rows / slice_rows;
    const size_t src_slice_bytes =
        static_cast<size_t>(slice_rows / QB16x128_ROWS) * static_cast<size_t>(src_cols / QB16x128_COLS) * QB16x128_BYTES;
    const size_t dst_slice_bytes =
        static_cast<size_t>(slice_rows / QB_ROWS) * static_cast<size_t>(dst_cols / QB_COLS) * QB_BYTES;
    for (int s = 0; s < num_slices; ++s) {
        if (!repack_q4nx_16x128_to_32x256_vblocks2(
                dst + static_cast<size_t>(2 * s) * dst_slice_bytes,
                src_up + static_cast<size_t>(s) * src_slice_bytes,
                slice_rows, src_cols, slice_rows, dst_cols)) {
            return false;
        }
        if (!repack_q4nx_16x128_to_32x256_vblocks2(
                dst + static_cast<size_t>(2 * s + 1) * dst_slice_bytes,
                src_gate + static_cast<size_t>(s) * src_slice_bytes,
                slice_rows, src_cols, slice_rows, dst_cols)) {
            return false;
        }
    }
    return true;
}

#if FLM_Q4NX_HAS_AVX512
inline __m256i f2bf_512(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __mmask16 is_nan = _mm512_cmpgt_epu32_mask(
        _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF)),
        _mm512_set1_epi32(0x7F800000));
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_srli_epi32(
        _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb)), 16);
    const __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x0040));
    return _mm512_cvtepi32_epi16(_mm512_mask_blend_epi32(is_nan, rounded, nan_val));
}

inline void transpose_16x16_u16_store(uint16_t* dst, size_t stride, const __m256i in[16]) {
    __m256i t0[16], t1[16], t2[16];
    for (int k = 0; k < 8; k++) {
        t0[2 * k]     = _mm256_unpacklo_epi16(in[2 * k], in[2 * k + 1]);
        t0[2 * k + 1] = _mm256_unpackhi_epi16(in[2 * k], in[2 * k + 1]);
    }
    for (int q = 0; q < 4; q++) {
        t1[4 * q + 0] = _mm256_unpacklo_epi32(t0[4 * q + 0], t0[4 * q + 2]);
        t1[4 * q + 1] = _mm256_unpackhi_epi32(t0[4 * q + 0], t0[4 * q + 2]);
        t1[4 * q + 2] = _mm256_unpacklo_epi32(t0[4 * q + 1], t0[4 * q + 3]);
        t1[4 * q + 3] = _mm256_unpackhi_epi32(t0[4 * q + 1], t0[4 * q + 3]);
    }
    for (int h = 0; h < 2; h++) {
        for (int b = 0; b < 4; b++) {
            t2[8 * h + 2 * b + 0] = _mm256_unpacklo_epi64(t1[8 * h + b], t1[8 * h + 4 + b]);
            t2[8 * h + 2 * b + 1] = _mm256_unpackhi_epi64(t1[8 * h + b], t1[8 * h + 4 + b]);
        }
    }
    for (int r = 0; r < 8; r++) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(r) * stride),
                            _mm256_permute2x128_si256(t2[r], t2[8 + r], 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<size_t>(r + 8) * stride),
                            _mm256_permute2x128_si256(t2[r], t2[8 + r], 0x31));
    }
}

FLM_Q4NX_HIDDEN inline bool host_has_avx512_bf16() {
    static const bool has = []() -> bool {
#if FLM_Q4NX_HAS_RUNTIME_BF16
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512bf16") != 0;
#else
        return false;
#endif
    }();
    return has;
}

inline void dequant_block_cb(float* dst_cb, const qmat& m, int rb, int cb) {
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m128i nib88 = _mm_set1_epi8(static_cast<char>(0x88));
    const __m512 neg8 = _mm512_set1_ps(-8.0f);
    const uint8_t* blk = m.block(rb, cb);
    const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
    const uint16_t* mins = scale + 8 * 32;
    const uint8_t* qs = blk + 1024;
    if (m.is_signed) {
        for (int g = 0; g < 8; g++) {
            __m512 s[2], bias[2];
            for (int p = 0; p < 2; p++) {
                __m256i sb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + p * 16));
                s[p] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb), 16));
                bias[p] = _mm512_mul_ps(s[p], neg8);
            }
            for (int c = g * QB_GROUP; c < (g + 1) * QB_GROUP; c++) {
                float* out = dst_cb + static_cast<size_t>(c) * QB_ROWS;
                for (int p = 0; p < 2; p++) {
                    __m128i b8 = _mm_xor_si128(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + (static_cast<size_t>(p) * QB_COLS + c) * 8)),
                        nib88);
                    __m128i lo = _mm_and_si128(b8, nib);
                    __m128i hi = _mm_and_si128(_mm_srli_epi16(b8, 4), nib);
                    __m128i rows16 = _mm_unpacklo_epi8(lo, hi);
                    __m512 w = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(rows16)), s[p], bias[p]);
                    _mm512_storeu_ps(out + p * 16, w);
                }
            }
        }
    } else {
        for (int g = 0; g < 8; g++) {
            __m512 s[2], z[2];
            for (int p = 0; p < 2; p++) {
                __m256i sb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + p * 16));
                __m256i zb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32 + p * 16));
                s[p] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb), 16));
                z[p] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb), 16));
            }
            for (int c = g * QB_GROUP; c < (g + 1) * QB_GROUP; c++) {
                float* out = dst_cb + static_cast<size_t>(c) * QB_ROWS;
                for (int p = 0; p < 2; p++) {
                    __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + (static_cast<size_t>(p) * QB_COLS + c) * 8));
                    __m128i lo = _mm_and_si128(b8, nib);
                    __m128i hi = _mm_and_si128(_mm_srli_epi16(b8, 4), nib);
                    __m128i rows16 = _mm_unpacklo_epi8(lo, hi);
                    __m512 w = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(rows16)), s[p], z[p]);
                    _mm512_storeu_ps(out + p * 16, w);
                }
            }
        }
    }
}

inline void dequant_block_row(float* dst, const qmat& m, int rb) {
    const int cbs = m.cols / QB_COLS;
    for (int cb = 0; cb < cbs; cb++) {
        dequant_block_cb(dst + static_cast<size_t>(cb * QB_COLS) * QB_ROWS, m, rb, cb);
    }
}

#if FLM_Q4NX_HAS_RUNTIME_BF16
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void dequant_block_to_tile_bf16(uint16_t (&tile)[QB_ROWS][QB_COLS], const uint8_t* blk, bool is_signed) {
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m128i nib88 = _mm_set1_epi8(static_cast<char>(0x88));
    const __m512 neg8 = _mm512_set1_ps(-8.0f);
    const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
    const uint16_t* mins = scale + 8 * 32;
    const uint8_t* qs = blk + 1024;
    __m256i cols_p0[16];
    __m256i cols_p1[16];

    if (is_signed) {
        for (int g = 0; g < 8; g++) {
            __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32));
            __m256i sb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16));
            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb0), 16));
            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb1), 16));
            __m512 z0 = _mm512_mul_ps(s0, neg8);
            __m512 z1 = _mm512_mul_ps(s1, neg8);
            for (int half = 0; half < 2; half++) {
                const int c_base = g * QB_GROUP + half * 16;
                const uint8_t* qp0 = qs + static_cast<size_t>(c_base) * 8;
                const uint8_t* qp1 = qp0 + static_cast<size_t>(QB_COLS) * 8;
                for (int j = 0; j < 16; j++) {
                    __m128i b0 = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp0 + j * 8)), nib88);
                    __m128i r0 = _mm_unpacklo_epi8(_mm_and_si128(b0, nib), _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
                    __m512 v0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0)), s0, z0);

                    __m128i b1 = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp1 + j * 8)), nib88);
                    __m128i r1 = _mm_unpacklo_epi8(_mm_and_si128(b1, nib), _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
                    __m512 v1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1)), s1, z1);

                    __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
                    __m512i both;
                    std::memcpy(&both, &bh, sizeof(both));
                    cols_p0[j] = _mm512_castsi512_si256(both);
                    cols_p1[j] = _mm512_extracti64x4_epi64(both, 1);
                }
                transpose_16x16_u16_store(&tile[0][c_base], QB_COLS, cols_p0);
                transpose_16x16_u16_store(&tile[16][c_base], QB_COLS, cols_p1);
            }
        }
    } else {
        for (int g = 0; g < 8; g++) {
            __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32));
            __m256i sb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16));
            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb0), 16));
            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb1), 16));
            __m256i zb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32));
            __m256i zb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32 + 16));
            __m512 z0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb0), 16));
            __m512 z1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb1), 16));
            for (int half = 0; half < 2; half++) {
                const int c_base = g * QB_GROUP + half * 16;
                const uint8_t* qp0 = qs + static_cast<size_t>(c_base) * 8;
                const uint8_t* qp1 = qp0 + static_cast<size_t>(QB_COLS) * 8;
                for (int j = 0; j < 16; j++) {
                    __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp0 + j * 8));
                    __m128i r0 = _mm_unpacklo_epi8(_mm_and_si128(b0, nib), _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
                    __m512 v0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0)), s0, z0);

                    __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp1 + j * 8));
                    __m128i r1 = _mm_unpacklo_epi8(_mm_and_si128(b1, nib), _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
                    __m512 v1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1)), s1, z1);

                    __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
                    __m512i both;
                    std::memcpy(&both, &bh, sizeof(both));
                    cols_p0[j] = _mm512_castsi512_si256(both);
                    cols_p1[j] = _mm512_extracti64x4_epi64(both, 1);
                }
                transpose_16x16_u16_store(&tile[0][c_base], QB_COLS, cols_p0);
                transpose_16x16_u16_store(&tile[16][c_base], QB_COLS, cols_p1);
            }
        }
    }
}
#endif

inline void dequant_block_to_tile_avx512(uint16_t (&tile)[QB_ROWS][QB_COLS], const uint8_t* blk, bool is_signed) {
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m128i nib88 = _mm_set1_epi8(static_cast<char>(0x88));
    const __m512 neg8 = _mm512_set1_ps(-8.0f);
    const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
    const uint16_t* mins = scale + 8 * 32;
    const uint8_t* qs = blk + 1024;
    __m256i cols_p0[16];
    __m256i cols_p1[16];

    if (is_signed) {
        for (int g = 0; g < 8; g++) {
            __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32));
            __m256i sb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16));
            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb0), 16));
            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb1), 16));
            __m512 z0 = _mm512_mul_ps(s0, neg8);
            __m512 z1 = _mm512_mul_ps(s1, neg8);
            for (int half = 0; half < 2; half++) {
                const int c_base = g * QB_GROUP + half * 16;
                const uint8_t* qp0 = qs + static_cast<size_t>(c_base) * 8;
                const uint8_t* qp1 = qp0 + static_cast<size_t>(QB_COLS) * 8;
                for (int j = 0; j < 16; j++) {
                    __m128i b0 = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp0 + j * 8)), nib88);
                    __m128i r0 = _mm_unpacklo_epi8(_mm_and_si128(b0, nib), _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
                    cols_p0[j] = f2bf_512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0)), s0, z0));

                    __m128i b1 = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp1 + j * 8)), nib88);
                    __m128i r1 = _mm_unpacklo_epi8(_mm_and_si128(b1, nib), _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
                    cols_p1[j] = f2bf_512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1)), s1, z1));
                }
                transpose_16x16_u16_store(&tile[0][c_base], QB_COLS, cols_p0);
                transpose_16x16_u16_store(&tile[16][c_base], QB_COLS, cols_p1);
            }
        }
    } else {
        for (int g = 0; g < 8; g++) {
            __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32));
            __m256i sb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16));
            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb0), 16));
            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb1), 16));
            __m256i zb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32));
            __m256i zb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32 + 16));
            __m512 z0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb0), 16));
            __m512 z1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb1), 16));
            for (int half = 0; half < 2; half++) {
                const int c_base = g * QB_GROUP + half * 16;
                const uint8_t* qp0 = qs + static_cast<size_t>(c_base) * 8;
                const uint8_t* qp1 = qp0 + static_cast<size_t>(QB_COLS) * 8;
                for (int j = 0; j < 16; j++) {
                    __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp0 + j * 8));
                    __m128i r0 = _mm_unpacklo_epi8(_mm_and_si128(b0, nib), _mm_and_si128(_mm_srli_epi16(b0, 4), nib));
                    cols_p0[j] = f2bf_512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0)), s0, z0));

                    __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp1 + j * 8));
                    __m128i r1 = _mm_unpacklo_epi8(_mm_and_si128(b1, nib), _mm_and_si128(_mm_srli_epi16(b1, 4), nib));
                    cols_p1[j] = f2bf_512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1)), s1, z1));
                }
                transpose_16x16_u16_store(&tile[0][c_base], QB_COLS, cols_p0);
                transpose_16x16_u16_store(&tile[16][c_base], QB_COLS, cols_p1);
            }
        }
    }
}

inline void dequant_submatrix_bf16(uint16_t* dst, const qmat& m, int n0, int k0, int n_tile, int k_tile, int dst_stride = -1) {
    if (!dst || !m.valid() || n0 < 0 || k0 < 0 || n_tile <= 0 || k_tile <= 0 ||
        n0 > m.rows - n_tile || k0 > m.cols - k_tile ||
        (n0 % QB_ROWS) != 0 || (n_tile % QB_ROWS) != 0 ||
        (k0 % QB_COLS) != 0 || (k_tile % QB_COLS) != 0) {
        return;
    }
    const size_t row_stride = static_cast<size_t>(dst_stride > 0 ? dst_stride : k_tile);
    if (row_stride < static_cast<size_t>(k_tile)) {
        return;
    }
    const int rb0 = n0 / QB_ROWS;
    const int rb_cnt = n_tile / QB_ROWS;
    const int cb0 = k0 / QB_COLS;
    const int cb_cnt = k_tile / QB_COLS;
    const bool use_bf16 = host_has_avx512_bf16();

    // Stage each 32x256 block into a 16 KB L1-resident tile before sequential row copies into `dst`
    // to eliminate 4 KB L1D set-associativity conflict misses at large power-of-two `row_stride`.
    #pragma omp parallel for num_threads(host_threads()) schedule(static)
    for (int rbi = 0; rbi < rb_cnt; rbi++) {
        alignas(64) uint16_t tile[QB_ROWS][QB_COLS];
        const int rb = rb0 + rbi;
        for (int cbi = 0; cbi < cb_cnt; cbi++) {
            const uint8_t* blk = m.block(rb, cb0 + cbi);
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                dequant_block_to_tile_bf16(tile, blk, m.is_signed);
            } else
#endif
            {
                (void)use_bf16;
                dequant_block_to_tile_avx512(tile, blk, m.is_signed);
            }
            const size_t col_off = static_cast<size_t>(cbi) * QB_COLS;
            uint16_t* row_base = dst + static_cast<size_t>(rbi) * QB_ROWS * row_stride + col_off;
            for (int r = 0; r < QB_ROWS; r++) {
                std::memcpy(row_base + static_cast<size_t>(r) * row_stride,
                            tile[r],
                            static_cast<size_t>(QB_COLS) * sizeof(uint16_t));
            }
        }
    }
}

inline void prep_x_gsums_bf16(std::vector<float>& x_gsum, const uint16_t* x, int K) {
    const int ng = K / QB_GROUP;
    if (static_cast<int>(x_gsum.size()) < ng) x_gsum.resize(static_cast<size_t>(ng));
    for (int g = 0; g < ng; g++) {
        const uint16_t* xg = x + static_cast<size_t>(g) * QB_GROUP;
        __m512 lo = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg))), 16));
        __m512 hi = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg + 16))), 16));
        x_gsum[g] = _mm512_reduce_add_ps(_mm512_add_ps(lo, hi));
    }
}

inline void prep_x_f32_and_gsums(std::vector<float>& xf, std::vector<float>& x_gsum, const uint16_t* x, int K, bool need_gsum) {
    if (static_cast<int>(xf.size()) < K) xf.resize(static_cast<size_t>(K));
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + k));
        __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16));
        _mm512_storeu_ps(xf.data() + k, fv);
    }
    for (; k < K; k++) xf[k] = bf2f(x[k]);

    if (need_gsum) {
        const int ng = K / QB_GROUP;
        if (static_cast<int>(x_gsum.size()) < ng) x_gsum.resize(static_cast<size_t>(ng));
        for (int g = 0; g < ng; g++) {
            const float* xg = xf.data() + static_cast<size_t>(g) * QB_GROUP;
            __m512 s = _mm512_add_ps(_mm512_loadu_ps(xg), _mm512_loadu_ps(xg + 16));
            x_gsum[g] = _mm512_reduce_add_ps(s);
        }
    }
}

#if FLM_Q4NX_HAS_RUNTIME_BF16
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline __m512 dpbf16_nibble_pair(__m512 acc, __m512bh xv, const uint8_t* q_ptr, __m128i nib, __m512i lut512) {
    __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_ptr));
    __m128i lo = _mm_and_si128(b16, nib);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b16, 4), nib);
    __m128i rows_c0 = _mm_unpacklo_epi8(lo, hi);
    __m128i rows_c1 = _mm_unpackhi_epi8(lo, hi);
    __m128i p_lo = _mm_unpacklo_epi8(rows_c0, rows_c1);
    __m128i p_hi = _mm_unpackhi_epi8(rows_c0, rows_c1);
    __m256i p32 = _mm256_inserti128_si256(_mm256_castsi128_si256(p_lo), p_hi, 1);
    __m512i w_i16 = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(p32), lut512);
    __m512bh w_bh;
    std::memcpy(&w_bh, &w_i16, sizeof(w_bh));
    return _mm512_dpbf16_ps(acc, xv, w_bh);
}

FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void matmul_vec_row_block_bf16(const qmat& W, int rb, const uint16_t* x_bf16, const float* x_gsum,
                                      __m512& a0, __m512& a1) {
    alignas(64) const uint16_t kLutSigned[32] = {
        0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0xC100, 0xC0E0, 0xC0C0, 0xC0A0, 0xC080, 0xC040, 0xC000, 0xBF80,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    alignas(64) const uint16_t kLutUnsigned[32] = {
        0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0x4100, 0x4110, 0x4120, 0x4130, 0x4140, 0x4150, 0x4160, 0x4170,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const int cbs = W.cols / QB_COLS;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m512i lut = _mm512_load_si512(W.is_signed ? kLutSigned : kLutUnsigned);
    a0 = _mm512_setzero_ps();
    a1 = _mm512_setzero_ps();

    for (int cb = 0; cb < cbs; cb++) {
        const uint8_t* blk = W.block(rb, cb);
        const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
        const uint16_t* mins = scale + 8 * 32;
        const uint8_t* qs = blk + 1024;
        const uint16_t* xb = x_bf16 + static_cast<size_t>(cb) * QB_COLS;
        for (int g = 0; g < 8; g++) {
            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32))), 16));
            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16))), 16));

            __m512 ga0 = _mm512_setzero_ps();
            __m512 ga1 = _mm512_setzero_ps();
            const uint16_t* xg = xb + g * QB_GROUP;
            const uint8_t* q0 = qs + static_cast<size_t>(g) * QB_GROUP * 8;
            const uint8_t* q1 = q0 + static_cast<size_t>(QB_COLS) * 8;

            for (int c = 0; c < QB_GROUP; c += 2) {
                uint32_t xp;
                std::memcpy(&xp, xg + c, sizeof(xp));
                __m512i xv_i = _mm512_set1_epi32(static_cast<int>(xp));
                __m512bh xv;
                std::memcpy(&xv, &xv_i, sizeof(xv));
                ga0 = dpbf16_nibble_pair(ga0, xv, q0 + c * 8, nib, lut);
                ga1 = dpbf16_nibble_pair(ga1, xv, q1 + c * 8, nib, lut);
            }

            a0 = _mm512_fmadd_ps(ga0, s0, a0);
            a1 = _mm512_fmadd_ps(ga1, s1, a1);
            if (!W.is_signed) {
                __m512 z0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32))), 16));
                __m512 z1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32 + 16))), 16));
                const __m512 xgv = _mm512_set1_ps(x_gsum[static_cast<size_t>(cb) * 8 + g]);
                a0 = _mm512_fmadd_ps(xgv, z0, a0);
                a1 = _mm512_fmadd_ps(xgv, z1, a1);
            }
        }
    }
}

FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void matmul_vec_row_pair_bf16(const qmat& W, int rb0, int rb1, const uint16_t* x_bf16, const float* x_gsum,
                                     __m512& a00, __m512& a01, __m512& a10, __m512& a11) {
    alignas(64) const uint16_t kLutSigned[32] = {
        0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0xC100, 0xC0E0, 0xC0C0, 0xC0A0, 0xC080, 0xC040, 0xC000, 0xBF80,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    alignas(64) const uint16_t kLutUnsigned[32] = {
        0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0x4100, 0x4110, 0x4120, 0x4130, 0x4140, 0x4150, 0x4160, 0x4170,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const int cbs = W.cols / QB_COLS;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m512i lut = _mm512_load_si512(W.is_signed ? kLutSigned : kLutUnsigned);
    a00 = _mm512_setzero_ps();
    a01 = _mm512_setzero_ps();
    a10 = _mm512_setzero_ps();
    a11 = _mm512_setzero_ps();

    for (int cb = 0; cb < cbs; cb++) {
        const uint8_t* blk0 = W.block(rb0, cb);
        const uint8_t* blk1 = W.block(rb1, cb);
        const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(blk0);
        const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(blk1);
        const uint16_t* mn0 = sc0 + 8 * 32;
        const uint16_t* mn1 = sc1 + 8 * 32;
        const uint8_t* qs0 = blk0 + 1024;
        const uint8_t* qs1 = blk1 + 1024;
        const uint16_t* xb = x_bf16 + static_cast<size_t>(cb) * QB_COLS;

        for (int g = 0; g < 8; g++) {
            __m512 ga00 = _mm512_setzero_ps();
            __m512 ga01 = _mm512_setzero_ps();
            __m512 ga10 = _mm512_setzero_ps();
            __m512 ga11 = _mm512_setzero_ps();
            const uint16_t* xg = xb + g * QB_GROUP;
            const size_t g_off = static_cast<size_t>(g) * QB_GROUP * 8;
            const uint8_t* q00 = qs0 + g_off;
            const uint8_t* q01 = q00 + static_cast<size_t>(QB_COLS) * 8;
            const uint8_t* q10 = qs1 + g_off;
            const uint8_t* q11 = q10 + static_cast<size_t>(QB_COLS) * 8;

            for (int c = 0; c < QB_GROUP; c += 2) {
                uint32_t xp;
                std::memcpy(&xp, xg + c, sizeof(xp));
                __m512i xv_i = _mm512_set1_epi32(static_cast<int>(xp));
                __m512bh xv;
                std::memcpy(&xv, &xv_i, sizeof(xv));
                ga00 = dpbf16_nibble_pair(ga00, xv, q00 + c * 8, nib, lut);
                ga01 = dpbf16_nibble_pair(ga01, xv, q01 + c * 8, nib, lut);
                ga10 = dpbf16_nibble_pair(ga10, xv, q10 + c * 8, nib, lut);
                ga11 = dpbf16_nibble_pair(ga11, xv, q11 + c * 8, nib, lut);
            }

            __m512 s00 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc0 + g * 32))), 16));
            __m512 s01 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc0 + g * 32 + 16))), 16));
            __m512 s10 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc1 + g * 32))), 16));
            __m512 s11 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc1 + g * 32 + 16))), 16));

            a00 = _mm512_fmadd_ps(ga00, s00, a00);
            a01 = _mm512_fmadd_ps(ga01, s01, a01);
            a10 = _mm512_fmadd_ps(ga10, s10, a10);
            a11 = _mm512_fmadd_ps(ga11, s11, a11);

            if (!W.is_signed) {
                const __m512 xgv = _mm512_set1_ps(x_gsum[static_cast<size_t>(cb) * 8 + g]);
                __m512 z00 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn0 + g * 32))), 16));
                __m512 z01 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn0 + g * 32 + 16))), 16));
                __m512 z10 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn1 + g * 32))), 16));
                __m512 z11 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn1 + g * 32 + 16))), 16));
                a00 = _mm512_fmadd_ps(xgv, z00, a00);
                a01 = _mm512_fmadd_ps(xgv, z01, a01);
                a10 = _mm512_fmadd_ps(xgv, z10, a10);
                a11 = _mm512_fmadd_ps(xgv, z11, a11);
            }
        }
    }
}
#endif

inline void matmul_vec_row_block_avx512(const qmat& W, int rb, const float* xr, const float* x_gsum,
                                        __m512& a0, __m512& a1) {
    const int cbs = W.cols / QB_COLS;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m128i nib88 = _mm_set1_epi8(static_cast<char>(0x88));
    a0 = _mm512_setzero_ps();
    a1 = _mm512_setzero_ps();
    if (W.is_signed) {
        for (int cb = 0; cb < cbs; cb++) {
            const uint8_t* blk = W.block(rb, cb);
            const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
            const uint8_t* qs = blk + 1024;
            const float* xb = xr + static_cast<size_t>(cb) * QB_COLS;
            const float* gs_cb = x_gsum + static_cast<size_t>(cb) * 8;
            for (int g = 0; g < 8; g++) {
                __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32));
                __m256i sb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16));
                __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb0), 16));
                __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb1), 16));

                __m512 ga0a = _mm512_setzero_ps();
                __m512 ga0b = _mm512_setzero_ps();
                __m512 ga1a = _mm512_setzero_ps();
                __m512 ga1b = _mm512_setzero_ps();
                const float* xg = xb + g * QB_GROUP;
                const uint8_t* q0 = qs + static_cast<size_t>(g) * QB_GROUP * 8;
                const uint8_t* q1 = q0 + static_cast<size_t>(QB_COLS) * 8;

                for (int c = 0; c < QB_GROUP; c += 2) {
                    const __m512 xv0 = _mm512_set1_ps(xg[c]);
                    const __m512 xv1 = _mm512_set1_ps(xg[c + 1]);

                    __m128i b0a = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + c * 8)), nib88);
                    __m128i r0a = _mm_unpacklo_epi8(_mm_and_si128(b0a, nib), _mm_and_si128(_mm_srli_epi16(b0a, 4), nib));
                    ga0a = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0a)), ga0a);

                    __m128i b0b = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + (c + 1) * 8)), nib88);
                    __m128i r0b = _mm_unpacklo_epi8(_mm_and_si128(b0b, nib), _mm_and_si128(_mm_srli_epi16(b0b, 4), nib));
                    ga0b = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0b)), ga0b);

                    __m128i b1a = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + c * 8)), nib88);
                    __m128i r1a = _mm_unpacklo_epi8(_mm_and_si128(b1a, nib), _mm_and_si128(_mm_srli_epi16(b1a, 4), nib));
                    ga1a = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1a)), ga1a);

                    __m128i b1b = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + (c + 1) * 8)), nib88);
                    __m128i r1b = _mm_unpacklo_epi8(_mm_and_si128(b1b, nib), _mm_and_si128(_mm_srli_epi16(b1b, 4), nib));
                    ga1b = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1b)), ga1b);
                }

                const __m512 bias = _mm512_set1_ps(8.0f * gs_cb[g]);
                a0 = _mm512_fmadd_ps(_mm512_sub_ps(_mm512_add_ps(ga0a, ga0b), bias), s0, a0);
                a1 = _mm512_fmadd_ps(_mm512_sub_ps(_mm512_add_ps(ga1a, ga1b), bias), s1, a1);
            }
        }
    } else {
        for (int cb = 0; cb < cbs; cb++) {
            const uint8_t* blk = W.block(rb, cb);
            const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* mins = scale + 8 * 32;
            const uint8_t* qs = blk + 1024;
            const float* xb = xr + static_cast<size_t>(cb) * QB_COLS;
            const float* gs_cb = x_gsum + static_cast<size_t>(cb) * 8;
            for (int g = 0; g < 8; g++) {
                __m256i sb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32));
                __m256i sb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(scale + g * 32 + 16));
                __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb0), 16));
                __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb1), 16));
                __m256i zb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32));
                __m256i zb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mins + g * 32 + 16));
                __m512 z0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb0), 16));
                __m512 z1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(zb1), 16));

                __m512 ga0a = _mm512_setzero_ps();
                __m512 ga0b = _mm512_setzero_ps();
                __m512 ga1a = _mm512_setzero_ps();
                __m512 ga1b = _mm512_setzero_ps();
                const float* xg = xb + g * QB_GROUP;
                const uint8_t* q0 = qs + static_cast<size_t>(g) * QB_GROUP * 8;
                const uint8_t* q1 = q0 + static_cast<size_t>(QB_COLS) * 8;

                for (int c = 0; c < QB_GROUP; c += 2) {
                    const __m512 xv0 = _mm512_set1_ps(xg[c]);
                    const __m512 xv1 = _mm512_set1_ps(xg[c + 1]);

                    __m128i b0a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + c * 8));
                    __m128i r0a = _mm_unpacklo_epi8(_mm_and_si128(b0a, nib), _mm_and_si128(_mm_srli_epi16(b0a, 4), nib));
                    ga0a = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0a)), ga0a);

                    __m128i b0b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + (c + 1) * 8));
                    __m128i r0b = _mm_unpacklo_epi8(_mm_and_si128(b0b, nib), _mm_and_si128(_mm_srli_epi16(b0b, 4), nib));
                    ga0b = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0b)), ga0b);

                    __m128i b1a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + c * 8));
                    __m128i r1a = _mm_unpacklo_epi8(_mm_and_si128(b1a, nib), _mm_and_si128(_mm_srli_epi16(b1a, 4), nib));
                    ga1a = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1a)), ga1a);

                    __m128i b1b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + (c + 1) * 8));
                    __m128i r1b = _mm_unpacklo_epi8(_mm_and_si128(b1b, nib), _mm_and_si128(_mm_srli_epi16(b1b, 4), nib));
                    ga1b = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1b)), ga1b);
                }

                a0 = _mm512_fmadd_ps(_mm512_add_ps(ga0a, ga0b), s0, a0);
                a1 = _mm512_fmadd_ps(_mm512_add_ps(ga1a, ga1b), s1, a1);
                const __m512 xgv = _mm512_set1_ps(gs_cb[g]);
                a0 = _mm512_fmadd_ps(xgv, z0, a0);
                a1 = _mm512_fmadd_ps(xgv, z1, a1);
            }
        }
    }
}

inline void matmul_vec_row_pair_avx512(const qmat& W, int rb0, int rb1, const float* xr, const float* x_gsum,
                                       __m512& a00, __m512& a01, __m512& a10, __m512& a11) {
    const int cbs = W.cols / QB_COLS;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m128i nib88 = _mm_set1_epi8(static_cast<char>(0x88));
    a00 = _mm512_setzero_ps();
    a01 = _mm512_setzero_ps();
    a10 = _mm512_setzero_ps();
    a11 = _mm512_setzero_ps();

    for (int cb = 0; cb < cbs; cb++) {
        const uint8_t* blk0 = W.block(rb0, cb);
        const uint8_t* blk1 = W.block(rb1, cb);
        const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(blk0);
        const uint16_t* sc1 = reinterpret_cast<const uint16_t*>(blk1);
        const uint16_t* mn0 = sc0 + 8 * 32;
        const uint16_t* mn1 = sc1 + 8 * 32;
        const uint8_t* qs0 = blk0 + 1024;
        const uint8_t* qs1 = blk1 + 1024;
        const float* xb = xr + static_cast<size_t>(cb) * QB_COLS;
        const float* gs_cb = x_gsum + static_cast<size_t>(cb) * 8;

        for (int g = 0; g < 8; g++) {
            __m512 ga00 = _mm512_setzero_ps();
            __m512 ga01 = _mm512_setzero_ps();
            __m512 ga10 = _mm512_setzero_ps();
            __m512 ga11 = _mm512_setzero_ps();
            const float* xg = xb + g * QB_GROUP;
            const size_t g_off = static_cast<size_t>(g) * QB_GROUP * 8;
            const uint8_t* q00 = qs0 + g_off;
            const uint8_t* q01 = q00 + static_cast<size_t>(QB_COLS) * 8;
            const uint8_t* q10 = qs1 + g_off;
            const uint8_t* q11 = q10 + static_cast<size_t>(QB_COLS) * 8;

            if (W.is_signed) {
                for (int c = 0; c < QB_GROUP; c++) {
                    const __m512 xv = _mm512_set1_ps(xg[c]);
                    __m128i b00 = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q00 + c * 8)), nib88);
                    __m128i r00 = _mm_unpacklo_epi8(_mm_and_si128(b00, nib), _mm_and_si128(_mm_srli_epi16(b00, 4), nib));
                    ga00 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r00)), ga00);

                    __m128i b01 = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q01 + c * 8)), nib88);
                    __m128i r01 = _mm_unpacklo_epi8(_mm_and_si128(b01, nib), _mm_and_si128(_mm_srli_epi16(b01, 4), nib));
                    ga01 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r01)), ga01);

                    __m128i b10 = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q10 + c * 8)), nib88);
                    __m128i r10 = _mm_unpacklo_epi8(_mm_and_si128(b10, nib), _mm_and_si128(_mm_srli_epi16(b10, 4), nib));
                    ga10 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r10)), ga10);

                    __m128i b11 = _mm_xor_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q11 + c * 8)), nib88);
                    __m128i r11 = _mm_unpacklo_epi8(_mm_and_si128(b11, nib), _mm_and_si128(_mm_srli_epi16(b11, 4), nib));
                    ga11 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r11)), ga11);
                }
                const __m512 bias = _mm512_set1_ps(8.0f * gs_cb[g]);
                ga00 = _mm512_sub_ps(ga00, bias);
                ga01 = _mm512_sub_ps(ga01, bias);
                ga10 = _mm512_sub_ps(ga10, bias);
                ga11 = _mm512_sub_ps(ga11, bias);
            } else {
                for (int c = 0; c < QB_GROUP; c++) {
                    const __m512 xv = _mm512_set1_ps(xg[c]);
                    __m128i b00 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q00 + c * 8));
                    __m128i r00 = _mm_unpacklo_epi8(_mm_and_si128(b00, nib), _mm_and_si128(_mm_srli_epi16(b00, 4), nib));
                    ga00 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r00)), ga00);

                    __m128i b01 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q01 + c * 8));
                    __m128i r01 = _mm_unpacklo_epi8(_mm_and_si128(b01, nib), _mm_and_si128(_mm_srli_epi16(b01, 4), nib));
                    ga01 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r01)), ga01);

                    __m128i b10 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q10 + c * 8));
                    __m128i r10 = _mm_unpacklo_epi8(_mm_and_si128(b10, nib), _mm_and_si128(_mm_srli_epi16(b10, 4), nib));
                    ga10 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r10)), ga10);

                    __m128i b11 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q11 + c * 8));
                    __m128i r11 = _mm_unpacklo_epi8(_mm_and_si128(b11, nib), _mm_and_si128(_mm_srli_epi16(b11, 4), nib));
                    ga11 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r11)), ga11);
                }
            }

            __m512 s00 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc0 + g * 32))), 16));
            __m512 s01 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc0 + g * 32 + 16))), 16));
            __m512 s10 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc1 + g * 32))), 16));
            __m512 s11 = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc1 + g * 32 + 16))), 16));
            a00 = _mm512_fmadd_ps(ga00, s00, a00);
            a01 = _mm512_fmadd_ps(ga01, s01, a01);
            a10 = _mm512_fmadd_ps(ga10, s10, a10);
            a11 = _mm512_fmadd_ps(ga11, s11, a11);

            if (!W.is_signed) {
                const __m512 xgv = _mm512_set1_ps(gs_cb[g]);
                __m512 z00 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn0 + g * 32))), 16));
                __m512 z01 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn0 + g * 32 + 16))), 16));
                __m512 z10 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn1 + g * 32))), 16));
                __m512 z11 = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn1 + g * 32 + 16))), 16));
                a00 = _mm512_fmadd_ps(xgv, z00, a00);
                a01 = _mm512_fmadd_ps(xgv, z01, a01);
                a10 = _mm512_fmadd_ps(xgv, z10, a10);
                a11 = _mm512_fmadd_ps(xgv, z11, a11);
            }
        }
    }
}

FLM_Q4NX_HIDDEN inline void matmul_vec_fused_range(uint16_t* y, const qmat& W, const uint16_t* x,
                                                   int rb_begin, int rb_end) {
    if (!y || !x || !W.valid()) return;
    const int total_rbs = W.rows / QB_ROWS;
    rb_begin = std::max(0, std::min(rb_begin, total_rbs));
    rb_end = std::max(rb_begin, std::min(rb_end, total_rbs));
    const int num_rb = rb_end - rb_begin;
    if (num_rb <= 0) return;

    const int K = W.cols;
    const bool use_bf16 = host_has_avx512_bf16();
    static thread_local std::vector<float> xf;
    static thread_local std::vector<float> x_gsum;
    if (use_bf16) {
        if (!W.is_signed) prep_x_gsums_bf16(x_gsum, x, K);
    } else {
        prep_x_f32_and_gsums(xf, x_gsum, x, K, true);
    }
    const float* xr = xf.data();
    const float* gs = x_gsum.data();

    // Paired vblocks=2 dpbf16_ps shines on Q4_0 (no mins registers -> zero ZMM spills, ~40 GB/s);
    // on Q4_1, single-rb dpbf16_ps avoids register pressure from the 4 extra mins vectors.
    if (W.vblocks == 2 && num_rb >= 2 && (!use_bf16 || W.is_signed)) {
        const int n_pairs = num_rb / 2;
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int p = 0; p < n_pairs; p++) {
            const int rb = rb_begin + p * 2;
            __m512 a00, a01, a10, a11;
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                matmul_vec_row_pair_bf16(W, rb, rb + 1, x, gs, a00, a01, a10, a11);
            } else
#endif
            {
                matmul_vec_row_pair_avx512(W, rb, rb + 1, xr, gs, a00, a01, a10, a11);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb) * 32), f2bf_512(a00));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb) * 32 + 16), f2bf_512(a01));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb + 1) * 32), f2bf_512(a10));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb + 1) * 32 + 16), f2bf_512(a11));
        }
        if (num_rb & 1) {
            const int rb = rb_end - 1;
            __m512 a0, a1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                matmul_vec_row_block_bf16(W, rb, x, gs, a0, a1);
            } else
#endif
            {
                matmul_vec_row_block_avx512(W, rb, xr, gs, a0, a1);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb) * 32), f2bf_512(a0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb) * 32 + 16), f2bf_512(a1));
        }
        return;
    }

    #pragma omp parallel for num_threads(host_threads()) schedule(static)
    for (int rb = rb_begin; rb < rb_end; rb++) {
        __m512 a0, a1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
        if (use_bf16) {
            matmul_vec_row_block_bf16(W, rb, x, gs, a0, a1);
        } else
#endif
        {
            matmul_vec_row_block_avx512(W, rb, xr, gs, a0, a1);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb) * 32), f2bf_512(a0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(rb) * 32 + 16), f2bf_512(a1));
    }
}

FLM_Q4NX_HIDDEN inline void matmul_vec_fused_f32_range(float* y_f32, const qmat& W, const uint16_t* x,
                                                       int rb_begin, int rb_end) {
    if (!y_f32 || !x || !W.valid()) return;
    const int total_rbs = W.rows / QB_ROWS;
    rb_begin = std::max(0, std::min(rb_begin, total_rbs));
    rb_end = std::max(rb_begin, std::min(rb_end, total_rbs));
    const int num_rb = rb_end - rb_begin;
    if (num_rb <= 0) return;

    const int K = W.cols;
    const bool use_bf16 = host_has_avx512_bf16();
    static thread_local std::vector<float> xf;
    static thread_local std::vector<float> x_gsum;
    if (use_bf16) {
        if (!W.is_signed) prep_x_gsums_bf16(x_gsum, x, K);
    } else {
        prep_x_f32_and_gsums(xf, x_gsum, x, K, true);
    }
    const float* xr = xf.data();
    const float* gs = x_gsum.data();

    // Paired vblocks=2 dpbf16_ps shines on Q4_0 (no mins registers -> zero ZMM spills, ~40 GB/s);
    // on Q4_1, single-rb dpbf16_ps avoids register pressure from the 4 extra mins vectors.
    if (W.vblocks == 2 && num_rb >= 2 && (!use_bf16 || W.is_signed)) {
        const int n_pairs = num_rb / 2;
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int p = 0; p < n_pairs; p++) {
            const int rb = rb_begin + p * 2;
            __m512 a00, a01, a10, a11;
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                matmul_vec_row_pair_bf16(W, rb, rb + 1, x, gs, a00, a01, a10, a11);
            } else
#endif
            {
                matmul_vec_row_pair_avx512(W, rb, rb + 1, xr, gs, a00, a01, a10, a11);
            }
            _mm512_storeu_ps(y_f32 + static_cast<size_t>(rb) * 32, a00);
            _mm512_storeu_ps(y_f32 + static_cast<size_t>(rb) * 32 + 16, a01);
            _mm512_storeu_ps(y_f32 + static_cast<size_t>(rb + 1) * 32, a10);
            _mm512_storeu_ps(y_f32 + static_cast<size_t>(rb + 1) * 32 + 16, a11);
        }
        if (num_rb & 1) {
            const int rb = rb_end - 1;
            __m512 a0, a1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                matmul_vec_row_block_bf16(W, rb, x, gs, a0, a1);
            } else
#endif
            {
                matmul_vec_row_block_avx512(W, rb, xr, gs, a0, a1);
            }
            _mm512_storeu_ps(y_f32 + static_cast<size_t>(rb) * 32, a0);
            _mm512_storeu_ps(y_f32 + static_cast<size_t>(rb) * 32 + 16, a1);
        }
        return;
    }

    #pragma omp parallel for num_threads(host_threads()) schedule(static)
    for (int rb = rb_begin; rb < rb_end; rb++) {
        __m512 a0, a1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
        if (use_bf16) {
            matmul_vec_row_block_bf16(W, rb, x, gs, a0, a1);
        } else
#endif
        {
            matmul_vec_row_block_avx512(W, rb, xr, gs, a0, a1);
        }
        _mm512_storeu_ps(y_f32 + static_cast<size_t>(rb) * 32, a0);
        _mm512_storeu_ps(y_f32 + static_cast<size_t>(rb) * 32 + 16, a1);
    }
}

FLM_Q4NX_HIDDEN inline void matmul_vec_fused(uint16_t* y, const qmat& W, const uint16_t* x) {
    matmul_vec_fused_range(y, W, x, 0, W.rows / QB_ROWS);
}

FLM_Q4NX_HIDDEN inline void matmul(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int L) {
    if (!y || !x || L <= 0 || !W.valid()) {
        return;
    }
    if (L == 1) {
        (void)ldy;
        (void)ldx;
        matmul_vec_fused(y, W, x);
        return;
    }
    const int K = W.cols;
    const int cbs = K / QB_COLS;
    const int row_blocks = W.rows / QB_ROWS;
    static thread_local std::vector<float> xf;
    const size_t x_need = static_cast<size_t>(L) * static_cast<size_t>(K);
    if (xf.size() < x_need) xf.resize(x_need);
    for (int l = 0; l < L; l++) {
        const uint16_t* x_src = x + static_cast<size_t>(l) * ldx;
        float* x_dst = xf.data() + static_cast<size_t>(l) * K;
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_src + k));
            _mm512_storeu_ps(x_dst + k, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16)));
        }
        for (; k < K; k++) x_dst[k] = bf2f(x_src[k]);
    }
    const float* xf_ptr = xf.data();

    // L1/L2 cb-tiled GEMM: each 32x256 dequantized block is 32 KB (L1-resident) and reused across
    // all L tokens before advancing to the next column block, eliminating DRAM thrashing on large K.
    #pragma omp parallel num_threads(host_threads())
    {
        alignas(64) float blk_f[QB_COLS * QB_ROWS];
        static thread_local std::vector<float> acc;
        const size_t acc_need = static_cast<size_t>(L) * QB_ROWS;
        if (acc.size() < acc_need) acc.resize(acc_need);

        #pragma omp for schedule(static)
        for (int rb = 0; rb < row_blocks; rb++) {
            std::memset(acc.data(), 0, acc_need * sizeof(float));
            for (int cb = 0; cb < cbs; cb++) {
                dequant_block_cb(blk_f, W, rb, cb);
                const size_t k_off = static_cast<size_t>(cb) * QB_COLS;
                int l = 0;
                for (; l + 4 <= L; l += 4) {
                    __m512 a0[4], a1[4];
                    const float* xr[4];
                    for (int j = 0; j < 4; j++) {
                        a0[j] = _mm512_loadu_ps(acc.data() + static_cast<size_t>(l + j) * QB_ROWS);
                        a1[j] = _mm512_loadu_ps(acc.data() + static_cast<size_t>(l + j) * QB_ROWS + 16);
                        xr[j] = xf_ptr + static_cast<size_t>(l + j) * K + k_off;
                    }
                    for (int c = 0; c < QB_COLS; c++) {
                        const __m512 w0 = _mm512_load_ps(blk_f + static_cast<size_t>(c) * QB_ROWS);
                        const __m512 w1 = _mm512_load_ps(blk_f + static_cast<size_t>(c) * QB_ROWS + 16);
                        for (int j = 0; j < 4; j++) {
                            const __m512 xv = _mm512_set1_ps(xr[j][c]);
                            a0[j] = _mm512_fmadd_ps(xv, w0, a0[j]);
                            a1[j] = _mm512_fmadd_ps(xv, w1, a1[j]);
                        }
                    }
                    for (int j = 0; j < 4; j++) {
                        _mm512_storeu_ps(acc.data() + static_cast<size_t>(l + j) * QB_ROWS, a0[j]);
                        _mm512_storeu_ps(acc.data() + static_cast<size_t>(l + j) * QB_ROWS + 16, a1[j]);
                    }
                }
                for (; l < L; l++) {
                    __m512 a0 = _mm512_loadu_ps(acc.data() + static_cast<size_t>(l) * QB_ROWS);
                    __m512 a1 = _mm512_loadu_ps(acc.data() + static_cast<size_t>(l) * QB_ROWS + 16);
                    const float* xr = xf_ptr + static_cast<size_t>(l) * K + k_off;
                    for (int c = 0; c < QB_COLS; c++) {
                        const __m512 xv = _mm512_set1_ps(xr[c]);
                        a0 = _mm512_fmadd_ps(xv, _mm512_load_ps(blk_f + static_cast<size_t>(c) * QB_ROWS), a0);
                        a1 = _mm512_fmadd_ps(xv, _mm512_load_ps(blk_f + static_cast<size_t>(c) * QB_ROWS + 16), a1);
                    }
                    _mm512_storeu_ps(acc.data() + static_cast<size_t>(l) * QB_ROWS, a0);
                    _mm512_storeu_ps(acc.data() + static_cast<size_t>(l) * QB_ROWS + 16, a1);
                }
            }
            for (int l = 0; l < L; l++) {
                const float* a_row = acc.data() + static_cast<size_t>(l) * QB_ROWS;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(l) * ldy + rb * 32),
                                    f2bf_512(_mm512_loadu_ps(a_row)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + static_cast<size_t>(l) * ldy + rb * 32 + 16),
                                    f2bf_512(_mm512_loadu_ps(a_row + 16)));
            }
        }
    }
}
#else
FLM_Q4NX_HIDDEN inline bool host_has_avx512_bf16() { return false; }

inline void dequant_block_row(float* dst, const qmat& m, int rb) {
    const int cbs = m.cols / QB_COLS;
    for (int cb = 0; cb < cbs; cb++) {
        const uint8_t* blk = m.block(rb, cb);
        const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
        const uint16_t* mins = scale + 8 * 32;
        const uint8_t* qs = blk + 1024;
        for (int g = 0; g < 8; g++) {
            for (int c = g * QB_GROUP; c < (g + 1) * QB_GROUP; c++) {
                float* out = dst + static_cast<size_t>(cb * QB_COLS + c) * QB_ROWS;
                for (int p = 0; p < 2; p++) {
                    const uint8_t* b8 = qs + (static_cast<size_t>(p) * QB_COLS + c) * 8;
                    for (int j = 0; j < 8; j++) {
                        int qlo = b8[j] & 0x0F;
                        int qhi = (b8[j] >> 4) & 0x0F;
                        if (m.is_signed) {
                            qlo = (qlo ^ 8) - 8;
                            qhi = (qhi ^ 8) - 8;
                        }
                        const int r0 = p * 16 + 2 * j;
                        const int r1 = r0 + 1;
                        if (m.is_signed) {
                            out[r0] = bf2f(scale[g * 32 + r0]) * static_cast<float>(qlo);
                            out[r1] = bf2f(scale[g * 32 + r1]) * static_cast<float>(qhi);
                        } else {
                            out[r0] = bf2f(scale[g * 32 + r0]) * static_cast<float>(qlo) + bf2f(mins[g * 32 + r0]);
                            out[r1] = bf2f(scale[g * 32 + r1]) * static_cast<float>(qhi) + bf2f(mins[g * 32 + r1]);
                        }
                    }
                }
            }
        }
    }
}

inline void dequant_submatrix_bf16(uint16_t* dst, const qmat& m, int n0, int k0, int n_tile, int k_tile, int dst_stride = -1) {
    if (!dst || !m.valid() || n0 < 0 || k0 < 0 || n_tile <= 0 || k_tile <= 0 ||
        n0 > m.rows - n_tile || k0 > m.cols - k_tile ||
        (n0 % QB_ROWS) != 0 || (n_tile % QB_ROWS) != 0 ||
        (k0 % QB_COLS) != 0 || (k_tile % QB_COLS) != 0) {
        return;
    }
    const size_t row_stride = static_cast<size_t>(dst_stride > 0 ? dst_stride : k_tile);
    if (row_stride < static_cast<size_t>(k_tile)) {
        return;
    }
    const int rb0 = n0 / QB_ROWS;
    const int rb_cnt = n_tile / QB_ROWS;
    const int cb0 = k0 / QB_COLS;
    const int cb_cnt = k_tile / QB_COLS;
    for (int rbi = 0; rbi < rb_cnt; rbi++) {
        for (int cbi = 0; cbi < cb_cnt; cbi++) {
            const uint8_t* blk = m.block(rb0 + rbi, cb0 + cbi);
            const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* mins = scale + 8 * 32;
            const uint8_t* qs = blk + 1024;
            for (int g = 0; g < 8; g++) {
                for (int c = g * QB_GROUP; c < (g + 1) * QB_GROUP; c++) {
                    const size_t col = static_cast<size_t>(cbi) * QB_COLS + static_cast<size_t>(c);
                    for (int p = 0; p < 2; p++) {
                        const uint8_t* b8 = qs + (static_cast<size_t>(p) * QB_COLS + c) * 8;
                        for (int j = 0; j < 8; j++) {
                            int qlo = b8[j] & 0x0F;
                            int qhi = (b8[j] >> 4) & 0x0F;
                            if (m.is_signed) {
                                qlo = (qlo ^ 8) - 8;
                                qhi = (qhi ^ 8) - 8;
                            }
                            const int r0 = p * 16 + 2 * j;
                            const int r1 = r0 + 1;
                            if (m.is_signed) {
                                dst[(static_cast<size_t>(rbi) * QB_ROWS + r0) * row_stride + col] =
                                    f2bf(bf2f(scale[g * 32 + r0]) * static_cast<float>(qlo));
                                dst[(static_cast<size_t>(rbi) * QB_ROWS + r1) * row_stride + col] =
                                    f2bf(bf2f(scale[g * 32 + r1]) * static_cast<float>(qhi));
                            } else {
                                dst[(static_cast<size_t>(rbi) * QB_ROWS + r0) * row_stride + col] =
                                    f2bf(bf2f(scale[g * 32 + r0]) * static_cast<float>(qlo) + bf2f(mins[g * 32 + r0]));
                                dst[(static_cast<size_t>(rbi) * QB_ROWS + r1) * row_stride + col] =
                                    f2bf(bf2f(scale[g * 32 + r1]) * static_cast<float>(qhi) + bf2f(mins[g * 32 + r1]));
                            }
                        }
                    }
                }
            }
        }
    }
}

FLM_Q4NX_HIDDEN inline void matmul_vec_fused_range(uint16_t* y, const qmat& W, const uint16_t* x,
                                                   int rb_begin, int rb_end) {
    if (!y || !x || !W.valid()) return;
    const int total_rbs = W.rows / QB_ROWS;
    rb_begin = std::max(0, std::min(rb_begin, total_rbs));
    rb_end = std::max(rb_begin, std::min(rb_end, total_rbs));
    if (rb_begin >= rb_end) return;
    const int K = W.cols;
    std::vector<float> xf(static_cast<size_t>(K));
    for (int k = 0; k < K; k++) xf[k] = bf2f(x[k]);
    std::vector<float> dst(static_cast<size_t>(K) * QB_ROWS);
    for (int rb = rb_begin; rb < rb_end; rb++) {
        dequant_block_row(dst.data(), W, rb);
        for (int r = 0; r < QB_ROWS; r++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += xf[k] * dst[static_cast<size_t>(k) * QB_ROWS + r];
            y[static_cast<size_t>(rb) * QB_ROWS + r] = f2bf(acc);
        }
    }
}

FLM_Q4NX_HIDDEN inline void matmul_vec_fused_f32_range(float* y_f32, const qmat& W, const uint16_t* x,
                                                       int rb_begin, int rb_end) {
    if (!y_f32 || !x || !W.valid()) return;
    const int total_rbs = W.rows / QB_ROWS;
    rb_begin = std::max(0, std::min(rb_begin, total_rbs));
    rb_end = std::max(rb_begin, std::min(rb_end, total_rbs));
    if (rb_begin >= rb_end) return;
    const int K = W.cols;
    std::vector<float> xf(static_cast<size_t>(K));
    for (int k = 0; k < K; k++) xf[k] = bf2f(x[k]);
    std::vector<float> dst(static_cast<size_t>(K) * QB_ROWS);
    for (int rb = rb_begin; rb < rb_end; rb++) {
        dequant_block_row(dst.data(), W, rb);
        for (int r = 0; r < QB_ROWS; r++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += xf[k] * dst[static_cast<size_t>(k) * QB_ROWS + r];
            y_f32[static_cast<size_t>(rb) * QB_ROWS + r] = acc;
        }
    }
}

FLM_Q4NX_HIDDEN inline void matmul_vec_fused(uint16_t* y, const qmat& W, const uint16_t* x) {
    matmul_vec_fused_range(y, W, x, 0, W.rows / QB_ROWS);
}

FLM_Q4NX_HIDDEN inline void matmul(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int L) {
    if (!y || !x || L <= 0 || !W.valid()) {
        return;
    }
    if (L == 1) {
        matmul_vec_fused(y, W, x);
        return;
    }
    const int K = W.cols;
    const int row_blocks = W.rows / QB_ROWS;
    std::vector<float> dst(static_cast<size_t>(K) * QB_ROWS);
    for (int rb = 0; rb < row_blocks; rb++) {
        dequant_block_row(dst.data(), W, rb);
        for (int l = 0; l < L; l++) {
            for (int r = 0; r < QB_ROWS; r++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) {
                    acc += bf2f(x[static_cast<size_t>(l) * ldx + k]) * dst[static_cast<size_t>(k) * QB_ROWS + r];
                }
                y[static_cast<size_t>(l) * ldy + rb * QB_ROWS + r] = f2bf(acc);
            }
        }
    }
}
#endif

/// Evaluate only the selected output rows `pick_ids[0..num_pick-1]` of `W @ x`, rounding each result
/// through BF16 (`bf2f(f2bf(...))`) to match `static_cast<float>(logits[id])` from full `matmul_vec_fused`
/// while avoiding full-vocabulary LM head scans (e.g. scoring `{yes, no}` in Qwen3-Reranker).
FLM_Q4NX_HIDDEN inline void matmul_vec_pick_bf16(float* out,
                                                 const qmat& W,
                                                 const uint16_t* x,
                                                 const int* pick_ids,
                                                 int num_pick) {
    if (!out || !x || !pick_ids || num_pick <= 0 || !W.valid()) return;
    std::vector<int> unique_rbs;
    unique_rbs.reserve(static_cast<size_t>(num_pick));
    for (int i = 0; i < num_pick; ++i) {
        const int id = pick_ids[i];
        if (id < 0 || id >= W.rows) {
            out[i] = 0.0f;
            continue;
        }
        const int rb = id / QB_ROWS;
        if (std::find(unique_rbs.begin(), unique_rbs.end(), rb) == unique_rbs.end()) {
            unique_rbs.push_back(rb);
        }
    }
    if (unique_rbs.empty()) return;

    const int K = W.cols;
#if FLM_Q4NX_HAS_AVX512
    const bool use_bf16 = host_has_avx512_bf16();
    static thread_local std::vector<float> xf;
    static thread_local std::vector<float> x_gsum;
    if (use_bf16) {
        if (!W.is_signed) prep_x_gsums_bf16(x_gsum, x, K);
    } else {
        prep_x_f32_and_gsums(xf, x_gsum, x, K, true);
    }
    const float* xr = xf.data();
    const float* gs = x_gsum.data();
    for (int rb : unique_rbs) {
        __m512 a0, a1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
        if (use_bf16) {
            matmul_vec_row_block_bf16(W, rb, x, gs, a0, a1);
        } else
#endif
        {
            matmul_vec_row_block_avx512(W, rb, xr, gs, a0, a1);
        }
        alignas(32) uint16_t blk_bf16[QB_ROWS];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk_bf16), f2bf_512(a0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk_bf16 + 16), f2bf_512(a1));
        for (int i = 0; i < num_pick; ++i) {
            const int id = pick_ids[i];
            if (id >= 0 && id < W.rows && (id / QB_ROWS) == rb) {
                out[i] = bf2f(blk_bf16[id % QB_ROWS]);
            }
        }
    }
#else
    std::vector<float> xf(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) xf[k] = bf2f(x[k]);
    std::vector<float> dst(static_cast<size_t>(K) * QB_ROWS);
    for (int rb : unique_rbs) {
        dequant_block_row(dst.data(), W, rb);
        for (int i = 0; i < num_pick; ++i) {
            const int id = pick_ids[i];
            if (id >= 0 && id < W.rows && (id / QB_ROWS) == rb) {
                const int r = id % QB_ROWS;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += xf[k] * dst[static_cast<size_t>(k) * QB_ROWS + r];
                }
                out[i] = bf2f(f2bf(acc));
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Element-wise, RoPE, SIMD BF16 Vector Ops, Fused SwiGLU, Dense BF16 GEMM, and GQA Attention primitives
// ---------------------------------------------------------------------------------------------------------------

inline float sigmoidf(float v) {
    if (v <= -88.0f) return 0.0f;
    if (v >= 88.0f) return 1.0f;
    return 1.0f / (1.0f + std::exp(-v));
}
inline float siluf(float v) {
    if (v <= -88.0f) return 0.0f;
    if (v >= 88.0f) return v;
    return v / (1.0f + std::exp(-v));
}

inline void swiglu_bf16(uint16_t* out, const uint16_t* gate, const uint16_t* up, size_t count) {
    #pragma omp parallel for if(count >= 4096) num_threads(host_threads()) schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); i++) {
        const uint16_t s = f2bf(siluf(bf2f(gate[i])));
        out[i] = f2bf(bf2f(s) * bf2f(up[i]));
    }
}

/// Fused single-token SwiGLU MLP projection over row blocks `[rb_begin, rb_end)`:
/// `out[r] = bf16(bf16(silu(bf16(W_gate[r] * x))) * bf16(W_up[r] * x))`.
FLM_Q4NX_HIDDEN inline void matmul_vec_swiglu_fused_range(uint16_t* out, const qmat& W_up, const qmat& W_gate,
                                                          const uint16_t* x, int rb_begin, int rb_end) {
    if (!out || !x || !W_up.valid() || !W_gate.valid() ||
        W_up.rows != W_gate.rows || W_up.cols != W_gate.cols) {
        return;
    }
    const int total_rbs = W_up.rows / QB_ROWS;
    rb_begin = std::max(0, std::min(rb_begin, total_rbs));
    rb_end = std::max(rb_begin, std::min(rb_end, total_rbs));
    const int num_rb = rb_end - rb_begin;
    if (num_rb <= 0) return;

#if FLM_Q4NX_HAS_AVX512
    const int K = W_up.cols;
    const bool use_bf16 = host_has_avx512_bf16();
    static thread_local std::vector<float> xf;
    static thread_local std::vector<float> x_gsum;
    if (use_bf16) {
        if (!W_up.is_signed || !W_gate.is_signed) prep_x_gsums_bf16(x_gsum, x, K);
    } else {
        prep_x_f32_and_gsums(xf, x_gsum, x, K, true);
    }
    const float* xr = xf.data();
    const float* gs = x_gsum.data();

    auto emit_swiglu_block = [](uint16_t* dst, __m512 u0, __m512 u1, __m512 g0, __m512 g1) {
        alignas(32) uint16_t ub[32], gb[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(ub), f2bf_512(u0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(ub + 16), f2bf_512(u1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(gb), f2bf_512(g0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(gb + 16), f2bf_512(g1));
        for (int i = 0; i < 32; i++) {
            const uint16_t s = f2bf(siluf(bf2f(gb[i])));
            dst[i] = f2bf(bf2f(s) * bf2f(ub[i]));
        }
    };

    if (W_up.vblocks == 2 && W_gate.vblocks == 2 && num_rb >= 2 && (!use_bf16 || (W_up.is_signed && W_gate.is_signed))) {
        const int n_pairs = num_rb / 2;
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int p = 0; p < n_pairs; p++) {
            const int rb = rb_begin + p * 2;
            __m512 u00, u01, u10, u11, g00, g01, g10, g11;
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                matmul_vec_row_pair_bf16(W_up, rb, rb + 1, x, gs, u00, u01, u10, u11);
                matmul_vec_row_pair_bf16(W_gate, rb, rb + 1, x, gs, g00, g01, g10, g11);
            } else
#endif
            {
                matmul_vec_row_pair_avx512(W_up, rb, rb + 1, xr, gs, u00, u01, u10, u11);
                matmul_vec_row_pair_avx512(W_gate, rb, rb + 1, xr, gs, g00, g01, g10, g11);
            }
            emit_swiglu_block(out + static_cast<size_t>(rb) * 32, u00, u01, g00, g01);
            emit_swiglu_block(out + static_cast<size_t>(rb + 1) * 32, u10, u11, g10, g11);
        }
        if (num_rb & 1) {
            const int rb = rb_end - 1;
            __m512 u0, u1, g0, g1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                matmul_vec_row_block_bf16(W_up, rb, x, gs, u0, u1);
                matmul_vec_row_block_bf16(W_gate, rb, x, gs, g0, g1);
            } else
#endif
            {
                matmul_vec_row_block_avx512(W_up, rb, xr, gs, u0, u1);
                matmul_vec_row_block_avx512(W_gate, rb, xr, gs, g0, g1);
            }
            emit_swiglu_block(out + static_cast<size_t>(rb) * 32, u0, u1, g0, g1);
        }
        return;
    }

    #pragma omp parallel for num_threads(host_threads()) schedule(static)
    for (int rb = rb_begin; rb < rb_end; rb++) {
        __m512 u0, u1, g0, g1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
        if (use_bf16) {
            matmul_vec_row_block_bf16(W_up, rb, x, gs, u0, u1);
            matmul_vec_row_block_bf16(W_gate, rb, x, gs, g0, g1);
        } else
#endif
        {
            matmul_vec_row_block_avx512(W_up, rb, xr, gs, u0, u1);
            matmul_vec_row_block_avx512(W_gate, rb, xr, gs, g0, g1);
        }
        emit_swiglu_block(out + static_cast<size_t>(rb) * 32, u0, u1, g0, g1);
    }
#else
    std::vector<uint16_t> up_tmp(static_cast<size_t>(W_up.rows), 0);
    std::vector<uint16_t> gate_tmp(static_cast<size_t>(W_gate.rows), 0);
    matmul_vec_fused_range(up_tmp.data(), W_up, x, rb_begin, rb_end);
    matmul_vec_fused_range(gate_tmp.data(), W_gate, x, rb_begin, rb_end);
    const size_t row_off = static_cast<size_t>(rb_begin) * QB_ROWS;
    const size_t count = static_cast<size_t>(num_rb) * QB_ROWS;
    swiglu_bf16(out + row_off, gate_tmp.data() + row_off, up_tmp.data() + row_off, count);
#endif
}

/// Fused single-token SwiGLU MLP projection: out = bf16(bf16(silu(bf16(W_gate * x))) * bf16(W_up * x)).
/// Runs one OpenMP region over row blocks sharing x conversion and group sums in L1 cache,
/// avoiding intermediate up/gate buffers and eliminating two OpenMP barriers per layer.
FLM_Q4NX_HIDDEN inline void matmul_vec_swiglu_fused(uint16_t* out, const qmat& W_up, const qmat& W_gate, const uint16_t* x) {
    matmul_vec_swiglu_fused_range(out, W_up, W_gate, x, 0, W_up.rows / QB_ROWS);
}

inline float gelu_tanh_f32(float v) {
    if (v <= -10.0f) return 0.0f;
    if (v >= 10.0f) return v;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCubic = 0.044715f;
    const float inner = kSqrt2OverPi * (v + kCubic * v * v * v);
    // 0.5 * (1 + tanh(u)) == 1 / (1 + exp(-2u)): avoids catastrophic cancellation in
    // (1 + tanh(u)) and -ffast-math distributive reassociation on negative inputs.
    return v / (1.0f + std::exp(-2.0f * inner));
}

inline void geglu_bf16(uint16_t* out, const uint16_t* gate, const uint16_t* up, size_t count) {
    #pragma omp parallel for if(count >= 4096) num_threads(host_threads()) schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); i++) {
        const uint16_t g = f2bf(gelu_tanh_f32(bf2f(gate[i])));
        out[i] = f2bf(bf2f(g) * bf2f(up[i]));
    }
}

/// Fused single-token GeGLU MLP projection over row blocks `[rb_begin, rb_end)`:
/// `out[r] = bf16(bf16(gelu_tanh(bf16(W_gate[r] * x))) * bf16(W_up[r] * x))`.
FLM_Q4NX_HIDDEN inline void matmul_vec_geglu_fused_range(uint16_t* out, const qmat& W_up, const qmat& W_gate,
                                                         const uint16_t* x, int rb_begin, int rb_end) {
    if (!out || !x || !W_up.valid() || !W_gate.valid() ||
        W_up.rows != W_gate.rows || W_up.cols != W_gate.cols) {
        return;
    }
    const int total_rbs = W_up.rows / QB_ROWS;
    rb_begin = std::max(0, std::min(rb_begin, total_rbs));
    rb_end = std::max(rb_begin, std::min(rb_end, total_rbs));
    const int num_rb = rb_end - rb_begin;
    if (num_rb <= 0) return;

#if FLM_Q4NX_HAS_AVX512
    const int K = W_up.cols;
    const bool use_bf16 = host_has_avx512_bf16();
    static thread_local std::vector<float> xf;
    static thread_local std::vector<float> x_gsum;
    if (use_bf16) {
        if (!W_up.is_signed || !W_gate.is_signed) prep_x_gsums_bf16(x_gsum, x, K);
    } else {
        prep_x_f32_and_gsums(xf, x_gsum, x, K, true);
    }
    const float* xr = xf.data();
    const float* gs = x_gsum.data();

    auto emit_geglu_block = [](uint16_t* dst, __m512 u0, __m512 u1, __m512 g0, __m512 g1) {
        alignas(32) uint16_t ub[32], gb[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(ub), f2bf_512(u0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(ub + 16), f2bf_512(u1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(gb), f2bf_512(g0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(gb + 16), f2bf_512(g1));
        for (int i = 0; i < 32; i++) {
            const uint16_t gv = f2bf(gelu_tanh_f32(bf2f(gb[i])));
            dst[i] = f2bf(bf2f(gv) * bf2f(ub[i]));
        }
    };

    if (W_up.vblocks == 2 && W_gate.vblocks == 2 && num_rb >= 2 && (!use_bf16 || (W_up.is_signed && W_gate.is_signed))) {
        const int n_pairs = num_rb / 2;
        #pragma omp parallel for num_threads(host_threads()) schedule(static)
        for (int p = 0; p < n_pairs; p++) {
            const int rb = rb_begin + p * 2;
            __m512 u00, u01, u10, u11, g00, g01, g10, g11;
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                matmul_vec_row_pair_bf16(W_up, rb, rb + 1, x, gs, u00, u01, u10, u11);
                matmul_vec_row_pair_bf16(W_gate, rb, rb + 1, x, gs, g00, g01, g10, g11);
            } else
#endif
            {
                matmul_vec_row_pair_avx512(W_up, rb, rb + 1, xr, gs, u00, u01, u10, u11);
                matmul_vec_row_pair_avx512(W_gate, rb, rb + 1, xr, gs, g00, g01, g10, g11);
            }
            emit_geglu_block(out + static_cast<size_t>(rb) * 32, u00, u01, g00, g01);
            emit_geglu_block(out + static_cast<size_t>(rb + 1) * 32, u10, u11, g10, g11);
        }
        if (num_rb & 1) {
            const int rb = rb_end - 1;
            __m512 u0, u1, g0, g1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (use_bf16) {
                matmul_vec_row_block_bf16(W_up, rb, x, gs, u0, u1);
                matmul_vec_row_block_bf16(W_gate, rb, x, gs, g0, g1);
            } else
#endif
            {
                matmul_vec_row_block_avx512(W_up, rb, xr, gs, u0, u1);
                matmul_vec_row_block_avx512(W_gate, rb, xr, gs, g0, g1);
            }
            emit_geglu_block(out + static_cast<size_t>(rb) * 32, u0, u1, g0, g1);
        }
        return;
    }

    #pragma omp parallel for num_threads(host_threads()) schedule(static)
    for (int rb = rb_begin; rb < rb_end; rb++) {
        __m512 u0, u1, g0, g1;
#if FLM_Q4NX_HAS_RUNTIME_BF16
        if (use_bf16) {
            matmul_vec_row_block_bf16(W_up, rb, x, gs, u0, u1);
            matmul_vec_row_block_bf16(W_gate, rb, x, gs, g0, g1);
        } else
#endif
        {
            matmul_vec_row_block_avx512(W_up, rb, xr, gs, u0, u1);
            matmul_vec_row_block_avx512(W_gate, rb, xr, gs, g0, g1);
        }
        emit_geglu_block(out + static_cast<size_t>(rb) * 32, u0, u1, g0, g1);
    }
#else
    std::vector<uint16_t> up_tmp(static_cast<size_t>(W_up.rows), 0);
    std::vector<uint16_t> gate_tmp(static_cast<size_t>(W_gate.rows), 0);
    matmul_vec_fused_range(up_tmp.data(), W_up, x, rb_begin, rb_end);
    matmul_vec_fused_range(gate_tmp.data(), W_gate, x, rb_begin, rb_end);
    const size_t row_off = static_cast<size_t>(rb_begin) * QB_ROWS;
    const size_t count = static_cast<size_t>(num_rb) * QB_ROWS;
    geglu_bf16(out + row_off, gate_tmp.data() + row_off, up_tmp.data() + row_off, count);
#endif
}

FLM_Q4NX_HIDDEN inline void matmul_vec_geglu_fused(uint16_t* out, const qmat& W_up, const qmat& W_gate, const uint16_t* x) {
    matmul_vec_geglu_fused_range(out, W_up, W_gate, x, 0, W_up.rows / QB_ROWS);
}

/// FP32 dot product between an FP32 vector `a` and a BF16 vector `b`.
inline float bf16_dot_f32(const float* a, const uint16_t* b, int n) {
    float acc = 0.0f;
    int d = 0;
#if FLM_Q4NX_HAS_AVX512
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    for (; d + 32 <= n; d += 32) {
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d));
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d + 16));
        __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
        __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), f0, s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d + 16), f1, s1);
    }
    for (; d + 16 <= n; d += 16) {
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d));
        __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), f0, s0);
    }
    acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
#endif
    for (; d < n; d++) {
        acc += a[d] * bf2f(b[d]);
    }
    return acc;
}

/// FP32 AXPY: acc[0..n-1] += p * bf2f(v[0..n-1]).
inline void bf16_axpy_f32(float* acc, float p, const uint16_t* v, int n) {
    int d = 0;
#if FLM_Q4NX_HAS_AVX512
    const __m512 pv = _mm512_set1_ps(p);
    for (; d + 32 <= n; d += 32) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + d));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + d + 16));
        __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v0), 16));
        __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v1), 16));
        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(pv, f0, _mm512_loadu_ps(acc + d)));
        _mm512_storeu_ps(acc + d + 16, _mm512_fmadd_ps(pv, f1, _mm512_loadu_ps(acc + d + 16)));
    }
    for (; d + 16 <= n; d += 16) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + d));
        __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v0), 16));
        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(pv, f0, _mm512_loadu_ps(acc + d)));
    }
#endif
    for (; d < n; d++) {
        acc[d] += p * bf2f(v[d]);
    }
}

inline void rms_norm_vec(uint16_t* y, const uint16_t* x, const uint16_t* w, int n, float eps) {
    if (!y || !x || !w || n <= 0) return;
    float ss = 0.0f;
    int i = 0;
#if FLM_Q4NX_HAS_AVX512
    __m512 svec = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16));
        svec = _mm512_fmadd_ps(xf, xf, svec);
    }
    ss = _mm512_reduce_add_ps(svec);
#endif
    for (; i < n; i++) {
        const float v = bf2f(x[i]);
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    i = 0;
#if FLM_Q4NX_HAS_AVX512
    const __m512 inv_v = _mm512_set1_ps(inv_rms);
    for (; i + 16 <= n; i += 16) {
        __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        __m256i wb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16));
        __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(wb), 16));
        __m512 res = _mm512_mul_ps(wf, _mm512_mul_ps(xf, inv_v));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), f2bf_512(res));
    }
#endif
    for (; i < n; i++) {
        y[i] = f2bf(bf2f(w[i]) * (bf2f(x[i]) * inv_rms));
    }
}

inline void residual_add(uint16_t* x, const uint16_t* y, size_t count) {
    size_t i = 0;
#if FLM_Q4NX_HAS_AVX512
    for (; i + 16 <= count; i += 16) {
        __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        __m256i yb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
        __m512 xf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16));
        __m512 yf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(yb), 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), f2bf_512(_mm512_add_ps(xf, yf)));
    }
#endif
    for (; i < count; i++) {
        x[i] = f2bf(bf2f(x[i]) + bf2f(y[i]));
    }
}

/// Add a 1D BF16 bias vector `bias[0..cols-1]` in-place to every row of `y[rows, ldy]`.
inline void add_bias_rows_bf16(uint16_t* y, int ldy, const uint16_t* bias, int rows, int cols) {
    if (!y || !bias || rows <= 0 || cols <= 0) return;
    #pragma omp parallel for if(static_cast<size_t>(rows) * static_cast<size_t>(cols) >= 32768) num_threads(host_threads()) schedule(static)
    for (int r = 0; r < rows; ++r) {
        residual_add(y + static_cast<size_t>(r) * ldy, bias, static_cast<size_t>(cols));
    }
}

inline void rope_head(uint16_t* h, const float* cosv, const float* sinv, int dh) {
    const int half = dh / 2;
    int i = 0;
#if FLM_Q4NX_HAS_AVX512
    for (; i + 16 <= half; i += 16) {
        __m256i ab = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + i));
        __m256i bb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + i + half));
        __m512 a = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(ab), 16));
        __m512 b = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bb), 16));
        __m512 c = _mm512_loadu_ps(cosv + i);
        __m512 s = _mm512_loadu_ps(sinv + i);
        __m512 r0 = _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s));
        __m512 r1 = _mm512_fmadd_ps(b, c, _mm512_mul_ps(a, s));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(h + i), f2bf_512(r0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(h + i + half), f2bf_512(r1));
    }
#endif
    for (; i < half; i++) {
        const float a = bf2f(h[i]);
        const float b = bf2f(h[i + half]);
        h[i]        = f2bf(a * cosv[i] - b * sinv[i]);
        h[i + half] = f2bf(b * cosv[i] + a * sinv[i]);
    }
}

/// Apply split-half RoPE to the leading `rotary_dim` channels of a `dh`-dim head,
/// leaving `[rotary_dim, dh)` untouched (used by Phi-4 partial LongRoPE).
inline void rope_head_partial(uint16_t* h, const float* cosv, const float* sinv, int dh, int rotary_dim) {
    const int rdim = std::min(dh, rotary_dim);
    if (rdim >= 2) {
        rope_head(h, cosv, sinv, rdim);
    }
}

/// Dense BF16 GEMM on host CPU: Y[M, N] = bf16(X[M, K] @ W[N, K]^T).
/// Used as the short-sequence fallback and FP32 verification oracle for dense BF16 encoders.
FLM_Q4NX_HIDDEN inline void dense_bf16_matmul(uint16_t* y, int ldy, const uint16_t* w, int ldw,
                                              const uint16_t* x, int ldx, int M, int K, int N) {
    if (!y || !w || !x || M <= 0 || K <= 0 || N <= 0 || ldy < N || ldw < K || ldx < K) return;
    static thread_local std::vector<float> xf;
    const size_t x_need = static_cast<size_t>(M) * static_cast<size_t>(K);
    if (xf.size() < x_need) xf.resize(x_need);
    for (int m = 0; m < M; m++) {
        const uint16_t* xr = x + static_cast<size_t>(m) * ldx;
        float* dst = xf.data() + static_cast<size_t>(m) * K;
        int k = 0;
#if FLM_Q4NX_HAS_AVX512
        for (; k + 16 <= K; k += 16) {
            __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + k));
            _mm512_storeu_ps(dst + k, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(xb), 16)));
        }
#endif
        for (; k < K; k++) dst[k] = bf2f(xr[k]);
    }
    const float* xf_ptr = xf.data();

    #pragma omp parallel for if(static_cast<size_t>(M) * static_cast<size_t>(N) >= 128) num_threads(host_threads()) schedule(static)
    for (int n = 0; n < N; n++) {
        const uint16_t* wr = w + static_cast<size_t>(n) * ldw;
        for (int m = 0; m < M; m++) {
            const float v = bf16_dot_f32(xf_ptr + static_cast<size_t>(m) * K, wr, K);
            y[static_cast<size_t>(m) * ldy + n] = f2bf(v);
        }
    }
}

/// Bidirectional full or symmetric sliding-window GQA attention on host CPU.
/// Q: [L, num_heads * DH], K/V: [L, num_kv_heads * DH], out: [L, num_heads * DH].
/// When window_radius > 0, query t attends to k in [max(0, t - window_radius), min(L - 1, t + window_radius)];
/// when window_radius <= 0, query t attends to all k in [0, L - 1].
FLM_Q4NX_HIDDEN inline void gqa_bidirectional_attention_host(uint16_t* out,
                                                             const uint16_t* q,
                                                             const uint16_t* k,
                                                             const uint16_t* v,
                                                             int L,
                                                             uint32_t num_heads,
                                                             uint32_t num_kv_heads,
                                                             uint32_t DH,
                                                             float scale,
                                                             int window_radius) {
    if (!out || !q || !k || !v || L <= 0 || num_heads == 0 || num_kv_heads == 0 || DH == 0 ||
        num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0) {
        return;
    }
    const uint32_t DQ = num_heads * DH;
    const uint32_t DK = num_kv_heads * DH;
    const uint32_t rep = num_heads / num_kv_heads;
    #pragma omp parallel if(static_cast<size_t>(L) * num_heads >= 8) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> qf;
        static thread_local std::vector<float> acc;
        if (scores.size() < static_cast<size_t>(L)) scores.resize(static_cast<size_t>(L));
        if (qf.size() < DH) qf.resize(DH);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int t = 0; t < L; t++) {
            for (uint32_t hd = 0; hd < num_heads; hd++) {
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                for (uint32_t d = 0; d < DH; d++) qf[d] = bf2f(qh[d]);

                const int lo = window_radius > 0 ? std::max(0, t - window_radius) : 0;
                const int hi = window_radius > 0 ? std::min(L - 1, t + window_radius) : (L - 1);

                float mx = -3.4e38f;
                for (int j = lo; j <= hi; j++) {
                    const uint16_t* kj = k + static_cast<size_t>(j) * DK + static_cast<size_t>(kh) * DH;
                    const float sc = bf16_dot_f32(qf.data(), kj, static_cast<int>(DH)) * scale;
                    scores[static_cast<size_t>(j)] = sc;
                    if (j == lo || sc > mx) mx = sc;
                }

                float sum = 0.0f;
                for (int j = lo; j <= hi; j++) {
                    const float e = std::exp(scores[static_cast<size_t>(j)] - mx);
                    scores[static_cast<size_t>(j)] = e;
                    sum += e;
                }
                const float inv_sum = 1.0f / sum;
                std::fill_n(acc.data(), DH, 0.0f);
                for (int j = lo; j <= hi; j++) {
                    const float p = bf2f(f2bf(scores[static_cast<size_t>(j)] * inv_sum));
                    const uint16_t* vj = v + static_cast<size_t>(j) * DK + static_cast<size_t>(kh) * DH;
                    bf16_axpy_f32(acc.data(), p, vj, static_cast<int>(DH));
                }
                uint16_t* oh = out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
                for (; d + 16 <= DH; d += 16) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d), f2bf_512(_mm512_loadu_ps(acc.data() + d)));
                }
#endif
                for (; d < DH; d++) oh[d] = f2bf(acc[d]);
            }
        }
    }
}

/// Striped 4-band KV cache element index matching upstream [K03 | K47 | V03 | V47] layout.
inline size_t striped_kv_index(bool is_v,
                               uint32_t kh,
                               uint32_t pos,
                               uint32_t d,
                               uint32_t num_kv_heads,
                               uint32_t DH,
                               size_t K03_off,
                               size_t K47_off,
                               size_t V03_off,
                               size_t V47_off) {
    if (num_kv_heads < 2 || (num_kv_heads % 2) != 0) {
        return 0;
    }
    const uint32_t per_band = num_kv_heads / 2;
    const uint32_t band = kh / per_band;
    const size_t base = is_v ? (band ? V47_off : V03_off) : (band ? K47_off : K03_off);
    return base
         + static_cast<size_t>(pos) * (static_cast<size_t>(per_band) * DH)
         + static_cast<size_t>(kh % per_band) * DH
         + d;
}

/// Causal GQA attention on host reading K/V from a striped 4-band KV cache.
FLM_Q4NX_HIDDEN inline void gqa_attention_host(uint16_t* out,
                                               const uint16_t* q,
                                               const uint16_t* kv,
                                               int n,
                                               int pos0,
                                               uint32_t num_heads,
                                               uint32_t num_kv_heads,
                                               uint32_t DH,
                                               size_t K03_off,
                                               size_t K47_off,
                                               size_t V03_off,
                                               size_t V47_off) {
    if (!out || !q || !kv || n <= 0 || pos0 < 0 ||
        static_cast<int64_t>(pos0) + static_cast<int64_t>(n) > std::numeric_limits<int>::max() ||
        num_heads == 0 || num_kv_heads < 2 ||
        (num_kv_heads % 2) != 0 || DH == 0 || num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0) {
        return;
    }
    const uint32_t DQ = num_heads * DH;
    const uint32_t rep = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    const size_t score_cap = static_cast<size_t>(static_cast<int64_t>(pos0) + static_cast<int64_t>(n));
    const bool use_omp = (static_cast<size_t>(n) * num_heads * score_cap) >= 1024;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> qf;
        static thread_local std::vector<float> acc;
        if (scores.size() < score_cap) scores.resize(score_cap);
        if (qf.size() < DH) qf.resize(DH);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int t = 0; t < n; t++) {
            for (uint32_t hd = 0; hd < num_heads; hd++) {
                const int pos = pos0 + t;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                for (uint32_t d = 0; d < DH; d++) qf[d] = bf2f(qh[d]);

                float mx = -3.4e38f;
                for (int j = 0; j <= pos; j++) {
                    const uint16_t* kj = kv + striped_kv_index(false, kh, static_cast<uint32_t>(j), 0,
                                                               num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    const float sc = bf16_dot_f32(qf.data(), kj, static_cast<int>(DH)) * scale;
                    scores[static_cast<size_t>(j)] = sc;
                    if (j == 0 || sc > mx) mx = sc;
                }

                float sum = 0.0f;
                for (int j = 0; j <= pos; j++) {
                    const float e = std::exp(scores[static_cast<size_t>(j)] - mx);
                    scores[static_cast<size_t>(j)] = e;
                    sum += e;
                }
                const float inv_sum = 1.0f / sum;
                std::fill_n(acc.data(), DH, 0.0f);
                for (int j = 0; j <= pos; j++) {
                    const float p = bf2f(f2bf(scores[static_cast<size_t>(j)] * inv_sum));
                    const uint16_t* vj = kv + striped_kv_index(true, kh, static_cast<uint32_t>(j), 0,
                                                               num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    bf16_axpy_f32(acc.data(), p, vj, static_cast<int>(DH));
                }
                uint16_t* oh = out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
                for (; d + 16 <= DH; d += 16) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d), f2bf_512(_mm512_loadu_ps(acc.data() + d)));
                }
#endif
                for (; d < DH; d++) oh[d] = f2bf(acc[d]);
            }
        }
    }
}

/// Causal GQA attention for one segment (`seg_len` tokens starting at row `seg_row0` in `q`/`k_seg`/`v_seg`/`out`)
/// attending to cached prefix positions `[0, prefix_len)` in the striped 4-band `kv_prefix` buffer followed by
/// its own segment-local positions `[0, t]` in contiguous `k_seg`/`v_seg`.
/// Used by batched reranker scoring so independent document prompts share a cached prefix without writing
/// ephemeral prompt keys/values into the shared KV cache or leaking across prompts.
FLM_Q4NX_HIDDEN inline void gqa_attention_striped_segmented_host(uint16_t* out,
                                                                 const uint16_t* q,
                                                                 const uint16_t* k_seg,
                                                                 const uint16_t* v_seg,
                                                                 const uint16_t* kv_prefix,
                                                                 int seg_row0,
                                                                 int seg_len,
                                                                 int prefix_len,
                                                                 uint32_t num_heads,
                                                                 uint32_t num_kv_heads,
                                                                 uint32_t DH,
                                                                 size_t K03_off,
                                                                 size_t K47_off,
                                                                 size_t V03_off,
                                                                 size_t V47_off) {
    if (!out || !q || !k_seg || !v_seg || seg_row0 < 0 || seg_len <= 0 || prefix_len < 0 ||
        (prefix_len > 0 && !kv_prefix) ||
        static_cast<int64_t>(prefix_len) + static_cast<int64_t>(seg_len) > std::numeric_limits<int>::max() ||
        num_heads == 0 || num_kv_heads < 2 || (num_kv_heads % 2) != 0 || DH == 0 ||
        num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0) {
        return;
    }
    const uint32_t DQ = num_heads * DH;
    const uint32_t DK = num_kv_heads * DH;
    const uint32_t rep = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    const size_t score_cap = static_cast<size_t>(static_cast<int64_t>(prefix_len) + static_cast<int64_t>(seg_len));
    const bool use_omp = (static_cast<size_t>(seg_len) * num_heads * score_cap) >= 1024;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> qf;
        static thread_local std::vector<float> acc;
        if (scores.size() < score_cap) scores.resize(score_cap);
        if (qf.size() < DH) qf.resize(DH);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int t = 0; t < seg_len; t++) {
            for (uint32_t hd = 0; hd < num_heads; hd++) {
                const int pos = prefix_len + t;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(seg_row0 + t) * DQ + static_cast<size_t>(hd) * DH;
                for (uint32_t d = 0; d < DH; d++) qf[d] = bf2f(qh[d]);

                float mx = -3.4e38f;
                for (int j = 0; j < prefix_len; j++) {
                    const uint16_t* kj = kv_prefix + striped_kv_index(false, kh, static_cast<uint32_t>(j), 0,
                                                                      num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    const float sc = bf16_dot_f32(qf.data(), kj, static_cast<int>(DH)) * scale;
                    scores[static_cast<size_t>(j)] = sc;
                    if (j == 0 || sc > mx) mx = sc;
                }
                for (int u = 0; u <= t; u++) {
                    const int j = prefix_len + u;
                    const uint16_t* kj = k_seg + static_cast<size_t>(seg_row0 + u) * DK + static_cast<size_t>(kh) * DH;
                    const float sc = bf16_dot_f32(qf.data(), kj, static_cast<int>(DH)) * scale;
                    scores[static_cast<size_t>(j)] = sc;
                    if (j == 0 || sc > mx) mx = sc;
                }

                float sum = 0.0f;
                for (int j = 0; j <= pos; j++) {
                    const float e = std::exp(scores[static_cast<size_t>(j)] - mx);
                    scores[static_cast<size_t>(j)] = e;
                    sum += e;
                }
                const float inv_sum = 1.0f / sum;
                std::fill_n(acc.data(), DH, 0.0f);
                for (int j = 0; j < prefix_len; j++) {
                    const float p = bf2f(f2bf(scores[static_cast<size_t>(j)] * inv_sum));
                    const uint16_t* vj = kv_prefix + striped_kv_index(true, kh, static_cast<uint32_t>(j), 0,
                                                                      num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    bf16_axpy_f32(acc.data(), p, vj, static_cast<int>(DH));
                }
                for (int u = 0; u <= t; u++) {
                    const int j = prefix_len + u;
                    const float p = bf2f(f2bf(scores[static_cast<size_t>(j)] * inv_sum));
                    const uint16_t* vj = v_seg + static_cast<size_t>(seg_row0 + u) * DK + static_cast<size_t>(kh) * DH;
                    bf16_axpy_f32(acc.data(), p, vj, static_cast<int>(DH));
                }
                uint16_t* oh = out + static_cast<size_t>(seg_row0 + t) * DQ + static_cast<size_t>(hd) * DH;
                uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
                for (; d + 16 <= DH; d += 16) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d), f2bf_512(_mm512_loadu_ps(acc.data() + d)));
                }
#endif
                for (; d < DH; d++) oh[d] = f2bf(acc[d]);
            }
        }
    }
}

/// Causal GQA attention on host reading K/V from a non-striped linear KV cache (global when
/// `window_size <= 0`, or circular ring buffer of `window_size` slots indexed by `pos % window_size`).
/// When `window_size > 0`, callers must pass `n == 1` or `pos0 + n <= window_size` so new K/V writes
/// do not overwrite older ring slots still needed by earlier tokens in the batch; for multi-token
/// sliding-window prefill that may wrap the ring, use `gqa_attention_sliding_prefill_host()`.
/// Supports arbitrary `num_kv_heads >= 1` (including `num_kv_heads = 1` MQA in Gemma3-1B and
/// `num_kv_heads = 2` GQA in Qwen2.5-3B).
FLM_Q4NX_HIDDEN inline void gqa_attention_linear_host(uint16_t* out,
                                                      const uint16_t* q,
                                                      const uint16_t* k_cache,
                                                      const uint16_t* v_cache,
                                                      int n,
                                                      int pos0,
                                                      uint32_t num_heads,
                                                      uint32_t num_kv_heads,
                                                      uint32_t DH,
                                                      float scale,
                                                      int window_size = 0) {
    if (!out || !q || !k_cache || !v_cache || n <= 0 || pos0 < 0 ||
        static_cast<int64_t>(pos0) + static_cast<int64_t>(n) > std::numeric_limits<int>::max() ||
        num_heads == 0 || num_kv_heads == 0 ||
        DH == 0 || num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0) {
        return;
    }
    const uint32_t DQ = num_heads * DH;
    const uint32_t DK = num_kv_heads * DH;
    const uint32_t rep = num_heads / num_kv_heads;
    const int64_t total_len = static_cast<int64_t>(pos0) + static_cast<int64_t>(n);
    const size_t max_keys = (window_size > 0)
        ? static_cast<size_t>(std::min<int64_t>(total_len, window_size))
        : static_cast<size_t>(total_len);
    const bool use_omp = (static_cast<size_t>(n) * num_heads * max_keys) >= 1024;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> qf;
        static thread_local std::vector<float> acc;
        if (scores.size() < max_keys) scores.resize(max_keys);
        if (qf.size() < DH) qf.resize(DH);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int t = 0; t < n; t++) {
            for (uint32_t hd = 0; hd < num_heads; hd++) {
                const int pos = pos0 + t;
                const int j_lo = (window_size > 0) ? std::max(0, pos - window_size + 1) : 0;
                const int count = pos - j_lo + 1;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                for (uint32_t d = 0; d < DH; d++) qf[d] = bf2f(qh[d]);

                float mx = -3.4e38f;
                for (int idx = 0; idx < count; ++idx) {
                    const int j = j_lo + idx;
                    const int slot = (window_size > 0) ? (j % window_size) : j;
                    const uint16_t* kj = k_cache + static_cast<size_t>(slot) * DK + static_cast<size_t>(kh) * DH;
                    const float sc = bf16_dot_f32(qf.data(), kj, static_cast<int>(DH)) * scale;
                    scores[static_cast<size_t>(idx)] = sc;
                    if (idx == 0 || sc > mx) mx = sc;
                }

                float sum = 0.0f;
                for (int idx = 0; idx < count; ++idx) {
                    const float e = std::exp(scores[static_cast<size_t>(idx)] - mx);
                    scores[static_cast<size_t>(idx)] = e;
                    sum += e;
                }
                const float inv_sum = 1.0f / sum;
                std::fill_n(acc.data(), DH, 0.0f);
                for (int idx = 0; idx < count; ++idx) {
                    const int j = j_lo + idx;
                    const int slot = (window_size > 0) ? (j % window_size) : j;
                    const float p = bf2f(f2bf(scores[static_cast<size_t>(idx)] * inv_sum));
                    const uint16_t* vj = v_cache + static_cast<size_t>(slot) * DK + static_cast<size_t>(kh) * DH;
                    bf16_axpy_f32(acc.data(), p, vj, static_cast<int>(DH));
                }
                uint16_t* oh = out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
                for (; d + 16 <= DH; d += 16) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d), f2bf_512(_mm512_loadu_ps(acc.data() + d)));
                }
#endif
                for (; d < DH; d++) oh[d] = f2bf(acc[d]);
            }
        }
    }
}

/// Wrap-safe multi-token sliding-window GQA attention on host.
/// Reads history positions `j < pos0` from untouched circular ring buffers (`ring_k`/`ring_v` of
/// `window_size` slots) and in-flight chunk positions `j >= pos0` from contiguous `[n, DK]` buffers
/// (`new_k`/`new_v`), avoiding circular-ring overwrite before earlier queries in the chunk attend.
FLM_Q4NX_HIDDEN inline void gqa_attention_sliding_prefill_host(uint16_t* out,
                                                               const uint16_t* q,
                                                               const uint16_t* ring_k,
                                                               const uint16_t* ring_v,
                                                               const uint16_t* new_k,
                                                               const uint16_t* new_v,
                                                               int n,
                                                               int pos0,
                                                               uint32_t num_heads,
                                                               uint32_t num_kv_heads,
                                                               uint32_t DH,
                                                               float scale,
                                                               int window_size) {
    if (!out || !q || !ring_k || !ring_v || !new_k || !new_v || n <= 0 || pos0 < 0 ||
        static_cast<int64_t>(pos0) + static_cast<int64_t>(n) > std::numeric_limits<int>::max() ||
        num_heads == 0 || num_kv_heads == 0 || DH == 0 || window_size <= 0 ||
        num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0) {
        return;
    }
    const uint32_t DQ = num_heads * DH;
    const uint32_t DK = num_kv_heads * DH;
    const uint32_t rep = num_heads / num_kv_heads;
    const int64_t total_len = static_cast<int64_t>(pos0) + static_cast<int64_t>(n);
    const size_t max_keys = static_cast<size_t>(std::min<int64_t>(total_len, window_size));
    const bool use_omp = (static_cast<size_t>(n) * num_heads * max_keys) >= 1024;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> qf;
        static thread_local std::vector<float> acc;
        if (scores.size() < max_keys) scores.resize(max_keys);
        if (qf.size() < DH) qf.resize(DH);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, 4) collapse(2)
        for (int t = 0; t < n; t++) {
            for (uint32_t hd = 0; hd < num_heads; hd++) {
                const int pos = pos0 + t;
                const int j_lo = std::max(0, pos - window_size + 1);
                const int count = pos - j_lo + 1;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                for (uint32_t d = 0; d < DH; d++) qf[d] = bf2f(qh[d]);

                float mx = -3.4e38f;
                for (int idx = 0; idx < count; ++idx) {
                    const int j = j_lo + idx;
                    const uint16_t* kj = (j < pos0)
                        ? (ring_k + static_cast<size_t>(j % window_size) * DK + static_cast<size_t>(kh) * DH)
                        : (new_k + static_cast<size_t>(j - pos0) * DK + static_cast<size_t>(kh) * DH);
                    const float sc = bf16_dot_f32(qf.data(), kj, static_cast<int>(DH)) * scale;
                    scores[static_cast<size_t>(idx)] = sc;
                    if (idx == 0 || sc > mx) mx = sc;
                }

                float sum = 0.0f;
                for (int idx = 0; idx < count; ++idx) {
                    const float e = std::exp(scores[static_cast<size_t>(idx)] - mx);
                    scores[static_cast<size_t>(idx)] = e;
                    sum += e;
                }
                const float inv_sum = 1.0f / sum;
                std::fill_n(acc.data(), DH, 0.0f);
                for (int idx = 0; idx < count; ++idx) {
                    const int j = j_lo + idx;
                    const float p = bf2f(f2bf(scores[static_cast<size_t>(idx)] * inv_sum));
                    const uint16_t* vj = (j < pos0)
                        ? (ring_v + static_cast<size_t>(j % window_size) * DK + static_cast<size_t>(kh) * DH)
                        : (new_v + static_cast<size_t>(j - pos0) * DK + static_cast<size_t>(kh) * DH);
                    bf16_axpy_f32(acc.data(), p, vj, static_cast<int>(DH));
                }
                uint16_t* oh = out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
                for (; d + 16 <= DH; d += 16) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d), f2bf_512(_mm512_loadu_ps(acc.data() + d)));
                }
#endif
                for (; d < DH; d++) oh[d] = f2bf(acc[d]);
            }
        }
    }
}

/// \brief Bitwise IEEE-754 finiteness check immune to `-ffast-math` / `-ffinite-math-only`.
inline bool host_is_finite_f64(double x) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFull) != 0x7FFull;
}

/// \brief Compute maximum valid row capacity of a host-backed KV layer buffer without plane overlap.
inline size_t host_kv_layer_max_rows(size_t buf_elems,
                                     bool striped,
                                     size_t DK,
                                     size_t DV,
                                     size_t k47,
                                     size_t v03,
                                     size_t v47,
                                     size_t v_offset) noexcept {
    if (DK == 0 || DV == 0) return 0;
    if (striped) {
        if (DK != DV || (DK % 2) != 0) return 0;
        const size_t stride = DK / 2;
        if (k47 > buf_elems || v03 > buf_elems || v47 > buf_elems) return 0;
        size_t planes[4] = {0, k47, v03, v47};
        std::sort(planes, planes + 4);
        size_t cap = (buf_elems - planes[3]) / stride;
        for (int p = 0; p < 3; ++p) {
            cap = std::min(cap, (planes[p + 1] - planes[p]) / stride);
        }
        return cap;
    }
    if (v_offset > buf_elems) return 0;
    return std::min(v_offset / DK, (buf_elems - v_offset) / DV);
}

/// \brief Return true if a host-backed KV layer buffer can safely address rows `[0, end_row)`.
inline bool host_kv_layer_fits(size_t buf_elems,
                               bool striped,
                               size_t DK,
                               size_t DV,
                               size_t k47,
                               size_t v03,
                               size_t v47,
                               size_t v_offset,
                               size_t end_row) noexcept {
    return end_row <= host_kv_layer_max_rows(buf_elems, striped, DK, DV, k47, v03, v47, v_offset);
}

#ifndef FLM_Q4NX_HOST_STANDALONE
// ---------------------------------------------------------------------------------------------------------------
// Host-backed KV state helpers (for flm_state_api when KV caches live in host RAM on AIE2)
// ---------------------------------------------------------------------------------------------------------------

template <class Caches>
inline void host_kv_zero(Caches& kv_caches, const kv_row_layout& l, size_t from, size_t to,
                         const std::vector<bool>* attn = nullptr) {
    if (!l.valid() || to <= from) return;
    for (size_t i = 0; i < kv_caches.size(); i++) {
        if (!kv_rows_layer(attn, i)) continue;
        const size_t max_rows = host_kv_layer_max_rows(
            kv_caches[i].size(), l.striped, l.DK, l.DV, l.k47, l.v03, l.v47, l.v_offset);
        const size_t layer_to = std::min(to, max_rows);
        if (layer_to <= from) continue;
        const size_t rows = layer_to - from;
        bf16* kv = kv_caches[i].data();
        if (l.striped) {
            const size_t stride = l.stride();
            for (size_t plane : {size_t(0), l.k47, l.v03, l.v47}) {
                std::memset(kv + plane + from * stride, 0, rows * stride * sizeof(bf16));
            }
        } else {
            std::memset(kv + from * l.DK, 0, rows * l.DK * sizeof(bf16));
            std::memset(kv + l.v_offset + from * l.DV, 0, rows * l.DV * sizeof(bf16));
        }
    }
}

template <class Caches>
inline int host_kv_read(hybrid_engine_state& st, Caches& kv_caches, const kv_row_layout& l, int length, int kv_from,
                        int general_token_idx = -1, const std::vector<bool>* attn = nullptr) {
    if (!l.valid() || length < 0) return -1;
    kv_from = std::clamp(kv_from, 0, length);
    const size_t rows = static_cast<size_t>(length - kv_from);
    const size_t layers = kv_caches.size();
    if (rows > 0) {
        for (size_t i = 0; i < layers; i++) {
            if (!kv_rows_layer(attn, i)) continue;
            if (!host_kv_layer_fits(kv_caches[i].size(), l.striped, l.DK, l.DV,
                                    l.k47, l.v03, l.v47, l.v_offset, static_cast<size_t>(length))) {
                return -1;
            }
        }
    }
    st.state.assign(layers, buffer<bf16>());
    st.kv_k.resize(layers);
    st.kv_v.resize(layers);
    for (size_t i = 0; i < layers; i++) {
        if (rows == 0 || !kv_rows_layer(attn, i)) {
            st.kv_k[i] = buffer<bf16>();
            st.kv_v[i] = buffer<bf16>();
            continue;
        }
        if (st.kv_k[i].size() != rows * l.DK) st.kv_k[i] = buffer<bf16>(rows * l.DK);
        if (st.kv_v[i].size() != rows * l.DV) st.kv_v[i] = buffer<bf16>(rows * l.DV);
        kv_rows_copy(kv_caches[i].data(), l, static_cast<size_t>(kv_from), rows,
                     st.kv_k[i].data(), st.kv_v[i].data(), true);
    }
    st.filled = true;
    st.context_length = length;
    st.kv_from = kv_from;
    st.general_token_idx = general_token_idx >= 0 ? general_token_idx : length;
    return length;
}

template <class Caches>
inline int host_kv_write(const hybrid_engine_state& st, Caches& kv_caches, const kv_row_layout& l, size_t max_length,
                         const std::vector<bool>* attn = nullptr) {
    if (st.kv_from < 0 || st.context_length < 0 || st.kv_from > st.context_length) return -1;
    if (!kv_rows_fits(st, kv_caches, l, max_length, attn)) return -1;
    const size_t rows = static_cast<size_t>(st.context_length - st.kv_from);
    if (rows == 0) return st.context_length;
    for (size_t i = 0; i < kv_caches.size(); i++) {
        if (!kv_rows_layer(attn, i)) continue;
        if (!host_kv_layer_fits(kv_caches[i].size(), l.striped, l.DK, l.DV,
                                l.k47, l.v03, l.v47, l.v_offset, static_cast<size_t>(st.context_length))) {
            return -1;
        }
    }
    for (size_t i = 0; i < kv_caches.size(); i++) {
        if (!kv_rows_layer(attn, i)) continue;
        kv_rows_copy(kv_caches[i].data(), l, static_cast<size_t>(st.kv_from), rows,
                     const_cast<bf16*>(st.kv_k[i].data()), const_cast<bf16*>(st.kv_v[i].data()), false);
    }
    return st.context_length;
}

// ---------------------------------------------------------------------------------------------------------------
// Unified AIE2 linear-projection runner (16-core BF16 GEMM prefill + 14-core Q4NX L=1 hybrid/NPU decode)
// ---------------------------------------------------------------------------------------------------------------

class Aie2LinearRunner {
public:
    enum class DecodeMode { Hybrid, Npu, Cpu };

    ~Aie2LinearRunner() { flush_decode_profile(engine_name_.c_str()); }

    bool init(npu_xclbin_manager* npu,
              const std::string& exec_path,
              const char* engine_name,
              int default_prefill_min = 96,
              int max_k = 0,
              int max_n = 0,
              const char* host_fallback_msg = nullptr,
              bool enable_decode_npu = true,
              bool force_host_prefill = false,
              bool force_profile = false,
              bool force_verify = false,
              int max_gemm_overlays_override = 0,
              bool prefer_large_gemm = false) {
        engine_.reset();
        q4mv_.reset();
        worst_cosine_ = 1.0;
        verified_count_ = 0;
        decode_worst_cosine_ = 1.0;
        decode_verified_count_ = 0;
        decode_min_mb_ = 14.0;
        decode_npu_ratio_ = 0.42;

        engine_name_ = engine_name ? engine_name : "aie2";
        prefill_min_ = std::max(1, default_prefill_min);
        std::string prefill_mode = force_host_prefill ? "host" : "aie2";
        if (const char* e = std::getenv("FLM_AIE2_PREFILL")) prefill_mode = e;
        if (const char* e = std::getenv("FLM_AIE2_PREFILL_MIN")) {
            prefill_min_ = std::max(1, std::atoi(e));
        }
        verify_ = force_verify;
        profile_ = force_profile;
        if (const char* e = std::getenv("FLM_AIE2_VERIFY")) verify_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("FLM_AIE2_PROFILE")) profile_ = (std::atoi(e) != 0);

        decode_mode_ = enable_decode_npu ? DecodeMode::Hybrid : DecodeMode::Cpu;
        if (enable_decode_npu) {
            if (const char* e = std::getenv("FLM_AIE2_DECODE")) {
                const std::string dm(e);
                if (dm == "cpu" || dm == "host") decode_mode_ = DecodeMode::Cpu;
                else if (dm == "npu") decode_mode_ = DecodeMode::Npu;
                else if (dm == "hybrid") decode_mode_ = DecodeMode::Hybrid;
            }
        }
        if (const char* e = std::getenv("FLM_AIE2_DECODE_MIN_MB")) {
            const double v = std::atof(e);
            if (host_is_finite_f64(v)) {
                decode_min_mb_ = std::max(0.0, v);
            }
        }
        if (const char* e = std::getenv("FLM_AIE2_DECODE_NPU_RATIO")) {
            const double v = std::atof(e);
            if (host_is_finite_f64(v)) {
                decode_npu_ratio_ = std::clamp(v, 0.0, 1.0);
            }
        }
        decode_verify_ = verify_;
        if (const char* e = std::getenv("FLM_AIE2_DECODE_VERIFY")) decode_verify_ = (std::atoi(e) != 0);
        decode_profile_ = profile_;
        if (const char* e = std::getenv("FLM_AIE2_DECODE_PROFILE")) decode_profile_ = (std::atoi(e) != 0);

        if (!npu) {
            header_print("FLM", engine_name_ + ": no NPU device, running prefill and decode on host CPU");
            return false;
        }

        const std::string overlay_dir = flm::aie2::resolve_overlay_dir(exec_path);

        // Allocate the single dynamic Q4NX L=1 decode context FIRST (1 hw_context slot) so co-loaded
        // engines retain both prefill and decode acceleration within the 6-hw_context AIE2 limit.
        if (enable_decode_npu && decode_mode_ != DecodeMode::Cpu) {
            auto mv = std::make_unique<flm::aie2::Q4MatvecEngine>();
            if (mv->init(npu->get_device(), overlay_dir, profile_ || decode_profile_)) {
                q4mv_ = std::move(mv);
            }
        }

        if (prefill_mode == "host") {
            header_print("FLM", engine_name_ + " prefill: running on host CPU (FLM_AIE2_PREFILL=host)");
        } else {
            auto eng = std::make_unique<flm::aie2::GemmEngine>();
            // Cap chat prefill overlays to 4 when Q4MV is active (4 + 1 = 5 <= 6) so a co-loaded
            // embedding engine can always claim the 6th hw_context slot regardless of load order.
            const int max_gemm_overlays = (max_gemm_overlays_override > 0)
                ? max_gemm_overlays_override
                : ((q4mv_ && q4mv_->ready()) ? 4 : 0);
            if (eng->init(npu->get_device(), overlay_dir, profile_, max_k, max_n, max_gemm_overlays, prefer_large_gemm)) {
                engine_ = std::move(eng);
                header_print("FLM", engine_name_ + " prefill: AIE2 16-core BF16->FP32 GEMM ("
                             + std::to_string(engine_->overlay_count()) + " overlays, min_tokens="
                             + std::to_string(prefill_min_) + ")");
            } else {
                header_print("FLM", engine_name_ + ": xclbins_aie2 overlays not available in "
                             + overlay_dir + ", running prefill on host");
            }
        }

        if (q4mv_ && q4mv_->ready()) {
            const char* mode_str = (decode_mode_ == DecodeMode::Npu) ? "npu" : "hybrid";
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "decode: AIE2 4-col 14-core Q4NX %s (min_mb=%.1f, npu_ratio=%.2f)",
                          mode_str, decode_min_mb_, decode_npu_ratio_);
            header_print("FLM", engine_name_ + " " + std::string(buf));
        } else {
            header_print("FLM", engine_name_ + " "
                         + (host_fallback_msg
                                ? std::string(host_fallback_msg)
                                : std::string("decode: AIE2 (NPU1) detected, running fused AVX-512 Q4NX host decode")));
        }
        return ready() || decode_ready();
    }

    void set_prefill_min(int min_tokens) { prefill_min_ = std::max(1, min_tokens); }
    void set_verify(bool v) { verify_ = v; decode_verify_ = decode_verify_ || v; }
    void set_profile(bool p) { profile_ = p; decode_profile_ = decode_profile_ || p; }

    bool ready() const { return engine_ && engine_->ready(); }
    bool decode_ready() const { return q4mv_ && q4mv_->ready() && decode_mode_ != DecodeMode::Cpu; }
    DecodeMode decode_mode() const { return decode_mode_; }
    int prefill_min() const { return prefill_min_; }
    bool verify_enabled() const { return verify_; }
    bool profile_enabled() const { return profile_; }
    bool decode_verify_enabled() const { return decode_verify_; }
    bool decode_profile_enabled() const { return decode_profile_; }
    double worst_cosine() const { return worst_cosine_; }
    uint64_t verified_count() const { return verified_count_; }
    flm::aie2::GemmEngine* gemm_engine() { return engine_.get(); }
    flm::aie2::Q4MatvecEngine* q4mv_engine() { return q4mv_.get(); }

    flm::aie2::Q4MvWeightBo alloc_weight_bo(size_t bytes) {
        if (!decode_ready()) return flm::aie2::Q4MvWeightBo{};
        return q4mv_->alloc_weight_bo(bytes);
    }

    void begin_prefill() {
        flush_decode_profile(engine_name_.c_str());
        prefill_t0_ = std::chrono::steady_clock::now();
        worst_cosine_ = 1.0;
        verified_count_ = 0;
        if (engine_ && engine_->ready()) {
            engine_->reset_stats();
        }
    }

    void flush_profile() {
        flush_decode_profile(engine_name_.c_str());
    }

    void flush_decode_profile(const char* engine_name) {
        if (!q4mv_ || !q4mv_->ready()) return;
        const auto st = q4mv_->stats();
        bool emitted = false;
        if (decode_verify_ && decode_verified_count_ > 0) {
            std::fprintf(stderr, "[%s-aie2-decode-verify] projections=%llu worst_cosine=%.8f\n",
                         engine_name,
                         static_cast<unsigned long long>(decode_verified_count_),
                         decode_worst_cosine_);
            decode_verified_count_ = 0;
            decode_worst_cosine_ = 1.0;
            emitted = true;
        }
        if (decode_profile_ && st.calls > 0) {
            const double mb = static_cast<double>(st.total_bytes) / (1024.0 * 1024.0);
            if (st.async_calls > 0 && st.sync_calls == 0) {
                const double overlap_pct = st.async_wall_ms > 0.0
                    ? std::clamp(100.0 * (1.0 - st.wait_ms / st.async_wall_ms), 0.0, 100.0)
                    : 0.0;
                std::fprintf(stderr,
                             "[%s-aie2-decode-profile] q4mv_calls=%llu dispatches=%llu npu_mb=%.1f "
                             "hybrid_wall_ms=%.1f npu_host_ms=%.1f (wait=%.1f) overlap=%.1f%%\n",
                             engine_name,
                             static_cast<unsigned long long>(st.calls),
                             static_cast<unsigned long long>(st.dispatches),
                             mb, st.async_wall_ms, st.total_ms, st.wait_ms, overlap_pct);
            } else {
                const double gbps = st.sync_ms > 0.0
                    ? (static_cast<double>(st.sync_bytes) / (st.sync_ms * 1e-3) / 1e9)
                    : 0.0;
                std::fprintf(stderr,
                             "[%s-aie2-decode-profile] q4mv_calls=%llu (sync=%llu async=%llu) dispatches=%llu "
                             "npu_mb=%.1f npu_ms=%.1f (wait=%.1f) solo_bw=%.2f GB/s\n",
                             engine_name,
                             static_cast<unsigned long long>(st.calls),
                             static_cast<unsigned long long>(st.sync_calls),
                             static_cast<unsigned long long>(st.async_calls),
                             static_cast<unsigned long long>(st.dispatches),
                             mb, st.total_ms, st.wait_ms, gbps);
            }
            q4mv_->reset_stats();
            emitted = true;
        }
        if (emitted) {
            std::fflush(stderr);
        }
    }

    void end_prefill(int total_tokens, const char* engine_name) {
        if (!engine_ || !engine_->ready()) return;
        const auto st = engine_->stats_snapshot();
        bool emitted = false;
        if (verify_ && verified_count_ > 0) {
            std::fprintf(stderr, "[%s-aie2-verify] summary: projections=%llu worst_cosine=%.8f\n",
                         engine_name,
                         static_cast<unsigned long long>(verified_count_),
                         worst_cosine_);
            emitted = true;
        }
        if (profile_ && st.calls > 0) {
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - prefill_t0_).count();
            const double gflops = st.total_ms > 0.0 ? (st.total_flops / (st.total_ms * 1e-3) / 1e9) : 0.0;
            std::fprintf(stderr,
                         "[%s-aie2-profile] tokens=%d prefill_ms=%.1f npu_calls=%llu dispatches=%llu "
                         "npu_ms=%.1f (wait=%.1f prep=%.1f) effective_gflops=%.1f\n",
                         engine_name, total_tokens, wall_ms,
                         static_cast<unsigned long long>(st.calls),
                         static_cast<unsigned long long>(st.dispatches),
                         st.total_ms, st.wait_ms, st.prep_ms, gflops);
            emitted = true;
        }
        if (emitted) {
            std::fflush(stderr);
        }
    }

    void linear(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int n,
                const char* tag, int min_tokens_override = -1) {
        const int min_tok = (min_tokens_override > 0) ? min_tokens_override : prefill_min_;
        if (engine_ && engine_->ready() && n >= min_tok &&
            (W.rows % QB_ROWS) == 0 && (W.cols % QB_COLS) == 0 &&
            engine_->supports_dims(n, W.cols, W.rows)) {
            const bool ok = engine_->gemm_bf16_tiled(
                n, W.cols, W.rows, x, ldx, y, ldy,
                flm::aie2::TileBFillerStrided([&W](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_submatrix_bf16(dst, W, n0, k0, n_valid, k_valid, dst_stride);
                }));
            if (ok) {
                if (verify_) {
                    std::vector<uint16_t> ref(static_cast<size_t>(n) * static_cast<size_t>(W.rows));
                    matmul(ref.data(), W.rows, W, x, ldx, n);
                    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
                    int nf_y = 0, nf_ref = 0, nf_x = 0;
                    for (int r = 0; r < n; r++) {
                        for (int c = 0; c < W.cols; c++) {
                            const uint16_t raw_x = x[static_cast<size_t>(r) * ldx + c];
                            if ((raw_x & 0x7F80u) == 0x7F80u) ++nf_x;
                        }
                        for (int c = 0; c < W.rows; c++) {
                            const uint16_t raw_y = y[static_cast<size_t>(r) * ldy + c];
                            const uint16_t raw_r = ref[static_cast<size_t>(r) * W.rows + c];
                            if ((raw_y & 0x7F80u) == 0x7F80u) ++nf_y;
                            if ((raw_r & 0x7F80u) == 0x7F80u) ++nf_ref;
                            const double a = static_cast<double>(bf2f(raw_y));
                            const double b = static_cast<double>(bf2f(raw_r));
                            dot += a * b;
                            na += a * a;
                            nb += b * b;
                            max_abs = std::max(max_abs, std::fabs(a - b));
                        }
                    }
                    const double denom = std::sqrt(na) * std::sqrt(nb) + 1e-30;
                    double cos = (nf_y > 0 || nf_ref > 0) ? -1.0 : (dot / denom);
                    if (!host_is_finite_f64(cos)) cos = -1.0;
                    worst_cosine_ = std::min(worst_cosine_, cos);
                    verified_count_++;
                    if (!(cos >= 0.9999) || profile_) {
                        std::fprintf(stderr, "[aie2-verify] %s %dx%dx%d: cosine=%.8f max_abs=%.6f",
                                     tag, n, W.cols, W.rows, cos, max_abs);
                        if (nf_x || nf_y || nf_ref || !(cos >= 0.9999)) {
                            std::fprintf(stderr, " (nf_x=%d nf_y=%d nf_ref=%d dot=%g na=%g nb=%g)",
                                         nf_x, nf_y, nf_ref, dot, na, nb);
                        }
                        std::fprintf(stderr, "\n");
                    }
                }
                return;
            }
        }
        matmul(y, ldy, W, x, ldx, n);
    }

    /// \brief Single-token Q4NX matvec (BF16 output) using persistent BO on AIE2 (Hybrid / NPU / CPU).
    void linear_vec_bo(uint16_t* y,
                       const qmat& W,
                       const flm::aie2::Q4MvWeightBo& bo,
                       uint64_t w_off,
                       const uint16_t* x,
                       const char* tag) {
        bool ran_npu = false;
        if (decode_ready() && bo.valid() && W.vblocks == 2 && W.slice_rb == 0 &&
            flm::aie2::q4mv_supports_shape(W.rows, W.cols)) {
            if (decode_mode_ == DecodeMode::Npu) {
                ran_npu = q4mv_->matvec_bf16(bo, w_off, W.rows, W.cols, W.is_signed, x, y);
            } else if (decode_mode_ == DecodeMode::Hybrid) {
                const int npu_rows = flm::aie2::compute_hybrid_npu_rows(
                    W.rows, W.cols, decode_npu_ratio_, decode_min_mb_, flm::aie2::kQ4MvRowGroup);
                if (npu_rows == W.rows) {
                    ran_npu = q4mv_->matvec_bf16(bo, w_off, W.rows, W.cols, W.is_signed, x, y);
                } else if (npu_rows > 0) {
                    flm::aie2::Q4MatvecEngine::AsyncOp op;
                    if (q4mv_->start_async(op, bo, w_off, npu_rows, W.cols, W.is_signed, x)) {
                        matmul_vec_fused_range(y, W, x, npu_rows / QB_ROWS, W.rows / QB_ROWS);
                        if (q4mv_->finish_async_bf16(op, y)) {
                            ran_npu = true;
                        } else {
                            // NPU failed mid-op: complete lower rows on CPU cleanly.
                            matmul_vec_fused_range(y, W, x, 0, npu_rows / QB_ROWS);
                            return;
                        }
                    }
                }
            }
        }
        if (!ran_npu) {
            matmul_vec_fused(y, W, x);
            return;
        }
        if (decode_verify_) {
            verify_decode_bf16(y, W, x, tag);
        }
    }

    /// \brief Single-token Q4NX matvec (FP32 output) using persistent BO on AIE2 (Hybrid / NPU / CPU).
    void linear_vec_f32_bo(float* y_f32,
                           const qmat& W,
                           const flm::aie2::Q4MvWeightBo& bo,
                           uint64_t w_off,
                           const uint16_t* x,
                           const char* tag) {
        bool ran_npu = false;
        if (decode_ready() && bo.valid() && W.vblocks == 2 && W.slice_rb == 0 &&
            flm::aie2::q4mv_supports_shape(W.rows, W.cols)) {
            if (decode_mode_ == DecodeMode::Npu) {
                ran_npu = q4mv_->matvec_f32(bo, w_off, W.rows, W.cols, W.is_signed, x, y_f32);
            } else if (decode_mode_ == DecodeMode::Hybrid) {
                const int npu_rows = flm::aie2::compute_hybrid_npu_rows(
                    W.rows, W.cols, decode_npu_ratio_, decode_min_mb_, flm::aie2::kQ4MvRowGroup);
                if (npu_rows == W.rows) {
                    ran_npu = q4mv_->matvec_f32(bo, w_off, W.rows, W.cols, W.is_signed, x, y_f32);
                } else if (npu_rows > 0) {
                    flm::aie2::Q4MatvecEngine::AsyncOp op;
                    if (q4mv_->start_async(op, bo, w_off, npu_rows, W.cols, W.is_signed, x)) {
                        matmul_vec_fused_f32_range(y_f32, W, x, npu_rows / QB_ROWS, W.rows / QB_ROWS);
                        if (q4mv_->finish_async(op, y_f32)) {
                            ran_npu = true;
                        } else {
                            matmul_vec_fused_f32_range(y_f32, W, x, 0, npu_rows / QB_ROWS);
                            return;
                        }
                    }
                }
            }
        }
        if (!ran_npu) {
            matmul_vec_fused_f32_range(y_f32, W, x, 0, W.rows / QB_ROWS);
            return;
        }
        if (decode_verify_) {
            std::vector<float> ref(static_cast<size_t>(W.rows));
            matmul_vec_fused_f32_range(ref.data(), W, x, 0, W.rows / QB_ROWS);
            double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
            int nf_y = 0, nf_ref = 0;
            for (int i = 0; i < W.rows; ++i) {
                const double a = y_f32[i], b = ref[i];
                if (!host_is_finite_f64(a)) ++nf_y;
                if (!host_is_finite_f64(b)) ++nf_ref;
                dot += a * b; na += a * a; nb += b * b;
                max_abs = std::max(max_abs, std::fabs(a - b));
            }
            double cos = (nf_y > 0 || nf_ref > 0) ? -1.0 : (dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30));
            if (!host_is_finite_f64(cos)) cos = -1.0;
            decode_worst_cosine_ = std::min(decode_worst_cosine_, cos);
            decode_verified_count_++;
            if (!(cos >= 0.9999) || decode_profile_) {
                std::fprintf(stderr, "[aie2-decode-verify] %s %dx%d: cosine=%.8f max_abs=%.6f",
                             tag, W.rows, W.cols, cos, max_abs);
                if (nf_y || nf_ref) {
                    std::fprintf(stderr, " (nf_y=%d nf_ref=%d)", nf_y, nf_ref);
                }
                std::fprintf(stderr, "\n");
            }
        }
    }

    /// \brief Unified projection: routes L=1 through persistent-BO Q4MatvecEngine and L>1 through GemmEngine.
    void linear_bo(uint16_t* y,
                   int ldy,
                   const qmat& W,
                   const flm::aie2::Q4MvWeightBo& bo,
                   uint64_t w_off,
                   const uint16_t* x,
                   int ldx,
                   int n,
                   const char* tag,
                   int min_tokens_override = -1) {
        if (n == 1 && !(engine_ && engine_->ready() && 1 >= ((min_tokens_override > 0) ? min_tokens_override : prefill_min_))) {
            linear_vec_bo(y, W, bo, w_off, x, tag);
            return;
        }
        linear(y, ldy, W, x, ldx, n, tag, min_tokens_override);
    }

    /// SwiGLU MLP up+gate projection: out = bf16(bf16(silu(bf16(x @ W_gate^T))) * bf16(x @ W_up^T)).
    /// Uses single-pass fused AVX-512 matmul_vec_swiglu_fused when decoding a single token on host,
    /// and dispatches to 16-core AIE2 GemmEngine during prefill.
    void linear_swiglu(uint16_t* out, uint16_t* up_scratch, const qmat& W_up, const qmat& W_gate,
                       const uint16_t* x, int D, int I, int n) {
        const bool use_npu = engine_ && engine_->ready() && n >= prefill_min_;
        if (n == 1 && !use_npu) {
            matmul_vec_swiglu_fused(out, W_up, W_gate, x);
            return;
        }
        linear(up_scratch, I, W_up, x, D, n, "ffn_up");
        linear(out, I, W_gate, x, D, n, "ffn_gate");
        swiglu_bf16(out, out, up_scratch, static_cast<size_t>(n) * static_cast<size_t>(I));
    }

    /// GeGLU MLP up+gate projection: out = bf16(bf16(gelu_tanh(bf16(x @ W_gate^T))) * bf16(x @ W_up^T)).
    void linear_geglu(uint16_t* out, uint16_t* up_scratch, const qmat& W_up, const qmat& W_gate,
                      const uint16_t* x, int D, int I, int n) {
        const bool use_npu = engine_ && engine_->ready() && n >= prefill_min_;
        if (n == 1 && !use_npu) {
            matmul_vec_geglu_fused(out, W_up, W_gate, x);
            return;
        }
        linear(up_scratch, I, W_up, x, D, n, "ffn_up");
        linear(out, I, W_gate, x, D, n, "ffn_gate");
        geglu_bf16(out, out, up_scratch, static_cast<size_t>(n) * static_cast<size_t>(I));
    }

    /// \brief Hybrid/NPU/CPU SwiGLU MLP projection reading interleaved `[up_slice, gate_slice]` pairs
    /// directly from a persistent `host_only` XRT BO at `upgate_off` during `L = 1` decode.
    void linear_swiglu_bo(uint16_t* out,
                          uint16_t* up_scratch,
                          const qmat& W_up,
                          const qmat& W_gate,
                          const flm::aie2::Q4MvWeightBo& bo,
                          uint64_t upgate_off,
                          int slice_rows,
                          const uint16_t* x,
                          int D,
                          int I,
                          int n) {
        linear_gated_bo_impl(out, up_scratch, W_up, W_gate, bo, upgate_off, slice_rows, x, D, I, n, false);
    }

    /// \brief Hybrid/NPU/CPU GeGLU MLP projection reading interleaved `[up_slice, gate_slice]` pairs
    /// directly from a persistent `host_only` XRT BO at `upgate_off` during `L = 1` decode.
    void linear_geglu_bo(uint16_t* out,
                         uint16_t* up_scratch,
                         const qmat& W_up,
                         const qmat& W_gate,
                         const flm::aie2::Q4MvWeightBo& bo,
                         uint64_t upgate_off,
                         int slice_rows,
                         const uint16_t* x,
                         int D,
                         int I,
                         int n) {
        linear_gated_bo_impl(out, up_scratch, W_up, W_gate, bo, upgate_off, slice_rows, x, D, I, n, true);
    }

    /// Dense BF16 linear projection: Y[M, N] = bf16(X[M, K] @ W[N, K]^T).
    /// Dispatches to 16-core AIE2 GemmEngine when M >= prefill_min_, with optional FP32 cosine verification.
    void linear_bf16(uint16_t* y, int ldy, const uint16_t* w, int ldw,
                     const uint16_t* x, int ldx, int M, int K, int N,
                     const char* tag, int min_tokens_override = -1) {
        const int min_tok = (min_tokens_override > 0) ? min_tokens_override : prefill_min_;
        if (engine_ && engine_->ready() && M >= min_tok && engine_->supports_dims(M, K, N)) {
            if (engine_->gemm_bf16(M, K, N, x, ldx, w, ldw, y, ldy)) {
                if (verify_) {
                    std::vector<uint16_t> ref(static_cast<size_t>(M) * static_cast<size_t>(N));
                    dense_bf16_matmul(ref.data(), N, w, ldw, x, ldx, M, K, N);
                    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
                    int nf_y = 0, nf_ref = 0;
                    for (int r = 0; r < M; r++) {
                        for (int c = 0; c < N; c++) {
                            const uint16_t raw_y = y[static_cast<size_t>(r) * ldy + c];
                            const uint16_t raw_r = ref[static_cast<size_t>(r) * N + c];
                            if ((raw_y & 0x7F80u) == 0x7F80u) ++nf_y;
                            if ((raw_r & 0x7F80u) == 0x7F80u) ++nf_ref;
                            const double a = static_cast<double>(bf2f(raw_y));
                            const double b = static_cast<double>(bf2f(raw_r));
                            dot += a * b;
                            na += a * a;
                            nb += b * b;
                            max_abs = std::max(max_abs, std::fabs(a - b));
                        }
                    }
                    const double denom = std::sqrt(na) * std::sqrt(nb) + 1e-30;
                    double cos = (nf_y > 0 || nf_ref > 0) ? -1.0 : (dot / denom);
                    if (!host_is_finite_f64(cos)) cos = -1.0;
                    worst_cosine_ = std::min(worst_cosine_, cos);
                    verified_count_++;
                    if (!(cos >= 0.9999) || profile_) {
                        std::fprintf(stderr, "[aie2-verify] %s %dx%dx%d: cosine=%.8f max_abs=%.6f\n",
                                     tag, M, K, N, cos, max_abs);
                    }
                }
                return;
            }
        }
        dense_bf16_matmul(y, ldy, w, ldw, x, ldx, M, K, N);
    }

private:
    void linear_gated_bo_impl(uint16_t* out,
                              uint16_t* up_scratch,
                              const qmat& W_up,
                              const qmat& W_gate,
                              const flm::aie2::Q4MvWeightBo& bo,
                              uint64_t upgate_off,
                              int slice_rows,
                              const uint16_t* x,
                              int D,
                              int I,
                              int n,
                              bool is_geglu) {
        const bool use_prefill_gemm = engine_ && engine_->ready() && n >= prefill_min_;
        if (n != 1 || use_prefill_gemm) {
            if (is_geglu) {
                linear_geglu(out, up_scratch, W_up, W_gate, x, D, I, n);
            } else {
                linear_swiglu(out, up_scratch, W_up, W_gate, x, D, I, n);
            }
            return;
        }
        auto run_host_range = [&](int rb_lo, int rb_hi) {
            if (is_geglu) {
                matmul_vec_geglu_fused_range(out, W_up, W_gate, x, rb_lo, rb_hi);
            } else {
                matmul_vec_swiglu_fused_range(out, W_up, W_gate, x, rb_lo, rb_hi);
            }
        };
        const int pair_rows = 2 * slice_rows;
        bool ran_npu = false;
        if (decode_ready() && bo.valid() && W_up.vblocks == 2 && W_gate.vblocks == 2 &&
            W_up.is_signed == W_gate.is_signed && slice_rows > 0 && (I % slice_rows) == 0 &&
            (slice_rows % flm::aie2::kQ4MvRowGroup) == 0 &&
            W_up.slice_rb == slice_rows / QB_ROWS && W_gate.slice_rb == slice_rows / QB_ROWS &&
            flm::aie2::q4mv_supports_shape(2 * I, D)) {
            int npu_total_rows = 0;
            if (decode_mode_ == DecodeMode::Npu) {
                npu_total_rows = 2 * I;
            } else if (decode_mode_ == DecodeMode::Hybrid) {
                npu_total_rows = flm::aie2::compute_hybrid_npu_rows(
                    2 * I, D, decode_npu_ratio_, decode_min_mb_, pair_rows);
            }
            if (npu_total_rows > 0 && (npu_total_rows % pair_rows) == 0) {
                const int npu_slices = npu_total_rows / pair_rows;
                const int npu_out_rows = npu_slices * slice_rows;
                if (static_cast<int>(swiglu_npu_f32_.size()) < npu_total_rows) {
                    swiglu_npu_f32_.resize(static_cast<size_t>(npu_total_rows));
                }
                if (npu_total_rows == 2 * I) {
                    ran_npu = q4mv_->matvec_f32(bo, upgate_off, 2 * I, D, W_up.is_signed, x, swiglu_npu_f32_.data());
                } else {
                    flm::aie2::Q4MatvecEngine::AsyncOp op;
                    if (q4mv_->start_async(op, bo, upgate_off, npu_total_rows, D, W_up.is_signed, x)) {
                        run_host_range(npu_out_rows / QB_ROWS, I / QB_ROWS);
                        if (q4mv_->finish_async(op, swiglu_npu_f32_.data())) {
                            ran_npu = true;
                        } else {
                            run_host_range(0, npu_out_rows / QB_ROWS);
                            return;
                        }
                    }
                }
                if (ran_npu) {
                    for (int s = 0; s < npu_slices; ++s) {
                        const float* u_f = swiglu_npu_f32_.data() + static_cast<size_t>(2 * s) * slice_rows;
                        const float* g_f = u_f + slice_rows;
                        uint16_t* dst = out + static_cast<size_t>(s) * slice_rows;
                        for (int r = 0; r < slice_rows; ++r) {
                            const uint16_t gb = f2bf(g_f[r]);
                            const uint16_t ub = f2bf(u_f[r]);
                            const float act = is_geglu ? gelu_tanh_f32(bf2f(gb)) : siluf(bf2f(gb));
                            const uint16_t av = f2bf(act);
                            dst[r] = f2bf(bf2f(av) * bf2f(ub));
                        }
                    }
                }
            }
        }
        if (!ran_npu) {
            run_host_range(0, I / QB_ROWS);
            return;
        }
        if (decode_verify_) {
            std::vector<uint16_t> ref(static_cast<size_t>(I));
            if (is_geglu) {
                matmul_vec_geglu_fused(ref.data(), W_up, W_gate, x);
            } else {
                matmul_vec_swiglu_fused(ref.data(), W_up, W_gate, x);
            }
            double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
            int nf_y = 0, nf_ref = 0;
            for (int i = 0; i < I; ++i) {
                if ((out[i] & 0x7F80u) == 0x7F80u) ++nf_y;
                if ((ref[i] & 0x7F80u) == 0x7F80u) ++nf_ref;
                const double a = static_cast<double>(bf2f(out[i]));
                const double b = static_cast<double>(bf2f(ref[i]));
                dot += a * b; na += a * a; nb += b * b;
                max_abs = std::max(max_abs, std::fabs(a - b));
            }
            double cos = (nf_y > 0 || nf_ref > 0) ? -1.0 : (dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30));
            if (!host_is_finite_f64(cos)) cos = -1.0;
            decode_worst_cosine_ = std::min(decode_worst_cosine_, cos);
            decode_verified_count_++;
            if (!(cos >= 0.9999) || decode_profile_) {
                std::fprintf(stderr, "[aie2-decode-verify] %s %dx%d: cosine=%.8f max_abs=%.6f",
                             is_geglu ? "ffn_geglu" : "ffn_swiglu", I, D, cos, max_abs);
                if (nf_y || nf_ref) {
                    std::fprintf(stderr, " (nf_y=%d nf_ref=%d)", nf_y, nf_ref);
                }
                std::fprintf(stderr, "\n");
            }
        }
    }

    void verify_decode_bf16(const uint16_t* y, const qmat& W, const uint16_t* x, const char* tag) {
        std::vector<uint16_t> ref(static_cast<size_t>(W.rows));
        matmul_vec_fused(ref.data(), W, x);
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        int nf_y = 0, nf_ref = 0;
        for (int i = 0; i < W.rows; ++i) {
            if ((y[i] & 0x7F80u) == 0x7F80u) ++nf_y;
            if ((ref[i] & 0x7F80u) == 0x7F80u) ++nf_ref;
            const double a = static_cast<double>(bf2f(y[i]));
            const double b = static_cast<double>(bf2f(ref[i]));
            dot += a * b; na += a * a; nb += b * b;
            max_abs = std::max(max_abs, std::fabs(a - b));
        }
        double cos = (nf_y > 0 || nf_ref > 0) ? -1.0 : (dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30));
        if (!host_is_finite_f64(cos)) cos = -1.0;
        decode_worst_cosine_ = std::min(decode_worst_cosine_, cos);
        decode_verified_count_++;
        if (!(cos >= 0.9999) || decode_profile_) {
            std::fprintf(stderr, "[aie2-decode-verify] %s %dx%d: cosine=%.8f max_abs=%.6f",
                         tag, W.rows, W.cols, cos, max_abs);
            if (nf_y || nf_ref) {
                std::fprintf(stderr, " (nf_y=%d nf_ref=%d)", nf_y, nf_ref);
            }
            std::fprintf(stderr, "\n");
        }
    }

    std::string engine_name_ = "aie2";
    std::unique_ptr<flm::aie2::GemmEngine> engine_;
    std::unique_ptr<flm::aie2::Q4MatvecEngine> q4mv_;
    int prefill_min_ = 96;
    DecodeMode decode_mode_ = DecodeMode::Hybrid;
    double decode_min_mb_ = 14.0;
    double decode_npu_ratio_ = 0.42;
    bool verify_ = false;
    bool profile_ = false;
    bool decode_verify_ = false;
    bool decode_profile_ = false;
    double worst_cosine_ = 1.0;
    uint64_t verified_count_ = 0;
    double decode_worst_cosine_ = 1.0;
    uint64_t decode_verified_count_ = 0;
    std::chrono::steady_clock::time_point prefill_t0_{};
    std::vector<float> swiglu_npu_f32_;
};
#endif

} // inline namespace avx512 / scalar
} // namespace q4nx
} // namespace flm

#endif // __FLM_AIE2_Q4NX_HOST_HPP__
