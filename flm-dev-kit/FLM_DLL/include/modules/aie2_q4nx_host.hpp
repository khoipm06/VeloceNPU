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
#include <initializer_list>
#include <optional>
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

inline void dequant_submatrix_bf16(uint16_t* dst, const qmat& m, int n0, int k0, int n_tile, int k_tile,
                                   int dst_stride = -1, bool partitioned = false) {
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

    // NPU upload workers stream aligned tiles even when an individual slice is small.
    // Standalone callers stream large tiles to avoid reading the destination into cache.
    const bool use_nt_stream =
        (partitioned || static_cast<size_t>(n_tile) * static_cast<size_t>(k_tile) >= 262144u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u) &&
        ((row_stride & 31u) == 0u);

    // Stage each 32x256 block into a 16 KB L1-resident tile before sequential row copies into `dst`
    // to eliminate 4 KB L1D set-associativity conflict misses at large power-of-two `row_stride`.
    const auto fill_blocks = [&](int begin, int end) {
        alignas(64) uint16_t tile[QB_ROWS][QB_COLS];
        // Long, wide slices amortize the software prefetches across consecutive blocks.
        const bool prefetch = end - begin >= 8 && cb_cnt >= 8;
        for (int rbi = begin; rbi < end; rbi++) {
            const int rb = rb0 + rbi;
            for (int cbi = 0; cbi < cb_cnt; cbi++) {
                const uint8_t* blk = m.block(rb, cb0 + cbi);
                if (prefetch && cbi + 1 < cb_cnt) {
                    const uint8_t* next = m.block(rb, cb0 + cbi + 1);
                    _mm_prefetch(reinterpret_cast<const char*>(next), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(next + 512), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(next + 1024), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(next + 3072), _MM_HINT_T0);
                }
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
                if (use_nt_stream) {
                    for (int r = 0; r < QB_ROWS; r++) {
                        uint16_t* rd = row_base + static_cast<size_t>(r) * row_stride;
                        const __m512i* src_v = reinterpret_cast<const __m512i*>(tile[r]);
                        __m512i* dst_v = reinterpret_cast<__m512i*>(rd);
                        // QB_COLS * sizeof(uint16_t) == 512 bytes == 8 x 64-byte ZMM lines.
                        _mm512_stream_si512(dst_v + 0, _mm512_load_si512(src_v + 0));
                        _mm512_stream_si512(dst_v + 1, _mm512_load_si512(src_v + 1));
                        _mm512_stream_si512(dst_v + 2, _mm512_load_si512(src_v + 2));
                        _mm512_stream_si512(dst_v + 3, _mm512_load_si512(src_v + 3));
                        _mm512_stream_si512(dst_v + 4, _mm512_load_si512(src_v + 4));
                        _mm512_stream_si512(dst_v + 5, _mm512_load_si512(src_v + 5));
                        _mm512_stream_si512(dst_v + 6, _mm512_load_si512(src_v + 6));
                        _mm512_stream_si512(dst_v + 7, _mm512_load_si512(src_v + 7));
                    }
                } else {
                    for (int r = 0; r < QB_ROWS; r++) {
                        std::memcpy(row_base + static_cast<size_t>(r) * row_stride,
                                    tile[r],
                                    static_cast<size_t>(QB_COLS) * sizeof(uint16_t));
                    }
                }
            }
        }
        if (use_nt_stream) {
            _mm_sfence();
        }
    };
#ifdef _OPENMP
    if (!partitioned) {
        #pragma omp parallel num_threads(host_threads())
        {
            const int thread = omp_get_thread_num();
            const int threads = omp_get_num_threads();
            fill_blocks(rb_cnt * thread / threads, rb_cnt * (thread + 1) / threads);
        }
        return;
    }
#endif
    fill_blocks(0, rb_cnt);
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

template <bool IsSigned>
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void matmul_vec_row_block_bf16_impl(const qmat& W, int rb, const uint16_t* x_bf16, const float* x_gsum,
                                           __m512& a0, __m512& a1) {
    alignas(64) static constexpr uint16_t kLutSigned[32] = {
        0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0xC100, 0xC0E0, 0xC0C0, 0xC0A0, 0xC080, 0xC040, 0xC000, 0xBF80,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    alignas(64) static constexpr uint16_t kLutUnsigned[32] = {
        0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0x4100, 0x4110, 0x4120, 0x4130, 0x4140, 0x4150, 0x4160, 0x4170,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const int cbs = W.cols / QB_COLS;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m512i lut = _mm512_load_si512(IsSigned ? kLutSigned : kLutUnsigned);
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
            if constexpr (!IsSigned) {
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
inline void matmul_vec_row_block_bf16(const qmat& W, int rb, const uint16_t* x_bf16, const float* x_gsum,
                                      __m512& a0, __m512& a1) {
    if (W.is_signed) {
        matmul_vec_row_block_bf16_impl<true>(W, rb, x_bf16, x_gsum, a0, a1);
    } else {
        matmul_vec_row_block_bf16_impl<false>(W, rb, x_bf16, x_gsum, a0, a1);
    }
}

template <bool IsSigned>
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void matmul_vec_row_pair_bf16_impl(const qmat& W, int rb0, int rb1, const uint16_t* x_bf16, const float* x_gsum,
                                          __m512& a00, __m512& a01, __m512& a10, __m512& a11) {
    alignas(64) static constexpr uint16_t kLutSigned[32] = {
        0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0xC100, 0xC0E0, 0xC0C0, 0xC0A0, 0xC080, 0xC040, 0xC000, 0xBF80,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    alignas(64) static constexpr uint16_t kLutUnsigned[32] = {
        0x0000, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0,
        0x4100, 0x4110, 0x4120, 0x4130, 0x4140, 0x4150, 0x4160, 0x4170,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const int cbs = W.cols / QB_COLS;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m512i lut = _mm512_load_si512(IsSigned ? kLutSigned : kLutUnsigned);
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

            if constexpr (!IsSigned) {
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

FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void matmul_vec_row_pair_bf16(const qmat& W, int rb0, int rb1, const uint16_t* x_bf16, const float* x_gsum,
                                     __m512& a00, __m512& a01, __m512& a10, __m512& a11) {
    if (W.is_signed) {
        matmul_vec_row_pair_bf16_impl<true>(W, rb0, rb1, x_bf16, x_gsum, a00, a01, a10, a11);
    } else {
        matmul_vec_row_pair_bf16_impl<false>(W, rb0, rb1, x_bf16, x_gsum, a00, a01, a10, a11);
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

inline void dequant_submatrix_bf16(uint16_t* dst, const qmat& m, int n0, int k0, int n_tile, int k_tile,
                                   int dst_stride = -1, bool = false) {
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

#if FLM_Q4NX_HAS_AVX512
inline __m512 bf16_to_f32_512(__m256i b) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
}

/// 16-wide FP32 exp(x) for softmax and activations (clamps overflow and flushes `x <= -87.3365f` to 0).
/// Cody-Waite range reduction + degree-6 polynomial achieves < 1 ULP accuracy across `[-87.3, 88.3]`.
inline __m512 exp_ps_avx512(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-87.33654475f);
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    const __mmask16 keep = _mm512_cmp_ps_mask(x, lo, _CMP_GT_OQ);
    __m512 xc = _mm512_min_ps(_mm512_max_ps(x, lo), hi);

    const __m512 inv_ln2 = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi  = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo  = _mm512_set1_ps(1.428606765330187045e-6f);

    __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(xc, inv_ln2),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, ln2_hi, xc);
    r = _mm512_fnmadd_ps(kf, ln2_lo, r);

    __m512 p = _mm512_set1_ps(0.0013888889f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0083333338f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666679f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.1666666716f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    __m512i ki = _mm512_cvtps_epi32(kf);
    __m512 pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    return _mm512_maskz_mov_ps(keep, _mm512_mul_ps(p, pow2k));
}

/// 16-wide overflow-free FP32 sigmoid(v): uses exp(-|v|) in [0, 1] for both signs.
inline __m512 sigmoid_ps_avx512(__m512 v) {
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __m512 neg_abs = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(v), sign_bit));
    const __m512 e = exp_ps_avx512(neg_abs);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __mmask16 is_neg = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_LT_OQ);
    const __m512 num = _mm512_mask_mov_ps(one, is_neg, e);
    return _mm512_div_ps(num, _mm512_add_ps(one, e));
}

/// 16-wide overflow-free FP32 SiLU(v) = v * sigmoid(v).
inline __m512 silu_ps_avx512(__m512 v) {
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __m512 neg_abs = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(v), sign_bit));
    const __m512 e = exp_ps_avx512(neg_abs);
    const __mmask16 is_neg = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_LT_OQ);
    const __mmask16 keep_neg = _mm512_kand(is_neg, _mm512_cmp_ps_mask(v, _mm512_set1_ps(-88.0f), _CMP_GT_OQ));
    __m512 num = _mm512_mask_mov_ps(v, is_neg, _mm512_setzero_ps());
    num = _mm512_mask_mul_ps(num, keep_neg, v, e);
    return _mm512_div_ps(num, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}

/// 16-wide overflow-free FP32 tanh-GELU: v / (1 + exp(-2 * sqrt(2/pi) * (v + 0.044715 * v^3))).
inline __m512 gelu_tanh_ps_avx512(__m512 v) {
    const __m512 vc = _mm512_max_ps(_mm512_set1_ps(-10.0f), _mm512_min_ps(v, _mm512_set1_ps(10.0f)));
    const __m512 v2 = _mm512_mul_ps(vc, vc);
    const __m512 u = _mm512_mul_ps(
        _mm512_set1_ps(0.7978845608028654f),
        _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), _mm512_mul_ps(v2, vc), vc));
    const __m512 two_u = _mm512_add_ps(u, u);
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
    const __m512 neg_abs = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(two_u), sign_bit));
    const __m512 e = exp_ps_avx512(neg_abs);
    const __mmask16 is_neg = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_LT_OQ);
    const __mmask16 keep_neg = _mm512_kand(is_neg, _mm512_cmp_ps_mask(v, _mm512_set1_ps(-10.0f), _CMP_GT_OQ));
    __m512 num = _mm512_mask_mov_ps(v, is_neg, _mm512_setzero_ps());
    num = _mm512_mask_mul_ps(num, keep_neg, v, e);
    return _mm512_div_ps(num, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}
#endif

inline void swiglu_bf16(uint16_t* out, const uint16_t* gate, const uint16_t* up, size_t count) {
#if FLM_Q4NX_HAS_AVX512
    const int64_t nvec = static_cast<int64_t>(count / 16);
    #pragma omp parallel for if(count >= 16384) num_threads(host_threads()) schedule(static)
    for (int64_t v = 0; v < nvec; ++v) {
        const size_t i = static_cast<size_t>(v) * 16;
        const __m512 gf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate + i)));
        const __m512 uf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(up + i)));
        const __m512 sf = bf16_to_f32_512(f2bf_512(silu_ps_avx512(gf)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), f2bf_512(_mm512_mul_ps(sf, uf)));
    }
    for (size_t i = static_cast<size_t>(nvec) * 16; i < count; ++i) {
        const uint16_t s = f2bf(siluf(bf2f(gate[i])));
        out[i] = f2bf(bf2f(s) * bf2f(up[i]));
    }
#else
    #pragma omp parallel for if(count >= 4096) num_threads(host_threads()) schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); i++) {
        const uint16_t s = f2bf(siluf(bf2f(gate[i])));
        out[i] = f2bf(bf2f(s) * bf2f(up[i]));
    }
#endif
}

inline void silu_inplace_bf16(uint16_t* data, size_t count) {
#if FLM_Q4NX_HAS_AVX512
    const int64_t nvec = static_cast<int64_t>(count / 16);
    #pragma omp parallel for if(count >= 16384) num_threads(host_threads()) schedule(static)
    for (int64_t v = 0; v < nvec; ++v) {
        const size_t i = static_cast<size_t>(v) * 16;
        const __m512 xf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), f2bf_512(silu_ps_avx512(xf)));
    }
    for (size_t i = static_cast<size_t>(nvec) * 16; i < count; ++i) {
        data[i] = f2bf(siluf(bf2f(data[i])));
    }
#else
    #pragma omp parallel for if(count >= 4096) num_threads(host_threads()) schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); i++) {
        data[i] = f2bf(siluf(bf2f(data[i])));
    }
#endif
}

inline void sigmoid_bf16(uint16_t* dst, const uint16_t* src, size_t count) {
    if (!dst || !src || count == 0) return;
#if FLM_Q4NX_HAS_AVX512
    const int64_t nvec = static_cast<int64_t>(count / 16);
    #pragma omp parallel for if(count >= 16384) num_threads(host_threads()) schedule(static)
    for (int64_t v = 0; v < nvec; ++v) {
        const size_t i = static_cast<size_t>(v) * 16;
        const __m512 xf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f2bf_512(sigmoid_ps_avx512(xf)));
    }
    for (size_t i = static_cast<size_t>(nvec) * 16; i < count; ++i) {
        dst[i] = f2bf(sigmoidf(bf2f(src[i])));
    }
#else
    #pragma omp parallel for if(count >= 4096) num_threads(host_threads()) schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); i++) {
        dst[i] = f2bf(sigmoidf(bf2f(src[i])));
    }
#endif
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
        const __m512 uf0 = bf16_to_f32_512(f2bf_512(u0));
        const __m512 gf0 = bf16_to_f32_512(f2bf_512(g0));
        const __m512 sf0 = bf16_to_f32_512(f2bf_512(silu_ps_avx512(gf0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), f2bf_512(_mm512_mul_ps(sf0, uf0)));

        const __m512 uf1 = bf16_to_f32_512(f2bf_512(u1));
        const __m512 gf1 = bf16_to_f32_512(f2bf_512(g1));
        const __m512 sf1 = bf16_to_f32_512(f2bf_512(silu_ps_avx512(gf1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), f2bf_512(_mm512_mul_ps(sf1, uf1)));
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
#if FLM_Q4NX_HAS_AVX512
    const int64_t nvec = static_cast<int64_t>(count / 16);
    #pragma omp parallel for if(count >= 16384) num_threads(host_threads()) schedule(static)
    for (int64_t v = 0; v < nvec; ++v) {
        const size_t i = static_cast<size_t>(v) * 16;
        const __m512 gf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate + i)));
        const __m512 uf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(up + i)));
        const __m512 gv = bf16_to_f32_512(f2bf_512(gelu_tanh_ps_avx512(gf)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), f2bf_512(_mm512_mul_ps(gv, uf)));
    }
    for (size_t i = static_cast<size_t>(nvec) * 16; i < count; ++i) {
        const uint16_t g = f2bf(gelu_tanh_f32(bf2f(gate[i])));
        out[i] = f2bf(bf2f(g) * bf2f(up[i]));
    }
#else
    #pragma omp parallel for if(count >= 4096) num_threads(host_threads()) schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); i++) {
        const uint16_t g = f2bf(gelu_tanh_f32(bf2f(gate[i])));
        out[i] = f2bf(bf2f(g) * bf2f(up[i]));
    }
#endif
}

inline void bias_gelu_tanh_bf16(uint16_t* row, const uint16_t* bias, int cols) {
    if (!row || cols <= 0) return;
    int i = 0;
#if FLM_Q4NX_HAS_AVX512
    for (; i + 16 <= cols; i += 16) {
        __m512 v = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i)));
        if (bias) {
            v = _mm512_add_ps(v, bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + i))));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + i), f2bf_512(gelu_tanh_ps_avx512(v)));
    }
#endif
    for (; i < cols; ++i) {
        float v = bf2f(row[i]) + (bias ? bf2f(bias[i]) : 0.0f);
        row[i] = f2bf(gelu_tanh_f32(v));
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
        const __m512 uf0 = bf16_to_f32_512(f2bf_512(u0));
        const __m512 gf0 = bf16_to_f32_512(f2bf_512(g0));
        const __m512 gv0 = bf16_to_f32_512(f2bf_512(gelu_tanh_ps_avx512(gf0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), f2bf_512(_mm512_mul_ps(gv0, uf0)));

        const __m512 uf1 = bf16_to_f32_512(f2bf_512(u1));
        const __m512 gf1 = bf16_to_f32_512(f2bf_512(g1));
        const __m512 gv1 = bf16_to_f32_512(f2bf_512(gelu_tanh_ps_avx512(gf1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), f2bf_512(_mm512_mul_ps(gv1, uf1)));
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

#if FLM_Q4NX_HAS_RUNTIME_BF16
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline __m512bh loadu_bf16_512(const uint16_t* p) {
    __m512i vi = _mm512_loadu_si512(p);
    __m512bh bh;
    std::memcpy(&bh, &vi, sizeof(bh));
    return bh;
}

FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline float bf16_dot_bf16_f32_avx512bf16(const uint16_t* a, const uint16_t* b, int n) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    int d = 0;
    for (; d + 64 <= n; d += 64) {
        s0 = _mm512_dpbf16_ps(s0, loadu_bf16_512(a + d), loadu_bf16_512(b + d));
        s1 = _mm512_dpbf16_ps(s1, loadu_bf16_512(a + d + 32), loadu_bf16_512(b + d + 32));
    }
    for (; d + 32 <= n; d += 32) {
        s0 = _mm512_dpbf16_ps(s0, loadu_bf16_512(a + d), loadu_bf16_512(b + d));
    }
    for (; d + 16 <= n; d += 16) {
        __m512 fa = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + d))), 16));
        __m512 fb = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d))), 16));
        s0 = _mm512_fmadd_ps(fa, fb, s0);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; d < n; ++d) {
        acc += bf2f(a[d]) * bf2f(b[d]);
    }
    return acc;
}
#endif

/// FP32 dot product directly between two BF16 vectors `a` and `b`.
/// Dispatches to `_mm512_dpbf16_ps` at runtime when AVX-512 BF16 is present.
inline float bf16_dot_bf16_f32(const uint16_t* a, const uint16_t* b, int n) {
    if (!a || !b || n <= 0) return 0.0f;
#if FLM_Q4NX_HAS_RUNTIME_BF16
    if (host_has_avx512_bf16()) {
        return bf16_dot_bf16_f32_avx512bf16(a, b, n);
    }
#endif
    float acc = 0.0f;
    int d = 0;
#if FLM_Q4NX_HAS_AVX512
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    for (; d + 32 <= n; d += 32) {
        __m512 a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + d))), 16));
        __m512 b0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d))), 16));
        __m512 a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + d + 16))), 16));
        __m512 b1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d + 16))), 16));
        s0 = _mm512_fmadd_ps(a0, b0, s0);
        s1 = _mm512_fmadd_ps(a1, b1, s1);
    }
    for (; d + 16 <= n; d += 16) {
        __m512 a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + d))), 16));
        __m512 b0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d))), 16));
        s0 = _mm512_fmadd_ps(a0, b0, s0);
    }
    acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
#endif
    for (; d < n; ++d) {
        acc += bf2f(a[d]) * bf2f(b[d]);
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
    const float ss = bf16_dot_bf16_f32(x, x, n);
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    int i = 0;
#if FLM_Q4NX_HAS_AVX512
    const __m512 inv_v = _mm512_set1_ps(inv_rms);
    for (; i + 32 <= n; i += 32) {
        const __m512 xf0 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
        const __m512 wf0 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i)));
        const __m512 xf1 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 16)));
        const __m512 wf1 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 16)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i),      f2bf_512(_mm512_mul_ps(wf0, _mm512_mul_ps(xf0, inv_v))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 16), f2bf_512(_mm512_mul_ps(wf1, _mm512_mul_ps(xf1, inv_v))));
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 xf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
        const __m512 wf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), f2bf_512(_mm512_mul_ps(wf, _mm512_mul_ps(xf, inv_v))));
    }
#endif
    for (; i < n; i++) {
        y[i] = f2bf(bf2f(w[i]) * (bf2f(x[i]) * inv_rms));
    }
}

inline void residual_add(uint16_t* x, const uint16_t* y, size_t count) {
#if FLM_Q4NX_HAS_AVX512
    const int64_t nblk = static_cast<int64_t>(count / 32);
    #pragma omp parallel for if(count >= 65536) num_threads(host_threads()) schedule(static)
    for (int64_t b = 0; b < nblk; ++b) {
        const size_t i = static_cast<size_t>(b) * 32;
        const __m512 xf0 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
        const __m512 yf0 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i)));
        const __m512 xf1 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 16)));
        const __m512 yf1 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 16)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i),      f2bf_512(_mm512_add_ps(xf0, yf0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 16), f2bf_512(_mm512_add_ps(xf1, yf1)));
    }
    size_t i = static_cast<size_t>(nblk) * 32;
    for (; i + 16 <= count; i += 16) {
        const __m512 xf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
        const __m512 yf = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), f2bf_512(_mm512_add_ps(xf, yf)));
    }
    for (; i < count; i++) {
        x[i] = f2bf(bf2f(x[i]) + bf2f(y[i]));
    }
#else
    for (size_t i = 0; i < count; i++) {
        x[i] = f2bf(bf2f(x[i]) + bf2f(y[i]));
    }
#endif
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

/// Precompute RoPE cos/sin tables `[n, half_dim]` for positions `[pos0, pos0 + n)` once per chunk
/// so transformer layers reuse the same tables instead of recomputing `std::cos`/`std::sin` per layer.
inline void fill_rope_tables(std::vector<float>& cos_tab,
                             std::vector<float>& sin_tab,
                             const float* inv_freq,
                             int half_dim,
                             int pos0,
                             int n,
                             float scale = 1.0f) {
    if (!inv_freq || half_dim <= 0 || n <= 0) return;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(half_dim);
    if (cos_tab.size() < total) cos_tab.resize(total);
    if (sin_tab.size() < total) sin_tab.resize(total);
    float* const cos_ptr = cos_tab.data();
    float* const sin_ptr = sin_tab.data();
    #pragma omp parallel for if(total >= 4096) num_threads(host_threads()) schedule(static)
    for (int t = 0; t < n; ++t) {
        const float pos = static_cast<float>(pos0 + t);
        float* c = cos_ptr + static_cast<size_t>(t) * half_dim;
        float* s = sin_ptr + static_cast<size_t>(t) * half_dim;
        if (scale == 1.0f) {
            for (int j = 0; j < half_dim; ++j) {
                const float ang = inv_freq[j] * pos;
                c[j] = std::cos(ang);
                s[j] = std::sin(ang);
            }
        } else {
            for (int j = 0; j < half_dim; ++j) {
                const float ang = inv_freq[j] * pos;
                c[j] = std::cos(ang) * scale;
                s[j] = std::sin(ang) * scale;
            }
        }
    }
}

#if FLM_Q4NX_HAS_RUNTIME_BF16
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void dense_bf16_matmul_n4_bf16(uint16_t* y, int ldy, const uint16_t* w, int ldw,
                                      const uint16_t* x, int ldx, int M, int K, int n0) {
    const uint16_t* w0 = w + static_cast<size_t>(n0 + 0) * ldw;
    const uint16_t* w1 = w + static_cast<size_t>(n0 + 1) * ldw;
    const uint16_t* w2 = w + static_cast<size_t>(n0 + 2) * ldw;
    const uint16_t* w3 = w + static_cast<size_t>(n0 + 3) * ldw;

    int m = 0;
    for (; m + 2 <= M; m += 2) {
        const uint16_t* x0 = x + static_cast<size_t>(m + 0) * ldx;
        const uint16_t* x1 = x + static_cast<size_t>(m + 1) * ldx;
        __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
        __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();

        int k = 0;
        for (; k + 32 <= K; k += 32) {
            const __m512bh b0 = loadu_bf16_512(w0 + k);
            const __m512bh b1 = loadu_bf16_512(w1 + k);
            const __m512bh b2 = loadu_bf16_512(w2 + k);
            const __m512bh b3 = loadu_bf16_512(w3 + k);

            const __m512bh a0 = loadu_bf16_512(x0 + k);
            const __m512bh a1 = loadu_bf16_512(x1 + k);
            c00 = _mm512_dpbf16_ps(c00, a0, b0);
            c01 = _mm512_dpbf16_ps(c01, a0, b1);
            c02 = _mm512_dpbf16_ps(c02, a0, b2);
            c03 = _mm512_dpbf16_ps(c03, a0, b3);
            c10 = _mm512_dpbf16_ps(c10, a1, b0);
            c11 = _mm512_dpbf16_ps(c11, a1, b1);
            c12 = _mm512_dpbf16_ps(c12, a1, b2);
            c13 = _mm512_dpbf16_ps(c13, a1, b3);
        }
        for (; k + 16 <= K; k += 16) {
            const __m512 b0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k))), 16));
            const __m512 b1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k))), 16));
            const __m512 b2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k))), 16));
            const __m512 b3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k))), 16));
            const __m512 a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k))), 16));
            const __m512 a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + k))), 16));
            c00 = _mm512_fmadd_ps(a0, b0, c00); c01 = _mm512_fmadd_ps(a0, b1, c01); c02 = _mm512_fmadd_ps(a0, b2, c02); c03 = _mm512_fmadd_ps(a0, b3, c03);
            c10 = _mm512_fmadd_ps(a1, b0, c10); c11 = _mm512_fmadd_ps(a1, b1, c11); c12 = _mm512_fmadd_ps(a1, b2, c12); c13 = _mm512_fmadd_ps(a1, b3, c13);
        }
        float s00 = _mm512_reduce_add_ps(c00), s01 = _mm512_reduce_add_ps(c01), s02 = _mm512_reduce_add_ps(c02), s03 = _mm512_reduce_add_ps(c03);
        float s10 = _mm512_reduce_add_ps(c10), s11 = _mm512_reduce_add_ps(c11), s12 = _mm512_reduce_add_ps(c12), s13 = _mm512_reduce_add_ps(c13);
        for (; k < K; ++k) {
            const float wb0 = bf2f(w0[k]), wb1 = bf2f(w1[k]), wb2 = bf2f(w2[k]), wb3 = bf2f(w3[k]);
            const float xa0 = bf2f(x0[k]), xa1 = bf2f(x1[k]);
            s00 += xa0 * wb0; s01 += xa0 * wb1; s02 += xa0 * wb2; s03 += xa0 * wb3;
            s10 += xa1 * wb0; s11 += xa1 * wb1; s12 += xa1 * wb2; s13 += xa1 * wb3;
        }
        uint16_t* yr0 = y + static_cast<size_t>(m + 0) * ldy + n0;
        uint16_t* yr1 = y + static_cast<size_t>(m + 1) * ldy + n0;
        yr0[0] = f2bf(s00); yr0[1] = f2bf(s01); yr0[2] = f2bf(s02); yr0[3] = f2bf(s03);
        yr1[0] = f2bf(s10); yr1[1] = f2bf(s11); yr1[2] = f2bf(s12); yr1[3] = f2bf(s13);
    }
    for (; m < M; ++m) {
        const uint16_t* xm = x + static_cast<size_t>(m) * ldx;
        __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            const __m512bh a = loadu_bf16_512(xm + k);
            c0 = _mm512_dpbf16_ps(c0, a, loadu_bf16_512(w0 + k));
            c1 = _mm512_dpbf16_ps(c1, a, loadu_bf16_512(w1 + k));
            c2 = _mm512_dpbf16_ps(c2, a, loadu_bf16_512(w2 + k));
            c3 = _mm512_dpbf16_ps(c3, a, loadu_bf16_512(w3 + k));
        }
        for (; k + 16 <= K; k += 16) {
            const __m512 a = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xm + k))), 16));
            c0 = _mm512_fmadd_ps(a, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k))), 16)), c0);
            c1 = _mm512_fmadd_ps(a, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k))), 16)), c1);
            c2 = _mm512_fmadd_ps(a, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k))), 16)), c2);
            c3 = _mm512_fmadd_ps(a, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k))), 16)), c3);
        }
        float s0 = _mm512_reduce_add_ps(c0), s1 = _mm512_reduce_add_ps(c1);
        float s2 = _mm512_reduce_add_ps(c2), s3 = _mm512_reduce_add_ps(c3);
        for (; k < K; ++k) {
            const float xa = bf2f(xm[k]);
            s0 += xa * bf2f(w0[k]); s1 += xa * bf2f(w1[k]); s2 += xa * bf2f(w2[k]); s3 += xa * bf2f(w3[k]);
        }
        uint16_t* yr = y + static_cast<size_t>(m) * ldy + n0;
        yr[0] = f2bf(s0); yr[1] = f2bf(s1); yr[2] = f2bf(s2); yr[3] = f2bf(s3);
    }
}

FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void dense_bf16_matmul_n1_bf16(uint16_t* y, int ldy, const uint16_t* w, int ldw,
                                      const uint16_t* x, int ldx, int M, int K, int n0) {
    const uint16_t* wr = w + static_cast<size_t>(n0) * ldw;
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const uint16_t* x0 = x + static_cast<size_t>(m + 0) * ldx;
        const uint16_t* x1 = x + static_cast<size_t>(m + 1) * ldx;
        const uint16_t* x2 = x + static_cast<size_t>(m + 2) * ldx;
        const uint16_t* x3 = x + static_cast<size_t>(m + 3) * ldx;
        __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            const __m512bh b = loadu_bf16_512(wr + k);
            c0 = _mm512_dpbf16_ps(c0, loadu_bf16_512(x0 + k), b);
            c1 = _mm512_dpbf16_ps(c1, loadu_bf16_512(x1 + k), b);
            c2 = _mm512_dpbf16_ps(c2, loadu_bf16_512(x2 + k), b);
            c3 = _mm512_dpbf16_ps(c3, loadu_bf16_512(x3 + k), b);
        }
        for (; k + 16 <= K; k += 16) {
            const __m512 b = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k))), 16));
            c0 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + k))), 16)), b, c0);
            c1 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + k))), 16)), b, c1);
            c2 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + k))), 16)), b, c2);
            c3 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + k))), 16)), b, c3);
        }
        float s0 = _mm512_reduce_add_ps(c0), s1 = _mm512_reduce_add_ps(c1);
        float s2 = _mm512_reduce_add_ps(c2), s3 = _mm512_reduce_add_ps(c3);
        for (; k < K; ++k) {
            const float wb = bf2f(wr[k]);
            s0 += bf2f(x0[k]) * wb; s1 += bf2f(x1[k]) * wb; s2 += bf2f(x2[k]) * wb; s3 += bf2f(x3[k]) * wb;
        }
        y[static_cast<size_t>(m + 0) * ldy + n0] = f2bf(s0);
        y[static_cast<size_t>(m + 1) * ldy + n0] = f2bf(s1);
        y[static_cast<size_t>(m + 2) * ldy + n0] = f2bf(s2);
        y[static_cast<size_t>(m + 3) * ldy + n0] = f2bf(s3);
    }
    for (; m < M; ++m) {
        y[static_cast<size_t>(m) * ldy + n0] = f2bf(bf16_dot_bf16_f32_avx512bf16(x + static_cast<size_t>(m) * ldx, wr, K));
    }
}
#endif

/// Dense BF16 GEMM on host CPU: Y[M, N] = bf16(X[M, K] @ W[N, K]^T).
/// Used as the short-sequence fallback and FP32 verification oracle for dense BF16 encoders.
FLM_Q4NX_HIDDEN inline void dense_bf16_matmul(uint16_t* y, int ldy, const uint16_t* w, int ldw,
                                              const uint16_t* x, int ldx, int M, int K, int N) {
    if (!y || !w || !x || M <= 0 || K <= 0 || N <= 0 || ldy < N || ldw < K || ldx < K) return;
#if FLM_Q4NX_HAS_RUNTIME_BF16
    if (host_has_avx512_bf16()) {
        const int n4 = N / 4;
        #pragma omp parallel for if(static_cast<size_t>(M) * static_cast<size_t>(N) >= 128) num_threads(host_threads()) schedule(static)
        for (int nb = 0; nb < n4; ++nb) {
            dense_bf16_matmul_n4_bf16(y, ldy, w, ldw, x, ldx, M, K, nb * 4);
        }
        for (int n = n4 * 4; n < N; ++n) {
            dense_bf16_matmul_n1_bf16(y, ldy, w, ldw, x, ldx, M, K, n);
        }
        return;
    }
#endif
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

#if FLM_Q4NX_HAS_RUNTIME_BF16
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_scores_strided_run_bf16(float* dst,
                                        const uint16_t* qh,
                                        const uint16_t* k_base,
                                        size_t k_stride,
                                        int count,
                                        uint32_t DH,
                                        float scale,
                                        float& mx,
                                        bool init_mx) {
    if (count <= 0) return;
    float local_mx = init_mx ? -3.4e38f : mx;
    int i = 0;
    if (DH == 64) {
        const __m512bh q0 = loadu_bf16_512(qh);
        const __m512bh q1 = loadu_bf16_512(qh + 32);
        for (; i + 4 <= count; i += 4) {
            const uint16_t* k0 = k_base + static_cast<size_t>(i + 0) * k_stride;
            const uint16_t* k1 = k_base + static_cast<size_t>(i + 1) * k_stride;
            const uint16_t* k2 = k_base + static_cast<size_t>(i + 2) * k_stride;
            const uint16_t* k3 = k_base + static_cast<size_t>(i + 3) * k_stride;
            __m512 a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k0));
            __m512 a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k1));
            __m512 a2 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k2));
            __m512 a3 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k3));
            a0 = _mm512_dpbf16_ps(a0, q1, loadu_bf16_512(k0 + 32));
            a1 = _mm512_dpbf16_ps(a1, q1, loadu_bf16_512(k1 + 32));
            a2 = _mm512_dpbf16_ps(a2, q1, loadu_bf16_512(k2 + 32));
            a3 = _mm512_dpbf16_ps(a3, q1, loadu_bf16_512(k3 + 32));
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            const float s2 = _mm512_reduce_add_ps(a2) * scale;
            const float s3 = _mm512_reduce_add_ps(a3) * scale;
            dst[i + 0] = s0; dst[i + 1] = s1; dst[i + 2] = s2; dst[i + 3] = s3;
            const float m01 = s0 > s1 ? s0 : s1;
            const float m23 = s2 > s3 ? s2 : s3;
            const float m4 = m01 > m23 ? m01 : m23;
            if ((init_mx && i == 0) || m4 > local_mx) local_mx = m4;
        }
        for (; i < count; ++i) {
            const uint16_t* ki = k_base + static_cast<size_t>(i) * k_stride;
            __m512 a = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(ki));
            a = _mm512_dpbf16_ps(a, q1, loadu_bf16_512(ki + 32));
            const float sc = _mm512_reduce_add_ps(a) * scale;
            dst[i] = sc;
            if ((init_mx && i == 0) || sc > local_mx) local_mx = sc;
        }
    } else if (DH == 128) {
        const __m512bh q0 = loadu_bf16_512(qh);
        const __m512bh q1 = loadu_bf16_512(qh + 32);
        const __m512bh q2 = loadu_bf16_512(qh + 64);
        const __m512bh q3 = loadu_bf16_512(qh + 96);
        for (; i + 4 <= count; i += 4) {
            const uint16_t* k0 = k_base + static_cast<size_t>(i + 0) * k_stride;
            const uint16_t* k1 = k_base + static_cast<size_t>(i + 1) * k_stride;
            const uint16_t* k2 = k_base + static_cast<size_t>(i + 2) * k_stride;
            const uint16_t* k3 = k_base + static_cast<size_t>(i + 3) * k_stride;
            __m512 a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k0));
            __m512 a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k1));
            __m512 a2 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k2));
            __m512 a3 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k3));
            a0 = _mm512_dpbf16_ps(a0, q1, loadu_bf16_512(k0 + 32));
            a1 = _mm512_dpbf16_ps(a1, q1, loadu_bf16_512(k1 + 32));
            a2 = _mm512_dpbf16_ps(a2, q1, loadu_bf16_512(k2 + 32));
            a3 = _mm512_dpbf16_ps(a3, q1, loadu_bf16_512(k3 + 32));
            a0 = _mm512_dpbf16_ps(a0, q2, loadu_bf16_512(k0 + 64));
            a1 = _mm512_dpbf16_ps(a1, q2, loadu_bf16_512(k1 + 64));
            a2 = _mm512_dpbf16_ps(a2, q2, loadu_bf16_512(k2 + 64));
            a3 = _mm512_dpbf16_ps(a3, q2, loadu_bf16_512(k3 + 64));
            a0 = _mm512_dpbf16_ps(a0, q3, loadu_bf16_512(k0 + 96));
            a1 = _mm512_dpbf16_ps(a1, q3, loadu_bf16_512(k1 + 96));
            a2 = _mm512_dpbf16_ps(a2, q3, loadu_bf16_512(k2 + 96));
            a3 = _mm512_dpbf16_ps(a3, q3, loadu_bf16_512(k3 + 96));
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            const float s2 = _mm512_reduce_add_ps(a2) * scale;
            const float s3 = _mm512_reduce_add_ps(a3) * scale;
            dst[i + 0] = s0; dst[i + 1] = s1; dst[i + 2] = s2; dst[i + 3] = s3;
            const float m01 = s0 > s1 ? s0 : s1;
            const float m23 = s2 > s3 ? s2 : s3;
            const float m4 = m01 > m23 ? m01 : m23;
            if ((init_mx && i == 0) || m4 > local_mx) local_mx = m4;
        }
        for (; i < count; ++i) {
            const uint16_t* ki = k_base + static_cast<size_t>(i) * k_stride;
            __m512 a = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(ki));
            a = _mm512_dpbf16_ps(a, q1, loadu_bf16_512(ki + 32));
            a = _mm512_dpbf16_ps(a, q2, loadu_bf16_512(ki + 64));
            a = _mm512_dpbf16_ps(a, q3, loadu_bf16_512(ki + 96));
            const float sc = _mm512_reduce_add_ps(a) * scale;
            dst[i] = sc;
            if ((init_mx && i == 0) || sc > local_mx) local_mx = sc;
        }
    } else if (DH == 256) {
        const __m512bh q0 = loadu_bf16_512(qh);
        const __m512bh q1 = loadu_bf16_512(qh + 32);
        const __m512bh q2 = loadu_bf16_512(qh + 64);
        const __m512bh q3 = loadu_bf16_512(qh + 96);
        const __m512bh q4 = loadu_bf16_512(qh + 128);
        const __m512bh q5 = loadu_bf16_512(qh + 160);
        const __m512bh q6 = loadu_bf16_512(qh + 192);
        const __m512bh q7 = loadu_bf16_512(qh + 224);
        for (; i + 2 <= count; i += 2) {
            const uint16_t* k0 = k_base + static_cast<size_t>(i + 0) * k_stride;
            const uint16_t* k1 = k_base + static_cast<size_t>(i + 1) * k_stride;
            __m512 a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k0));
            __m512 a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(k1));
            a0 = _mm512_dpbf16_ps(a0, q1, loadu_bf16_512(k0 + 32));
            a1 = _mm512_dpbf16_ps(a1, q1, loadu_bf16_512(k1 + 32));
            a0 = _mm512_dpbf16_ps(a0, q2, loadu_bf16_512(k0 + 64));
            a1 = _mm512_dpbf16_ps(a1, q2, loadu_bf16_512(k1 + 64));
            a0 = _mm512_dpbf16_ps(a0, q3, loadu_bf16_512(k0 + 96));
            a1 = _mm512_dpbf16_ps(a1, q3, loadu_bf16_512(k1 + 96));
            a0 = _mm512_dpbf16_ps(a0, q4, loadu_bf16_512(k0 + 128));
            a1 = _mm512_dpbf16_ps(a1, q4, loadu_bf16_512(k1 + 128));
            a0 = _mm512_dpbf16_ps(a0, q5, loadu_bf16_512(k0 + 160));
            a1 = _mm512_dpbf16_ps(a1, q5, loadu_bf16_512(k1 + 160));
            a0 = _mm512_dpbf16_ps(a0, q6, loadu_bf16_512(k0 + 192));
            a1 = _mm512_dpbf16_ps(a1, q6, loadu_bf16_512(k1 + 192));
            a0 = _mm512_dpbf16_ps(a0, q7, loadu_bf16_512(k0 + 224));
            a1 = _mm512_dpbf16_ps(a1, q7, loadu_bf16_512(k1 + 224));
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            dst[i + 0] = s0; dst[i + 1] = s1;
            const float m2 = s0 > s1 ? s0 : s1;
            if ((init_mx && i == 0) || m2 > local_mx) local_mx = m2;
        }
        for (; i < count; ++i) {
            const uint16_t* ki = k_base + static_cast<size_t>(i) * k_stride;
            __m512 a = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0, loadu_bf16_512(ki));
            a = _mm512_dpbf16_ps(a, q1, loadu_bf16_512(ki + 32));
            a = _mm512_dpbf16_ps(a, q2, loadu_bf16_512(ki + 64));
            a = _mm512_dpbf16_ps(a, q3, loadu_bf16_512(ki + 96));
            a = _mm512_dpbf16_ps(a, q4, loadu_bf16_512(ki + 128));
            a = _mm512_dpbf16_ps(a, q5, loadu_bf16_512(ki + 160));
            a = _mm512_dpbf16_ps(a, q6, loadu_bf16_512(ki + 192));
            a = _mm512_dpbf16_ps(a, q7, loadu_bf16_512(ki + 224));
            const float sc = _mm512_reduce_add_ps(a) * scale;
            dst[i] = sc;
            if ((init_mx && i == 0) || sc > local_mx) local_mx = sc;
        }
    } else {
        for (; i < count; ++i) {
            const uint16_t* ki = k_base + static_cast<size_t>(i) * k_stride;
            const float sc = bf16_dot_bf16_f32_avx512bf16(qh, ki, static_cast<int>(DH)) * scale;
            dst[i] = sc;
            if ((init_mx && i == 0) || sc > local_mx) local_mx = sc;
        }
    }
    mx = local_mx;
}
#endif

/// Compute attention logits `dst[i] = dot(qh, k_base + i * k_stride) * scale` for `i in [0, count)`.
FLM_Q4NX_HIDDEN inline void gqa_scores_strided_run(float* dst,
                                                   const uint16_t* qh,
                                                   const uint16_t* k_base,
                                                   size_t k_stride,
                                                   int count,
                                                   uint32_t DH,
                                                   float scale,
                                                   float& mx,
                                                   bool init_mx) {
    if (count <= 0) return;
#if FLM_Q4NX_HAS_RUNTIME_BF16
    if (host_has_avx512_bf16()) {
        gqa_scores_strided_run_bf16(dst, qh, k_base, k_stride, count, DH, scale, mx, init_mx);
        return;
    }
#endif
    float local_mx = init_mx ? -3.4e38f : mx;
    for (int i = 0; i < count; ++i) {
        const uint16_t* ki = k_base + static_cast<size_t>(i) * k_stride;
        const float sc = bf16_dot_bf16_f32(qh, ki, static_cast<int>(DH)) * scale;
        dst[i] = sc;
        if ((init_mx && i == 0) || sc > local_mx) local_mx = sc;
    }
    mx = local_mx;
}

/// In-place softmax over `scores[0..count-1]` using max `mx`, quantizing probabilities to BF16-in-FP32.
FLM_Q4NX_HIDDEN inline void gqa_softmax_inplace(float* scores, int count, float mx) {
    if (count <= 0) return;
    float sum = 0.0f;
    int i = 0;
#if FLM_Q4NX_HAS_AVX512
    const __m512 mx_v = _mm512_set1_ps(mx);
    __m512 sum_v = _mm512_setzero_ps();
    for (; i + 16 <= count; i += 16) {
        __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + i), mx_v));
        _mm512_storeu_ps(scores + i, e);
        sum_v = _mm512_add_ps(sum_v, e);
    }
    sum = _mm512_reduce_add_ps(sum_v);
#endif
    for (; i < count; ++i) {
        const float e = std::exp(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    const float inv_sum = 1.0f / sum;
    i = 0;
#if FLM_Q4NX_HAS_AVX512
    const __m512 inv_v = _mm512_set1_ps(inv_sum);
    for (; i + 16 <= count; i += 16) {
        __m512 p = _mm512_mul_ps(_mm512_loadu_ps(scores + i), inv_v);
        __m256i p_bf = f2bf_512(p);
        __m512 p_q = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(p_bf), 16));
        _mm512_storeu_ps(scores + i, p_q);
    }
#endif
    for (; i < count; ++i) {
        scores[i] = bf2f(f2bf(scores[i] * inv_sum));
    }
}

/// Accumulate `acc[0..DH-1] += probs[i] * bf2f(v_base[i * v_stride + d])` for `i in [0, count)`.
/// Keeps `acc` register-resident on AVX-512 for common head dims (`64`, `128`, `256`) and skips zero probs.
FLM_Q4NX_HIDDEN inline void gqa_v_accum_strided_run(float* acc,
                                                    const float* probs,
                                                    const uint16_t* v_base,
                                                    size_t v_stride,
                                                    int count,
                                                    uint32_t DH) {
    if (count <= 0) return;
#if FLM_Q4NX_HAS_AVX512
    if (DH == 64) {
        __m512 a0 = _mm512_loadu_ps(acc + 0);
        __m512 a1 = _mm512_loadu_ps(acc + 16);
        __m512 a2 = _mm512_loadu_ps(acc + 32);
        __m512 a3 = _mm512_loadu_ps(acc + 48);
        for (int i = 0; i < count; ++i) {
            const float p = probs[i];
            if (p == 0.0f) continue;
            const __m512 pv = _mm512_set1_ps(p);
            const uint16_t* vi = v_base + static_cast<size_t>(i) * v_stride;
            a0 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 0))), 16)), a0);
            a1 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 16))), 16)), a1);
            a2 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 32))), 16)), a2);
            a3 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 48))), 16)), a3);
        }
        _mm512_storeu_ps(acc + 0, a0);
        _mm512_storeu_ps(acc + 16, a1);
        _mm512_storeu_ps(acc + 32, a2);
        _mm512_storeu_ps(acc + 48, a3);
        return;
    }
    if (DH == 128) {
        __m512 a0 = _mm512_loadu_ps(acc + 0),   a1 = _mm512_loadu_ps(acc + 16);
        __m512 a2 = _mm512_loadu_ps(acc + 32),  a3 = _mm512_loadu_ps(acc + 48);
        __m512 a4 = _mm512_loadu_ps(acc + 64),  a5 = _mm512_loadu_ps(acc + 80);
        __m512 a6 = _mm512_loadu_ps(acc + 96),  a7 = _mm512_loadu_ps(acc + 112);
        for (int i = 0; i < count; ++i) {
            const float p = probs[i];
            if (p == 0.0f) continue;
            const __m512 pv = _mm512_set1_ps(p);
            const uint16_t* vi = v_base + static_cast<size_t>(i) * v_stride;
            a0 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 0))), 16)), a0);
            a1 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 16))), 16)), a1);
            a2 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 32))), 16)), a2);
            a3 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 48))), 16)), a3);
            a4 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 64))), 16)), a4);
            a5 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 80))), 16)), a5);
            a6 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 96))), 16)), a6);
            a7 = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 112))), 16)), a7);
        }
        _mm512_storeu_ps(acc + 0, a0);   _mm512_storeu_ps(acc + 16, a1);
        _mm512_storeu_ps(acc + 32, a2);  _mm512_storeu_ps(acc + 48, a3);
        _mm512_storeu_ps(acc + 64, a4);  _mm512_storeu_ps(acc + 80, a5);
        _mm512_storeu_ps(acc + 96, a6);  _mm512_storeu_ps(acc + 112, a7);
        return;
    }
    if (DH == 256) {
        __m512 a[16];
        for (int b = 0; b < 16; ++b) a[b] = _mm512_loadu_ps(acc + b * 16);
        for (int i = 0; i < count; ++i) {
            const float p = probs[i];
            if (p == 0.0f) continue;
            const __m512 pv = _mm512_set1_ps(p);
            const uint16_t* vi = v_base + static_cast<size_t>(i) * v_stride;
            for (int b = 0; b < 16; ++b) {
                a[b] = _mm512_fmadd_ps(pv, _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + b * 16))), 16)), a[b]);
            }
        }
        for (int b = 0; b < 16; ++b) _mm512_storeu_ps(acc + b * 16, a[b]);
        return;
    }
#endif
    for (int i = 0; i < count; ++i) {
        const float p = probs[i];
        if (p == 0.0f) continue;
        bf16_axpy_f32(acc, p, v_base + static_cast<size_t>(i) * v_stride, static_cast<int>(DH));
    }
}

/// Store FP32 `acc[0..DH-1]` to BF16 `oh[0..DH-1]`.
inline void gqa_store_bf16(uint16_t* oh, const float* acc, uint32_t DH) {
    uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
    for (; d + 16 <= DH; d += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh + d), f2bf_512(_mm512_loadu_ps(acc + d)));
    }
#endif
    for (; d < DH; ++d) oh[d] = f2bf(acc[d]);
}

#if FLM_Q4NX_HAS_RUNTIME_BF16
/// Pack `count` strided BF16 V rows `[count, DH]` (DH multiple of 16) into contiguous paired
/// `[ (count+1)/2, DH/16, 32 ]` BF16 layout for `_mm512_dpbf16_ps` P*V accumulation.
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_pack_v_pair_bf16(uint16_t* dst_pair,
                                 const uint16_t* v_base,
                                 size_t v_stride,
                                 int count,
                                 uint32_t DH) {
    alignas(64) static constexpr uint16_t kInterleave[32] = {
        0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39,
        8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47
    };
    const __m512i idx = _mm512_load_si512(kInterleave);
    const int n_pairs = count / 2;
    const uint32_t chunks = DH / 16;
    for (int p = 0; p < n_pairs; ++p) {
        const uint16_t* r0 = v_base + static_cast<size_t>(2 * p) * v_stride;
        const uint16_t* r1 = r0 + v_stride;
        uint16_t* dp = dst_pair + static_cast<size_t>(p) * (2u * DH);
        for (uint32_t b = 0; b < chunks; ++b) {
            const __m512i v0 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + b * 16)));
            const __m512i v1 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + b * 16)));
            _mm512_storeu_si512(dp + b * 32, _mm512_permutex2var_epi16(v0, idx, v1));
        }
    }
    if (count & 1) {
        const uint16_t* r0 = v_base + static_cast<size_t>(count - 1) * v_stride;
        uint16_t* dp = dst_pair + static_cast<size_t>(n_pairs) * (2u * DH);
        const __m512i zero = _mm512_setzero_si512();
        for (uint32_t b = 0; b < chunks; ++b) {
            const __m512i v0 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + b * 16)));
            _mm512_storeu_si512(dp + b * 32, _mm512_permutex2var_epi16(v0, idx, zero));
        }
    }
}

/// Softmax `scores[0..count-1]` -> BF16 probabilities `p_bf[0..count-1]` (zero-pads `p_bf[count]` if count is odd).
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_softmax_to_bf16(uint16_t* p_bf, float* scores, int count, float mx) {
    if (count <= 0) return;
    const __m512 mx_v = _mm512_set1_ps(mx);
    __m512 sum_v = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + i), mx_v));
        _mm512_storeu_ps(scores + i, e);
        sum_v = _mm512_add_ps(sum_v, e);
    }
    float sum = _mm512_reduce_add_ps(sum_v);
    for (; i < count; ++i) {
        const float e = std::exp(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    const float inv_sum = 1.0f / sum;
    const __m512 inv_v = _mm512_set1_ps(inv_sum);
    i = 0;
    for (; i + 32 <= count; i += 32) {
        const __m512 p0 = _mm512_mul_ps(_mm512_loadu_ps(scores + i), inv_v);
        const __m512 p1 = _mm512_mul_ps(_mm512_loadu_ps(scores + i + 16), inv_v);
        const __m512bh pb = _mm512_cvtne2ps_pbh(p1, p0);
        __m512i pi;
        std::memcpy(&pi, &pb, sizeof(pi));
        _mm512_storeu_si512(p_bf + i, pi);
    }
    for (; i + 16 <= count; i += 16) {
        const __m512 p0 = _mm512_mul_ps(_mm512_loadu_ps(scores + i), inv_v);
        const __m256bh pb = _mm512_cvtneps_pbh(p0);
        __m256i pi;
        std::memcpy(&pi, &pb, sizeof(pi));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p_bf + i), pi);
    }
    for (; i < count; ++i) {
        p_bf[i] = f2bf(scores[i] * inv_sum);
    }
    if (count & 1) {
        p_bf[count] = 0;
    }
}

/// Accumulate `acc[0..DH-1] += sum_{p=0..n_pairs-1} (p_bf[2p]*v[2p] + p_bf[2p+1]*v[2p+1])`
/// using `_mm512_dpbf16_ps` over contiguous paired `v_pair`.
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_v_accum_pairs_bf16(float* acc,
                                   const uint16_t* p_bf,
                                   const uint16_t* v_pair,
                                   int n_pairs,
                                   uint32_t DH) {
    if (n_pairs <= 0) return;
    if (DH == 64) {
        __m512 a0 = _mm512_loadu_ps(acc + 0),  a1 = _mm512_loadu_ps(acc + 16);
        __m512 a2 = _mm512_loadu_ps(acc + 32), a3 = _mm512_loadu_ps(acc + 48);
        for (int p = 0; p < n_pairs; ++p) {
            uint32_t pair_bits;
            std::memcpy(&pair_bits, p_bf + 2 * p, sizeof(pair_bits));
            if (pair_bits == 0u) continue;
            const __m512i pi = _mm512_set1_epi32(static_cast<int>(pair_bits));
            __m512bh pb;
            std::memcpy(&pb, &pi, sizeof(pb));
            const uint16_t* vp = v_pair + static_cast<size_t>(p) * 128u;
            a0 = _mm512_dpbf16_ps(a0, pb, loadu_bf16_512(vp + 0));
            a1 = _mm512_dpbf16_ps(a1, pb, loadu_bf16_512(vp + 32));
            a2 = _mm512_dpbf16_ps(a2, pb, loadu_bf16_512(vp + 64));
            a3 = _mm512_dpbf16_ps(a3, pb, loadu_bf16_512(vp + 96));
        }
        _mm512_storeu_ps(acc + 0, a0);  _mm512_storeu_ps(acc + 16, a1);
        _mm512_storeu_ps(acc + 32, a2); _mm512_storeu_ps(acc + 48, a3);
    } else if (DH == 128) {
        __m512 a0 = _mm512_loadu_ps(acc + 0),   a1 = _mm512_loadu_ps(acc + 16);
        __m512 a2 = _mm512_loadu_ps(acc + 32),  a3 = _mm512_loadu_ps(acc + 48);
        __m512 a4 = _mm512_loadu_ps(acc + 64),  a5 = _mm512_loadu_ps(acc + 80);
        __m512 a6 = _mm512_loadu_ps(acc + 96),  a7 = _mm512_loadu_ps(acc + 112);
        for (int p = 0; p < n_pairs; ++p) {
            uint32_t pair_bits;
            std::memcpy(&pair_bits, p_bf + 2 * p, sizeof(pair_bits));
            if (pair_bits == 0u) continue;
            const __m512i pi = _mm512_set1_epi32(static_cast<int>(pair_bits));
            __m512bh pb;
            std::memcpy(&pb, &pi, sizeof(pb));
            const uint16_t* vp = v_pair + static_cast<size_t>(p) * 256u;
            a0 = _mm512_dpbf16_ps(a0, pb, loadu_bf16_512(vp + 0));
            a1 = _mm512_dpbf16_ps(a1, pb, loadu_bf16_512(vp + 32));
            a2 = _mm512_dpbf16_ps(a2, pb, loadu_bf16_512(vp + 64));
            a3 = _mm512_dpbf16_ps(a3, pb, loadu_bf16_512(vp + 96));
            a4 = _mm512_dpbf16_ps(a4, pb, loadu_bf16_512(vp + 128));
            a5 = _mm512_dpbf16_ps(a5, pb, loadu_bf16_512(vp + 160));
            a6 = _mm512_dpbf16_ps(a6, pb, loadu_bf16_512(vp + 192));
            a7 = _mm512_dpbf16_ps(a7, pb, loadu_bf16_512(vp + 224));
        }
        _mm512_storeu_ps(acc + 0, a0);   _mm512_storeu_ps(acc + 16, a1);
        _mm512_storeu_ps(acc + 32, a2);  _mm512_storeu_ps(acc + 48, a3);
        _mm512_storeu_ps(acc + 64, a4);  _mm512_storeu_ps(acc + 80, a5);
        _mm512_storeu_ps(acc + 96, a6);  _mm512_storeu_ps(acc + 112, a7);
    } else if (DH == 256) {
        __m512 a[16];
        for (int b = 0; b < 16; ++b) a[b] = _mm512_loadu_ps(acc + b * 16);
        for (int p = 0; p < n_pairs; ++p) {
            uint32_t pair_bits;
            std::memcpy(&pair_bits, p_bf + 2 * p, sizeof(pair_bits));
            if (pair_bits == 0u) continue;
            const __m512i pi = _mm512_set1_epi32(static_cast<int>(pair_bits));
            __m512bh pb;
            std::memcpy(&pb, &pi, sizeof(pb));
            const uint16_t* vp = v_pair + static_cast<size_t>(p) * 512u;
            for (int b = 0; b < 16; ++b) {
                a[b] = _mm512_dpbf16_ps(a[b], pb, loadu_bf16_512(vp + b * 32));
            }
        }
        for (int b = 0; b < 16; ++b) _mm512_storeu_ps(acc + b * 16, a[b]);
    } else if (DH == 512) {
        constexpr int kStrip = 64;
        for (int p0 = 0; p0 < n_pairs; p0 += kStrip) {
            const int p1 = std::min(n_pairs, p0 + kStrip);
            for (int half = 0; half < 2; ++half) {
                const int d_off = half * 256;
                const int vp_off = half * 512;
                __m512 a[16];
                for (int b = 0; b < 16; ++b) a[b] = _mm512_loadu_ps(acc + d_off + b * 16);
                for (int p = p0; p < p1; ++p) {
                    uint32_t pair_bits;
                    std::memcpy(&pair_bits, p_bf + 2 * p, sizeof(pair_bits));
                    if (pair_bits == 0u) continue;
                    const __m512i pi = _mm512_set1_epi32(static_cast<int>(pair_bits));
                    __m512bh pb;
                    std::memcpy(&pb, &pi, sizeof(pb));
                    const uint16_t* vp = v_pair + static_cast<size_t>(p) * 1024u + vp_off;
                    for (int b = 0; b < 16; ++b) {
                        a[b] = _mm512_dpbf16_ps(a[b], pb, loadu_bf16_512(vp + b * 32));
                    }
                }
                for (int b = 0; b < 16; ++b) _mm512_storeu_ps(acc + d_off + b * 16, a[b]);
            }
        }
    }
}

/// Accumulate `acc` over `[lo, hi]` using packed `v_pair` (indexed from 0) without ever reading keys outside `[lo, hi]`.
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_v_accum_window_pair_bf16(float* acc,
                                         const uint16_t* p_bf,
                                         const uint16_t* v_pair,
                                         const uint16_t* v_base,
                                         size_t v_stride,
                                         int lo,
                                         int hi,
                                         uint32_t DH) {
    int cur = lo;
    int off = 0;
    if (cur <= hi && (cur & 1)) {
        const float p = bf2f(p_bf[off]);
        if (p != 0.0f) {
            bf16_axpy_f32(acc, p, v_base + static_cast<size_t>(cur) * v_stride, static_cast<int>(DH));
        }
        ++cur;
        ++off;
    }
    const int rem = hi - cur + 1;
    const int full_pairs = rem / 2;
    if (full_pairs > 0) {
        gqa_v_accum_pairs_bf16(acc, p_bf + off, v_pair + static_cast<size_t>(cur / 2) * (2u * DH), full_pairs, DH);
        cur += full_pairs * 2;
        off += full_pairs * 2;
    }
    if (cur <= hi) {
        const float p = bf2f(p_bf[off]);
        if (p != 0.0f) {
            bf16_axpy_f32(acc, p, v_base + static_cast<size_t>(cur) * v_stride, static_cast<int>(DH));
        }
    }
}

/// 2-query simultaneous Q*K^T against contiguous `k_pack[0..count-1]` (DH == 64 or 128).
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_scores_2q_packed_bf16(float* dst0, float* dst1,
                                      const uint16_t* qh0, const uint16_t* qh1,
                                      const uint16_t* k_pack, int count, uint32_t DH,
                                      float scale, float& mx0, float& mx1) {
    float lmx0 = -3.4e38f, lmx1 = -3.4e38f;
    if (DH == 64) {
        const __m512bh q00 = loadu_bf16_512(qh0 + 0), q01 = loadu_bf16_512(qh0 + 32);
        const __m512bh q10 = loadu_bf16_512(qh1 + 0), q11 = loadu_bf16_512(qh1 + 32);
        int i = 0;
        for (; i + 2 <= count; i += 2) {
            const uint16_t* k0 = k_pack + static_cast<size_t>(i + 0) * 64u;
            const uint16_t* k1 = k_pack + static_cast<size_t>(i + 1) * 64u;
            const __m512bh k00 = loadu_bf16_512(k0 + 0), k01 = loadu_bf16_512(k0 + 32);
            const __m512bh k10 = loadu_bf16_512(k1 + 0), k11 = loadu_bf16_512(k1 + 32);
            __m512 a00 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q00, k00), q01, k01);
            __m512 a01 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q00, k10), q01, k11);
            __m512 a10 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q10, k00), q11, k01);
            __m512 a11 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q10, k10), q11, k11);
            const float s00 = _mm512_reduce_add_ps(a00) * scale;
            const float s01 = _mm512_reduce_add_ps(a01) * scale;
            const float s10 = _mm512_reduce_add_ps(a10) * scale;
            const float s11 = _mm512_reduce_add_ps(a11) * scale;
            dst0[i + 0] = s00; dst0[i + 1] = s01;
            dst1[i + 0] = s10; dst1[i + 1] = s11;
            const float m0 = s00 > s01 ? s00 : s01;
            const float m1 = s10 > s11 ? s10 : s11;
            if (i == 0 || m0 > lmx0) lmx0 = m0;
            if (i == 0 || m1 > lmx1) lmx1 = m1;
        }
        for (; i < count; ++i) {
            const uint16_t* ki = k_pack + static_cast<size_t>(i) * 64u;
            const __m512bh k0 = loadu_bf16_512(ki + 0), k1 = loadu_bf16_512(ki + 32);
            const float s0 = _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q00, k0), q01, k1)) * scale;
            const float s1 = _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q10, k0), q11, k1)) * scale;
            dst0[i] = s0; dst1[i] = s1;
            if (i == 0 || s0 > lmx0) lmx0 = s0;
            if (i == 0 || s1 > lmx1) lmx1 = s1;
        }
    } else if (DH == 128) {
        const __m512bh q00 = loadu_bf16_512(qh0 + 0), q01 = loadu_bf16_512(qh0 + 32);
        const __m512bh q02 = loadu_bf16_512(qh0 + 64), q03 = loadu_bf16_512(qh0 + 96);
        const __m512bh q10 = loadu_bf16_512(qh1 + 0), q11 = loadu_bf16_512(qh1 + 32);
        const __m512bh q12 = loadu_bf16_512(qh1 + 64), q13 = loadu_bf16_512(qh1 + 96);
        for (int i = 0; i < count; ++i) {
            const uint16_t* ki = k_pack + static_cast<size_t>(i) * 128u;
            const __m512bh k0 = loadu_bf16_512(ki + 0),  k1 = loadu_bf16_512(ki + 32);
            const __m512bh k2 = loadu_bf16_512(ki + 64), k3 = loadu_bf16_512(ki + 96);
            __m512 a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q00, k0);
            __m512 a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q10, k0);
            a0 = _mm512_dpbf16_ps(a0, q01, k1); a1 = _mm512_dpbf16_ps(a1, q11, k1);
            a0 = _mm512_dpbf16_ps(a0, q02, k2); a1 = _mm512_dpbf16_ps(a1, q12, k2);
            a0 = _mm512_dpbf16_ps(a0, q03, k3); a1 = _mm512_dpbf16_ps(a1, q13, k3);
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            dst0[i] = s0; dst1[i] = s1;
            if (i == 0 || s0 > lmx0) lmx0 = s0;
            if (i == 0 || s1 > lmx1) lmx1 = s1;
        }
    } else if (DH == 256) {
        const __m512bh q00 = loadu_bf16_512(qh0 + 0),   q01 = loadu_bf16_512(qh0 + 32);
        const __m512bh q02 = loadu_bf16_512(qh0 + 64),  q03 = loadu_bf16_512(qh0 + 96);
        const __m512bh q04 = loadu_bf16_512(qh0 + 128), q05 = loadu_bf16_512(qh0 + 160);
        const __m512bh q06 = loadu_bf16_512(qh0 + 192), q07 = loadu_bf16_512(qh0 + 224);
        const __m512bh q10 = loadu_bf16_512(qh1 + 0),   q11 = loadu_bf16_512(qh1 + 32);
        const __m512bh q12 = loadu_bf16_512(qh1 + 64),  q13 = loadu_bf16_512(qh1 + 96);
        const __m512bh q14 = loadu_bf16_512(qh1 + 128), q15 = loadu_bf16_512(qh1 + 160);
        const __m512bh q16 = loadu_bf16_512(qh1 + 192), q17 = loadu_bf16_512(qh1 + 224);
        for (int i = 0; i < count; ++i) {
            const uint16_t* ki = k_pack + static_cast<size_t>(i) * 256u;
            const __m512bh k0 = loadu_bf16_512(ki + 0),   k1 = loadu_bf16_512(ki + 32);
            __m512 a0 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q00, k0), q01, k1);
            __m512 a1 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q10, k0), q11, k1);
            const __m512bh k2 = loadu_bf16_512(ki + 64),  k3 = loadu_bf16_512(ki + 96);
            a0 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(a0, q02, k2), q03, k3);
            a1 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(a1, q12, k2), q13, k3);
            const __m512bh k4 = loadu_bf16_512(ki + 128), k5 = loadu_bf16_512(ki + 160);
            a0 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(a0, q04, k4), q05, k5);
            a1 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(a1, q14, k4), q15, k5);
            const __m512bh k6 = loadu_bf16_512(ki + 192), k7 = loadu_bf16_512(ki + 224);
            a0 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(a0, q06, k6), q07, k7);
            a1 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(a1, q16, k6), q17, k7);
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            dst0[i] = s0; dst1[i] = s1;
            if (i == 0 || s0 > lmx0) lmx0 = s0;
            if (i == 0 || s1 > lmx1) lmx1 = s1;
        }
    } else if (DH == 512) {
        for (int i = 0; i < count; ++i) {
            const uint16_t* ki = k_pack + static_cast<size_t>(i) * 512u;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            for (int off = 0; off < 512; off += 128) {
                const __m512bh k0 = loadu_bf16_512(ki + off + 0);
                const __m512bh k1 = loadu_bf16_512(ki + off + 32);
                const __m512bh k2 = loadu_bf16_512(ki + off + 64);
                const __m512bh k3 = loadu_bf16_512(ki + off + 96);
                a0 = _mm512_dpbf16_ps(a0, loadu_bf16_512(qh0 + off + 0),  k0);
                a1 = _mm512_dpbf16_ps(a1, loadu_bf16_512(qh1 + off + 0),  k0);
                a0 = _mm512_dpbf16_ps(a0, loadu_bf16_512(qh0 + off + 32), k1);
                a1 = _mm512_dpbf16_ps(a1, loadu_bf16_512(qh1 + off + 32), k1);
                a0 = _mm512_dpbf16_ps(a0, loadu_bf16_512(qh0 + off + 64), k2);
                a1 = _mm512_dpbf16_ps(a1, loadu_bf16_512(qh1 + off + 64), k2);
                a0 = _mm512_dpbf16_ps(a0, loadu_bf16_512(qh0 + off + 96), k3);
                a1 = _mm512_dpbf16_ps(a1, loadu_bf16_512(qh1 + off + 96), k3);
            }
            const float s0 = _mm512_reduce_add_ps(a0) * scale;
            const float s1 = _mm512_reduce_add_ps(a1) * scale;
            dst0[i] = s0; dst1[i] = s1;
            if (i == 0 || s0 > lmx0) lmx0 = s0;
            if (i == 0 || s1 > lmx1) lmx1 = s1;
        }
    }
    mx0 = lmx0;
    mx1 = lmx1;
}

/// 4-query simultaneous Q*K^T over contiguous packed K (`DH == 64`), sharing each 128-byte K row
/// across 4 queries in registers (14 ZMM regs, zero spills).
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_scores_4q_packed_bf16(float* dst0, float* dst1, float* dst2, float* dst3,
                                      const uint16_t* qh0, const uint16_t* qh1,
                                      const uint16_t* qh2, const uint16_t* qh3,
                                      const uint16_t* k_pack, int count,
                                      float scale, float& mx0, float& mx1, float& mx2, float& mx3) {
    float lmx0 = -3.4e38f, lmx1 = -3.4e38f, lmx2 = -3.4e38f, lmx3 = -3.4e38f;
    const __m512bh q00 = loadu_bf16_512(qh0 + 0), q01 = loadu_bf16_512(qh0 + 32);
    const __m512bh q10 = loadu_bf16_512(qh1 + 0), q11 = loadu_bf16_512(qh1 + 32);
    const __m512bh q20 = loadu_bf16_512(qh2 + 0), q21 = loadu_bf16_512(qh2 + 32);
    const __m512bh q30 = loadu_bf16_512(qh3 + 0), q31 = loadu_bf16_512(qh3 + 32);
    for (int i = 0; i < count; ++i) {
        const uint16_t* ki = k_pack + static_cast<size_t>(i) * 64u;
        const __m512bh k0 = loadu_bf16_512(ki + 0), k1 = loadu_bf16_512(ki + 32);
        const __m512 a0 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q00, k0), q01, k1);
        const __m512 a1 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q10, k0), q11, k1);
        const __m512 a2 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q20, k0), q21, k1);
        const __m512 a3 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q30, k0), q31, k1);
        const float s0 = _mm512_reduce_add_ps(a0) * scale;
        const float s1 = _mm512_reduce_add_ps(a1) * scale;
        const float s2 = _mm512_reduce_add_ps(a2) * scale;
        const float s3 = _mm512_reduce_add_ps(a3) * scale;
        dst0[i] = s0; dst1[i] = s1; dst2[i] = s2; dst3[i] = s3;
        if (i == 0 || s0 > lmx0) lmx0 = s0;
        if (i == 0 || s1 > lmx1) lmx1 = s1;
        if (i == 0 || s2 > lmx2) lmx2 = s2;
        if (i == 0 || s3 > lmx3) lmx3 = s3;
    }
    mx0 = lmx0; mx1 = lmx1; mx2 = lmx2; mx3 = lmx3;
}

/// 4-query simultaneous P*V_pair accumulation via `_mm512_dpbf16_ps` (`DH == 64`, 21 ZMM regs, zero spills).
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_v_accum_4q_pairs_bf16(float* acc0, float* acc1, float* acc2, float* acc3,
                                      const uint16_t* p0_bf, const uint16_t* p1_bf,
                                      const uint16_t* p2_bf, const uint16_t* p3_bf,
                                      const uint16_t* v_pair, int n_pairs) {
    if (n_pairs <= 0) return;
    __m512 a00 = _mm512_loadu_ps(acc0 + 0),  a01 = _mm512_loadu_ps(acc0 + 16);
    __m512 a02 = _mm512_loadu_ps(acc0 + 32), a03 = _mm512_loadu_ps(acc0 + 48);
    __m512 a10 = _mm512_loadu_ps(acc1 + 0),  a11 = _mm512_loadu_ps(acc1 + 16);
    __m512 a12 = _mm512_loadu_ps(acc1 + 32), a13 = _mm512_loadu_ps(acc1 + 48);
    __m512 a20 = _mm512_loadu_ps(acc2 + 0),  a21 = _mm512_loadu_ps(acc2 + 16);
    __m512 a22 = _mm512_loadu_ps(acc2 + 32), a23 = _mm512_loadu_ps(acc2 + 48);
    __m512 a30 = _mm512_loadu_ps(acc3 + 0),  a31 = _mm512_loadu_ps(acc3 + 16);
    __m512 a32 = _mm512_loadu_ps(acc3 + 32), a33 = _mm512_loadu_ps(acc3 + 48);
    for (int p = 0; p < n_pairs; ++p) {
        uint32_t b0, b1, b2, b3;
        std::memcpy(&b0, p0_bf + 2 * p, sizeof(b0));
        std::memcpy(&b1, p1_bf + 2 * p, sizeof(b1));
        std::memcpy(&b2, p2_bf + 2 * p, sizeof(b2));
        std::memcpy(&b3, p3_bf + 2 * p, sizeof(b3));
        if ((b0 | b1 | b2 | b3) == 0u) continue;
        const uint16_t* vp = v_pair + static_cast<size_t>(p) * 128u;
        const __m512bh v0 = loadu_bf16_512(vp + 0);
        const __m512bh v1 = loadu_bf16_512(vp + 32);
        const __m512bh v2 = loadu_bf16_512(vp + 64);
        const __m512bh v3 = loadu_bf16_512(vp + 96);
        if (b0 != 0u) {
            const __m512i pi = _mm512_set1_epi32(static_cast<int>(b0));
            __m512bh pb; std::memcpy(&pb, &pi, sizeof(pb));
            a00 = _mm512_dpbf16_ps(a00, pb, v0); a01 = _mm512_dpbf16_ps(a01, pb, v1);
            a02 = _mm512_dpbf16_ps(a02, pb, v2); a03 = _mm512_dpbf16_ps(a03, pb, v3);
        }
        if (b1 != 0u) {
            const __m512i pi = _mm512_set1_epi32(static_cast<int>(b1));
            __m512bh pb; std::memcpy(&pb, &pi, sizeof(pb));
            a10 = _mm512_dpbf16_ps(a10, pb, v0); a11 = _mm512_dpbf16_ps(a11, pb, v1);
            a12 = _mm512_dpbf16_ps(a12, pb, v2); a13 = _mm512_dpbf16_ps(a13, pb, v3);
        }
        if (b2 != 0u) {
            const __m512i pi = _mm512_set1_epi32(static_cast<int>(b2));
            __m512bh pb; std::memcpy(&pb, &pi, sizeof(pb));
            a20 = _mm512_dpbf16_ps(a20, pb, v0); a21 = _mm512_dpbf16_ps(a21, pb, v1);
            a22 = _mm512_dpbf16_ps(a22, pb, v2); a23 = _mm512_dpbf16_ps(a23, pb, v3);
        }
        if (b3 != 0u) {
            const __m512i pi = _mm512_set1_epi32(static_cast<int>(b3));
            __m512bh pb; std::memcpy(&pb, &pi, sizeof(pb));
            a30 = _mm512_dpbf16_ps(a30, pb, v0); a31 = _mm512_dpbf16_ps(a31, pb, v1);
            a32 = _mm512_dpbf16_ps(a32, pb, v2); a33 = _mm512_dpbf16_ps(a33, pb, v3);
        }
    }
    _mm512_storeu_ps(acc0 + 0, a00);  _mm512_storeu_ps(acc0 + 16, a01);
    _mm512_storeu_ps(acc0 + 32, a02); _mm512_storeu_ps(acc0 + 48, a03);
    _mm512_storeu_ps(acc1 + 0, a10);  _mm512_storeu_ps(acc1 + 16, a11);
    _mm512_storeu_ps(acc1 + 32, a12); _mm512_storeu_ps(acc1 + 48, a13);
    _mm512_storeu_ps(acc2 + 0, a20);  _mm512_storeu_ps(acc2 + 16, a21);
    _mm512_storeu_ps(acc2 + 32, a22); _mm512_storeu_ps(acc2 + 48, a23);
    _mm512_storeu_ps(acc3 + 0, a30);  _mm512_storeu_ps(acc3 + 16, a31);
    _mm512_storeu_ps(acc3 + 32, a32); _mm512_storeu_ps(acc3 + 48, a33);
}

/// 2-query simultaneous P*V_pair accumulation via `_mm512_dpbf16_ps` (DH == 64, 128, 256, or 512).
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_v_accum_2q_pairs_bf16(float* acc0, float* acc1,
                                      const uint16_t* p0_bf, const uint16_t* p1_bf,
                                      const uint16_t* v_pair, int n_pairs, uint32_t DH) {
    if (n_pairs <= 0) return;
    if (DH == 64) {
        __m512 a00 = _mm512_loadu_ps(acc0 + 0),  a01 = _mm512_loadu_ps(acc0 + 16);
        __m512 a02 = _mm512_loadu_ps(acc0 + 32), a03 = _mm512_loadu_ps(acc0 + 48);
        __m512 a10 = _mm512_loadu_ps(acc1 + 0),  a11 = _mm512_loadu_ps(acc1 + 16);
        __m512 a12 = _mm512_loadu_ps(acc1 + 32), a13 = _mm512_loadu_ps(acc1 + 48);
        for (int p = 0; p < n_pairs; ++p) {
            uint32_t b0, b1;
            std::memcpy(&b0, p0_bf + 2 * p, sizeof(b0));
            std::memcpy(&b1, p1_bf + 2 * p, sizeof(b1));
            if ((b0 | b1) == 0u) continue;
            const uint16_t* vp = v_pair + static_cast<size_t>(p) * 128u;
            const __m512bh v0 = loadu_bf16_512(vp + 0);
            const __m512bh v1 = loadu_bf16_512(vp + 32);
            const __m512bh v2 = loadu_bf16_512(vp + 64);
            const __m512bh v3 = loadu_bf16_512(vp + 96);
            if (b0 != 0u) {
                const __m512i pi = _mm512_set1_epi32(static_cast<int>(b0));
                __m512bh pb; std::memcpy(&pb, &pi, sizeof(pb));
                a00 = _mm512_dpbf16_ps(a00, pb, v0); a01 = _mm512_dpbf16_ps(a01, pb, v1);
                a02 = _mm512_dpbf16_ps(a02, pb, v2); a03 = _mm512_dpbf16_ps(a03, pb, v3);
            }
            if (b1 != 0u) {
                const __m512i pi = _mm512_set1_epi32(static_cast<int>(b1));
                __m512bh pb; std::memcpy(&pb, &pi, sizeof(pb));
                a10 = _mm512_dpbf16_ps(a10, pb, v0); a11 = _mm512_dpbf16_ps(a11, pb, v1);
                a12 = _mm512_dpbf16_ps(a12, pb, v2); a13 = _mm512_dpbf16_ps(a13, pb, v3);
            }
        }
        _mm512_storeu_ps(acc0 + 0, a00);  _mm512_storeu_ps(acc0 + 16, a01);
        _mm512_storeu_ps(acc0 + 32, a02); _mm512_storeu_ps(acc0 + 48, a03);
        _mm512_storeu_ps(acc1 + 0, a10);  _mm512_storeu_ps(acc1 + 16, a11);
        _mm512_storeu_ps(acc1 + 32, a12); _mm512_storeu_ps(acc1 + 48, a13);
    } else if (DH == 128) {
        __m512 a0[8], a1[8];
        for (int b = 0; b < 8; ++b) {
            a0[b] = _mm512_loadu_ps(acc0 + b * 16);
            a1[b] = _mm512_loadu_ps(acc1 + b * 16);
        }
        for (int p = 0; p < n_pairs; ++p) {
            uint32_t b0, b1;
            std::memcpy(&b0, p0_bf + 2 * p, sizeof(b0));
            std::memcpy(&b1, p1_bf + 2 * p, sizeof(b1));
            if ((b0 | b1) == 0u) continue;
            const uint16_t* vp = v_pair + static_cast<size_t>(p) * 256u;
            const __m512i pi0 = _mm512_set1_epi32(static_cast<int>(b0));
            const __m512i pi1 = _mm512_set1_epi32(static_cast<int>(b1));
            __m512bh pb0, pb1;
            std::memcpy(&pb0, &pi0, sizeof(pb0));
            std::memcpy(&pb1, &pi1, sizeof(pb1));
            for (int b = 0; b < 8; ++b) {
                const __m512bh vb = loadu_bf16_512(vp + b * 32);
                a0[b] = _mm512_dpbf16_ps(a0[b], pb0, vb);
                a1[b] = _mm512_dpbf16_ps(a1[b], pb1, vb);
            }
        }
        for (int b = 0; b < 8; ++b) {
            _mm512_storeu_ps(acc0 + b * 16, a0[b]);
            _mm512_storeu_ps(acc1 + b * 16, a1[b]);
        }
    } else if (DH == 256) {
        // Strip-blocked in 64-pair (64 KB) L2 chunks across two 128-wide halves (19 ZMM regs, zero spills).
        constexpr int kStrip = 64;
        for (int p0 = 0; p0 < n_pairs; p0 += kStrip) {
            const int p1 = std::min(n_pairs, p0 + kStrip);
            for (int half = 0; half < 2; ++half) {
                const int d_off = half * 128;
                const int vp_off = half * 256;
                __m512 a0[8], a1[8];
                for (int b = 0; b < 8; ++b) {
                    a0[b] = _mm512_loadu_ps(acc0 + d_off + b * 16);
                    a1[b] = _mm512_loadu_ps(acc1 + d_off + b * 16);
                }
                for (int p = p0; p < p1; ++p) {
                    uint32_t b0, b1;
                    std::memcpy(&b0, p0_bf + 2 * p, sizeof(b0));
                    std::memcpy(&b1, p1_bf + 2 * p, sizeof(b1));
                    if ((b0 | b1) == 0u) continue;
                    const uint16_t* vp = v_pair + static_cast<size_t>(p) * 512u + vp_off;
                    const __m512i pi0 = _mm512_set1_epi32(static_cast<int>(b0));
                    const __m512i pi1 = _mm512_set1_epi32(static_cast<int>(b1));
                    __m512bh pb0, pb1;
                    std::memcpy(&pb0, &pi0, sizeof(pb0));
                    std::memcpy(&pb1, &pi1, sizeof(pb1));
                    for (int b = 0; b < 8; ++b) {
                        const __m512bh vb = loadu_bf16_512(vp + b * 32);
                        a0[b] = _mm512_dpbf16_ps(a0[b], pb0, vb);
                        a1[b] = _mm512_dpbf16_ps(a1[b], pb1, vb);
                    }
                }
                for (int b = 0; b < 8; ++b) {
                    _mm512_storeu_ps(acc0 + d_off + b * 16, a0[b]);
                    _mm512_storeu_ps(acc1 + d_off + b * 16, a1[b]);
                }
            }
        }
    } else if (DH == 512) {
        // Strip-blocked in 32-pair (64 KB) L2 chunks across four 128-wide quarters (19 ZMM regs, zero spills).
        constexpr int kStrip = 32;
        for (int p0 = 0; p0 < n_pairs; p0 += kStrip) {
            const int p1 = std::min(n_pairs, p0 + kStrip);
            for (int qtr = 0; qtr < 4; ++qtr) {
                const int d_off = qtr * 128;
                const int vp_off = qtr * 256;
                __m512 a0[8], a1[8];
                for (int b = 0; b < 8; ++b) {
                    a0[b] = _mm512_loadu_ps(acc0 + d_off + b * 16);
                    a1[b] = _mm512_loadu_ps(acc1 + d_off + b * 16);
                }
                for (int p = p0; p < p1; ++p) {
                    uint32_t b0, b1;
                    std::memcpy(&b0, p0_bf + 2 * p, sizeof(b0));
                    std::memcpy(&b1, p1_bf + 2 * p, sizeof(b1));
                    if ((b0 | b1) == 0u) continue;
                    const uint16_t* vp = v_pair + static_cast<size_t>(p) * 1024u + vp_off;
                    const __m512i pi0 = _mm512_set1_epi32(static_cast<int>(b0));
                    const __m512i pi1 = _mm512_set1_epi32(static_cast<int>(b1));
                    __m512bh pb0, pb1;
                    std::memcpy(&pb0, &pi0, sizeof(pb0));
                    std::memcpy(&pb1, &pi1, sizeof(pb1));
                    for (int b = 0; b < 8; ++b) {
                        const __m512bh vb = loadu_bf16_512(vp + b * 32);
                        a0[b] = _mm512_dpbf16_ps(a0[b], pb0, vb);
                        a1[b] = _mm512_dpbf16_ps(a1[b], pb1, vb);
                    }
                }
                for (int b = 0; b < 8; ++b) {
                    _mm512_storeu_ps(acc0 + d_off + b * 16, a0[b]);
                    _mm512_storeu_ps(acc1 + d_off + b * 16, a1[b]);
                }
            }
        }
    }
}

/// 2-query simultaneous sliding-window P*V accumulation over adjacent windows `[lo0, hi0]` and `[lo1, hi1]`
/// (with `lo0 <= lo1 <= hi0 <= hi1`). Uses paired `gqa_v_accum_2q_pairs_bf16` strictly inside the aligned
/// even-pair interior `[pair_start_k, pair_end_k) <= [lo1, hi0 + 1)` and fetches the at most 2 boundary
/// keys per query via `v_row(k)`, so no key outside a query's own `[lo, hi]` is ever read.
template <typename VRowFn>
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_v_accum_2q_window_pair_fn_bf16(float* acc0, float* acc1,
                                               const uint16_t* p0_bf, const uint16_t* p1_bf,
                                               const uint16_t* v_pair,
                                               VRowFn&& v_row,
                                               int lo0, int hi0, int lo1, int hi1,
                                               uint32_t DH) {
    const int pair_start_k = (lo1 + 1) & ~1;
    const int pair_end_k = (hi0 + 1) & ~1;
    for (int k = lo0; k < pair_start_k; ++k) {
        const float p = bf2f(p0_bf[k - lo0]);
        if (p != 0.0f) {
            bf16_axpy_f32(acc0, p, v_row(k), static_cast<int>(DH));
        }
    }
    for (int k = lo1; k < pair_start_k; ++k) {
        const float p = bf2f(p1_bf[k - lo1]);
        if (p != 0.0f) {
            bf16_axpy_f32(acc1, p, v_row(k), static_cast<int>(DH));
        }
    }
    const int n_common_pairs = (pair_end_k > pair_start_k) ? ((pair_end_k - pair_start_k) / 2) : 0;
    if (n_common_pairs > 0) {
        gqa_v_accum_2q_pairs_bf16(acc0, acc1,
                                  p0_bf + (pair_start_k - lo0),
                                  p1_bf + (pair_start_k - lo1),
                                  v_pair + static_cast<size_t>(pair_start_k / 2) * (2u * DH),
                                  n_common_pairs, DH);
    }
    for (int k = pair_end_k; k <= hi0; ++k) {
        const float p = bf2f(p0_bf[k - lo0]);
        if (p != 0.0f) {
            bf16_axpy_f32(acc0, p, v_row(k), static_cast<int>(DH));
        }
    }
    for (int k = pair_end_k; k <= hi1; ++k) {
        const float p = bf2f(p1_bf[k - lo1]);
        if (p != 0.0f) {
            bf16_axpy_f32(acc1, p, v_row(k), static_cast<int>(DH));
        }
    }
}

FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_v_accum_2q_window_pair_bf16(float* acc0, float* acc1,
                                            const uint16_t* p0_bf, const uint16_t* p1_bf,
                                            const uint16_t* v_pair,
                                            const uint16_t* v_base, size_t v_stride,
                                            int lo0, int hi0, int lo1, int hi1,
                                            uint32_t DH) {
    gqa_v_accum_2q_window_pair_fn_bf16(
        acc0, acc1, p0_bf, p1_bf, v_pair,
        [&](int k) -> const uint16_t* { return v_base + static_cast<size_t>(k) * v_stride; },
        lo0, hi0, lo1, hi1, DH);
}

/// 2-query adjacent sliding-window bidirectional attention step (`window_radius > 0`, `t + 1 < L`).
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_bidirectional_2q_window_step(uint16_t* out0, uint16_t* out1,
                                             const uint16_t* qh0, const uint16_t* qh1,
                                             const uint16_t* kp_ptr, const uint16_t* vp_ptr,
                                             const uint16_t* v_head, size_t v_stride,
                                             int t, int L, uint32_t DH, float scale, int window_radius,
                                             float* s0, float* s1,
                                             uint16_t* p0_bf, uint16_t* p1_bf,
                                             float* acc0, float* acc1) {
    const int lo0 = std::max(0, t - window_radius);
    const int hi0 = std::min(L - 1, t + window_radius);
    const int lo1 = std::max(0, (t + 1) - window_radius);
    const int hi1 = std::min(L - 1, (t + 1) + window_radius);
    const int count0 = hi0 - lo0 + 1;
    const int count1 = hi1 - lo1 + 1;
    const int common = hi0 - lo1 + 1;
    float mx0 = -3.4e38f, mx1 = -3.4e38f;
    gqa_scores_2q_packed_bf16(s0 + (lo1 - lo0), s1, qh0, qh1,
                              kp_ptr + static_cast<size_t>(lo1) * DH, common, DH, scale, mx0, mx1);
    if (lo0 < lo1) {
        const float sc0 = bf16_dot_bf16_f32_avx512bf16(qh0, kp_ptr + static_cast<size_t>(lo0) * DH,
                                                       static_cast<int>(DH)) * scale;
        s0[0] = sc0;
        if (sc0 > mx0) mx0 = sc0;
    }
    if (hi1 > hi0) {
        const float sc1 = bf16_dot_bf16_f32_avx512bf16(qh1, kp_ptr + static_cast<size_t>(hi1) * DH,
                                                       static_cast<int>(DH)) * scale;
        s1[common] = sc1;
        if (sc1 > mx1) mx1 = sc1;
    }
    gqa_softmax_to_bf16(p0_bf, s0, count0, mx0);
    gqa_softmax_to_bf16(p1_bf, s1, count1, mx1);
    std::fill_n(acc0, DH, 0.0f);
    std::fill_n(acc1, DH, 0.0f);
    gqa_v_accum_2q_window_pair_bf16(acc0, acc1, p0_bf, p1_bf, vp_ptr, v_head, v_stride,
                                    lo0, hi0, lo1, hi1, DH);
    gqa_store_bf16(out0, acc0, DH);
    gqa_store_bf16(out1, acc1, DH);
}

/// 4-query causal attention step for `DH == 64` over packed K/V (`t + 4 <= n`, `p*_bf` sized `>= pos0 + t + 6`).
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_causal_4q_dh64_step(uint16_t* out, const uint16_t* q, uint32_t DQ, uint32_t hd,
                                    int t, int pos0,
                                    const uint16_t* kp_ptr, const uint16_t* vp_ptr, float scale,
                                    float* s0, float* s1, float* s2, float* s3,
                                    uint16_t* p0_bf, uint16_t* p1_bf, uint16_t* p2_bf, uint16_t* p3_bf,
                                    float* acc0, float* acc1, float* acc2, float* acc3) {
    const int c0 = pos0 + t + 1;
    const int c1 = c0 + 1;
    const int c2 = c0 + 2;
    const int c3 = c0 + 3;
    const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * 64u;
    const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * 64u;
    const uint16_t* qh2 = q + static_cast<size_t>(t + 2) * DQ + static_cast<size_t>(hd) * 64u;
    const uint16_t* qh3 = q + static_cast<size_t>(t + 3) * DQ + static_cast<size_t>(hd) * 64u;
    float mx0 = -3.4e38f, mx1 = -3.4e38f, mx2 = -3.4e38f, mx3 = -3.4e38f;
    gqa_scores_4q_packed_bf16(s0, s1, s2, s3, qh0, qh1, qh2, qh3, kp_ptr, c0, scale, mx0, mx1, mx2, mx3);
    const uint16_t* kc0 = kp_ptr + static_cast<size_t>(c0) * 64u;
    const uint16_t* kc1 = kp_ptr + static_cast<size_t>(c0 + 1) * 64u;
    const uint16_t* kc2 = kp_ptr + static_cast<size_t>(c0 + 2) * 64u;
    const float sc10 = bf16_dot_bf16_f32_avx512bf16(qh1, kc0, 64) * scale;
    s1[c0] = sc10; if (sc10 > mx1) mx1 = sc10;
    const float sc20 = bf16_dot_bf16_f32_avx512bf16(qh2, kc0, 64) * scale;
    const float sc21 = bf16_dot_bf16_f32_avx512bf16(qh2, kc1, 64) * scale;
    s2[c0] = sc20; s2[c0 + 1] = sc21;
    if (sc20 > mx2) mx2 = sc20;
    if (sc21 > mx2) mx2 = sc21;
    const float sc30 = bf16_dot_bf16_f32_avx512bf16(qh3, kc0, 64) * scale;
    const float sc31 = bf16_dot_bf16_f32_avx512bf16(qh3, kc1, 64) * scale;
    const float sc32 = bf16_dot_bf16_f32_avx512bf16(qh3, kc2, 64) * scale;
    s3[c0] = sc30; s3[c0 + 1] = sc31; s3[c0 + 2] = sc32;
    if (sc30 > mx3) mx3 = sc30;
    if (sc31 > mx3) mx3 = sc31;
    if (sc32 > mx3) mx3 = sc32;
    gqa_softmax_to_bf16(p0_bf, s0, c0, mx0);
    gqa_softmax_to_bf16(p1_bf, s1, c1, mx1);
    gqa_softmax_to_bf16(p2_bf, s2, c2, mx2);
    gqa_softmax_to_bf16(p3_bf, s3, c3, mx3);
    const int pad_end = (c3 + 1) & ~1;
    for (int p = c0; p < pad_end; ++p) p0_bf[p] = 0;
    for (int p = c1; p < pad_end; ++p) p1_bf[p] = 0;
    for (int p = c2; p < pad_end; ++p) p2_bf[p] = 0;
    std::fill_n(acc0, 64, 0.0f);
    std::fill_n(acc1, 64, 0.0f);
    std::fill_n(acc2, 64, 0.0f);
    std::fill_n(acc3, 64, 0.0f);
    gqa_v_accum_4q_pairs_bf16(acc0, acc1, acc2, acc3, p0_bf, p1_bf, p2_bf, p3_bf, vp_ptr, (c3 + 1) / 2);
    gqa_store_bf16(out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * 64u, acc0, 64u);
    gqa_store_bf16(out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * 64u, acc1, 64u);
    gqa_store_bf16(out + static_cast<size_t>(t + 2) * DQ + static_cast<size_t>(hd) * 64u, acc2, 64u);
    gqa_store_bf16(out + static_cast<size_t>(t + 3) * DQ + static_cast<size_t>(hd) * 64u, acc3, 64u);
}
#endif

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
#if FLM_Q4NX_HAS_RUNTIME_BF16
    // L2-resident per-KV-head contiguous K + paired V_pair path using `_mm512_dpbf16_ps` for both Q*K^T and P*V.
    if (host_has_avx512_bf16() && (DH == 64 || DH == 128 || DH == 256 || DH == 512) && L >= 16 && L <= 8192) {
        const size_t n_pairs = static_cast<size_t>((L + 1) / 2);
        const int nthr = host_threads();
        // When num_kv_heads >= nthr and L is large enough, process full nthr-wide waves per KV head
        // (zero barrier overhead) and hand any remainder KV heads (e.g. Whisper's 20 = 16 + 4 heads
        // on 8 cores) to the shared-pack all-cores path so no cores idle on the final wave.
        const uint32_t bulk_kv = (static_cast<int>(num_kv_heads) >= nthr)
            ? ((L >= 256) ? (num_kv_heads - (num_kv_heads % static_cast<uint32_t>(nthr))) : num_kv_heads)
            : 0u;
        if (bulk_kv > 0) {
            #pragma omp parallel num_threads(nthr)
            {
                static thread_local std::vector<uint16_t> k_pack, v_pair, p0_bf, p1_bf, p2_bf, p3_bf;
                static thread_local std::vector<float> s0, s1, s2, s3, acc0, acc1, acc2, acc3;
                if (k_pack.size() < static_cast<size_t>(L) * DH) k_pack.resize(static_cast<size_t>(L) * DH);
                if (v_pair.size() < n_pairs * 2u * DH) v_pair.resize(n_pairs * 2u * DH);
                if (p0_bf.size() < static_cast<size_t>(L + 2)) p0_bf.resize(static_cast<size_t>(L + 2));
                if (p1_bf.size() < static_cast<size_t>(L + 2)) p1_bf.resize(static_cast<size_t>(L + 2));
                if (p2_bf.size() < static_cast<size_t>(L + 2)) p2_bf.resize(static_cast<size_t>(L + 2));
                if (p3_bf.size() < static_cast<size_t>(L + 2)) p3_bf.resize(static_cast<size_t>(L + 2));
                if (s0.size() < static_cast<size_t>(L)) s0.resize(static_cast<size_t>(L));
                if (s1.size() < static_cast<size_t>(L)) s1.resize(static_cast<size_t>(L));
                if (s2.size() < static_cast<size_t>(L)) s2.resize(static_cast<size_t>(L));
                if (s3.size() < static_cast<size_t>(L)) s3.resize(static_cast<size_t>(L));
                if (acc0.size() < DH) acc0.resize(DH);
                if (acc1.size() < DH) acc1.resize(DH);
                if (acc2.size() < DH) acc2.resize(DH);
                if (acc3.size() < DH) acc3.resize(DH);

                #pragma omp for schedule(dynamic, 1)
                for (uint32_t kh = 0; kh < bulk_kv; ++kh) {
                    const uint16_t* k_head = k + static_cast<size_t>(kh) * DH;
                    const uint16_t* v_head = v + static_cast<size_t>(kh) * DH;
                    for (int j = 0; j < L; ++j) {
                        std::memcpy(k_pack.data() + static_cast<size_t>(j) * DH,
                                    k_head + static_cast<size_t>(j) * DK, DH * sizeof(uint16_t));
                    }
                    gqa_pack_v_pair_bf16(v_pair.data(), v_head, DK, L, DH);
                    for (uint32_t r = 0; r < rep; ++r) {
                        const uint32_t hd = kh * rep + r;
                        int t = 0;
                        if (window_radius <= 0 && DH == 64) {
                            for (; t + 4 <= L; t += 4) {
                                const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                                const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                                const uint16_t* qh2 = q + static_cast<size_t>(t + 2) * DQ + static_cast<size_t>(hd) * DH;
                                const uint16_t* qh3 = q + static_cast<size_t>(t + 3) * DQ + static_cast<size_t>(hd) * DH;
                                float mx0 = -3.4e38f, mx1 = -3.4e38f, mx2 = -3.4e38f, mx3 = -3.4e38f;
                                gqa_scores_4q_packed_bf16(s0.data(), s1.data(), s2.data(), s3.data(),
                                                          qh0, qh1, qh2, qh3, k_pack.data(), L, scale,
                                                          mx0, mx1, mx2, mx3);
                                gqa_softmax_to_bf16(p0_bf.data(), s0.data(), L, mx0);
                                gqa_softmax_to_bf16(p1_bf.data(), s1.data(), L, mx1);
                                gqa_softmax_to_bf16(p2_bf.data(), s2.data(), L, mx2);
                                gqa_softmax_to_bf16(p3_bf.data(), s3.data(), L, mx3);
                                std::fill_n(acc0.data(), 64, 0.0f);
                                std::fill_n(acc1.data(), 64, 0.0f);
                                std::fill_n(acc2.data(), 64, 0.0f);
                                std::fill_n(acc3.data(), 64, 0.0f);
                                gqa_v_accum_4q_pairs_bf16(acc0.data(), acc1.data(), acc2.data(), acc3.data(),
                                                          p0_bf.data(), p1_bf.data(), p2_bf.data(), p3_bf.data(),
                                                          v_pair.data(), static_cast<int>(n_pairs));
                                gqa_store_bf16(out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                                gqa_store_bf16(out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH, acc1.data(), DH);
                                gqa_store_bf16(out + static_cast<size_t>(t + 2) * DQ + static_cast<size_t>(hd) * DH, acc2.data(), DH);
                                gqa_store_bf16(out + static_cast<size_t>(t + 3) * DQ + static_cast<size_t>(hd) * DH, acc3.data(), DH);
                            }
                        }
                        if (DH == 64 || DH == 128 || DH == 256 || DH == 512) {
                            for (; t + 2 <= L; t += 2) {
                                const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                                const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                                uint16_t* out0 = out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                                uint16_t* out1 = out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                                if (window_radius <= 0) {
                                    float mx0 = -3.4e38f, mx1 = -3.4e38f;
                                    gqa_scores_2q_packed_bf16(s0.data(), s1.data(), qh0, qh1, k_pack.data(), L, DH, scale, mx0, mx1);
                                    gqa_softmax_to_bf16(p0_bf.data(), s0.data(), L, mx0);
                                    gqa_softmax_to_bf16(p1_bf.data(), s1.data(), L, mx1);
                                    std::fill_n(acc0.data(), DH, 0.0f);
                                    std::fill_n(acc1.data(), DH, 0.0f);
                                    gqa_v_accum_2q_pairs_bf16(acc0.data(), acc1.data(), p0_bf.data(), p1_bf.data(),
                                                              v_pair.data(), static_cast<int>(n_pairs), DH);
                                    gqa_store_bf16(out0, acc0.data(), DH);
                                    gqa_store_bf16(out1, acc1.data(), DH);
                                } else {
                                    gqa_bidirectional_2q_window_step(out0, out1, qh0, qh1, k_pack.data(), v_pair.data(),
                                                                     v_head, DK, t, L, DH, scale, window_radius,
                                                                     s0.data(), s1.data(), p0_bf.data(), p1_bf.data(),
                                                                     acc0.data(), acc1.data());
                                }
                            }
                        }
                        for (; t < L; ++t) {
                            const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                            const int lo = window_radius > 0 ? std::max(0, t - window_radius) : 0;
                            const int hi = window_radius > 0 ? std::min(L - 1, t + window_radius) : (L - 1);
                            const int count = hi - lo + 1;
                            float mx = -3.4e38f;
                            gqa_scores_strided_run_bf16(s0.data(), qh, k_pack.data() + static_cast<size_t>(lo) * DH, DH, count, DH, scale, mx, true);
                            gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            if (window_radius <= 0) {
                                gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), v_pair.data(), static_cast<int>(n_pairs), DH);
                            } else {
                                gqa_v_accum_window_pair_bf16(acc0.data(), p0_bf.data(), v_pair.data(), v_head, DK, lo, hi, DH);
                            }
                            gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                        }
                    }
                }
            }
            if (bulk_kv == num_kv_heads) {
                return;
            }
        }
        // Few KV heads (e.g. EmbedGemma nkv=1, Qwen2.5 nkv=2) or remainder KV heads (e.g. Whisper's
        // final 4 of 20 heads on 8 cores): pack once per KV head, then parallelize across all (hd, t).
        static thread_local std::vector<uint16_t> shared_k_pack;
        static thread_local std::vector<uint16_t> shared_v_pair;
        const bool need_k_pack = (num_kv_heads > 1);
        if (need_k_pack && shared_k_pack.size() < static_cast<size_t>(L) * DH) {
            shared_k_pack.resize(static_cast<size_t>(L) * DH);
        }
        if (shared_v_pair.size() < n_pairs * 2u * DH) {
            shared_v_pair.resize(n_pairs * 2u * DH);
        }
        uint16_t* const kp_dst = need_k_pack ? shared_k_pack.data() : nullptr;
        uint16_t* const vp_dst = shared_v_pair.data();
        for (uint32_t kh = bulk_kv; kh < num_kv_heads; ++kh) {
            const uint16_t* k_head = k + static_cast<size_t>(kh) * DH;
            const uint16_t* v_head = v + static_cast<size_t>(kh) * DH;
            if (need_k_pack) {
                #pragma omp parallel for num_threads(nthr) schedule(static)
                for (int j = 0; j < L; ++j) {
                    std::memcpy(kp_dst + static_cast<size_t>(j) * DH,
                                k_head + static_cast<size_t>(j) * DK, DH * sizeof(uint16_t));
                }
            }
            const uint16_t* kp_ptr = need_k_pack ? kp_dst : k_head;
            // Pack V_pair in parallel across pairs.
            const int n_full_pairs = L / 2;
            #pragma omp parallel for num_threads(nthr) schedule(static)
            for (int p = 0; p < n_full_pairs; ++p) {
                gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * DH),
                                     v_head + static_cast<size_t>(2 * p) * DK, DK, 2, DH);
            }
            if (L & 1) {
                gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(n_full_pairs) * (2u * DH),
                                     v_head + static_cast<size_t>(L - 1) * DK, DK, 1, DH);
            }
            const uint16_t* vp_ptr = vp_dst;
            const int n_t4 = (window_radius <= 0 && DH == 64) ? (L / 4) : 0;
            const int t_after4 = n_t4 * 4;
            const int n_t2 = (DH == 64 || DH == 128 || DH == 256 || DH == 512)
                ? ((L - t_after4) / 2) : 0;
            const int t_start = t_after4 + n_t2 * 2;
            #pragma omp parallel num_threads(nthr)
            {
                static thread_local std::vector<float> s0, s1, s2, s3, acc0, acc1, acc2, acc3;
                static thread_local std::vector<uint16_t> p0_bf, p1_bf, p2_bf, p3_bf;
                if (s0.size() < static_cast<size_t>(L)) s0.resize(static_cast<size_t>(L));
                if (s1.size() < static_cast<size_t>(L)) s1.resize(static_cast<size_t>(L));
                if (s2.size() < static_cast<size_t>(L)) s2.resize(static_cast<size_t>(L));
                if (s3.size() < static_cast<size_t>(L)) s3.resize(static_cast<size_t>(L));
                if (p0_bf.size() < static_cast<size_t>(L + 2)) p0_bf.resize(static_cast<size_t>(L + 2));
                if (p1_bf.size() < static_cast<size_t>(L + 2)) p1_bf.resize(static_cast<size_t>(L + 2));
                if (p2_bf.size() < static_cast<size_t>(L + 2)) p2_bf.resize(static_cast<size_t>(L + 2));
                if (p3_bf.size() < static_cast<size_t>(L + 2)) p3_bf.resize(static_cast<size_t>(L + 2));
                if (acc0.size() < DH) acc0.resize(DH);
                if (acc1.size() < DH) acc1.resize(DH);
                if (acc2.size() < DH) acc2.resize(DH);
                if (acc3.size() < DH) acc3.resize(DH);
                #pragma omp for schedule(dynamic, 4) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t4; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        const int t = tb * 4;
                        const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                        const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                        const uint16_t* qh2 = q + static_cast<size_t>(t + 2) * DQ + static_cast<size_t>(hd) * DH;
                        const uint16_t* qh3 = q + static_cast<size_t>(t + 3) * DQ + static_cast<size_t>(hd) * DH;
                        float mx0 = -3.4e38f, mx1 = -3.4e38f, mx2 = -3.4e38f, mx3 = -3.4e38f;
                        gqa_scores_4q_packed_bf16(s0.data(), s1.data(), s2.data(), s3.data(),
                                                  qh0, qh1, qh2, qh3, kp_ptr, L, scale,
                                                  mx0, mx1, mx2, mx3);
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), L, mx0);
                        gqa_softmax_to_bf16(p1_bf.data(), s1.data(), L, mx1);
                        gqa_softmax_to_bf16(p2_bf.data(), s2.data(), L, mx2);
                        gqa_softmax_to_bf16(p3_bf.data(), s3.data(), L, mx3);
                        std::fill_n(acc0.data(), 64, 0.0f);
                        std::fill_n(acc1.data(), 64, 0.0f);
                        std::fill_n(acc2.data(), 64, 0.0f);
                        std::fill_n(acc3.data(), 64, 0.0f);
                        gqa_v_accum_4q_pairs_bf16(acc0.data(), acc1.data(), acc2.data(), acc3.data(),
                                                  p0_bf.data(), p1_bf.data(), p2_bf.data(), p3_bf.data(),
                                                  vp_ptr, static_cast<int>(n_pairs));
                        gqa_store_bf16(out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH, acc1.data(), DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 2) * DQ + static_cast<size_t>(hd) * DH, acc2.data(), DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 3) * DQ + static_cast<size_t>(hd) * DH, acc3.data(), DH);
                    }
                }
                #pragma omp for schedule(dynamic, 8) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t2; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        const int t = t_after4 + tb * 2;
                        const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                        const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                        uint16_t* out0 = out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                        uint16_t* out1 = out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                        if (window_radius <= 0) {
                            float mx0 = -3.4e38f, mx1 = -3.4e38f;
                            gqa_scores_2q_packed_bf16(s0.data(), s1.data(), qh0, qh1, kp_ptr, L, DH, scale, mx0, mx1);
                            gqa_softmax_to_bf16(p0_bf.data(), s0.data(), L, mx0);
                            gqa_softmax_to_bf16(p1_bf.data(), s1.data(), L, mx1);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            std::fill_n(acc1.data(), DH, 0.0f);
                            gqa_v_accum_2q_pairs_bf16(acc0.data(), acc1.data(), p0_bf.data(), p1_bf.data(),
                                                      vp_ptr, static_cast<int>(n_pairs), DH);
                            gqa_store_bf16(out0, acc0.data(), DH);
                            gqa_store_bf16(out1, acc1.data(), DH);
                        } else {
                            gqa_bidirectional_2q_window_step(out0, out1, qh0, qh1, kp_ptr, vp_ptr,
                                                             v_head, DK, t, L, DH, scale, window_radius,
                                                             s0.data(), s1.data(), p0_bf.data(), p1_bf.data(),
                                                             acc0.data(), acc1.data());
                        }
                    }
                }
                #pragma omp for schedule(dynamic, 16) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int t = t_start; t < L; ++t) {
                        const uint32_t hd = kh * rep + r;
                        const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                        const int lo = window_radius > 0 ? std::max(0, t - window_radius) : 0;
                        const int hi = window_radius > 0 ? std::min(L - 1, t + window_radius) : (L - 1);
                        const int count = hi - lo + 1;
                        float mx = -3.4e38f;
                        gqa_scores_strided_run_bf16(s0.data(), qh, kp_ptr + static_cast<size_t>(lo) * DH, DH, count, DH, scale, mx, true);
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                        std::fill_n(acc0.data(), DH, 0.0f);
                        if (window_radius <= 0) {
                            gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), vp_ptr, static_cast<int>(n_pairs), DH);
                        } else {
                            gqa_v_accum_window_pair_bf16(acc0.data(), p0_bf.data(), vp_ptr, v_head, DK, lo, hi, DH);
                        }
                        gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                    }
                }
            }
        }
        return;
    }
#endif
    const int chunk = (L <= 4) ? 1 : 16;
    #pragma omp parallel if(static_cast<size_t>(L) * num_heads >= 8) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> acc;
        if (scores.size() < static_cast<size_t>(L)) scores.resize(static_cast<size_t>(L));
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, chunk) collapse(2)
        for (uint32_t hd = 0; hd < num_heads; hd++) {
            for (int t = 0; t < L; t++) {
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                const int lo = window_radius > 0 ? std::max(0, t - window_radius) : 0;
                const int hi = window_radius > 0 ? std::min(L - 1, t + window_radius) : (L - 1);
                const int count = hi - lo + 1;
                const uint16_t* k_base = k + static_cast<size_t>(lo) * DK + static_cast<size_t>(kh) * DH;
                const uint16_t* v_base = v + static_cast<size_t>(lo) * DK + static_cast<size_t>(kh) * DH;

                float mx = -3.4e38f;
                gqa_scores_strided_run(scores.data(), qh, k_base, DK, count, DH, scale, mx, true);
                gqa_softmax_inplace(scores.data(), count, mx);
                std::fill_n(acc.data(), DH, 0.0f);
                gqa_v_accum_strided_run(acc.data(), scores.data(), v_base, DK, count, DH);
                gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc.data(), DH);
            }
        }
    }
}

/// Multi-segment bidirectional MHA over packed strided QKV `[total_seq, stride_qkv]`
/// (`Q` at `+0`, `K` at `+H_real`, `V` at `+2*H_real`) writing `[total_seq, H_pad]` (zeroing `[H_real, H_pad)`).
/// Shared across Qwen3.5-VL, Qwen3.6-MoE, and Qwen4-MoE vision encoders. Uses L2-packed `k_pack`/`v_pair`
/// + 4-query (`DH=64`) / 2-query (`DH=64, 128, 256`) `vdpbf16ps` when available and supports arbitrary `head_dim`
/// (including non-power-of-two vision dims such as 72 or 80).
/// Segmented bidirectional multi-head attention over separate strided `q` (`[*, ldq]`),
/// `k` (`[*, ldk]`), `v` (`[*, ldv]`) BF16 tensors with output `[*, ldo]`.
/// Supports packed 4-query (`DH == 64`) and 2-query (`DH == 64, 128, 256, 512`) AVX-512 BF16
/// `vdpbf16ps` kernels and contiguous-K packing for non-power-of-two vision dims (e.g. `72`, `80`).
FLM_Q4NX_HIDDEN inline void gqa_bidirectional_segmented_strided_host(uint16_t* out,
                                                                     size_t ldo,
                                                                     const uint16_t* q,
                                                                     size_t ldq,
                                                                     const uint16_t* k,
                                                                     size_t ldk,
                                                                     const uint16_t* v,
                                                                     size_t ldv,
                                                                     const int* seg_starts,
                                                                     const int* seg_lens,
                                                                     int num_segs,
                                                                     int num_heads,
                                                                     int head_dim,
                                                                     float scale,
                                                                     bool zero_tail_cols = false) {
    const size_t valid_hidden = static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim);
    if (!out || !q || !k || !v || !seg_starts || !seg_lens || num_segs <= 0 ||
        num_heads <= 0 || head_dim <= 0 ||
        ldo < valid_hidden || ldq < valid_hidden || ldk < valid_hidden || ldv < valid_hidden) {
        return;
    }
    const uint32_t uDH = static_cast<uint32_t>(head_dim);

    struct Task { int s0, len, h; };
    std::vector<Task> tasks;
    tasks.reserve(static_cast<size_t>(num_segs) * static_cast<size_t>(num_heads));
    for (int seg = 0; seg < num_segs; ++seg) {
        const int s0 = seg_starts[seg];
        const int len = seg_lens[seg];
        if (s0 < 0 || len <= 0) continue;
        for (int h = 0; h < num_heads; ++h) {
            tasks.push_back(Task{s0, len, h});
        }
    }
    if (tasks.empty()) return;

    const int threads = host_threads();
    #pragma omp parallel num_threads(threads)
    {
        static thread_local std::vector<uint16_t> k_pack, v_pair, p0_bf, p1_bf, p2_bf, p3_bf;
        static thread_local std::vector<float> s0, s1, s2, s3, acc0, acc1, acc2, acc3;
        if (acc0.size() < uDH) acc0.resize(uDH);
        if (acc1.size() < uDH) acc1.resize(uDH);
        if (acc2.size() < uDH) acc2.resize(uDH);
        if (acc3.size() < uDH) acc3.resize(uDH);

        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
            const int seg0 = tasks[static_cast<size_t>(ti)].s0;
            const int len = tasks[static_cast<size_t>(ti)].len;
            const int h = tasks[static_cast<size_t>(ti)].h;
            const size_t h_off = static_cast<size_t>(h) * uDH;
            const uint16_t* q0 = q + static_cast<size_t>(seg0) * ldq + h_off;
            const uint16_t* k0 = k + static_cast<size_t>(seg0) * ldk + h_off;
            const uint16_t* v0 = v + static_cast<size_t>(seg0) * ldv + h_off;
            uint16_t* o0 = out + static_cast<size_t>(seg0) * ldo + h_off;

#if FLM_Q4NX_HAS_RUNTIME_BF16
            if (host_has_avx512_bf16() && (uDH == 64u || uDH == 128u || uDH == 256u || uDH == 512u) &&
                len >= 16 && len <= 8192) {
                const size_t n_pairs = static_cast<size_t>((len + 1) / 2);
                if (k_pack.size() < static_cast<size_t>(len) * uDH) k_pack.resize(static_cast<size_t>(len) * uDH);
                if (v_pair.size() < n_pairs * 2u * uDH) v_pair.resize(n_pairs * 2u * uDH);
                if (s0.size() < static_cast<size_t>(len)) s0.resize(static_cast<size_t>(len));
                if (s1.size() < static_cast<size_t>(len)) s1.resize(static_cast<size_t>(len));
                if (s2.size() < static_cast<size_t>(len)) s2.resize(static_cast<size_t>(len));
                if (s3.size() < static_cast<size_t>(len)) s3.resize(static_cast<size_t>(len));
                if (p0_bf.size() < static_cast<size_t>(len + 2)) p0_bf.resize(static_cast<size_t>(len + 2));
                if (p1_bf.size() < static_cast<size_t>(len + 2)) p1_bf.resize(static_cast<size_t>(len + 2));
                if (p2_bf.size() < static_cast<size_t>(len + 2)) p2_bf.resize(static_cast<size_t>(len + 2));
                if (p3_bf.size() < static_cast<size_t>(len + 2)) p3_bf.resize(static_cast<size_t>(len + 2));

                for (int j = 0; j < len; ++j) {
                    std::memcpy(k_pack.data() + static_cast<size_t>(j) * uDH,
                                k0 + static_cast<size_t>(j) * ldk, uDH * sizeof(uint16_t));
                }
                gqa_pack_v_pair_bf16(v_pair.data(), v0, ldv, len, uDH);

                int qi = 0;
                if (uDH == 64u) {
                    for (; qi + 4 <= len; qi += 4) {
                        const uint16_t* qh0 = q0 + static_cast<size_t>(qi + 0) * ldq;
                        const uint16_t* qh1 = q0 + static_cast<size_t>(qi + 1) * ldq;
                        const uint16_t* qh2 = q0 + static_cast<size_t>(qi + 2) * ldq;
                        const uint16_t* qh3 = q0 + static_cast<size_t>(qi + 3) * ldq;
                        float mx0 = -3.4e38f, mx1 = -3.4e38f, mx2 = -3.4e38f, mx3 = -3.4e38f;
                        gqa_scores_4q_packed_bf16(s0.data(), s1.data(), s2.data(), s3.data(),
                                                  qh0, qh1, qh2, qh3, k_pack.data(), len, scale,
                                                  mx0, mx1, mx2, mx3);
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), len, mx0);
                        gqa_softmax_to_bf16(p1_bf.data(), s1.data(), len, mx1);
                        gqa_softmax_to_bf16(p2_bf.data(), s2.data(), len, mx2);
                        gqa_softmax_to_bf16(p3_bf.data(), s3.data(), len, mx3);
                        std::fill_n(acc0.data(), 64, 0.0f);
                        std::fill_n(acc1.data(), 64, 0.0f);
                        std::fill_n(acc2.data(), 64, 0.0f);
                        std::fill_n(acc3.data(), 64, 0.0f);
                        gqa_v_accum_4q_pairs_bf16(acc0.data(), acc1.data(), acc2.data(), acc3.data(),
                                                  p0_bf.data(), p1_bf.data(), p2_bf.data(), p3_bf.data(),
                                                  v_pair.data(), static_cast<int>(n_pairs));
                        gqa_store_bf16(o0 + static_cast<size_t>(qi + 0) * ldo, acc0.data(), 64u);
                        gqa_store_bf16(o0 + static_cast<size_t>(qi + 1) * ldo, acc1.data(), 64u);
                        gqa_store_bf16(o0 + static_cast<size_t>(qi + 2) * ldo, acc2.data(), 64u);
                        gqa_store_bf16(o0 + static_cast<size_t>(qi + 3) * ldo, acc3.data(), 64u);
                    }
                }
                for (; qi + 2 <= len; qi += 2) {
                    const uint16_t* qh0 = q0 + static_cast<size_t>(qi + 0) * ldq;
                    const uint16_t* qh1 = q0 + static_cast<size_t>(qi + 1) * ldq;
                    float mx0 = -3.4e38f, mx1 = -3.4e38f;
                    gqa_scores_2q_packed_bf16(s0.data(), s1.data(), qh0, qh1, k_pack.data(), len, uDH, scale, mx0, mx1);
                    gqa_softmax_to_bf16(p0_bf.data(), s0.data(), len, mx0);
                    gqa_softmax_to_bf16(p1_bf.data(), s1.data(), len, mx1);
                    std::fill_n(acc0.data(), uDH, 0.0f);
                    std::fill_n(acc1.data(), uDH, 0.0f);
                    gqa_v_accum_2q_pairs_bf16(acc0.data(), acc1.data(), p0_bf.data(), p1_bf.data(),
                                              v_pair.data(), static_cast<int>(n_pairs), uDH);
                    gqa_store_bf16(o0 + static_cast<size_t>(qi + 0) * ldo, acc0.data(), uDH);
                    gqa_store_bf16(o0 + static_cast<size_t>(qi + 1) * ldo, acc1.data(), uDH);
                }
                for (; qi < len; ++qi) {
                    const uint16_t* qh = q0 + static_cast<size_t>(qi) * ldq;
                    float mx = -3.4e38f;
                    gqa_scores_strided_run_bf16(s0.data(), qh, k_pack.data(), uDH, len, uDH, scale, mx, true);
                    gqa_softmax_to_bf16(p0_bf.data(), s0.data(), len, mx);
                    std::fill_n(acc0.data(), uDH, 0.0f);
                    gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), v_pair.data(), static_cast<int>(n_pairs), uDH);
                    gqa_store_bf16(o0 + static_cast<size_t>(qi) * ldo, acc0.data(), uDH);
                }
                continue;
            }
#endif
            if (s0.size() < static_cast<size_t>(len)) s0.resize(static_cast<size_t>(len));
            const bool pack_k = (len >= 16 && len <= 8192);
            if (pack_k) {
                if (k_pack.size() < static_cast<size_t>(len) * uDH) k_pack.resize(static_cast<size_t>(len) * uDH);
                for (int j = 0; j < len; ++j) {
                    std::memcpy(k_pack.data() + static_cast<size_t>(j) * uDH,
                                k0 + static_cast<size_t>(j) * ldk, uDH * sizeof(uint16_t));
                }
            }
            const uint16_t* k_src = pack_k ? k_pack.data() : k0;
            const size_t k_ld = pack_k ? static_cast<size_t>(uDH) : ldk;
            for (int qi = 0; qi < len; ++qi) {
                const uint16_t* qh = q0 + static_cast<size_t>(qi) * ldq;
                float mx = -3.4e38f;
                gqa_scores_strided_run(s0.data(), qh, k_src, k_ld, len, uDH, scale, mx, true);
                gqa_softmax_inplace(s0.data(), len, mx);
                std::fill_n(acc0.data(), uDH, 0.0f);
                gqa_v_accum_strided_run(acc0.data(), s0.data(), v0, ldv, len, uDH);
                gqa_store_bf16(o0 + static_cast<size_t>(qi) * ldo, acc0.data(), uDH);
            }
        }
    }

    if (zero_tail_cols && ldo > valid_hidden) {
        const size_t tail_bytes = (ldo - valid_hidden) * sizeof(uint16_t);
        for (int seg = 0; seg < num_segs; ++seg) {
            const int s0 = seg_starts[seg];
            const int len = seg_lens[seg];
            if (s0 < 0 || len <= 0) continue;
            for (int r = 0; r < len; ++r) {
                std::memset(out + static_cast<size_t>(s0 + r) * ldo + valid_hidden, 0, tail_bytes);
            }
        }
    }
}

/// Convenience wrapper for fused QKV buffers laid out as `[Q(H_real), K(H_real), V(H_real), ...]`
/// per row with arbitrary `qkv_stride` and `out_stride`.
FLM_Q4NX_HIDDEN inline void gqa_bidirectional_qkv_strided_host(uint16_t* out,
                                                               size_t out_stride,
                                                               const uint16_t* qkv,
                                                               size_t qkv_stride,
                                                               const std::vector<int>& cu_seqlens,
                                                               int num_heads,
                                                               int head_dim,
                                                               int H_real,
                                                               bool zero_tail_cols = false) {
    const int num_segs = static_cast<int>(cu_seqlens.size()) - 1;
    if (!qkv || num_segs <= 0 || num_heads <= 0 || head_dim <= 0 ||
        H_real < num_heads * head_dim || qkv_stride < static_cast<size_t>(3) * static_cast<size_t>(H_real)) {
        return;
    }
    std::vector<int> starts(static_cast<size_t>(num_segs));
    std::vector<int> lens(static_cast<size_t>(num_segs));
    for (int seg = 0; seg < num_segs; ++seg) {
        starts[static_cast<size_t>(seg)] = cu_seqlens[static_cast<size_t>(seg)];
        lens[static_cast<size_t>(seg)] = cu_seqlens[static_cast<size_t>(seg + 1)] - cu_seqlens[static_cast<size_t>(seg)];
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    gqa_bidirectional_segmented_strided_host(
        out, out_stride,
        qkv, qkv_stride,
        qkv + static_cast<size_t>(H_real), qkv_stride,
        qkv + static_cast<size_t>(2) * static_cast<size_t>(H_real), qkv_stride,
        starts.data(), lens.data(), num_segs, num_heads, head_dim, scale, zero_tail_cols);
}

FLM_Q4NX_HIDDEN inline void gqa_bidirectional_qkv_strided_host(uint16_t* out,
                                                               const uint16_t* qkv,
                                                               const std::vector<int>& cu_seqlens,
                                                               int num_heads,
                                                               int head_dim,
                                                               int H_real,
                                                               int H_pad) {
    if (H_pad < H_real) return;
    gqa_bidirectional_qkv_strided_host(
        out, static_cast<size_t>(H_pad),
        qkv, static_cast<size_t>(3) * static_cast<size_t>(H_pad),
        cu_seqlens, num_heads, head_dim, H_real, H_pad > H_real);
}

#if FLM_Q4NX_HAS_RUNTIME_BF16
/// Grouped-Q shared-KV `L = 1` score computation for `NR` query heads (`1 <= NR <= 4`, `DH == 64` or `128`).
/// Reads each strided `K[i]` row once across all `NR` query heads sharing the same KV head.
template <int NR>
FLM_Q4NX_HIDDEN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline void gqa_decode_scores_nq_bf16(float* const dst[NR],
                                      const uint16_t* const qh[NR],
                                      const uint16_t* k_base,
                                      size_t k_stride,
                                      int count,
                                      uint32_t DH,
                                      float scale,
                                      float mx[NR]) {
    static_assert(NR >= 1 && NR <= 4, "NR must be in [1, 4]");
    for (int r = 0; r < NR; ++r) mx[r] = -3.4e38f;
    if (count <= 0) return;
    if (DH == 64) {
        __m512bh q0[NR], q1[NR];
        for (int r = 0; r < NR; ++r) {
            q0[r] = loadu_bf16_512(qh[r] + 0);
            q1[r] = loadu_bf16_512(qh[r] + 32);
        }
        for (int i = 0; i < count; ++i) {
            if (i + 4 < count) {
                _mm_prefetch(reinterpret_cast<const char*>(k_base + static_cast<size_t>(i + 4) * k_stride), _MM_HINT_T0);
            }
            const uint16_t* ki = k_base + static_cast<size_t>(i) * k_stride;
            const __m512bh k0 = loadu_bf16_512(ki + 0);
            const __m512bh k1 = loadu_bf16_512(ki + 32);
            for (int r = 0; r < NR; ++r) {
                __m512 a = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0[r], k0);
                a = _mm512_dpbf16_ps(a, q1[r], k1);
                const float sc = _mm512_reduce_add_ps(a) * scale;
                dst[r][i] = sc;
                if (i == 0 || sc > mx[r]) mx[r] = sc;
            }
        }
    } else if (DH == 128) {
        __m512bh q0[NR], q1[NR], q2[NR], q3[NR];
        for (int r = 0; r < NR; ++r) {
            q0[r] = loadu_bf16_512(qh[r] + 0);
            q1[r] = loadu_bf16_512(qh[r] + 32);
            q2[r] = loadu_bf16_512(qh[r] + 64);
            q3[r] = loadu_bf16_512(qh[r] + 96);
        }
        for (int i = 0; i < count; ++i) {
            if (i + 4 < count) {
                const char* pf = reinterpret_cast<const char*>(k_base + static_cast<size_t>(i + 4) * k_stride);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 128, _MM_HINT_T0);
            }
            const uint16_t* ki = k_base + static_cast<size_t>(i) * k_stride;
            const __m512bh k0 = loadu_bf16_512(ki + 0);
            const __m512bh k1 = loadu_bf16_512(ki + 32);
            const __m512bh k2 = loadu_bf16_512(ki + 64);
            const __m512bh k3 = loadu_bf16_512(ki + 96);
            for (int r = 0; r < NR; ++r) {
                __m512 a = _mm512_dpbf16_ps(_mm512_setzero_ps(), q0[r], k0);
                a = _mm512_dpbf16_ps(a, q1[r], k1);
                a = _mm512_dpbf16_ps(a, q2[r], k2);
                a = _mm512_dpbf16_ps(a, q3[r], k3);
                const float sc = _mm512_reduce_add_ps(a) * scale;
                dst[r][i] = sc;
                if (i == 0 || sc > mx[r]) mx[r] = sc;
            }
        }
    } else if (DH == 256) {
        for (int i = 0; i < count; ++i) {
            if (i + 4 < count) {
                const char* pf = reinterpret_cast<const char*>(k_base + static_cast<size_t>(i + 4) * k_stride);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 128, _MM_HINT_T0);
                _mm_prefetch(pf + 256, _MM_HINT_T0);
                _mm_prefetch(pf + 384, _MM_HINT_T0);
            }
            const uint16_t* ki = k_base + static_cast<size_t>(i) * k_stride;
            __m512 acc[NR];
            for (int r = 0; r < NR; ++r) acc[r] = _mm512_setzero_ps();
            for (int off = 0; off < 256; off += 128) {
                const __m512bh k0 = loadu_bf16_512(ki + off + 0);
                const __m512bh k1 = loadu_bf16_512(ki + off + 32);
                const __m512bh k2 = loadu_bf16_512(ki + off + 64);
                const __m512bh k3 = loadu_bf16_512(ki + off + 96);
                for (int r = 0; r < NR; ++r) {
                    acc[r] = _mm512_dpbf16_ps(acc[r], loadu_bf16_512(qh[r] + off + 0),  k0);
                    acc[r] = _mm512_dpbf16_ps(acc[r], loadu_bf16_512(qh[r] + off + 32), k1);
                    acc[r] = _mm512_dpbf16_ps(acc[r], loadu_bf16_512(qh[r] + off + 64), k2);
                    acc[r] = _mm512_dpbf16_ps(acc[r], loadu_bf16_512(qh[r] + off + 96), k3);
                }
            }
            for (int r = 0; r < NR; ++r) {
                const float sc = _mm512_reduce_add_ps(acc[r]) * scale;
                dst[r][i] = sc;
                if (i == 0 || sc > mx[r]) mx[r] = sc;
            }
        }
    }
}

/// Unnormalized exp(scores[i] - mx) in-place, returning the sum for online-softmax split-K merging.
FLM_Q4NX_HIDDEN inline float gqa_exp_sum_inplace(float* scores, int count, float mx) {
    if (count <= 0) return 0.0f;
    float sum = 0.0f;
    int i = 0;
#if FLM_Q4NX_HAS_AVX512
    const __m512 mx_v = _mm512_set1_ps(mx);
    __m512 sum_v = _mm512_setzero_ps();
    for (; i + 16 <= count; i += 16) {
        __m512 e = exp_ps_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + i), mx_v));
        _mm512_storeu_ps(scores + i, e);
        sum_v = _mm512_add_ps(sum_v, e);
    }
    sum = _mm512_reduce_add_ps(sum_v);
#endif
    for (; i < count; ++i) {
        const float e = std::exp(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    return sum;
}

/// Grouped-Q shared-KV `L = 1` P*V accumulation for `NR` query heads (`1 <= NR <= 4`, `DH == 64` or `128`).
/// Blocks keys in L2-resident strips of 256 and reads each strided `V[i]` row once across all `NR` heads.
template <int NR>
FLM_Q4NX_HIDDEN inline void gqa_decode_v_accum_nq_f32(float* const acc[NR],
                                                      const float* const probs[NR],
                                                      const uint16_t* v_base,
                                                      size_t v_stride,
                                                      int count,
                                                      uint32_t DH) {
    static_assert(NR >= 1 && NR <= 4, "NR must be in [1, 4]");
    if (count <= 0) return;
    constexpr int kStrip = 256;
    for (int i0 = 0; i0 < count; i0 += kStrip) {
        const int i1 = (i0 + kStrip < count) ? (i0 + kStrip) : count;
        for (uint32_t d_off = 0; d_off < DH; d_off += 64u) {
            __m512 a0[NR], a1[NR], a2[NR], a3[NR];
            for (int r = 0; r < NR; ++r) {
                a0[r] = _mm512_loadu_ps(acc[r] + d_off + 0);
                a1[r] = _mm512_loadu_ps(acc[r] + d_off + 16);
                a2[r] = _mm512_loadu_ps(acc[r] + d_off + 32);
                a3[r] = _mm512_loadu_ps(acc[r] + d_off + 48);
            }
            for (int i = i0; i < i1; ++i) {
                if (i + 4 < i1) {
                    _mm_prefetch(reinterpret_cast<const char*>(
                        v_base + static_cast<size_t>(i + 4) * v_stride + d_off), _MM_HINT_T0);
                }
                float psum = 0.0f;
                for (int r = 0; r < NR; ++r) psum += probs[r][i];
                if (psum == 0.0f) continue;
                const uint16_t* vi = v_base + static_cast<size_t>(i) * v_stride + d_off;
                const __m512 v0 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 0)));
                const __m512 v1 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 16)));
                const __m512 v2 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 32)));
                const __m512 v3 = bf16_to_f32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vi + 48)));
                for (int r = 0; r < NR; ++r) {
                    const float p = probs[r][i];
                    if (p == 0.0f) continue;
                    const __m512 pv = _mm512_set1_ps(p);
                    a0[r] = _mm512_fmadd_ps(pv, v0, a0[r]);
                    a1[r] = _mm512_fmadd_ps(pv, v1, a1[r]);
                    a2[r] = _mm512_fmadd_ps(pv, v2, a2[r]);
                    a3[r] = _mm512_fmadd_ps(pv, v3, a3[r]);
                }
            }
            for (int r = 0; r < NR; ++r) {
                _mm512_storeu_ps(acc[r] + d_off + 0,  a0[r]);
                _mm512_storeu_ps(acc[r] + d_off + 16, a1[r]);
                _mm512_storeu_ps(acc[r] + d_off + 32, a2[r]);
                _mm512_storeu_ps(acc[r] + d_off + 48, a3[r]);
            }
        }
    }
}

/// Store one head output vector (optionally multiplied by per-head BF16 gate with LFM3 intermediate BF16 rounding).
FLM_Q4NX_HIDDEN inline void gqa_store_maybe_gated_bf16(uint16_t* dst, const float* acc, uint32_t DH, const uint16_t* gate_ptr) {
    if (!gate_ptr) {
        gqa_store_bf16(dst, acc, DH);
        return;
    }
    const float g = bf2f(*gate_ptr);
    uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
    const __m512 gv = _mm512_set1_ps(g);
    for (; d + 16u <= DH; d += 16u) {
        const __m512 abf = bf16_to_f32_512(f2bf_512(_mm512_loadu_ps(acc + d)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + d), f2bf_512(_mm512_mul_ps(abf, gv)));
    }
#endif
    for (; d < DH; ++d) {
        dst[d] = f2bf(bf2f(f2bf(acc[d])) * g);
    }
}

/// Grouped-Q shared-KV split-K `L = 1` decode attention over arbitrary strided KV heads (`DH == 64`, `128`, or `256`).
/// Cuts KV-cache memory traffic by up to `min(rep, 4)`x while keeping all `host_threads()` cores saturated via split-K.
FLM_Q4NX_HIDDEN inline bool gqa_decode_grouped_strided_host(uint16_t* out,
                                                            const uint16_t* q,
                                                            const uint16_t* const* k_heads,
                                                            const uint16_t* const* v_heads,
                                                            size_t kv_stride,
                                                            int count,
                                                            uint32_t num_heads,
                                                            uint32_t num_kv_heads,
                                                            uint32_t DH,
                                                            float scale,
                                                            const uint16_t* gate = nullptr) {
    if (!host_has_avx512_bf16() || !out || !q || !k_heads || !v_heads ||
        count < 64 || (DH != 64u && DH != 128u && DH != 256u) ||
        num_kv_heads == 0u || num_heads < num_kv_heads || (num_heads % num_kv_heads) != 0u) {
        return false;
    }
    const uint32_t rep = num_heads / num_kv_heads;
    if (rep < 2u) return false;

    const int nthr = host_threads();
    const int max_splits = (count >= 512) ? 8 : 4;
    const int splits = (count >= 256 && static_cast<int>(num_kv_heads) < nthr)
        ? std::min(max_splits, (nthr + static_cast<int>(num_kv_heads) - 1) / static_cast<int>(num_kv_heads))
        : 1;

    auto run_group = [&](int nr, const uint16_t* q_grp, const uint16_t* k_ptr, const uint16_t* v_ptr,
                         int len, float* s_buf, size_t s_stride, float* acc_out, size_t acc_stride,
                         float* mx_out, float* sum_out, bool normalize_now) {
        float* ds[4] = { s_buf, s_buf + s_stride, s_buf + 2 * s_stride, s_buf + 3 * s_stride };
        const float* ps[4] = { ds[0], ds[1], ds[2], ds[3] };
        const uint16_t* qs[4] = {
            q_grp,
            q_grp + (nr > 1 ? DH : 0),
            q_grp + (nr > 2 ? 2u * DH : 0),
            q_grp + (nr > 3 ? 3u * DH : 0)
        };
        float* ac[4] = {
            acc_out,
            acc_out + (nr > 1 ? acc_stride : 0),
            acc_out + (nr > 2 ? 2u * acc_stride : 0),
            acc_out + (nr > 3 ? 3u * acc_stride : 0)
        };
        float lmx[4] = { -3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f };
        switch (nr) {
            case 4: gqa_decode_scores_nq_bf16<4>(ds, qs, k_ptr, kv_stride, len, DH, scale, lmx); break;
            case 3: gqa_decode_scores_nq_bf16<3>(ds, qs, k_ptr, kv_stride, len, DH, scale, lmx); break;
            case 2: gqa_decode_scores_nq_bf16<2>(ds, qs, k_ptr, kv_stride, len, DH, scale, lmx); break;
            default: gqa_decode_scores_nq_bf16<1>(ds, qs, k_ptr, kv_stride, len, DH, scale, lmx); break;
        }
        for (int r = 0; r < nr; ++r) {
            std::fill_n(ac[r], DH, 0.0f);
            if (normalize_now) {
                gqa_softmax_inplace(ds[r], len, lmx[r]);
            } else {
                mx_out[r] = lmx[r];
                sum_out[r] = gqa_exp_sum_inplace(ds[r], len, lmx[r]);
            }
        }
        switch (nr) {
            case 4: gqa_decode_v_accum_nq_f32<4>(ac, ps, v_ptr, kv_stride, len, DH); break;
            case 3: gqa_decode_v_accum_nq_f32<3>(ac, ps, v_ptr, kv_stride, len, DH); break;
            case 2: gqa_decode_v_accum_nq_f32<2>(ac, ps, v_ptr, kv_stride, len, DH); break;
            default: gqa_decode_v_accum_nq_f32<1>(ac, ps, v_ptr, kv_stride, len, DH); break;
        }
    };

    if (splits == 1) {
        const bool use_omp = (static_cast<size_t>(num_heads) * static_cast<size_t>(count)) >= 1024u;
        #pragma omp parallel if(use_omp) num_threads(nthr)
        {
            static thread_local std::vector<float> s_buf;
            static thread_local std::vector<float> acc_buf;
            const size_t s_stride = (static_cast<size_t>(count) + 15u) & ~size_t(15u);
            if (s_buf.size() < 4u * s_stride) s_buf.resize(4u * s_stride);
            if (acc_buf.size() < 4u * DH) acc_buf.resize(4u * DH);
            #pragma omp for schedule(static)
            for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
                const uint16_t* k_ptr = k_heads[kh];
                const uint16_t* v_ptr = v_heads[kh];
                for (uint32_t r0 = 0; r0 < rep; r0 += 4u) {
                    const int nr = static_cast<int>(std::min<uint32_t>(4u, rep - r0));
                    const uint32_t hd0 = kh * rep + r0;
                    run_group(nr, q + static_cast<size_t>(hd0) * DH, k_ptr, v_ptr, count,
                              s_buf.data(), s_stride, acc_buf.data(), DH, nullptr, nullptr, true);
                    for (int r = 0; r < nr; ++r) {
                        const uint32_t hd = hd0 + static_cast<uint32_t>(r);
                        gqa_store_maybe_gated_bf16(out + static_cast<size_t>(hd) * DH,
                                                   acc_buf.data() + static_cast<size_t>(r) * DH,
                                                   DH, gate ? (gate + hd) : nullptr);
                    }
                }
            }
        }
        return true;
    }

    // Split-K path: `num_kv_heads * splits` parallel tasks across `nthr` cores, followed by exact FP32 LSE merge.
    const size_t total_slots = static_cast<size_t>(num_heads) * static_cast<size_t>(splits);
    static thread_local std::vector<float> split_mx;
    static thread_local std::vector<float> split_sum;
    static thread_local std::vector<float> split_acc;
    if (split_mx.size() < total_slots) split_mx.resize(total_slots);
    if (split_sum.size() < total_slots) split_sum.resize(total_slots);
    if (split_acc.size() < total_slots * DH) split_acc.resize(total_slots * DH);
    float* const smx_ptr = split_mx.data();
    float* const ssum_ptr = split_sum.data();
    float* const sacc_ptr = split_acc.data();
    const int max_len = (count + splits - 1) / splits;
    const size_t s_stride = (static_cast<size_t>(max_len) + 15u) & ~size_t(15u);
    const int n_tasks = static_cast<int>(num_kv_heads) * splits;

    #pragma omp parallel num_threads(nthr)
    {
        static thread_local std::vector<float> s_buf;
        static thread_local std::vector<float> acc_tmp;
        if (s_buf.size() < 4u * s_stride) s_buf.resize(4u * s_stride);
        if (acc_tmp.size() < 4u * DH) acc_tmp.resize(4u * DH);
        #pragma omp for schedule(static)
        for (int task = 0; task < n_tasks; ++task) {
            const uint32_t kh = static_cast<uint32_t>(task / splits);
            const int s = task % splits;
            const int j0 = (count * s) / splits;
            const int j1 = (count * (s + 1)) / splits;
            const int len = j1 - j0;
            if (len <= 0) {
                for (uint32_t r = 0; r < rep; ++r) {
                    const size_t slot = static_cast<size_t>(kh * rep + r) * static_cast<size_t>(splits) + static_cast<size_t>(s);
                    smx_ptr[slot] = -3.4e38f;
                    ssum_ptr[slot] = 0.0f;
                    std::fill_n(sacc_ptr + slot * DH, DH, 0.0f);
                }
                continue;
            }
            const uint16_t* k_ptr = k_heads[kh] + static_cast<size_t>(j0) * kv_stride;
            const uint16_t* v_ptr = v_heads[kh] + static_cast<size_t>(j0) * kv_stride;
            for (uint32_t r0 = 0; r0 < rep; r0 += 4u) {
                const int nr = static_cast<int>(std::min<uint32_t>(4u, rep - r0));
                const uint32_t hd0 = kh * rep + r0;
                float lmx[4], lsum[4];
                run_group(nr, q + static_cast<size_t>(hd0) * DH, k_ptr, v_ptr, len,
                          s_buf.data(), s_stride, acc_tmp.data(), DH, lmx, lsum, false);
                for (int r = 0; r < nr; ++r) {
                    const size_t slot = static_cast<size_t>(hd0 + static_cast<uint32_t>(r)) * static_cast<size_t>(splits) + static_cast<size_t>(s);
                    smx_ptr[slot] = lmx[r];
                    ssum_ptr[slot] = lsum[r];
                    std::memcpy(sacc_ptr + slot * DH, acc_tmp.data() + static_cast<size_t>(r) * DH, DH * sizeof(float));
                }
            }
        }
    }

    float merged[256];
    for (uint32_t hd = 0; hd < num_heads; ++hd) {
        const size_t base = static_cast<size_t>(hd) * static_cast<size_t>(splits);
        float g_mx = -3.4e38f;
        for (int s = 0; s < splits; ++s) {
            if (ssum_ptr[base + static_cast<size_t>(s)] > 0.0f && smx_ptr[base + static_cast<size_t>(s)] > g_mx) {
                g_mx = smx_ptr[base + static_cast<size_t>(s)];
            }
        }
        float g_sum = 0.0f;
        std::fill_n(merged, DH, 0.0f);
        for (int s = 0; s < splits; ++s) {
            const size_t slot = base + static_cast<size_t>(s);
            if (ssum_ptr[slot] <= 0.0f) continue;
            const float w = std::exp(smx_ptr[slot] - g_mx);
            g_sum += ssum_ptr[slot] * w;
            const float* sa = sacc_ptr + slot * DH;
            uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
            const __m512 wv = _mm512_set1_ps(w);
            for (; d + 16u <= DH; d += 16u) {
                _mm512_storeu_ps(merged + d, _mm512_fmadd_ps(wv, _mm512_loadu_ps(sa + d), _mm512_loadu_ps(merged + d)));
            }
#endif
            for (; d < DH; ++d) merged[d] += sa[d] * w;
        }
        const float inv = g_sum > 0.0f ? (1.0f / g_sum) : 0.0f;
        uint32_t d = 0;
#if FLM_Q4NX_HAS_AVX512
        const __m512 iv = _mm512_set1_ps(inv);
        for (; d + 16u <= DH; d += 16u) {
            _mm512_storeu_ps(merged + d, _mm512_mul_ps(_mm512_loadu_ps(merged + d), iv));
        }
#endif
        for (; d < DH; ++d) merged[d] *= inv;
        gqa_store_maybe_gated_bf16(out + static_cast<size_t>(hd) * DH, merged, DH, gate ? (gate + hd) : nullptr);
    }
    return true;
}
#endif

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
    const size_t kv_stride = static_cast<size_t>(num_kv_heads / 2) * DH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    const size_t score_cap = static_cast<size_t>(static_cast<int64_t>(pos0) + static_cast<int64_t>(n));
#if FLM_Q4NX_HAS_RUNTIME_BF16
    if (n == 1 && score_cap >= 64u && num_kv_heads <= 64u && host_has_avx512_bf16() &&
        (DH == 64u || DH == 128u || DH == 256u)) {
        const uint16_t* k_heads[64];
        const uint16_t* v_heads[64];
        for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            k_heads[kh] = kv + striped_kv_index(false, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
            v_heads[kh] = kv + striped_kv_index(true, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
        }
        if (gqa_decode_grouped_strided_host(out, q, k_heads, v_heads, kv_stride,
                                            static_cast<int>(score_cap), num_heads, num_kv_heads, DH, scale)) {
            return;
        }
    }
    if (host_has_avx512_bf16() && (DH == 64 || DH == 128 || DH == 256) &&
        n >= 16 && score_cap <= 8192) {
        const int total_keys = static_cast<int>(score_cap);
        const size_t n_pairs = static_cast<size_t>((total_keys + 1) / 2);
        const int nthr = host_threads();
        if (static_cast<int>(num_kv_heads) >= nthr) {
            #pragma omp parallel num_threads(nthr)
            {
                static thread_local std::vector<uint16_t> k_pack, v_pair, p0_bf, p1_bf, p2_bf, p3_bf;
                static thread_local std::vector<float> s0, s1, s2, s3, acc0, acc1, acc2, acc3;
                if (k_pack.size() < score_cap * DH) k_pack.resize(score_cap * DH);
                if (v_pair.size() < n_pairs * 2u * DH) v_pair.resize(n_pairs * 2u * DH);
                if (p0_bf.size() < score_cap + 4) p0_bf.resize(score_cap + 4);
                if (p1_bf.size() < score_cap + 4) p1_bf.resize(score_cap + 4);
                if (p2_bf.size() < score_cap + 4) p2_bf.resize(score_cap + 4);
                if (p3_bf.size() < score_cap + 4) p3_bf.resize(score_cap + 4);
                if (s0.size() < score_cap) s0.resize(score_cap);
                if (s1.size() < score_cap) s1.resize(score_cap);
                if (s2.size() < score_cap) s2.resize(score_cap);
                if (s3.size() < score_cap) s3.resize(score_cap);
                if (acc0.size() < DH) acc0.resize(DH);
                if (acc1.size() < DH) acc1.resize(DH);
                if (acc2.size() < DH) acc2.resize(DH);
                if (acc3.size() < DH) acc3.resize(DH);

                #pragma omp for schedule(dynamic, 1)
                for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
                    const uint16_t* k_base = kv + striped_kv_index(false, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    const uint16_t* v_base = kv + striped_kv_index(true, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    for (int j = 0; j < total_keys; ++j) {
                        std::memcpy(k_pack.data() + static_cast<size_t>(j) * DH,
                                    k_base + static_cast<size_t>(j) * kv_stride, DH * sizeof(uint16_t));
                    }
                    gqa_pack_v_pair_bf16(v_pair.data(), v_base, kv_stride, total_keys, DH);

                    for (uint32_t r = 0; r < rep; ++r) {
                        const uint32_t hd = kh * rep + r;
                        int t = 0;
                        if (DH == 64) {
                            for (; t + 4 <= n; t += 4) {
                                gqa_causal_4q_dh64_step(out, q, DQ, hd, t, pos0, k_pack.data(), v_pair.data(), scale,
                                                        s0.data(), s1.data(), s2.data(), s3.data(),
                                                        p0_bf.data(), p1_bf.data(), p2_bf.data(), p3_bf.data(),
                                                        acc0.data(), acc1.data(), acc2.data(), acc3.data());
                            }
                        }
                        if (DH == 64 || DH == 128 || DH == 256) {
                            for (; t + 2 <= n; t += 2) {
                                const int c0 = pos0 + t + 1;
                                const int c1 = c0 + 1;
                                const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                                const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                                float mx0 = -3.4e38f, mx1 = -3.4e38f;
                                gqa_scores_2q_packed_bf16(s0.data(), s1.data(), qh0, qh1, k_pack.data(), c0, DH, scale, mx0, mx1);
                                const float sc_extra = bf16_dot_bf16_f32_avx512bf16(qh1, k_pack.data() + static_cast<size_t>(c0) * DH, static_cast<int>(DH)) * scale;
                                s1[c0] = sc_extra;
                                if (sc_extra > mx1) mx1 = sc_extra;
                                gqa_softmax_to_bf16(p0_bf.data(), s0.data(), c0, mx0);
                                p0_bf[c0] = 0;
                                if (c1 & 1) p0_bf[c1] = 0;
                                gqa_softmax_to_bf16(p1_bf.data(), s1.data(), c1, mx1);
                                std::fill_n(acc0.data(), DH, 0.0f);
                                std::fill_n(acc1.data(), DH, 0.0f);
                                gqa_v_accum_2q_pairs_bf16(acc0.data(), acc1.data(), p0_bf.data(), p1_bf.data(),
                                                          v_pair.data(), (c1 + 1) / 2, DH);
                                gqa_store_bf16(out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                                gqa_store_bf16(out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH, acc1.data(), DH);
                            }
                        }
                        for (; t < n; ++t) {
                            const int count = pos0 + t + 1;
                            const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                            float mx = -3.4e38f;
                            gqa_scores_strided_run_bf16(s0.data(), qh, k_pack.data(), DH, count, DH, scale, mx, true);
                            gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), v_pair.data(), (count + 1) / 2, DH);
                            gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                        }
                    }
                }
            }
            return;
        }
        // Few KV heads relative to CPU cores (e.g. 12/16-core Ryzen AI CPUs or nkv=4): pack each KV head
        // in parallel across `nthr`, then distribute `(r, tb)` across all cores.
        static thread_local std::vector<uint16_t> shared_k_pack;
        static thread_local std::vector<uint16_t> shared_v_pair;
        if (shared_k_pack.size() < score_cap * DH) shared_k_pack.resize(score_cap * DH);
        if (shared_v_pair.size() < n_pairs * 2u * DH) shared_v_pair.resize(n_pairs * 2u * DH);
        uint16_t* const kp_dst = shared_k_pack.data();
        uint16_t* const vp_dst = shared_v_pair.data();
        const int n_full_pairs = total_keys / 2;
        const int n_t4 = (DH == 64) ? (n / 4) : 0;
        const int t_after4 = n_t4 * 4;
        const int n_t2 = (DH == 64 || DH == 128 || DH == 256) ? ((n - t_after4) / 2) : 0;
        const int t_start = t_after4 + n_t2 * 2;
        for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            const uint16_t* k_base = kv + striped_kv_index(false, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
            const uint16_t* v_base = kv + striped_kv_index(true, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
            #pragma omp parallel num_threads(nthr)
            {
                #pragma omp for schedule(static) nowait
                for (int j = 0; j < total_keys; ++j) {
                    std::memcpy(kp_dst + static_cast<size_t>(j) * DH,
                                k_base + static_cast<size_t>(j) * kv_stride, DH * sizeof(uint16_t));
                }
                #pragma omp for schedule(static)
                for (int p = 0; p < n_full_pairs; ++p) {
                    gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * DH),
                                         v_base + static_cast<size_t>(2 * p) * kv_stride, kv_stride, 2, DH);
                }
                #pragma omp single
                {
                    if (total_keys & 1) {
                        gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(n_full_pairs) * (2u * DH),
                                             v_base + static_cast<size_t>(total_keys - 1) * kv_stride, kv_stride, 1, DH);
                    }
                }
                static thread_local std::vector<float> s0, s1, s2, s3, acc0, acc1, acc2, acc3;
                static thread_local std::vector<uint16_t> p0_bf, p1_bf, p2_bf, p3_bf;
                if (s0.size() < score_cap) s0.resize(score_cap);
                if (s1.size() < score_cap) s1.resize(score_cap);
                if (s2.size() < score_cap) s2.resize(score_cap);
                if (s3.size() < score_cap) s3.resize(score_cap);
                if (p0_bf.size() < score_cap + 4) p0_bf.resize(score_cap + 4);
                if (p1_bf.size() < score_cap + 4) p1_bf.resize(score_cap + 4);
                if (p2_bf.size() < score_cap + 4) p2_bf.resize(score_cap + 4);
                if (p3_bf.size() < score_cap + 4) p3_bf.resize(score_cap + 4);
                if (acc0.size() < DH) acc0.resize(DH);
                if (acc1.size() < DH) acc1.resize(DH);
                if (acc2.size() < DH) acc2.resize(DH);
                if (acc3.size() < DH) acc3.resize(DH);
                #pragma omp for schedule(dynamic, 4) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t4; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        gqa_causal_4q_dh64_step(out, q, DQ, hd, tb * 4, pos0, kp_dst, vp_dst, scale,
                                                s0.data(), s1.data(), s2.data(), s3.data(),
                                                p0_bf.data(), p1_bf.data(), p2_bf.data(), p3_bf.data(),
                                                acc0.data(), acc1.data(), acc2.data(), acc3.data());
                    }
                }
                #pragma omp for schedule(dynamic, 4) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t2; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        const int t = t_after4 + tb * 2;
                        const int c0 = pos0 + t + 1;
                        const int c1 = c0 + 1;
                        const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                        const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                        float mx0 = -3.4e38f, mx1 = -3.4e38f;
                        gqa_scores_2q_packed_bf16(s0.data(), s1.data(), qh0, qh1, kp_dst, c0, DH, scale, mx0, mx1);
                        const float sc_extra = bf16_dot_bf16_f32_avx512bf16(qh1, kp_dst + static_cast<size_t>(c0) * DH, static_cast<int>(DH)) * scale;
                        s1[c0] = sc_extra;
                        if (sc_extra > mx1) mx1 = sc_extra;
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), c0, mx0);
                        p0_bf[c0] = 0;
                        if (c1 & 1) p0_bf[c1] = 0;
                        gqa_softmax_to_bf16(p1_bf.data(), s1.data(), c1, mx1);
                        std::fill_n(acc0.data(), DH, 0.0f);
                        std::fill_n(acc1.data(), DH, 0.0f);
                        gqa_v_accum_2q_pairs_bf16(acc0.data(), acc1.data(), p0_bf.data(), p1_bf.data(),
                                                  vp_dst, (c1 + 1) / 2, DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH, acc1.data(), DH);
                    }
                }
                #pragma omp for schedule(dynamic, 8) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int t = t_start; t < n; ++t) {
                        const uint32_t hd = kh * rep + r;
                        const int count = pos0 + t + 1;
                        const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                        float mx = -3.4e38f;
                        gqa_scores_strided_run_bf16(s0.data(), qh, kp_dst, DH, count, DH, scale, mx, true);
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                        std::fill_n(acc0.data(), DH, 0.0f);
                        gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), vp_dst, (count + 1) / 2, DH);
                        gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                    }
                }
            }
        }
        return;
    }
#endif
    const bool use_omp = (static_cast<size_t>(n) * num_heads * score_cap) >= 1024;
    const int chunk = (n == 1) ? 1 : 8;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> acc;
        if (scores.size() < score_cap) scores.resize(score_cap);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, chunk) collapse(2)
        for (uint32_t hd = 0; hd < num_heads; hd++) {
            for (int t = 0; t < n; t++) {
                const int count = pos0 + t + 1;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                const uint16_t* k_base = kv + striped_kv_index(false, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                const uint16_t* v_base = kv + striped_kv_index(true, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);

                float mx = -3.4e38f;
                gqa_scores_strided_run(scores.data(), qh, k_base, kv_stride, count, DH, scale, mx, true);
                gqa_softmax_inplace(scores.data(), count, mx);
                std::fill_n(acc.data(), DH, 0.0f);
                gqa_v_accum_strided_run(acc.data(), scores.data(), v_base, kv_stride, count, DH);
                gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc.data(), DH);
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
    const size_t kv_stride = static_cast<size_t>(num_kv_heads / 2) * DH;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DH));
    const size_t score_cap = static_cast<size_t>(static_cast<int64_t>(prefix_len) + static_cast<int64_t>(seg_len));
#if FLM_Q4NX_HAS_RUNTIME_BF16
    if (host_has_avx512_bf16() && (DH == 64 || DH == 128 || DH == 256) &&
        seg_len >= 16 && score_cap <= 8192) {
        const int total_keys = static_cast<int>(score_cap);
        const size_t n_pairs = static_cast<size_t>((total_keys + 1) / 2);
        const int nthr = host_threads();
        static thread_local std::vector<uint16_t> shared_k_pack;
        static thread_local std::vector<uint16_t> shared_v_pair;
        if (shared_k_pack.size() < score_cap * DH) shared_k_pack.resize(score_cap * DH);
        if (shared_v_pair.size() < n_pairs * 2u * DH) shared_v_pair.resize(n_pairs * 2u * DH);
        uint16_t* const kp_dst = shared_k_pack.data();
        uint16_t* const vp_dst = shared_v_pair.data();
        const int n_full_pairs = total_keys / 2;
        const int n_t4 = (DH == 64) ? (seg_len / 4) : 0;
        const int t_after4 = n_t4 * 4;
        const int n_t2 = (seg_len - t_after4) / 2;
        const int t_start = t_after4 + n_t2 * 2;
        uint16_t* const out_seg = out + static_cast<size_t>(seg_row0) * DQ;
        const uint16_t* const q_seg = q + static_cast<size_t>(seg_row0) * DQ;
        for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            const uint16_t* kp_base = (prefix_len > 0)
                ? (kv_prefix + striped_kv_index(false, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off))
                : nullptr;
            const uint16_t* vp_base = (prefix_len > 0)
                ? (kv_prefix + striped_kv_index(true, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off))
                : nullptr;
            const uint16_t* ks_base = k_seg + static_cast<size_t>(seg_row0) * DK + static_cast<size_t>(kh) * DH;
            const uint16_t* vs_base = v_seg + static_cast<size_t>(seg_row0) * DK + static_cast<size_t>(kh) * DH;
            auto k_src_row = [&](int j) -> const uint16_t* {
                return (j < prefix_len)
                    ? (kp_base + static_cast<size_t>(j) * kv_stride)
                    : (ks_base + static_cast<size_t>(j - prefix_len) * DK);
            };
            auto v_src_row = [&](int j) -> const uint16_t* {
                return (j < prefix_len)
                    ? (vp_base + static_cast<size_t>(j) * kv_stride)
                    : (vs_base + static_cast<size_t>(j - prefix_len) * DK);
            };
            #pragma omp parallel num_threads(nthr)
            {
                #pragma omp for schedule(static) nowait
                for (int j = 0; j < total_keys; ++j) {
                    std::memcpy(kp_dst + static_cast<size_t>(j) * DH, k_src_row(j), DH * sizeof(uint16_t));
                }
                #pragma omp for schedule(static)
                for (int p = 0; p < n_full_pairs; ++p) {
                    const int j0 = 2 * p;
                    const int j1 = j0 + 1;
                    if (j1 < prefix_len) {
                        gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * DH),
                                             vp_base + static_cast<size_t>(j0) * kv_stride, kv_stride, 2, DH);
                    } else if (j0 >= prefix_len) {
                        gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * DH),
                                             vs_base + static_cast<size_t>(j0 - prefix_len) * DK, DK, 2, DH);
                    } else {
                        uint16_t tmp[2 * 256];
                        std::memcpy(tmp, v_src_row(j0), DH * sizeof(uint16_t));
                        std::memcpy(tmp + DH, v_src_row(j1), DH * sizeof(uint16_t));
                        gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * DH), tmp, DH, 2, DH);
                    }
                }
                #pragma omp single
                {
                    if (total_keys & 1) {
                        const int j_last = total_keys - 1;
                        const size_t stride = (j_last < prefix_len) ? kv_stride : DK;
                        gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(n_full_pairs) * (2u * DH),
                                             v_src_row(j_last), stride, 1, DH);
                    }
                }
                static thread_local std::vector<float> s0, s1, s2, s3, acc0, acc1, acc2, acc3;
                static thread_local std::vector<uint16_t> p0_bf, p1_bf, p2_bf, p3_bf;
                if (s0.size() < score_cap) s0.resize(score_cap);
                if (s1.size() < score_cap) s1.resize(score_cap);
                if (s2.size() < score_cap) s2.resize(score_cap);
                if (s3.size() < score_cap) s3.resize(score_cap);
                if (p0_bf.size() < score_cap + 4) p0_bf.resize(score_cap + 4);
                if (p1_bf.size() < score_cap + 4) p1_bf.resize(score_cap + 4);
                if (p2_bf.size() < score_cap + 4) p2_bf.resize(score_cap + 4);
                if (p3_bf.size() < score_cap + 4) p3_bf.resize(score_cap + 4);
                if (acc0.size() < DH) acc0.resize(DH);
                if (acc1.size() < DH) acc1.resize(DH);
                if (acc2.size() < DH) acc2.resize(DH);
                if (acc3.size() < DH) acc3.resize(DH);
                #pragma omp for schedule(dynamic, 4) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t4; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        gqa_causal_4q_dh64_step(out_seg, q_seg, DQ, hd, tb * 4, prefix_len, kp_dst, vp_dst, scale,
                                                s0.data(), s1.data(), s2.data(), s3.data(),
                                                p0_bf.data(), p1_bf.data(), p2_bf.data(), p3_bf.data(),
                                                acc0.data(), acc1.data(), acc2.data(), acc3.data());
                    }
                }
                #pragma omp for schedule(dynamic, 4) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t2; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        const int t = t_after4 + tb * 2;
                        const int c0 = prefix_len + t + 1;
                        const int c1 = c0 + 1;
                        const uint16_t* qh0 = q_seg + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                        const uint16_t* qh1 = q_seg + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                        float mx0 = -3.4e38f, mx1 = -3.4e38f;
                        gqa_scores_2q_packed_bf16(s0.data(), s1.data(), qh0, qh1, kp_dst, c0, DH, scale, mx0, mx1);
                        const float sc_extra = bf16_dot_bf16_f32_avx512bf16(
                            qh1, kp_dst + static_cast<size_t>(c0) * DH, static_cast<int>(DH)) * scale;
                        s1[c0] = sc_extra;
                        if (sc_extra > mx1) mx1 = sc_extra;
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), c0, mx0);
                        p0_bf[c0] = 0;
                        if (c1 & 1) p0_bf[c1] = 0;
                        gqa_softmax_to_bf16(p1_bf.data(), s1.data(), c1, mx1);
                        std::fill_n(acc0.data(), DH, 0.0f);
                        std::fill_n(acc1.data(), DH, 0.0f);
                        gqa_v_accum_2q_pairs_bf16(acc0.data(), acc1.data(), p0_bf.data(), p1_bf.data(),
                                                  vp_dst, (c1 + 1) / 2, DH);
                        gqa_store_bf16(out_seg + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                        gqa_store_bf16(out_seg + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH, acc1.data(), DH);
                    }
                }
                if (t_start < seg_len) {
                    #pragma omp for schedule(static) collapse(2)
                    for (uint32_t r = 0; r < rep; ++r) {
                        for (int t = t_start; t < seg_len; ++t) {
                            const uint32_t hd = kh * rep + r;
                            const int count = prefix_len + t + 1;
                            const uint16_t* qh = q_seg + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                            float mx = -3.4e38f;
                            gqa_scores_strided_run_bf16(s0.data(), qh, kp_dst, DH, count, DH, scale, mx, true);
                            gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                            std::fill_n(acc0.data(), DH, 0.0f);
                            gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), vp_dst, (count + 1) / 2, DH);
                            gqa_store_bf16(out_seg + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                        }
                    }
                }
            }
        }
        return;
    }
#endif
    const bool use_omp = (static_cast<size_t>(seg_len) * num_heads * score_cap) >= 1024;
    const int chunk = (seg_len == 1) ? 1 : 8;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> acc;
        if (scores.size() < score_cap) scores.resize(score_cap);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, chunk) collapse(2)
        for (uint32_t hd = 0; hd < num_heads; hd++) {
            for (int t = 0; t < seg_len; t++) {
                const int count = prefix_len + t + 1;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(seg_row0 + t) * DQ + static_cast<size_t>(hd) * DH;
                const uint16_t* ks_base = k_seg + static_cast<size_t>(seg_row0) * DK + static_cast<size_t>(kh) * DH;
                const uint16_t* vs_base = v_seg + static_cast<size_t>(seg_row0) * DK + static_cast<size_t>(kh) * DH;

                float mx = -3.4e38f;
                if (prefix_len > 0) {
                    const uint16_t* kp_base = kv_prefix + striped_kv_index(false, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    gqa_scores_strided_run(scores.data(), qh, kp_base, kv_stride, prefix_len, DH, scale, mx, true);
                    gqa_scores_strided_run(scores.data() + prefix_len, qh, ks_base, DK, t + 1, DH, scale, mx, false);
                } else {
                    gqa_scores_strided_run(scores.data(), qh, ks_base, DK, t + 1, DH, scale, mx, true);
                }
                gqa_softmax_inplace(scores.data(), count, mx);
                std::fill_n(acc.data(), DH, 0.0f);
                if (prefix_len > 0) {
                    const uint16_t* vp_base = kv_prefix + striped_kv_index(true, kh, 0, 0, num_kv_heads, DH, K03_off, K47_off, V03_off, V47_off);
                    gqa_v_accum_strided_run(acc.data(), scores.data(), vp_base, kv_stride, prefix_len, DH);
                }
                gqa_v_accum_strided_run(acc.data(), scores.data() + prefix_len, vs_base, DK, t + 1, DH);
                gqa_store_bf16(out + static_cast<size_t>(seg_row0 + t) * DQ + static_cast<size_t>(hd) * DH, acc.data(), DH);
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
#if FLM_Q4NX_HAS_RUNTIME_BF16
    // For L=1 decode, both global ([0, pos0]) and circular sliding-window ([0, min(pos0+1, window_size)),
    // whose active slots are a cyclic permutation of [0, max_keys)) are permutation-invariant under softmax+V.
    if (n == 1 && max_keys >= 64u && num_kv_heads <= 64u &&
        host_has_avx512_bf16() && (DH == 64u || DH == 128u || DH == 256u)) {
        const uint16_t* k_heads[64];
        const uint16_t* v_heads[64];
        for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            k_heads[kh] = k_cache + static_cast<size_t>(kh) * DH;
            v_heads[kh] = v_cache + static_cast<size_t>(kh) * DH;
        }
        if (gqa_decode_grouped_strided_host(out, q, k_heads, v_heads, DK,
                                            static_cast<int>(max_keys), num_heads, num_kv_heads, DH, scale)) {
            return;
        }
    }
    if (window_size <= 0 && host_has_avx512_bf16() && (DH == 64 || DH == 128 || DH == 256 || DH == 512) &&
        n >= 16 && max_keys <= 8192) {
        const int total_keys = static_cast<int>(max_keys);
        const size_t n_pairs = static_cast<size_t>((total_keys + 1) / 2);
        const int nthr = host_threads();
        static thread_local std::vector<uint16_t> shared_k_pack;
        static thread_local std::vector<uint16_t> shared_v_pair;
        const bool need_k_pack = (num_kv_heads > 1);
        if (need_k_pack && shared_k_pack.size() < max_keys * DH) {
            shared_k_pack.resize(max_keys * DH);
        }
        if (shared_v_pair.size() < n_pairs * 2u * DH) {
            shared_v_pair.resize(n_pairs * 2u * DH);
        }
        uint16_t* const kp_dst = need_k_pack ? shared_k_pack.data() : nullptr;
        uint16_t* const vp_dst = shared_v_pair.data();
        const int n_full_pairs = total_keys / 2;
        for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            const uint16_t* k_head = k_cache + static_cast<size_t>(kh) * DH;
            const uint16_t* v_head = v_cache + static_cast<size_t>(kh) * DH;
            if (need_k_pack) {
                #pragma omp parallel for num_threads(nthr) schedule(static)
                for (int j = 0; j < total_keys; ++j) {
                    std::memcpy(kp_dst + static_cast<size_t>(j) * DH,
                                k_head + static_cast<size_t>(j) * DK, DH * sizeof(uint16_t));
                }
            }
            const uint16_t* kp_ptr = need_k_pack ? kp_dst : k_head;
            #pragma omp parallel for num_threads(nthr) schedule(static)
            for (int p = 0; p < n_full_pairs; ++p) {
                gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * DH),
                                     v_head + static_cast<size_t>(2 * p) * DK, DK, 2, DH);
            }
            if (total_keys & 1) {
                gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(n_full_pairs) * (2u * DH),
                                     v_head + static_cast<size_t>(total_keys - 1) * DK, DK, 1, DH);
            }
            const uint16_t* vp_ptr = vp_dst;
            const int n_t4 = (DH == 64) ? (n / 4) : 0;
            const int t_after4 = n_t4 * 4;
            const int n_t2 = (DH == 64 || DH == 128 || DH == 256 || DH == 512) ? ((n - t_after4) / 2) : 0;
            const int t_start = t_after4 + n_t2 * 2;
            #pragma omp parallel num_threads(nthr)
            {
                static thread_local std::vector<float> s0, s1, s2, s3, acc0, acc1, acc2, acc3;
                static thread_local std::vector<uint16_t> p0_bf, p1_bf, p2_bf, p3_bf;
                if (s0.size() < max_keys) s0.resize(max_keys);
                if (s1.size() < max_keys) s1.resize(max_keys);
                if (s2.size() < max_keys) s2.resize(max_keys);
                if (s3.size() < max_keys) s3.resize(max_keys);
                if (p0_bf.size() < max_keys + 4) p0_bf.resize(max_keys + 4);
                if (p1_bf.size() < max_keys + 4) p1_bf.resize(max_keys + 4);
                if (p2_bf.size() < max_keys + 4) p2_bf.resize(max_keys + 4);
                if (p3_bf.size() < max_keys + 4) p3_bf.resize(max_keys + 4);
                if (acc0.size() < DH) acc0.resize(DH);
                if (acc1.size() < DH) acc1.resize(DH);
                if (acc2.size() < DH) acc2.resize(DH);
                if (acc3.size() < DH) acc3.resize(DH);
                #pragma omp for schedule(dynamic, 4) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t4; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        gqa_causal_4q_dh64_step(out, q, DQ, hd, tb * 4, pos0, kp_ptr, vp_ptr, scale,
                                                s0.data(), s1.data(), s2.data(), s3.data(),
                                                p0_bf.data(), p1_bf.data(), p2_bf.data(), p3_bf.data(),
                                                acc0.data(), acc1.data(), acc2.data(), acc3.data());
                    }
                }
                #pragma omp for schedule(dynamic, 4) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t2; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        const int t = t_after4 + tb * 2;
                        const int c0 = pos0 + t + 1;
                        const int c1 = c0 + 1;
                        const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                        const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                        float mx0 = -3.4e38f, mx1 = -3.4e38f;
                        gqa_scores_2q_packed_bf16(s0.data(), s1.data(), qh0, qh1, kp_ptr, c0, DH, scale, mx0, mx1);
                        const float sc_extra = bf16_dot_bf16_f32_avx512bf16(qh1, kp_ptr + static_cast<size_t>(c0) * DH, static_cast<int>(DH)) * scale;
                        s1[c0] = sc_extra;
                        if (sc_extra > mx1) mx1 = sc_extra;
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), c0, mx0);
                        p0_bf[c0] = 0;
                        if (c1 & 1) p0_bf[c1] = 0;
                        gqa_softmax_to_bf16(p1_bf.data(), s1.data(), c1, mx1);
                        std::fill_n(acc0.data(), DH, 0.0f);
                        std::fill_n(acc1.data(), DH, 0.0f);
                        gqa_v_accum_2q_pairs_bf16(acc0.data(), acc1.data(), p0_bf.data(), p1_bf.data(),
                                                  vp_ptr, (c1 + 1) / 2, DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH, acc1.data(), DH);
                    }
                }
                #pragma omp for schedule(dynamic, 8) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int t = t_start; t < n; ++t) {
                        const uint32_t hd = kh * rep + r;
                        const int count = pos0 + t + 1;
                        const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                        float mx = -3.4e38f;
                        gqa_scores_strided_run_bf16(s0.data(), qh, kp_ptr, DH, count, DH, scale, mx, true);
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                        std::fill_n(acc0.data(), DH, 0.0f);
                        gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data(), vp_ptr, (count + 1) / 2, DH);
                        gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                    }
                }
            }
        }
        return;
    }
#endif
    const bool use_omp = (static_cast<size_t>(n) * num_heads * max_keys) >= 1024;
    const int chunk = (n == 1) ? 1 : 8;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> acc;
        if (scores.size() < max_keys) scores.resize(max_keys);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, chunk) collapse(2)
        for (uint32_t hd = 0; hd < num_heads; hd++) {
            for (int t = 0; t < n; t++) {
                const int pos = pos0 + t;
                const int j_lo = (window_size > 0) ? std::max(0, pos - window_size + 1) : 0;
                const int count = pos - j_lo + 1;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                const uint16_t* k_head = k_cache + static_cast<size_t>(kh) * DH;
                const uint16_t* v_head = v_cache + static_cast<size_t>(kh) * DH;

                const int start_slot = (window_size > 0) ? (j_lo % window_size) : j_lo;
                const int run1 = (window_size > 0) ? std::min(count, window_size - start_slot) : count;
                const int run2 = count - run1;

                float mx = -3.4e38f;
                gqa_scores_strided_run(scores.data(), qh, k_head + static_cast<size_t>(start_slot) * DK, DK, run1, DH, scale, mx, true);
                if (run2 > 0) {
                    gqa_scores_strided_run(scores.data() + run1, qh, k_head, DK, run2, DH, scale, mx, false);
                }
                gqa_softmax_inplace(scores.data(), count, mx);
                std::fill_n(acc.data(), DH, 0.0f);
                gqa_v_accum_strided_run(acc.data(), scores.data(), v_head + static_cast<size_t>(start_slot) * DK, DK, run1, DH);
                if (run2 > 0) {
                    gqa_v_accum_strided_run(acc.data(), scores.data() + run1, v_head, DK, run2, DH);
                }
                gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc.data(), DH);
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
#if FLM_Q4NX_HAS_RUNTIME_BF16
    const int k_min = std::max(0, pos0 - window_size + 1);
    const int k_max = pos0 + n - 1;
    const int span_total = k_max - k_min + 1;
    if (host_has_avx512_bf16() && (DH == 64 || DH == 128 || DH == 256 || DH == 512) &&
        n >= 16 && window_size >= 2 && span_total > 0 && span_total <= 8192) {
        const size_t n_pairs = static_cast<size_t>((span_total + 1) / 2);
        const int nthr = host_threads();
        static thread_local std::vector<uint16_t> shared_k_pack;
        static thread_local std::vector<uint16_t> shared_v_pair;
        if (shared_k_pack.size() < static_cast<size_t>(span_total) * DH) {
            shared_k_pack.resize(static_cast<size_t>(span_total) * DH);
        }
        if (shared_v_pair.size() < n_pairs * 2u * DH) {
            shared_v_pair.resize(n_pairs * 2u * DH);
        }
        uint16_t* const kp_dst = shared_k_pack.data();
        uint16_t* const vp_dst = shared_v_pair.data();
        const int n_full_pairs = span_total / 2;
        const int n_t2 = n / 2;
        const int t_start = n_t2 * 2;
        for (uint32_t kh = 0; kh < num_kv_heads; ++kh) {
            const uint16_t* rk_head = ring_k + static_cast<size_t>(kh) * DH;
            const uint16_t* rv_head = ring_v + static_cast<size_t>(kh) * DH;
            const uint16_t* nk_head = new_k + static_cast<size_t>(kh) * DH;
            const uint16_t* nv_head = new_v + static_cast<size_t>(kh) * DH;
            auto k_src_row = [&](int j_abs) -> const uint16_t* {
                return (j_abs < pos0)
                    ? (rk_head + static_cast<size_t>(j_abs % window_size) * DK)
                    : (nk_head + static_cast<size_t>(j_abs - pos0) * DK);
            };
            auto v_src_row = [&](int j_abs) -> const uint16_t* {
                return (j_abs < pos0)
                    ? (rv_head + static_cast<size_t>(j_abs % window_size) * DK)
                    : (nv_head + static_cast<size_t>(j_abs - pos0) * DK);
            };
            #pragma omp parallel num_threads(nthr)
            {
                #pragma omp for schedule(static) nowait
                for (int j = 0; j < span_total; ++j) {
                    std::memcpy(kp_dst + static_cast<size_t>(j) * DH,
                                k_src_row(k_min + j), DH * sizeof(uint16_t));
                }
                #pragma omp for schedule(static)
                for (int p = 0; p < n_full_pairs; ++p) {
                    const uint16_t* v0 = v_src_row(k_min + 2 * p);
                    const uint16_t* v1 = v_src_row(k_min + 2 * p + 1);
                    if (v1 == v0 + DK) {
                        gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * DH), v0, DK, 2, DH);
                    } else {
                        uint16_t tmp[2 * 512];
                        std::memcpy(tmp, v0, DH * sizeof(uint16_t));
                        std::memcpy(tmp + DH, v1, DH * sizeof(uint16_t));
                        gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(p) * (2u * DH), tmp, DH, 2, DH);
                    }
                }
                #pragma omp single
                {
                    if (span_total & 1) {
                        gqa_pack_v_pair_bf16(vp_dst + static_cast<size_t>(n_full_pairs) * (2u * DH),
                                             v_src_row(k_max), DK, 1, DH);
                    }
                }

                static thread_local std::vector<float> s0, s1, acc0, acc1;
                static thread_local std::vector<uint16_t> p0_bf, p1_bf;
                if (s0.size() < max_keys) s0.resize(max_keys);
                if (s1.size() < max_keys) s1.resize(max_keys);
                if (p0_bf.size() < max_keys + 2u) p0_bf.resize(max_keys + 2u);
                if (p1_bf.size() < max_keys + 2u) p1_bf.resize(max_keys + 2u);
                if (acc0.size() < DH) acc0.resize(DH);
                if (acc1.size() < DH) acc1.resize(DH);

                auto v_lin_row = [&](int k_lin) -> const uint16_t* {
                    return v_src_row(k_min + k_lin);
                };

                #pragma omp for schedule(dynamic, 4) collapse(2)
                for (uint32_t r = 0; r < rep; ++r) {
                    for (int tb = 0; tb < n_t2; ++tb) {
                        const uint32_t hd = kh * rep + r;
                        const int t = tb * 2;
                        const int pos_a = pos0 + t;
                        const int pos_b = pos_a + 1;
                        const int lo0 = std::max(0, pos_a - window_size + 1) - k_min;
                        const int hi0 = pos_a - k_min;
                        const int lo1 = std::max(0, pos_b - window_size + 1) - k_min;
                        const int hi1 = pos_b - k_min;
                        const int count0 = hi0 - lo0 + 1;
                        const int count1 = hi1 - lo1 + 1;
                        const int common = hi0 - lo1 + 1;
                        const uint16_t* qh0 = q + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH;
                        const uint16_t* qh1 = q + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH;
                        float mx0 = -3.4e38f, mx1 = -3.4e38f;
                        gqa_scores_2q_packed_bf16(s0.data() + (lo1 - lo0), s1.data(), qh0, qh1,
                                                  kp_dst + static_cast<size_t>(lo1) * DH, common, DH, scale, mx0, mx1);
                        if (lo0 < lo1) {
                            const float sc0 = bf16_dot_bf16_f32_avx512bf16(
                                qh0, kp_dst + static_cast<size_t>(lo0) * DH, static_cast<int>(DH)) * scale;
                            s0[0] = sc0;
                            if (sc0 > mx0) mx0 = sc0;
                        }
                        if (hi1 > hi0) {
                            const float sc1 = bf16_dot_bf16_f32_avx512bf16(
                                qh1, kp_dst + static_cast<size_t>(hi1) * DH, static_cast<int>(DH)) * scale;
                            s1[common] = sc1;
                            if (sc1 > mx1) mx1 = sc1;
                        }
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count0, mx0);
                        gqa_softmax_to_bf16(p1_bf.data(), s1.data(), count1, mx1);
                        std::fill_n(acc0.data(), DH, 0.0f);
                        std::fill_n(acc1.data(), DH, 0.0f);
                        gqa_v_accum_2q_window_pair_fn_bf16(acc0.data(), acc1.data(), p0_bf.data(), p1_bf.data(),
                                                           vp_dst, v_lin_row, lo0, hi0, lo1, hi1, DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 0) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                        gqa_store_bf16(out + static_cast<size_t>(t + 1) * DQ + static_cast<size_t>(hd) * DH, acc1.data(), DH);
                    }
                }
                if (t_start < n) {
                    #pragma omp for schedule(static)
                    for (uint32_t r = 0; r < rep; ++r) {
                        const uint32_t hd = kh * rep + r;
                        const int t = t_start;
                        const int pos = pos0 + t;
                        const int lo = std::max(0, pos - window_size + 1) - k_min;
                        const int hi = pos - k_min;
                        const int count = hi - lo + 1;
                        const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                        float mx = -3.4e38f;
                        gqa_scores_strided_run_bf16(s0.data(), qh, kp_dst + static_cast<size_t>(lo) * DH,
                                                    DH, count, DH, scale, mx, true);
                        gqa_softmax_to_bf16(p0_bf.data(), s0.data(), count, mx);
                        std::fill_n(acc0.data(), DH, 0.0f);
                        int cur = lo;
                        int off = 0;
                        if (cur <= hi && (cur & 1)) {
                            const float p = bf2f(p0_bf[off]);
                            if (p != 0.0f) bf16_axpy_f32(acc0.data(), p, v_lin_row(cur), static_cast<int>(DH));
                            ++cur;
                            ++off;
                        }
                        const int full_p = (hi - cur + 1) / 2;
                        if (full_p > 0) {
                            gqa_v_accum_pairs_bf16(acc0.data(), p0_bf.data() + off,
                                                   vp_dst + static_cast<size_t>(cur / 2) * (2u * DH), full_p, DH);
                            cur += full_p * 2;
                            off += full_p * 2;
                        }
                        if (cur <= hi) {
                            const float p = bf2f(p0_bf[off]);
                            if (p != 0.0f) bf16_axpy_f32(acc0.data(), p, v_lin_row(cur), static_cast<int>(DH));
                        }
                        gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc0.data(), DH);
                    }
                }
            }
        }
        return;
    }
#endif
    const bool use_omp = (static_cast<size_t>(n) * num_heads * max_keys) >= 1024;
    const int chunk = (n == 1) ? 1 : 8;
    #pragma omp parallel if(use_omp) num_threads(host_threads())
    {
        static thread_local std::vector<float> scores;
        static thread_local std::vector<float> acc;
        if (scores.size() < max_keys) scores.resize(max_keys);
        if (acc.size() < DH) acc.resize(DH);
        #pragma omp for schedule(dynamic, chunk) collapse(2)
        for (uint32_t hd = 0; hd < num_heads; hd++) {
            for (int t = 0; t < n; t++) {
                const int pos = pos0 + t;
                const int j_lo = std::max(0, pos - window_size + 1);
                const int count = pos - j_lo + 1;
                const uint32_t kh = hd / rep;
                const uint16_t* qh = q + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH;
                const uint16_t* rk_head = ring_k + static_cast<size_t>(kh) * DH;
                const uint16_t* rv_head = ring_v + static_cast<size_t>(kh) * DH;
                const uint16_t* nk_head = new_k + static_cast<size_t>(kh) * DH;
                const uint16_t* nv_head = new_v + static_cast<size_t>(kh) * DH;

                const int hist_count = std::max(0, pos0 - j_lo);
                const int new_start = std::max(0, j_lo - pos0);
                const int new_count = count - hist_count;
                const int ring_start = (hist_count > 0) ? (j_lo % window_size) : 0;
                const int ring_run1 = (hist_count > 0) ? std::min(hist_count, window_size - ring_start) : 0;
                const int ring_run2 = hist_count - ring_run1;

                float mx = -3.4e38f;
                bool first = true;
                if (ring_run1 > 0) {
                    gqa_scores_strided_run(scores.data(), qh, rk_head + static_cast<size_t>(ring_start) * DK, DK, ring_run1, DH, scale, mx, first);
                    first = false;
                }
                if (ring_run2 > 0) {
                    gqa_scores_strided_run(scores.data() + ring_run1, qh, rk_head, DK, ring_run2, DH, scale, mx, first);
                    first = false;
                }
                if (new_count > 0) {
                    gqa_scores_strided_run(scores.data() + hist_count, qh, nk_head + static_cast<size_t>(new_start) * DK, DK, new_count, DH, scale, mx, first);
                }
                gqa_softmax_inplace(scores.data(), count, mx);
                std::fill_n(acc.data(), DH, 0.0f);
                if (ring_run1 > 0) {
                    gqa_v_accum_strided_run(acc.data(), scores.data(), rv_head + static_cast<size_t>(ring_start) * DK, DK, ring_run1, DH);
                }
                if (ring_run2 > 0) {
                    gqa_v_accum_strided_run(acc.data(), scores.data() + ring_run1, rv_head, DK, ring_run2, DH);
                }
                if (new_count > 0) {
                    gqa_v_accum_strided_run(acc.data(), scores.data() + hist_count, nv_head + static_cast<size_t>(new_start) * DK, DK, new_count, DH);
                }
                gqa_store_bf16(out + static_cast<size_t>(t) * DQ + static_cast<size_t>(hd) * DH, acc.data(), DH);
            }
        }
    }
}

/// \brief Bitwise IEEE-754 finiteness checks immune to `-ffast-math` / `-ffinite-math-only`.
inline bool host_is_finite_f32(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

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

/// \brief Decide how many leading rows of an `n`-row prefill projection to execute on the NPU
/// versus trailing AVX-512 host rows, avoiding heavily padded tail NPU strips (e.g. `256 + 20` on VLM).
inline int choose_npu_prefix_rows(int n, int min_tok, bool has_m256, bool has_m128) noexcept {
    if (n < min_tok) return 0;
    // Honor explicit low FLM_AIE2_PREFILL_MIN overrides (e.g. verification / profiling forcing full NPU).
    if (min_tok < 64) return n;
    if (has_m256) {
        if (n > 256) {
            const int rem = n % 256;
            if (rem > 0 && rem <= 64) {
                return n - rem;
            }
        } else if (has_m128 && n > 128 && n <= 176) {
            return 128;
        }
    } else if (n > 128) {
        const int rem = n % 128;
        if (rem > 0 && rem <= 48) {
            return n - rem;
        }
    }
    return n;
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
        decode_init_ratio_ = flm::aie2::HybridSplitTuner::initial_ratio;
        decode_npu_ratio_.reset();
        split_tuners_.clear();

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
        if (const char* e = std::getenv("FLM_AIE2_DECODE_INIT_RATIO")) {
            const double v = std::atof(e);
            if (host_is_finite_f64(v)) {
                decode_init_ratio_ = std::clamp(v, 0.20, 0.70);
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
                          mode_str, decode_min_mb_, decode_npu_ratio_.value_or(decode_init_ratio_));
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
    bool can_decode_on_npu(int rows, int cols) const {
        if (!decode_ready() || !flm::aie2::q4mv_supports_shape(rows, cols)) return false;
        if (decode_mode_ == DecodeMode::Npu) return true;
        const uint64_t key = (static_cast<uint64_t>(rows) << 32) | static_cast<uint32_t>(cols);
        const auto tuner = split_tuners_.find(key);
        const double ratio = decode_npu_ratio_.value_or(tuner == split_tuners_.end()
            ? decode_init_ratio_ : tuner->second.ratio());
        return flm::aie2::compute_hybrid_npu_rows(
            rows, cols, ratio, decode_min_mb_, flm::aie2::kQ4MvRowGroup, rows) > 0;
    }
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
                             "hybrid_wall_ms=%.1f npu_host_ms=%.1f (wait=%.1f) overlap=%.1f%% "
                             "x_uploads=%llu x_header_uploads=%llu\n",
                             engine_name,
                             static_cast<unsigned long long>(st.calls),
                             static_cast<unsigned long long>(st.dispatches),
                             mb, st.async_wall_ms, st.total_ms, st.wait_ms, overlap_pct,
                             static_cast<unsigned long long>(st.x_uploads),
                             static_cast<unsigned long long>(st.x_header_uploads));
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
                         "npu_ms=%.1f (wait=%.1f prep=%.1f other=%.1f) effective_gflops=%.1f "
                         "overlay_batches=%llu a_uploads=%llu\n",
                         engine_name, total_tokens, wall_ms,
                         static_cast<unsigned long long>(st.calls),
                         static_cast<unsigned long long>(st.dispatches),
                         st.total_ms, st.wait_ms, st.prep_ms, st.total_ms - st.wait_ms - st.prep_ms, gflops,
                         static_cast<unsigned long long>(st.overlay_batches),
                         static_cast<unsigned long long>(st.a_uploads));
            emitted = true;
        }
        if (emitted) {
            std::fflush(stderr);
        }
    }

    static inline int choose_npu_prefix_rows(int n, int min_tok, bool has_m256, bool has_m128) noexcept {
        return flm::q4nx::choose_npu_prefix_rows(n, min_tok, has_m256, has_m128);
    }

    void linear(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx, int n,
                const char* tag, int min_tokens_override = -1) {
        const int min_tok = (min_tokens_override > 0) ? min_tokens_override : prefill_min_;
        if (engine_ && engine_->ready() && n >= min_tok &&
            (W.rows % QB_ROWS) == 0 && (W.cols % QB_COLS) == 0 &&
            engine_->supports_dims(n, W.cols, W.rows)) {
            const int n_npu = choose_npu_prefix_rows(n, min_tok, engine_->has_m256(), engine_->has_m128());
            const bool ok = (n_npu > 0) && engine_->gemm_bf16_tiled(
                n_npu, W.cols, W.rows, x, ldx, y, ldy,
                flm::aie2::TileBFillerStrided([&W](uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid) {
                    dequant_submatrix_bf16(dst, W, n0, k0, n_valid, k_valid, dst_stride, true);
                }), QB_ROWS, host_threads());
            if (ok) {
                finish_prefill(y, ldy, W, x, ldx, n, n_npu, tag);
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
        if (!try_linear_vec_bo(y, W, bo, w_off, x, tag)) matmul_vec_fused(y, W, x);
    }

    bool try_linear_vec_bo(uint16_t* y, const qmat& W, const flm::aie2::Q4MvWeightBo& bo,
                           uint64_t w_off, const uint16_t* x, const char* tag) {
        bool ran_npu = false;
        if (decode_ready() && bo.valid() && W.vblocks == 2 && W.slice_rb == 0 &&
            flm::aie2::q4mv_supports_shape(W.rows, W.cols)) {
            if (decode_mode_ == DecodeMode::Npu) {
                ran_npu = q4mv_->matvec_bf16(bo, w_off, W.rows, W.cols, W.is_signed, x, y);
            } else if (decode_mode_ == DecodeMode::Hybrid) {
                ran_npu = run_hybrid_vector(W, bo, w_off, x,
                    [&](int lo, int hi) { matmul_vec_fused_range(y, W, x, lo, hi); },
                    [&](flm::aie2::Q4MatvecEngine::AsyncOp& op, int row) {
                        return q4mv_->finish_async_bf16(op, y + row);
                    },
                    [&] { return q4mv_->matvec_bf16(
                        bo, w_off, W.rows, W.cols, W.is_signed, x, y); });
            }
        }
        if (ran_npu && decode_verify_) verify_decode_bf16(y, W, x, tag);
        return ran_npu;
    }

    /// \brief Single-token Q4NX matvec (FP32 output) using persistent BO on AIE2 (Hybrid / NPU / CPU).
    void linear_vec_f32_bo(float* y_f32,
                           const qmat& W,
                           const flm::aie2::Q4MvWeightBo& bo,
                           uint64_t w_off,
                           const uint16_t* x,
                           const char* tag) {
        if (!try_linear_vec_f32_bo(y_f32, W, bo, w_off, x, tag)) {
            matmul_vec_fused_f32_range(y_f32, W, x, 0, W.rows / QB_ROWS);
        }
    }

    bool try_linear_vec_f32_bo(float* y_f32, const qmat& W, const flm::aie2::Q4MvWeightBo& bo,
                               uint64_t w_off, const uint16_t* x, const char* tag) {
        bool ran_npu = false;
        if (decode_ready() && bo.valid() && W.vblocks == 2 && W.slice_rb == 0 &&
            flm::aie2::q4mv_supports_shape(W.rows, W.cols)) {
            if (decode_mode_ == DecodeMode::Npu) {
                ran_npu = q4mv_->matvec_f32(bo, w_off, W.rows, W.cols, W.is_signed, x, y_f32);
            } else if (decode_mode_ == DecodeMode::Hybrid) {
                ran_npu = run_hybrid_vector(W, bo, w_off, x,
                    [&](int lo, int hi) { matmul_vec_fused_f32_range(y_f32, W, x, lo, hi); },
                    [&](flm::aie2::Q4MatvecEngine::AsyncOp& op, int row) {
                        return q4mv_->finish_async(op, y_f32 + row);
                    },
                    [&] { return q4mv_->matvec_f32(
                        bo, w_off, W.rows, W.cols, W.is_signed, x, y_f32); });
            }
        }
        if (!ran_npu) return false;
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
        return true;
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

    struct SharedInputGuard {
        flm::aie2::GemmEngine::SharedAGuard a;
        flm::aie2::Q4MatvecEngine::SharedXGuard x;
    };

    [[nodiscard]] SharedInputGuard share_input(const uint16_t* x, int M, int K, int ldx) {
        return {share_input_a(x, M, K, ldx),
                M == 1 && q4mv_ ? q4mv_->share_input_x(x, K) : flm::aie2::Q4MatvecEngine::SharedXGuard{}};
    }

    struct LinearProjection {
        uint16_t* output;
        int stride;
        const qmat& weight;
        uint64_t weight_offset;
        const char* tag;
    };

    void linear_batch_bo(const uint16_t* x, int ldx, int n, const flm::aie2::Q4MvWeightBo& bo,
                         std::initializer_list<LinearProjection> projections) {
        if (projections.size() == 0) return;
        const int K = projections.begin()->weight.cols;
        if (engine_ && engine_->ready() && n >= prefill_min_) {
            const int n_npu = choose_npu_prefix_rows(n, prefill_min_, engine_->has_m256(), engine_->has_m128());
            const auto eligible = [K](const LinearProjection& p) {
                return p.weight.cols == K && K % QB_COLS == 0 && p.weight.rows % QB_ROWS == 0;
            };
            if (n_npu > 0 && std::all_of(projections.begin(), projections.end(), eligible)) {
                std::vector<flm::aie2::GemmEngine::Projection> batch;
                batch.reserve(projections.size());
                for (const auto& p : projections) {
                    batch.push_back({p.weight.rows, p.output, p.stride,
                        [&weight = p.weight](uint16_t* dst, int stride, int n0, int k0, int nv, int kv) {
                            dequant_submatrix_bf16(dst, weight, n0, k0, nv, kv, stride, true);
                        }, QB_ROWS, host_threads()});
                }
                if (engine_->gemm_bf16_tiled_batch(n_npu, K, x, ldx, batch)) {
                    for (const auto& p : projections) {
                        finish_prefill(p.output, p.stride, p.weight, x, ldx, n, n_npu, p.tag);
                    }
                    return;
                }
            }
        }
        auto shared = share_input(x, n, K, ldx);
        for (const auto& p : projections) {
            linear_bo(p.output, p.stride, p.weight, bo, p.weight_offset, x, ldx, n, p.tag);
        }
    }

    /// \brief Open a shared-A reuse scope on the underlying GemmEngine when active.
    [[nodiscard]] flm::aie2::GemmEngine::SharedAGuard share_input_a(const uint16_t* x, int M, int K, int ldx) {
        return (engine_ && engine_->ready()) ? engine_->share_input_a(x, M, K, ldx)
                                             : flm::aie2::GemmEngine::SharedAGuard{};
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
        linear_batch_bo(x, D, n, {}, {{up_scratch, I, W_up, 0, "ffn_up"},
                                      {out, I, W_gate, 0, "ffn_gate"}});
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
        linear_batch_bo(x, D, n, {}, {{up_scratch, I, W_up, 0, "ffn_up"},
                                      {out, I, W_gate, 0, "ffn_gate"}});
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
            const int m_npu = choose_npu_prefix_rows(M, min_tok, engine_->has_m256(), engine_->has_m128());
            if (m_npu > 0 && engine_->gemm_bf16(m_npu, K, N, x, ldx, w, ldw, y, ldy)) {
                if (m_npu < M) {
                    dense_bf16_matmul(y + static_cast<size_t>(m_npu) * ldy, ldy, w, ldw,
                                      x + static_cast<size_t>(m_npu) * ldx, ldx, M - m_npu, K, N);
                }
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
    void finish_prefill(uint16_t* y, int ldy, const qmat& W, const uint16_t* x, int ldx,
                        int n, int n_npu, const char* tag) {
        if (n_npu < n) {
            matmul(y + static_cast<size_t>(n_npu) * ldy, ldy, W,
                   x + static_cast<size_t>(n_npu) * ldx, ldx, n - n_npu);
        }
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
    }

    flm::aie2::HybridSplitTuner* split_tuner(int N, int K) {
        if (decode_npu_ratio_) return nullptr;
        const uint64_t key = (static_cast<uint64_t>(N) << 32) | static_cast<uint32_t>(K);
        auto [it, inserted] = split_tuners_.try_emplace(key, decode_init_ratio_);
        return &it->second;
    }

    int hybrid_rows(int N, int K, int align, int max_rows, flm::aie2::HybridSplitTuner* tuner) const {
        return flm::aie2::compute_hybrid_npu_rows(
            N, K, tuner ? tuner->ratio() : *decode_npu_ratio_, decode_min_mb_, align, max_rows);
    }

    template<typename HostSlice, typename Finish>
    bool finish_hybrid(flm::aie2::Q4MatvecEngine::AsyncOp& op, flm::aie2::HybridSplitTuner* tuner,
                       HostSlice&& host_slice, Finish&& finish) {
        // Before the wait, elapsed time measures CPU work. A blocked wait measures
        // the portion of device execution extending beyond that slice.
        const auto start = tuner ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        host_slice();
        const double cpu_ms = tuner ? std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count() : 0.0;
        const bool ok = finish();
        if (ok && tuner) tuner->observe(cpu_ms, op.wait_ms());
        return ok;
    }

    template<typename HostSlice, typename Finish, typename RunAll>
    bool run_hybrid_vector(const qmat& W, const flm::aie2::Q4MvWeightBo& bo, uint64_t offset,
                           const uint16_t* x, HostSlice&& host_slice, Finish&& finish, RunAll&& run_all) {
        if (flm::aie2::q4mv_weight_bytes(W.rows, W.cols) < decode_min_mb_ * (1024.0 * 1024.0)) {
            return false;
        }
        const int align = flm::aie2::kQ4MvRowGroup;
        auto* tuner = split_tuner(W.rows, W.cols);
        const int npu_rows = hybrid_rows(W.rows, W.cols, align, W.rows, tuner);
        if (npu_rows == W.rows) return run_all();
        if (npu_rows == 0) return false;

        const int chunk_limit = flm::aie2::kQ4MvMaxChunkRows;
        const int total_rbs = W.rows / QB_ROWS;
        const int host_rbs = (W.rows - npu_rows) / QB_ROWS;
        const uint64_t bytes_per_group = flm::aie2::q4mv_weight_bytes(align, W.cols);
        int host_begin = npu_rows / QB_ROWS;
        const auto run_chunk = [&](int row, int rows) {
            const uint64_t chunk_offset = offset + static_cast<uint64_t>(row / align) * bytes_per_group;
            const int host_end = row + rows == npu_rows ? total_rbs
                : std::min(total_rbs, host_begin + static_cast<int>(
                      (static_cast<int64_t>(host_rbs) * rows + npu_rows / 2) / npu_rows));
            flm::aie2::Q4MatvecEngine::AsyncOp op;
            if (!q4mv_->start_async(op, bo, chunk_offset, rows, W.cols, W.is_signed, x)) return false;
            const bool ok = finish_hybrid(op, tuner, [&] {
                if (host_begin < host_end) host_slice(host_begin, host_end);
            }, [&] { return finish(op, row); });
            host_begin = host_end;
            return ok;
        };
        if (npu_rows <= chunk_limit) return run_chunk(0, npu_rows);
        auto shared_x = q4mv_->share_input_x(x, W.cols);
        const auto chunks = flm::aie2::plan_q4mv_row_chunks(npu_rows, chunk_limit);
        for (const auto& [row, rows] : chunks) {
            if (!run_chunk(row, rows)) return false;
        }
        return !chunks.empty();
    }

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
            flm::aie2::HybridSplitTuner* tuner = nullptr;
            if (decode_mode_ == DecodeMode::Npu) {
                npu_total_rows = 2 * I;
            } else if (decode_mode_ == DecodeMode::Hybrid) {
                tuner = split_tuner(2 * I, D);
                npu_total_rows = hybrid_rows(2 * I, D, pair_rows, flm::aie2::kQ4MvMaxChunkRows, tuner);
            }
            if (npu_total_rows > 0 && (npu_total_rows % pair_rows) == 0) {
                const int npu_slices = npu_total_rows / pair_rows;
                const int npu_out_rows = npu_slices * slice_rows;
                auto apply_gated_epilogue = [&](const float* npu_f32) {
                    for (int s = 0; s < npu_slices; ++s) {
                        const float* u_f = npu_f32 + static_cast<size_t>(2 * s) * slice_rows;
                        const float* g_f = u_f + slice_rows;
                        uint16_t* dst = out + static_cast<size_t>(s) * slice_rows;
                        int r = 0;
#if FLM_Q4NX_HAS_AVX512
                        for (; r + 16 <= slice_rows; r += 16) {
                            const __m512 gf = bf16_to_f32_512(f2bf_512(_mm512_loadu_ps(g_f + r)));
                            const __m512 uf = bf16_to_f32_512(f2bf_512(_mm512_loadu_ps(u_f + r)));
                            const __m512 act = is_geglu ? gelu_tanh_ps_avx512(gf) : silu_ps_avx512(gf);
                            const __m512 av = bf16_to_f32_512(f2bf_512(act));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + r), f2bf_512(_mm512_mul_ps(av, uf)));
                        }
#endif
                        for (; r < slice_rows; ++r) {
                            const uint16_t gb = f2bf(g_f[r]);
                            const uint16_t ub = f2bf(u_f[r]);
                            const float act = is_geglu ? gelu_tanh_f32(bf2f(gb)) : siluf(bf2f(gb));
                            const uint16_t av = f2bf(act);
                            dst[r] = f2bf(bf2f(av) * bf2f(ub));
                        }
                    }
                };
                if (npu_total_rows == 2 * I) {
                    if (static_cast<int>(swiglu_npu_f32_.size()) < npu_total_rows) {
                        swiglu_npu_f32_.resize(static_cast<size_t>(npu_total_rows));
                    }
                    ran_npu = q4mv_->matvec_f32(bo, upgate_off, 2 * I, D, W_up.is_signed, x, swiglu_npu_f32_.data());
                    if (ran_npu) {
                        apply_gated_epilogue(swiglu_npu_f32_.data());
                    }
                } else {
                    flm::aie2::Q4MatvecEngine::AsyncOp op;
                    if (q4mv_->start_async(op, bo, upgate_off, npu_total_rows, D, W_up.is_signed, x)) {
                        if (finish_hybrid(op, tuner, [&] {
                                run_host_range(npu_out_rows / QB_ROWS, I / QB_ROWS);
                            }, [&] { return q4mv_->finish_async_view(op, [&](const float* y_map, int) {
                                apply_gated_epilogue(y_map);
                            }); })) {
                            ran_npu = true;
                        } else {
                            run_host_range(0, npu_out_rows / QB_ROWS);
                            return;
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
    double decode_init_ratio_ = flm::aie2::HybridSplitTuner::initial_ratio;
    std::optional<double> decode_npu_ratio_;
    std::unordered_map<uint64_t, flm::aie2::HybridSplitTuner> split_tuners_;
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
