# Feature Specification: Universal Arbitrary-Dimension AIE2 GEMM & Concurrency/Parser Fixes

**Spec ID**: `007-universal-aie2-gemm-and-correctness-fixes`
**Status**: In Progress

## Problem Statement

1. **Multiline leading-whitespace accumulation in `think_streambuf`**: In `src/include/think_filter.hpp`, when `!header_emitted_` and `pending_.empty()`, receiving `\r` or `\n` returns early without clearing `leading_ws_`. A sequence such as `"  \n  thought"` accumulates `"    "` across lines instead of resetting `leading_ws_` at the newline.
2. **Unsynchronized `const&` accessors on `flm::aie2::GemmEngine`**: `loaded_shapes()` and `stats()` return `const&` to mutable internal members without acquiring `mtx_`, creating a data race when another thread runs `init()`, `gemm_bf16_tiled()`, or `reset_stats()`. `lfm3_npu.cpp` also calls `stats()` instead of `stats_snapshot()`.
3. **512-multiple dimension restriction in `flm::aie2::GemmEngine`**: `plan_gemm_tiles()` and `GemmEngine::supports_dims()` reject every projection whose `K` or `N` is not a multiple of 512. While `LFM3-1.7B` projections happen to be multiples of 512, other transformer and multimodal encoder architectures have non-512-multiple dimensions (for example, `DK = 256` and `I = 11008` in Qwen2.5-3B, `D = 1152` and `I = 6912` in Gemma3-1B / SigLIP, `D = 768` in LFM3 audio encoders, and unpadded `vocab_size` heads). In addition, `xclbins_aie2/` directory resolution is currently embedded inside `lfm3_npu.cpp` rather than shared in `aie2_gemm.hpp`.

## Goals & Acceptance Criteria

1. **Line-Scoped Leading Whitespace in `think_streambuf`**:
   - Reset `leading_ws_` whenever `\r` or `\n` is consumed before `header_emitted_` is true.
   - Verify with unit tests covering `"  \n  thought"`, `"\t\r\n  thought"`, and multiline whitespace-only blocks (`"  \n  \n  </think>"`).
2. **Thread-Safe Value-Returning `GemmEngine` Accessors**:
   - Return synchronized value snapshots from `loaded_shapes()` and `stats()` under `mtx_` (matching `stats_snapshot()`), eliminating unsynchronized `const&` aliases to internal state.
   - Use `stats_snapshot()` in `lfm3_npu.cpp`.
   - Verify concurrent `stats()` / `loaded_shapes()` / `gemm_bf16()` stress execution without races or errors.
3. **Universal Positive `(M, K, N)` Support in `flm::aie2::GemmEngine`**:
   - Accept any `M > 0, K > 0, N > 0` in `plan_gemm_tiles()`, `supports_dims()`, `gemm_bf16_tiled(..., TileBFillerStrided)`, and `gemm_bf16()`.
   - Preserve exact zero-waste tile decomposition for multiples of 512 (no extra padding or overlay changes on existing LFM3 shapes).
   - Zero-pad partial `K` and `N` tile tails cleanly in both `A` and `B` DMA buffers, accumulate across K-tiles only when `K` spans more than one tile (`k_valid < K`), and write back strictly `[0..m_valid) x [0..n_valid)` without disturbing `ldy` stride padding.
   - Expose a reusable `flm::aie2::resolve_overlay_dir(const std::string& exec_path)` helper and support explicit `dst_stride` in `lfm3_cpu::dequant_submatrix_bf16()`.
   - Verify exact coordinate coverage in CPU unit tests across boundary and non-512-multiple shapes (`1x1x1`, `73x500x700`, `128x768x1152`, `256x2048x256`, `256x2048x11008`, `256x1152x6912`, `300x3072x8192`) and verify cosine similarity `>= 0.99995` and `bf16_exact >= 99.0%` on live `/dev/accel/accel0` silicon with real `runtime_active_time` increase.
