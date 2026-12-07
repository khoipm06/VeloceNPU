# Feature Specification: AIE2 Runtime Hardening, Host Prefix Cache & SIMD Weight Prep

**Spec ID**: `006-aie2-hardening-prefix-cache-and-simd`
**Status**: In Progress

## Problem Statement

Empirical stress testing and cold-environment audits of the AIE2 (`NPU1`) engine, CLI, and build system surfaced six concrete defects:

1. **Default Linux XRT builds and CI packages crash on AIE2**: `src/CMakeLists.txt` defaults `FLM_BUILD_LFM3=OFF`, so standard CMake builds and Linux XRT `.deb` / portable packages link against upstream's prebuilt `src/lib/xrt/liblfm3_npu.so`, which fails immediately on `NPU1` with `DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-22): Invalid argument`. In addition, the `cmake` quick-start snippet in `README.md` omits `--preset linux-default` (failing immediately because `FLM_VERSION` and `NPU_VERSION` are undefined).
2. **`GemmEngine` concurrency hazard and missing stride validation**: `flm::aie2::GemmEngine` shares mutable per-overlay DMA BOs, `xrt::run` handles, `accum_buf_`, and `stats_` with no mutex; two concurrent callers trigger `bad command state, can't launch` exceptions and cross-thread output corruption. `gemm_bf16` / `gemm_bf16_tiled` also accept invalid leading dimensions (`ldx < K`, `ldy < N`, `ldb < K`), causing out-of-bounds memory access, and an exception thrown from `TileBFiller` mid-batch leaves an in-flight `xrt::run` unwaited.
3. **Multi-slot prefix caching is disabled on AIE2**: `lfm3_npu::Impl::{new_state, read_state, write_state, write_state_kv, clear_context}` reject host-backed KV caches (`!kv_on_device()`), causing `lfm3_engine_run --aie2 --state-test` to exit with code 2 and `flm serve lfm3:1.7b` to miss prefix cache on every follow-up turn (`cached_tokens = 0`).
4. **FP32 NaN corruption & scalar transpose bottleneck in `lfm3_cpu.hpp`**: `f2bf_512()` omits the NaN guard present in scalar `f2bf()`, silently turning FP32 NaNs into `±Inf` or `±0.0`. `dequant_submatrix_bf16()` writes each 16×32 tile via scalar `uint16_t` stores, spending ~260–360 ms per prefill (~35–40% of total AIE2 prefill time) in host weight prep. Combined with an uncalibrated `aie2_prefill_min = 64`, prompts of 64–96 tokens run slower on AIE2 than on the host AVX-512 CPU.
5. **CLI reasoning filter emits ANSI into pipes and leaves TTY gray on Ctrl-C**: `Runner::run()` hardcodes `use_ansi = true` regardless of TTY/`NO_COLOR`, does not pass a `SIGINT` cancellation callback to `generate()` (so Ctrl-C mid-`<think>` kills the process without emitting `\033[0m`), and `think_streambuf` emits empty gray blocks for whitespace-only `<think>   </think>` outputs.
6. **Platform detection split between `get_device()` and `is_aie2_host()`**: `utils::is_aie2_host()` bypasses `corelib_arch` cached by `utils::get_device()`, scans only `accel0..accel3`, and rejects uppercase hex PCI IDs (`0X1502`).

## Goals & Acceptance Criteria

1. **Thread-Safe, Bounds-Checked, Exception-Safe `GemmEngine`**:
   - Serialize `init()`, `gemm_bf16_tiled()`, and `reset_stats()` via an internal `std::mutex`.
   - Reject `ldx < K`, `ldy < N`, and `ldb < K` cleanly with `false`.
   - Ensure an in-flight `xrt::run` in `run_overlay_batch()` is always waited via an RAII guard if `fill_b` throws.
   - Verify with unit tests (invalid strides, 2-thread concurrent silicon GEMM, mid-batch `fill_b` exception recovery).
2. **IEEE-Consistent `f2bf_512()` & SIMD-Transposed `dequant_submatrix_bf16()`**:
   - Preserve quiet NaNs in `lfm3_cpu::f2bf_512()` identically to scalar `f2bf()`.
   - Replace the scalar `tile[j][r]` transpose in `dequant_submatrix_bf16()` with an in-register SIMD 16×16 `uint16_t` transpose writing 256-bit vector stores, maintaining 100% bit-exactness against `dequant_block_row + f2bf`.
   - Verify with expanded unit tests covering NaN/Inf/tie-to-even bit patterns and non-zero `(n0, k0)` submatrix slices.
3. **Full Multi-Slot Prefix Caching & Empirically Tuned Threshold on AIE2**:
   - Enable `new_state()`, `read_state()`, `write_state()`, `write_state_kv()`, and `clear_context()` KV zeroing for host-backed KV caches (`!kv_on_device()`).
   - Pass `lfm3_engine_run --aie2 --state-test --greedy 16` (`STATE_OK`) and observe real `cached_tokens > 0` hits in multi-turn `flm serve lfm3:1.7b`.
   - Measure warm CPU vs AIE2 prefill across `64..512` tokens after SIMD transpose optimization and set `aie2_prefill_min` to the empirical breakeven point.
4. **TTY-Aware, Interrupt-Safe CLI Reasoning Formatting**:
   - Auto-disable ANSI escapes when stdout is not a TTY or `NO_COLOR` is set.
   - Cancel generation cleanly on `SIGINT` via `generate(..., is_cancelled)` so `think_filter_ostream.finish()` always resets terminal color with `\033[0m`.
   - Suppress whitespace-only reasoning blocks (`<think> \t\n </think>`) while preserving leading indentation on non-empty reasoning blocks.
5. **Unified Platform Detection & Out-of-the-Box Linux XRT Build**:
   - Share the platform resolved by `utils::get_device()` with header-inline `utils::is_aie2_host()`, scan `accel0..accel15`, and handle case-insensitive hex PCI IDs.
   - Default `FLM_BUILD_LFM3` to `ON` on Linux XRT when `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_npu.cpp` is present, and fix the `README.md` CMake quick-start commands (`--preset linux-default`) and `docs/aie2-architecture.md` benchmarks.
