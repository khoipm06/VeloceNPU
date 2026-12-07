# Implementation Plan: AIE2 Runtime Hardening, Host Prefix Cache & SIMD Weight Prep

**Spec ID**: `006-aie2-hardening-prefix-cache-and-simd`

## Module Seams & Architectural Changes

### 1. `flm-dev-kit/FLM_DLL/include/modules/aie2_gemm.hpp`
- Add `mutable std::mutex mtx_` inside `GemmEngine` protecting `init()`, `gemm_bf16_tiled()`, `reset_stats()`, and add a thread-safe `GemmStats stats_snapshot() const`.
- Add leading-dimension checks (`ldx >= K`, `ldy >= N` in `gemm_bf16_tiled`, `ldb >= K` in `gemm_bf16`).
- Add a lightweight RAII `InFlightRunGuard` inside `run_overlay_batch()` tracking the active `xrt::run*`; on scope exit before normal `wait()`, it calls `wait()` in a `noexcept` block so no NPU job outlives its caller or BO mutation.

### 2. `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_cpu.hpp`
- Fix `f2bf_512(__m512 v)` with integer NaN detection (`_mm512_cmpgt_epu32_mask(_mm512_and_si512(u, 0x7FFFFFFF), 0x7F800000)` -> `(u >> 16) | 0x0040`), invariant even under `-ffast-math`.
- Add helper `transpose_16x16_u16_store(uint16_t* dst, size_t stride, const __m256i r[16])` using AVX2 16-bit/32-bit/64-bit unpacks and 128-bit lane permutes to transpose two 16×16 BF16 blocks per `half` directly from registers and emit 32 contiguous `_mm256_storeu_si256` vector stores into `dst`.

### 3. `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_npu.cpp`
- Add small internal host-KV helpers (`host_kv_zero`, `host_kv_read`, `host_kv_write`) built directly on `kv_rows_copy` / `kv_rows_fits` / `std::memset` when `!kv_on_device()`, keeping the exact upstream `kv_rows_*` device-sync path untouched when `kv_on_device()` is true.
- Update `new_state()`, `read_state()`, `write_state()`, `write_state_kv()`, and `clear_context()` to work uniformly on both device-backed and host-backed KV caches.
- Benchmark warm CPU vs AIE2 prefill across `64..512` tokens after the SIMD transpose change and set `aie2_prefill_min` to the empirical breakeven point.

### 4. `src/include/think_filter.hpp` & `src/runner/runner.cpp`
- In `think_streambuf`, buffer leading whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) while `in_think_ && !header_emitted_` and emit it (trimmed of leading line breaks) only when a non-whitespace character arrives; discard it cleanly on closing tag or `finish()`.
- Add `cli_stdout_supports_ansi()` (POSIX `isatty(STDOUT_FILENO)` / Win32 console mode check + `NO_COLOR` respect).
- In `Runner::run()`, install a scoped `SIGINT` handler around `generate(...)` toggling a `volatile sig_atomic_t` cancellation flag passed to `auto_chat_engine->generate(meta_info, generate_limit, stream, is_cancelled)` so Ctrl-C exits generation cleanly, calls `think_filter_ostream.finish()`, and restores normal terminal color.

### 5. `src/include/utils/npu_platform.hpp`, `src/common/npu_platform.cpp`, `src/CMakeLists.txt`, Docs
- Add a header-inline `detail::cached_detected_platform()` atomic populated by `npu_platform.cpp::get_device()` and consulted by `is_aie2_host()`, expand `probe_linux_pci_device_id()` to `accel0..accel15`, and make `platform_from_pci_device_id()` case-insensitive.
- Default `FLM_BUILD_LFM3` to `ON` on Linux XRT when `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_npu.cpp` exists, and use target-consistent `aiebu` linking in `src/cmake/lfm3_source.cmake`.
- Update `README.md` (`--preset linux-default`) and `docs/aie2-architecture.md` (updated benchmarks, tuned `LFM3_PREFILL_MIN`, prefix cache support).

## Verification Strategy

- Unit tests: `test_aie2_gemm` (CPU + live silicon concurrency/stride/exception), `test_lfm3_cpu_fused` (NaN + non-zero submatrix + fused decode), `test_think_filter` (whitespace-only + ANSI helper), `test_model_list_platform` (PCI ID case + cached host consistency).
- End-to-end hardware tests: `lfm3_engine_run --aie2 --state-test --ckpt-test --split-prefill --greedy 16`, warm CPU-vs-AIE2 crossover sweep, real PTY `SIGINT` mid-`<think>` & `/think` test, non-TTY piped `flm run`, and multi-turn `flm serve lfm3:1.7b` prefix cache hit verification.
- Fresh default CMake configure (`cmake -S src --preset linux-default -B <dir>`) verifying `FLM_BUILD_LFM3=ON` automatically without extra flags.
- CI static & GitHub Actions verification: `devkit_check.py`, `check_internal_refs.py`, `unittest` CI suite, `CPU Tests`, `Build and Test`, `Security scan`.
