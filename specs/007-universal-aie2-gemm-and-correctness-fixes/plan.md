# Implementation Plan: Universal Arbitrary-Dimension AIE2 GEMM & Concurrency/Parser Fixes

**Spec ID**: `007-universal-aie2-gemm-and-correctness-fixes`

## Module Seams & Data Flow

### 1. `src/include/think_filter.hpp`
- Inside `think_streambuf::process_char(char c)` for the `in_think_` pre-header newline short-circuit (`!header_emitted_ && pending_.empty() && (c == '\r' || c == '\n') && c != end_tag_[0]`), clear `leading_ws_.clear()` before returning so horizontal indentation never bleeds across blank lines.

### 2. `flm-dev-kit/FLM_DLL/include/modules/aie2_gemm.hpp`
- Change `loaded_shapes()` to return `std::vector<OverlayShape>` by value under `std::lock_guard<std::mutex> lock(mtx_)`.
- Change `stats()` to return `GemmStats` by value under `std::lock_guard<std::mutex> lock(mtx_)` (identical to `stats_snapshot()`).
- Extend `TileJob` with `int k_valid = 0` and `int n_valid = 0` alongside `m_valid`, `k_len` (`ov.K`), and `n_len` (`ov.N`).
- Extend `plan_gemm_tiles(M, K, N, overlays)`:
  - Reject only `M <= 0 || K <= 0 || N <= 0 || overlays.empty()`.
  - Partition `K` (and `N`) into coarse `kLargeTileK` (`2048`) blocks while `rem >= 2048`, then `kTileUnitK` (`512`) blocks while `rem >= 512`, then at most one partial remainder block `(pos, rem)` where `0 < rem < 512`.
  - For each `(k_blk, n_blk)`, allow overlay `ov` if:
    - For `k_blk >= kTileUnitK`: `(k_blk % ov.K) == 0`; else (`0 < k_blk < kTileUnitK`): `ov.K >= k_blk` (1 iteration).
    - For `n_blk >= kTileUnitN`: `(n_blk % ov.N) == 0`; else (`0 < n_blk < kTileUnitN`): `ov.N >= n_blk` (1 iteration).
  - Emit `TileJob` entries with `k_valid = std::min(ov.K, k_blk - dk)` and `n_valid = std::min(ov.N, n_blk - dn)`.
  - Verify exact coordinate coverage: every `(m, k, n) in [0, M) x [0, K) x [0, N)` appears in exactly one `TileJob`.
- Add `TileBFillerStrided = std::function<void(uint16_t* dst, int dst_stride, int n0, int k0, int n_valid, int k_valid)>`:
  - `prepare_slot()` copies `[0..m_valid) x [0..k_valid)` from `X` into `a_map[slot]` and zeroes `[k_valid..k_len)` per valid row and `[m_valid..ov.M)` tail rows.
  - `prepare_slot()` invokes `fill_b(b_map[slot], job.k_len, job.n0, job.k0, job.n_valid, job.k_valid)` and automatically zeroes `[k_valid..k_len)` per valid weight row and `[n_valid..n_len)` tail rows.
  - `run_overlay_batch()` writes/accumulates strictly `job.n_valid` elements per valid row from `c_src + r * job.n_len`.
  - `needs_k_accum` checks `j.k_valid < K`.
  - Retain the 5-argument `TileBFiller` overload forwarding to `TileBFillerStrided` when `K % kTileUnitK == 0 && N % kTileUnitN == 0` (returning `false` otherwise so unstrided callers cannot write out of bounds).
  - Update `gemm_bf16()` to use `TileBFillerStrided` so dense BF16 GEMM handles arbitrary positive `(M, K, N)`.
- Add `inline std::string resolve_overlay_dir(const std::string& exec_path)` checking `<exec_path>/xclbins_aie2`, canonical `<exec_path>/xclbins/../xclbins_aie2`, `<exec_path>/../share/flm/xclbins_aie2`, and `<exec_path>/../xclbins_aie2`.

### 3. `flm-dev-kit/FLM_DLL/detail/lfm3_npu/{lfm3_cpu.hpp, lfm3_npu.cpp}` & Docs
- Add optional `int dst_stride = -1` parameter (defaulting to `k_tile`) to `lfm3_cpu::dequant_submatrix_bf16()` so callers can dequantize non-512-aligned Q4NX tiles directly into 512-padded DMA BOs.
- Use `flm::aie2::resolve_overlay_dir(config.exec_path)` and `aie2_gemm->stats_snapshot()` in `lfm3_npu.cpp`, and pass `TileBFillerStrided` to `gemm_bf16_tiled`.
- Update `docs/aie2-architecture.md` with universal `(M, K, N)` capabilities and live silicon verification results.

## Verification Strategy

- `src/test/think_filter`: add multiline whitespace reset regression tests; run via CTest.
- `src/test/aie2_gemm`: test both CPU-only (CI mode) and `-DFLM_TEST_ENABLE_XRT=ON` live `/dev/accel/accel0` silicon across arbitrary non-512 shapes (`1x1x1`, `73x500x700`, `128x768x1152`, `256x2048x256`, `256x2048x11008`, `256x1152x6912`) + concurrent `stats()`/`loaded_shapes()` stress.
- `src/test/lfm3_cpu_fused`: verify strided `dequant_submatrix_bf16(..., dst_stride)` bit-exactness and padding preservation.
- Rebuild `src/build-xrt` and verify `lfm3:1.7b` end-to-end (`LFM3_VERIFY=1`, `lfm3_engine_run --aie2 --state-test --greedy 16`).
