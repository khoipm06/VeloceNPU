# Tasks: Universal Arbitrary-Dimension AIE2 GEMM & Concurrency/Parser Fixes

**Spec ID**: `007-universal-aie2-gemm-and-correctness-fixes`

- [x] **T001**: Author Spec 007 (`spec.md`, `plan.md`, `tasks.md`).
- [x] **T002**: Fix `think_streambuf` multiline leading-whitespace reset on `\r`/`\n` in `src/include/think_filter.hpp` and add regression tests in `src/test/think_filter/test_think_filter.cpp`.
- [x] **T003**: Fix `GemmEngine::loaded_shapes()` and `GemmEngine::stats()` thread-safety by returning mutex-guarded values in `flm-dev-kit/FLM_DLL/include/modules/aie2_gemm.hpp`, update `lfm3_npu.cpp` to use `stats_snapshot()`, and add concurrent accessor tests in `src/test/aie2_gemm/test_aie2_gemm.cpp`.
- [x] **T004**: Extend `flm::aie2::GemmEngine` (`TileJob`, `plan_gemm_tiles`, `TileBFillerStrided`, `gemm_bf16_tiled`, `gemm_bf16`) to support arbitrary positive `(M, K, N)` with tail zero-padding and valid-column output masking, add shared `resolve_overlay_dir()`, and verify with CPU + live `/dev/accel/accel0` silicon tests.
- [x] **T005**: Add `dst_stride` support to `lfm3_cpu::dequant_submatrix_bf16()`, wire `lfm3_npu.cpp` to `resolve_overlay_dir()` and `TileBFillerStrided`, verify `test_lfm3_cpu_fused` + live `lfm3:1.7b` silicon runs, and update `docs/aie2-architecture.md`.
