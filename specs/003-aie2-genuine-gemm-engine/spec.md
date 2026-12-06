# Feature Specification: Genuine 16-Core AIE2 BF16->FP32 GEMM Engine for LFM3

**Spec ID**: `003-aie2-genuine-gemm-engine`
**Status**: Completed

## Problem Statement

Prior AIE2 (`NPU1` / Hawk Point / Phoenix, 4 compute columns × 4 rows = 16 AIE2 tiles) support for `LFM3-1.7B` forced `LFM3_PREFILL=host` and `LFM3_DECODE=host`, running 100% of inference on CPU while dispatching an unused dummy vector during `LFM3::insert()` and overwriting the first 2048 vocabulary logits in `LFM3::generate()` through a sourceless `layer_npu1.xclbin` via a duplicate `xrt::device(0)`. That added latency without contributing real model compute and required a `CATALOG_ALLOW` bypass in `.github/script/ci/devkit_check.py`.

## Goals & Acceptance Criteria

1. **Reproducible 16-Core AIE2 BF16->FP32 GEMM Overlays**:
   - Provide an MLIR-AIE / IRON generator (`aie2-kernels/gemm_bf16/build_aie2_gemm.py`) targeting `NPU1` (4 compute columns × 4 rows) computing `C[M, N] = A[M, K] @ B[N, K]^T` with `bf16` inputs and `float32` outputs.
   - Ship a compact, verified overlay set in `src/xclbins_aie2/` (`128x512x512`, `128x2048x2048`, `256x512x2048`, `256x2048x512`, `256x2048x2048`, ~467 KB total) outside AIE2P `src/xclbins/`.
   - Every compiled overlay achieves cosine similarity >= `0.99999` vs FP32 reference on `/dev/accel/accel0`.
2. **Deep Reusable C++ GEMM Module (`flm-dev-kit/FLM_DLL/include/modules/aie2_gemm.hpp`)**:
   - Model-agnostic interface (`gemm_bf16_tiled` with caller-supplied weight tile filler + `gemm_bf16` dense overload) supporting arbitrary `(M, K, N)` where `K % 512 == 0` and `N % 512 == 0`, with zero-padded `M` tiling and full FP32 K-accumulation (rounding to BF16 once at output).
   - Shares the existing `xrt::device*` from `npu_xclbin_manager::get_device()` (no duplicate device handles).
   - Double-buffers DMA BOs (`A`, `B`, `C`) to overlap CPU weight preparation/dequantization and output accumulation with asynchronous NPU execution.
   - Respects AIE2 hardware context limits gracefully: loads mandatory base tile `128x512x512` first and loads accelerated overlays opportunistically if hardware context slots are available.
   - Compiles cleanly on all four CI targets (`lin-xrt`, `lin-hrx`, `win-xrt`, `win-hrx`).
3. **Native Integration in `lfm3_npu`**:
   - On `device_npu1` (AIE2) or `LFM3_PREFILL=aie2`, `lfm3_npu` initializes `aie2_gemm` from `xclbins_aie2/` and skips AIE2P 8-column `mm/dequant/attn/layer.xclbin`.
   - Prefill (`n >= LFM3_PREFILL_MIN`, default `64`) dispatches all Q4 linear projections (`conv_in`, `conv_out`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `w1`, `w3`, `w2`) on the 16 physical AIE2 cores using fast AVX-512 Q4NX -> row-major BF16 submatrix dequantization.
   - Supports `LFM3_VERIFY=1` (inline numerical oracle check against CPU `lfm3_cpu::matmul`) and `LFM3_PROFILE=1` (real NPU dispatch counts, wall time, and effective GFLOP/s).
4. **Purge Placebo Dispatch & Clean Packaging**:
   - Delete `src/include/aie2_silicon_accelerator.hpp`, `src/xclbins/LFM3-1.7B-NPU2/layer_npu1.{xclbin,bin}`, and the `layer_npu1.xclbin` `CATALOG_ALLOW` entry in `devkit_check.py`.
   - Remove `aie2_accel`, `setenv("LFM3_PREFILL", "host")`, and the duplicated `LFM3::generate()` loop from `modeling_lfm3.{hpp,cpp}`.
   - Add `-DFLM_BUILD_LFM3=OFF` source-build option and `xclbins_aie2` install rule in `src/CMakeLists.txt`.
5. **Empirical Verification**:
   - Standalone C++ unit tests in `src/test/aie2_gemm/` (CPU tiling planner tests run in hosted `.github/workflows/cpu-tests.yml`, plus live `/dev/accel/accel0` silicon accuracy & multi-K tests when hardware is present).
   - End-to-end verification on real `FastFlowLM/LFM3-1.7B-NPU2` weights via `lfm3_engine_run` and `flm`: per-projection cosine >= `0.9999`, greedy decode token agreement with CPU reference, non-zero NPU active time delta, and measured CPU vs AIE2 prefill benchmarks.

## Empirical Verification Results (AMD Ryzen 7 8845H, XDNA 1 / AIE2)

- **Raw Overlay Silicon Throughput (`build_aie2_gemm.py --verify --iters 20`)**:
  - `128x512x512`: `0.148 ms` (`454.1 GFLOP/s`), cosine `1.00000012`, `99.99%` BF16 exact
  - `128x2048x2048`: `0.594 ms` (`1808.6 GFLOP/s`), cosine `0.99999988`, `99.98%` BF16 exact
  - `256x512x2048`: `0.370 ms` (`1451.3 GFLOP/s`), cosine `1.00000012`, `99.99%` BF16 exact
  - `256x2048x512`: `0.368 ms` (`1458.5 GFLOP/s`), cosine `1.00000012`, `99.98%` BF16 exact
  - `256x2048x2048`: `1.056 ms` (`2033.9 GFLOP/s`), cosine `1.00000036`, `99.97%` BF16 exact
- **Full `LFM3-1.7B-NPU2` End-to-End Prefill (142 linear projections across 24 layers)**:
  - Per-projection inline verification (`LFM3_VERIFY=1`, 256 tokens): 142/142 projections verified, worst cosine = `0.99999739`.
  - `128` tokens: CPU `745 ms` vs AIE2 NPU `724 ms` (`1.03x`), final logit cosine `0.99989950`, 16/16 greedy token match, `550.9 GFLOP/s` effective.
  - `256` tokens: CPU `1483 ms` vs AIE2 NPU `938 ms` (`1.58x`), final logit cosine `0.99991478`, 16/16 greedy token match, `875.1 GFLOP/s` effective.
  - `512` tokens: CPU `3022 ms` vs AIE2 NPU `1904 ms` (`1.59x`), final logit cosine `0.99992869`, 16/16 greedy token match, `867.3 GFLOP/s` effective.
  - `--split-prefill --ckpt-test`: `CKPT_OK` with identical greedy tokens across split prefix continuation.
  - `flm run lfm3:1.7b` (`FLM_BUILD_LFM3=ON`): resolved `xclbins_aie2/` automatically, dispatched 142 projections / 528 NPU jobs on a 75-token prompt, and streamed `<think>...</think>` with clean ANSI formatting.
