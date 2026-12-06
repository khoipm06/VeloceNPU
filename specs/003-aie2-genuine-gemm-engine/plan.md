# Implementation Plan: Genuine 16-Core AIE2 BF16->FP32 GEMM Engine for LFM3

**Spec ID**: `003-aie2-genuine-gemm-engine`

## Architecture

### 1. Reproducible AIE2 Kernel Builder (`aie2-kernels/gemm_bf16/`)
- Target `aie.iron.device.NPU1` (4 compute columns × 4 rows = 16 AIE2 tiles, 4 MemTiles, 4 ShimDMA channels).
- Kernel computes `C[M, N] = A[M, K] @ B[N, K]^T` with `bfloat16` inputs (`b_col_maj=True` matches row-major `B[N, K]`) and `float32` output, using 4D `TensorAccessPattern` for `A`/`B`/`C` and 4D MemTile S2MM un-tiling (`dims_from_stream` on `ObjectFifo::join()`).
- Five compiled overlays placed in `src/xclbins_aie2/`:
  - `gemm_bf16_128x512x512.{xclbin,bin}` (`m=32, k=64, n=64`) — mandatory universal base tile
  - `gemm_bf16_128x2048x2048.{xclbin,bin}` (`m=32, k=64, n=64`) — fast 128-row large tile (~1.39 TFLOP/s)
  - `gemm_bf16_256x2048x2048.{xclbin,bin}` (`m=64, k=64, n=32`) — peak 256-row large tile (~1.61 TFLOP/s)
  - `gemm_bf16_256x2048x512.{xclbin,bin}` (`m=64, k=64, n=32`) — fast N=512 / N-remainder tile (~1.05 TFLOP/s)
  - `gemm_bf16_256x512x2048.{xclbin,bin}` (`m=64, k=64, n=32`) — fast K-remainder tile (~0.91 TFLOP/s)
- Kept strictly <= 5 overlays (below `amdxdna`'s 6 concurrent `hw_context` hardware limit on `NPU1`).

### 2. Deep Reusable Module (`flm-dev-kit/FLM_DLL/include/modules/aie2_gemm.hpp`)
- **Pure Planning Seam (`flm::aie2::plan_gemm_tiles`)**: Given `(M, K, N)` and the set of loaded overlay shapes, produces a deterministic sequence of `TileJob { overlay_idx, m0, m_valid, k0, n0, k_len, n_len }` minimizing estimated dispatch latency while covering every `(m, k, n)` coordinate exactly once. Testable without XRT or hardware.
- **Async Double-Buffered Execution (`flm::aie2::GemmEngine`)**:
  - Each loaded overlay holds `xrt::hw_context`, `xrt::kernel("MLIR_AIE")`, `instr_bo`, and ping-pong DMA buffers `A_bo[2]`, `B_bo[2]`, `C_bo[2]` with pre-bound `xrt::run run[2]`.
  - Executes tiles grouped by overlay: while `run[cur]` runs on AIE2, the host fills `A_bo[nxt]` (when `k0`/`m0` changes) and `B_bo[nxt]` (via caller's `TileBFiller` callback) and syncs them to device; after `run[cur].wait()` returns `ERT_CMD_STATE_COMPLETED`, launches `run[nxt].start()` immediately before syncing `C_bo[cur]` and accumulating FP32 outputs / converting to BF16.
  - Single-K-tile projections write BF16 directly via AVX-512 round-to-nearest-even; multi-K-tile projections accumulate in FP32 and round to BF16 once.
- **Cross-Platform Safety**: XRT code is gated under `#if !defined(_WIN32) && !defined(FLM_USE_HRX)`. Other targets compile the pure planner and stub `GemmEngine::ready() == false`.

### 3. Native `lfm3_npu` Integration (`flm-dev-kit/FLM_DLL/detail/lfm3_npu/`)
- Add `lfm3_cpu::dequant_submatrix_bf16()` using AVX-512F/VL/BW/DQ + FMA (portable across `flags.mk` without requiring AVX512-BF16) to dequantize any `[n0..n0+n_tile, k0..k0+k_tile]` slice of `qmat` directly to row-major BF16 with OpenMP parallelism across row-blocks.
- In `lfm3_npu::Impl::Impl()`, detect `npu_instance->get_device_gen() == npu_device::device_npu1` (or `LFM3_PREFILL=aie2`), initialize `aie2_gemm` from `xclbins_aie2/`, and bypass AIE2P 8-column xclbins.
- In `lfm3_npu::Impl::init_decode()`, bypass AIE2P `layer.xclbin` on `device_npu1`.
- Route all 9 Q4 linear projections through `linear_proj()` with optional `LFM3_VERIFY=1` numerical comparison and `LFM3_PROFILE=1` throughput reporting.

### 4. Cleanup & Source Build Wiring
- Remove `aie2_silicon_accelerator.hpp`, `src/xclbins/LFM3-1.7B-NPU2/layer_npu1.{xclbin,bin}`, and `CATALOG_ALLOW` entry in `devkit_check.py`.
- Restore clean `LFM3::generate()` delegation to `_shared_generate()` in `modeling_lfm3.cpp`.
- Add `FLM_BUILD_LFM3` option and `xclbins_aie2` install rule in `src/CMakeLists.txt`.
