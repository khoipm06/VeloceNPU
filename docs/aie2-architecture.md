# AIE2 (XDNA 1) Architecture & Benchmarks

This document describes VeloceNPU's execution architecture for AMD XDNA 1 / AIE2 NPUs (Phoenix and Hawk Point, PCI device ID `0x1502`).

## Hardware Topology & Constraints

AMD XDNA 1 (`NPU1`) exposes 5 columns (4 compute columns × 4 AIE2 rows = 16 vector cores + 1 memory column), whereas XDNA 2 (`NPU2` / `aie2p`) exposes 8 columns. Upstream FastFlowLM bitstreams in `src/xclbins/` target 8-column `aie2p` layouts and cannot be created as `amdxdna` hardware contexts on `NPU1`.

Two hardware constraints shape the AIE2 runtime design:

1. **Concurrent hardware context limit**: On `amdxdna` (`0.10`, FW `1.5.5.391`), `DRM_IOCTL_AMDXDNA_CREATE_HWCTX` permits at most **6 simultaneous `xrt::hw_context` instances** per device. The AIE2 GEMM engine therefore ships **5 overlays** and loads accelerated overlays opportunistically after the mandatory universal base tile (`128x512x512`).
2. **Accumulation precision**: Accumulating K-tiles in BF16 across large hidden/FFN dimensions introduces noticeable drift over 24 layers. Each AIE2 overlay accumulates in FP32 inside the AIE2 array and returns FP32 outputs (`C[M, N] = A[M, K] @ B[N, K]^T`), so host-side multi-K-tile reduction rounds from FP32 to BF16 only once per output element.

## Reusable 16-Core GEMM Module

The execution engine is implemented in [flm-dev-kit/FLM_DLL/include/modules/aie2_gemm.hpp](../flm-dev-kit/FLM_DLL/include/modules/aie2_gemm.hpp) as a model-agnostic C++20 module (`flm::aie2::GemmEngine`), paired with reproducible MLIR-AIE / IRON overlay sources in [aie2-kernels/gemm_bf16/](../aie2-kernels/gemm_bf16/README.md) and compiled binaries in `src/xclbins_aie2/` (~467 KB total).

### Overlay Catalog

| Overlay | Shape `(M, K, N)` | Core Tile `(m, k, n)` | Measured Latency | Measured Throughput | Cosine vs FP32 |
| --- | --- | --- | --- | --- | --- |
| `gemm_bf16_128x512x512` | `128 × 512 × 512` | `32 × 64 × 64` | `0.148 ms` | `454.1 GFLOP/s` | `1.00000012` |
| `gemm_bf16_128x2048x2048` | `128 × 2048 × 2048` | `32 × 64 × 64` | `0.594 ms` | `1808.6 GFLOP/s` | `0.99999988` |
| `gemm_bf16_256x512x2048` | `256 × 512 × 2048` | `64 × 64 × 32` | `0.370 ms` | `1451.3 GFLOP/s` | `1.00000012` |
| `gemm_bf16_256x2048x512` | `256 × 2048 × 512` | `64 × 64 × 32` | `0.368 ms` | `1458.5 GFLOP/s` | `1.00000012` |
| `gemm_bf16_256x2048x2048` | `256 × 2048 × 2048` | `64 × 64 × 32` | `1.056 ms` | `2033.9 GFLOP/s` | `1.00000036` |

### Tiling & Pipelining

- **Deterministic Planner (`flm::aie2::plan_gemm_tiles`)**: Decomposes arbitrary positive `(M, K, N)` into minimum-cost tile dispatches across the loaded overlays, preserving zero-waste tiling for multiples of 512 and cleanly zero-padding partial `M`, `K`, and `N` tails with valid-column output masking (`cosine = 1.0`, `bf16_exact >= 99.9%` verified on live `/dev/accel/accel0` across shapes from `1×1×1` and `73×500×700` to `256×2048×11008`).
- **Weight-Format Agnosticism**: `GemmEngine::gemm_bf16_tiled()` accepts a caller-supplied stride-aware `TileBFillerStrided` callback filling valid row-major BF16 submatrices `[n_valid, k_valid]` (row stride `dst_stride`). In `lfm3_npu`, an OpenMP AVX-512 submatrix dequantizer (`lfm3_cpu::dequant_submatrix_bf16`) uses an in-register 16×16 SIMD transpose (~56.2 GB/s output bandwidth on DDR5-5600) to unpack Q4NX weight slices directly into DMA-mapped BO memory.
- **Double-Buffered Async Execution & Concurrency Safety**: Each overlay holds ping-pong `A`, `B`, and `C` host-only DMA BOs bound to two `xrt::run` handles. While tile `t` executes on the 16 AIE2 cores, the host dequantizes tile `t + 1` into the opposite BO and accumulates/converts tile `t - 1`'s FP32 output. `GemmEngine` serializes concurrent callers via an internal mutex, returns synchronized value snapshots from `loaded_shapes()` and `stats()`, validates leading-dimension bounds (`ldx >= K`, `ldy >= N`, `ldb >= K`), and waits any in-flight `xrt::run` via an RAII guard if a `TileBFiller` throws mid-batch.
- **Single Shared XRT Device**: `GemmEngine::init()` reuses `npu_xclbin_manager::get_device()` rather than opening a second `xrt::device`.

## LFM3-1.7B End-to-End Verification

All measurements below were collected on an AMD Ryzen 7 8845H (8 physical AVX-512 cores + 4-column AIE2 NPU, FW `1.5.5.391`, `amdxdna 0.10`) running `FastFlowLM/LFM3-1.7B-NPU2` via `lfm3_engine_run`:

- **Coverage**: All 142 Q4 linear projections across all 24 layers (`conv_in`, `conv_out`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `w1`, `w3`, `w2`) execute on the 16 AIE2 cores for chunks `n >= LFM3_PREFILL_MIN` (default `96`, tuned to the empirical CPU-vs-AIE2 breakeven point; shorter chunks stay on the AVX-512 host path).
- **Per-Projection Numerical Accuracy (`LFM3_VERIFY=1`, 256 tokens)**: 142/142 projections verified against CPU FP32 reference; worst-case cosine similarity = `0.99999684`.
- **Multi-Slot Prefix Caching (`flm_state_api`)**: Host-backed KV and convolution state snapshots are enabled on AIE2 (`lfm3_engine_run --aie2 --state-test --greedy 16` passes; multi-turn `flm serve lfm3:1.7b` reuses 151/171 cached tokens, cutting turn-2 TTFT from `0.865 s` to `0.228 s`, **3.8×** faster).

| Prompt Length | 8-Core AVX-512 CPU | 16-Core AIE2 NPU | Speedup | Effective NPU GFLOP/s |
| --- | --- | --- | --- | --- |
| `96` tokens | `916 ms` (`104.8 tok/s`) | `728 ms` (`131.9 tok/s`) | `1.26×` | `404.6 GFLOP/s` |
| `128` tokens | `753–1108 ms` | `711–958 ms` | `1.06–1.16×` | `414.8–556.1 GFLOP/s` |
| `256` tokens | `1483–1520 ms` | `892–1027 ms` (`249–287 tok/s`) | `1.48–1.66×` | `796.1–875.1 GFLOP/s` |
| `512` tokens | `3022–3247 ms` | `1904–2003 ms` (`256–269 tok/s`) | `1.59–1.62×` | `829.2–867.3 GFLOP/s` |

### Single-Token Decode Optimization (Fused AVX-512 Q4NX Matvec)

For single-token decode (`L = 1`), `lfm3_cpu::matmul_vec_fused()` avoids materializing an intermediate FP32 weight buffer (`dst[K][32]`) by accumulating `sum_c x[c] * q[r][c]` directly in AVX-512 registers and folding each 32-column group's `scale` and `min` once per group (`s * sum(x*q) + z * sum(x)`):

| Benchmark (`LFM3-1.7B-NPU2`, 64 greedy decode tokens after 256-token AIE2 prefill) | Decode Time | Throughput | Speedup | Logit Cosine vs Baseline | Greedy Token Match |
| --- | --- | --- | --- | --- | --- |
| Unfused `dequant_block_row` + `matmul` | `4078 ms` | `15.69 tok/s` | `1.00×` | baseline | `64 / 64` |
| Fused AVX-512 `matmul_vec_fused` | `2454 ms` | `26.08 tok/s` | `1.66×` | `0.9999999984` (`99.99%` bit-exact) | `64 / 64` |

## Current Boundaries & Roadmap

1. **Single-Token Decode (`L = 1`)**: Runs on the host CPU (AVX-512). AIE2 NPU decode requires dedicated INT4/Q4 matvec bitstreams to stay memory-bandwidth-efficient at batch size 1.
2. **HRX Runtime on AIE2**: The AIE2 GEMM path currently uses Linux XRT (`libxrt_coreutil`). HRX runtime support on 4-column AIE2 remains gated off until HRX supports 5-column `NPU1` devices.
3. **Multimodal LFM3-2B (`VL`, `Audio`, `Omni`)**: Genuine LiquidAI multimodal checkpoints (`LFM3-VL-2B`, `LFM3-Audio-2B`, `LFM3-Omni-2B`) pair the LFM3 language backbone with dedicated CLIP-architecture vision/audio projector checkpoints (`mmproj`, 319–458 tensors). Supporting them requires Q4NX multimodal weight conversion, vision/audio encoder graphs, and image/audio token embedding injection into `lfm3_npu::prefill()`.
4. **Broader Model Support**: Because `flm::aie2::GemmEngine` supports arbitrary positive `(M, K, N)` with no model-specific coupling, any other model family or multimodal encoder can adopt the same 16-core AIE2 prefill backend by supplying its weight-tile dequantizer callback.
