# Feature Specification: AIE2 Dynamic Q4NX L=1 Decode, Hybrid DDR5 Execution, and Cold-Start/Prep Optimization

**Spec ID**: `012-aie2-decode-and-coldstart-perf`
**Status**: In Progress

## Problem Statement

Empirical profiling of VeloceNPU's five AIE2 (XDNA 1 / NPU1) engines on AMD Ryzen 7 8845H (8 physical Zen 4 AVX-512 cores + 4-column AIE2 NPU, dual-channel DDR5-5600) reveals four concrete performance bottlenecks:

1. **Single-Token Decode (`L = 1`) Runs Strictly on Host CPU and Hits the Single-CCX Read Cap**:
   - All four AIE2 LLM engines (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`) run `L = 1` decode exclusively on the host CPU.
   - Single-CCX 8-core Zen 4 DRAM read bandwidth saturates at ~33.5–36 GB/s on dual-channel DDR5-5600 (`matmul_vec_fused` achieves 25–34 GB/s due to non-contiguous `vblocks=2` block traversal and software FP32 nibble conversion), leaving the NPU's independent Data Fabric / IOMMU port (~30–34 GB/s across 7 of 8 Shim MM2S channels) idle during token generation.
   - No 4-column AIE2 (`NPU1`) quantized Q4NX matvec bitstream exists to execute `L = 1` projections directly on the NPU (for either hybrid CPU+NPU bandwidth aggregation or low-power NPU-only decode).

2. **Prefill Host `prep` Dominates Short- and Medium-Prompt Latency**:
   - During AIE2 BF16 GEMM prefill (`GemmEngine::prepare_slot()`), `flm::q4nx::dequant_submatrix_bf16()` writes 16-row strided 32-byte blocks directly into 4096-byte-strided (`K = 2048`) DMA buffers, causing 100% L1D 8-way set conflict misses and software BF16 rounding overhead (~39 GB/s out; `prep_ms` accounts for 50–71% of `npu_ms` at `L = 48..268`).
   - Overlay DMA BOs (`a_bo`, `b_bo`, `c_bo`) are not pre-faulted in `GemmEngine::init()`, pushing cold page-fault and IOMMU mapping latency onto the first prefill request.

3. **Short-Prompt and Tail-Chunk CPU Fallback (`1 < L < prefill_min`) Thrashes L2/L3 Cache**:
   - `flm::q4nx::matmul()` materializes a full `[K, 32]` FP32 buffer per thread (up to 1 MB/thread = 8 MB across 8 cores for `K = 8192`), spilling out of L1/L2 cache and re-reading it `L/4` times per row-block. On `llama3.2:3b` (`287 = 256 + 31`), the 31-token tail chunk costs 681 ms; on `lfm3-omni:2b` (`88` tokens with image), the 88-token backbone pass costs 634 ms.

4. **Cold-Start Model Load Copies 268–788 MB Token Embedding Tables into Anonymous Heap and Re-Copies Weights**:
   - All five AIE2 engines copy the full BF16 token embedding matrix (`524 MB` for LFM3/Llama-1B, `788 MB` for Llama-3B, `403 MB` for Embed-Gemma, `311 MB` for Qwen3, `268 MB` for LFM2) into anonymous heap RAM on startup even though inference only reads one 4 KB row per token. Under memory pressure on `lfm3-omni:2b` (1.7 GB checkpoint + 524 MB embedding), this anonymous RAM spike triggers kernel page reclaim/swap and degrades cold load (`4.4–6.9 s`) and turn-1 latency.
   - `lfm3_npu::load_weights()` performs hundreds of sequential `std::ifstream` seeks/reads with repeated intermediate `bytes` allocations and triple copies in `lfm3_load_up_gate()` and multimodal encoders.

## Empirical Small-M Overlay Trade-Off

Benchmarking 4-column `M = 64` BF16->FP32 GEMM overlays (`m = 16, k = 64, n = 64`) on `/dev/accel/accel0` established:
- `64x512x512` (`0.182 ms`) is slower than `128x512x512` (`0.168 ms`) due to fixed launch overhead.
- `64x2048x2048` (`0.515 ms`) saves only ~18% NPU wait vs `128x2048x2048` (`0.629 ms`) while requiring identical `B` dequantization and consuming a scarce `hw_context` slot.
- `M = 32` (`m = 8`) is rejected by AIE2's 4×8×4 vectorized BF16 matmul kernel (`m % 16 == 0`).
- Therefore, the 6th `amdxdna` `hw_context` slot is strictly better invested in one universal dynamic-shape 4-column AIE2 Q4NX `L = 1` matvec overlay (~30–34 GB/s sustained, unlocking >50 GB/s aggregate DDR5 bandwidth in hybrid CPU+NPU mode) while accelerating small-M prefill via 1.9× faster `dequant_submatrix_bf16`, L1-tiled `matmul()`, and tuned `prefill_min`.

## Goals & Acceptance Criteria

1. **Dynamic-Shape 4-Column 14-Core AIE2 Q4NX `L = 1` Matvec Overlay (`aie2-kernels/q4nx_matvec/`)**:
   - Reproducible MLIR-AIE / IRON generator producing ONE `.xclbin` (`src/xclbins_aie2/q4nx_matvec_4col.xclbin`) + ONE template `.bin` (`src/xclbins_aie2/q4nx_matvec_4col.bin`), consuming at most **1 `xrt::hw_context` slot** (total <= 6 contexts standalone, degrading gracefully when co-loaded with `gemma_embedding`).
   - Uses 7 of 8 Shim MM2S channels across all 4 NPU1 columns (14 AIE2 vector cores, 2 cores per stream matching native `vblocks=2` Q4NX block interleave) plus 1 Shim MM2S channel for packed activations/runtime header.
   - Handles arbitrary runtime `(N, K)` shapes (`N >= 448, N % 64 == 0`; `256 <= K <= 8192, K % 256 == 0`), BOTH `Q4_0` signed and `Q4_1` unsigned blocks, and non-zero weight BO byte offsets via runtime Shim DMA BD patching.
   - Achieves `cosine >= 0.99999` vs FP32 reference across all representative model shapes (`2048×2048`, `6144×2048`, `7680×2048`, `2048×7680`, `8192×3072`, `3072×8192`, `3072×1024`, `32768×2048`, `32768×3072`).

2. **Reusable `flm::aie2::Q4MatvecEngine` Module & Engine Integration**:
   - Header-only `flm-dev-kit/FLM_DLL/include/modules/aie2_q4mv.hpp` with CPU-testable BD-patching/split planners, persistent `host_only` zero-copy weight BOs, cached `instr_bo` entries, synchronous `matvec_npu()` and asynchronous `start_matvec_async()`/`finish_matvec_async()` with RAII in-flight guards.
   - Selectable runtime decode policy via `FLM_AIE2_DECODE=hybrid|npu|cpu` (default `hybrid`), optional `FLM_AIE2_DECODE_MIN_MB`, `FLM_AIE2_DECODE_NPU_RATIO`, `FLM_AIE2_DECODE_VERIFY=1` / `FLM_AIE2_VERIFY=1` / `LFM3_VERIFY=1`, and `FLM_AIE2_PROFILE=1` / `LFM3_PROFILE=1` telemetry.
   - Wired into `lfm3_npu`, `lfm2_npu`, `llama_npu`, and `qwen3_npu` with zero ABI breaks to public engine headers or AIE2P/HRX paths.

3. **Host Decode, Prefill `prep`, and Cold-Start `mmap` Optimization**:
   - L1-staged + runtime-CPUID-dispatched AVX-512 BF16 (`_mm512_cvtne2ps_pbh`) `dequant_submatrix_bf16()` (bit-exact vs baseline, >= 1.5× faster on 2048-stride tiles) and BO pre-faulting in `GemmEngine::init()`.
   - Paired `vblocks=2` + runtime-CPUID-dispatched AVX-512 BF16 (`_mm512_dpbf16_ps`) `matmul_vec_fused()` and `matmul_vec_swiglu_fused()` (bit-exact / `cosine >= 0.999999`) plus row-range helpers for hybrid CPU+NPU execution.
   - L1-cache-tiled `cb`-blocked `matmul()` for `1 < L < prefill_min`.
   - Zero-copy `mmap` token embedding (`MappedEmbedding` with `will_need()` prompt prefetch and `Embedding` fallback) across all five AIE2 engines, plus single-mapping `MappedQ4nxReader` zero-double-copy weight loading in `lfm3_npu` (cutting cold load time and anonymous heap footprint by 268–788 MB).

4. **Verification & Repository Hygiene**:
   - CPU-only unit tests (`src/test/aie2_q4mv/`, extended `src/test/aie2_q4nx_host/`, `src/test/lfm3_cpu_fused/`) wired into `.github/workflows/cpu-tests.yml`.
   - Live `/dev/accel/accel0` verification across `lfm3:1.7b`, `lfm3-omni:2b` (text + image + audio), `lfm2:1.2b`, `llama3.2:1b`, `llama3.2:3b`, `qwen3:0.6b`, and co-loaded chat + `embed-gemma:300m` confirming `cosine >= 0.99999`, greedy token equivalence, measurable load/prefill/decode speedups, zero `.gitignore` or AIE2P regressions, and green GitHub Actions workflows on final `HEAD`.
