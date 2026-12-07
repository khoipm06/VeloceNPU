# AIE2 (XDNA 1) Architecture & Benchmarks

This document describes VeloceNPU's execution architecture for AMD XDNA 1 / AIE2 NPUs (Phoenix and Hawk Point, PCI device ID `0x1502`).

## Hardware Topology & Constraints

AMD XDNA 1 (`NPU1`) exposes 5 columns (4 compute columns × 4 AIE2 rows = 16 vector cores + 1 memory column), whereas XDNA 2 (`NPU2` / `aie2p`) exposes 8 columns. Upstream FastFlowLM bitstreams in `src/xclbins/` target 8-column `aie2p` layouts and cannot be created as `amdxdna` hardware contexts on `NPU1`.

Two hardware constraints shape the AIE2 runtime design:

1. **Concurrent hardware context limit**: On `amdxdna` (`0.10`, FW `1.5.5.391`), `DRM_IOCTL_AMDXDNA_CREATE_HWCTX` permits at most **6 simultaneous `xrt::hw_context` instances** per device. The AIE2 GEMM engine therefore ships **5 overlays** and loads accelerated overlays opportunistically after the mandatory universal base tile (`128x512x512`). Engines with narrower projections can pass `(max_k, max_n)` hints via `select_overlays_for_dims()` so unused oversized overlays are skipped (e.g., `gemma_embedding` loads 2 overlays—`128x512x512` and `256x512x2048`—leaving 4 `hw_context` slots available for a co-loaded chat engine).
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

- **Deterministic Planner (`flm::aie2::plan_gemm_tiles`)**: Decomposes arbitrary positive `(M, K, N)` into minimum-cost tile dispatches across the loaded overlays, preferring exact non-padded tiles when latency is comparable while allowing padded large tiles to replace fragmented `128x512x512` dispatches (e.g. `1024`-wide projections in Qwen3-0.6B), with valid-column output masking (`cosine = 1.0`, `bf16_exact >= 99.9%` verified on live `/dev/accel/accel0` across shapes from `1×1×1` and `73×500×700` to `256×2048×11008`).
- **Shared Q4NX & BF16 Host Runtime (`flm::q4nx`)**: [flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp](../flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp) provides model-agnostic AVX-512 kernels shared across all five AIE2 engines (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`, `gemma_embedding`, compiled from source on Linux XRT via `src/cmake/devkit_engine.cmake` and `FLM_BUILD_AIE2_ENGINES=ON`):
  - `qmat` views with Q4_0/Q4_1 signedness auto-detection, packed-byte `XOR 0x88` sign-bias folding (skipping zero `mins` loads on Q4_0 blocks), 16×16 SIMD-transposed strided `dequant_submatrix_bf16`, precomputed per-group `x_gsum`, 2× unrolled FMA accumulators in `matmul_vec_fused`, and single-barrier fused SwiGLU decode (`matmul_vec_swiglu_fused`).
  - Vectorized AVX-512 `bf16_dot_f32`, `bf16_axpy_f32`, `rms_norm_vec`, `residual_add`, `rope_head`, causal GQA attention (`gqa_attention_host`), bidirectional full/sliding-window GQA attention (`gqa_bidirectional_attention_host`), and dense BF16 matmul (`dense_bf16_matmul`).
  - Host-backed `flm_state_api` KV snapshot helpers and `Aie2LinearRunner` (supporting both Q4NX and dense BF16 projections with shape-budgeted overlay selection). ISA-specialized `inline namespace avx512` / `scalar` scopes keep mixed-ISA translation units ODR-safe, and internal helpers holding static or thread-local scratch buffers use ELF hidden visibility (`FLM_Q4NX_HIDDEN`) so co-loaded engine `.so` libraries never share process-wide singletons.
- **Weight-Format Agnosticism**: `GemmEngine::gemm_bf16_tiled()` accepts a caller-supplied stride-aware `TileBFillerStrided` callback filling valid row-major BF16 submatrices `[n_valid, k_valid]` (row stride `dst_stride`), unpacking Q4NX weight slices directly into DMA-mapped BO memory (~56.2 GB/s output bandwidth on DDR5-5600), while its 5-argument `TileBFiller` wrapper expands row stride in-place when dispatching padded overlays (`dst_stride > k_valid`).
- **Double-Buffered Async Execution & Concurrency Safety**: Each overlay holds ping-pong `A`, `B`, and `C` host-only DMA BOs bound to two `xrt::run` handles. While tile `t` executes on the 16 AIE2 cores, the host dequantizes tile `t + 1` into the opposite BO and accumulates/converts tile `t - 1`'s FP32 output. `GemmEngine` serializes concurrent callers via an internal mutex, returns synchronized value snapshots from `loaded_shapes()` and `stats()`, validates leading-dimension bounds (`ldx >= K`, `ldy >= N`, `ldb >= K`), and waits any in-flight `xrt::run` via an RAII guard if a `TileBFiller` throws mid-batch.
- **Single Shared XRT Device**: `GemmEngine::init()` reuses `npu_xclbin_manager::get_device()` rather than opening a second `xrt::device`.

## Multi-Family End-to-End Verification

All five AIE2-enabled engines (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`, `gemma_embedding`, covering 21 catalog models including text, vision, audio-input, omni, and embeddings) were verified on an AMD Ryzen 7 8845H (8 physical AVX-512 cores + 4-column AIE2 NPU, FW `1.5.5.391`, `amdxdna 0.10`) with live `/dev/accel/accel0` execution, per-projection FP32 reference checking (`FLM_AIE2_VERIFY=1` / `LFM3_VERIFY=1`), hardware active-time deltas, `flm serve` multi-turn prefix cache eviction/resume cycles, and co-loaded chat + embeddings serving:

| Model (`Engine`) | NPU Prefill / Encode Speed | Decode Speed (`L=1`) | Verified Projections | Worst Cosine vs FP32 | Effective NPU GFLOP/s | Prefix Cache / Co-Load |
| --- | --- | --- | --- | --- | --- | --- |
| `lfm2:1.2b` (`lfm2_npu`) | `407–462 tok/s` | `45.6–50.4 tok/s` | `184 / 184` | `0.99999672` | `898–926 GFLOP/s` | Prefix cache verified (147/189 tok resumed); co-load chat switch verified |
| `llama3.2:1b` (`llama_npu`) | `337–447 tok/s` | `37.3–53.4 tok/s` | `224 / 224` | `0.99999531` | `739–938 GFLOP/s` | Prefix cache verified (160/200 tok resumed) |
| `llama3.2:3b` (`llama_npu`) | `77.9 tok/s` (`D=3072, I=8192`) | `15.1–16.6 tok/s` | `392 / 392` | `0.99999558` | `461–544 GFLOP/s` | 28-layer 3B Q4_1 live verification (`DH=128`) |
| `qwen3:0.6b` (`qwen3_npu`) | `302–387 tok/s` | `64.0–93.3 tok/s` | `392 / 392` | `0.99999626` | `304–314 GFLOP/s` | Prefix cache verified (150/196 tok resumed); co-loaded with `embed-gemma:300m` (`4 overlays`, concurrent requests verified) |
| `lfm3:1.7b` (`lfm3_npu`) | `206–287 tok/s` | `27.6–36.1 tok/s` | `284 / 284` | `0.99999706` | `653–875 GFLOP/s` | Prefix cache verified (151/171 tok resumed) |
| `lfm3-vl:2b` (`lfm3_npu`) | `vision 1342 ms` (`192 tok`), total `2582 ms` | `29.2 tok/s` | `227 / 227` | `0.99998729` | `400–473 GFLOP/s` | Real OCR + shape/color perception; HTTP prefix cache dropped 1 image (`290/311` cached, **11.1×** TTFT speedup); rejects audio (`HTTP 400`) |
| `lfm3-audio:2b` (`lfm3_npu`) | `audio 220–278 ms` (`54–63 tok`), total `756 ms` | `30.8 tok/s` | `246 / 246` | `0.99999718` | `378–486 GFLOP/s` | Verbatim speech transcription & audio QA; rejects image (`HTTP 400`) |
| `lfm3-omni:2b` (`lfm3_npu`) | `94–99 tok/s` (`vision 1254–1576 ms` + `audio 227–257 ms`) | `22.6–25.8 tok/s` | `473 / 473` | `0.99999612` | `424–476 GFLOP/s` | Simultaneous image + audio in one request; HTTP prefix cache dropped 1 image + 1 audio (`368/397` cached, **14.5×** TTFT speedup); same-shape image hash invalidation verified |
| `embed-gemma:300m` (`gemma_embedding`) | `664–865 tok/s` (628–2048 tok docs, fused QKV, cached RoPE, 2 overlays) | `15–22 ms` (<32 tok AVX-512 fallback) | `96 / 96` | `0.99999999` (`1.00000000` at 2048 tok) | `166–233 GFLOP/s` | Golden reference `cos=0.998417`, `L=10..2048` `NPU vs host cos >= 0.99982`, concurrent co-load & dynamic 1-overlay fallback verified |

### LFM3-1.7B Scaling & Fused Decode Detail

Measurements collected via `lfm3_engine_run` on `FastFlowLM/LFM3-1.7B-NPU2`:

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

For single-token decode (`L = 1`), `flm::q4nx::matmul_vec_fused()` and `flm::q4nx::matmul_vec_swiglu_fused()` (shared by `lfm3_cpu.hpp`, `lfm2_npu`, `llama_npu`, and `qwen3_npu`) avoid materializing an intermediate FP32 weight buffer (`dst[K][32]`) by folding Q4_0 signed nibbles via packed-byte `XOR 0x88` + group-level `-8 * scale * x_gsum` (skipping zero `mins` loads), precomputing per-group `x_gsum` once per token, unrolling FMA accumulators 2×, and fusing `ffn_up` + `ffn_gate` + SwiGLU into a single OpenMP region:

| Benchmark (`LFM3-1.7B-NPU2`, 64 greedy decode tokens after 256-token AIE2 prefill) | Decode Time | Throughput | Speedup | Logit Cosine vs Baseline | Greedy Token Match |
| --- | --- | --- | --- | --- | --- |
| Unfused `dequant_block_row` + `matmul` | `4078 ms` | `15.69 tok/s` | `1.00×` | baseline | `64 / 64` |
| Fused AVX-512 `matmul_vec_fused` | `2454 ms` | `26.08 tok/s` | `1.66×` | `0.9999999984` (`99.99%` bit-exact) | `64 / 64` |

### LFM3 Multimodal Architecture (`lfm3-vl:2b`, `lfm3-audio:2b`, `lfm3-omni:2b`)

Official LiquidAI multimodal checkpoints (`LiquidAI/LFM3-VL-2B`, `LiquidAI/LFM3-Audio-2B`, `LiquidAI/LFM3-Omni-2B`, pinned by 40-character HuggingFace commit revisions in `src/model_list.json` and `src/model_info.json`) run directly inside the single `lfm3` frontend/backend family without changing the public `lfm3_npu.hpp` ABI:

1. **Streaming C++20 `safetensors -> Q4NX` Converter**: [src/include/models/lfm3/lfm3_q4nx_convert.hpp](../src/include/models/lfm3/lfm3_q4nx_convert.hpp) (also exposed via `src/tools/lfm3_q4nx_convert.cpp`) streams individual tensors from the pulled BF16 `model.safetensors` and writes `model.q4nx` atomically on first model load (`Q4_0` signed for backbone, vision tower, vision projector, audio LFM2, and audio projector linear projections; `Q4_1` unsigned for tied `lm_head.weight`; exact `BF16` for token embeddings, norms, conv taps, biases, vision `patchifier`, and audio downsampler convs).
2. **AIE2-Accelerated Vision & Audio Input Encoders**:
   - **Vision (`flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_vision.hpp`)**: `Lfm3VlVisionModel` (`14` hybrid Conv2d + bidirectional GQA layers, `D=1024`, `I=2560`, `16Q/8KV`, `DH=64`, 2D axial RoPE `theta=1e6`, merge-block patchifier `1536 -> 1024`) followed by `Lfm3VlMultiModalProjector` (`LayerNorm -> Linear(4096->4096) -> GELU -> Linear(4096->2048)`).
   - **Audio (`flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_audio.hpp`)**: 128-bin Slaney log-mel spectrogram (`16 kHz, n_fft=400, hop=160, center=false`) -> `Lfm3OmniDownsampler` (3 stride-2 convolutions `128xT -> 768xceil(T/8)` with valid-frame masking) -> `17`-layer causal LFM2 encoder (`D=768`, `I=1792`, `8Q/4KV`, `DH=96`, `conv_L_cache=3`, sliding window `32`) -> `Lfm3OmniProjector` (`LayerNorm -> Linear(768->2048) -> GELU -> Linear(2048->2048)`).
   - Both encoders dispatch linear projections onto the already-initialized 16-core AIE2 `GemmEngine` (zero additional `xrt::hw_context` allocations), validate exact `<|image|>` (`125030`) and `<|audio|>` (`125031`) placeholder counts, and inject projected BF16 embeddings into `lfm3_npu::prefill()` via ABI-safe `flm::lfm3::MultimodalPayload`.
3. **Content-Hashed Media Prefix Reuse**: `LFM3` hashes media geometry (`(grid_h, grid_w)` / `(num_mel_bins, num_frames)`) together with preprocessed patch/mel bytes per turn into `prompt_reuse_t`, dropping already-cached images and audio clips from follow-up turns (`11.1×` TTFT reduction on `lfm3-vl:2b`, `14.5×` on `lfm3-omni:2b`) while immediately invalidating cached KV state when either media bytes or aspect-ratio geometry change—even when two distinct images produce identical token counts.

## Current Boundaries & Roadmap

1. **Single-Token Decode (`L = 1`)**: Runs on the host CPU (AVX-512). AIE2 NPU decode requires dedicated INT4/Q4 matvec bitstreams to stay memory-bandwidth-efficient at batch size 1.
2. **HRX Runtime on AIE2**: The AIE2 GEMM path currently uses Linux XRT (`libxrt_coreutil`). HRX runtime support on 4-column AIE2 remains gated off until HRX supports 5-column `NPU1` devices.
3. **Audio Output Synthesis**: `lfm3-audio:2b` and `lfm3-omni:2b` implement audio input understanding (ASR / audio QA / combined vision+audio reasoning) with text output; their optional neural audio-output depthformer/codec head is not implemented.
4. **Broader Model Support**: Remaining `aie2p`-only families (such as `qwen2`, `gemma`, `phi4`, and `qwen3.5`) can adopt `flm::q4nx::Aie2LinearRunner` and `flm::aie2::GemmEngine` with the same devkit source-build pattern.
