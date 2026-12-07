# AIE2 (XDNA 1) Architecture & Benchmarks

This document describes VeloceNPU's execution architecture for AMD XDNA 1 / AIE2 NPUs (Phoenix and Hawk Point, PCI device ID `0x1502`).

## Hardware Topology & Constraints

AMD XDNA 1 (`NPU1`) exposes 5 columns (4 compute columns × 4 AIE2 rows = 16 vector cores + 1 memory column), whereas XDNA 2 (`NPU2` / `aie2p`) exposes 8 columns. Upstream FastFlowLM bitstreams in `src/xclbins/` target 8-column `aie2p` layouts and cannot be created as `amdxdna` hardware contexts on `NPU1`.

Two hardware constraints shape the AIE2 runtime design:

1. **Concurrent hardware context limit**: On `amdxdna` (`0.10`, FW `1.5.5.391`), `DRM_IOCTL_AMDXDNA_CREATE_HWCTX` permits at most **6 simultaneous `xrt::hw_context` instances** per device. `Aie2LinearRunner` allocates the single dynamic 4-column Q4NX `L = 1` matvec context (`q4nx_matvec_4col`, 1 slot) first when decode acceleration is enabled, then caps chat prefill GEMM contexts to **4 overlays** (`1 + 4 = 5 <= 6`) so a co-loaded embedding engine can always claim the 6th slot. Conversely, when `gemma_embedding` loads first (passing `(max_k, max_n)` hints and `enable_decode_npu = false`, claiming 2 slots—`128x512x512` and `256x512x2048`), a co-loaded chat engine automatically claims `q4nx_matvec_4col` (slot 3) plus 3 prefill GEMM overlays (slots 4–6, `6 / 6` total) with zero context starvation in either load order.
2. **Accumulation precision**: Accumulating K-tiles in BF16 across large hidden/FFN dimensions introduces noticeable drift over 24+ layers. Both the BF16 GEMM overlays and the Q4NX matvec overlay accumulate in FP32 inside the AIE2 vector array and return FP32 outputs, so host-side reduction rounds from FP32 to BF16 only once per output element.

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
- **Shared Q4NX & BF16 Host Runtime (`flm::q4nx`)**: [flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp](../flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp) provides model-agnostic AVX-512 kernels and memory helpers shared across all five AIE2 engines (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`, `gemma_embedding`, compiled from source on Linux XRT via `src/cmake/devkit_engine.cmake` and `FLM_BUILD_AIE2_ENGINES=ON`):
  - `qmat` views with Q4_0/Q4_1 signedness auto-detection, packed-byte `XOR 0x88` sign-bias folding (skipping zero `mins` loads on Q4_0 blocks), L1-staged (16 KB tile) + runtime-CPUID AVX-512 BF16 (`_mm512_cvtne2ps_pbh`) strided `dequant_submatrix_bf16`, L1 `cb`-tiled `matmul` for short-prompt/tail CPU chunks (`1 < L < prefill_min`), paired `vblocks=2` + runtime AVX-512 BF16 (`_mm512_dpbf16_ps` + 16-entry `vpermw` LUT) `matmul_vec_fused` / `matmul_vec_swiglu_fused` (single-block path on Q4_1 to avoid ZMM register spills), and row-range variants for concurrent hybrid CPU+NPU execution.
  - Zero-copy `mmap` loaders (`MappedEmbedding` with sorted/deduplicated `MADV_WILLNEED` token prefetch and `Embedding` fallback across all five engines, plus single-mapping `MappedQ4nxReader` in `lfm3_npu`) eliminating 268–788 MB of anonymous heap copies on startup, paired with `MADV_HUGEPAGE` (`advise_hugepage`) for host weight buffers and BO pre-faulting inside `GemmEngine::load_overlay()`.
  - Vectorized AVX-512 `bf16_dot_f32`, `bf16_axpy_f32`, `rms_norm_vec`, `residual_add`, `rope_head`, causal GQA attention (`gqa_attention_host`), bidirectional full/sliding-window GQA attention (`gqa_bidirectional_attention_host`), and dense BF16 matmul (`dense_bf16_matmul`).
  - Host-backed `flm_state_api` KV snapshot helpers and `Aie2LinearRunner` (coordinating 16-core `GemmEngine` prefill and 4-column `Q4MatvecEngine` decode within the 6-context hardware budget). ISA-specialized `inline namespace avx512` / `scalar` scopes keep mixed-ISA translation units ODR-safe, and internal helpers holding static or thread-local scratch buffers use ELF hidden visibility (`FLM_Q4NX_HIDDEN`) so co-loaded engine `.so` libraries never share process-wide singletons.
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

### Dynamic 4-Column AIE2 Q4NX `L = 1` Decode (`Q4MatvecEngine`) & Hybrid DDR5 Execution

Benchmarking small-M BF16->FP32 GEMM overlays (`M = 64`, `m = 16, k = 64, n = 64`) on `/dev/accel/accel0` established that `64x512x512` (`0.182 ms`) is slower than `128x512x512` (`0.168 ms`), `64x2048x2048` (`0.515 ms`) saves only ~18% NPU wait over `128x2048x2048` (`0.629 ms`), and `M = 32` (`m = 8`) is incompatible with AIE2's 4×8×4 vectorized BF16 matmul core. Rather than spending a scarce `hw_context` slot on marginal small-M BF16 GEMM tiles, VeloceNPU invests that context slot in one universal dynamic-shape 4-column AIE2 Q4NX `L = 1` matvec overlay:

- **Overlay & Runtime**: Generated by [aie2-kernels/q4nx_matvec/build_aie2_q4mv.py](../aie2-kernels/q4nx_matvec/build_aie2_q4mv.py) into `src/xclbins_aie2/q4nx_matvec_4col.{xclbin,bin}` (~92 KB total) and driven by [flm-dev-kit/FLM_DLL/include/modules/aie2_q4mv.hpp](../flm-dev-kit/FLM_DLL/include/modules/aie2_q4mv.hpp) (`flm::aie2::Q4MatvecEngine`).
- **Architecture**: Uses 7 of 8 Shim MM2S channels across all 4 `NPU1` columns (14 AIE2 vector cores, 2 cores per stream matching native `vblocks=2` Q4NX block interleaving) plus 1 Shim MM2S channel for packed BF16 activations, 1024-byte `x_gsum[256]` FP32 group sums, and a 36-byte runtime control header (`n_cb`, `is_signed`, and 7 per-stream group counts inside a 128-byte tail). Dequantization (both `Q4_0` signed and `Q4_1` unsigned) and FP32 dot-product accumulation run directly inside the AIE2 vector array.
- **Dynamic Runtime BD Patching**: `parse_q4mv_patch_table()` and `patch_q4mv_insts()` patch Shim DMA buffer-descriptor lengths, byte offsets, and `npu_dma_memcpy_nd` offsets for arbitrary runtime `(N, K)` shapes (`N >= 448, N % 64 == 0`; `256 <= K <= 8192, K % 256 == 0`) and non-zero weight BO offsets, caching compiled `instr_bo` buffers per `(w_off, N, K)` key and automatically splitting large vocabularies (e.g., `lm_head` up to `151,936` rows) into multi-chunk dispatches. Standalone silicon verification across 11 representative Q4_0 and Q4_1 shapes (`448×256` to `32768×3072`, `K=8192`, zero and non-zero offsets) measured `cosine >= 0.99999994` vs FP32 reference.
- **Hybrid CPU + NPU DDR5 Bandwidth Aggregation**: Single-token decode is memory-bandwidth-bound on dual-channel DDR5-5600. Reading persistent `host_only` weight BOs concurrently from both the NPU Data Fabric port (`Q4MatvecEngine::start_async`) and the 8 AVX-512 BF16 CPU cores (`matmul_vec_fused_range` / `matmul_vec_swiglu_fused_range`) raises aggregate decode throughput across all four LLM engines (`FLM_AIE2_DECODE=hybrid`, default `FLM_AIE2_DECODE_MIN_MB=14.0`, `FLM_AIE2_DECODE_NPU_RATIO=0.42`):

| Model (`Quant`) | `FLM_AIE2_DECODE=cpu` (AVX-512 BF16 + THP) | `FLM_AIE2_DECODE=npu` (4-col AIE2 only) | `FLM_AIE2_DECODE=hybrid` (Default, `r=0.42, min=14 MiB`) | Hybrid vs CPU | `FLM_AIE2_DECODE_VERIFY=1` Worst Cosine | Greedy Match (`hybrid` vs `cpu`) |
| --- | --- | --- | --- | --- | --- | --- |
| `lfm3:1.7b` (`Q4_0` + `Q4_1` head) | `24.42–26.98 tok/s` | `18.85 tok/s` (`21.3 GB/s`) | `26.27–28.84 tok/s` | `+7.2%` | `0.99999999` | `48 / 48` (and `48 / 48` vs `npu`) |
| `lfm2:1.2b` (`Q4_0`) | `30.12–36.21 tok/s` | `29.62 tok/s` (`22.4 GB/s`) | `39.31–45.57 tok/s` (`43.1–45.3` at `r=0.35`) | `+28.0%` | `0.99999999` | `48 / 48` |
| `llama3.2:1b` (`Q4_1`) | `33.85–35.75 tok/s` | `24.22 tok/s` (`19.4 GB/s`) | `38.48–40.90 tok/s` | `+14.1%` | `0.99999999` | `48 / 48` (and `48 / 48` vs `npu`) |
| `llama3.2:3b` (`Q4_1`) | `9.63–12.75 tok/s` | `11.32 tok/s` (`23.3 GB/s`) | `13.37–14.80 tok/s` (`15.6` at `min=48`) | `+25.9%` | `0.99999996` | `48 / 48` (and `48 / 48` vs `npu`) |
| `qwen3:0.6b` (`Q4_1`) | `~59.9 tok/s` | `17.7–20.2 tok/s` (`11.1 GB/s`) | `~61.2 tok/s` (`lm_head` hybrid) | `+2.1%` | `1.00000000` | exact (`cpu == hybrid == npu`) |

*Note*: The `cpu`/`npu`/`hybrid` A/B sweep above ran back-to-back under identical host conditions (`loadavg ~7.6`, 48 greedy tokens, 2 runs per point; `qwen3:0.6b` `npu` mode verified separately at `loadavg ~13.6`) on an AMD Ryzen 7 8845H (dual-channel DDR5-5600). Pure-NPU mode (`FLM_AIE2_DECODE=npu`) sustains `19.3–23.3 GB/s` across large-layer models (`11.1 GB/s` on small-layer `qwen3:0.6b`) with minimal CPU utilization; `hybrid` mode achieves `79–93%` CPU/NPU overlap (`FLM_AIE2_DECODE_PROFILE=1` reports separate `hybrid_wall_ms`, `npu_host_ms`, `wait`, and `overlap=%` vs `solo_bw` in `npu` mode) on large `ffn_swiglu`, `ffn_down` (`Llama-3B`), and `lm_head` tensors while leaving small `< 14 MiB` projections on AVX-512 host cores to avoid ioctl overhead.

### Cold-Start `mmap` & Prefill `prep` Impact

Combining `MappedEmbedding` (avoiding `268–788 MB` anonymous heap embedding copies across all five AIE2 engines), `MappedQ4nxReader` (single-mapping zero-copy parallel OpenMP weight loading across all four LLM engines `lfm3_npu`, `lfm2_npu`, `llama_npu`, and `qwen3_npu`, reading `< 20 MB` via `read()` syscalls on 400 MB–1.7 GB checkpoints), BO pre-faulting in `GemmEngine::load_overlay()`, L1-staged AVX-512 BF16 `dequant_submatrix_bf16()`, and L1 `cb`-tiled `matmul()` materially improves cold startup and prefill latency on `/dev/accel/accel0`:

- **Model load times**: `lfm3:1.7b` `2.23 s -> 1.52–1.79 s`, `lfm3-omni:2b` `4.41 s -> 1.92–2.32 s` (`2.3×` faster, `-524 MB` anonymous RAM), `lfm2:1.2b` `2.17 s -> 0.94–1.42 s`, `llama3.2:1b` `3.03 s -> 1.37–1.93 s`, `llama3.2:3b` `6.90 s -> 4.26–4.38 s` (`-788 MB` anonymous RAM), `qwen3:0.6b` `2.29 s -> 1.73–1.82 s`.
- **`lfm3-omni:2b`, `lfm3-vl:2b`, & `lfm3-audio:2b` multimodal prefill (`LFM3_PREFILL_MIN=32`)**: On `lfm3-omni:2b`, a red PNG (`88` tokens, `227` NPU calls, `608` dispatches) completes in `prefill_ms = 988.8 ms` (`prep = 446.8 ms`, `wait = 397.1 ms`, `vision_ms = 379.0 ms`, down from `10020.6 ms` / `prep = 6808.3 ms` under cold anonymous-RAM pressure); 1-second 16 kHz audio (`41` tokens) completes in `prefill_ms = 555.0 ms` (`audio_ms = 25.6 ms`, `26.3 tok/s` decode); simultaneous image + audio (`109` tokens) completes in `prefill_ms = 951.8 ms` (`474.6 GFLOP/s`, `27.0 tok/s` decode). Standalone `lfm3-vl:2b` (red PNG -> `"Red"`) and `lfm3-audio:2b` (3-second 440 Hz modulated tone -> `38` audio tokens, `audio_ms = 237.3 ms`, `242.0 GFLOP/s`, `79.0%` hybrid decode overlap) are verified on `/dev/accel/accel0`.
- **Co-loaded chat + embeddings within 6 `hw_context` slots (both load orders)**: Verified `flm serve lfm3:1.7b -e embed-gemma:300m` and `flm serve llama3.2:1b -e embed-gemma:300m` (embeddings first: `2` embedding overlays + `1` Q4MV + `3` chat GEMM = `6 / 6`), as well as reverse load order (`flm serve lfm3:1.7b` first -> `1` Q4MV + `4` chat GEMM = `5 / 6`, then on-demand `/v1/embeddings` `embed-gemma:300m` claiming slot `6 / 6`), achieving `cos = 1.00000000` vs standalone embeddings across interleaved chat and embedding requests.

### LFM3 Multimodal Architecture (`lfm3-vl:2b`, `lfm3-audio:2b`, `lfm3-omni:2b`)

Official LiquidAI multimodal checkpoints (`LiquidAI/LFM3-VL-2B`, `LiquidAI/LFM3-Audio-2B`, `LiquidAI/LFM3-Omni-2B`, pinned by 40-character HuggingFace commit revisions in `src/model_list.json` and `src/model_info.json`) run directly inside the single `lfm3` frontend/backend family without changing the public `lfm3_npu.hpp` ABI:

1. **Streaming C++20 `safetensors -> Q4NX` Converter**: [src/include/models/lfm3/lfm3_q4nx_convert.hpp](../src/include/models/lfm3/lfm3_q4nx_convert.hpp) (also exposed via `src/tools/lfm3_q4nx_convert.cpp`) streams individual tensors from the pulled BF16 `model.safetensors` and writes `model.q4nx` atomically on first model load (`Q4_0` signed for backbone, vision tower, vision projector, audio LFM2, and audio projector linear projections; `Q4_1` unsigned for tied `lm_head.weight`; exact `BF16` for token embeddings, norms, conv taps, biases, vision `patchifier`, and audio downsampler convs).
2. **AIE2-Accelerated Vision & Audio Input Encoders**:
   - **Vision (`flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_vision.hpp`)**: `Lfm3VlVisionModel` (`14` hybrid Conv2d + bidirectional GQA layers, `D=1024`, `I=2560`, `16Q/8KV`, `DH=64`, 2D axial RoPE `theta=1e6`, merge-block patchifier `1536 -> 1024`) followed by `Lfm3VlMultiModalProjector` (`LayerNorm -> Linear(4096->4096) -> GELU -> Linear(4096->2048)`).
   - **Audio (`flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_audio.hpp`)**: 128-bin Slaney log-mel spectrogram (`16 kHz, n_fft=400, hop=160, center=false`) -> `Lfm3OmniDownsampler` (3 stride-2 convolutions `128xT -> 768xceil(T/8)` with valid-frame masking) -> `17`-layer causal LFM2 encoder (`D=768`, `I=1792`, `8Q/4KV`, `DH=96`, `conv_L_cache=3`, sliding window `32`) -> `Lfm3OmniProjector` (`LayerNorm -> Linear(768->2048) -> GELU -> Linear(2048->2048)`).
   - Both encoders dispatch linear projections onto the already-initialized 16-core AIE2 `GemmEngine` (zero additional `xrt::hw_context` allocations), validate exact `<|image|>` (`125030`) and `<|audio|>` (`125031`) placeholder counts, and inject projected BF16 embeddings into `lfm3_npu::prefill()` via ABI-safe `flm::lfm3::MultimodalPayload`.
3. **Content-Hashed Media Prefix Reuse**: `LFM3` hashes media geometry (`(grid_h, grid_w)` / `(num_mel_bins, num_frames)`) together with preprocessed patch/mel bytes per turn into `prompt_reuse_t`, dropping already-cached images and audio clips from follow-up turns (`11.1×` TTFT reduction on `lfm3-vl:2b`, `14.5×` on `lfm3-omni:2b`) while immediately invalidating cached KV state when either media bytes or aspect-ratio geometry change—even when two distinct images produce identical token counts.

## Current Boundaries & Roadmap

1. **Single-Token Decode (`L = 1`) Mode Trade-Offs**: In default `hybrid` mode, projections below `FLM_AIE2_DECODE_MIN_MB` (`14 MiB`) remain on AVX-512 host cores to avoid per-call ioctl overhead, while larger projections split work across CPU and the 4-column AIE2 Q4NX matvec overlay. Pure-NPU mode (`FLM_AIE2_DECODE=npu`) reduces host CPU load but is bounded to `~19–23 GB/s` across the 7 Shim MM2S weight channels.
2. **HRX Runtime on AIE2**: The AIE2 GEMM and Q4NX matvec paths currently use Linux XRT (`libxrt_coreutil`). HRX runtime support on 4-column AIE2 remains gated off until HRX supports 5-column `NPU1` devices.
3. **Audio Output Synthesis**: `lfm3-audio:2b` and `lfm3-omni:2b` implement audio input understanding (ASR / audio QA / combined vision+audio reasoning) with text output; their optional neural audio-output depthformer/codec head is not implemented.
4. **Broader Model Support**: Remaining `aie2p`-only families (such as `qwen2`, `gemma`, `phi4`, and `qwen3.5`) can adopt `flm::q4nx::Aie2LinearRunner`, `flm::aie2::GemmEngine`, and `flm::aie2::Q4MatvecEngine` with the same devkit source-build pattern.
