# Implementation Plan: AIE2 Dynamic Q4NX L=1 Decode, Hybrid DDR5 Execution, and Cold-Start/Prep Optimization

**Spec ID**: `012-aie2-decode-and-coldstart-perf`

## Technical Design

### 1. Dynamic-Shape 4-Column 14-Core AIE2 Q4NX `L = 1` Matvec Overlay (`aie2-kernels/q4nx_matvec/`)
- **Topology**: 4 NPU1 columns × 7 Shim MM2S weight streams (cols 0, 1, 2 × 2 streams + col 3 × 1 stream) + 1 Shim MM2S activation/header stream (col 3), splitting each weight stream via MemTile across 2 AIE2 compute cores (**14 cores total**).
- **Native Layout Match**: Each MemTile splits two consecutive 5120-byte Q4NX row-blocks (`vblocks=2` interleave `[rb0_cb, rb1_cb]`), so every Shim MM2S stream executes a single contiguous 1D burst transfer directly from existing `vblocks=2` weight buffers with zero stride overhead.
- **Core Kernel (`q4nx_accum_dyn`)**:
  - Uses native AIE2 hardware 4-bit unpack (`aie::load_v<128>` -> `aie::unpack` `int4 -> int8` for Q4_0 signed, `uint4 -> uint8` for Q4_1 unsigned -> `aie::to_float<bfloat16>`) in separate `noinline` functions to prevent register spilling.
  - Accumulates group products and scale/min terms in full FP32 (`x_gsum` passed as FP32), guaranteeing `cosine >= 0.999999` (`max_abs <= 3e-5`).
  - Reads runtime `n_cb = K / 256`, `is_signed`, and per-stream `my_grps` from the fixed 17,536-byte (`4384 × u32`, `K_max = 8192`) activation header in L1 memory.
- **Artifacts**: `src/xclbins_aie2/q4nx_matvec_4col.xclbin` (~90 KB) and `src/xclbins_aie2/q4nx_matvec_4col.bin` (2168 B reference template for `N_ref = 8192, K_ref = 2048`).

### 2. Reusable C++20 `flm::aie2::Q4MatvecEngine` (`flm-dev-kit/FLM_DLL/include/modules/aie2_q4mv.hpp`)
- **Pure CPU-Testable Core**:
  - `parse_q4mv_patch_table()`: locates and validates the 7 `(Y_len, Y_off1, Y_off2)` and 7 `(W_len, W_off1, W_off2)` word offsets in `q4nx_matvec_4col.bin`.
  - `patch_q4mv_insts()`: generates patched NPU instruction words for any `(N, K, w_byte_offset, y_byte_offset)` with `N >= 448, N % 64 == 0` and `256 <= K <= 8192, K % 256 == 0`.
  - `pack_q4mv_x_header()`: writes BF16 `x[0..K-1]`, FP32 `x_gsum[0..K/32-1]` (when unsigned), `n_cb`, `is_signed`, and balanced 7-stream group counts.
  - `compute_hybrid_npu_rows()`: computes 64-row-aligned (or slice-aligned) NPU row split given `(N, K, min_mb, npu_ratio)` respecting `N_npu >= 448` and `N_cpu > 0`.
- **XRT Executor (`Q4MatvecEngine`)**:
  - Initializes opportunistically on the shared `xrt::device*` (1 `xrt::hw_context` slot; safely returns `false` if device slots are full).
  - Provides `alloc_weight_bo(bytes)` returning an RAII `WeightBo` (`xrt::bo::flags::host_only` mapped read/write pointer + BO handle, falling back cleanly if allocation fails).
  - Caches patched `instr_bo` by `(N, K, w_byte_offset)` and automatically splits dispatches exceeding `kQ4MvMaxChunkRows` (`65,536` output rows, matching the 16-bit BD iteration limit) into sequential chunks.
  - Exposes `start_async()` / `finish_async()` with an internal mutex and RAII in-flight wait guard so concurrent callers and exceptions never leave dangling XRT runs.

### 3. Host Kernel & Cold-Start `GemmEngine` Optimizations (`aie2_q4nx_host.hpp`, `aie2_gemm.hpp`)
- **`dequant_submatrix_bf16` (Prefill `prep`)**:
  - Stage each `32 × 256` block into a 16 KB L1-resident `alignas(64) uint16_t tile[32][256]` (stride 512 B, zero 4K L1D set aliasing), then copy 32 contiguous 512-byte rows into `dst`.
  - Add runtime-CPUID-dispatched `__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))` path using `_mm512_cvtne2ps_pbh` (compiled cleanly on GCC/Clang Linux with portable AVX-512F fallback on MSVC/older CPUs).
- **`matmul_vec_fused` / `matmul_vec_swiglu_fused` (Host `L = 1` Decode)**:
  - Pair consecutive row blocks when `W.vblocks == 2` so DRAM accesses walk sequential 5120-byte blocks instead of striding 10 KB.
  - Add runtime-CPUID-dispatched AVX-512 BF16 path (`_mm512_dpbf16_ps` + 16-entry BF16 `vpermw` nibble LUT + `_mm512_cvtne2ps_pbh`) and row-range variants (`rb_begin, rb_end`) for zero-overhead hybrid CPU+NPU splits.
- **`matmul` (`1 < L < prefill_min`)**:
  - Tile over `cb` (`256` columns -> 32 KB L1-resident `dst_cb[256][32]`) and vectorize `X` BF16->FP32 conversion to eliminate L2/L3 cache thrashing on short prompts and tail chunks.
- **`GemmEngine::load_overlay()` (`aie2_gemm.hpp`)**:
  - Pre-fault `a_bo`, `b_bo`, `c_bo` once on overlay initialization (`memset(0)` + initial sync) so cold page faults never hit the first user prefill.
- **Zero-Copy `mmap` Utilities (`aie2_q4nx_host.hpp`)**:
  - `MappedEmbedding`: wraps `mapped_file` to map `model.token_embd.weight` / `model.embed_tokens.weight` directly from `model.q4nx` with `will_need()` batch row prefetching, falling back transparently to `Embedding` if unavailable.
  - `MappedQ4nxReader`: parses the Q4NX JSON header once and maps `model.q4nx` read-only with `MADV_SEQUENTIAL` / `MADV_WILLNEED` so `load_weights()` copies/reorders tensors directly from mapped pages in parallel without intermediate `bytes` allocations.

### 4. Engine Integration (`Aie2LinearRunner`, `lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`, `gemma_embedding`)
- **Unified `Aie2LinearRunner`**:
  - Adds optional `Q4MatvecEngine` (`init_decode_npu()`), `DecodeMode` (`Hybrid`, `Npu`, `Cpu` from `FLM_AIE2_DECODE`), `linear_vec_bo()`, `linear_swiglu_bo()` (treating interleaved 512-row `[up, gate]` slices as one contiguous `(2*I) × D` `vblocks=2` matrix for zero-reorder hybrid execution), and `linear_lm_head_bo()`.
  - Supports `FLM_AIE2_DECODE_VERIFY=1` / `FLM_AIE2_VERIFY=1` and `FLM_AIE2_PROFILE=1` decode telemetry.
- **`lfm3_npu`**:
  - Uses `MappedEmbedding` (eliminates 524 MB heap copy), `MappedQ4nxReader` for parallel zero-double-copy backbone + vision + audio weight loading, persistent `host_only` BOs for `w.proj` and `vblocks=2` `lm_head`, and Hybrid/NPU/CPU `L = 1` decode on `w1+w3`, `w2`, `conv_in`, `lm_head` (plus all projections in `npu` mode).
- **`lfm2_npu`, `llama_npu`, `qwen3_npu`**:
  - Use `MappedEmbedding` (eliminates 268–788 MB heap copy), `MappedQ4nxReader` + parallel zero-copy `vblocks=2` direct reorder (`reorder_q4nx_vblocks2` / `reorder_q4nx_up_gate_vblocks2`), persistent `host_only` BOs for `proj_weights` and `lm_head_weights` on AIE2, and Hybrid/NPU/CPU `L = 1` decode via `Aie2LinearRunner`.
- **`gemma_embedding`**:
  - Uses `MappedEmbedding` (eliminates 403 MB heap copy) while keeping its 2-overlay `GemmEngine` budget untouched (zero `Q4MatvecEngine` contexts) for chat+embedding co-loading.

### 5. Verification Strategy
- CPU unit tests: `src/test/aie2_q4mv/` (BD patcher, x-header packing, hybrid split math, edge cases; live XRT verification when `-DFLM_TEST_ENABLE_XRT=ON`), extended `src/test/aie2_q4nx_host/` (staged/BF16 dequant bit-exactness, paired/BF16 matvec & SwiGLU, `cb`-tiled `matmul`, row-range splits, `MappedEmbedding`, `MappedQ4nxReader`), and `src/test/lfm3_cpu_fused/`.
- Live `/dev/accel/accel0` verification across all 6 LLMs (`lfm3:1.7b`, `lfm3-omni:2b`, `lfm2:1.2b`, `llama3.2:1b`, `llama3.2:3b`, `qwen3:0.6b`) + `embed-gemma:300m` + co-load: verify `hybrid`, `npu`, and `cpu` decode modes (`cosine >= 0.99999`, greedy token equivalence), multimodal vision+audio on `lfm3-omni:2b`, and before/after load, prefill, and decode latency.
- Full CI validation: `devkit_check.py`, `check_internal_refs.py`, `devkit_symbol_clash.py`, CI python unittests, HRX compile check, `.gitignore` & AIE2P table immutability checks, and green GitHub Actions on pushed `HEAD`.
