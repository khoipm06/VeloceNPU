# Implementation Plan: AIE2 Runtime Hardening, ODR-Safe Scalar Verification, and Decode/Embedding Hot-Path Optimization

**Spec ID**: `010-aie2-hardening-and-hotpath-opt`

## Technical Design

### 1. Stride-Safe 5-Arg `GemmEngine::gemm_bf16_tiled` (`aie2_gemm.hpp`)
- Inside the 5-arg `gemm_bf16_tiled(..., const TileBFiller& fill_b)` forwarding lambda:
  - Call `fill_b(dst, n0, k0, n_valid, k_valid)` as before.
  - When `dst_stride > k_valid`, expand the packed `[n_valid, k_valid]` rows in-place from bottom to top (`for (int r = n_valid - 1; r >= 1; --r) std::memmove(dst + r * dst_stride, dst + r * k_valid, k_valid * sizeof(uint16_t))`). Since `dst_stride > k_valid`, row `r`'s destination lies strictly past the end of all unread rows `0..r-1`, and `prepare_slot()` subsequently zeroes `[k_valid, dst_stride)` on every row.
- Add live-silicon regression checks in `src/test/aie2_gemm/test_aie2_gemm.cpp` verifying the 5-arg overload against `gemm_bf16` on padded overlays (`256 × 1024 × 512`, `256 × 1024 × 1024`).

### 2. ODR-Safe `flm::q4nx`, Restored Causal GQA Check, Scalar Coverage, and Scratch Reuse (`aie2_q4nx_host.hpp`, `src/test/aie2_q4nx_host/`)
- Wrap `flm::q4nx` definitions in `inline namespace avx512` (under `__AVX512F__ && __AVX512BW__ && __AVX512VL__`) vs `inline namespace scalar` (otherwise). All source-level references (`flm::q4nx::*`) remain unchanged while AVX-512 and scalar translation units emit disjoint mangled symbols.
- Annotate `gqa_attention_host`, `gqa_bidirectional_attention_host`, and `dense_bf16_matmul` with `FLM_Q4NX_HIDDEN`, reuse `thread_local` scratch buffers (`scores`, `qf`, `acc`, `xf`) instead of allocating `std::vector` per call/thread, and gate OpenMP parallelism in `dense_bf16_matmul` (`if(static_cast<size_t>(M) * N >= 128)`).
- Restore the deleted `cos >= 0.99999` + finiteness assertion for causal `gqa_attention_host` in `test_aie2_q4nx_host.cpp` and add scalar fallback verification for `dequant_block_row`, `dequant_submatrix_bf16`, `matmul_vec_fused`, `matmul_vec_swiglu_fused`, and `matmul` (Q4_0 signed + Q4_1 unsigned + sliced `ffn_up`/`ffn_gate`).

### 3. Engine Bounds Hardening & Hot-Path Optimization (`llama_npu`, `qwen3_npu`, `lfm2_npu`, `lfm3_npu`, `gemma_embedding`)
- **Bounds & Config**:
  - `llama_npu.cpp` & `qwen3_npu.cpp`: guard `n <= 0`, `static_cast<uint32_t>(current_context_length + n) > MAX_L`, and `ids[t] < 0 || static_cast<uint32_t>(ids[t]) >= desc.vocab_size`.
  - `lfm2_npu.cpp`: store `aie2_rms_eps = config.get<f32>("norm_eps", 1e-5f)` instead of hardcoding `1e-5f`.
  - `lfm3_npu.cpp`: guard `(W.rows % QB_ROWS) == 0 && (W.cols % QB_COLS) == 0` in `linear_proj()`.
  - `gemma_embedding.cpp`: guard `tokens[l] < 0 || static_cast<uint32_t>(tokens[l]) >= vocab_size` in `_aie2_embed()`.
- **Decode & Embedding Hot-Path Reuse**:
  - `llama_npu`, `qwen3_npu`, `lfm2_npu`: store reusable AIE2 activation scratch buffers on `Impl` (`aie2_x_buf`, `aie2_h_buf`, etc.) resized only when `n` grows, and gate the per-token RoPE/KV-write `#pragma omp parallel` with `if(n >= 4)` (using stack `cosv`/`sinv` for `DH <= 256` when `n < 4`).
  - `lfm3_npu`: gate `#pragma omp parallel` in `conv_core()` and `attn_norm_rope_cache()` with `if(n >= 4)` and reuse `thread_local` scratch in `attn_host_core()` (marked static/internal in `.cpp`).
  - `gemma_embedding`: precompute local & global RoPE `(cos, sin)` tables once per `L` (cached on `Impl` up to `MAX_L`), apply per-head RMSNorm + AVX-512 `flm::q4nx::rope_head` without per-token heap allocations, parallelize `apply_rms_norm`/`residual_add`/`element_wise` loops for `L >= 16`, and clamp `gelu_tanh_bf16` inputs for `|x| >= 10.0f`.

### 4. Verification Strategy
- Run `test_aie2_gemm` (CPU-only + live XRT `/dev/accel/accel0`), `test_aie2_q4nx_host` (including scalar fallback + Debug ODR check), `test_lfm3_cpu_fused`, `test_model_list_platform`, `test_think_filter`.
- Rebuild `src/build-xrt/flm`, run `devkit_symbol_clash.py` on merged engine libs, compile-check all 5 engines with `-DFLM_USE_HRX=1`, run `devkit_check.py`, `check_internal_refs.py`, and `.github/script/ci/test_*.py`.
- Run live silicon verification on `llama3.2:3b`, `qwen3:0.6b`, `llama3.2:1b`, `lfm2:1.2b`, `lfm3:1.7b`, and `embed-gemma:300m` (golden reference, `L = 10..2048`, co-loaded chat+embed, and before/after throughput comparison).
- Push to `origin/main` and confirm all GitHub Actions workflows pass.
