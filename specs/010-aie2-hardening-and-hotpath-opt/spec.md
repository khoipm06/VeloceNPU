# Feature Specification: AIE2 Runtime Hardening, ODR-Safe Scalar Verification, and Decode/Embedding Hot-Path Optimization

**Spec ID**: `010-aie2-hardening-and-hotpath-opt`
**Status**: In Progress

## Problem Statement

Five correctness, testing, and performance defects exist in the AIE2 runtime and test suites:

1. **Stride Corruption in `GemmEngine::gemm_bf16_tiled` 5-Arg Legacy Overload**:
   - When `plan_gemm_tiles()` dispatches a padded overlay where `job.k_len > job.k_valid` (for example `256 × 1024 × 512` selecting the `256x2048x512` overlay with `dst_stride = 2048`), the 5-argument `GemmEngine::gemm_bf16_tiled(..., const TileBFiller&)` wrapper discards `dst_stride` and invokes `fill_b(dst, n0, k0, n_valid, k_valid)` densely at stride `k_valid`. `prepare_slot()` then zero-pads `[k_valid, dst_stride)` at stride `dst_stride`, corrupting half the output matrix (`cosine = 0.502`, `max_abs = 24.5` on `/dev/accel/accel0`).
2. **Missing Causal GQA Assertion, C++ ODR Violation, and Untested Scalar Fallbacks in `flm::q4nx`**:
   - `src/test/aie2_q4nx_host/test_aie2_q4nx_host.cpp` computes `dot`, `na`, and `nb` for causal `gqa_attention_host()` without asserting the resulting cosine similarity.
   - `src/test/aie2_q4nx_host/CMakeLists.txt` compiles `test_aie2_q4nx_host.cpp` without AVX-512 flags and `avx512_q4nx_checks.cpp` with `-mavx512f -mavx512vl -mavx512bw -mavx512dq`, linking both into one executable while both include `modules/aie2_q4nx_host.hpp`. Both TUs emit weak COMDAT definitions under identical `flm::q4nx::*` mangled names with different implementations (`#if defined(__AVX512F__)` vs `#else`), violating C++ ODR and risking `SIGILL` on non-AVX-512 CPUs under non-inlining builds.
   - The scalar fallback implementations of `dequant_block_row`, `dequant_submatrix_bf16`, `matmul_vec_fused`, `matmul_vec_swiglu_fused`, and `matmul` are never exercised at runtime by `test_aie2_q4nx_host`.
3. **Missing Bounds Checks in AIE2 Engine Entry Points**:
   - `llama_npu::Impl::_aie2_run()` and `qwen3_npu::Impl::_aie2_run()` do not guard `n <= 0`, `current_context_length + n > MAX_L`, or out-of-range token IDs (`ids[t] < 0 || ids[t] >= desc.vocab_size`), risking OOB reads and KV-cache buffer overflows.
   - `gemma_embedding::Impl::_aie2_embed()` does not validate token IDs against `vocab_size`, `lfm2_npu.cpp` hardcodes `kEps = 1e-5f` instead of reading `norm_eps` from config, and `lfm3_npu::Impl::linear_proj()` omits the `(W.rows % QB_ROWS) == 0 && (W.cols % QB_COLS) == 0` alignment guard.
4. **Hot-Path OpenMP & Heap-Allocation Overhead in Decode and Long-Document Embeddings**:
   - During single-token decode (`n == 1`), `llama_npu`, `qwen3_npu`, `lfm2_npu`, and `lfm3_npu` enter unconditional `#pragma omp parallel` regions over 1-iteration token loops (`for (int t = 0; t < 1; ++t)`), allocate temporary `std::vector` buffers on every token and every layer, and `gqa_attention_host` / `dense_bf16_matmul` allocate scratch vectors per thread on every layer call.
   - In `gemma_embedding::_aie2_embed()`, `rope_rms()` allocates `cos_buf`/`sin_buf` on the heap and recomputes 128 `sin`/`cos` values per token on every layer (98,304 calls for `L = 2048`), while `apply_rms_norm`, `residual_add`, and `element_wise` run single-threaded and `gelu_tanh_bf16` lacks a fast-math overflow clamp.
5. **Unverified 3B-Class Model & Embedding Golden-Reference Coverage**:
   - Larger cataloged AIE2 models (`D = 3072`, `I = 8192`, `DH = 128`, such as `llama3.2:3b`) have not been verified live on `/dev/accel/accel0`.

## Goals & Acceptance Criteria

1. **Stride-Safe 5-Arg `GemmEngine::gemm_bf16_tiled`**:
   - Expand contiguous `[n_valid, k_valid]` tiles in-place into row stride `dst_stride` whenever `dst_stride > k_valid` so the 5-argument `TileBFiller` overload produces exact outputs (`cosine >= 0.99995`, `bf16_exact >= 99%`) across padded overlays (`256 × 1024 × 512`, `256 × 1024 × 1024`).
   - Add live-silicon regression tests for padded 5-arg `TileBFiller` shapes in `src/test/aie2_gemm/test_aie2_gemm.cpp`.
2. **ODR-Safe `flm::q4nx` & Complete Unit-Test Coverage**:
   - Separate AVX-512 and scalar definitions of `flm::q4nx` using ISA-selected `inline namespace avx512` / `inline namespace scalar` so mixed-ISA binaries never violate ODR while preserving source API compatibility and zero DSO symbol clashes (`devkit_symbol_clash.py`).
   - Restore the causal `gqa_attention_host` cosine/finiteness assertion in `test_aie2_q4nx_host.cpp` and add runtime scalar fallback tests covering `dequant_block_row`, `dequant_submatrix_bf16`, `matmul_vec_fused`, `matmul_vec_swiglu_fused`, and `matmul`.
   - Reuse hidden `thread_local` scratch buffers inside `gqa_attention_host`, `gqa_bidirectional_attention_host`, and `dense_bf16_matmul` and gate OpenMP parallelism for tiny matrices (`M * N < 128`).
3. **Engine Bounds Hardening & Hot-Path Optimization**:
   - Add `n <= 0`, `current_context_length + n > MAX_L`, and token-ID bounds checks to `llama_npu`, `qwen3_npu`, and `gemma_embedding`; read `norm_eps` from config in `lfm2_npu`; guard Q4NX block alignment in `lfm3_npu::Impl::linear_proj`.
   - Gate single-token OpenMP loops (`if(n >= 4)`) and reuse scratch buffers across calls in `llama_npu`, `qwen3_npu`, `lfm2_npu`, and `lfm3_npu`.
   - Cache local/global RoPE tables, parallelize norms/residuals/GeGLU, and clamp `gelu_tanh_bf16` inputs in `gemma_embedding::_aie2_embed()`.
4. **Live Silicon & CI Verification**:
   - Verify all five AIE2 engines plus `llama3.2:3b` (`D = 3072, I = 8192, DH = 128`) with `FLM_AIE2_VERIFY=1` / `FLM_AIE2_PROFILE=1` on `/dev/accel/accel0`, confirm `embed-gemma:300m` matches the golden reference (`src/test/gemma_embedding/test.cpp`) and boundary lengths (`L = 10..2048`) with measurable decode and embedding speedups, pass all local/HRX/symbol-clash/CI checks, and confirm green GitHub Actions workflows on pushed `HEAD`.
