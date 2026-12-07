# Feature Specification: AIE2 AVX-512 Runtime Optimization, Kernel Deduplication, and Embeddings Engine

**Spec ID**: `009-aie2-simd-opt-and-embeddings`
**Status**: In Progress

## Problem Statement

After Spec 008 brought four LLM families (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`) onto AMD XDNA 1 (`aie2`), three architectural and capability gaps remain:

1. **Host Kernel Bottlenecks & Code Duplication**:
   - Profiling `lfm2:1.2b` and `llama3.2:1b` on `/dev/accel/accel0` shows 54–62% of NPU prefill time spent in host weight preparation (`prep_ms`), and `dequant_submatrix_bf16` / `matmul_vec_fused` still load and process zero `mins` planes on Q4_0 signed weights (10% wasted DRAM bandwidth per 5120-byte block).
   - Single-token decode (`L = 1`) computes `ffn_up`, `ffn_gate`, and `swiglu_bf16` across three separate OpenMP barriers and intermediate buffers, recomputes group sums `x_gsum` inside every row-block `rb`, and accumulates into only two FMA chains per block.
   - `gqa_attention_host`, `rms_norm_vec`, `residual_add`, `rope_head`, and `lfm3_npu`'s `attn_host_core` execute scalar BF16↔FP32 loops with no AVX-512 vectorization.
   - `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_cpu.hpp` duplicates ~400 lines of Q4NX AVX-512 kernels already maintained in `flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp`.
2. **Missing AIE2 Embeddings Support**:
   - `embed-gemma:300m` (`gemma_embedding`) currently only runs on `aie2p` (loading 8-column `mm.xclbin`, `attn_full_mask.xclbin`, `sliding_attn.xclbin`, and `mv.xclbin`), leaving AIE2 users without local OpenAI `/v1/embeddings` (`flm serve -e embed-gemma:300m`) support. Yet `gemma_embedding`'s weights are pure row-major BF16 matrices directly compatible with `flm::aie2::GemmEngine::gemm_bf16()`.

## Goals & Acceptance Criteria

1. **Optimized & Deduplicated `flm::q4nx` AVX-512 Runtime**:
   - Precompute per-group `x_gsum` once per matvec, skip zero `mins` loads for Q4_0 signed blocks in both `matmul_vec_fused` and `dequant_submatrix_bf16`, and 2× unroll FMA accumulators in `matmul_vec_fused`.
   - Add fused `matmul_vec_swiglu_fused(out, W_up, W_gate, x)` executing interleaved `ffn_up`/`ffn_gate` + SwiGLU in one OpenMP region without intermediate buffers, and wire it into `lfm2_npu`, `llama_npu`, `qwen3_npu`, and `lfm3_npu` for `n == 1` decode.
   - Vectorize `rms_norm_vec`, `residual_add`, `rope_head`, `bf16_dot_f32`, `bf16_axpy_f32`, and `gqa_attention_host` (and `lfm3_npu::Impl::attn_host_core`) with AVX-512.
   - Deduplicate `lfm3_cpu.hpp` to reuse `flm::q4nx` primitives from `aie2_q4nx_host.hpp` while preserving full `test_lfm3_cpu_fused` compatibility.
   - Verify all new and optimized primitives in `src/test/aie2_q4nx_host/` against scalar FP32 references (cosine >= `0.999999`, exact edge-case handling) and measure live decode/prefill throughput improvements on `/dev/accel/accel0`.
2. **Genuine 16-Core AIE2 Embeddings Engine (`gemma_embedding` / `embed-gemma:300m`)**:
   - Add `gemma_embedding` to `FLM_BUILD_AIE2_ENGINES` in `src/CMakeLists.txt`.
   - Implement genuine 16-core AIE2 execution in `flm-dev-kit/FLM_DLL/detail/gemma_embedding/` when `npu->get_device_gen() == npu_device::device_npu1` without altering the upstream AIE2P path:
     - Host-backed BF16 weight/activation buffers (no 8-column AIE2P bitstreams loaded).
     - `flm::aie2::GemmEngine::gemm_bf16()` dispatch for all linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_gate_proj`, `down_proj`, `dense_1`, `dense_2`) with AVX-512 dense BF16 fallback for short inputs (`L < prefill_min` or `FLM_AIE2_PREFILL=host`), `FLM_AIE2_VERIFY=1` FP32 cosine verification, and `FLM_AIE2_PROFILE=1` telemetry.
     - AVX-512 bidirectional full and sliding-window (`W = 257`, `|k - q| <= 256`, `scale = 0.0625f`) attention matching `FLM_Xclbin/Embedding_Gemma`.
   - Verify standalone dense BF16 GEMM and bidirectional sliding/full attention in `src/test/aie2_q4nx_host/`.
3. **Live Silicon End-to-End Verification & Catalog Admission**:
   - Pull real `FastFlowLM/Embedding-Gemma-300M-NPU2` and verify on `/dev/accel/accel0`:
     - `FLM_AIE2_VERIFY=1`: all AIE2 GEMM projections verified (`worst_cosine >= 0.99995`), `runtime_active_time` delta > 0.
     - Standalone `flm serve -e embed-gemma:300m` OpenAI `/v1/embeddings` returns unit-norm 768-dim vectors with strong semantic separation (paraphrases vs unrelated text) across both short and long (>300-token, sliding-window-spanning) inputs.
     - Co-loaded `flm serve qwen3:0.6b -e embed-gemma:300m` serves both `/v1/chat/completions` and `/v1/embeddings` simultaneously within `amdxdna`'s 6-`hw_context` limit.
   - Admit `embed-gemma:300m` on `aie2` in `src/model_list.json`, update `test_model_list_platform.cpp`, `README.md`, and `docs/aie2-architecture.md`, and pass all local + GitHub Actions CI checks.
