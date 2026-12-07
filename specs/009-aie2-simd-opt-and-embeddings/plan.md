# Implementation Plan: AIE2 AVX-512 Runtime Optimization, Kernel Deduplication, and Embeddings Engine

**Spec ID**: `009-aie2-simd-opt-and-embeddings`

## Architecture & Module Seams

### 1. Optimized `flm::q4nx` AVX-512 Kernels (`flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp`)
- **Q4NX Dequant & Matvec**:
  - `dequant_submatrix_bf16`: skip loading `mins` (`zb0/zb1`) and use `_mm512_mul_ps` instead of `_mm512_fmadd_ps(..., z)` when `m.is_signed == true` (Q4_0 zero min planes).
  - `matmul_vec_fused`: precompute `x_gsum[cb * 8 + g]` once in a thread-local buffer before the OpenMP loop; unroll the 32-column group loop 2× with dual accumulator pairs (`ga0a/ga0b`, `ga1a/ga1b`) to saturate Zen 4's dual FMA pipes; skip `mins` loads and `xgv * z` FMAs when `W.is_signed`.
  - `matmul_vec_swiglu_fused(uint16_t* out, const qmat& W_up, const qmat& W_gate, const uint16_t* x)`: single OpenMP parallel loop over `rb in [0, row_blocks)` sharing `xf` and `x_gsum`, computing both `up` and `gate` 32-row outputs from adjacent interleaved slices and immediately applying `f2bf(bf2f(f2bf(siluf(gate))) * bf2f(f2bf(up)))` (matching exact BF16 intermediate rounding semantics) in-register.
- **AVX-512 BF16 Primitives & Attention**:
  - `bf16_dot_f32(const float* a_f32, const uint16_t* b_bf16, int n)` and `bf16_axpy_f32(float* acc, float p, const uint16_t* v_bf16, int n)`: 16-wide AVX-512 BF16→FP32 (`_mm512_slli_epi32(_mm512_cvtepu16_epi32(...), 16)`) with 2× unrolling and scalar tail.
  - Vectorize `rms_norm_vec`, `residual_add`, `rope_head`, and `gqa_attention_host` (using `bf16_dot_f32` and `bf16_axpy_f32`).
  - Add reusable `dense_bf16_matmul(uint16_t* y, int ldy, const uint16_t* w, int ldw, const uint16_t* x, int ldx, int M, int K, int N)` and `gqa_bidirectional_attention_host(...)` (supporting both full bidirectional and symmetric sliding-window `|k - q| < W` masks with configurable `scale`) for BF16 encoder models such as `gemma_embedding`.

### 2. `lfm3_cpu.hpp` Deduplication & Multi-Engine Fused SwiGLU Integration
- Replace duplicated Q4NX/elementwise implementations in `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_cpu.hpp` with thin forwarding aliases into `flm::q4nx` (`#include "modules/aie2_q4nx_host.hpp"`, propagating `FLM_Q4NX_HOST_STANDALONE` when `LFM3_CPU_STANDALONE` is defined).
- Update `lfm3_npu::Impl::attn_host_core` to use `flm::q4nx::bf16_dot_f32` and `flm::q4nx::bf16_axpy_f32`.
- Use `matmul_vec_swiglu_fused` for single-token (`n == 1`) FFN execution in `lfm3_npu`, `lfm2_npu`, `llama_npu`, and `qwen3_npu`.

### 3. Genuine 16-Core AIE2 Embeddings Engine (`gemma_embedding`)
- Add `gemma_embedding` to `FLM_BUILD_AIE2_ENGINES` in `src/CMakeLists.txt` (both `flm_add_devkit_engine(gemma_embedding)` and install target filtering).
- In `flm-dev-kit/FLM_DLL/detail/gemma_embedding/gemma_embedding_detail.hpp` and `gemma_embedding.cpp`:
  - Guard `#ifndef VERBOSE` so `-DVERBOSE=0` compiles cleanly.
  - Detect `is_aie2 = (npu != nullptr && npu->get_device_gen() == npu_device::device_npu1)`.
  - On `is_aie2`: allocate host `buffer<bf16>` weights and scratch buffers without calling `npu->register_xclbin(...)` for 8-column bitstreams; initialize `flm::aie2::GemmEngine` via `resolve_overlay_dir(config.exec_path)` (reusing `npu->get_device()`, supporting `FLM_AIE2_PREFILL`, `FLM_AIE2_PREFILL_MIN` default `32` for dense BF16, `FLM_AIE2_VERIFY`, and `FLM_AIE2_PROFILE`).
  - Guard `proj_weights[layer_idx].sync_to_device()` in `load_weights()` with `if (proj_weights[layer_idx].has_bo())`.
  - Implement `_aie2_embed(std::vector<int>& tokens)` executing the exact 24-layer EmbeddingGemma forward pass: embeddings → 24× (input RMSNorm, Q/K/V dense BF16 linear via AIE2/AVX-512, per-head Q/K RMSNorm + local/global RoPE, bidirectional sliding `W=257` or full attention `scale=0.0625f`, O proj, post-attn RMSNorm + residual, pre-FFN RMSNorm, up|gate proj, GeGLU `element_wise`, down proj, post-FFN RMSNorm + residual) → final RMSNorm → mean pooling → `dense_1` (3072×768) → `dense_2` (768×3072) → L2 norm.

### 4. Verification & Catalog Update
- Expand `src/test/aie2_q4nx_host/` (and verify `src/test/lfm3_cpu_fused/`) covering all optimized/new kernels.
- Live `/dev/accel/accel0` benchmarks comparing pre- and post-Spec 009 decode and prefill latency across `lfm2:1.2b`, `llama3.2:1b`, `qwen3:0.6b`, and `lfm3:1.7b`.
- Pull `FastFlowLM/Embedding-Gemma-300M-NPU2`, verify `FLM_AIE2_VERIFY=1` (`worst_cosine >= 0.99995`), `runtime_active_time` delta > 0, standalone `flm serve -e embed-gemma:300m` semantic similarity, and co-loaded `flm serve qwen3:0.6b -e embed-gemma:300m`.
- Add `"aie2"` to `embed-gemma:300m` in `src/model_list.json`, expand `test_model_list_platform.cpp`, update `README.md` and `docs/aie2-architecture.md`, verify `devkit_check.py`, `check_internal_refs.py`, all CI python tests, HRX compile check, and green GitHub Actions CI.
