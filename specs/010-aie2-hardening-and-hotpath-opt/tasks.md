# Tasks: AIE2 Runtime Hardening, ODR-Safe Scalar Verification, and Decode/Embedding Hot-Path Optimization

**Spec ID**: `010-aie2-hardening-and-hotpath-opt`

- [x] **T001**: Author Spec 010 (`spec.md`, `plan.md`, `tasks.md`).
- [ ] **T002**: Fix `GemmEngine::gemm_bf16_tiled` 5-arg legacy overload stride corruption on padded overlays (`aie2_gemm.hpp`) and add live-silicon regression tests (`256×1024×512`, `256×1024×1024`) in `src/test/aie2_gemm/test_aie2_gemm.cpp`.
- [ ] **T003**: Make `flm::q4nx` ODR-safe across mixed-ISA translation units via `inline namespace avx512`/`scalar`, reuse hidden `thread_local` scratch in `gqa_attention_host`/`gqa_bidirectional_attention_host`/`dense_bf16_matmul`, restore the deleted causal `gqa_attention_host` assertion, and add runtime scalar fallback tests in `src/test/aie2_q4nx_host/`.
- [ ] **T004**: Harden AIE2 bounds checks (`n <= 0`, `MAX_L`, token IDs, `norm_eps`, Q4NX alignment) and eliminate hot-path OpenMP/heap-allocation overhead across `llama_npu`, `qwen3_npu`, `lfm2_npu`, `lfm3_npu`, and `gemma_embedding` (including cached RoPE tables, parallel norms/residuals/GeGLU, and fast-math `gelu_tanh_bf16` clamping).
- [ ] **T005**: Rebuild `src/build-xrt/flm`, live-verify all 5 engines plus `llama3.2:3b` and `embed-gemma:300m` (golden reference, `L = 10..2048`, co-loaded chat+embed, before/after throughput), update `docs/aie2-architecture.md` and Spec 010 docs, verify all local/HRX/symbol-clash/CI suites, push to `origin/main`, and confirm green GitHub Actions workflows.
