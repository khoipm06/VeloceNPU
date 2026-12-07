# Tasks: AIE2 AVX-512 Runtime Optimization, Kernel Deduplication, and Embeddings Engine

**Spec ID**: `009-aie2-simd-opt-and-embeddings`

- [x] **T001**: Author Spec 009 (`spec.md`, `plan.md`, `tasks.md`).
- [x] **T002**: Optimize `flm::q4nx` AVX-512 kernels (`aie2_q4nx_host.hpp`: precomputed `x_gsum`, Q4_0 zero-min skipping, 2× unrolled `matmul_vec_fused`, fused `matmul_vec_swiglu_fused`, AVX-512 `bf16_dot_f32`/`bf16_axpy_f32`/`rms_norm_vec`/`residual_add`/`rope_head`/`gqa_attention_host`, dense BF16 matmul, and bidirectional attention) and add unit tests in `src/test/aie2_q4nx_host/`.
- [x] **T003**: Deduplicate `lfm3_cpu.hpp` onto `flm::q4nx`, vectorize `lfm3_npu` attention, wire `matmul_vec_swiglu_fused` for single-token decode across `lfm3_npu`, `lfm2_npu`, `llama_npu`, and `qwen3_npu`, and verify live A/B throughput + accuracy on `/dev/accel/accel0`.
- [ ] **T004**: Add `gemma_embedding` to `FLM_BUILD_AIE2_ENGINES` (`src/CMakeLists.txt`) and implement genuine 16-core AIE2 BF16 GEMM + bidirectional sliding/full attention execution in `flm-dev-kit/FLM_DLL/detail/gemma_embedding/`.
- [ ] **T005**: Verify `embed-gemma:300m` live on `/dev/accel/accel0` (`FLM_AIE2_VERIFY=1`, standalone `flm serve -e embed-gemma:300m` semantic similarity, and co-loaded `flm serve qwen3:0.6b -e embed-gemma:300m`), expose `embed-gemma:300m` on `aie2` in `src/model_list.json`, expand `test_model_list_platform.cpp`, update `README.md` and `docs/aie2-architecture.md`, and verify all local + GitHub Actions CI checks.
