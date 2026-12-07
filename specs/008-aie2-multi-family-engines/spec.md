# Feature Specification: Multi-Family AIE2 Engines (LFM2, Llama 3, Qwen 3)

**Spec ID**: `008-aie2-multi-family-engines`
**Status**: In Progress

## Problem Statement

After Spec 007, `flm::aie2::GemmEngine` supports arbitrary positive `(M, K, N)` matrices on AMD XDNA 1 (`aie2`, 4 compute columns × 4 rows = 16 vector cores), yet only `lfm3:1.7b` exposes AIE2 execution (`flm list` shows a single model on `aie2`). Three widely used model families already present in `flm-dev-kit/FLM_DLL/detail/` and `src/model_list.json` — **LFM2 / LFM2.5** (`lfm2_npu`), **Llama 3 / DeepSeek-R1-Llama** (`llama_npu`), and **Qwen 3 / DeepSeek-R1-Qwen3** (`qwen3_npu`) — share the exact same 5120-byte Q4NX weight block format (`32 × 256`, `vblocks = 2`, 512-row interleaved up/gate) and `flm_state_api` prefix cache contract, but currently unconditionally load 8-column AIE2P bitstreams (`layer.xclbin`, `mm.xclbin`, `dequant.xclbin`, `attn.xclbin`) and fail on `NPU1`.

Furthermore, `src/CMakeLists.txt` currently builds only `lfm3_npu` from source on Linux XRT (`FLM_BUILD_LFM3`), linking prebuilt AIE2P-only `liblfm2_npu.so`, `libllama_npu.so`, and `libqwen3_npu.so` from `src/lib/xrt/`.

## Goals & Acceptance Criteria

1. **Shared Model-Agnostic AIE2 + Q4NX Host Execution Module**:
   - Create `flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp` providing reusable, header-only C++20 primitives for all Q4NX-based engines on AIE2:
     - `qmat` layout views (Q4_0 signed + Q4_1 unsigned, automatic signedness detection from min/scale planes, `vblocks`, interleaved up/gate slices).
     - AVX-512 NaN-preserving `f2bf_512`, 16×16 SIMD-transposed strided `dequant_submatrix_bf16`, fused single-token `matmul_vec_fused`, and batched CPU reference `matmul`.
     - `rms_norm_vec` (configurable epsilon), `residual_add`, `siluf`, `sigmoidf`, `rope_head`, OpenMP causal GQA attention (`gqa_attention_host`), and host-backed `flm_state_api` KV helpers (`host_kv_zero`, `host_kv_read`, `host_kv_write`).
     - Unified AIE2 linear projection dispatcher (`Aie2LinearRunner`) with `FLM_AIE2_PREFILL`, `FLM_AIE2_PREFILL_MIN`, `FLM_AIE2_VERIFY`, and `FLM_AIE2_PROFILE` controls.
   - Verify with standalone CPU unit tests (`src/test/aie2_q4nx_host/`) wired into `.github/workflows/cpu-tests.yml`.
2. **Reusable DevKit Engine Source-Build Plumbing**:
   - Extract `src/cmake/devkit_engine.cmake` (`flm_add_devkit_engine(<name>)`) and add `FLM_BUILD_AIE2_ENGINES` (defaulting `ON` on Linux XRT builds when devkit sources are present, `OFF` on Windows / HRX) compiling `lfm2_npu`, `llama_npu`, and `qwen3_npu` alongside `lfm3_npu`, superseding prebuilt `.so`s in both `BUILD_RPATH` and `cmake --install`.
3. **Genuine 16-Core AIE2 Support in `lfm2_npu`, `llama_npu`, and `qwen3_npu`**:
   - Detect `npu_instance->get_device_gen() == npu_device::device_npu1` cleanly while leaving 100% of upstream AIE2P code untouched when running on `aie2p`.
   - Dispatch all prefill linear projections (`n >= prefill_min`, default 96) to the 16-core AIE2 `GemmEngine`, run single-token decode via fused AVX-512 `matmul_vec_fused`, and support full host-backed `flm_state_api` multi-slot prefix caching, `checkpoint`/`restore`, `clear_context`, `get_k_cache`/`get_v_cache`, and `update_max_length`.
   - Guard device BO sync calls in `*_model_def.hpp` with `has_bo()` so host-backed AIE2 weight buffers never dereference null BOs.
4. **Real End-to-End Silicon Verification Before Catalog Admission**:
   - Pull and verify real FastFlowLM NPU2 checkpoints on live `/dev/accel/accel0` hardware for **every** newly enabled engine family (`lfm2:1.2b`, `llama3.2:1b`, `qwen3:0.6b`):
     - Every prefill linear projection verified with `FLM_AIE2_VERIFY=1` (`worst_cosine >= 0.9999` vs FP32 host reference).
     - Real NPU hardware activity (`/sys/class/accel/accel0/device/power/runtime_active_time` delta > 0).
     - Coherent end-to-end text generation via `flm run` and multi-turn prefix cache reuse via `flm serve`.
   - Only after live silicon verification succeeds, add `"aie2"` to `supported_platforms` for the verified `lfm2_npu`, `llama_npu`, and `qwen3_npu` entries in `src/model_list.json`, expand `src/test/model_list_platform/test_model_list_platform.cpp`, and update `README.md` and `docs/aie2-architecture.md`.
