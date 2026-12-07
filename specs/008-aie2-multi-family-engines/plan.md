# Implementation Plan: Multi-Family AIE2 Engines (LFM2, Llama 3, Qwen 3)

**Spec ID**: `008-aie2-multi-family-engines`

## Architecture & Module Seams

### 1. Shared Q4NX + AIE2 Execution Module (`flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp`)
- Self-contained C++20 header under `namespace flm::q4nx` (standalone-testable with `#define FLM_Q4NX_HOST_STANDALONE`).
- Consolidates the AVX-512 Q4NX kernels (`qmat`, `detect_q4_signed`, `dequant_block_row`, `dequant_submatrix_bf16`, `matmul_vec_fused`, `matmul`), transformer elementwise ops (`rms_norm_vec`, `residual_add`, `siluf`, `sigmoidf`, `rope_head`), OpenMP causal GQA attention (`gqa_attention_host`), host-backed KV cache state helpers (`host_kv_zero`, `host_kv_read`, `host_kv_write`), and `Aie2LinearRunner` (wrapping `flm::aie2::GemmEngine`, env-var configuration `FLM_AIE2_PREFILL`/`FLM_AIE2_PREFILL_MIN`/`FLM_AIE2_VERIFY`/`FLM_AIE2_PROFILE`, per-projection FP32 reference cosine checking, and profiling summaries).
- Keeps `lfm3_cpu.hpp` intact to avoid unnecessary churn in `lfm3_npu` while sharing the exact same algorithmic invariants and test bar.

### 2. Source-Built DevKit Engines (`src/cmake/devkit_engine.cmake`, `src/CMakeLists.txt`)
- Factor common target configuration out of `src/cmake/lfm3_source.cmake` into `flm_add_devkit_engine(<name>)` in `src/cmake/devkit_engine.cmake`.
- Add `FLM_BUILD_AIE2_ENGINES` option defaulting `ON` on Linux XRT (`NOT WIN32 AND NOT FLM_USE_HRX`) when the devkit engine sources exist.
- Register `lfm2_npu`, `llama_npu`, and `qwen3_npu` via `flm_add_devkit_engine`, exclude their prebuilt `lib<name>.so` copies from `_flm_prebuilt_libs`, set `INSTALL_RPATH`, and install the source-built targets into `${FLM_ENGINE_LIB_DESTINATION}`.

### 3. Per-Engine AIE2 Integration (100% AIE2P-Safe)
Each engine adds `bool is_aie2 = false;` and `std::unique_ptr<flm::q4nx::Aie2LinearRunner> aie2_runner;` (plus per-layer `qmat` views) to its Pimpl `Impl` (zero public ABI change):
- **`lfm2_npu`**:
  - Guard `sync_to_device()` calls in `lfm2_model_def.hpp` with `if (buf.has_bo())`.
  - When `is_aie2`: skip `layer.xclbin` & `lfm2_prefill_context`, allocate host `buffer` weights/KV/conv caches, set striped KV offsets `(0, band, 2*band, 3*band)`, initialize `Aie2LinearRunner`, and execute hybrid ShortConv (width 3, chronological host ring `[t-2, t-1]`) + GQA attention (per-head `q_norm`/`k_norm`, `eps=1e-5`, RoPE `desc.inv_freq`) + SwiGLU FFN (`up`/`gate` 512-row interleaved, `down`) + tied `lm_head` (`vblocks=2`).
  - Support host-backed `forward`, `prefill`, `clear_context`, `checkpoint`/`restore`, `get_k_cache`/`get_v_cache`, `update_max_length`, and `flm_state_api` (`new_state`, `read_state`, `write_state`, `write_state_kv`).
- **`llama_npu`**:
  - Guard `sync_to_device()` calls in `llama_model_def.hpp` with `if (buf.has_bo())`.
  - When `is_aie2`: skip `layer.xclbin` & `llama_prefill_context`, allocate host buffers + striped KV offsets, initialize `Aie2LinearRunner`, and execute GQA attention (`eps=1e-5`, RoPE `desc.inv_freq`, no q/k norm) + SwiGLU FFN + `lm_head` (`vblocks=2`, `logits_valid` view of `vocab_size`), plus full host-backed state/checkpoint/resize APIs.
- **`qwen3_npu`**:
  - Guard `sync_to_device()` calls in `qwen3_model_def.hpp` with `if (buf.has_bo())`.
  - When `is_aie2`: skip `layer.xclbin` & `qwen3_prefill_context`, allocate host buffers + striped KV offsets, initialize `Aie2LinearRunner`, and execute GQA attention (per-head `q_norm`/`k_norm`, `eps=1e-6`, RoPE `desc.inv_freq`, supporting `DQ != D` as in Qwen3-0.6B/4B) + SwiGLU FFN + `lm_head` (`vblocks=2`, `logits_valid`), plus full host-backed state/checkpoint/resize APIs.

### 4. Verification & Catalog Update
- Unit tests: `src/test/aie2_q4nx_host` (Q4_0/Q4_1 auto-detect, fused matvec, strided submatrix dequant, GQA attention, RoPE, RMSNorm, host KV state save/restore), added to `.github/workflows/cpu-tests.yml`.
- Live `/dev/accel/accel0` silicon verification on real downloaded models: `lfm2:1.2b`, `llama3.2:1b`, `qwen3:0.6b` (`FLM_AIE2_VERIFY=1`, `FLM_AIE2_PROFILE=1`, `runtime_active_time` delta, `flm run` + `flm serve` multi-turn prefix cache reuse).
- Catalog admission in `src/model_list.json` (`supported_platforms: ["aie2p", "aie2"]`) for the verified `lfm2_npu`, `llama_npu`, and `qwen3_npu` entries, updated `test_model_list_platform.cpp`, `README.md`, and `docs/aie2-architecture.md`.
- Static & CI validation: `devkit_check.py`, `check_internal_refs.py`, all `.github/script/ci/test_*.py` tests, and full Linux XRT `flm` build.
