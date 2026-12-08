# Implementation Plan: Spec 013 — AIE2 Whisper ASR, Qwen2 / Phi-4 / Gemma3-Text Engines, and Request-Boundary Profile Flush

**Spec ID**: `013-aie2-whisper-and-chat-families`

## Architecture & Module Seams

### 1. ABI-Safe Profile/Verify Flush Seam
- **Invariant**: `causal_lm.hpp`, `flm_state_api.h`, `npu_xclbin_manager`, and public engine class headers remain ABI-identical so prebuilt `aie2p` `.so`/`.lib` libraries continue to load and link without modification.
- **Engine Side (`flm-dev-kit/FLM_DLL/detail/<eng>`)**:
  - Each AIE2-capable engine defines an engine-unique `extern "C"` entrypoint:
    `lfm3_npu_flush_profile`, `lfm2_npu_flush_profile`, `llama_npu_flush_profile`, `qwen3_npu_flush_profile`, `qwen2_npu_flush_profile`, `phi4_npu_flush_profile`, `gemma_text_npu_flush_profile`, `whisper_npu_flush_profile`.
  - Each function checks `engine != nullptr` and invokes `Aie2LinearRunner::flush_decode_profile()` (idempotent; calls `std::fflush(stderr)` after emitting summaries).
- **Host Side (`src/include/AutoModel/`, `src/common/AutoModel/`, `src/common/whisper/`, `src/server/`)**:
  - `flm::backend::flush_optional_engine_profile(const char* symbol, void* engine)` resolves `symbol` dynamically (`dlsym(RTLD_DEFAULT, symbol)` on POSIX, `GetProcAddress` across loaded modules on Windows); returns silently when absent.
  - `ModelBackend::flush_profile()` (host-only virtual method) is implemented in `FlmBackend<Engine>` via a `flush_symbol` string supplied in `register_builtin_backends()`.
  - `AutoModel::flush_profile()` delegates to `backend_->flush_profile()`.
  - `AutoModel::_shared_generate()` attaches an RAII guard calling `this->flush_profile()` on every exit path (EOS, max length, cancellation, exception); `RestHandler` also flushes after chat generation and Whisper transcription request completion, and `Whisper::generate()` invokes `flush_optional_engine_profile("whisper_npu_flush_profile", whisper_engine.get())`.

### 2. Shared AIE2 Primitives (`aie2_gemm.hpp` & `aie2_q4nx_host.hpp`)
- **`GemmEngine` Priority & Cap**:
  - `select_overlays_for_dims(max_k, max_n, prefer_large_first)` places `{256, 2048, 2048}` at index 0 when `prefer_large_first == true`, and `GemmEngine::init()` accepts any loaded overlay as valid (falling back to `{128, 512, 512}` if the large overlay cannot be opened).
  - `Aie2LinearRunner::init()` adds optional `max_gemm_overlays` (default `0`, retaining 4-overlay cap when Q4MV is active) and `prefer_large_gemm` (default `false`).
- **Load-Time Q4NX Block Repackers (Zero Extra Runtime Overhead)**:
  - `repack_q4nx_32x128_to_32x256_vblocks2()`: Combines adjacent `32 x 128` Whisper blocks (`scales[4][32], mins[4][32], qs[2][128][8]`, `2560` bytes) directly into native `32 x 256` `vblocks=2` (`5120` bytes) layout with optional zero-padded trailing 32-row block (Whisper `lm_head`: `51872 -> 51904`).
  - `repack_q4nx_16x128_to_32x256_vblocks2()` and `repack_q4nx_16x128_up_gate_vblocks2()`: Combines 2×2 tiles of Gemma3-Text `16 x 128` `qblock` (`scales[4][16], mins[4][16], qs[128][8]`, `1280` bytes) into native `32 x 256` `vblocks=2` layout, zero-filling the trailing 128 columns when `cols % 256 == 128` (`D = 1152 -> PADDED_D = 1280`).
- **GeGLU, Linear/Sliding GQA, Partial RoPE, and Bias Helpers**:
  - `gelu_tanh_f32`, `geglu_bf16`, `matmul_vec_geglu_fused_range`, `matmul_vec_geglu_fused`, `Aie2LinearRunner::linear_geglu`, `Aie2LinearRunner::linear_geglu_bo` (supporting `slice_rows = 256` for Gemma3-1B's `I = 6912 = 27 * 256`).
  - `gqa_attention_linear_host()` supporting `num_kv_heads >= 1`, contiguous `[MAX_L, DK]`/`[MAX_L, DV]` caches, and circular sliding-window ring buffers (`ring_size = SLIDING_WINDOW`).
  - `rope_head_partial()` rotating `[0, rotary_dim)` while preserving `[rotary_dim, DH)` (Phi-4 `rotary_dim = 96`, `DH = 128`).
  - `add_bias_rows_bf16()` vectorized AVX-512 row bias addition (Qwen2 Q/K/V biases and Whisper biases).

### 3. Engine Integrations
- **`whisper_npu`**:
  - `Whisper::load_model()` selects `device_npu1` when `utils::is_aie2_host()`.
  - `whisper_encoder.hpp` / `whisper_decoder.hpp` guard `_mm512_cvtneps_pbh()` behind `#if defined(__AVX512BF16__)` with AVX-512F `f2bf_512()` fallback for portable `devkit_engine.cmake` compilation.
  - `whisper_npu::Impl` owns one `Aie2LinearRunner` shared across encoder, decoder, and LM head (`max_k = 5120, max_n = 5120, max_gemm_overlays = 1, prefer_large_gemm = true`, `enable_decode_npu = (getenv("FLM_AIE2_WHISPER_DECODE") == "1")`).
  - Encoder runs `conv1`, `conv2`, 32 layers (`q, k, v, o, fc1, fc2`), and 4 decoder cross-attn `k/v` projections (`M = 1500`) on 16-core AIE2 `GemmEngine` with FP32 residual stream, exact `erfc` GELU, and bidirectional host MHA (`20 heads, DH = 64`).
  - Decoder (`4` layers) + `lm_head` (`51904 x 1280`) use `MappedEmbedding` (with fallback) and `Aie2LinearRunner::linear_vec_bo` + causal self-MHA + cross-MHA over `1500` valid audio frames.
- **`qwen2_npu`**:
  - `Aie2LinearRunner` (`1` Q4MV + `<= 4` GEMM), `MappedQ4nxReader` + `MappedEmbedding`, Q/K/V bias add before RoPE, non-striped host KV cache (`gqa_attention_linear_host`), SwiGLU (`slice_rows = 512`), host-backed `flm_state_api` (`host_kv_read`/`write`/`zero`).
- **`phi4_npu`**:
  - `Aie2LinearRunner`, `MappedQ4nxReader` + `MappedEmbedding`, `desc.select_rope(MAX_L)` (`inv_freq_short` / `inv_freq_long`), partial LongRoPE (`rotary_dim = 96`, `ROPE_SCALE`), striped 4-band host KV cache (`gqa_attention_host`), SwiGLU (`slice_rows = 512`), host-backed `flm_state_api`.
- **`gemma_text_npu`**:
  - `Aie2LinearRunner`, `MappedQ4nxReader` (`16x128 -> 32x256 vblocks=2`, `D = 1152 -> 1280` zero-padded inputs/weights) + `MappedEmbedding` (`262144 x 1152`, saving ~603 MB RAM), 4 RMSNorms + Q/K head norms, local/global RoPE tables, global linear + sliding-window ring host KV caches, GeGLU (`slice_rows = 256`), 262K `lm_head` on hybrid/NPU `Q4MatvecEngine`, host-backed `flm_state_api` (global rows + sliding ring buffers).

## Verification Strategy

1. **CPU Unit Tests (CI-runnable without NPU)**:
   - Extend `src/test/aie2_gemm/`, `src/test/aie2_q4nx_host/`, and `src/test/model_list_platform/` covering `prefer_large_first`, `32x128` & `16x128` repackers (including `1152 -> 1280` padding and `51872 -> 51904` row padding), GeGLU fused/range kernels, linear & sliding-window GQA (`num_kv_heads = 1` & `2`), partial RoPE, bias add, and dynamic optional profile flush.
2. **Live `/dev/accel/accel0` Silicon Verification**:
   - **`whisper-v3:turbo`**: Transcribe real speech WAV via `flm serve -a whisper-v3:turbo` (`/v1/audio/transcriptions`), verify `FLM_AIE2_VERIFY=1` (`cosine >= 0.9999`), `FLM_AIE2_PROFILE=1`, `FLM_AIE2_WHISPER_DECODE=1` + `FLM_AIE2_DECODE_VERIFY=1`, and hardware active-time delta.
   - **`qwen2.5-it:3b`, `phi4-mini-it:4b`, `gemma3:1b`**: For each model, verify `FLM_AIE2_VERIFY=1` (`cosine >= 0.999`), `FLM_AIE2_DECODE_VERIFY=1` (`cosine >= 0.9999`), single-request server decode profile/verify flush, greedy equivalence across `FLM_AIE2_DECODE={cpu, hybrid, npu}`, multi-turn prefix cache hit, and non-zero NPU active-time delta.
   - **3-Way Co-Loading**: `flm serve <chat> -e embed-gemma:300m -a whisper-v3:turbo` serving `/v1/audio/transcriptions`, `/v1/embeddings`, and `/v1/chat/completions` concurrently within `<= 6` `hw_context` slots.
3. **Static, Cross-Backend, and CI Checks**:
   - `devkit_check.py`, `check_internal_refs.py`, `devkit_symbol_clash.py` on `src/build-xrt/engines/`, local HRX compile check (`FLM_USE_HRX=1`) across all modified engines, full CTest + Python CI suites, `git diff 6fddd784 -- .gitignore` empty, AIE2P tables untouched, and all 3 GitHub Actions workflows green on final `HEAD`.
