# Feature Specification: AIE2 Expansion to Whisper ASR and Qwen2 / Phi-4 / Gemma3-Text Chat Families, plus Request-Boundary Profile Flush

**Spec ID**: `013-aie2-whisper-and-chat-families`
**Status**: In Progress

## Problem Statement

After Specs `001`–`012`, VeloceNPU accelerates 21 models across five AIE2 (`NPU1`, 4 compute columns) engines (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`, `gemma_embedding`), but two operational and coverage gaps remain:

1. **Decode Profile/Verify Summaries Do Not Flush at Server Request Boundaries**:
   - `Aie2LinearRunner::flush_decode_profile()` currently runs only inside `begin_prefill()` (on the *next* turn) and `~Aie2LinearRunner()` (on process exit).
   - Under `flm serve` with `FLM_AIE2_DECODE_PROFILE=1` or `FLM_AIE2_DECODE_VERIFY=1`, a single HTTP completion or transcription request produces no decode summary until a second turn arrives or the server exits cleanly (and `SIGINT` / forced shutdown can lose the summary entirely).
   - Because `causal_lm.hpp` is an ABI-frozen vtable shared with prebuilt `aie2p` engine libraries, adding a virtual method to `causal_lm` is forbidden.

2. **Four High-Value Devkit Engine Families Remain `aie2p`-Only**:
   - **`whisper_npu` (`whisper-v3:turbo`)**: OpenAI-compatible `/v1/audio/transcriptions` sidecar (`flm serve ... -a whisper-v3:turbo`) currently hardcodes `npu_device::device_npu2` in `Whisper::load_model()`, relies on unguarded `_mm512_cvtneps_pbh()` intrinsics, and loads 8-column `aie2p` xclbins with `32 x 128` (`2560`-byte) Q4NX blocks.
   - **`qwen2_npu` (`qwen2.5-it:3b`)**: Uses `32 x 256` `Q4_0` blocks, attention Q/K/V biases before RoPE, and non-striped linear KV caches (`num_heads=16, num_kv_heads=2, DH=128`).
   - **`phi4_npu` (`phi4-mini-it:4b`)**: Uses `32 x 256` `Q4_1` blocks, partial LongRoPE (`rotary_dim = 3/4 * DH = 96`, `ROPE_SCALE = 1.1902380714238083f`, short/long frequency tables selected by `MAX_L`), and striped 4-band KV caches (`num_heads=24, num_kv_heads=8, DH=128`).
   - **`gemma_text_npu` (`gemma3:1b`)**: Uses `16 x 128` (`1280`-byte) `qblock` weights with non-256-multiple hidden size (`D = 1152 = 9 * 128`, `I = 6912 = 27 * 256`, `vocab = 262144`), 4 RMSNorms per layer + Q/K head norms, GeGLU (`gelu_tanh`), and interleaved sliding-window (`W = 512`, `theta = 10000`) + global (`theta = 1000000`) attention (`num_heads = 4, num_kv_heads = 1, DH = 256`).

## Hardware Context Budget (`<= 6 hw_context` Co-Loading)

On `amdxdna` (`0.10`, FW `1.5.5.391`), `DRM_IOCTL_AMDXDNA_CREATE_HWCTX` enforces a hard cap of **6 simultaneous `xrt::hw_context` instances** per device. `RestHandler` loads sidecars in the order `ASR (-a)` -> `Embeddings (-e)` -> `Chat`:
- `whisper_npu` executes >95% of its FLOPs inside the 32-layer encoder (`M = 1500` frames, `K/N in {1280, 5120}`), where the single `{256, 2048, 2048}` overlay is selected for every tile by `plan_gemm_tiles()`.
- By prioritizing `{256, 2048, 2048}` and capping `whisper_npu` to **1 GEMM `hw_context` slot** by default (with opt-in `FLM_AIE2_WHISPER_DECODE=1` for 4-column Q4MV decoder acceleration), every co-loading combination fits cleanly inside 6 slots with zero engine starvation:
  - **Whisper + Embed + Chat**: `1` (Whisper `256x2048x2048`) + `2` (Embed `128x512x512`, `256x512x2048`) + `3` (Chat `q4nx_matvec_4col` + `128x512x512` + `256x2048x2048`) = **`6 / 6`**.
  - **Whisper + Chat** (either load order): `1` (Whisper) + `5` (Chat `1 Q4MV + 4 GEMM`) = **`6 / 6`**.

## Goals & Acceptance Criteria

1. **ABI-Safe End-of-Generation Profile/Verify Flush**:
   - Every AIE2 engine exports a unique `extern "C" void <engine>_flush_profile(void*)` function resolved dynamically (`dlsym` / `GetProcAddress`), preserving 100% vtable and link compatibility with prebuilt `aie2p` libraries.
   - `AutoModel::_shared_generate()` (via RAII scope guard), `Whisper::generate()`, and `RestHandler` flush pending decode profile/verify summaries immediately at generation/request completion with `fflush(stderr)`.
   - Verified live under `flm serve` with a single HTTP request: `[<engine>-aie2-decode-profile]` and `[<engine>-aie2-decode-verify]` print before the next request or shutdown.

2. **Shared Repack, Attention, RoPE, GeGLU, and Overlay Priority Primitives**:
   - `aie2_gemm.hpp` supports `prefer_large_first` overlay ordering and `max_overlays` capping.
   - `aie2_q4nx_host.hpp` provides `repack_q4nx_32x128_to_32x256_vblocks2`, `repack_q4nx_16x128_to_32x256_vblocks2`, `repack_q4nx_16x128_up_gate_vblocks2`, `gelu_tanh` / `geglu_bf16` / `matmul_vec_geglu_fused` / `linear_geglu_bo`, `gqa_attention_linear_host` (linear and circular sliding-window ring, `num_kv_heads >= 1`), `rope_head_partial`, and `add_bias_rows_bf16`.
   - All new primitives are covered by deterministic CPU unit tests against scalar FP32 oracles (`cosine >= 0.999999` / bit-exact repack).

3. **Four New AIE2-Accelerated Engines Built From Source (`FLM_BUILD_AIE2_ENGINES`)**:
   - `whisper_npu` (`whisper-v3:turbo`): All 32 encoder layers, `conv1`, `conv2`, and 4 decoder cross-attention K/V projections execute on 16-core AIE2 `GemmEngine` (1 `hw_context` slot by default); 4-layer decoder + `lm_head` run on fused AVX-512 BF16 (or hybrid/NPU `Q4MatvecEngine` with `FLM_AIE2_WHISPER_DECODE=1`); verified live on `/dev/accel/accel0` with real speech audio transcription, `FLM_AIE2_VERIFY=1` (`cosine >= 0.9999`), non-zero NPU active-time delta, and 3-way co-loading (`flm serve <chat> -e embed-gemma:300m -a whisper-v3:turbo`).
   - `qwen2_npu` (`qwen2.5-it:3b`), `phi4_npu` (`phi4-mini-it:4b`), and `gemma_text_npu` (`gemma3:1b`): Compiled from source on Linux XRT, wired to `Aie2LinearRunner` (16-core GEMM prefill + 4-column Q4NX hybrid/NPU decode), zero-copy `MappedQ4nxReader` + `MappedEmbedding`, and host-backed `flm_state_api` prefix caching.
   - Every family is verified live on `/dev/accel/accel0` (`FLM_AIE2_VERIFY=1` `cosine >= 0.999`, `FLM_AIE2_DECODE_VERIFY=1` `cosine >= 0.9999`, greedy token match `cpu == hybrid == npu`, prefix cache hit, real NPU active-time delta) before admission to `aie2` in `src/model_list.json` and `test_model_list_platform.cpp`.

4. **Hygiene, Compatibility, and CI**:
   - `.gitignore` remains identical to `6fddd784`; AIE2P kernel tables (`flm-dev-kit/FLM_Xclbin/{build_units,kernel_assignment}.json`, `src/xclbins/`) remain untouched.
   - All modified engines compile cleanly under HRX (`FLM_USE_HRX=1`), pass `devkit_symbol_clash.py`, `devkit_check.py`, `check_internal_refs.py`, all CTest and Python CI suites, and all 3 GitHub Actions workflows pass green on final `HEAD`.
