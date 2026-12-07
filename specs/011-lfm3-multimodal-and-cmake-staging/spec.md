# Feature Specification: CMake Asset Staging & Genuine LFM3 Multimodal (VL / Audio / Omni) on AIE2

**Spec ID**: `011-lfm3-multimodal-and-cmake-staging`
**Status**: In Progress

## Problem Statement

1. **Out-of-Tree Build Missing Runtime Assets**:
   - Out-of-tree Linux CMake builds emit `${CMAKE_BINARY_DIR}/flm` without staging `model_list.json`, `model_info.json`, or `xclbins_aie2/`, and `src/Makefile` `serve` targets omit `model_info.json`. Running `./build/flm pull` or `./build/flm run` from a fresh build directory therefore fails unless symlinks are created manually.
2. **No Genuine Multimodal Support for LFM3-2B Checkpoints**:
   - Official LiquidAI multimodal checkpoints (`LiquidAI/LFM3-VL-2B`, `LiquidAI/LFM3-Audio-2B`, `LiquidAI/LFM3-Omni-2B`) pair the 24-layer LFM3 language backbone (`D=2048, I=7680, 16Q/4KV, DH=128, conv_L_cache=7, sliding_window=256`) with genuine neural multimodal encoders:
     - **Vision encoder (`Lfm3VlVisionModel` + `Lfm3VlMultiModalProjector`)** in `LFM3-VL-2B` and `LFM3-Omni-2B`: a 14-layer hybrid Conv2d + Bidirectional-GQA (`D=1024, I=2560, 16Q/8KV, DH=64`, 2D axial RoPE `theta=1e6`, merge-block patchifier `1536 -> 1024`) followed by a `LayerNorm -> Linear(4096->4096) -> GELU -> Linear(4096->2048)` spatial-merge projector.
     - **Audio input encoder (`Lfm3OmniDownsampler` + 17-layer LFM2 + `Lfm3OmniProjector`)** in `LFM3-Audio-2B` and `LFM3-Omni-2B`: 128-bin log-mel spectrogram (`16 kHz, n_fft=400, hop=160, center=false, Slaney mel, log10 clamp -12, (x+4)/4`), three stride-2 convolutions (`128xT -> 768xceil(T/8)`), a 17-layer LFM2 backbone (`D=768, I=1792, 8Q/4KV, DH=96, conv_L_cache=3`, causal sliding window `32`, `rope_theta=1e6`), and a `LayerNorm -> Linear(768->2048) -> GELU -> Linear(2048->2048)` projector.
   - `lfm3_npu` currently accepts only text token IDs, ignores `prefill()`'s `void* payload`, cannot parse nested `text_config` / `lfm` configs or upstream `tokenizer_config.json` files without integer `bos_token_id`/`eos_token_id`, and lacks a Q4NX converter for these checkpoints.

## Goals & Acceptance Criteria

1. **Self-Contained Out-of-Tree CMake Builds**:
   - `src/CMakeLists.txt` stages `model_list.json`, `model_info.json`, and `xclbins_aie2/` beside `flm` on `POST_BUILD`, `utils::find_xclbin_path()` falls back to `xclbins_aie2` when `xclbins` is absent, and `src/Makefile` `serve` targets copy `model_info.json`.
   - A fresh out-of-tree Linux build runs `./flm list` and `./flm pull` path resolution with zero manual symlinks.
2. **Reproducible Streaming C++20 Q4NX Converter**:
   - `flm-dev-kit/FLM_DLL/include/modules/lfm3_q4nx_convert.hpp` and standalone CLI `src/tools/lfm3_q4nx_convert.cpp` convert official BF16 `model.safetensors` from `LiquidAI/LFM3-VL-2B`, `LiquidAI/LFM3-Audio-2B`, and `LiquidAI/LFM3-Omni-2B` into canonical `model.q4nx` atomically with zero Python/PyTorch runtime dependency:
     - Q4_0 signed Q4NX for backbone, vision tower, vision projector, audio LFM2, and audio projector linear projections.
     - Q4_1 unsigned Q4NX for `lm_head.weight` (tied from `embed_tokens.weight`).
     - Exact BF16 for `model.token_embd.weight`, norms, conv taps, biases, `patchifier`, and audio downsampler convs.
   - Round-trip quantization accuracy verified by unit tests (`cosine >= 0.998` vs FP32 weight reference) across synthetic VL, Audio, and Omni safetensors fixtures.
3. **Genuine AIE2-Accelerated Vision & Audio Encoders + Embedding Injection**:
   - `lfm3_npu` implements `Lfm3VlVisionModel` + `Lfm3VlMultiModalProjector` and `Lfm3OmniDownsampler` + 17-layer LFM2 + `Lfm3OmniProjector`, dispatching linear projections through the shared 16-core AIE2 `flm::aie2::GemmEngine` (zero extra `xrt::hw_context` allocations), and injects projected vision/audio embeddings at exact `<|image|>` (`125030`) and `<|audio|>` (`125031`) positions in `lfm3_npu::prefill()`.
   - Every vision/audio operator matches independent FP32 reference computations (`cosine >= 0.9999` in BF16, `>= 0.999` in Q4NX + AIE2).
   - ABI of `src/include/models/lfm3/flm/aie2p/lfm3_npu.hpp` remains unchanged so HRX builds (`FLM_USE_HRX=ON`) link cleanly against prebuilt libraries.
4. **End-to-End CLI, OpenAI HTTP Server, Prefix Cache, and Honest Catalog**:
   - `LFM3` frontend (`modeling_lfm3.cpp` + `modeling_lfm3_media.cpp`) handles image/audio decoding and exact preprocessing, upstream `tokenizer_config.json` resolution, in-band atomic `model.safetensors -> model.q4nx` conversion on first load, CLI `/input` media paths, OpenAI `image_url` / `input_audio` parts, and content-hashed `prompt_reuse_t` multi-turn prefix caching.
   - `src/model_list.json` and `src/model_info.json` expose `lfm3-vl:2b`, `lfm3-audio:2b`, and `lfm3-omni:2b` on `"supported_platforms": ["aie2"]` with pinned HuggingFace `file_sources` and SHA-256 / Git-blob-SHA1 hashes only after end-to-end live `/dev/accel/accel0` verification proves each model genuinely perceives real images and spoken audio with `LFM3_VERIFY=1` (`worst_cosine >= 0.999`).
5. **Full CI & Silicon Hygiene**:
   - All existing and new CPU tests (`test_lfm3_multimodal`), live XRT tests, `devkit_check.py`, `check_internal_refs.py`, `devkit_symbol_clash.py`, `.github/script/ci/test_*.py`, HRX compile checks, and all 3 GitHub Actions workflows pass cleanly on pushed `HEAD`.
