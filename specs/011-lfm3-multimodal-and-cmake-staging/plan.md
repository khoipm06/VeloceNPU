# Implementation Plan: CMake Asset Staging & Genuine LFM3 Multimodal (VL / Audio / Omni) on AIE2

**Spec ID**: `011-lfm3-multimodal-and-cmake-staging`

## Technical Design

### 1. Out-of-Tree CMake Runtime Staging (`src/CMakeLists.txt`, `src/common/utils.cpp`, `src/Makefile`)
- Add a `POST_BUILD` custom command on target `flm` that copies `model_list.json` and `model_info.json` via `copy_if_different` and copies `xclbins_aie2` via `copy_directory` (when present) into `$<TARGET_FILE_DIR:flm>`.
- In `utils::find_xclbin_path()`, preserve the exact `xclbins` lookup order across `FLM_XCLBIN_PATH`, `exe_dir`, CWD, `../share/flm`, and `CMAKE_XCLBIN_PREFIX`, and add a fallback scan for `xclbins_aie2` across the same roots so out-of-tree AIE2 builds resolve overlays without needing the 85 MB `aie2p` `xclbins/` tree copied.
- Update `src/Makefile` `serve` targets (Windows and Linux) to copy `model_info.json` alongside `model_list.json`.

### 2. Streaming C++20 Q4NX Converter (`lfm3_q4nx_convert.hpp`, `src/tools/lfm3_q4nx_convert.cpp`)
- Header-only converter `flm::lfm3::convert_safetensors_to_q4nx()` reading safetensors JSON header + streaming individual tensor payloads from disk so peak memory stays bounded (< 700 MB even for 4.3 GB checkpoints).
- Auto-detects and normalizes tensor names from all three LiquidAI schemas into one canonical Q4NX naming contract:
  - Language backbone: `model.language_model.*` or `lfm.model.*` -> `model.*`, plus `embed_tokens.weight` -> `model.token_embd.weight` (BF16) and quantized `lm_head.weight` (Q4NX Q4_1 unsigned, `vblocks=1`).
  - Vision tower & projector: `model.vision_tower.*` -> `vision_tower.*` (`patchifier.weight`, norms, `spatial_conv.weight` BF16; 2D linear projections Q4NX Q4_0 signed); `model.multi_modal_projector.*` -> `multi_modal_projector.*` (`linear_1.weight`, `linear_2.weight` Q4NX Q4_0 signed; `layer_norm.*` and biases BF16).
  - Audio encoder & projector: `model.audio_encoder.*` or `encoder.*` (`encoder.lfm.lfm.*`) -> `audio_encoder.*` (`downsample.*`, norms, `conv.conv.weight` BF16; 17-layer LFM2 linear projections Q4NX Q4_0 signed); `model.audio_projector.*` or `mlp.model.{0,1,3}.*` -> `audio_projector.{layer_norm,linear_1,linear_2}.*` (weights Q4NX Q4_0 signed; norms and biases BF16).
  - Ignores audio-output codec/depthformer tensors (`depthformer.*`, `depth_decoder.*`, `depth_embeddings.*`, `codebook_embedding.*`, `depth_linear.*`, `mask_embedding`) not used by text generation.
- Exact Q4NX block packing (5120 bytes per `32x256` tile):
  - Q4_0 signed: per-group `d = v_max / -8.0f`, `q_signed = clamp(round(w / d), -8, 7)`, packed nibble `q_signed & 0x0F`, zero `mins`.
  - Q4_1 unsigned (`lm_head.weight`): per-group `min_v`, `scale = (max_v - min_v) / 15.0f`, `q = clamp(round((w - min_bf) / scale_bf), 0, 15)`.
- Writes to `<output>.tmp.<pid>` and atomically renames to `<output>` upon flush.

### 3. ABI-Safe Multimodal Payload & AIE2-Accelerated Encoders (`lfm3_multimodal_payload.hpp`, `lfm3_vision.hpp`, `lfm3_audio.hpp`)
- Define `flm::lfm3::MultimodalPayload` (with `kMagic`, `image_token_id`, `audio_token_id`, `images`, `audios`) passed via the existing `void* payload` parameter of `lfm3_npu::prefill()`. Zero ABI or vtable changes to `lfm3_npu.hpp`.
- **Vision Encoder (`Lfm3VisionEncoder`)**:
  - Patchifier BF16 matmul `[N, 1536] -> [N, 1024]` + `RMSNorm(1024, eps=1e-5)`.
  - 2D axial RoPE (`head_dim=64, spatial_dim=32, theta=1e6`, merge-block `(h, w)` layout).
  - 14 layers (`8 conv` + `6 full_attention`): Q4NX projections via shared `aie2_gemm` (when `N >= 32`, with `LFM3_VERIFY=1` FP32 checking) or AVX-512 host fallback; merge-block <-> raster depthwise 3x3 Conv2d (`padding=1`); per-frame bidirectional GQA (`16Q/8KV`, `q_layernorm`/`k_layernorm`); SwiGLU FFN (`1024->2560->1024`).
  - `Lfm3VlMultiModalProjector`: `LayerNorm(1024, eps=1e-6)` -> reshape `[N/4, 4096]` -> `linear_1(4096->4096) + bias` -> exact `erf` GELU -> `linear_2(4096->2048) + bias`.
- **Audio Encoder (`Lfm3AudioEncoder`)**:
  - `Lfm3OmniDownsampler`: 3 stride-2 convolutions with valid-frame masking before each stage (`conv_in` 1->256 + SiLU, DW `conv_mid` + PW `lin_mid` + SiLU, DW `conv_end` + PW `lin_end` + SiLU), flatten `(256, 16) -> 4096`, `lin_out` (`4096 -> 768` + bias).
  - 17-layer LFM2 backbone (`D=768, I=1792, 8Q/4KV, DH=96, conv_L_cache=3, sliding_window=32, rope_theta=1e6, eps=1e-5`): Q4NX projections via shared `aie2_gemm` (when `T_enc >= 32`, with `LFM3_VERIFY=1` FP32 checking); causal depthwise Conv1d (`k=3`); causal sliding-window-32 GQA (`q_layernorm`/`k_layernorm`); SwiGLU FFN; final `RMSNorm(768)`.
  - `Lfm3OmniProjector`: `LayerNorm(768, eps=1e-5)` -> `linear_1(768->2048) + bias` -> exact `erf` GELU -> `linear_2(2048->2048) + bias`.
- **Embedding Injection in `lfm3_npu::Impl`**:
  - Update `lfm3_desc::build()` to read `text_config` (VL/Omni) or `lfm` (Audio) when top-level backbone keys are absent.
  - Extract `run_embeds(const uint16_t* embeds, int n, bool want_logits)` shared by text `run()` and multimodal `prefill()`.
  - Validate exact placeholder count match for images and audio before injecting into `x_all`, throwing on mismatch instead of silently dropping media.

### 4. Multimodal Frontend, Media Preprocessing, CLI/Server, Prefix Cache, and Catalog
- Extend `LM_Config::_normalize_multi_modal()` to propagate `vocab_size` from `lfm` (for `LFM3-Audio-2B`) in addition to `text_config`.
- Extend `LFM3` (`modeling_lfm3.hpp`, `modeling_lfm3.cpp`, `modeling_lfm3_media.cpp`) with capability flags (`supports_vision`, `supports_audio`, `default_think`):
  - All four LFM3 models (`lfm3:1.7b`, `lfm3-vl:2b`, `lfm3-audio:2b`, `lfm3-omni:2b`) share the single `"lfm3"` family registration in `builtin_frontends.cpp` and `builtin_backends.cpp` (backed by `lfm3_npu`), distinguishing capabilities via catalog metadata (`vlm`, `asr`, `details.think`).
  - Auto-convert `model.safetensors -> model.q4nx` atomically in `load_model()` if `model.q4nx` is absent.
  - Handle upstream `tokenizer_config.json` without integer `bos_token_id`/`eos_token_id` cleanly by resolving from `config.json` / `tokenizer->encode()`.
  - Image preprocessing: `ImageReader` + `smart_resize(factor=32)` + `imgproc::resize_bicubic_antialias_rgb_planar_optimized` + `(x/255 - 0.5)/0.5` + exact LFM3-VL `[C, T=2, p_h, p_w]` merge-block patchify.
  - Audio preprocessing: `AudioReader` (16 kHz mono mean) + exact `Lfm3OmniFeatureExtractor` right-padding, `audioproc::stft_power_optimized(..., center=false)` with periodic Hann window, 128-bin Slaney mel filterbank, `max(log10, -12)`, `(x+4)/4`.
  - Placeholder expansion (`<|image|>` -> `num_image_tokens`, `<|audio|>` -> `num_audio_tokens`), content hashing, `prompt_reuse_t` / `_plan_reuse()` multi-turn prefix reuse for media conversations, and multi-slot `_prefix_text_insert()` for text-only conversations.
- Add `lfm3-vl:2b`, `lfm3-audio:2b`, `lfm3-omni:2b` to `src/model_list.json` (`"supported_platforms": ["aie2"]`, pinned `file_sources`) and `src/model_info.json` after live hardware verification.

### 5. Verification Strategy
- CPU unit tests (`src/test/lfm3_multimodal/`, wired into `.github/workflows/cpu-tests.yml`): Q4NX converter round-trip & schema tests, vision encoder + projector FP32 oracle tests, audio encoder + projector FP32 oracle tests, image patchify & audio log-mel feature tests.
- Live `/dev/accel/accel0` verification of `lfm3-vl:2b`, `lfm3-audio:2b`, and `lfm3-omni:2b` with `LFM3_VERIFY=1` and `LFM3_PROFILE=1`: real visual perception (distinct test images via CLI `/input` and OpenAI HTTP `image_url`), real spoken English transcription/QA (synthesized WAV audio via CLI `/input` and OpenAI HTTP `input_audio`), combined omni image+audio + multi-turn prefix reuse, plus `lfm3:1.7b` text regression check.
- Full local & CI validation (`devkit_check.py`, `check_internal_refs.py`, `devkit_symbol_clash.py`, `.github/script/ci/test_*.py`, HRX compile check, all CTest suites, GitHub Actions green on pushed `HEAD`).
