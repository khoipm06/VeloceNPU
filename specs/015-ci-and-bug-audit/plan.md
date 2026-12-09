# Implementation Plan — Spec 015

## Architecture & Change Strategy

All changes follow Constitution Principles I–VI: minimal upstream footprint, isolated fixes in VeloceNPU-owned headers/adapters wherever possible, one atomic commit per task, and strict non-FF PR integration to `main`.

### 1. CI Main-Push & Fork Workflow Guards (`.github/workflows/build-and-test.yml`, `.github/workflows/release.yml`)
- **`devkit-xclbins-main` (`build-and-test.yml`)**:
  - Gate `(github.event_name == 'schedule' || (github.event_name == 'push' && github.ref == 'refs/heads/main'))` behind `(github.repository == 'ROCm/FastFlowLM' || vars.ENABLE_SELF_HOSTED_RUNNERS == 'true')`.
  - Keep `github.event_name != 'pull_request'` (verified by `test_devkit_swap.py`).
  - Keep the area-triggered branch gated with `github.event_name != 'schedule' && contains(format(',{0},', needs.changes.outputs.devkit-areas), ',xclbin,')`.
  - Use `mode: changed` with `base: github.event.before` on fork `push` events that enter the area-triggered branch (e.g., workflow edits or `FLM_DLL/include/` edits), preserving `mode: all` on upstream `schedule` and `mode: assigned` on upstream `push`/dispatch.
- **`devkit-engines-main` (`build-and-test.yml`)**:
  - Apply the same upstream/self-hosted gate on `schedule` / unconditional `push` to `main`, preserving `github.event_name != 'pull_request'` and area-triggered `,dll,` builds on non-schedule events.
- **`release.yml`**:
  - Gate `sign-windows` and `sign-windows-hrx` (`runs-on: [self-hosted, sign]`) behind `(github.repository == 'ROCm/FastFlowLM' || vars.ENABLE_SELF_HOSTED_RUNNERS == 'true')`.

### 2. Shared AIE2 Core Headers (`flm-dev-kit/FLM_DLL/include/modules/`)
- **`aie2_gemm.hpp`**: Promote tiling cost product to `double` and `partition_dim` accumulation to `int64_t`.
- **`aie2_q4mv.hpp`**:
  - Add `-ffast-math`-safe bitwise `is_finite_f64()` helper (`std::memcpy` exponent-bit check) so `NaN`/`Inf` guards remain intact even when engines compile with `-ffast-math`.
  - Harden `compute_hybrid_npu_rows` against non-finite inputs and `row_align` signed overflow.
  - Validate `len_idx`, `off1_idx`, and `off2_idx` in `patch_q4mv_insts`.
  - Guard `bytes > SIZE_MAX - 63` in `alloc_weight_bo`.
  - Reorder `Q4MatvecEngine` members so `run_` is destroyed before `x_bo_`, `y_bo_`, and `instr_cache_`, and reset `run_` first in `reset_unlocked()`.
- **`aie2_q4nx_host.hpp`**:
  - Harden `host_kv_read`, `host_kv_write`, and `host_kv_zero` with negative-index checks, range sanity checks, and backing buffer row capacity bounds checks.
  - Harden `rms_norm_vec`, `striped_kv_index`, `gqa_attention_*`, `MappedEmbedding::open`, `qmat` matmul/dequant entry points, and `Aie2LinearRunner::init` (reset prior state on re-init + bitwise finiteness checks on env floats).
  - Use `int64_t` for OpenMP loop variables where `size_t` counts are iterated (portable across LP64 and Windows LLP64).

### 3. AIE2 Engine Adapters & LFM3 Multimodal Encoders (`flm-dev-kit/FLM_DLL/detail/`)
- **`lfm3_vision.hpp`**: Validate `FlexWeight::set_q4nx` / `set_bf16` dimensions and byte counts before reading data or mutating members; harden `encode_image` and `spatial_2d_rope` against zero/negative/overflowing grid & head parameters.
- **`lfm3_audio.hpp`**: Validate `block_multiple_of > 0`, `M0 % 8 == 0` and downsampler output column match, GQA head divisibility, and overflow-safe `num_frames` math.
- **`lfm3_cpu.hpp`**: Guard `n <= 0` in `rms_norm_vec`.
- **`lfm3_npu_aie2.cpp`**: Call `this->clear_context()` at the end of `_aie2_load_weights`; guard `n <= 0` in `_aie2_run` and use `uint64_t` in `run_embeds` context-length check.
- **`gemma_text_npu_aie2.cpp`**: Add missing `return` in `_aie2_get_k_cache` / `_aie2_get_v_cache` for evicted sliding-window positions, validate `layer_idx` and `idx` bounds before modulo, and add `MAX_L` shrink/empty guard in `_aie2_update_max_length`.
- **`qwen2_npu_aie2.cpp`, `phi4_npu_aie2.cpp`, `lfm2_npu_aie2.cpp`, `llama_npu_aie2.cpp`, `qwen3_npu_aie2.cpp`**: Add missing `MAX_L <= this->MAX_L || kv_caches.empty()` guards and overflow-safe `want > proj_cap || w.offset > proj_cap - want` bounds checks.
- **`whisper_npu_aie2.cpp`**: Validate `mel.size()`, cross-attention KV size, and `context_length` range.

### 4. Host, Converter, Preprocessing, CLI Filter, and CMake
- **`lfm3_q4nx_convert.hpp` & `lfm3_q4nx_convert.cpp`**:
  - Pre-validate safetensors `file_size`, `dtype`, exact `expected_raw_bytes`, `data_offsets`, 2D shape `int` bounds, and output byte/offset overflow during planning before creating temp files or resizing buffers.
  - Sanitize non-finite weights and clamp before float-to-int conversion in `quantize_matrix_q4nx` / `quantize_bf16_matrix_q4nx`.
  - Disambiguate temp file paths with PID + monotonic atomic counter; check `!ec` on `fs::file_size` in `ensure_lfm3_q4nx_ready`; validate non-empty input path and error-code `is_directory` in CLI tool.
- **`lfm3_media_preprocess.hpp` & `modeling_lfm3*.cpp`**:
  - Eliminate signed integer overflow and SIGFPE across `lfm3_smart_resize`, `lfm3_patchify_chw`, `lfm3_audio_pad_length`, `lfm3_audio_num_frames`, `lfm3_audio_num_tokens`, `lfm3_finalize_log_mel_transposed`, and `lfm3_media_content_hash`.
  - Guard JSON numeric types in `modeling_lfm3.cpp` and `audio.samples.size()` / `audio_window_` length in `modeling_lfm3_media.cpp`.
- **`aie2_catalog_overlay.hpp`**: Enforce `is_number_integer()` on `schema_version` and `is_object()` on model entries.
- **`think_filter.hpp`**: Initialize `think_streambuf` via private holder base before `std::ostream` construction; guard `SIG_ERR` in `ScopedSigintCancel`; make `~think_streambuf` exception-safe; conform `overflow(eof)` to `std::streambuf`.
- **`input_audio_extract.hpp`**: Explicitly require `content_item.is_object()`.
- **`src/CMakeLists.txt`**: Register `CMAKE_CONFIGURE_DEPENDS` on `src/CMakePresets.json`, track `_FLM_LAST_PRESET_VERSION` / `_FLM_LAST_PRESET_NPU_VERSION` in CMakeCache to auto-advance unchanged preset versions when `CMakePresets.json` updates, and warn when a pre-existing cache holds a strictly older `FLM_VERSION`.

### 5. Verification Strategy
- Before applying each fix group, confirm new regression tests reproduce the failure (including ASan/UBSan traps where applicable), then confirm they pass after the fix.
- Run all 15 standalone CTest suites in Release (host GCC 16) and full ASan+UBSan (`-fsanitize=address,undefined` in isolated `ubuntu:24.04` container).
- Run all 619+ Python CI tests, `devkit_check.py`, `check_internal_refs.py`, `check_sampler_defaults.py`, `devkit_symbol_clash.py`, `-DFLM_USE_HRX=ON` full build check, clean host path scan, and live `/dev/accel/accel0` silicon runs on rebuilt `src/build-xrt/flm` (`FLM v1.0.16`).
- Push PR targeting `--base main`, verify all PR CI checks pass, merge via `--merge --delete-branch`, tag `checkpoint/spec-015-ci-and-bug-audit`, and confirm post-merge `push` `Build and Test` and `CPU Tests` on `main` conclude `success`.
