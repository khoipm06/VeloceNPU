# Spec 015 — CI Main-Push Fix & Comprehensive VeloceNPU Bug Audit

- **Status**: Completed
- **Branch**: `spec/015-ci-and-bug-audit` (off `main` at `f8e5fde9`)

## Problem Statement

1. **Main-push CI failure on forks (`devkit-xclbins-main`)**:
   `.github/workflows/build-and-test.yml` executes `devkit-xclbins-main` in `mode: assigned` unconditionally on every `push` to `refs/heads/main` and in `mode: all` on `schedule`, rebuilding all 180 upstream AIE2P `FLM_Xclbin` kernels even on forks where `flm-dev-kit/FLM_Xclbin/` was not modified. Upstream Peano routing nondeterminism on untouched kernels (such as `MiniCPM5/moe_decoding`) breaks post-merge `main` CI runs. In addition, `devkit-engines-main` runs unconditionally on fork `push`/`schedule`, and `.github/workflows/release.yml` queues `[self-hosted, sign]` jobs on top-level tags without a fork guard.

2. **Code, memory-safety, UB, and edge-case defects across VeloceNPU additions**:
   A full line-by-line audit of all VeloceNPU-added and VeloceNPU-modified code (`rocm-upstream/main..HEAD`), paired with sanitizer (`-fsanitize=address,undefined`) and `-Wall -Wextra` sweeps, surfaced concrete correctness, bounds-safety, integer-overflow, NaN/Inf, lifecycle, and CMake cache defects across four layers:
   - **Shared AIE2 core headers** (`aie2_gemm.hpp`, `aie2_q4mv.hpp`, `aie2_q4nx_host.hpp`):
     - `aie2_gemm.hpp`: signed 32-bit multiplication overflow in `plan_gemm_tiling` (`m_iters * k_iters * n_iters`) and potential signed addition overflow in `partition_dim` (`pos += large_unit`).
     - `aie2_q4mv.hpp`: `compute_hybrid_npu_rows` triggers float-to-int UB and returns a non-zero row count on `NaN` `npu_ratio` or `min_mb` (and `-ffast-math` can elide `std::isfinite` unless checked bitwise); `row_align` near `INT_MAX` overflows signed arithmetic; `patch_q4mv_insts` only checks `off2_idx` bounds (omitting `len_idx` and `off1_idx`); `alloc_weight_bo` wraps `(bytes + 63) & ~63` on `bytes > SIZE_MAX - 63`; `Q4MatvecEngine` declares `run_` before `x_bo_`/`y_bo_`/`instr_cache_` and clears `instr_cache_` before resetting `run_`.
     - `aie2_q4nx_host.hpp` & `gemma_embedding_aie2.hpp`: `host_kv_read` causes `std::clamp` UB (`lo > hi`) and unsigned wrap when `length < 0` and omits backing buffer size validation; `host_kv_write` accepts negative `st.kv_from`/`st.context_length` (upstream `kv_rows_fits` does not reject negatives) causing OOB writes and omits backing buffer validation; `host_kv_zero` does not clamp `to` to per-layer buffer capacity; `rms_norm_vec` divides `0.0f / 0.0f` when `n <= 0`; `gqa_attention_*` and `striped_kv_index` divide by zero when `num_heads < num_kv_heads` or `num_kv_heads < 2`; `MappedEmbedding::open` lacks `file_offset + bytes` overflow guard; `qmat` entry points lack `base != nullptr` / `vblocks > 0` / dimension validation; `Aie2LinearRunner::init` does not reset prior state on re-init and does not reject `NaN` env thresholds; `gelu_tanh_f32` (`0.5f * v * (1.0f + std::tanh(inner))`) suffers catastrophic cancellation on negative inputs and `-ffast-math` distributive divergence between fused and unfused GeGLU paths (replaced with the cancellation-free identity `v / (1.0f + std::exp(-2.0f * inner))`); OpenMP loop indices use `long` (32-bit on Windows LLP64).
   - **AIE2 engine adapters & LFM3 multimodal encoders**:
     - `lfm3_vision.hpp`: `FlexWeight::set_q4nx` calls `detect_q4_signed()` (reading up to 327 KB) *before* checking `q4_storage.size() == q4_view.bytes()` or validating positive block-aligned dimensions (critical heap-buffer-overflow on truncated input), and mutates state before throwing; `encode_image` lacks `merge > 0`, head-count divisibility, downsample divisibility, and overflow-safe `grid_h * grid_w` checks.
     - `lfm3_audio.hpp`: `compute_lfm2_ffn_dim` lacks `block_multiple_of > 0`; `run_downsampler` reads OOB when `num_mel_bins % 8 != 0` because `M3 = (M0 + 7) / 8` diverges from `(M0 / 8) * C` weight cols; `causal_swa_gqa` lacks `nh >= nkv && nh % nkv == 0`; `encode_audio` can overflow `num_frames + 7`.
     - `lfm3_cpu.hpp`: `rms_norm_vec` lacks `n <= 0` guard.
     - `lfm3_npu_aie2.cpp`: `_aie2_load_weights` omits `this->clear_context()` (leaving stale KV/conv state on weight reload); `_aie2_run` lacks `n <= 0` guard; `run_embeds` adds `self.ctx + n` in signed `int`.
     - `gemma_text_npu_aie2.cpp`: `_aie2_get_k_cache` and `_aie2_get_v_cache` forget to `return` after `memset(0.0f)` for evicted sliding-window tokens (immediately overwriting the zeros with stale ring-buffer data) and lack negative/OOB `idx` and `layer_idx` bounds checks (negative `idx % SLIDING_WINDOW` wraps to huge `size_t` OOB read).
     - `gemma_text_npu_aie2.cpp`, `qwen2_npu_aie2.cpp`, `phi4_npu_aie2.cpp`, `lfm2_npu_aie2.cpp`: `_aie2_update_max_length` lacks `if (MAX_L <= this->MAX_L || this->kv_caches.empty()) return;` guard (heap overflow on shrink); mmap weight loaders across AIE2 adapters check `w.offset + want > proj_cap` with potential unsigned wrap instead of `want > proj_cap || w.offset > proj_cap - want`.
     - `whisper_npu_aie2.cpp`: missing buffer size checks in `_aie2_conv_front_end` (`mel.size() < 128 * 3000`) and `_aie2_load_cross_attn_kv_cache`, and missing `context_length` bounds check in `_aie2_forward`.
   - **Host, converter, preprocessing, CLI filter, and CMake**:
     - `lfm3_q4nx_convert.hpp`: `convert_safetensors_to_q4nx` allocates `raw_buf.resize(raw_bytes)` before validating `dtype`, exact `nelems * elem_bytes`, and `data_base + src_end <= file_size` (malformed headers trigger OOM and create stale temp files); `out_bytes` / `cur_off` / `shape -> int` lack overflow guards; `quantize_matrix_q4nx` / `quantize_bf16_matrix_q4nx` trigger float-to-int UB on `NaN`/`Inf` or `vmax - min_eff` overflow; temp filename uses only PID (collides on concurrent calls); `ensure_lfm3_q4nx_ready` ignores `ec` from `fs::file_size` (`UINTMAX_MAX > 8` false positive on error).
     - `lfm3_q4nx_convert.cpp`: missing check for empty `input_arg` (e.g., `--mm-bf16` alone) and throwing `fs::is_directory` outside `try`.
     - `lfm3_media_preprocess.hpp`: `lfm3_patchify_chw` computes `patch_size * merge_size` in signed `int` before validation (UB + SIGFPE on `65536 * 65536`); `lfm3_smart_resize` overflows signed `int` on huge dims; `lfm3_audio_pad_length` / `lfm3_audio_num_frames` / `lfm3_audio_num_tokens` divide by zero when `hop_length <= 0` or overflow on `INT_MAX`; `lfm3_finalize_log_mel_transposed` accepts `NaN` `norm_divisor`; `lfm3_media_content_hash` dereferences null `data` when `bytes > 0`.
     - `modeling_lfm3.cpp` / `modeling_lfm3_media.cpp`: unguarded JSON element type access on `image_mean[0]`/`image_std[0]`; unchecked `size_t -> int` cast on `audio.samples.size()`; window cache size compared against `audio_win_length` instead of `audio_n_fft`.
     - `aie2_catalog_overlay.hpp`: non-integer `schema_version` throws raw `nlohmann::json::type_error` instead of `std::runtime_error`; non-object model entries in overlay are copied unvalidated.
     - `think_filter.hpp`: `cli_think_filter` passes uninitialized `&buf_` to `std::ostream` base constructor; `ScopedSigintCancel` does not guard `SIG_ERR`; `~think_streambuf` can throw if underlying stream throws; `overflow(eof)` returns `eof` instead of `not_eof`.
     - `input_audio_extract.hpp`: explicit `is_object()` guard on `content_item`.
     - `src/CMakeLists.txt`: existing build trees retain stale cached `FLM_VERSION` / `NPU_VERSION` after `src/CMakePresets.json` bumps versions across upstream merges.

## Requirements & Acceptance Criteria

1. **CI workflows**:
   - On upstream (`ROCm/FastFlowLM`) or repos with `vars.ENABLE_SELF_HOSTED_RUNNERS == 'true'`, `devkit-xclbins-main`, `devkit-engines-main`, and `release.yml` signing jobs retain exact upstream behavior.
   - On forks, `devkit-xclbins-main` and `devkit-engines-main` skip `schedule` runs and skip `push` to `main` when their devkit area is untouched; when `devkit-areas` contains `,xclbin,` on a fork `push`, `devkit-xclbins-main` executes in `mode: changed` against `github.event.before`. Both jobs retain `github.event_name != 'pull_request'`.
   - `release.yml` gates `[self-hosted, sign]` jobs behind the upstream/self-hosted condition.
   - All 619+ Python CI tests in `.github/script/ci/` pass.
2. **Bug fixes & regression tests**:
   - Every defect listed above is fixed cleanly with idiomatic, minimal, upstream-safe changes.
   - New regression tests cover the fixed defects across `aie2_gemm`, `aie2_q4mv`, `aie2_q4nx_host`, `lfm3_cpu_fused`, `lfm3_multimodal`, `model_list_platform`, and `think_filter`, verified to fail without the fix and pass with it.
3. **Verification**:
   - All 15 standalone CTest suites pass in both Release and ASan+UBSan (`-fsanitize=address,undefined`) builds.
   - `devkit_check.py`, `check_internal_refs.py`, `check_sampler_defaults.py`, and `devkit_symbol_clash.py` pass with zero errors/clashes.
   - Full `-DFLM_USE_HRX=ON` compilation succeeds cleanly.
   - Rebuilt XRT binary (`src/build-xrt/flm`) reports `FLM v1.0.16` and passes live `/dev/accel/accel0` silicon inference runs.
   - PR targeting `--base main` passes all required GitHub Actions workflows, is merged with `--merge --delete-branch`, tagged `checkpoint/spec-015-ci-and-bug-audit`, and post-merge `push` `Build and Test` + `CPU Tests` runs on `main` conclude `success`.
