# Implementation Plan: Spec 014 — Upstream Merge-Surface Minimization & Adapter Isolation

**Spec ID**: `014-upstream-isolation-and-merge-hygiene`

## Architecture & Module Seams

### 1. Compile-Time Engine Profile Traits (`builtin_backends.cpp` -> 0 diff)
- **New header**: `src/include/AutoModel/aie2_profile_traits.hpp`
  - Forward-declares the 7 AIE2 chat engine classes (`llama_npu`, `qwen2_npu`, `qwen3_npu`, `gemma_text_npu`, `lfm2_npu`, `lfm3_npu`, `phi4_npu`).
  - Defines primary template `flm::backend::EngineProfileTraits<Engine>` (`flush_symbol = nullptr`, `windows_module = nullptr`) and explicit specializations for the 7 AIE2 engines.
- **Minimal hook**: `src/include/AutoModel/flm_backend.hpp` includes `AutoModel/aie2_profile_traits.hpp` and queries `EngineProfileTraits<Engine>` inside `FlmBackend<Engine>::flush_profile() const`, restoring exact upstream signatures for `FlmBackend(const BackendContext&)` and `flm_factory<Engine>()`.
- **Result**: `src/common/AutoModel/builtin_backends.cpp` is restored verbatim to `rocm-upstream/main`.

### 2. Centralized Profile Flush & Server/CLI Helpers (`rest_handler.cpp` & `runner.cpp`)
- **Profile flush invariance**:
  - `ModelBackend::flush_profile() const` and `AutoModel::flush_profile() const` allow `const` callers to trigger idempotent telemetry flushing.
  - `AutoModel::_shared_generate()` keeps `ProfileFlushGuard` for every shared-loop exit path (normal, EOS, `length_limit == 0`, cancel, exception).
  - `AutoModel::print_raw_output()` calls `this->flush_profile()` before its `log_raw_output` early return, covering all custom `generate()` overrides (`Qwen3::decode`, `Qwen3_TK::generate`, `DeepSeek_r1_8b::generate`, `DeepSeek_r1_0528_8b::generate`, `LFM2_5_TK::generate`) across CLI, HTTP, and `flm bench` without modifying any `modeling_*.cpp`.
  - `AutoModel::_clear_live_context()` calls `this->flush_profile()`, covering prefill-abort, cancellation, and exception cleanup paths.
  - All 8 `flush_profile()` lines in `src/server/rest_handler.cpp` are deleted.
- **`input_audio` extraction helper**: `src/server/input_audio_extract.hpp` provides `flm::server::extract_input_audio_base64(content_item, merged_audio, error_out)` so `rest_handler.cpp` carries a 3-line hook.
- **CLI runner helpers**: `src/include/think_filter.hpp` absorbs `ScopedSigintCancel` and a `cli_think_filter(std::ostream&, const chat_format_spec&, const std::string& prompt_tail, bool continue_final_message)` constructor whose destructor flushes via `~think_streambuf()`.

### 3. Runtime AIE2 Catalog & Download Metadata Overlays (`model_list.json` & `model_info.json` -> 0 diff)
- **Standalone manifests**:
  - `src/model_list_aie2.json`: `schema_version: 1`, `admit_platforms.aie2` (22 existing upstream tags to append `"aie2"` to `supported_platforms`), `field_patches` (`lfm3:1.7b` `"asr": false`), and `models` (`lfm3-vl:2b`, `lfm3-audio:2b`, `lfm3-omni:2b`).
  - `src/model_info_aie2.json`: Pinned SHA/LFS file records for `lfm3-vl:2b`, `lfm3-audio:2b`, and `lfm3-omni:2b`.
- **Overlay loader**: `src/include/AutoModel/aie2_catalog_overlay.hpp`
  - `apply_aie2_catalog_overlay(nlohmann::json& config, const std::string& list_path)`: When `list_path` has filename `model_list.json` and sibling `model_list_aie2.json` exists, merges platform admissions (deduplicated, skipping missing upstream entries gracefully), field patches, and AIE2-only model entries (upstream wins if a tag already exists). Invoked in `model_list` constructor before `builtin_tags_` capture and `apply_support_filter()`, and in `load_model_catalog_tags()`.
  - `apply_aie2_model_info_overlay(nlohmann::json& metadata, const std::string& info_path)`: When `info_path` has filename `model_info.json` and sibling `model_info_aie2.json` exists, merges missing keys into `metadata` inside `ModelDownloader`'s `load_model_file_records()`.
- **Build staging & install**: `src/CMakeLists.txt` copies `model_list_aie2.json` and `model_info_aie2.json` in `flm_stage_assets` and installs them alongside `model_list.json` / `model_info.json`.

### 4. Adapter-Isolated AIE2 Devkit Engines (`*_aie2.{hpp,cpp}`)
- **Build wiring**: `src/cmake/devkit_engine.cmake` uses `file(GLOB _engine_sources CONFIGURE_DEPENDS "${_engine_dir}/*.cpp")`; all nine upstream `Makefile`s and `CMakeLists.txt` already glob `*.cpp`, ensuring seamless XRT, HRX (`FLM_USE_HRX=1`), and Windows compilation.
- **PIMPL-style AIE2 adapter seam per engine**:
  - In upstream `*_detail.hpp`: forward-declare `struct <engine>_aie2_state;` (plus `friend struct <engine>_aie2_state;` where `Impl` has private members) and add a single `std::unique_ptr<<engine>_aie2_state> aie2;` field.
  - In upstream `*_npu.cpp` (and `whisper_{encoder,decoder}.cpp`, `whisper_lm_head.hpp`): include `<engine>_aie2.hpp` and dispatch on `if (this->aie2)` (or `this->npu && this->npu->get_device_gen() == npu_device::device_npu1` in constructors) via 1–2 line hooks.
  - In VeloceNPU-owned `<engine>_aie2.{hpp,cpp}`: host all AIE2 state, `Aie2LinearRunner`, `Q4MvWeightBo`, `MappedEmbedding`, `MappedQ4nxReader` + host-only `Q4NX` fallback loader (eliminating `has_bo()` edits in `llama_model_def.hpp`, `qwen3_model_def.hpp`, `qwen2_model_def.hpp`, `phi4_model_def.hpp`, and `lfm2_model_def.hpp`), forward/prefill/embed/KV-state/resize implementations, live flusher registry (file-local anonymous namespace), and `extern "C" FLM_AIE2_EXPORT void <engine>_flush_profile(void*)`.
- **DSO symbol safety**: Engine-local state structs and helper functions live in engine-unique namespaces or anonymous namespaces; `devkit_symbol_clash.py` enforces 0 GNU-unique clashes across all compiled engine `.so` libraries.

## Verification Strategy

1. **Standalone CTest suites**: `aie2_gemm`, `aie2_q4mv`, `aie2_q4nx_host`, `lfm3_cpu_fused`, `lfm3_multimodal`, `model_list_platform`, `think_filter`, `model_backend`, `prefix_slot_cache`, `http_guard`, `ignore_eos`, `log_privacy`, `local_model_npu`.
2. **Python CI & static hygiene**: `python3 -m unittest discover -s .github/script/ci -p "test_*.py"` (619+ tests), `devkit_check.py`, `check_internal_refs.py`, `devkit_symbol_clash.py src/build-xrt/engines`, zero `.gitignore` diff vs upstream, zero leaked local paths.
3. **HRX buildability**: Compile all nine engines against the local HRX SDK (`FLM_USE_HRX=1`).
4. **Live `/dev/accel/accel0` verification**:
   - `flm list` (all 25 AIE2 models), `gemma3:1b`, `whisper-v3:turbo`, `qwen2.5-it:3b`, `lfm3-vl:2b`, and `qwen3:0.6b` (confirming both `_shared_generate` and custom `Qwen3::decode` request-boundary profile/verify flush under `flm serve` without `rest_handler.cpp` hooks).
5. **Remote CI**: Push `origin/main` and verify `CPU Tests`, `Build and Test`, and `Security scan (Weekly)` all finish `completed / success`.
