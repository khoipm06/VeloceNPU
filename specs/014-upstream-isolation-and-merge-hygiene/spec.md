# Feature Specification: Upstream Merge-Surface Minimization & Adapter Isolation

**Spec ID**: `014-upstream-isolation-and-merge-hygiene`
**Status**: Completed

## Problem Statement

After Specs `001`–`013` and syncing with `rocm-upstream/main` (`6bf60ada`, merge commit `0fd61a55`), VeloceNPU accelerates 25 models across nine AIE2 (`NPU1`) engines, but carries a wide inline diff footprint across upstream-owned files:

- **Baseline (`git diff --stat rocm-upstream/main..0fd61a55`)**: 162 files changed total (`+22,090 / -987`); **77 modified upstream files** (`--diff-filter=M`) carrying **+6,972 insertions / -987 deletions (7,959 lines of churn)**.
- **High-conflict upstream surfaces**:
  1. `src/common/AutoModel/builtin_backends.cpp` (`31` lines changed): Inline `flush_symbol` / `windows_module` overrides on registration rows conflict every time upstream adds or reorders a model family.
  2. `src/server/rest_handler.cpp` (`22` lines across 9 hunks) and `src/runner/runner.cpp` (`63` lines across 3 hunks): 8 redundant `flush_profile()` call sites, inline `input_audio` validation, and inline CLI `SIGINT` cancellation + `think_filter` setup collide with routine upstream server/CLI changes.
  3. `src/model_list.json` (`234` lines changed across 22 platform edits + 3 AIE2-only multimodal entries) and `src/model_info.json` (`150` lines inserted): High-churn catalog files modified on nearly every upstream release.
  4. **Nine devkit engine directories under `flm-dev-kit/FLM_DLL/detail/*/`** (`lfm2_npu`, `llama_npu`, `qwen3_npu`, `qwen2_npu`, `phi4_npu`, `gemma_text_npu`, `gemma_embedding`, `whisper_npu`, `lfm3_npu`): ~5,300 lines of inline AIE2 logic inside upstream `.cpp` / `.hpp` files, including `has_bo()` guards in five `*_model_def.hpp` headers.

All local VeloceNPU capabilities MUST remain first-class with 100% behavioral, numerical, and performance parity while shrinking the diff surface in upstream-owned files to zero where possible and 1–2 line dispatch hooks elsewhere.

## Goals & Acceptance Criteria

1. **Constitution Codification**:
   - `.specify/memory/constitution.md` codifies the **Upstream-Minimal Seam Principle** alongside ABI, DSO symbol-isolation, and HRX compatibility invariants.

2. **Zero-Diff `src/common/AutoModel/builtin_backends.cpp`**:
   - Engine profile-flush metadata (`flush_symbol`, `windows_module`) moves to a standalone traits header (`src/include/AutoModel/aie2_profile_traits.hpp`) consumed by `FlmBackend<Engine>` in `src/include/AutoModel/flm_backend.hpp`.
   - `git diff rocm-upstream/main -- src/common/AutoModel/builtin_backends.cpp` is empty (0 lines).
   - `test_model_backend` verifies traits resolution for all 7 AIE2 chat engines and `nullptr` defaults for non-AIE2 engines.

3. **Minimal `src/server/rest_handler.cpp` & `src/runner/runner.cpp`**:
   - All 8 redundant `flush_profile()` call sites are removed from `src/server/rest_handler.cpp`.
   - `AutoModel::ProfileFlushGuard` in `AutoModel::_shared_generate()` and the five custom AIE2 `generate()` overrides (`Qwen3::generate`, `Qwen3_TK::generate`, `DeepSeek_r1_0528_8b::generate`, `DeepSeek_r1_8b::generate`, and `LFM2_5_TK::generate`), plus `AutoModel::_clear_live_context()` (covering error/cancel/prefill-abort paths), guarantee reliable end-of-generation profile/verify flushing across CLI and HTTP endpoints while leaving `AutoModel::print_raw_output()` unmodified for `test_log_privacy_sources`.
   - `input_audio` validation moves to `src/server/input_audio_extract.hpp`; CLI `SIGINT` cancellation and `chat_format_spec` think-filter wiring move to `src/include/think_filter.hpp`, reducing upstream hunks to thin call sites.

4. **Zero-Diff `src/model_list.json` & `src/model_info.json`**:
   - AIE2 `"aie2"` platform admissions and AIE2-only multimodal entries (`lfm3-vl:2b`, `lfm3-audio:2b`, `lfm3-omni:2b`) live in standalone overlays `src/model_list_aie2.json` and `src/model_info_aie2.json`.
   - `flm::aie2_catalog` (`src/include/AutoModel/aie2_catalog_overlay.hpp`) merges sibling overlays at runtime in `model_list` and `ModelDownloader` without overriding upstream entries if upstream later defines the same tag.
   - CMake (`src/CMakeLists.txt`) stages and installs `model_list_aie2.json` and `model_info_aie2.json` alongside `model_list.json` and `model_info.json`.
   - `git diff rocm-upstream/main -- src/model_list.json src/model_info.json` is empty (0 lines), while `flm list` exposes all 25 AIE2 models and `test_model_list_platform`, `devkit_check.py`, `check_internal_refs.py`, and all 619+ Python CI tests pass.

5. **Adapter-Isolated AIE2 Engines (`flm-dev-kit/FLM_DLL/detail/*/`)**:
   - Inline AIE2 implementations across all nine engines (`llama_npu`, `qwen3_npu`, `qwen2_npu`, `phi4_npu`, `lfm2_npu`, `gemma_text_npu`, `gemma_embedding`, `whisper_npu`, `lfm3_npu`) are extracted into VeloceNPU-owned sibling `*_aie2.{hpp,cpp}` files compiled automatically via `src/cmake/devkit_engine.cmake` (with `CONFIGURE_DEPENDS`) and upstream `Makefile`/`CMakeLists.txt` `*.cpp` globs.
   - `llama_model_def.hpp`, `qwen3_model_def.hpp`, `qwen2_model_def.hpp`, `phi4_model_def.hpp`, `lfm2_model_def.hpp`, and `lfm3_model_def.hpp` return to 0 lines diff vs `rocm-upstream/main`.
   - Zero GNU-unique DSO symbol clashes (`devkit_symbol_clash.py`), clean `-DFLM_USE_HRX=1` buildability across all nine engines, and 100% live `/dev/accel/accel0` silicon parity (`gemma3:1b`, `whisper-v3:turbo`, `qwen2.5-it:3b`, `lfm3-vl:2b`, `qwen3:0.6b`, plus single-request HTTP profile flush).

6. **Documentation, Hygiene & CI**:
   - `docs/aie2-architecture.md` documents the minimal-seam adapter architecture and measured before/after upstream diff reduction.
   - `.gitignore` remains unmodified vs upstream, zero host-specific paths leak into tracked files, all standalone CTest suites and 619+ Python CI tests pass, and all 3 GitHub Actions workflows (`CPU Tests`, `Build and Test`, `Security scan (Weekly)`) pass on pushed `origin/main`.
