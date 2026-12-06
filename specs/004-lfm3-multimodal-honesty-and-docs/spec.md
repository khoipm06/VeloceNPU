# Feature Specification: Multimodal Catalog Honesty & Public Documentation

**Spec ID**: `004-lfm3-multimodal-honesty-and-docs`
**Status**: In Progress

## Problem Statement

1. **Hollow Multimodal Catalog Entries**: `src/model_list.json` currently registers `lfm3-vl:1.7b`, `lfm3-audio:1.7b`, and `lfm3-omni:1.7b` pointing at the text-only `FastFlowLM/LFM3-1.7B-NPU2` weights while setting `"vlm": true` and `"asr": true`. Their frontend classes (`LFM3_VL`, `LFM3_Audio`, `LFM3_Omni` in `src/common/AutoModel/modeling_lfm3.cpp`) decode images/audio into local structs, discard the decoded media completely, prepend literal `<|image|>` / `<|audio|>` strings to the text prompt, and forward to the text-only engine. Genuine LiquidAI multimodal checkpoints (`LFM3-VL-2B`, `LFM3-Audio-2B`, `LFM3-Omni-2B`) are 2B models with dedicated CLIP-style vision/audio encoders (`mmproj`, 319–458 tensors) not present in `LFM3-1.7B-NPU2`.
2. **Inaccurate Public Documentation**: `README.md` includes promotional shields.io badges, claims working vision/audio/omni support for `lfm3-{vl,audio,omni}:1.7b`, recommends `-DFLM_USE_HRX=ON` as the primary AIE2 build (which does not enable the XRT AIE2 GEMM path), and lists inaccurate `LFM3_PREFILL`/`LFM3_DECODE` values. Deep AIE2 architecture and benchmark details lack a dedicated reference document.

## Goals & Acceptance Criteria

1. **Remove Hollow Multimodal Shims**:
   - Remove `lfm3-vl`, `lfm3-audio`, and `lfm3-omni` from `src/model_list.json`, `src/include/AutoModel/modeling_lfm3.hpp`, `src/common/AutoModel/modeling_lfm3.cpp`, `src/common/AutoModel/builtin_{frontends,backends}.cpp`, `src/test/lfm3_npu/test.cpp`, `flm-dev-kit/FLM_DLL/engines.json`, `.github/script/ci/{changes.py,test_changes.py}`, and `.github/script/npu_test/plan.py`.
   - Keep `lfm3:1.7b` explicitly supporting `["aie2p", "aie2"]`.
   - On local AIE2 hardware, `flm list` displays only genuinely supported models (`lfm3:1.7b`).
2. **Concise, Factual Public Documentation**:
   - Rewrite `README.md` with no promotional badges, accurate XRT + `-DFLM_BUILD_LFM3=ON` AIE2 build instructions, accurate environment variables (`VELOCE_PLATFORM`, `FLM_MODEL_PATH`, `LFM3_PREFILL`, `LFM3_PREFILL_MIN`, `LFM3_DECODE`, `LFM3_VERIFY`, `LFM3_PROFILE`), and clear support boundaries.
   - Add `docs/aie2-architecture.md` documenting the 16-core AIE2 BF16->FP32 GEMM design, hardware context budget, measured benchmarks, and requirements for future LFM3-2B multimodal encoders and broader model bring-up.
3. **Full CI Validation**:
   - `devkit_check.py`, `check_internal_refs.py`, all `.github/script/ci/test_*.py` suites, `test_model_list_platform`, and `flm` build pass cleanly.
