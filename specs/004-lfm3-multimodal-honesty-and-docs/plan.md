# Implementation Plan: Multimodal Catalog Honesty & Public Documentation

**Spec ID**: `004-lfm3-multimodal-honesty-and-docs`

## Changes

### 1. Remove Hollow Multimodal Shims (T016)
- Remove `lfm3-vl`, `lfm3-audio`, `lfm3-omni` entries from `src/model_list.json`.
- Remove `LFM3_VL`, `LFM3_Audio`, `LFM3_Omni` classes and unused `image_reader.hpp`, `audio_reader.hpp`, `base64.hpp` includes from `src/include/AutoModel/modeling_lfm3.hpp` and `src/common/AutoModel/modeling_lfm3.cpp`.
- Restore `src/common/AutoModel/builtin_frontends.cpp`, `src/common/AutoModel/builtin_backends.cpp`, `src/test/lfm3_npu/test.cpp`, `flm-dev-kit/FLM_DLL/engines.json`, `.github/script/ci/changes.py`, `.github/script/ci/test_changes.py`, and `.github/script/npu_test/plan.py` to clean upstream `lfm3`-only wiring.

### 2. Layered External Documentation (T017)
- Rewrite `README.md` as a concise, factual user/contributor entry point linking outward to `docs/aie2-architecture.md` and `aie2-kernels/gemm_bf16/README.md`.
- Write `docs/aie2-architecture.md` covering the AIE2 NPU1 hardware topology, overlay catalog, double-buffered tiled execution model, verified `LFM3-1.7B` accuracy & performance measurements, and multimodal/model-expansion roadmap.
