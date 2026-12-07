# Tasks: Multi-Family AIE2 Engines (LFM2, Llama 3, Qwen 3)

**Spec ID**: `008-aie2-multi-family-engines`

- [x] **T001**: Author Spec 008 (`spec.md`, `plan.md`, `tasks.md`).
- [x] **T002**: Add shared `flm-dev-kit/FLM_DLL/include/modules/aie2_q4nx_host.hpp` module, add standalone unit test suite `src/test/aie2_q4nx_host/`, and wire it into `.github/workflows/cpu-tests.yml`.
- [x] **T003**: Extract reusable `src/cmake/devkit_engine.cmake` and add `FLM_BUILD_AIE2_ENGINES` to `src/CMakeLists.txt` (defaulting `ON` on Linux XRT) for `lfm2_npu`, `llama_npu`, and `qwen3_npu`.
- [x] **T004**: Implement genuine 16-core AIE2 prefill, fused AVX-512 decode, and host-backed prefix caching in `lfm2_npu` (`lfm2_model_def.hpp`, `lfm2_npu_detail.hpp`, `lfm2_npu.cpp`) and verify live on `/dev/accel/accel0` with `lfm2:1.2b`.
- [x] **T005**: Implement genuine 16-core AIE2 prefill, fused AVX-512 decode, and host-backed prefix caching in `llama_npu` (`llama_model_def.hpp`, `llama_npu_detail.hpp`, `llama_npu.cpp`) and verify live on `/dev/accel/accel0` with `llama3.2:1b`.
- [x] **T006**: Implement genuine 16-core AIE2 prefill, fused AVX-512 decode, and host-backed prefix caching in `qwen3_npu` (`qwen3_model_def.hpp`, `qwen3_npu_detail.hpp`, `qwen3_npu.cpp`) and verify live on `/dev/accel/accel0` with `qwen3:0.6b`.
- [ ] **T007**: Expose verified `lfm2_npu`, `llama_npu`, and `qwen3_npu` models on `aie2` in `src/model_list.json`, expand `test_model_list_platform.cpp`, run full end-to-end `flm list` / `flm run` / `flm serve` + prefix-cache + CI checks, and update `README.md` and `docs/aie2-architecture.md`.
