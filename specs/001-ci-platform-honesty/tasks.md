# Tasks: CI Fork Guards, Platform Detection & Catalog Honesty

**Spec ID**: `001-ci-platform-honesty`

Each task corresponds to exactly one atomic git commit.

- [x] **T001**: Initialize Spec Kit constitution (`.specify/memory/constitution.md`) and `specs/001-ci-platform-honesty/{spec.md,plan.md,tasks.md}`.
  - Verify: `python3 .github/script/ci/check_internal_refs.py` passes.
- [x] **T002**: Guard remaining self-hosted CI jobs (`test-win-hipep`, `devkit-bench`, `devkit-bench-nightly` in `.github/workflows/build-and-test.yml`; `bench` in `.github/workflows/devkit-bench.yml`) and remove private `scripts` entry from `.github/scan_tools_configs/bandit.yml`.
  - Verify: `python3 .github/script/ci/devkit_check.py` and `python3 -m unittest discover -s .github/script/ci -p "test_*.py"` pass.
- [x] **T003**: Refactor `npu_platform` detection behind pure testable helpers, remove blanket `aie2 -> aie2p` fallback in `src/include/model_list.hpp`, update `src/test/model_list_platform/test_model_list_platform.cpp` with `aie2` coverage, and wire `model-list-platform` into `.github/workflows/cpu-tests.yml`.
  - Verify: `cmake -S src/test/model_list_platform -B /tmp/flm-test-mlp && cmake --build /tmp/flm-test-mlp -j && ctest --test-dir /tmp/flm-test-mlp --output-on-failure` passes on local AIE2 hardware and under `VELOCE_PLATFORM=aie2p`.
- [x] **T004**: Pass detected `npu_device` generation (`device_npu1` vs `device_npu2`) in `AutoModel::_shared_initialize_legacy_npu()` and add ABI-preserving `get_device_gen()` / `get_device()` const accessors to `npu_xclbin_manager`.
  - Verify: `ninja -C src/build-xrt flm` builds cleanly and `./src/build-xrt/flm validate` + `./src/build-xrt/flm list` succeed on local AIE2 hardware.
