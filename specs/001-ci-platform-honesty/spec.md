# Feature Specification: CI Fork Guards, Platform Detection & Catalog Honesty

**Spec ID**: `001-ci-platform-honesty`
**Status**: In Progress

## Problem Statement

1. **Self-hosted CI runner hangs on forks**: `Build and Test` queues `Test Windows HIPEP (npu-runners)` and `Test Windows HIPEP (stx-halo)` without checking whether self-hosted runners are enabled, causing workflow runs on forks to stall for 24 hours until cancelled. `devkit-bench` and `devkit-bench-nightly` similarly invoke self-hosted `bench` jobs in `devkit-bench.yml` without fork guards. Additionally, `.github/scan_tools_configs/bandit.yml` references an untracked private `scripts` directory.
2. **Broken platform unit test & unsafe catalog fallback**: `test_model_list_platform` fails on Linux hosts equipped with an AIE2 NPU because `utils::get_device()` reads `/sys/class/accel/accel*/device/device` unconditionally without a testable seam and `kAllPlatforms` omits `aie2`. Worse, `model_list::entry_supports()` blankets all `aie2p` catalog entries as supported on `aie2`, exposing ~60 AIE2P-only models whose 8-column xclbins crash or hang on 4-column AIE2 hardware.
3. **Hardcoded AIE2P device generation in `AutoModel`**: `AutoModel::_shared_initialize_legacy_npu()` hardcodes `npu_device::device_npu2` regardless of the detected silicon, preventing downstream engines from dispatching generation-appropriate paths via `npu_xclbin_manager`.

## User Stories & Acceptance Scenarios

### Story 1 — Green CI on Forks Without Self-Hosted NPU Runners
As a maintainer pushing commits or opening pull requests on a fork without AMD self-hosted NPU runners, I want `Build and Test`, `CPU Tests`, and `Security scan` to execute all hosted build and test jobs cleanly and skip only self-hosted runner jobs, so CI finishes promptly with an accurate pass/fail signal.

- **Scenario 1.1**: Pushing to `main` on a non-`ROCm/FastFlowLM` repository with `vars.ENABLE_SELF_HOSTED_RUNNERS` unset skips `test-win-hipep`, `devkit-bench`, `devkit-bench-nightly`, and all other self-hosted jobs; all hosted Linux/Windows XRT/HRX/Source builds and `summary` complete green.
- **Scenario 1.2**: Manually dispatching `devkit-bench.yml` on a fork without `ENABLE_SELF_HOSTED_RUNNERS == 'true'` skips the self-hosted `bench` job instead of queuing for 24 hours.
- **Scenario 1.3**: On `ROCm/FastFlowLM` (or when `vars.ENABLE_SELF_HOSTED_RUNNERS == 'true'`), all self-hosted jobs preserve their exact upstream trigger conditions.

### Story 2 — Honest Platform Filtering & Deterministic Platform Testing
As a user on an XDNA 1 (AIE2) laptop, I want `flm list` to advertise only models that explicitly declare `aie2` support in `model_list.json`, and I want `test_model_list_platform` to pass identically on AIE2 laptops, AIE2P laptops, and headless CI runners.

- **Scenario 2.1**: On `aie2`, `model_list` includes entries with `"aie2"` in `supported_platforms` (e.g., `lfm3:1.7b`) and excludes entries listing only `"aie2p"` (e.g., `llama3.2:1b`).
- **Scenario 2.2**: On `aie2p`, `model_list` behavior is unchanged from upstream.
- **Scenario 2.3**: `utils::parse_platform("aie2")` returns `npu_platform::aie2`, `platform_id(aie2)` returns `"aie2"`, and `platform_from_corelib_arch("npu_aie2")` returns `npu_platform::aie2`.
- **Scenario 2.4**: `test_model_list_platform` runs in `cpu-tests.yml` and passes both on headless CI runners and locally on AIE2 hardware.

### Story 3 — Propagation of NPU Generation Through `npu_xclbin_manager`
As an engine author in `flm-dev-kit/FLM_DLL`, I want `npu_xclbin_manager` to carry the detected `npu_device` generation (`device_npu1` on AIE2, `device_npu2` on AIE2P) and expose ABI-safe const accessors for the generation and underlying runtime device pointer, so engines never hardcode AIE2P assumptions or open duplicate XRT device handles.

- **Scenario 3.1**: On an AIE2 host, `AutoModel::_shared_initialize_legacy_npu()` constructs `npu_xclbin_manager` with `npu_device::device_npu1`.
- **Scenario 3.2**: On an AIE2P host, `AutoModel::_shared_initialize_legacy_npu()` constructs `npu_xclbin_manager` with `npu_device::device_npu2`.
- **Scenario 3.3**: `npu_xclbin_manager` struct layout (`sizeof` and member offsets) remains byte-identical to upstream so prebuilt `.so`/`.dll` engines retain full binary compatibility.

## Edge Cases

- Environment override `VELOCE_PLATFORM` or `FLM_FORCE_PLATFORM` set to an invalid string falls through cleanly to hardware probing / default platform.
- Host with no `/sys/class/accel/accel*` entries (headless Linux runner or Windows without corelib) falls back to `default_npu_platform()` (`aie2p`).
- `test_model_list_platform` running on a machine with `/sys/class/accel/accel0` (`0x1502`) must not fail due to hardware presence while still validating hardware-free detection semantics.
- A catalog entry listing `["aie2p", "aie2"]` passes `test_shipped_catalog_is_well_formed` (`named.size() <= kAllPlatforms.size()`).

## Functional Requirements

- **FR-001**: Guard `test-win-hipep`, `devkit-bench`, and `devkit-bench-nightly` in `.github/workflows/build-and-test.yml` and `bench` in `.github/workflows/devkit-bench.yml` with `github.repository == 'ROCm/FastFlowLM' || vars.ENABLE_SELF_HOSTED_RUNNERS == 'true'`.
- **FR-002**: Remove the private `scripts` entry from `.github/scan_tools_configs/bandit.yml`.
- **FR-003**: Remove the blanket `aie2 -> aie2p` fallback in `src/include/model_list.hpp::entry_supports()`.
- **FR-004**: Expose a pure, hardware-injectable platform resolution helper `utils::detect_device(const platform_probe_t&)` (or env/sysfs probe seam) in `src/include/utils/npu_platform.hpp` and `src/common/npu_platform.cpp` without breaking `utils::get_device()`.
- **FR-005**: Update `src/test/model_list_platform/test_model_list_platform.cpp` to cover `aie2` platform helpers, `aie2` vs `aie2p` catalog pruning, and deterministic hardware-free detection, and add a `model-list-platform` job to `.github/workflows/cpu-tests.yml`.
- **FR-006**: Construct `npu_xclbin_manager` with `device_npu1` on AIE2 in `src/common/AutoModel/automodel.cpp`, and expose inline const `get_device_gen()` and `get_device()` accessors on `npu_xclbin_manager` in both `src/include/npu_utils/` and `flm-dev-kit/FLM_DLL/include/npu_utils/`.

## Success Criteria

- `python3 .github/script/ci/devkit_check.py` exits 0.
- `python3 .github/script/ci/check_internal_refs.py` exits 0.
- `python3 -m unittest discover -s .github/script/ci -p "test_*.py"` passes all tests with 0 failures.
- `ctest --test-dir <build> --output-on-failure` for `src/test/model_list_platform` passes 100% locally on AIE2 hardware and with `VELOCE_PLATFORM=aie2p`.
- GitHub Actions `Build and Test` and `CPU Tests` complete with zero timed-out or failing jobs.
