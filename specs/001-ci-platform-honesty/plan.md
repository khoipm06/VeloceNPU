# Implementation Plan: CI Fork Guards, Platform Detection & Catalog Honesty

**Spec ID**: `001-ci-platform-honesty`

## Architecture & Module Seams

### 1. CI Self-Hosted Runner Guard Seam
- **Files**: `.github/workflows/build-and-test.yml`, `.github/workflows/devkit-bench.yml`, `.github/scan_tools_configs/bandit.yml`
- **Design**: Every job that schedules on self-hosted runners (directly via `runs-on: [self-hosted, ...]`, indirectly via matrix `runs-on: ${{ matrix.runs-on }}`, or transitively via `uses: ./.github/workflows/devkit-bench.yml`) shares one uniform condition:
  `(github.repository == 'ROCm/FastFlowLM' || vars.ENABLE_SELF_HOSTED_RUNNERS == 'true')`
- **Compatibility**: Preserves exact upstream behavior on `ROCm/FastFlowLM` and passes `devkit_check.py`'s bench workflow checks (`check_bench_workflows`).

### 2. Platform Detection & Catalog Filtering Seam
- **Files**: `src/include/utils/npu_platform.hpp`, `src/common/npu_platform.cpp`, `src/include/model_list.hpp`, `src/test/model_list_platform/test_model_list_platform.cpp`, `.github/workflows/cpu-tests.yml`
- **Design**:
  - Introduce a lightweight, pure `utils::platform_from_pci_device_id(std::string_view pci_id)` helper (`0x1502` -> `aie2`, `0x17f0` -> `aie2p`, otherwise `std::nullopt`) and `utils::detect_device(env_override, corelib_arch, pci_device_id)` pure resolver so every precedence rule (`VELOCE_PLATFORM` > `FLM_FORCE_PLATFORM` > corelib arch > PCI sysfs ID > `default_npu_platform()`) is directly unit-tested without mocking sysfs files.
  - Keep `utils::get_device()` caching the live host detection once per process.
  - In `src/include/model_list.hpp::entry_supports()`, require exact platform match (`plat_str == this->platform_`), removing the unsafe `aie2 -> aie2p` wildcard.
  - In `test_model_list_platform.cpp`:
    - Add `aie2` to `kAllPlatforms`.
    - Test `parse_platform("aie2")`, `platform_from_corelib_arch("npu_aie2")`, `platform_from_pci_device_id("0x1502" / "0x17f0" / "0x9999")`, `detect_device(...)` precedence, and `open_catalog("aie2", {"flm"})` pruning `aie2p`-only models while retaining `lfm3:1.7b`.
    - Verify `utils::get_device()` returns a valid known `npu_platform` and is idempotent (`get_device() == get_device()`), and when no hardware is present matches `default_npu_platform()` via `detect_device()`.
  - Add a `model-list-platform` job to `.github/workflows/cpu-tests.yml` so CI runs it on every push/PR.

### 3. NPU Generation & Runtime Device Accessor Seam
- **Files**: `src/common/AutoModel/automodel.cpp`, `src/include/npu_utils/npu_utils_xrt.hpp`, `src/include/npu_utils/npu_utils_hrx.hpp`, `flm-dev-kit/FLM_DLL/include/npu_utils/npu_utils.hpp`
- **Design**:
  - In `AutoModel::_shared_initialize_legacy_npu()`, select `npu_device::device_npu1` when `utils::get_device() == utils::npu_platform::aie2`, else `npu_device::device_npu2`.
  - Add non-virtual inline `const` getters to `npu_xclbin_manager`:
    - `npu_device get_device_gen() const { return this->npu_gen; }`
    - `xrt::device* get_device() const { return this->device; }` (XRT) / `hrx::device* get_device() const { return this->device; }` (HRX)
  - Zero data members added or reordered -> 100% binary ABI compatibility with existing prebuilt libraries.

## Verification Strategy
1. Run `.github/script/ci/devkit_check.py` and `.github/script/ci/check_internal_refs.py`.
2. Run all Python CI unit tests: `python3 -m unittest discover -s .github/script/ci -p "test_*.py"`.
3. Build and execute `src/test/model_list_platform` with `cmake` + `ctest` (both default environment on AIE2 hardware and with `VELOCE_PLATFORM=aie2p`).
4. Rebuild `flm` (`src/build-xrt`) to verify `automodel.cpp` and `npu_utils` compile cleanly with zero warnings/errors.
