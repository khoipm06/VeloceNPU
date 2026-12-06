# VeloceNPU Engineering Constitution

## 1. Core Principles

### I. Genuine Hardware Compute Only
Every NPU dispatch in VeloceNPU MUST compute actual model activations, weights, or projections whose outputs feed directly into the inference graph. Dummy/placebo kernel invocations, discarded NPU outputs, and post-hoc logit mutations are forbidden. When an operator lacks a verified kernel for the detected NPU generation, it MUST run cleanly on the host reference path without invoking unrelated hardware overlays.

### II. Numerical & Behavioral Oracle Integrity
Every hardware-accelerated kernel or engine stage MUST be verified against the host CPU reference implementation on identical inputs:
- Matrix multiplication and layer stages MUST satisfy cosine similarity >= 0.999 against the FP32-accumulated host reference and preserve greedy token equivalence on end-to-end inference tests.
- Unit tests MUST assert observable behavior and edge cases at module seams rather than mocking internals or weakening assertions.

### III. Platform Honesty & Explicit Support Boundaries
Catalog entries (`src/model_list.json`), runtime platform detection (`src/common/npu_platform.cpp`), and documentation MUST accurately reflect what the installed engine and silicon support:
- A platform (`aie2`, `aie2p`, `dev04`) MUST only expose catalog models whose engine explicitly supports that silicon without crashing or hanging.
- Multimodal capabilities (`vlm`, `asr`) MUST only be declared when real vision/audio encoder weights and pipelines are wired end-to-end; media payloads MUST never be silently discarded.

### IV. Upstream Mergeability with ROCm/FastFlowLM
VeloceNPU tracks upstream `ROCm/FastFlowLM`. Changes MUST preserve clean mergeability:
- Keep upstream AIE2P kernel tables (`flm-dev-kit/FLM_Xclbin/kernel_assignment.json`, `build_units.json`, `src/xclbins/`) unmodified unless updating upstream-managed AIE2P artifacts.
- Isolate AIE2 (XDNA 1) kernel sources and overlays in dedicated, self-contained directories (`aie2-kernels/`, `src/xclbins_aie2/`).
- Preserve ABI compatibility for shared runtime structs (`npu_xclbin_manager`) across prebuilt engines.
- Guard fork-inapplicable self-hosted CI jobs cleanly behind `github.repository == 'ROCm/FastFlowLM' || vars.ENABLE_SELF_HOSTED_RUNNERS == 'true'`.

### V. Spec-Driven Atomic Delivery
Every architectural change or feature follows the Spec Kit lifecycle:
1. Author `specs/<NNN>-<slug>/spec.md` defining problem statement, acceptance scenarios, edge cases, and measurable success criteria.
2. Author `specs/<NNN>-<slug>/plan.md` defining deep module seams, data flow, compatibility invariants, and verification strategy.
3. Author `specs/<NNN>-<slug>/tasks.md` decomposing the plan into small, independently verifiable atomic tasks (`T001`, `T002`, ...).
4. Execute one task per atomic git commit, staging intended paths individually and verifying fresh build/test results before committing.

### VI. External-Facing Repository Hygiene
Every tracked file MUST pass the external consumer test: strictly necessary to build, run, test, specify, or understand the project. No host-specific absolute paths, credentials, debug artifacts, or private maintainer tooling may enter tracked files or `.gitignore`.
