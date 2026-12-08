# VeloceNPU Engineering Constitution

## 1. Core Principles

### I. Genuine Hardware Compute Only
Every NPU dispatch in VeloceNPU MUST compute actual model activations, weights, or projections whose outputs feed directly into the inference graph. Dummy/placebo kernel invocations, discarded NPU outputs, and post-hoc logit mutations are forbidden. When an operator lacks a verified kernel for the detected NPU generation, it MUST run cleanly on the host reference path without invoking unrelated hardware overlays.

### II. Numerical & Behavioral Oracle Integrity
Every hardware-accelerated kernel or engine stage MUST be verified against the host CPU reference implementation on identical inputs:
- Matrix multiplication and layer stages MUST satisfy cosine similarity >= 0.999 against the FP32-accumulated host reference and preserve greedy token equivalence on end-to-end inference tests.
- Unit tests MUST assert observable behavior and edge cases at module seams rather than mocking internals or weakening assertions.

### III. Platform Honesty & Explicit Support Boundaries
Catalog manifests (`src/model_list.json` overlaid with `src/model_list_aie2.json`), runtime platform detection (`src/common/npu_platform.cpp`), and documentation MUST accurately reflect what the installed engine and silicon support:
- A platform (`aie2`, `aie2p`, `dev04`) MUST only expose catalog models whose engine explicitly supports that silicon without crashing or hanging.
- Multimodal capabilities (`vlm`, `asr`) MUST only be declared when real vision/audio encoder weights and pipelines are wired end-to-end; media payloads MUST never be silently discarded.

### IV. Upstream Mergeability & Minimal-Seam Isolation
VeloceNPU tracks upstream `ROCm/FastFlowLM`. Changes MUST minimize diffs to upstream-owned files so future `git merge rocm-upstream/main` syncs remain near-conflict-free:
- **Upstream-Minimal Seam Principle**: Upstream-owned files (`src/model_list.json`, `src/model_info.json`, `src/common/AutoModel/builtin_backends.cpp`, `src/server/rest_handler.cpp`, `src/runner/runner.cpp`, and engine sources under `flm-dev-kit/FLM_DLL/detail/*/*.{cpp,hpp}`) MUST carry either zero diff (preferred via compile-time traits headers, runtime overlay manifests, or sibling translation units) or strictly minimal 1–2 line include/dispatch hooks delegating to VeloceNPU-owned sibling files (`*_aie2.{hpp,cpp}`, `*_aie2.json`, dedicated helper headers).
- Keep upstream AIE2P kernel tables (`flm-dev-kit/FLM_Xclbin/kernel_assignment.json`, `build_units.json`, `src/xclbins/`) unmodified unless updating upstream-managed AIE2P artifacts.
- Isolate AIE2 (XDNA 1) kernel sources and overlays in dedicated, self-contained directories (`aie2-kernels/`, `src/xclbins_aie2/`).
- Preserve ABI compatibility for shared runtime structs (`npu_xclbin_manager`, `causal_lm`, `flm_state_api`) across prebuilt engines, and keep all sibling engine translation units free of GNU-unique DSO symbol clashes (`devkit_symbol_clash.py`) and buildable under both XRT and HRX (`FLM_USE_HRX=1`).
- Guard fork-inapplicable self-hosted CI jobs cleanly behind `github.repository == 'ROCm/FastFlowLM' || vars.ENABLE_SELF_HOSTED_RUNNERS == 'true'`.

### V. Spec-Driven Atomic Delivery
Every architectural change or feature follows the Spec Kit lifecycle:
1. Author `specs/<NNN>-<slug>/spec.md` defining problem statement, acceptance scenarios, edge cases, and measurable success criteria.
2. Author `specs/<NNN>-<slug>/plan.md` defining deep module seams, data flow, compatibility invariants, and verification strategy.
3. Author `specs/<NNN>-<slug>/tasks.md` decomposing the plan into small, independently verifiable atomic tasks (`T001`, `T002`, ...).
4. Execute one task per atomic git commit on a dedicated feature branch, staging intended paths individually and verifying fresh build/test results before committing.
5. **Branch & Pull Request Integration (No Fast-Forward to `main`)**: `dev` is the GitHub default branch (preserved at pre-upstream-merge Spec 013 commit `774627d0`), while `main` remains the primary working and integration branch. Never commit, push, or fast-forward directly onto `main`. Every spec, upstream sync, bug fix, or chore MUST be developed on a dedicated branch (`spec/<NNN>-<slug>`, `merge/upstream-<id>`, `fix/<slug>`, `chore/<slug>`), pushed to `origin`, opened as a GitHub Pull Request explicitly targeting `--base main`, verified on CI, and merged via a non-fast-forward merge commit (`gh pr merge --merge --delete-branch`).
6. **Checkpoint Tags**: After every verified PR merge into `main` (each completed spec, upstream merge, or major refactor), create an annotated tag under `checkpoint/<milestone>` on the merged `main` commit and push it to `origin`.

### VI. External-Facing Repository Hygiene
Every tracked file MUST pass the external consumer test: strictly necessary to build, run, test, specify, or understand the project. No host-specific absolute paths, credentials, debug artifacts, or private maintainer tooling may enter tracked files or `.gitignore`.
