# Tasks: Multimodal Catalog Honesty & Public Documentation

**Spec ID**: `004-lfm3-multimodal-honesty-and-docs`

Each task corresponds to one atomic git commit.

- [x] **T015**: Author Spec 004 specification, plan, and task breakdown (`specs/004-lfm3-multimodal-honesty-and-docs/`).
  - Verify: `python3 .github/script/ci/check_internal_refs.py` passes.
- [x] **T016**: Remove hollow `lfm3-vl`, `lfm3-audio`, and `lfm3-omni` shims and restore clean upstream `lfm3`-only registration across catalog, frontends, backends, `engines.json`, and CI scripts.
  - Verify: `devkit_check.py`, all `.github/script/ci/test_*.py`, `test_model_list_platform`, `ninja -C src/build-xrt flm`, and `flm list` pass cleanly.
- [x] **T017**: Rewrite `README.md` without promotional badges or false claims and add `docs/aie2-architecture.md` with verified design, benchmarks, and multimodal roadmap.
  - Verify: `check_internal_refs.py` passes and prose audit confirms zero local paths, badges, or unverified claims.
