# Tasks: Fused AVX-512 Q4NX Single-Token Decode for LFM3

**Spec ID**: `005-lfm3-fused-q4-decode`

Each task corresponds to one atomic git commit.

- [x] **T018**: Author Spec 005 specification, plan, and task breakdown (`specs/005-lfm3-fused-q4-decode/`).
  - Verify: `python3 .github/script/ci/check_internal_refs.py` passes.
- [ ] **T019**: Implement fused AVX-512 Q4NX matvec (`matmul_vec_fused`) and `thread_local` scratch reuse in `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_cpu.hpp`, add unit test `src/test/lfm3_cpu_fused/` wired into `.github/workflows/cpu-tests.yml`, and verify XRT + HRX builds.
  - Verify: `ctest --test-dir /tmp/flm-test-lfm3-fused --output-on-failure` passes on local AVX-512 hardware, and `liblfm3_npu.so` (XRT + HRX) + `flm` compile cleanly.
- [ ] **T020**: Benchmark real `LFM3-1.7B-NPU2` decode before vs after (`--greedy 64`), verify greedy token & logit equivalence against baseline, and update `docs/aie2-architecture.md` and Spec 005.
  - Verify: Measured decode speedup > 1.5x with exact greedy token agreement and final logit cosine >= `0.99999`.
