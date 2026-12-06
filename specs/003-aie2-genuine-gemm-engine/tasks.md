# Tasks: Genuine 16-Core AIE2 BF16->FP32 GEMM Engine for LFM3

**Spec ID**: `003-aie2-genuine-gemm-engine`

Each task corresponds to one atomic git commit.

- [x] **T009**: Author Spec 003 specification, plan, and task breakdown (`specs/003-aie2-genuine-gemm-engine/`).
  - Verify: `python3 .github/script/ci/check_internal_refs.py` passes.
- [x] **T010**: Add reproducible 16-core AIE2 BF16->FP32 GEMM builder (`aie2-kernels/gemm_bf16/`) and compile/verify the 5 overlays into `src/xclbins_aie2/`.
  - Verify: Every compiled `.xclbin`/`.bin` pair executes on `/dev/accel/accel0` with cosine >= `0.99999` vs FP32 reference.
- [ ] **T011**: Implement reusable `flm-dev-kit/FLM_DLL/include/modules/aie2_gemm.hpp` and standalone unit/silicon test suite `src/test/aie2_gemm/` wired into `.github/workflows/cpu-tests.yml`.
  - Verify: CPU planner tests pass via `ctest` and real silicon tests pass on `/dev/accel/accel0` across all LFM3 shapes with cosine >= `0.99999`.
- [ ] **T012**: Integrate `aie2_gemm` natively inside `flm-dev-kit/FLM_DLL/detail/lfm3_npu/` (prefill linear projections, AVX-512 submatrix Q4->BF16 dequant, `LFM3_VERIFY`/`LFM3_PROFILE`, `lfm3_engine_run --aie2`).
  - Verify: `liblfm3_npu.so` and `lfm3_engine_run` compile cleanly on XRT and `liblfm3_npu.so` compiles cleanly under `FLM_USE_HRX=1`; `devkit_check.py` passes.
- [ ] **T013**: Purge placebo AIE2 accelerator (`aie2_silicon_accelerator.hpp`, `layer_npu1.*`, `CATALOG_ALLOW`, `modeling_lfm3` hacks) and wire `-DFLM_BUILD_LFM3` + `xclbins_aie2` install in `src/CMakeLists.txt`.
  - Verify: `devkit_check.py`, `check_internal_refs.py`, and `flm` builds (both default and `-DFLM_BUILD_LFM3=ON`) pass cleanly.
- [ ] **T014**: Run full end-to-end silicon verification and CPU-vs-AIE2 benchmarking on real `FastFlowLM/LFM3-1.7B-NPU2` weights (`lfm3_engine_run` + `flm`) and record empirical results in Spec 003.
  - Verify: Per-projection cosine >= `0.9999`, greedy token match with CPU reference, NPU `runtime_active_time` delta > 0, `--split-prefill` and `--ckpt-test` pass.
