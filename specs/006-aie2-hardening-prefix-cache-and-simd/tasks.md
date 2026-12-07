# Tasks: AIE2 Runtime Hardening, Host Prefix Cache & SIMD Weight Prep

**Spec ID**: `006-aie2-hardening-prefix-cache-and-simd`

- [x] **T001**: Author Spec 006 (`spec.md`, `plan.md`, `tasks.md`).
- [x] **T002**: Harden `flm::aie2::GemmEngine` with mutex serialization, leading-dimension checks, and exception-safe in-flight run guard; expand `src/test/aie2_gemm/` with stride, concurrency, and exception-recovery tests.
- [x] **T003**: Fix `lfm3_cpu::f2bf_512()` NaN preservation and vectorize `dequant_submatrix_bf16()` with an in-register AVX2/AVX-512 16×16 BF16 transpose; expand `src/test/lfm3_cpu_fused/` with NaN/Inf/tie-to-even and offset submatrix tests.
- [x] **T004**: Enable host-backed multi-slot prefix caching (`new_state`, `read_state`, `write_state`, `write_state_kv`, `clear_context`) in `lfm3_npu.cpp` and tune default `aie2_prefill_min` from empirical CPU-vs-AIE2 crossover measurements.
- [x] **T005**: Make `cli_think_filter` TTY/`NO_COLOR`-aware, suppress whitespace-only reasoning blocks, and wire scoped `SIGINT` generation cancellation in `src/runner/runner.cpp`; expand `src/test/think_filter/`.
- [ ] **T006**: Unify `utils::get_device()` / `utils::is_aie2_host()` platform detection, default `FLM_BUILD_LFM3=ON` on Linux XRT builds, and update `README.md` and `docs/aie2-architecture.md` with verified build commands and benchmarks.
