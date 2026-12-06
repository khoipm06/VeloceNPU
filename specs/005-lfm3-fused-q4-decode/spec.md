# Feature Specification: Fused AVX-512 Q4NX Single-Token Decode for LFM3

**Spec ID**: `005-lfm3-fused-q4-decode`
**Status**: Completed

## Problem Statement

On AMD Ryzen 7 8845H (8 physical AVX-512 cores, AIE2 host decode path), `LFM3-1.7B` single-token decode (`L = 1`) currently achieves ~14–16 tok/s despite ~1.05 GB of active Q4 weights per token (~45–55 tok/s DRAM bandwidth ceiling).

Inspection of `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_cpu.hpp::matmul()` reveals why: on every `L = 1` projection (~143 calls per token including the `128000 × 2048` `lm_head`), each OpenMP thread allocates a `std::vector<float> dst(K * 32 + 16)` buffer, dequantizes 32-row Q4NX blocks into FP32 in `dst[]`, and immediately re-reads `dst[]` once for a single input vector `x`. For `lm_head` alone, this generates ~1 GB of intermediate writes plus ~1 GB of reads per token (over 16 GB/token of avoidable memory traffic across all projections).

## Goals & Acceptance Criteria

1. **Zero-Intermediate Fused Q4NX Matvec (`L = 1`)**:
   - Add `lfm3_cpu::matmul_vec_fused()` in `flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_cpu.hpp`, invoked automatically by `lfm3_cpu::matmul()` when `L == 1`.
   - Accumulate `sum_c x[c] * q[r][c]` in two AVX-512 registers per 32-row block directly while unpacking nibbles, factoring out the group-constant `scale[g][r]` and `min[g][r]` once per 32-column group (`s * sum(x*q) + z * sum(x)`).
   - Eliminate all per-call heap allocations (`dst[]` and `xf[]`) on the `L == 1` path and reuse `thread_local` scratch for `L > 1`.
   - Use only portable AVX-512F/VL/BW/DQ + FMA intrinsics (matching `flm-dev-kit/FLM_DLL/flags.mk`).
2. **Numerical Equivalence**:
   - Standalone unit test `src/test/lfm3_cpu_fused/` verifies both signed Q4_0 (`is_signed = true`) and unsigned Q4_1 with non-zero mins (`is_signed = false`, matching `lm_head`) across strided/interleaved `qmat` views (`vblocks = 1, 2`, sliced up/gate bands) against the unfused `dequant_block_row` reference with cosine >= `0.999999` and >= `99.9%` bit-exact BF16 output, wired into `.github/workflows/cpu-tests.yml`.
3. **Measured End-to-End Speedup & Model Equivalence**:
   - Benchmark real `FastFlowLM/LFM3-1.7B-NPU2` decode throughput (`--greedy 64`) before vs after on AMD Ryzen 7 8845H and verify greedy token equivalence + logit cosine >= `0.99999` vs baseline.
   - Verify both XRT and HRX (`FLM_USE_HRX=1`) builds compile cleanly.

## Empirical Verification Results (AMD Ryzen 7 8845H)

- **Unit Tests (`test_lfm3_cpu_fused`)**: All 4 Q4NX layout configurations (`q4_0_interleaved_v2`, `q4_0_upgate_sliced`, `q4_1_lm_head_plain`, `q4_1_v2_non_power2_k`) achieved `cosine=1.0`, `max_abs=0`, `bf16_exact=100%` for both `matmul_vec_fused` (`L=1`) and `dequant_submatrix_bf16`, plus `L=5` `thread_local` scratch verification.
- **Full `LFM3-1.7B-NPU2` 64-Token Greedy Decode Benchmark** (256-token AIE2 prefill + 64 decode tokens):
  - Before (unfused): `prefill_ms=939`, `decode_ms=4078` (`15.69 tok/s`).
  - After (fused): `prefill_ms=892` (`287.0 tok/s`), `decode_ms=2454` (`26.08 tok/s`, **1.66x speedup**).
  - Numerical equivalence: final logit cosine = `0.9999999984` (`127989/128000` = `99.99%` bit-exact), `64/64` greedy tokens identical.
