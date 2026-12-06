# Implementation Plan: Fused AVX-512 Q4NX Single-Token Decode for LFM3

**Spec ID**: `005-lfm3-fused-q4-decode`

## Design

### 1. Fused Q4NX Matvec (`flm-dev-kit/FLM_DLL/detail/lfm3_npu/lfm3_cpu.hpp`)
- For `L == 1`, convert `x[0..K-1]` from BF16 into a `thread_local` FP32 vector (no per-call heap allocation).
- Parallelize over `rb = 0 .. row_blocks - 1` with `#pragma omp parallel for num_threads(host_threads()) schedule(static)`.
- Inside each `rb`:
  - Keep accumulators `__m512 a0 = 0, a1 = 0` in ZMM registers across all `cb = 0 .. cbs - 1`.
  - For each 32-column group `g = 0..7`:
    - Load `s[0], s[1]` and `z[0], z[1]` once.
    - Initialize group accumulators `__m512 ga0 = 0, ga1 = 0` and scalar `float x_gsum = 0.0f`.
    - For `c = 32*g .. 32*g + 31`:
      - Broadcast `xv = _mm512_set1_ps(xr[cb * 256 + c])` and `x_gsum += xr[cb * 256 + c]`.
      - Unpack plane 0 and plane 1 nibbles into `__m512i q` (handling signed two's complement when `m.is_signed`), convert to float, and accumulate `ga0 = _mm512_fmadd_ps(xv, q0f, ga0)`, `ga1 = _mm512_fmadd_ps(xv, q1f, ga1)`.
    - Fold group into `a0, a1`:
      - `a0 = _mm512_fmadd_ps(ga0, s[0], a0); a1 = _mm512_fmadd_ps(ga1, s[1], a1);`
      - If `!m.is_signed` (or always unconditionally when `mins` may be non-zero — computing `_mm512_fmadd_ps(_mm512_set1_ps(x_gsum), z[p], a[p])` costs 2 instructions per 32 columns and guarantees exact Q4_0 and Q4_1 parity!):
        `a0 = _mm512_fmadd_ps(_mm512_set1_ps(x_gsum), z[0], a0);`
        `a1 = _mm512_fmadd_ps(_mm512_set1_ps(x_gsum), z[1], a1);`
  - Convert `a0, a1` directly to 32 BF16 outputs via `f2bf_512()` and store contiguous 64 bytes to `y + rb * 32`.
- Keep `dequant_block_row()` untouched (still useful as a standalone reference and for `L > 1` host fallback), and promote `dst` / `xf` in the `L > 1` path to `thread_local` reusable buffers.

### 2. Standalone Unit Test (`src/test/lfm3_cpu_fused/`)
- Compiles on `ubuntu-latest` CI (note: checks compiler AVX-512 support or builds with `-mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma`? WAIT: check if `ubuntu-latest` GitHub Actions runner CPU supports executing AVX-512 instructions! Some GitHub-hosted `ubuntu-latest` VMs are AMD EPYC 7763 Zen 3 WITHOUT AVX-512!!).
- **Critical Portability Guard**: Because GitHub-hosted `ubuntu-latest` runners may be Zen 3 (AVX2 only, no AVX-512 runtime execution!), verify AVX-512 availability at runtime (`__builtin_cpu_supports("avx512f")` and `"avx512bw"`) or skip hardware execution gracefully when running on non-AVX-512 CPUs while STILL validating compilation cleanly!
- Verify locally on Ryzen 7 8845H (Zen 4 with full AVX-512) that every test executes and passes 100%.

### 3. Benchmark & Documentation Update
- Record exact before-vs-after `LFM3-1.7B` decode tok/s and greedy token equivalence in `specs/005-lfm3-fused-q4-decode/spec.md` and `docs/aie2-architecture.md`.
