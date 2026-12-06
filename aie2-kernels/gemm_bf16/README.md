# AIE2 16-Core BF16->FP32 GEMM Overlays

This directory contains the reproducible MLIR-AIE / IRON generator for the 4-column × 4-row (16-tile) AIE2 (`NPU1`) GEMM overlays shipped in `src/xclbins_aie2/`.

## Compute Contract

Each overlay computes row-major matrix multiplication with transposed weights:

```
C[M, N] = A[M, K] @ B[N, K]^T
```

- `A`: `bfloat16`, row-major `[M, K]`
- `B`: `bfloat16`, row-major `[N, K]`
- `C`: `float32`, row-major `[M, N]`

Outputs are accumulated in FP32 inside the AIE2 array and returned in FP32 so host-side K-tile reduction rounds to BF16 only once per output element.

## Overlay Set

Five fixed-shape overlays stay within the `amdxdna` driver's 6-context concurrent hardware limit on `NPU1` while covering arbitrary `(M, K, N)` matrices with `K % 512 == 0` and `N % 512 == 0`:

| Overlay | Shape `(M, K, N)` | Core Tile `(m, k, n)` | Role |
| --- | --- | --- | --- |
| `gemm_bf16_128x512x512` | `128 × 512 × 512` | `32 × 64 × 64` | Mandatory universal base tile |
| `gemm_bf16_128x2048x2048` | `128 × 2048 × 2048` | `32 × 64 × 64` | Fast 128-row large projection tile |
| `gemm_bf16_256x512x2048` | `256 × 512 × 2048` | `64 × 64 × 32` | Fast K-remainder tile (e.g., `K = 7680`) |
| `gemm_bf16_256x2048x512` | `256 × 2048 × 512` | `64 × 64 × 32` | Fast N=512 and N-remainder tile |
| `gemm_bf16_256x2048x2048` | `256 × 2048 × 2048` | `64 × 64 × 32` | Peak 256-row throughput tile |

## Rebuilding

Requires an environment with `mlir-aie` (`aie.iron`), Peano (`PEANO_INSTALL_DIR`), and XRT (`xclbinutil` in `PATH`, plus `pyxrt` for `--verify`):

```bash
python3 aie2-kernels/gemm_bf16/build_aie2_gemm.py --out-dir src/xclbins_aie2 --verify
```
