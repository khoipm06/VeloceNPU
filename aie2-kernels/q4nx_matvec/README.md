# AIE2 4-Column 14-Core Dynamic-Shape Q4NX L=1 Matvec Overlay

This directory contains the reproducible MLIR-AIE / IRON generator for the 4-column AIE2 (`NPU1`) quantized `L = 1` matrix-vector overlay shipped in `src/xclbins_aie2/q4nx_matvec_4col.{xclbin,bin}`.

## Compute Contract

Computes single-token quantized matrix-vector products directly from native 5120-byte `vblocks=2` Q4NX weight blocks without host BF16 dequantization:

```
Y[N] (fp32) = dequant(W_q4nx[N, K]) @ X[K] (bf16)
```

- **`W` (`bo_w`)**: Native `vblocks=2` Q4NX blocks (`32 rows × 256 cols`, `5120 B/block`), read directly at any 64-byte-aligned byte offset inside a persistent `host_only` XRT BO. Supports both **Q4_0 signed** (native AIE2 `int4 -> int8` hardware `aie::unpack`) and **Q4_1 unsigned** (`uint4 -> uint8` `aie::unpack` + per-group `mins * x_gsum`) at runtime.
- **`X` (`bo_x`)**: Fixed `4384 × int32` (`17,536 B`, `K_max = 8192`) header+activation buffer:
  - Words `[0 .. 4095]`: `x[0..K-1]` as `bfloat16`
  - Words `[4096 .. 4351]`: `x_gsum[0..K/32-1]` as `float32` (used for Q4_1 unsigned)
  - Word `4352`: `n_cb = K / 256` (`1..32`)
  - Word `4353`: `is_signed` (`1` = Q4_0 signed, `0` = Q4_1 unsigned)
  - Words `[4354 .. 4360]`: balanced 64-row group counts across the 7 weight streams
- **`Y` (`bo_y`)**: `float32` output vector `[N]`.

## Topology & Single-Context Dynamic Scaling

- **Hardware mapping**: 7 of 8 NPU1 Shim MM2S channels stream `W` (columns 0–2 × 2 channels + column 3 × 1 channel) through MemTiles splitting `vblocks=2` pairs to **14 AIE2 vector cores**; the 8th Shim MM2S channel broadcasts `X` once per dispatch.
- **Single `hw_context` budget**: Because the core loop reads `(n_cb, is_signed, stream_grps)` from `X` at runtime, one `.xclbin` (~90 KB) and one 2168-byte template `.bin` cover arbitrary runtime `(N, K)` (`N >= 448, N % 64 == 0`; `256 <= K <= 8192, K % 256 == 0`) by patching the 7 `Y` and 7 `W` Shim DMA BD lengths and byte offsets.

## Rebuilding

Requires `mlir-aie` (`aie.iron`), Peano (`PEANO_INSTALL_DIR`), and XRT (`xclbinutil` in `PATH`, plus `pyxrt` for `--verify`):

```bash
python3 aie2-kernels/q4nx_matvec/build_aie2_q4mv.py --out-dir src/xclbins_aie2 --verify
```
