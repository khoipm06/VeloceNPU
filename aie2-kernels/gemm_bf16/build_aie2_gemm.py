#!/usr/bin/env python3
"""Build and verify 16-core (4-column x 4-row) AIE2 (NPU1) BF16->FP32 GEMM overlays.

Generates XRT-loadable `.xclbin` and instruction `.bin` pairs computing:
    C[M, N] = A[M, K] @ B[N, K]^T
with bfloat16 inputs A, B (row-major) and float32 output C (row-major).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
import aie.iron.kernels as kernels
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1
from aie.utils.compile.jit.compilabledesign import CompilableDesign

# (M, K, N, m, k, n) overlay specifications.
# Total count stays <= 5 so all overlays fit within amdxdna's 6-context NPU1 limit.
OVERLAY_SPECS: list[tuple[int, int, int, int, int, int]] = [
    (128, 512, 512, 32, 64, 64),
    (128, 2048, 2048, 32, 64, 64),
    (256, 512, 2048, 64, 64, 32),
    (256, 2048, 512, 64, 64, 32),
    (256, 2048, 2048, 64, 64, 64),
]


def aie2_gemm_4col_f32(
    A: In,
    B: In,
    C: Out,
    *,
    M: CompileTime[int],
    K: CompileTime[int],
    N: CompileTime[int],
    m: CompileTime[int] = 32,
    k: CompileTime[int] = 64,
    n: CompileTime[int] = 64,
):
    """4-column x 4-row (16-tile) AIE2 BF16xBF16->FP32 GEMM: C = A @ B^T."""
    n_aie_rows = 4
    n_aie_cols = 4
    n_aie_cores = n_aie_rows * n_aie_cols
    fifo_depth = 2
    # Two 16 KiB output buffers and double-buffered inputs exceed 64 KiB
    # after accounting for the core's stack.
    core_output_depth = 1 if m == n == 64 else fifo_depth
    dtype_in = bfloat16
    dtype_out = np.float32

    if M % (m * n_aie_rows) != 0:
        raise ValueError(f"M={M} must be divisible by m*4={m * n_aie_rows}")
    if K % k != 0:
        raise ValueError(f"K={K} must be divisible by k={k}")
    if N % (n * n_aie_cols) != 0:
        raise ValueError(f"N={N} must be divisible by n*4={n * n_aie_cols}")

    matmul_kernel = kernels.mm(
        dim_m=m,
        dim_k=k,
        dim_n=n,
        input_dtype=dtype_in,
        output_dtype=dtype_out,
        b_col_maj=True,
        c_col_maj=False,
        use_chess=False,
        vectorized=True,
    )
    zero_kernel = getattr(matmul_kernel, "zero", None) or kernels.zero(
        m * n, dtype_out, use_chess=False
    )
    r, s, t = matmul_kernel.mac_dims
    a_dims = [(m // r, r * k), (k // s, s), (r, k), (s, 1)]
    b_dims = [(n // t, t * k), (k // s, s), (t, k), (s, 1)]
    c_from_stream = [(m // r, r * n), (n // t, t), (r, n), (t, 1)]

    dev = iron.get_current_device()
    A_ty = np.ndarray[(M * K,), np.dtype[dtype_in]]
    B_ty = np.ndarray[(N * K,), np.dtype[dtype_in]]
    C_ty = np.ndarray[(M * N,), np.dtype[dtype_out]]

    A_l2_ty = np.ndarray[(m * k,), np.dtype[dtype_in]]
    B_l2_ty = np.ndarray[(k * n,), np.dtype[dtype_in]]
    C_l2_ty = np.ndarray[(m * n * n_aie_rows,), np.dtype[dtype_out]]
    A_l1_ty = np.ndarray[(m, k), np.dtype[dtype_in]]
    B_l1_ty = np.ndarray[(k, n), np.dtype[dtype_in]]
    C_l1_ty = np.ndarray[(m, n), np.dtype[dtype_out]]

    A_l3l2_fifos, A_l2l1_fifos = [], []
    B_l3l2_fifos, B_l2l1_fifos = [], []
    C_l1l2_fifos = [[] for _ in range(n_aie_rows)]
    C_l2l3_fifos = []

    for row in range(n_aie_rows):
        a_l3l2 = ObjectFifo(A_l2_ty, name=f"A_L3L2_{row}", depth=fifo_depth)
        A_l3l2_fifos.append(a_l3l2)
        A_l2l1_fifos.append(
            a_l3l2.cons().forward(obj_type=A_l1_ty, name=f"A_L2L1_{row}", dims_to_stream=a_dims)
        )

    for col in range(n_aie_cols):
        b_l3l2 = ObjectFifo(B_l2_ty, name=f"B_L3L2_{col}", depth=fifo_depth)
        B_l3l2_fifos.append(b_l3l2)
        B_l2l1_fifos.append(
            b_l3l2.cons().forward(obj_type=B_l1_ty, name=f"B_L2L1_{col}", dims_to_stream=b_dims)
        )
        c_l2l3 = ObjectFifo(C_l2_ty, name=f"C_L2L3_{col}", depth=fifo_depth)
        C_l2l3_fifos.append(c_l2l3)
        c_tmp = c_l2l3.prod().join(
            [m * n * i for i in range(n_aie_rows)],
            obj_types=[C_l1_ty] * n_aie_rows,
            names=[f"C_L1L2_{col}_{r_idx}" for r_idx in range(n_aie_rows)],
            depths=[core_output_depth] * n_aie_rows,
            dims_from_stream=[c_from_stream] * n_aie_rows,
        )
        for r_idx in range(n_aie_rows):
            C_l1l2_fifos[r_idx].append(c_tmp[r_idx])

    K_iters = K // k
    n_tiles = (M // m) * (N // n) // n_aie_cores

    def core_fn(in_a, in_b, out_c, zero, matmul):
        for _ in range_(n_tiles) if n_tiles > 1 else range(1):
            elem_out = out_c.acquire(1)
            zero(elem_out)
            for _ in range_(K_iters) if K_iters > 1 else range(1):
                elem_in_a = in_a.acquire(1)
                elem_in_b = in_b.acquire(1)
                matmul(elem_in_a, elem_in_b, elem_out)
                in_a.release(1)
                in_b.release(1)
            out_c.release(1)

    workers = [
        Worker(
            core_fn,
            [
                A_l2l1_fifos[row].cons(),
                B_l2l1_fifos[col].cons(),
                C_l1l2_fifos[row][col].prod(),
                zero_kernel,
                matmul_kernel,
            ],
            stack_size=0xD00,
        )
        for row in range(n_aie_rows)
        for col in range(n_aie_cols)
    ]

    rt = Runtime()
    n_col_iters = N // (n * n_aie_cols)
    k_iters = K // k
    n_row_blocks = M // (m * n_aie_rows)
    with rt.sequence(A_ty, B_ty, C_ty) as (A_rt, B_rt, C_rt):
        rt.start(*workers)
        for row in range(n_row_blocks):
            tg = rt.task_group()
            for col in range(n_aie_cols):
                a_tap = TensorAccessPattern(
                    tensor_dims=[M, K],
                    offset=(row * n_aie_rows + col) * m * K,
                    sizes=[n_col_iters, k_iters, m, k],
                    strides=[0, k, K, 1],
                )
                b_tap = TensorAccessPattern(
                    tensor_dims=[N, K],
                    offset=col * n * K,
                    sizes=[n_col_iters, k_iters, n, k],
                    strides=[n_aie_cols * n * K, k, K, 1],
                )
                c_tap = TensorAccessPattern(
                    tensor_dims=[M, N],
                    offset=row * (n_aie_rows * m) * N + col * n,
                    sizes=[n_col_iters, 1, n_aie_rows * m, n],
                    strides=[n_aie_cols * n, 0, N, 1],
                )
                rt.drain(C_l2l3_fifos[col].cons(), C_rt, tap=c_tap, wait=True, task_group=tg)
                rt.fill(A_l3l2_fifos[col].prod(), A_rt, tap=a_tap, task_group=tg)
                rt.fill(B_l3l2_fifos[col].prod(), B_rt, tap=b_tap, task_group=tg)
            rt.finish_task_group(tg)

    return Program(dev, rt).resolve_program()


def verify_overlay(xclbin_path: Path, insts_path: Path, M: int, K: int, N: int, iters: int) -> None:
    """Verify exported xclbin + insts directly through XRT on /dev/accel/accel0."""
    import pyxrt as xrt

    dev = xrt.device(0)
    xb = xrt.xclbin(str(xclbin_path))
    uuid = dev.register_xclbin(xb)
    ctx = xrt.hw_context(dev, uuid)
    kernel = xrt.kernel(ctx, "MLIR_AIE")

    insts_raw = insts_path.read_bytes()
    if len(insts_raw) == 0 or len(insts_raw) % 4 != 0:
        raise RuntimeError(f"Invalid instruction binary size {len(insts_raw)} for {insts_path}")
    ninstr = len(insts_raw) // 4

    bo_instr = xrt.bo(dev, len(insts_raw), xrt.bo.flags.cacheable, kernel.group_id(1))
    bo_instr.write(insts_raw, 0)
    bo_instr.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    rng = np.random.default_rng(12345 + M + K + N)
    A_np = (rng.standard_normal((M, K)) * 0.5).astype(bfloat16)
    B_np = (rng.standard_normal((N, K)) * 0.5).astype(bfloat16)

    a_bytes = A_np.view(np.uint8).reshape(-1)
    b_bytes = B_np.view(np.uint8).reshape(-1)
    c_nbytes = M * N * 4

    bo_a = xrt.bo(dev, a_bytes.nbytes, xrt.bo.flags.host_only, kernel.group_id(3))
    bo_b = xrt.bo(dev, b_bytes.nbytes, xrt.bo.flags.host_only, kernel.group_id(4))
    bo_c = xrt.bo(dev, c_nbytes, xrt.bo.flags.host_only, kernel.group_id(5))

    bo_a.write(a_bytes, 0)
    bo_b.write(b_bytes, 0)
    bo_a.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
    bo_b.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    opcode = 3
    for _ in range(3):
        run = kernel(opcode, bo_instr, ninstr, bo_a, bo_b, bo_c)
        state = run.wait()
        if state != xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"NPU execution failed for {xclbin_path.name}: {state}")

    t0 = time.perf_counter()
    for _ in range(iters):
        run = kernel(opcode, bo_instr, ninstr, bo_a, bo_b, bo_c)
        state = run.wait()
        if state != xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"NPU execution failed for {xclbin_path.name}: {state}")
    dt = (time.perf_counter() - t0) / iters

    bo_c.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
    C_npu = np.frombuffer(bo_c.read(c_nbytes, 0), dtype=np.float32).reshape(M, N)
    C_ref = A_np.astype(np.float32) @ B_np.astype(np.float32).T

    denom = float(np.linalg.norm(C_npu) * np.linalg.norm(C_ref)) + 1e-30
    cosine = float(np.sum(C_npu * C_ref) / denom)
    max_abs = float(np.max(np.abs(C_npu - C_ref)))
    bf16_exact = float(np.mean(C_npu.astype(bfloat16) == C_ref.astype(bfloat16)) * 100.0)
    gflops = (2.0 * M * K * N) / dt / 1e9

    print(
        f"  VERIFY {xclbin_path.stem}: {dt*1000:.3f} ms | {gflops:.1f} GFLOP/s | "
        f"cosine={cosine:.8f} | max_abs={max_abs:.6f} | bf16_exact={bf16_exact:.2f}%"
    )
    if cosine < 0.99999:
        raise RuntimeError(f"Cosine {cosine} below 0.99999 threshold for {xclbin_path.stem}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 16-core AIE2 BF16->FP32 GEMM overlays")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "src" / "xclbins_aie2",
        help="Destination directory for compiled .xclbin and .bin files",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Execute and numerically verify every built overlay on local AIE2 NPU hardware",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=10,
        help="Benchmark iterations per overlay when --verify is enabled",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    iron.set_current_device(NPU1())

    for M, K, N, m, k, n in OVERLAY_SPECS:
        stem = f"gemm_bf16_{M}x{K}x{N}"
        print(f"Building {stem} (tile {m}x{k}x{n}, 4x4=16 AIE2 cores)...")
        design = CompilableDesign(
            aie2_gemm_4col_f32,
            compile_kwargs={"M": M, "K": K, "N": N, "m": m, "k": k, "n": n},
            use_cache=True,
        )
        xclbin_src, insts_src = design.compile()
        xclbin_dst = args.out_dir / f"{stem}.xclbin"
        insts_dst = args.out_dir / f"{stem}.bin"
        shutil.copy2(xclbin_src, xclbin_dst)
        shutil.copy2(insts_src, insts_dst)
        print(
            f"  Wrote {xclbin_dst.name} ({xclbin_dst.stat().st_size} B) and "
            f"{insts_dst.name} ({insts_dst.stat().st_size} B)"
        )
        if args.verify:
            verify_overlay(xclbin_dst, insts_dst, M, K, N, args.iters)

    return 0


if __name__ == "__main__":
    sys.exit(main())
