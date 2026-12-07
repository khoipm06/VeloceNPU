#!/usr/bin/env python3
"""Build and verify the 4-column 14-core dynamic-shape AIE2 (NPU1) Q4NX L=1 matvec overlay.

Generates a single XRT-loadable `q4nx_matvec_4col.xclbin` + template `q4nx_matvec_4col.bin`
pair computing:
    Y[N] (fp32) = dequant(W_q4nx[N, K]) @ X[K] (bf16)
directly from native 5120-byte `vblocks=2` Q4NX blocks for arbitrary runtime (N, K)
(N >= 448, N % 64 == 0; 256 <= K <= 8192, K % 256 == 0) and both Q4_0 signed and Q4_1
unsigned weights.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.dialects.arith import index_cast
from aie.extras.types import i32, index as index_ty
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1, Tile
from aie.utils.compile.jit.compilabledesign import CompilableDesign

K_MAX = 8192
X_WORDS = K_MAX // 2 + K_MAX // 32 + 32  # 4096 + 256 + 32 = 4384 i32 words (17,536 B)
N_STREAMS = 7
RPS = 2  # 2 cores per stream via MemTile split -> 14 cores matching native vblocks=2 layout
REF_N = 8192
REF_K = 2048

KERNEL_SRC = r"""
#define NOCPP
#include <aie_api/aie.hpp>
#include <stdint.h>

static __attribute__((noinline)) void accum_signed(
    const uint8_t *__restrict blk,
    const bfloat16 *__restrict x_cb,
    float *__restrict y_acc,
    int32_t cb_idx) {
    const bfloat16 *scales = reinterpret_cast<const bfloat16 *>(blk);
    const uint8_t  *qs_u8  = blk + 1024;
    constexpr int pr = 16;

    for (int strip = 0; strip < 2; strip++) {
        const int row = strip * pr;
        aie::accum<accfloat, pr> c_acc;
        if (cb_idx == 0) {
            c_acc = aie::zeros<accfloat, pr>();
        } else {
            c_acc.from_vector(aie::load_v<pr>(y_acc + row));
        }

        const uint8_t *qp = qs_u8 + strip * 256 * 8;
        const bfloat16 *xp = x_cb;
        uint32_t sm_off = row;

        for (int g = 0; g < 8; g++) {
            aie::vector<bfloat16, 32> x_col = aie::load_v<32>(xp);
            xp += 32;
            aie::vector<bfloat16, pr> sc = aie::load_v<pr>(scales + sm_off);
            sm_off += 32;

            aie::accum<accfloat, pr> tacc;
#pragma clang loop unroll(full)
            for (int sv = 0; sv < 4; sv++) {
                aie::vector<int4, 128> qv = aie::load_v<128>(reinterpret_cast<const int4 *>(qp));
                qp += 64;
                aie::vector<int8_t, 128> u8 = aie::unpack(qv);
                aie::vector<bfloat16, 32> b0 = aie::to_float<bfloat16>(u8.extract<32>(0));
                aie::vector<bfloat16, 32> b1 = aie::to_float<bfloat16>(u8.extract<32>(1));
                aie::vector<bfloat16, 32> b2 = aie::to_float<bfloat16>(u8.extract<32>(2));
                aie::vector<bfloat16, 32> b3 = aie::to_float<bfloat16>(u8.extract<32>(3));

                if (sv == 0) {
                    tacc = aie::mul(b0.extract<16>(0), x_col.get(0));
                } else {
                    tacc = aie::mac(tacc, b0.extract<16>(0), x_col.get(sv * 8 + 0));
                }
                tacc = aie::mac(tacc, b0.extract<16>(1), x_col.get(sv * 8 + 1));
                tacc = aie::mac(tacc, b1.extract<16>(0), x_col.get(sv * 8 + 2));
                tacc = aie::mac(tacc, b1.extract<16>(1), x_col.get(sv * 8 + 3));
                tacc = aie::mac(tacc, b2.extract<16>(0), x_col.get(sv * 8 + 4));
                tacc = aie::mac(tacc, b2.extract<16>(1), x_col.get(sv * 8 + 5));
                tacc = aie::mac(tacc, b3.extract<16>(0), x_col.get(sv * 8 + 6));
                tacc = aie::mac(tacc, b3.extract<16>(1), x_col.get(sv * 8 + 7));
            }
            aie::vector<float, pr> t_f32 = tacc.template to_vector<float>();
            aie::vector<float, pr> sc_f32 = aie::accum<accfloat, pr>(sc).template to_vector<float>();
            c_acc = aie::mac(c_acc, t_f32, sc_f32);
        }
        aie::store_v(y_acc + row, c_acc.template to_vector<float>());
    }
}

static __attribute__((noinline)) void accum_unsigned(
    const uint8_t *__restrict blk,
    const bfloat16 *__restrict x_cb,
    const float *__restrict gsum_cb,
    float *__restrict y_acc,
    int32_t cb_idx) {
    const bfloat16 *scales = reinterpret_cast<const bfloat16 *>(blk);
    const bfloat16 *mins   = scales + 256;
    const uint8_t  *qs_u8  = blk + 1024;
    constexpr int pr = 16;

    for (int strip = 0; strip < 2; strip++) {
        const int row = strip * pr;
        aie::accum<accfloat, pr> c_acc;
        if (cb_idx == 0) {
            c_acc = aie::zeros<accfloat, pr>();
        } else {
            c_acc.from_vector(aie::load_v<pr>(y_acc + row));
        }

        const uint8_t *qp = qs_u8 + strip * 256 * 8;
        const bfloat16 *xp = x_cb;
        const float *gp = gsum_cb;
        uint32_t sm_off = row;

        for (int g = 0; g < 8; g++) {
            aie::vector<bfloat16, 32> x_col = aie::load_v<32>(xp);
            xp += 32;
            aie::vector<bfloat16, pr> sc = aie::load_v<pr>(scales + sm_off);
            aie::vector<bfloat16, pr> mn = aie::load_v<pr>(mins + sm_off);
            float gsum = *gp++;
            sm_off += 32;

            aie::accum<accfloat, pr> tacc;
#pragma clang loop unroll(full)
            for (int sv = 0; sv < 4; sv++) {
                aie::vector<uint4, 128> qv = aie::load_v<128>(reinterpret_cast<const uint4 *>(qp));
                qp += 64;
                aie::vector<uint8_t, 128> u8 = aie::unpack(qv);
                aie::vector<bfloat16, 32> b0 = aie::to_float<bfloat16>(u8.extract<32>(0));
                aie::vector<bfloat16, 32> b1 = aie::to_float<bfloat16>(u8.extract<32>(1));
                aie::vector<bfloat16, 32> b2 = aie::to_float<bfloat16>(u8.extract<32>(2));
                aie::vector<bfloat16, 32> b3 = aie::to_float<bfloat16>(u8.extract<32>(3));

                if (sv == 0) {
                    tacc = aie::mul(b0.extract<16>(0), x_col.get(0));
                } else {
                    tacc = aie::mac(tacc, b0.extract<16>(0), x_col.get(sv * 8 + 0));
                }
                tacc = aie::mac(tacc, b0.extract<16>(1), x_col.get(sv * 8 + 1));
                tacc = aie::mac(tacc, b1.extract<16>(0), x_col.get(sv * 8 + 2));
                tacc = aie::mac(tacc, b1.extract<16>(1), x_col.get(sv * 8 + 3));
                tacc = aie::mac(tacc, b2.extract<16>(0), x_col.get(sv * 8 + 4));
                tacc = aie::mac(tacc, b2.extract<16>(1), x_col.get(sv * 8 + 5));
                tacc = aie::mac(tacc, b3.extract<16>(0), x_col.get(sv * 8 + 6));
                tacc = aie::mac(tacc, b3.extract<16>(1), x_col.get(sv * 8 + 7));
            }
            aie::vector<float, pr> t_f32 = tacc.template to_vector<float>();
            aie::vector<float, pr> sc_f32 = aie::accum<accfloat, pr>(sc).template to_vector<float>();
            aie::vector<float, pr> mn_f32 = aie::accum<accfloat, pr>(mn).template to_vector<float>();
            c_acc = aie::mac(c_acc, t_f32, sc_f32);
            c_acc = aie::mac(c_acc, mn_f32, gsum);
        }
        aie::store_v(y_acc + row, c_acc.template to_vector<float>());
    }
}

extern "C" {
void q4nx_accum_dyn(const uint8_t *__restrict blk,
                    const int32_t *__restrict x_pack_i32,
                    float *__restrict y_acc,
                    int32_t cb_idx) {
    const bfloat16 *x_all = reinterpret_cast<const bfloat16 *>(x_pack_i32);
    const float *gsum_all = reinterpret_cast<const float *>(x_pack_i32 + 4096);
    const int32_t is_signed = x_pack_i32[4353];
    if (is_signed) {
        accum_signed(blk, x_all + cb_idx * 256, y_acc, cb_idx);
    } else {
        accum_unsigned(blk, x_all + cb_idx * 256, gsum_all + cb_idx * 8, y_acc, cb_idx);
    }
}
}
"""


def aie2_q4nx_matvec_4col(
    W: In,
    X: In,
    Y: Out,
    *,
    N_ref: CompileTime[int] = REF_N,
    K_ref: CompileTime[int] = REF_K,
):
    """4-column 14-core (7 weight streams + 1 activation stream) dynamic Q4NX matvec."""
    qb_rows = 32
    qb_cols = 256
    words_per_blk = 1280  # 5120 B / 4

    n_rb_ref = N_ref // qb_rows
    n_cb_ref = K_ref // qb_cols
    total_grps = n_rb_ref // RPS
    base_g = total_grps // N_STREAMS
    rem_g = total_grps % N_STREAMS
    stream_grps = [base_g + (1 if s < rem_g else 0) for s in range(N_STREAMS)]

    W_words_ref = n_rb_ref * n_cb_ref * words_per_blk
    W_ty = np.ndarray[(W_words_ref,), np.dtype[np.uint32]]
    X_ty = np.ndarray[(X_WORDS,), np.dtype[np.int32]]
    Y_ty = np.ndarray[(N_ref,), np.dtype[np.float32]]
    blk_ty = np.ndarray[(words_per_blk,), np.dtype[np.uint32]]
    y_blk_ty = np.ndarray[(qb_rows,), np.dtype[np.float32]]
    stream_w_ty = np.ndarray[(RPS * words_per_blk,), np.dtype[np.uint32]]
    stream_y_ty = np.ndarray[(RPS * qb_rows,), np.dtype[np.float32]]

    k_accum = ExternalFunction(
        name="q4nx_accum_dyn",
        source_string=KERNEL_SRC,
        arg_types=[blk_ty, X_ty, y_blk_ty, np.int32],
    )

    dev = iron.get_current_device()
    x_fifo = ObjectFifo(X_ty, name="X_in", depth=1)

    stream_tiles = [
        [Tile(0, 2), Tile(0, 3)],
        [Tile(0, 4), Tile(0, 5)],
        [Tile(1, 2), Tile(1, 3)],
        [Tile(1, 4), Tile(1, 5)],
        [Tile(2, 2), Tile(2, 3)],
        [Tile(2, 4), Tile(2, 5)],
        [Tile(3, 2), Tile(3, 3)],
    ]

    w_l3, y_l3, workers = [], [], []

    def make_core_fn(stream_idx: int):
        def core_fn(in_w, in_x, out_y, acc_fn):
            x_buf = in_x.acquire(1)
            n_cb_rt = index_cast(index_ty(), x_buf[4352])
            my_grps_rt = index_cast(index_ty(), x_buf[4354 + stream_idx])
            for _ in range_(my_grps_rt):
                y_buf = out_y.acquire(1)
                for cb in range_(n_cb_rt):
                    w_buf = in_w.acquire(1)
                    acc_fn(w_buf, x_buf, y_buf, index_cast(i32(), cb))
                    in_w.release(1)
                out_y.release(1)
            in_x.release(1)

        return core_fn

    for s in range(N_STREAMS):
        wf = ObjectFifo(stream_w_ty, name=f"W_L3L2_s{s}", depth=2)
        w_split = wf.cons().split(
            [0, words_per_blk],
            obj_types=[blk_ty, blk_ty],
            names=[f"W_L2L1_s{s}_r0", f"W_L2L1_s{s}_r1"],
            depths=[2, 2],
        )
        yf = ObjectFifo(stream_y_ty, name=f"Y_L2L3_s{s}", depth=2)
        y_join = yf.prod().join(
            [0, qb_rows],
            obj_types=[y_blk_ty, y_blk_ty],
            names=[f"Y_L1L2_s{s}_r0", f"Y_L1L2_s{s}_r1"],
            depths=[2, 2],
        )
        w_l3.append(wf)
        y_l3.append(yf)
        cf = make_core_fn(s)
        for r in range(RPS):
            workers.append(
                Worker(
                    cf,
                    [w_split[r].cons(), x_fifo.cons(), y_join[r].prod(), k_accum],
                    tile=stream_tiles[s][r],
                    stack_size=0xD00,
                )
            )

    rt = Runtime()
    with rt.sequence(W_ty, X_ty, Y_ty) as (W_rt, X_rt, Y_rt):
        rt.start(*workers)
        tg_x = rt.task_group()
        rt.fill(x_fifo.prod(), X_rt, wait=True, task_group=tg_x)
        rt.finish_task_group(tg_x)
        tg = rt.task_group()
        w_off = 0
        y_off = 0
        for s in range(N_STREAMS):
            my_words = stream_grps[s] * RPS * n_cb_ref * words_per_blk
            my_rows = stream_grps[s] * RPS * qb_rows
            w_tap = TensorAccessPattern(
                tensor_dims=[W_words_ref], offset=w_off, sizes=[1, 1, 1, my_words], strides=[0, 0, 0, 1]
            )
            y_tap = TensorAccessPattern(
                tensor_dims=[N_ref], offset=y_off, sizes=[1, 1, 1, my_rows], strides=[0, 0, 0, 1]
            )
            rt.drain(y_l3[s].cons(), Y_rt, tap=y_tap, wait=True, task_group=tg)
            rt.fill(w_l3[s].prod(), W_rt, tap=w_tap, task_group=tg)
            w_off += my_words
            y_off += my_rows
        rt.finish_task_group(tg)

    return Program(dev, rt).resolve_program()


def pack_q4nx_vblocks2(W_f32: np.ndarray, is_signed: bool) -> tuple[np.ndarray, np.ndarray]:
    """Pack float32 [N, K] into native vblocks=2 Q4NX bytes and return exact dequantized FP32 oracle."""
    N, K = W_f32.shape
    n_rb, n_cb = N // 32, K // 256
    assert n_rb % 2 == 0 and K % 256 == 0
    # Reshape to [n_rb, 32, n_cb, 8, 32] -> transpose to [n_rb, n_cb, 8, 32, 32]
    blocks = W_f32.reshape(n_rb, 32, n_cb, 8, 32).transpose(0, 2, 3, 1, 4)
    if is_signed:
        amax = np.max(np.abs(blocks), axis=-1)
        sc_bf = np.where(amax > 0.0, amax / 7.0, 1.0).astype(bfloat16)
        sc_f32 = sc_bf.astype(np.float32)
        q = np.clip(np.round(blocks / sc_f32[..., None]), -8, 7).astype(np.int8)
        u = (q & 0x0F).astype(np.uint8)
        mn_bf = np.zeros_like(sc_bf)
        W_ref = (q.astype(np.float32) * sc_f32[..., None]).transpose(0, 3, 1, 2, 4).reshape(N, K)
    else:
        mn_bf = np.min(blocks, axis=-1).astype(bfloat16)
        mn_f32 = mn_bf.astype(np.float32)
        mx = np.max(blocks, axis=-1)
        sc_bf = np.where(mx > mn_f32, (mx - mn_f32) / 15.0, 1.0).astype(bfloat16)
        sc_f32 = sc_bf.astype(np.float32)
        u = np.clip(np.round((blocks - mn_f32[..., None]) / sc_f32[..., None]), 0, 15).astype(np.uint8)
        W_ref = (u.astype(np.float32) * sc_f32[..., None] + mn_f32[..., None]).transpose(0, 3, 1, 2, 4).reshape(N, K)

    # Pack nibbles: u is [n_rb, n_cb, 8, 32, 32] -> [n_rb, n_cb, 2, 16, 256] -> [n_rb, n_cb, 2, 256, 8]
    u_full = u.transpose(0, 1, 3, 2, 4).reshape(n_rb, n_cb, 2, 16, 256)
    lo = u_full[:, :, :, 0::2, :].transpose(0, 1, 2, 4, 3)
    hi = u_full[:, :, :, 1::2, :].transpose(0, 1, 2, 4, 3)
    qs = (lo | (hi << 4)).reshape(n_rb, n_cb, 4096)

    plain = np.empty((n_rb, n_cb, 5120), dtype=np.uint8)
    plain[:, :, :512] = np.ascontiguousarray(sc_bf).view(np.uint8).reshape(n_rb, n_cb, 512)
    plain[:, :, 512:1024] = np.ascontiguousarray(mn_bf).view(np.uint8).reshape(n_rb, n_cb, 512)
    plain[:, :, 1024:] = qs

    # vblocks=2 interleave: [n_rb // 2, 2, n_cb, 5120] -> [n_rb // 2, n_cb, 2, 5120]
    reordered = plain.reshape(n_rb // 2, 2, n_cb, 5120).transpose(0, 2, 1, 3).reshape(-1)
    return reordered, W_ref


def parse_patch_slots(tpl_words: list[int]) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Locate and validate the 7 (len, off1, off2) word triples for Y and W in the template binary."""
    total_grps = REF_N // 64
    ref_grps = [total_grps // N_STREAMS + (1 if s < total_grps % N_STREAMS else 0) for s in range(N_STREAMS)]
    y_slots: list[tuple[int, int, int]] = []
    w_slots: list[tuple[int, int, int]] = []
    y_off_exp = 0
    w_off_exp = 0
    cursor = 0
    for s in range(N_STREAMS):
        ylen = ref_grps[s] * 64
        wlen = ref_grps[s] * RPS * (REF_K // 256) * 1280
        yi = next(i for i in range(cursor, len(tpl_words)) if tpl_words[i] == ylen)
        if tpl_words[yi + 1] != y_off_exp or tpl_words[yi + 18] != y_off_exp:
            raise RuntimeError(f"Template Y BD layout mismatch at stream {s}")
        y_slots.append((yi, yi + 1, yi + 18))
        wi = next(i for i in range(yi + 1, len(tpl_words)) if tpl_words[i] == wlen)
        if tpl_words[wi + 1] != w_off_exp or tpl_words[wi + 18] != w_off_exp:
            raise RuntimeError(f"Template W BD layout mismatch at stream {s}")
        w_slots.append((wi, wi + 1, wi + 18))
        y_off_exp += ylen * 4
        w_off_exp += wlen * 4
        cursor = wi + 19
    return y_slots, w_slots


def patch_insts(
    tpl_words: list[int],
    y_slots: list[tuple[int, int, int]],
    w_slots: list[tuple[int, int, int]],
    N: int,
    K: int,
    w_base_off: int = 0,
    y_base_off: int = 0,
) -> bytes:
    total_grps = N // 64
    base_g, rem_g = total_grps // N_STREAMS, total_grps % N_STREAMS
    n_cb = K // 256
    words = list(tpl_words)
    y_off = y_base_off
    w_off = w_base_off
    for s in range(N_STREAMS):
        g = base_g + (1 if s < rem_g else 0)
        ylen = g * 64
        wlen = g * RPS * n_cb * 1280
        yl, yo1, yo2 = y_slots[s]
        wl, wo1, wo2 = w_slots[s]
        words[yl], words[yo1], words[yo2] = ylen, y_off, y_off
        words[wl], words[wo1], words[wo2] = wlen, w_off, w_off
        y_off += ylen * 4
        w_off += wlen * 4
    return struct.pack(f"<{len(words)}I", *words)


def verify_overlay(xclbin_path: Path, insts_path: Path, iters: int) -> None:
    """Verify compiled xclbin + template bin across representative Q4_0 and Q4_1 shapes on NPU1."""
    import pyxrt as xrt

    tpl_raw = insts_path.read_bytes()
    if len(tpl_raw) == 0 or len(tpl_raw) % 4 != 0:
        raise RuntimeError(f"Invalid template binary size {len(tpl_raw)}")
    tpl_words = list(struct.unpack(f"<{len(tpl_raw) // 4}I", tpl_raw))
    y_slots, w_slots = parse_patch_slots(tpl_words)

    dev = xrt.device(0)
    xb = xrt.xclbin(str(xclbin_path))
    ctx = xrt.hw_context(dev, dev.register_xclbin(xb))
    kern = xrt.kernel(ctx, "MLIR_AIE")

    bo_instr = xrt.bo(dev, len(tpl_raw), xrt.bo.flags.cacheable, kern.group_id(1))
    bo_w = xrt.bo(dev, 64 * 1024 * 1024, xrt.bo.flags.host_only, kern.group_id(3))
    bo_x = xrt.bo(dev, X_WORDS * 4, xrt.bo.flags.host_only, kern.group_id(4))
    bo_y = xrt.bo(dev, 65536 * 4, xrt.bo.flags.host_only, kern.group_id(5))

    rng = np.random.default_rng(20260412)
    shapes = [
        (448, 256, 1, 0),            # minimum boundary shape (Q4_0)
        (448, 256, 0, 5120 * 14),    # minimum boundary shape (Q4_1, non-zero offset)
        (2048, 2048, 1, 0),          # LFM3/LFM2/Llama-1B proj
        (6144, 2048, 1, 2621440),    # LFM3 conv_in at 2.5MB offset
        (7680, 2048, 1, 0),          # LFM3 w1/w3
        (2048, 7680, 1, 0),          # LFM3 w2 (K=7680)
        (8192, 3072, 1, 0),          # Llama-3.2-3B ffn_up/gate
        (3072, 8192, 1, 0),          # Llama-3.2-3B ffn_down (K=8192)
        (3072, 1024, 1, 0),          # Qwen3-0.6B ffn_up/gate
        (32768, 2048, 0, 10485760),  # LFM3/Llama-1B lm_head Q4_1 at 10MB offset
        (32768, 3072, 0, 0),         # Llama-3.2-3B lm_head Q4_1 (62.9 MB)
    ]

    for N, K, is_signed, w_off in shapes:
        W_f32 = (rng.standard_normal((N, K)) * 0.25).astype(np.float32)
        W_q4, W_ref = pack_q4nx_vblocks2(W_f32, bool(is_signed))
        x_bf = (rng.standard_normal((K,)) * 0.5).astype(bfloat16)
        x_f32 = x_bf.astype(np.float32)
        x_gsum = np.sum(x_f32.reshape(K // 32, 32), axis=1).astype(np.float32)
        y_ref = W_ref @ x_f32

        total_grps = N // 64
        x_pack = np.zeros(X_WORDS, dtype=np.uint32)
        x_pack[: K // 2] = x_bf.view(np.uint32)
        x_pack[4096 : 4096 + K // 32] = x_gsum.view(np.uint32)
        x_pack[4352] = np.uint32(K // 256)
        x_pack[4353] = np.uint32(is_signed)
        for s in range(N_STREAMS):
            x_pack[4354 + s] = np.uint32(total_grps // N_STREAMS + (1 if s < total_grps % N_STREAMS else 0))

        patched = patch_insts(tpl_words, y_slots, w_slots, N, K, w_base_off=w_off)
        bo_instr.write(patched, 0)
        bo_instr.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        bo_w.write(W_q4, w_off)
        bo_w.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, W_q4.nbytes, w_off)
        bo_x.write(x_pack.view(np.uint8), 0)
        bo_x.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

        for _ in range(5):
            r = kern(3, bo_instr, len(patched) // 4, bo_w, bo_x, bo_y)
            if r.wait() != xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
                raise RuntimeError(f"NPU execution failed for {N}x{K}")

        t0 = time.perf_counter()
        for _ in range(iters):
            r = kern(3, bo_instr, len(patched) // 4, bo_w, bo_x, bo_y)
            if r.wait() != xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
                raise RuntimeError(f"NPU execution failed for {N}x{K}")
        dt = (time.perf_counter() - t0) / iters

        bo_y.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, N * 4, 0)
        y_npu = np.frombuffer(bo_y.read(N * 4, 0), dtype=np.float32)
        cos = float(np.dot(y_npu, y_ref) / (np.linalg.norm(y_npu) * np.linalg.norm(y_ref) + 1e-30))
        max_abs = float(np.max(np.abs(y_npu - y_ref)))
        gb_s = (W_q4.nbytes / 1e9) / dt
        tag = "Q4_0" if is_signed else "Q4_1"
        print(
            f"  VERIFY [{tag} {N:5d}x{K:4d} off={w_off:8d}]: {dt*1000:.3f} ms | "
            f"{gb_s:5.2f} GB/s | cosine={cos:.8f} | max_abs={max_abs:.6f}"
        )
        if cos < 0.99999:
            raise RuntimeError(f"Cosine {cos} below 0.99999 for {tag} {N}x{K}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 4-column 14-core dynamic AIE2 Q4NX L=1 matvec overlay")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "src" / "xclbins_aie2",
        help="Destination directory for compiled .xclbin and .bin files",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Execute and numerically verify across representative shapes on local AIE2 NPU hardware",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=20,
        help="Benchmark iterations per shape when --verify is enabled",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    iron.set_current_device(NPU1())

    stem = "q4nx_matvec_4col"
    print(f"Building {stem} (4 columns, 7 weight streams + 1 X stream, 14 AIE2 cores, K_max={K_MAX})...")
    design = CompilableDesign(
        aie2_q4nx_matvec_4col,
        compile_kwargs={"N_ref": REF_N, "K_ref": REF_K},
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
        verify_overlay(xclbin_dst, insts_dst, args.iters)

    return 0


if __name__ == "__main__":
    sys.exit(main())
