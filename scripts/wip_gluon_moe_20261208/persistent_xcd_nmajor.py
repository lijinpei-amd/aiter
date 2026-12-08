#!/usr/bin/env python3
"""OptA1 XCD-strided persistent Gluon MoE GEMM kernel with XCD_EXPERT_NMAJOR support."""

import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from aiter.ops.triton._gluon_kernels.gfx950.moe._config import (
    KernelFuncConfig,
    KernelTuningConfig,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    constexpr_fields,
    require_constexpr,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import KernelLayout
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    QuantExpertTensor,
    QuantTokenTensor,
    ResultTensor,
    RoutingMeta,
    TileSched,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe.moe_gemm import _moe_gemm_tile

_TS_XCD_EXPERT_NMAJOR: gl.constexpr = gl.constexpr(int(TileSched.XCD_EXPERT_NMAJOR))
_TS_XCD_EXPERT_NMAJOR_SNAKE: gl.constexpr = gl.constexpr(
    int(TileSched.XCD_EXPERT_NMAJOR_SNAKE)
)


@gluon.jit
def _xcd_range(cta_id, total_tiles, NUM_XCDS: gl.constexpr):
    """Return (xcd, cu_in_xcd, xcd_start, xcd_end) matching remap_xcd exactly."""
    xcd = cta_id % NUM_XCDS
    cu_in_xcd = cta_id // NUM_XCDS
    pids_per_xcd = (total_tiles + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = total_tiles % NUM_XCDS
    tall_xcds = gl.where(tall_xcds == 0, NUM_XCDS, tall_xcds)
    is_tall = xcd < tall_xcds
    xcd_start = gl.where(
        is_tall,
        xcd * pids_per_xcd,
        tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1),
    )
    xcd_len = gl.where(is_tall, pids_per_xcd, pids_per_xcd - 1)
    return xcd, cu_in_xcd, xcd_start, xcd_start + xcd_len


@gluon.jit
def _lookup_tile(tile_id, unpadded_m, grid_n, rt, tuning_cfg):
    """Map post-remap_xcd linear tile index ``tile_id`` to routing coordinates."""
    if require_constexpr(
        tuning_cfg.TILE_SCHED == _TS_XCD_EXPERT_NMAJOR
        or tuning_cfg.TILE_SCHED == _TS_XCD_EXPERT_NMAJOR_SNAKE
    ):
        m_probe = tile_id // grid_n
        expt_data = gl.load(rt.expt_block_pid_map + m_probe)
        expt_id = expt_data & 0x0000FFFF
        block_probe = (expt_data.to(gl.uint32) >> 16).to(gl.int32)
        expt_m_start = m_probe - block_probe
        M_e = gl.load(rt.expt_hist + expt_id)
        start_m = gl.load(rt.expt_offs_raw + expt_id)
        bpe_e = (M_e + tuning_cfg.BLOCK_M - 1) // tuning_cfg.BLOCK_M
        e_local = tile_id - expt_m_start * grid_n
        if require_constexpr(tuning_cfg.GROUP_M == 0):
            pid_n = e_local // bpe_e
            block_id = e_local - pid_n * bpe_e
        else:
            gm = gl.minimum(bpe_e, tuning_cfg.GROUP_M)
            num_in_grp = gm * grid_n
            grp_id = e_local // num_in_grp
            first_m = grp_id * gm
            gs_m = gl.minimum(bpe_e - first_m, gm)
            rem = e_local - first_m * grid_n
            pid_n = rem // gs_m
            block_id = first_m + (rem - pid_n * gs_m)
            if require_constexpr(tuning_cfg.TILE_SCHED == _TS_XCD_EXPERT_NMAJOR_SNAKE):
                pid_n = gl.where((grp_id & 1) != 0, grid_n - 1 - pid_n, pid_n)
        pid_m = expt_m_start + block_id
        return pid_m, pid_n, expt_id, block_id, M_e, start_m
    else:
        pid_m, pid_n = pid_grid(tile_id, unpadded_m, grid_n, tuning_cfg.GROUP_M)
        expt_data = gl.load(rt.expt_block_pid_map + pid_m)
        expt_id = expt_data & 0x0000FFFF
        block_id = (expt_data.to(gl.uint32) >> 16).to(gl.int32)
        M_e = gl.load(rt.expt_hist + expt_id)
        start_m = gl.load(rt.expt_offs_raw + expt_id)
        return pid_m, pid_n, expt_id, block_id, M_e, start_m


@gluon.jit
def _moe_gemm_opta1_body(
    a,
    b,
    res,
    rt,
    bias_hbm_ptr,
    stride_bias_e,
    x_static_scale_hbm_ptr,
    grid_m,
    grid_n,
    func_cfg,
    tuning_cfg,
    layout,
    N: gl.constexpr,
    K: gl.constexpr,
    NUM_K,
    NUM_SMS: gl.constexpr,
):
    NUM_XCDS: gl.constexpr = tuning_cfg.NUM_XCDS
    CUS_PER_XCD: gl.constexpr = NUM_SMS // NUM_XCDS

    cta_id = gl.program_id(0)
    unpadded_m = gl.load(rt.expt_offs_sum)
    total_tiles = unpadded_m * grid_n
    _xcd, cu_in_xcd, xcd_start, xcd_end = _xcd_range(cta_id, total_tiles, NUM_XCDS)

    tile_id = xcd_start + cu_in_xcd
    first = True
    while tile_id < xcd_end:
        if not first:
            gl.barrier()
        pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
            tile_id, unpadded_m, grid_n, rt, tuning_cfg
        )
        _moe_gemm_tile(
            a,
            b,
            res,
            rt,
            bias_hbm_ptr,
            stride_bias_e,
            x_static_scale_hbm_ptr,
            pid_m,
            pid_n,
            expt_id,
            block_id,
            M_e,
            start_m,
            func_cfg,
            tuning_cfg,
            layout,
            N,
            K,
            NUM_K,
        )
        first = False
        tile_id += CUS_PER_XCD


def _make_opta1_kernel(name: str):
    entry_name = gl.constexpr(name)

    def _entry(
        a_ptr,
        a_scale_ptr,
        a_stride_m,
        a_scale_stride_m: gl.constexpr,
        b_ptr,
        b_scale_ptr,
        b_stride_e,
        b_stride_n,
        b_scale_stride_e,
        res_ptr,
        res_scale_ptr,
        res_stride_m,
        res_scale_stride_m,
        res_scale_stride_n,
        rt_expt_block_pid_map,
        rt_expt_hist,
        rt_expt_offs_raw,
        rt_expt_offs_sum,
        rt_gather_indx,
        rt_gammas,
        bias_ptr,
        stride_bias_e,
        x_static_scale_ptr,
        grid_m,
        grid_n,
        NUM_K,
        A_SCALE_STRIDE_K: gl.constexpr,
        B_STRIDE_K: gl.constexpr,
        B_SCALE_STRIDE_N: gl.constexpr,
        B_SCALE_STRIDE_K: gl.constexpr,
        RES_STRIDE_N: gl.constexpr,
        RT_N_EXPTS_ACT: gl.constexpr,
        CFG_FUNC: gl.constexpr,
        CFG_TUNING: gl.constexpr,
        CFG_N: gl.constexpr,
        CFG_K: gl.constexpr,
        NUM_SMS: gl.constexpr,
    ):
        gl.static_assert(entry_name != "")
        func_cfg = KernelFuncConfig(*constexpr_fields(CFG_FUNC))
        tuning_cfg = KernelTuningConfig(func_cfg, *constexpr_fields(CFG_TUNING))
        layout = KernelLayout(tuning_cfg)
        _moe_gemm_opta1_body(
            QuantTokenTensor(
                a_ptr, a_scale_ptr, a_stride_m, a_scale_stride_m, A_SCALE_STRIDE_K
            ),
            QuantExpertTensor(
                b_ptr,
                b_scale_ptr,
                b_stride_e,
                B_STRIDE_K,
                b_stride_n,
                b_scale_stride_e,
                B_SCALE_STRIDE_N,
                B_SCALE_STRIDE_K,
            ),
            ResultTensor(
                res_ptr,
                res_scale_ptr,
                res_stride_m,
                RES_STRIDE_N,
                res_scale_stride_m,
                res_scale_stride_n,
            ),
            RoutingMeta(
                rt_expt_block_pid_map,
                rt_expt_hist,
                rt_expt_offs_raw,
                rt_expt_offs_sum,
                rt_gather_indx,
                rt_gammas,
                RT_N_EXPTS_ACT,
            ),
            bias_ptr,
            stride_bias_e,
            x_static_scale_ptr,
            grid_m,
            grid_n,
            func_cfg,
            tuning_cfg,
            layout,
            CFG_N,
            CFG_K,
            NUM_K,
            NUM_SMS,
        )

    _entry.__name__ = name
    _entry.__qualname__ = name
    return gluon.jit(
        repr=make_kernel_repr(name, []),
        do_not_specialize=["grid_m", "grid_n", "NUM_K"],
    )(_entry)


_moe_gluon_gemm1_opta1 = _make_opta1_kernel("_moe_gluon_gemm1_opta1")
_moe_gluon_gemm2_opta1 = _make_opta1_kernel("_moe_gluon_gemm2_opta1")
