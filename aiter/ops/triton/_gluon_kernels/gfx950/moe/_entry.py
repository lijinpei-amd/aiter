# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernel entry points and launch metadata for the gfx950 Gluon MoE GEMMs."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    constexpr_fields,
    require_constexpr,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import unwrap_attr as _cv
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from aiter.ops.triton._gluon_kernels.gfx950.moe._config import (
    KernelFuncConfig,
    KernelTuningConfig,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import KernelLayout
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    QuantExpertTensor,
    QuantTokenTensor,
    ResultTensor,
    RoutingMeta,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe.moe_gemm import _moe_gemm_body

__all__ = [
    "_moe_gluon_gemm1",
    "_moe_gluon_gemm2",
    "moe_gemm_launch_metadata",
]


def moe_gemm_launch_metadata(grid, kernel, args):
    # Reads the flat parameter names of _moe_gluon_gemm1 / _moe_gluon_gemm2 -- the
    # aggregates only exist once the kernel has reassembled them, which is after this
    # runs. Drives profiler display only, not codegen.
    # Uses host tensor metadata only so profiling never syncs the device; weight bytes
    # cover the full weight tensor because active experts are known only on the device.
    N = _cv(args["CFG_N"])
    K = _cv(args["CFG_K"])
    x = args["a_ptr"]
    w = args["b_ptr"]
    y = args["res_ptr"]
    n_tokens = y.shape[1]
    return {
        "name": f"{kernel.name} [M={n_tokens}, N={N}, K={K}]",
        "flops32": 2.0 * n_tokens * N * K,
        "bytes": int(
            n_tokens * x.shape[-1] * x.element_size()
            + n_tokens * y.shape[-1] * y.element_size()
            + w.numel() * w.element_size()
        ),
    }


def _make_moe_gluon_kernel(name: str, doc: str):
    """Build one MoE GEMM JIT entry point with its own cache key and symbol name."""
    # This dependency gives each entry its own compilation cache key.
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
        CFG_TUNING_HALF: gl.constexpr = None,
    ):
        # Keep entry_name as a constexpr dependency so both entries get distinct disk cache keys.
        gl.static_assert(entry_name != "")
        func_cfg = KernelFuncConfig(*constexpr_fields(CFG_FUNC))
        tuning_cfg = KernelTuningConfig(func_cfg, *constexpr_fields(CFG_TUNING))
        layout = KernelLayout(tuning_cfg)
        if require_constexpr(CFG_TUNING_HALF is not None):
            half_cfg = KernelTuningConfig(func_cfg, *constexpr_fields(CFG_TUNING_HALF))
            half_layout = KernelLayout(half_cfg)
        else:
            half_cfg: gl.constexpr = None
            half_layout: gl.constexpr = None
        _moe_gemm_body(
            QuantTokenTensor(
                a_ptr,
                a_scale_ptr,
                a_stride_m,
                a_scale_stride_m,
                A_SCALE_STRIDE_K,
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
            half_cfg,
            half_layout,
        )

    _entry.__name__ = name
    _entry.__qualname__ = name
    _entry.__doc__ = doc
    return gluon.jit(
        repr=make_kernel_repr(name, []),
        launch_metadata=moe_gemm_launch_metadata,
        do_not_specialize=["grid_m", "grid_n", "NUM_K"],
    )(_entry)


_moe_gluon_gemm1 = _make_moe_gluon_kernel(
    "_moe_gluon_gemm1",
    (
        "gemm1: gather + X @ W1 + bias + swiglu, optionally fused MXFP4 output quant.\n"
        "\n"
        "``CFG_TUNING_HALF`` is the half-height tile's ``TuningSpec``, or None.\n"
    ),
)

_moe_gluon_gemm2 = _make_moe_gluon_kernel(
    "_moe_gluon_gemm2",
    (
        "gemm2: X @ W2 + bias, multiplied by the router combine weight (gammas).\n"
        "\n"
        "``CFG_TUNING_HALF`` is the half-height tile's ``TuningSpec``, or None.\n"
    ),
)
