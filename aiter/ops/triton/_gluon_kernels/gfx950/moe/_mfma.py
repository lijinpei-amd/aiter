# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The matrix instruction: one MFMA dispatched on the operand pair.

:func:`_dot` issues one MFMA for one K fragment; :func:`_maybe_block_dot` accumulates
a stage's K fragment through it when enabled. Used by the pipelined loop in
:mod:`._pipeline`.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import require_constexpr
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    A_SCALE,
    B_PAYLOAD,
    B_SCALE,
    DotKind,
)

_A_PAYLOAD_INDEX: gl.constexpr = gl.constexpr(A_PAYLOAD.index())
_A_SCALE_INDEX: gl.constexpr = gl.constexpr(A_SCALE.index())
_B_PAYLOAD_INDEX: gl.constexpr = gl.constexpr(B_PAYLOAD.index())
_B_SCALE_INDEX: gl.constexpr = gl.constexpr(B_SCALE.index())

_DK_MFMA: gl.constexpr = gl.constexpr(int(DotKind.MFMA))
_DK_MFMA_SCALED: gl.constexpr = gl.constexpr(int(DotKind.MFMA_SCALED))


@gluon.jit
def _dot(
    a,
    a_scale,
    b,
    b_scale,
    acc,
    func_cfg,
    tuning_cfg,
    layout,
    K_PHASE: gl.constexpr = 0,
):
    """The one matrix instruction, dispatched on the operand pair."""
    kind: gl.constexpr = func_cfg.dot_kind()
    a_selectors: gl.constexpr = layout.scale_packed_sel[0]
    b_selectors: gl.constexpr = layout.scale_packed_sel[1]
    a_sel: gl.constexpr = a_selectors[K_PHASE % len(a_selectors)]
    b_sel: gl.constexpr = b_selectors[K_PHASE % len(b_selectors)]
    any_packed: gl.constexpr = a_sel is not None or b_sel is not None
    if require_constexpr(kind == _DK_MFMA_SCALED):
        if require_constexpr(
            func_cfg.has_scale(0) and layout.scale_reg_needs_convert(0)
        ):
            a_scale = gl.convert_layout(
                a_scale, layout.component_fragment_layout[_A_SCALE_INDEX]
            )
        if require_constexpr(
            func_cfg.has_scale(1) and layout.scale_reg_needs_convert(1)
        ):
            b_scale = gl.convert_layout(
                b_scale, layout.component_fragment_layout[_B_SCALE_INDEX]
            )
    if require_constexpr(kind == _DK_MFMA_SCALED and any_packed):
        if require_constexpr(not func_cfg.has_scale(0)):
            a_scale = gl.full(
                layout.component_fragment_shape[_A_SCALE_INDEX],
                127,
                gl.uint8,
                gl.amd.cdna4.get_mfma_scale_layout(
                    layout.component_fragment_layout[_A_PAYLOAD_INDEX],
                    layout.component_fragment_shape[_A_SCALE_INDEX],
                ),
            )
        if require_constexpr(not func_cfg.has_scale(1)):
            b_scale = gl.full(
                layout.component_fragment_shape[_B_SCALE_INDEX],
                127,
                gl.uint8,
                gl.amd.cdna4.get_mfma_scale_layout(
                    layout.component_fragment_layout[_B_PAYLOAD_INDEX],
                    layout.component_fragment_shape[_B_SCALE_INDEX],
                ),
            )
        # At least one scale fragment arrived as pre-packed dwords; the other, if any,
        # takes the ordinary path through the same instruction.
        out = gl.amd.cdna4.mfma_scaled_packed(
            a=a,
            a_scale=a_scale,
            a_scale_sel=a_sel,
            a_format=func_cfg.mx_format(0),
            b=b,
            b_scale=b_scale,
            b_scale_sel=b_sel,
            b_format=func_cfg.mx_format(1),
            acc=acc,
        )
    elif require_constexpr(kind == _DK_MFMA_SCALED):
        out = gl.amd.cdna4.mfma_scaled(
            a=a,
            a_scale=a_scale,
            a_format=func_cfg.mx_format(0),
            b=b,
            b_scale=b_scale,
            b_format=func_cfg.mx_format(1),
            acc=acc,
        )
    else:
        gl.static_assert(kind == _DK_MFMA)
        out = gl.amd.cdna4.mfma(a, b, acc)
    return out


_NO_SCALE: gl.constexpr = gl.constexpr(None)


@gluon.jit
def _maybe_block_dot(
    a_frags,
    b_frags,
    acc,
    func_cfg,
    tuning_cfg,
    layout,
    DO_MFMA: gl.constexpr,
    K_PHASE: gl.constexpr = 0,
):
    """Accumulate one whole-stage K fragment when this stage emits MFMA."""
    if require_constexpr(DO_MFMA):
        if require_constexpr(func_cfg.has_scale(0)):
            a_s = a_frags[1]
        else:
            a_s = _NO_SCALE
        if require_constexpr(func_cfg.has_scale(1)):
            b_s = b_frags[1]
        else:
            b_s = _NO_SCALE
        acc = _dot(
            a_frags[0],
            a_s,
            b_frags[0],
            b_s,
            acc,
            func_cfg,
            tuning_cfg,
            layout,
            K_PHASE,
        )
    return acc
