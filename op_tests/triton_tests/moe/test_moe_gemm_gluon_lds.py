# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Direct register loads must preserve a whole K tile without using LDS."""

import re

import pytest
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import maybe_unwrap
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import compute_kernel_layout
from aiter.ops.triton._gluon_kernels.gfx950.moe._lds import LDSManager
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import DtypeQuant
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.test_moe_gemm_gluon_registers import _register_config


@gluon.jit
def _register_load_copy(
    src, dst, tc: gl.constexpr, operand: gl.constexpr, SCALE: gl.constexpr
):
    # Unused staging allocations must disappear from the compiled kernel.
    layout = compute_kernel_layout(tc)
    lds = LDSManager.alloc(tc.func_cfg, tc, layout)
    shape: gl.constexpr = (
        layout.scale_slot_shape_storage[operand]
        if SCALE
        else layout.payload_storage_shape_slot[operand]
    )
    frag_layout: gl.constexpr = (
        layout.scale_fragment_layout_slot[operand]
        if SCALE
        else layout.payload_fragment_layout[operand]
    )
    rows = gl.arange(0, shape[0], layout=gl.SliceLayout(1, frag_layout))
    cols = gl.arange(0, shape[1], layout=gl.SliceLayout(0, frag_layout))
    offsets = rows[:, None] * shape[1] + cols[None, :]
    if SCALE:
        fragments = lds.buffer_load_scale(operand, False, None, 0, src, offsets, 16)
    else:
        fragments = lds.buffer_load_payload(operand, False, None, 0, src, offsets, 16)
    gl.store(dst + offsets, fragments[0])


@pytest.mark.parametrize("operand", [0, 1], ids=["a", "b"])
@pytest.mark.parametrize("scale", [False, True], ids=["payload", "scale"])
@pytest.mark.parametrize("block_k", [128, 256])
def test_register_load_does_not_stage_through_lds(operand, scale, block_k):
    if get_arch() != "gfx950":
        pytest.skip("Gluon MoE kernels are gfx950 only.")
    config = dict(
        _register_config("mxfp4"),
        BLOCK_K=block_k,
        VGPR_PREFETCH_K=block_k,
        ALLOW_B_VIA_LDS=False,
        B_PRESHUFFLED=True,
        ALLOW_A_SCALE_VIA_LDS=False,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_SCALE_SORTED_SHUFFLED=False,
        B_SCALE_SHUFFLED=False,
    )
    tc = conf._probe_tuning_config(config, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    layout = compute_kernel_layout(tc)
    shape = (
        layout.scale_slot_shape_storage.value[operand]
        if scale
        else layout.payload_storage_shape_slot.value[operand]
    )
    elements = shape[0] * shape[1]
    src = (torch.arange(elements + 16, device="cuda") % 251).to(torch.uint8)
    dst = torch.empty(elements, dtype=torch.uint8, device="cuda")
    compiled = _register_load_copy[(1,)](
        src, dst, tc, operand, scale, num_warps=maybe_unwrap(layout.num_warps)
    )
    torch.testing.assert_close(dst, src[16:], rtol=0, atol=0)
    assert compiled.metadata.shared == 0
    assert "amdg.buffer_load" in compiled.asm["ttgir"]
    assert re.search(r"\bbuffer_load_", compiled.asm["amdgcn"])
    assert not re.search(r"\bds_(?:read|write)\w*", compiled.asm["amdgcn"])
