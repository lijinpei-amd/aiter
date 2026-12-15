# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""ISA assertions for the gfx950 Gluon MoE GEMM.

The three LDS goals -- 128-bit direct-to-LDS on the global->LDS copies, no
``convert_layout`` between LDS and the MFMA operands, maximum LDS load width -- are all
claims about *generated code*, and **no correctness test can detect them failing**. A
silent fall back from ``buffer_load_dwordx4 ... lds`` to a 32-bit copy, or an inserted
``convert_layout`` in the K loop, passes every one of the 16 model cases while losing
most of the performance. So they get asserted on the AMDGCN and the TTGIR directly,
mirroring the upstream pattern in ``python/test/gluon/test_core.py``.
"""

import re

import pytest
import torch

from aiter.ops.triton.moe.moe_op_gemm_gluon import moe_gemm_gluon
from aiter.ops.triton.moe.moe_routing.routing import routing
from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.shuffle import shuffle_scale_moe
from op_tests.triton_tests.moe.moe_test_utils import (
    clean_gluon_tuning_environment,
    clear_gluon_config_caches,
)

_TORCH_DTYPE = {"mxfp4": torch.uint8, "mxfp8": torch.float8_e4m3fn}

_CASES = [
    # (m, n, k, n_expts_tot, n_expts_act, swiglu, x dtype, w dtype)
    # one per BLOCK_M regime, then one per operand-dtype pair -- the copy width, the
    # LDS layout and the k_width are all per dtype, so a4w4 passing says nothing about
    # the others.
    pytest.param(16, 4096, 4096, 256, 8, False, "mxfp4", "mxfp4", id="bm16-decode"),
    pytest.param(1024, 4096, 4096, 128, 4, False, "mxfp4", "mxfp4", id="bm32"),
    pytest.param(4096, 6144, 4096, 128, 4, True, "mxfp4", "mxfp4", id="bm128-swiglu"),
    pytest.param(1024, 4096, 4096, 128, 4, False, "mxfp8", "mxfp8", id="mxfp8xmxfp8"),
    pytest.param(1024, 4096, 4096, 128, 4, False, "mxfp8", "mxfp4", id="mxfp8xmxfp4"),
]


def _build(m, n, k, n_expts_tot, n_expts_act, x_tag, w_tag, device="cuda"):
    torch.manual_seed(0)
    logits = torch.randn((m, n_expts_tot), dtype=torch.float16, device=device)
    rdata, gindx, _ = routing(logits, n_expts_act)
    rdata.gate_scal = None
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    w = torch.randn((n_expts_tot, n, k), device=device, dtype=torch.bfloat16).transpose(
        1, 2
    )
    bias = torch.randn((n_expts_tot, n), device=device, dtype=torch.float32)
    gammas = torch.rand((gindx.shape[0],), device=device, dtype=torch.float32)
    w, w_scale = downcast_to_mxfp(w, _TORCH_DTYPE[w_tag], axis=1)
    x, x_scale = downcast_to_mxfp(x, _TORCH_DTYPE[x_tag], axis=-1)
    return rdata, gindx, x, x_scale, w, w_scale, bias, gammas


def _isa_blocks_with(asm: str, mnemonic: str):
    """Split AMDGCN into label-delimited basic blocks and return those containing
    ``mnemonic``. The K loop is exactly the block(s) that hold the MFMAs."""
    blocks, cur = [], []
    for line in asm.splitlines():
        if re.match(r"^\S+:\s*(;.*)?$", line) and not line.startswith("\t"):
            blocks.append("\n".join(cur))
            cur = []
        cur.append(line)
    blocks.append("\n".join(cur))
    return [b for b in blocks if mnemonic in b]


def _compile(
    m,
    n,
    k,
    n_expts_tot,
    n_expts_act,
    swiglu,
    x_tag,
    w_tag,
    device,
    *,
    out_tag=None,
    epilogue_inputs=True,
    cdna4_scales=False,
    **launch,
):
    """Launch the Gluon MoE GEMM once and return (compiled kernel, routing data).

    ``out_tag`` ("mxfp4" or "mxfp8") fuses that output quant. ``epilogue_inputs`` passes
    a bias and gammas. ``cdna4_scales`` passes the preshuffled weight-scale tile.
    ``launch`` goes to ``moe_gemm_gluon``.
    """
    if get_arch() != "gfx950":
        pytest.skip("Gluon MoE kernels are gfx950 only.")
    rdata, gindx, x, x_scale, w, w_scale, bias, gammas = _build(
        m, n, k, n_expts_tot, n_expts_act, x_tag, w_tag, device
    )
    if not epilogue_inputs:
        bias = gammas = None
    if cdna4_scales:
        w_scale, launch["swizzle_mx_scale"] = shuffle_scale_moe(
            w_scale, arch=get_arch(), return_layout=True
        )
    rows, out_n = gindx.shape[0], n // 2 if swiglu else n
    y_scales = None
    if out_tag is None:
        y = torch.empty((1, rows, out_n), dtype=torch.bfloat16, device=device)
    else:
        mxfp4 = out_tag == "mxfp4"
        y = torch.empty(
            (1, rows, out_n // 2 if mxfp4 else out_n),
            dtype=torch.uint8 if mxfp4 else torch.float8_e4m3fn,
            device=device,
        )
        y_scales = torch.empty((rows, out_n // 32), dtype=torch.uint8, device=device)
    pgm = moe_gemm_gluon(
        y,
        x,
        w,
        x_scale,
        w_scale,
        bias,
        gammas,
        rdata,
        gindx,
        None,
        n,
        k,
        swiglu,
        1.0,
        None,
        False,
        y_scales=y_scales,
        **launch,
    )
    assert pgm is not None, "the wrapper must return the compiled kernel handle"
    return pgm, rdata


@pytest.mark.parametrize(
    "m, n, k, n_expts_tot, n_expts_act, swiglu, x_tag, w_tag", _CASES
)
def test_gluon_moe_isa(
    m, n, k, n_expts_tot, n_expts_act, swiglu, x_tag, w_tag, device="cuda"
):
    pgm, _ = _compile(m, n, k, n_expts_tot, n_expts_act, swiglu, x_tag, w_tag, device)
    amdgcn = pgm.asm["amdgcn"]
    ttgir = pgm.asm["ttgir"]

    # 1. the global->LDS copies must be 128-bit direct-to-LDS, not a 32-bit fallback
    #    and not a register round trip.
    assert re.search(r"buffer_load_dwordx4[^\n]*lds", amdgcn), (
        "no `buffer_load_dwordx4 ... lds` in the ISA: the direct-to-LDS copy fell back "
        "to a narrower width or to a register round trip"
    )

    # 2. the MFMA operands must come straight out of LDS in the dot-operand layout.
    #    Anything else shows up as a cross-lane shuffle in the loop body.
    mfma_blocks = _isa_blocks_with(amdgcn, "v_mfma")
    assert mfma_blocks, "no MFMA found in the ISA"
    for b in mfma_blocks:
        for bad in ("ds_bpermute", "v_permlane"):
            assert bad not in b, (
                f"{bad} inside a block containing v_mfma -- a convert_layout was "
                f"inserted between LDS and the dot operand"
            )

    # 3. no convert_layout inside the K loop at the TTGIR level either. The epilogue is
    #    allowed to convert (the store layout differs from the MFMA layout by design),
    #    so scope the check to the scf.for regions.
    depth, in_loop = 0, []
    for line in ttgir.splitlines():
        if "scf.for" in line:
            depth += 1
        if depth:
            in_loop.append(line)
        if depth and re.match(r"^\s*\}", line):
            depth -= 1
    loop_text = "\n".join(in_loop)
    assert (
        "ttg.convert_layout" not in loop_text
    ), "ttg.convert_layout inside the K loop:\n" + "\n".join(
        li for li in in_loop if "convert_layout" in li
    )


def test_gemm2_multi_block_cache_hints(device="cuda"):
    """GEMM2 whose experts average several M blocks: the intermediate rows are stored
    non-temporally (``nt``) and the register-B weight loads stay cacheable, so the
    other M blocks of an expert can reuse its weights."""
    # 4096 tokens x top-4 over 32 experts: 512 rows, four block_m 128 blocks each.
    pgm, rdata = _compile(4096, 4096, 2048, 32, 4, False, "mxfp8", "mxfp4", device)
    assert rdata.block_m == 128
    amdgcn = pgm.asm["amdgcn"]
    stores = re.findall(r"^\s*buffer_store_dword\S*[^\n]*", amdgcn, re.MULTILINE)
    assert stores and all(" nt" in s for s in stores), "\n".join(stores[:4])
    register_loads = [
        line
        for line in re.findall(r"^\s*buffer_load_dwordx4[^\n]*", amdgcn, re.MULTILINE)
        if " lds" not in line
    ]
    assert register_loads and not any(" nt" in line for line in register_loads)


def test_gemm1_many_blocks_cache_hints(device="cuda"):
    """GEMM1 whose experts average more than four M blocks: B and B-scale loads stay
    cacheable (no ``sc0``/``nt``) and the result is stored non-temporally (``nt``)."""
    # 1024 tokens x top-8 over 8 experts: 1024 rows, eight block_m 128 blocks each (> 4).
    pgm, rdata = _compile(1024, 4096, 4096, 8, 8, True, "mxfp4", "mxfp4", device)
    assert rdata.block_m == 128
    amdgcn = pgm.asm["amdgcn"]
    stores = re.findall(r"^\s*buffer_store_dword\S*[^\n]*", amdgcn, re.MULTILINE)
    assert stores and all(" nt" in s for s in stores), "\n".join(stores[:4])
    loads = re.findall(r"^\s*buffer_load_\S+[^\n]*", amdgcn, re.MULTILINE)
    assert loads and not any(
        " sc0" in line or " nt" in line for line in loads
    ), "\n".join(line for line in loads if " sc0" in line or " nt" in line)[:400]


@pytest.fixture
def clean_env(monkeypatch):
    yield from clean_gluon_tuning_environment(monkeypatch)


@pytest.mark.parametrize("modifier", ["result", "result_scale"])
@pytest.mark.parametrize("x_tag", ["mxfp4", "mxfp8"])
def test_fused_output_quant_stores_take_the_result_cache_modifiers(
    x_tag, modifier, clean_env, device="cuda"
):
    """A fused MX output stores its payload with ``result_cache_modifier`` and its
    E8M0 scales (byte stores) with ``result_scale_cache_modifier``. A ``.cs`` store is
    ``nt``; only the store that the modifier names may be ``nt``."""
    # Set both: a family entry may stream the result, and the environment wins over it.
    for knob in ("result", "result_scale"):
        name = f"AITER_TRITON_MOE_GLUON_{knob.upper()}_CACHE_MODIFIER"
        clean_env.setenv(name, ".cs" if knob == modifier else "")
    clear_gluon_config_caches()
    pgm, _ = _compile(
        1024, 4096, 4096, 128, 4, True, x_tag, "mxfp4", device, out_tag=x_tag
    )
    stores = re.findall(r"^\s*buffer_store_\S+[^\n]*", pgm.asm["amdgcn"], re.MULTILINE)
    scales = [s.strip() for s in stores if "buffer_store_byte" in s]
    payload = [s.strip() for s in stores if "buffer_store_byte" not in s]
    streamed, cached = (payload, scales) if modifier == "result" else (scales, payload)
    assert scales and payload
    assert all(" nt" in s for s in streamed), streamed[:8]
    assert not any(" nt" in s for s in cached), cached[:8]


def test_gemm1_mxfp8_mxfp4_block_m128_tile_does_not_spill(clean_env, device="cuda"):
    """The a8w4 GEMM1 tile at block_m 128 holds B in registers at one CTA per CU.
    A VGPR spill puts scratch reloads and full ``vmcnt(0)`` drains into its K loop.
    The launch is the one of the cold benchmark: gate/up split weights, preshuffled
    weight scales and no bias."""
    pgm, rdata = _compile(
        4096,
        4096,
        7168,
        33,
        8,
        True,
        "mxfp8",
        "mxfp4",
        device,
        epilogue_inputs=False,
        cdna4_scales=True,
        gate_up_split=True,
    )
    assert rdata.block_m == 128
    amdgcn = pgm.asm["amdgcn"]
    vgpr_spills = int(re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn).group(1))
    scratch = int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn).group(1))
    assert (vgpr_spills, scratch) == (0, 0), (vgpr_spills, scratch)
