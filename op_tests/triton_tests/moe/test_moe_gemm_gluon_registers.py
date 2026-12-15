# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Register/LDS pipeline choices must preserve values through buffer wraparound."""

import os
import re
from types import SimpleNamespace

import pytest
import torch

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import maybe_unwrap
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import compute_kernel_layout
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import compute_schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    B_PAYLOAD,
    DtypeQuant,
    EpilogueMode,
)
from aiter.ops.triton.moe import moe_op_gemm_gluon as host
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf
from aiter.ops.triton.moe.moe_op_gemm_a4w4 import moe_gemm_torch
from aiter.ops.triton.moe.moe_op_gemm_gluon import moe_gemm_gluon
from aiter.ops.triton.moe.moe_routing.routing import routing
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.shuffle import shuffle_scale_moe
from op_tests.triton_tests.moe.test_moe_gemm_gluon_dtypes import _quantize
from op_tests.triton_tests.moe.test_moe_gemm_gluon_read_placement import _config


def _register_config(dtype):
    config = _config()
    config.update(A_SCALE_SORTED_PRESHUFFLED=True, B_SCALE_PRESHUFFLED=True)
    if dtype == "mxfp8":
        config.update(
            BLOCK_K=128,
            VGPR_PREFETCH_K=128,
            K_UNROLL=6,
        )
    elif dtype == "bf16":
        config.update(
            BLOCK_K=64,
            VGPR_PREFETCH_K=64,
            mfma_instr_shape=(32, 32, 16),
            warps_per_cta=(2, 4),
            tiles_per_warp=(1, 1),
            SCALE_FILL_MID=False,
            A_SCALE_SORTED_PRESHUFFLED=False,
            B_SCALE_PRESHUFFLED=False,
        )
    return config


def _build_register_case(dtype, m=513, n=512, k=None, experts=33, topk=8):
    # K7168 and E33 are supported by the native sorted-scale producer; M513 makes
    # the router choose BLOCK_M=128. Twenty-eight K256 stages exercise a remainder
    # at depth three and repeated ring wraps.
    k = k or (2048 if dtype == "bf16" else 7168)
    torch.manual_seed(72)
    route, gather, _ = routing(
        torch.randn((m, experts), device="cuda", dtype=torch.float16), topk
    )
    route.gate_scal = None
    x_exp = torch.randint(-3, 2, (m, k // 32), device="cuda")
    w_exp = torch.randint(-3, 2, (experts, n, k // 32), device="cuda")
    x = (
        torch.randn((m, k), device="cuda")
        * 0.1
        * x_exp.float().exp2().repeat_interleave(32, -1)
    ).bfloat16()
    w = (
        (
            torch.randn((experts, n, k), device="cuda")
            * 0.1
            * w_exp.float().exp2().repeat_interleave(32, -1)
        )
        .bfloat16()
        .transpose(1, 2)
    )
    x, xs, x_ref = _quantize(x, dtype, axis=-1)
    w, ws, w_ref = _quantize(w, dtype, axis=1)
    raw = moe_gemm_torch(x_ref.float(), w_ref.float(), None, route, gather)
    gate, up = raw.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    return SimpleNamespace(
        dtype=dtype,
        m=m,
        n=n,
        k=k,
        route=route,
        gather=gather,
        x=x,
        xs=xs,
        w=w,
        ws=ws,
        raw=raw,
        expected=expected,
        output=torch.empty((1, m * topk, n // 2), device="cuda", dtype=torch.float32),
    )


def _weight_scales(case, config):
    """The B scales and ``swizzle_mx_scale`` that match ``B_SCALE_PRESHUFFLED``."""
    if not config.get("B_SCALE_PRESHUFFLED", False):
        return case.ws, None
    if getattr(case, "ws_cdna4", None) is None:
        case.ws_cdna4 = shuffle_scale_moe(case.ws, arch="gfx950")
    return case.ws_cdna4, "CDNA4_SCALE"


def _launch_register_case(case, config, *, swiglu=True, split=True, y_scales=None):
    w_scales, swizzle = _weight_scales(case, config)
    return moe_gemm_gluon(
        case.output,
        case.x,
        case.w,
        case.xs,
        w_scales,
        None,
        None,
        case.route,
        case.gather,
        None,
        case.n,
        case.k,
        swiglu,
        1.0,
        None,
        False,
        config=config,
        gate_up_split=split,
        y_scales=y_scales,
        swizzle_mx_scale=swizzle,
    )


@pytest.fixture(scope="module", params=["mxfp4", "mxfp8", "bf16"])
def register_case(request):
    if get_arch() != "gfx950":
        pytest.skip("Gluon MoE kernels are gfx950 only.")
    with pytest.MonkeyPatch.context() as patch:
        for name in os.environ:
            if name.startswith("AITER_TRITON_MOE_GLUON_"):
                patch.delenv(name)
        patch.setenv("AITER_TRITON_MOE_GLUON_B_PRESHUFFLED", "1")
        case = _build_register_case(request.param)
        assert case.route.block_m == _register_config(case.dtype)["BLOCK_M"]
        _launch_register_case(case, _register_config(case.dtype))
        # The FP8 MFMA and the dequantised FP32 reference have different accumulation
        # rounding. The tuning variants below must still reproduce the LDS bytes.
        atol = 3e-4 if case.dtype == "mxfp8" else 3e-5
        torch.testing.assert_close(case.output[0], case.expected, rtol=3e-4, atol=atol)
        case.baseline = case.output.clone()
        yield case


def _assert_register_case(case, config):
    for repeat in range(8):
        case.output.fill_(float("nan"))
        _launch_register_case(case, config)
        assert torch.equal(
            case.output.view(torch.int32), case.baseline.view(torch.int32)
        ), (config, repeat)


@pytest.mark.parametrize("mask", range(8), ids=lambda mask: f"register_mask{mask}")
def test_independent_register_operands(register_case, mask):
    """Every register choice works alone and together, including absent BF16 scales."""
    config = _register_config(register_case.dtype)
    config.update(
        ALLOW_B_VIA_LDS=not (mask & 1),
        ALLOW_A_SCALE_VIA_LDS=not (mask & 2),
        ALLOW_B_SCALE_VIA_LDS=not (mask & 4),
    )
    _assert_register_case(register_case, config)


@pytest.mark.parametrize(
    "depths,mask",
    [
        ((2, 2, 2, 2), 7),
        ((2, 3, 2, 2), 0),
        ((2, 3, 2, 2), 1),
        ((3, 2, 4, 3), 6),
        ((4, 2, 2, 2), 7),
    ],
    ids=[
        "depth2",
        "mixed_lds",
        "mixed_b_register",
        "mixed_scale_registers",
        "all_depth2",
    ],
)
def test_independent_buffer_depths(register_case, depths, mask):
    config = _register_config(register_case.dtype)
    config.update(
        zip(
            (
                "A_NUM_BUFFER",
                "B_NUM_BUFFER",
                "A_SCALE_NUM_BUFFER",
                "B_SCALE_NUM_BUFFER",
            ),
            depths,
        )
    )
    config.update(
        ALLOW_B_VIA_LDS=not (mask & 1),
        ALLOW_A_SCALE_VIA_LDS=not (mask & 2),
        ALLOW_B_SCALE_VIA_LDS=not (mask & 4),
    )
    _assert_register_case(register_case, config)


@pytest.mark.parametrize("mask", [2, 4, 6], ids=["a_scale", "b_scale", "both_scales"])
def test_register_scales_without_payload_shuffle(register_case, mask, monkeypatch):
    """A/B register scales do not require a preshuffled or register B payload."""
    if register_case.dtype == "bf16":
        pytest.skip("BF16 has no scale tensors.")
    monkeypatch.setenv("AITER_TRITON_MOE_GLUON_B_PRESHUFFLED", "0")
    config = _register_config(register_case.dtype)
    config.update(
        A_SCALE_SORTED_PRESHUFFLED=False,
        B_SCALE_PRESHUFFLED=False,
        ALLOW_A_SCALE_VIA_LDS=not (mask & 2),
        ALLOW_B_SCALE_VIA_LDS=not (mask & 4),
    )
    _assert_register_case(register_case, config)


@pytest.mark.parametrize("read_mask", [0, 5, 10, 15])
def test_register_buffers_with_compiler_pipeline(register_case, read_mask):
    config = _register_config(register_case.dtype)
    config.update(
        WARP_PIPELINE=1,
        ALLOW_B_VIA_LDS=False,
        ALLOW_A_SCALE_VIA_LDS=False,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_NUM_BUFFER=2,
        B_NUM_BUFFER=3,
        A_SCALE_NUM_BUFFER=4,
        B_SCALE_NUM_BUFFER=2,
    )
    config.update(conf._ds_read_flags(read_mask))
    _assert_register_case(register_case, config)


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_compiler_pipeline_with_register_ring_unroll(register_case, depth):
    """Pointer updates must not pull the next unrolled wait into a stage region."""
    config = _register_config(register_case.dtype)
    config.update(
        WARP_PIPELINE=1,
        ALLOW_B_VIA_LDS=False,
        warps_per_cta=(1, 4),
        A_NUM_BUFFER=depth,
        B_NUM_BUFFER=depth,
        A_SCALE_NUM_BUFFER=depth,
        B_SCALE_NUM_BUFFER=depth,
    )
    _assert_register_case(register_case, config)


@pytest.mark.parametrize("scheme", [1, 2, 4], ids=["per_op", "per_pane", "warp_stage"])
@pytest.mark.parametrize("mask", [1, 6], ids=["b_register", "scale_registers"])
def test_mixed_buffers_wait_commit(register_case, scheme, mask):
    config = _register_config(register_case.dtype)
    config.update(
        WAIT_COMMIT_SCHEME=scheme,
        ALLOW_B_VIA_LDS=not (mask & 1),
        ALLOW_A_SCALE_VIA_LDS=not (mask & 2),
        ALLOW_B_SCALE_VIA_LDS=not (mask & 4),
        A_NUM_BUFFER=2,
        B_NUM_BUFFER=3,
        A_SCALE_NUM_BUFFER=4,
        B_SCALE_NUM_BUFFER=2,
    )
    _assert_register_case(register_case, config)


def test_register_b_uses_buffer_load_and_less_lds(register_case):
    config = _register_config(register_case.dtype)
    lds_kernel = _launch_register_case(register_case, config)
    config["ALLOW_B_VIA_LDS"] = False
    reg_kernel = _launch_register_case(register_case, config)
    assert reg_kernel.metadata.shared < lds_kernel.metadata.shared
    loads = [
        line
        for line in reg_kernel.asm["amdgcn"].splitlines()
        if re.search(r"\bbuffer_load_dwordx4\b", line)
    ]
    assert any(" lds" not in line for line in loads), "B must load into registers"
    assert any(" lds" in line for line in loads), "A must still load directly to LDS"


def test_small_a_payload_uses_register_ring(monkeypatch):
    """A tile too small for one full copy per CTA wave must stay in registers."""
    _clean_register_environment(monkeypatch)
    case = _build_register_case("bf16", m=257, n=512, k=512, experts=4, topk=2)
    config = _register_config("bf16")
    config.update(
        BLOCK_K=32,
        SLOT_M=16,
        SLOT_N=128,
        VGPR_PREFETCH_K=32,
        mfma_instr_shape=(16, 16, 16),
        warps_per_cta=(1, 4),
        tiles_per_warp=(1, 2),
        K_UNROLL=3,
    )
    layout = compute_kernel_layout(
        conf._probe_tuning_config(config, DtypeQuant.BF16, DtypeQuant.BF16)
    )
    assert not layout.component_via_lds.value[A_PAYLOAD.index()]
    assert layout.component_via_lds.value[B_PAYLOAD.index()]

    kernel = _launch_register_case(case, config)
    torch.testing.assert_close(case.output[0], case.expected, rtol=3e-4, atol=3e-5)
    loads = [
        line
        for line in kernel.asm["amdgcn"].splitlines()
        if re.search(r"\bbuffer_load_dwordx4\b", line)
    ]
    assert any(" lds" not in line for line in loads), "A must load into registers"
    assert any(" lds" in line for line in loads), "B must load directly to LDS"


def test_small_b_payload_uses_register_ring_without_preshuffle(monkeypatch):
    """Automatic register routing also supports an ordinary, unshuffled B tensor."""
    _clean_register_environment(monkeypatch)
    monkeypatch.setenv("AITER_TRITON_MOE_GLUON_B_PRESHUFFLED", "0")
    case = _build_register_case("bf16", m=257, n=512, k=512, experts=4, topk=2)
    config = _register_config("bf16")
    config.update(
        BLOCK_N=32,
        BLOCK_K=32,
        SLOT_M=64,
        SLOT_N=16,
        VGPR_PREFETCH_K=32,
        mfma_instr_shape=(16, 16, 16),
        warps_per_cta=(4, 1),
        tiles_per_warp=(1, 1),
        K_UNROLL=3,
        ALLOW_B_VIA_LDS=True,
        B_PRESHUFFLED=False,
    )
    layout = compute_kernel_layout(
        conf._probe_tuning_config(config, DtypeQuant.BF16, DtypeQuant.BF16)
    )
    assert layout.component_via_lds.value[A_PAYLOAD.index()]
    assert not layout.component_via_lds.value[B_PAYLOAD.index()]

    kernel = _launch_register_case(case, config)
    torch.testing.assert_close(case.output[0], case.expected, rtol=3e-4, atol=3e-5)
    loads = [
        line
        for line in kernel.asm["amdgcn"].splitlines()
        if re.search(r"\bbuffer_load_dwordx4\b", line)
    ]
    assert any(" lds" in line for line in loads), "A must load directly to LDS"
    assert any(" lds" not in line for line in loads), "B must load into registers"


def test_small_a_and_b_payloads_share_register_pipeline(monkeypatch):
    """Both payload register rings can advance together without any payload LDS."""
    _clean_register_environment(monkeypatch)
    monkeypatch.setenv("AITER_TRITON_MOE_GLUON_B_PRESHUFFLED", "0")
    case = _build_register_case("bf16", m=257, n=512, k=512, experts=4, topk=2)
    config = _register_config("bf16")
    config.update(
        BLOCK_N=64,
        BLOCK_K=32,
        SLOT_M=32,
        SLOT_N=32,
        VGPR_PREFETCH_K=32,
        mfma_instr_shape=(16, 16, 16),
        warps_per_cta=(2, 2),
        tiles_per_warp=(1, 1),
        K_UNROLL=3,
        ALLOW_B_VIA_LDS=True,
        B_PRESHUFFLED=False,
    )
    layout = compute_kernel_layout(
        conf._probe_tuning_config(config, DtypeQuant.BF16, DtypeQuant.BF16)
    )
    assert not layout.component_via_lds.value[A_PAYLOAD.index()]
    assert not layout.component_via_lds.value[B_PAYLOAD.index()]

    kernel = _launch_register_case(case, config)
    torch.testing.assert_close(case.output[0], case.expected, rtol=3e-4, atol=3e-5)
    loads = [
        line
        for line in kernel.asm["amdgcn"].splitlines()
        if re.search(r"\bbuffer_load_dwordx4\b", line)
    ]
    assert loads
    assert all(" lds" not in line for line in loads)


def test_unquantized_gate_up_split_allows_small_warp_extent(register_case):
    """FP32 output needs no warp-local 32-element output-scale reduction."""
    if register_case.dtype == "bf16":
        pytest.skip("The BF16 reference already has a 32-column MFMA extent.")
    config = _register_config(register_case.dtype)
    config.update(
        BLOCK_N=128,
        SLOT_N=64,
        tiles_per_warp=(2, 1),
        ALLOW_B_VIA_LDS=False,
        A_SCALE_SORTED_PRESHUFFLED=False,
        B_SCALE_PRESHUFFLED=False,
    )
    _assert_register_case(register_case, config)


def test_k128_register_scale_phase(register_case):
    """Packed scale halves remain paired across unequal register-ring wraps."""
    if register_case.dtype != "mxfp8":
        pytest.skip("Packed K128 scale pairing requires MXFP8 operands.")
    config = _register_config(register_case.dtype)
    config.update(
        BLOCK_K=128,
        VGPR_PREFETCH_K=128,
        ALLOW_B_VIA_LDS=False,
        ALLOW_A_SCALE_VIA_LDS=False,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_NUM_BUFFER=3,
        B_NUM_BUFFER=2,
        A_SCALE_NUM_BUFFER=4,
        B_SCALE_NUM_BUFFER=3,
    )
    _assert_register_case(register_case, config)


@pytest.mark.parametrize(
    "block_k,scale_k,preshuffled",
    [
        (256, 8, (False, False)),
        (256, 0, (True, False)),
        (512, 16, (True, False)),
        (256, 16, (True, True)),
        (256, 32, (True, True)),
        (512, 16, (True, True)),
        (512, 32, (True, True)),
    ],
    ids=[
        "raw-k256",
        "a-scale256",
        "a-scale512-k512",
        "both-scale512",
        "both-scale1024",
        "both-scale512-k512",
        "both-scale1024-k512",
    ],
)
def test_scale_and_payload_k_load_units_are_independent(
    register_case, block_k, scale_k, preshuffled
):
    if register_case.dtype == "bf16":
        pytest.skip("This case exercises microscaled operands.")
    config = _register_config(register_case.dtype)
    config.update(
        BLOCK_K=block_k,
        SCALE_SLOT_K=scale_k,
        SCALE_SLOT_M=128,
        SCALE_SLOT_N=256,
        VGPR_PREFETCH_K=block_k,
        NUM_LDS_BUFFER=2,
        K_UNROLL=2,
        ALLOW_B_VIA_LDS=False,
        A_SCALE_SORTED_PRESHUFFLED=preshuffled[0],
        B_SCALE_PRESHUFFLED=preshuffled[1],
    )
    _assert_register_case(register_case, config)


@pytest.mark.parametrize("mask", [1, 2, 4, 7], ids=["b", "a_scale", "b_scale", "all"])
def test_register_operands_cover_whole_block_k(register_case, mask):
    if register_case.dtype == "bf16":
        pytest.skip("This case covers microscaled K256 stages.")
    config = _register_config(register_case.dtype)
    config.update(
        BLOCK_N=128,
        SLOT_N=64,
        BLOCK_K=256,
        VGPR_PREFETCH_K=256,
        warps_per_cta=(2, 2),
        ALLOW_B_VIA_LDS=not (mask & 1),
        ALLOW_A_SCALE_VIA_LDS=not (mask & 2),
        ALLOW_B_SCALE_VIA_LDS=not (mask & 4),
        A_NUM_BUFFER=2,
        B_NUM_BUFFER=2,
        A_SCALE_NUM_BUFFER=2,
        B_SCALE_NUM_BUFFER=2,
    )
    _assert_register_case(register_case, config)


@pytest.mark.parametrize("swiglu", [False, True], ids=["gemm2", "interleaved_gemm1"])
def test_register_pipeline_without_fused_tail(register_case, swiglu):
    """The ordinary drain also serves GEMM2 and interleaved gate/up GEMM1."""
    case = SimpleNamespace(**vars(register_case))
    expected = case.raw
    if swiglu:
        expected = torch.nn.functional.silu(expected[:, ::2]) * expected[:, 1::2]
    case.output = torch.empty_like(expected).unsqueeze(0)
    config = _register_config(case.dtype)
    config.update(
        ALLOW_B_VIA_LDS=False,
        ALLOW_A_SCALE_VIA_LDS=False,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_NUM_BUFFER=2,
        B_NUM_BUFFER=3,
        A_SCALE_NUM_BUFFER=4,
        B_SCALE_NUM_BUFFER=2,
    )
    if not swiglu and case.dtype == "mxfp8":
        # GEMM2 does not sort the A scales. The B scales are read preshuffled.
        config.update(A_SCALE_SORTED_PRESHUFFLED=False)
    first = None
    for repeat in range(8):
        case.output.fill_(float("nan"))
        _launch_register_case(case, config, swiglu=swiglu, split=False)
        if first is None:
            atol = 3e-4 if case.dtype == "mxfp8" else 3e-5
            torch.testing.assert_close(case.output[0], expected, rtol=3e-4, atol=atol)
            first = case.output.clone()
        else:
            assert torch.equal(
                case.output.view(torch.int32), first.view(torch.int32)
            ), repeat


@pytest.mark.parametrize("split", [False, True], ids=["unfused", "fused"])
def test_register_pipeline_mxfp4_output(register_case, split):
    if register_case.dtype != "mxfp4":
        pytest.skip("This case covers the fused a4w4 output quantisation.")
    case = SimpleNamespace(**vars(register_case))
    rows = case.gather.numel()
    case.output = torch.empty((1, rows, case.n // 4), device="cuda", dtype=torch.uint8)
    scales = torch.empty((rows, case.n // 64), device="cuda", dtype=torch.uint8)
    config = _register_config(case.dtype)
    _launch_register_case(case, config, split=split, y_scales=scales)
    baseline, baseline_scales = case.output.clone(), scales.clone()
    config.update(
        ALLOW_B_VIA_LDS=False,
        ALLOW_A_SCALE_VIA_LDS=False,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_NUM_BUFFER=2,
        B_NUM_BUFFER=3,
        A_SCALE_NUM_BUFFER=4,
        B_SCALE_NUM_BUFFER=2,
    )
    for repeat in range(8):
        case.output.fill_(0xAA)
        scales.fill_(0xAA)
        _launch_register_case(case, config, split=split, y_scales=scales)
        assert torch.equal(case.output, baseline), repeat
        assert torch.equal(scales, baseline_scales), repeat


def _clean_register_environment(monkeypatch):
    if get_arch() != "gfx950":
        pytest.skip("Gluon MoE kernels are gfx950 only.")
    for name in os.environ:
        if name.startswith("AITER_TRITON_MOE_GLUON_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("AITER_TRITON_MOE_GLUON_B_PRESHUFFLED", "1")


@pytest.mark.parametrize("dtype", ["mxfp4", "mxfp8", "bf16"])
@pytest.mark.parametrize(
    "field",
    [
        "NUM_LDS_BUFFER",
        "A_NUM_BUFFER",
        "B_NUM_BUFFER",
        "A_SCALE_NUM_BUFFER",
        "B_SCALE_NUM_BUFFER",
    ],
)
def test_single_buffer_is_rejected_before_launch(dtype, field, monkeypatch):
    _clean_register_environment(monkeypatch)
    if dtype == "bf16" and "SCALE" in field:
        pytest.skip("Absent BF16 scales have no active buffer requirement.")
    config = _register_config(dtype)
    config.update(
        A_SCALE_SORTED_PRESHUFFLED=False,
        B_SCALE_PRESHUFFLED=False,
        ALLOW_B_VIA_LDS=False,
        ALLOW_A_SCALE_VIA_LDS=False,
        ALLOW_B_SCALE_VIA_LDS=False,
    )
    config[field] = 1
    case = _build_register_case(dtype, m=257, k=4096, experts=4, topk=2)
    with pytest.raises(AssertionError, match="NUM_BUFFER.*must be at least 2"):
        _launch_register_case(case, config)


def _pack_test_a_scales(raw, route, gather, k, config):
    """Independent packed-byte addresses permit K values absent from native codegen."""
    block_m = config["BLOCK_M"]
    assert route.block_m == block_m
    nblocks = route.n_blocks(gather.numel(), block_m)
    indices, _ = host._sorted_token_id_map(
        route.expt_data, gather, route.n_expts_act, block_m, nblocks, raw.shape[0]
    )
    rows = torch.arange(nblocks * block_m, device=raw.device)[:, None]
    groups = torch.arange(k // 32, device=raw.device)[None, :]
    offsets = (
        rows // 32 * k
        + groups // 8 * 256
        + groups % 4 * 64
        + rows % 16 * 4
        + groups % 8 // 4 * 2
        + rows % 32 // 16
    )
    packed = torch.empty(
        nblocks * block_m * k // 32, device=raw.device, dtype=raw.dtype
    )
    packed[offsets] = raw[indices.long().clamp(max=raw.shape[0] - 1)]
    return packed


@pytest.mark.parametrize("dtype", ["mxfp4", "mxfp8", "bf16"])
@pytest.mark.parametrize(
    "schedule",
    [
        "shared_depth2",
        "mixed_lds",
        "mixed_registers",
        "packed_registers",
    ],
)
def test_minimum_k_and_every_reachable_unroll_remainder(dtype, schedule, monkeypatch):
    """Wrap every ring through the peeled loop, remainder, and final MFMA."""
    _clean_register_environment(monkeypatch)
    packed = schedule == "packed_registers"
    if packed and dtype != "mxfp8":
        pytest.skip("Paired K128 scale words apply to MXFP8.")
    config = _register_config(dtype)
    config.update(
        NUM_LDS_BUFFER=2,
        K_UNROLL=3,
        warps_per_cta=(1, 4),
        A_SCALE_SORTED_PRESHUFFLED=packed,
        B_SCALE_PRESHUFFLED=packed,
    )
    if schedule != "shared_depth2":
        config.update(
            A_NUM_BUFFER=2,
            B_NUM_BUFFER=3,
            A_SCALE_NUM_BUFFER=4,
            B_SCALE_NUM_BUFFER=2,
        )
    if "registers" in schedule:
        config.update(
            ALLOW_B_VIA_LDS=False,
            ALLOW_A_SCALE_VIA_LDS=False,
            ALLOW_B_SCALE_VIA_LDS=False,
        )
    if schedule == "mixed_lds":
        config["WAIT_COMMIT_SCHEME"] = 1
    if packed:
        monkeypatch.setattr(host, "_sorted_shuffle_a_scales", _pack_test_a_scales)
    dtype_quant = getattr(
        DtypeQuant, {"mxfp4": "MXFP4", "mxfp8": "MXFP8", "bf16": "BF16"}[dtype]
    )
    tc = conf._probe_tuning_config(config, dtype_quant, dtype_quant)
    sizing = compute_schedule(tc, compute_kernel_layout(tc), conf._cval(tc.BLOCK_K))
    minimum = (
        maybe_unwrap(sizing.depth)
        + maybe_unwrap(sizing.peeled)
        + maybe_unwrap(sizing.unroll)
    )
    unroll = maybe_unwrap(sizing.unroll)
    stride = 2 if packed else 1
    first = (minimum + stride - 1) // stride * stride
    # Packed K128 operands require complete K256 scale words. These are exactly
    # the remainders reachable under that divisibility requirement.
    num_tiles = range(first, first + unroll, stride)
    for num_k in num_tiles:
        case = _build_register_case(
            dtype, m=257, n=512, k=num_k * config["BLOCK_K"], experts=4, topk=2
        )
        assert case.route.block_m == config["BLOCK_M"]
        kernel = _launch_register_case(case, config)
        torch.testing.assert_close(
            case.output[0],
            case.expected,
            rtol=3e-4,
            atol=3e-4 if dtype == "mxfp8" else 3e-5,
        )
        case.baseline = case.output.clone()
        _assert_register_case(case, config)
        # NUM_K is a real scalar operand of the compiled entry point. Its SSA
        # value must survive into the IR controlling the unrolled loop.
        runtime_argument = host._moe_gluon_gemm1.arg_names.index("NUM_K")
        assert runtime_argument not in host._moe_gluon_gemm1.constexprs
        assert re.search(r"scf\.(for|while)\b", kernel.asm["ttgir"])
        assert "%NUM_K: i32" in kernel.asm["ttgir"]
        assert re.search(r"arith\.(subi|addi) %NUM_K,", kernel.asm["ttgir"])
    below = first - stride
    case = _build_register_case(
        dtype, m=257, n=512, k=below * config["BLOCK_K"], experts=4, topk=2
    )
    assert case.route.block_m == config["BLOCK_M"]
    with pytest.raises(
        AssertionError, match="NUM_K.*PIPELINE_DEPTH.*PEELED.*UNROLL"
    ):
        _launch_register_case(case, config)


@pytest.mark.parametrize("split", [False, True], ids=["unfused", "fused"])
@pytest.mark.parametrize("epilogue", list(EpilogueMode), ids=lambda mode: mode.name)
def test_unequal_buffers_overlap_epilogue_inputs(register_case, split, epilogue):
    """Bias/gamma copies in the drain cannot shorten operand waits."""
    case = register_case
    config = _register_config(case.dtype)
    config.update(
        ALLOW_B_VIA_LDS=False,
        ALLOW_A_SCALE_VIA_LDS=False,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_NUM_BUFFER=2,
        B_NUM_BUFFER=3,
        A_SCALE_NUM_BUFFER=4,
        B_SCALE_NUM_BUFFER=2,
    )
    torch.manual_seed(95)
    w_scales, swizzle = _weight_scales(case, config)
    experts = case.route.expt_hist.numel()
    bias = torch.randn((experts, case.n), device="cuda") * 0.3
    gammas = torch.rand(case.gather.numel(), device="cuda") + 0.25
    values = case.raw
    if epilogue != EpilogueMode.NOP:
        values = values + torch.repeat_interleave(
            bias, case.route.expt_hist.long(), dim=0
        )
    gate, linear = values.chunk(2, -1) if split else (values[:, ::2], values[:, 1::2])
    if epilogue == EpilogueMode.DEFAULT:
        gate = torch.nn.functional.silu(gate)
    expected = gate * linear
    if epilogue != EpilogueMode.NOP:
        expected = expected * gammas[:, None]
    first = None
    for repeat in range(8):
        case.output.fill_(float("nan"))
        moe_gemm_gluon(
            case.output,
            case.x,
            case.w,
            case.xs,
            w_scales,
            bias,
            gammas,
            case.route,
            case.gather,
            None,
            case.n,
            case.k,
            True,
            1.0,
            None,
            False,
            config=config,
            gate_up_split=split,
            epilogue=epilogue,
            swizzle_mx_scale=swizzle,
        )
        if first is None:
            torch.testing.assert_close(
                case.output[0],
                expected,
                rtol=3e-4,
                atol=3e-4 if case.dtype == "mxfp8" else 3e-5,
            )
            first = case.output.clone()
        else:
            assert torch.equal(
                case.output.view(torch.int32), first.view(torch.int32)
            ), repeat


def test_unpacked_register_b_scale_gemm1_block_m32(monkeypatch):
    """Unpacked preshuffled B scales in registers match LDS when [16, 0] is a warp basis."""
    _clean_register_environment(monkeypatch)
    case = _build_register_case("mxfp4", m=48, n=512, k=3072, experts=16, topk=8)
    assert case.route.block_m == 32
    config = _register_config("mxfp4")
    config.update(
        BLOCK_M=32,
        BLOCK_N=128,
        BLOCK_K=256,
        VGPR_PREFETCH_K=256,
        SLOT_M=32,
        SLOT_N=64,
        NUM_LDS_BUFFER=2,
        K_UNROLL=3,
        warps_per_cta=(1, 4),
        tiles_per_warp=(2, 1),
        WAVES_PER_EU=2,
        ALLOW_B_VIA_LDS=False,
        B_PRESHUFFLED=True,
        A_SCALE_SORTED_PRESHUFFLED=False,
        B_SCALE_PRESHUFFLED=True,
    )
    reg_cfg = dict(config, ALLOW_B_SCALE_VIA_LDS=False)
    layout = compute_kernel_layout(
        conf._probe_tuning_config(reg_cfg, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    )
    assert not layout.scale_is_packed(1)
    assert layout.scale_reg_load_contiguity(1) == 1

    _launch_register_case(case, dict(config, ALLOW_B_SCALE_VIA_LDS=True))
    torch.testing.assert_close(case.output[0], case.expected, rtol=3e-4, atol=3e-5)
    case.baseline = case.output.clone()
    _assert_register_case(case, reg_cfg)
