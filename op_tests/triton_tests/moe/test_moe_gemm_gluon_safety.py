# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Regression tests for gfx950 Gluon MoE safety, validation, schedule, and quant fixes."""

import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe import moe_gemm as kernel
from aiter.ops.triton._gluon_kernels.gfx950.moe._config import (
    KernelFuncConfig,
    KernelTuningConfig,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._entry import (
    _moe_gluon_gemm1,
    _moe_gluon_gemm2,
    moe_gemm_launch_metadata,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import check
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import compute_kernel_layout
from aiter.ops.triton._gluon_kernels.gfx950.moe._quant import (
    mxfp4_quant_gluon,
    mxfp8_quant_gluon,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import (
    _MAX_POST_JOIN_WAIT,
    compute_schedule,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    LDS_CAP_BYTES,
    LDS_USABLE_BYTES,
    ActivationSpec,
    DtypeQuant,
    FuncSpec,
    TileSched,
    TuningSpec,
    WaitCommitScheme,
    WarpPipeline,
    WeightGuHbmLayout,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._validate import (
    validate,
    validate_kernel_config,
    validate_resources,
)
from aiter.ops.triton.moe import moe_op_gemm_gluon as host
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf
from aiter.ops.triton.moe.moe_routing.routing import routing
from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.shuffle import shuffle_scale_moe


def _base_func(
    dq_a=DtypeQuant.MXFP8,
    dq_b=DtypeQuant.MXFP4,
    *,
    output_quant=None,
    has_bias=False,
    has_gammas=False,
    has_gather=True,
    activation=ActivationSpec(1.0, None, False),
    gu_layout=WeightGuHbmLayout.SPLIT,
):
    return FuncSpec(
        int(dq_a),
        int(dq_b),
        gl.float32,
        activation,
        None if output_quant is None else int(output_quant),
        has_bias,
        has_gammas,
        has_gather,
        False,
        int(gu_layout),
    )


def _make_tc(cfg, func_spec=None):
    if func_spec is None:
        func_spec = _base_func()
    fc = KernelFuncConfig(*func_spec)
    ts = TuningSpec(*(conf._hashable(v) for v in conf._tuning_args(cfg)))
    return KernelTuningConfig(fc, *ts)


def _base_cfg(
    block_m=64, N=1024, K=2048, dq_a=DtypeQuant.MXFP8, dq_b=DtypeQuant.MXFP4
):
    return dict(conf._default_launch_config(block_m, N, K, dq_a, dq_b, False, True))


# ---------------------------------------------------------------------------
# CPU / Host Tests
# ---------------------------------------------------------------------------


def test_can_overflow_int32_counts_bytes_not_elements():
    """2 GiB buffer guard must check byte offsets, not element counts."""
    # 1.2e9 BF16 elements = 2.4 GiB > 2 GiB - 1 (must overflow).
    bf16_over = torch.empty((1,), dtype=torch.bfloat16, device="meta").as_strided(
        (1_200_000, 1001), (1001, 1)
    )
    assert host._can_overflow_int32(bf16_over)

    # 1.0e9 BF16 elements = 2.0 GiB <= 2 GiB - 1 (must fit).
    bf16_fit = torch.empty((1,), dtype=torch.bfloat16, device="meta").as_strided(
        (1_000_000, 1000), (1000, 1)
    )
    assert not host._can_overflow_int32(bf16_fit)

    # 6.0e8 FP32 elements = 2.4 GiB > 2 GiB - 1 (must overflow).
    fp32_over = torch.empty((1,), dtype=torch.float32, device="meta").as_strided(
        (600_000, 1001), (1001, 1)
    )
    assert host._can_overflow_int32(fp32_over)

    # Expert dim dropped: 10 experts x 500M BF16 elements (1 GiB each) fits per expert.
    per_expt_fit = torch.empty((1,), dtype=torch.bfloat16, device="meta").as_strided(
        (10, 500_000, 1000), (500_000_000, 1000, 1)
    )
    assert host._can_overflow_int32(per_expt_fit, drop_leading=0)
    assert not host._can_overflow_int32(per_expt_fit, drop_leading=1)

    # Zero-extent dimension must not produce a negative offset.
    empty = torch.empty((0, 1024), dtype=torch.bfloat16, device="meta")
    assert not host._can_overflow_int32(empty)


def test_validation_survives_python_optimize_flag():
    """Compile-time and host validation must still raise AssertionError under python -O."""
    script = r"""
import aiter.ops.triton.utils._triton.arch_info as ai
ai._CACHED_ARCH = "gfx950"
from triton.experimental.gluon import language as gl
from aiter.ops.triton._gluon_kernels.gfx950.moe._config import KernelFuncConfig, KernelTuningConfig
from aiter.ops.triton._gluon_kernels.gfx950.moe._packed_scale import (
    packed_scale_lds_view_layout,
    packed_scale_shape,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    DtypeQuant,
    FuncSpec,
    TileSched,
    TuningSpec,
    WeightGuHbmLayout,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._validate import validate, validate_kernel_config
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf

def must_fail(fn):
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError(f"Expected AssertionError from {fn}")

cfg = dict(conf._default_launch_config(64, 1024, 2048, DtypeQuant.MXFP8, DtypeQuant.MXFP4, False, True))
fc = KernelFuncConfig(*FuncSpec(
    int(DtypeQuant.MXFP8), int(DtypeQuant.MXFP4),
    gl.float32, None, None, False, False, True, False, int(WeightGuHbmLayout.INTERLEAVED),
))
bad_slot = dict(cfg, SLOT_N=96)
tc_slot = KernelTuningConfig(fc, *TuningSpec(*(conf._hashable(v) for v in conf._tuning_args(bad_slot))))
must_fail(lambda: validate_kernel_config(tc_slot))
bad_sched = dict(cfg, TILE_SCHED=99)
tc_sched = KernelTuningConfig(fc, *TuningSpec(*(conf._hashable(v) for v in conf._tuning_args(bad_sched))))
must_fail(lambda: validate(tc_sched, 1024, 2048))
must_fail(lambda: packed_scale_shape(48, 8))
must_fail(lambda: packed_scale_lds_view_layout(96, 8))
print("OK_UNDER_O")
"""
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK_UNDER_O" in proc.stdout


def test_preshuffled_register_scale_tiles_per_warp_one_no_duplicate_basis():
    """Unpacked preshuffled register scales with tiles_per_warp == 1 keep valid bases and contiguity 1."""
    cfg = _base_cfg(32, 1024, 2048)
    cfg.update(
        BLOCK_M=32,
        BLOCK_N=128,
        BLOCK_K=256,
        SLOT_M=32,
        SLOT_N=64,
        warps_per_cta=(1, 4),
        tiles_per_warp=(2, 1),
        B_PRESHUFFLED=True,
        ALLOW_B_VIA_LDS=False,
        B_SCALE_PRESHUFFLED=True,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_SCALE_SORTED_PRESHUFFLED=False,
    )
    tc = _make_tc(cfg)
    layout = compute_kernel_layout(tc)
    assert conf._cval(layout.scale_reg_load_contiguity(1)) == 1
    hbm_layout = conf._cval(layout.component_hbm_offset_layout.value[3])
    reg_bases = [list(b) for b in hbm_layout.reg_bases]
    warp_bases = [list(b) for b in hbm_layout.warp_bases]
    assert [16, 0] in warp_bases
    assert [16, 0] not in reg_bases


def test_schedule_clamps_post_join_wait_immediates():
    """No post-join (loop/remainder/drain) wait immediate may exceed _MAX_POST_JOIN_WAIT (15)."""
    cfg = _base_cfg(128, 512, 2048, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    cfg.update(
        SLOT_M=32,
        WAIT_COMMIT_SCHEME=int(WaitCommitScheme.PER_OP),
        WARP_PIPELINE=int(WarpPipeline.NONE),
    )
    tc = _make_tc(
        cfg,
        _base_func(DtypeQuant.MXFP4, DtypeQuant.MXFP4, has_bias=True, has_gammas=True),
    )
    layout = compute_kernel_layout(tc)
    sched = compute_schedule(tc, layout, 2048, epilogue_groups=1)
    loop_start = sched.depth.value + sched.peeled.value
    seen = []
    for idx in range(loop_start, len(sched._waits.value)):
        tile, panes = sched._waits.value[idx]
        for w in (tile, *panes):
            if w is not None:
                seen.append(w)
                assert w <= _MAX_POST_JOIN_WAIT
    assert max(seen) == _MAX_POST_JOIN_WAIT


def test_validate_rejects_invalid_enums_upcast_and_non_pow2():
    """Validation rejects malformed configs cleanly without C++ aborts."""
    cfg = _base_cfg(64, 1024, 2048)

    # Non-power-of-two extents must raise AssertionError, not SIGABRT in C++.
    for key, val in (
        ("BLOCK_M", 96),
        ("BLOCK_N", 192),
        ("SLOT_N", 96),
        ("SCALE_SLOT_N", 96),
        ("warps_per_cta", (3, 1)),
    ):
        bad = dict(cfg, **{key: val})
        if key == "SCALE_SLOT_N":
            bad["B_SCALE_PRESHUFFLED"] = True
        with pytest.raises(AssertionError):
            validate_kernel_config(_make_tc(bad))

    # Unknown DtypeQuant values rejected.
    with pytest.raises(AssertionError, match="token_dtype_quant"):
        validate(_make_tc(cfg, _base_func(99, DtypeQuant.MXFP4)), 1024, 2048)
    with pytest.raises(AssertionError, match="expert_dtype_quant"):
        validate(_make_tc(cfg, _base_func(DtypeQuant.MXFP8, 99)), 1024, 2048)

    # Mixed BF16 x MXFP4 rejected.
    upcast_tc = _make_tc(cfg, _base_func(DtypeQuant.BF16, DtypeQuant.MXFP4))
    with pytest.raises(AssertionError, match="mixed BF16"):
        validate(upcast_tc, 1024, 2048)

    # Invalid output_quant rejected.
    for bad_oq in (DtypeQuant.BF16, DtypeQuant.FP8_E4M3, 99):
        bad_out_tc = _make_tc(cfg, _base_func(output_quant=bad_oq))
        with pytest.raises(AssertionError, match="output_quant"):
            validate(bad_out_tc, 1024, 2048)

    # Invalid TILE_SCHED, GROUP_M, NUM_XCDS, XCD_CHUNK_SIZE rejected.
    for key, val, pattern in (
        ("TILE_SCHED", 99, "TILE_SCHED"),
        ("GROUP_M", 0, "GROUP_M"),
        ("NUM_XCDS", 0, "NUM_XCDS"),
        ("XCD_CHUNK_SIZE", -1, "XCD_CHUNK_SIZE"),
    ):
        with pytest.raises(AssertionError, match=pattern):
            validate(_make_tc(dict(cfg, **{key: val})), 1024, 2048)

    # XCD_EXPERT_NMAJOR and XCD_EXPERT_NMAJOR_SNAKE accept GROUP_M >= 0 and reject < 0.
    for sched in (TileSched.XCD_EXPERT_NMAJOR, TileSched.XCD_EXPERT_NMAJOR_SNAKE):
        assert conf._cval(
            validate(_make_tc(dict(cfg, TILE_SCHED=int(sched), GROUP_M=0)), 1024, 2048)
        )
        assert conf._cval(
            validate(_make_tc(dict(cfg, TILE_SCHED=int(sched), GROUP_M=8)), 1024, 2048)
        )
        with pytest.raises(AssertionError, match="GROUP_M"):
            validate(_make_tc(dict(cfg, TILE_SCHED=int(sched), GROUP_M=-1)), 1024, 2048)

    # A_SCALE_SORTED_PRESHUFFLED with SLOT_M == 16 rejected cleanly.
    bad_a_slot = dict(
        cfg,
        BLOCK_M=32,
        SLOT_M=16,
        SCALE_SLOT_M=32,
        warps_per_cta=(1, 4),
        tiles_per_warp=(1, 2),
        A_SCALE_SORTED_PRESHUFFLED=True,
        ALLOW_A_SCALE_VIA_LDS=False,
    )
    with pytest.raises(AssertionError, match="A_SCALE_SORTED_PRESHUFFLED"):
        validate(_make_tc(bad_a_slot), 1024, 2048)

    # A_SCALE_SORTED_PRESHUFFLED with BLOCK_K == 128 and tiles_per_warp M == 1 rejected.
    bad_a_k128 = dict(
        cfg,
        BLOCK_M=64,
        SLOT_M=32,
        BLOCK_K=128,
        VGPR_PREFETCH_K=128,
        warps_per_cta=(2, 2),
        tiles_per_warp=(1, 2),
        A_SCALE_SORTED_PRESHUFFLED=True,
    )
    with pytest.raises(AssertionError, match="A_SCALE_SORTED_PRESHUFFLED"):
        validate(_make_tc(bad_a_k128), 1024, 2048)

    # SPLIT with B_SCALE_PRESHUFFLED and SLOT_N == 16 rejected.
    bad_split_b = dict(
        cfg,
        BLOCK_M=64,
        SLOT_M=64,
        BLOCK_N=32,
        SLOT_N=16,
        SCALE_SLOT_N=32,
        warps_per_cta=(4, 1),
        tiles_per_warp=(1, 1),
        B_SCALE_PRESHUFFLED=True,
        B_PRESHUFFLED=False,
        ALLOW_B_VIA_LDS=True,
    )
    with pytest.raises(AssertionError, match="SLOT_N"):
        validate(_make_tc(bad_split_b), 1024, 2048)

    # B_SCALE_PRESHUFFLED with SLOT_N == 16 is rejected even under INTERLEAVED.
    with pytest.raises(AssertionError, match="SLOT_N"):
        validate(
            _make_tc(
                bad_split_b,
                _base_func(gu_layout=WeightGuHbmLayout.INTERLEAVED),
            ),
            1024,
            2048,
        )


def test_validate_xcd_chunk_cycle_fits_int32():
    cfg = dict(
        _base_cfg(), TILE_SCHED=int(TileSched.XCD_GROUP_M), GROUP_M=4, NUM_XCDS=8
    )
    max_chunk_size = ((1 << 31) - 1) // cfg["NUM_XCDS"]
    assert conf._cval(
        validate(_make_tc(dict(cfg, XCD_CHUNK_SIZE=max_chunk_size)), 1024, 2048)
    )
    with pytest.raises(AssertionError, match="XCD_CHUNK_SIZE.*signed int32"):
        validate(_make_tc(dict(cfg, XCD_CHUNK_SIZE=max_chunk_size + 1)), 1024, 2048)


@pytest.mark.parametrize(
    "tile_sched",
    [
        TileSched.XCD_GROUP_M,
        TileSched.XCD_EXPERT_NMAJOR,
        TileSched.XCD_EXPERT_NMAJOR_SNAKE,
    ],
)
@pytest.mark.parametrize(
    "chunk_size,expected_order",
    [
        (0, [0, 5, 1, 6, 2, 7, 3, 8, 4]),
        (3, [0, 3, 1, 4, 2, 5, 6, 7, 8]),
    ],
)
def test_xcd_dispatch_pid_order(monkeypatch, tile_sched, chunk_size, expected_order):
    # One N tile and GROUP_M=1 make the first PID map lookup expose the remapped PID.
    # Nine live CTAs cover one full six-tile cycle and a three-tile tail.
    rt = SimpleNamespace(expt_offs_sum=-1, expt_block_pid_map=0)
    cfg = SimpleNamespace(
        HALF_M_TILE=False,
        TILE_SCHED=int(tile_sched),
        NUM_XCDS=2,
        GROUP_M=1,
        XCD_CHUNK_SIZE=chunk_size,
    )
    seen = []

    def load(address):
        if address == rt.expt_offs_sum:
            return len(expected_order)
        seen.append(address)
        return -1  # Exercise the PID lookup and return before running the GEMM.

    monkeypatch.setattr(gl, "load", load)
    monkeypatch.setattr(gl, "static_assert", check)
    monkeypatch.setattr(gl, "program_id", lambda _: pid)
    monkeypatch.setattr(kernel, "pid_grid", kernel.pid_grid.fn)
    monkeypatch.setattr(kernel, "remap_xcd", kernel.remap_xcd.fn)
    monkeypatch.setattr(kernel, "remap_xcd_chunked", kernel.remap_xcd_chunked.fn)

    grid_m = len(expected_order) + 2
    for pid in range(grid_m):
        kernel._moe_gemm_body.fn(
            None, None, None, rt, None, 0, None, grid_m, 1, None, cfg, 0, 0, 0
        )
    assert seen == expected_order


def test_validate_split_accepts_even_num_n_slots_and_rejects_single_slot():
    """WeightGuHbmLayout.SPLIT accepts any even num_n_slots >= 2 and rejects 1."""
    cfg = _base_cfg(64, 1024, 2048, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    split4 = dict(
        cfg,
        BLOCK_M=64,
        SLOT_M=64,
        BLOCK_N=256,
        SLOT_N=64,
        BLOCK_K=256,
        VGPR_PREFETCH_K=256,
        warps_per_cta=(2, 2),
        tiles_per_warp=(2, 2),
        B_SCALE_PRESHUFFLED=True,
        B_PRESHUFFLED=True,
        ALLOW_B_VIA_LDS=False,
        A_SCALE_SORTED_PRESHUFFLED=False,
    )
    for scale_n in (64, 128, 256):
        for oq in (None, DtypeQuant.MXFP8, DtypeQuant.MXFP4):
            tc = _make_tc(
                dict(split4, SCALE_SLOT_N=scale_n),
                _base_func(
                    DtypeQuant.MXFP4,
                    DtypeQuant.MXFP4,
                    output_quant=oq,
                    has_bias=True,
                    gu_layout=WeightGuHbmLayout.SPLIT,
                ),
            )
            assert validate(tc, 1024, 2048)

    # Single N slot cannot hold both gate and up sides.
    split1 = dict(split4, BLOCK_N=128, SLOT_N=128, SCALE_SLOT_N=128)
    with pytest.raises(AssertionError, match="WeightGuHbmLayout.SPLIT"):
        validate(
            _make_tc(
                split1,
                _base_func(
                    DtypeQuant.MXFP4,
                    DtypeQuant.MXFP4,
                    gu_layout=WeightGuHbmLayout.SPLIT,
                ),
            ),
            1024,
            2048,
        )


def test_validate_resources_checks_padded_lds_against_hardware_cap():
    """Padded LDS + concurrent epilogue LDS exceeding 160 KiB is rejected even when unpadded <= 156 KiB."""
    cfg = _base_cfg(128, 1024, 2048, DtypeQuant.MXFP8, DtypeQuant.MXFP8)
    cfg.update(
        BLOCK_M=128,
        BLOCK_N=128,
        BLOCK_K=256,
        SLOT_M=64,
        SLOT_N=64,
        NUM_LDS_BUFFER=2,
        A_NUM_BUFFER=2,
        B_NUM_BUFFER=2,
        A_SCALE_NUM_BUFFER=2,
        B_SCALE_NUM_BUFFER=2,
        B_PRESHUFFLED=False,
        ALLOW_B_VIA_LDS=True,
        A_SCALE_SORTED_PRESHUFFLED=True,
        B_SCALE_PRESHUFFLED=True,
        ALLOW_A_SCALE_VIA_LDS=True,
        ALLOW_B_SCALE_VIA_LDS=True,
        warps_per_cta=(2, 2),
        tiles_per_warp=(2, 2),
    )
    tc_tight = _make_tc(
        cfg,
        _base_func(DtypeQuant.MXFP8, DtypeQuant.MXFP8, has_bias=True, has_gammas=True),
    )
    layout_tight = compute_kernel_layout(tc_tight)
    unpadded = conf._cval(layout_tight.lds_bytes)
    padded = conf._cval(layout_tight.lds_padded_bytes(tc_tight))
    assert unpadded <= LDS_USABLE_BYTES
    assert padded > unpadded
    assert padded <= LDS_CAP_BYTES
    assert conf._cval(validate_resources(tc_tight, layout_tight))

    # Synthetic boundary check: lds_bytes <= LDS_USABLE_BYTES, lds_padded_bytes > LDS_CAP_BYTES.
    class _OverPaddedLayout:
        lds_bytes = gl.constexpr(LDS_USABLE_BYTES)
        acc_vgprs_per_lane = gl.constexpr(64)

        def lds_padded_bytes(self, _tc):
            return LDS_CAP_BYTES + 256

    with pytest.raises(AssertionError, match="Padded LDS"):
        validate_resources(tc_tight, _OverPaddedLayout())


def test_kernel_repr_and_sync_free_launch_metadata():
    """Launchable kernels have repr and sync-free launch_metadata."""
    assert _moe_gluon_gemm1._repr is not None
    assert _moe_gluon_gemm2._repr is not None

    class _NoSyncTensor:
        def sum(self):
            raise AssertionError("launch_metadata must not call .sum() on GPU tensors")

        def __gt__(self, _other):
            raise AssertionError("launch_metadata must not launch GPU ops")

    class _KernelStub:
        name = "_moe_gluon_gemm1"

    y = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="meta")
    x = torch.empty((32, 2048), dtype=torch.float8_e4m3fn, device="meta")
    w = torch.empty((8, 1024, 1024), dtype=torch.uint8, device="meta")
    meta = moe_gemm_launch_metadata(
        (16,),
        _KernelStub(),
        {
            "CFG_N": 1024,
            "CFG_K": 2048,
            "rt_expt_hist": _NoSyncTensor(),
            "res_ptr": y,
            "a_ptr": x,
            "b_ptr": w,
        },
    )
    assert meta["flops32"] == 2.0 * 64 * 1024 * 2048
    assert meta["bytes"] > 0


# ---------------------------------------------------------------------------
# GPU Tests (gfx950)
# ---------------------------------------------------------------------------


def _require_gfx950():
    if get_arch() != "gfx950":
        pytest.skip("Gluon MoE kernels are gfx950 only.")


def test_gpu_preshuffled_b_scale_in_registers_tiles_per_warp_one():
    """GEMM1 a8w4 block_m=32, SLOT_N=64, tiles=(2,1), B scales in registers matches LDS."""
    _require_gfx950()
    torch.manual_seed(42)
    T, E, topk, N, K = 100, 8, 2, 512, 2048
    logits = torch.randn((T, E), dtype=torch.float16, device="cuda")
    route, gather, _ = routing(logits, topk)
    assert route.block_m == 32
    x_bf16 = torch.randn((T, K), dtype=torch.bfloat16, device="cuda") / 4
    w_bf16 = torch.randn((E, N, K), dtype=torch.bfloat16, device="cuda") / 4
    x, xs = downcast_to_mxfp(x_bf16, torch.float8_e4m3fn, axis=-1)
    w, ws = downcast_to_mxfp(w_bf16.transpose(1, 2), torch.uint8, axis=1)
    ws_shuf = shuffle_scale_moe(ws, arch="gfx950")

    base_cfg = _base_cfg(32, N, K, DtypeQuant.MXFP8, DtypeQuant.MXFP4)
    base_cfg.update(
        BLOCK_M=32,
        BLOCK_N=128,
        BLOCK_K=256,
        VGPR_PREFETCH_K=256,
        SLOT_M=32,
        SLOT_N=64,
        warps_per_cta=(1, 4),
        tiles_per_warp=(2, 1),
        B_PRESHUFFLED=True,
        ALLOW_B_VIA_LDS=False,
        B_SCALE_PRESHUFFLED=True,
        A_SCALE_SORTED_PRESHUFFLED=False,
        HALF_M_TILE=False,
    )
    lds_cfg = dict(base_cfg, ALLOW_B_SCALE_VIA_LDS=True)
    reg_cfg = dict(base_cfg, ALLOW_B_SCALE_VIA_LDS=False)

    y_lds = torch.empty((1, T * topk, N // 2), dtype=torch.bfloat16, device="cuda")
    y_reg = torch.empty((1, T * topk, N // 2), dtype=torch.bfloat16, device="cuda")

    host.moe_gemm_gluon(
        y_lds,
        x,
        w,
        xs,
        ws_shuf,
        None,
        None,
        route,
        gather,
        None,
        N,
        K,
        True,
        1.0,
        None,
        False,
        config=lds_cfg,
        gate_up_split=True,
        swizzle_mx_scale="CDNA4_SCALE",
    )
    host.moe_gemm_gluon(
        y_reg,
        x,
        w,
        xs,
        ws_shuf,
        None,
        None,
        route,
        gather,
        None,
        N,
        K,
        True,
        1.0,
        None,
        False,
        config=reg_cfg,
        gate_up_split=True,
        swizzle_mx_scale="CDNA4_SCALE",
    )
    torch.cuda.synchronize()
    assert torch.equal(y_reg, y_lds)


def test_gpu_4x2_per_op_loop_wait_asyncmark_emits_vmcnt():
    """Clamping post-join wait immediates <= 15 guarantees LLVM emits vmcnt in the loop."""
    _require_gfx950()
    torch.manual_seed(7)
    T, E, topk, N, K = 257, 4, 2, 512, 2048
    logits = torch.randn((T, E), dtype=torch.float16, device="cuda")
    route, gather, _ = routing(logits, topk)
    assert route.block_m == 128
    x_bf16 = torch.randn((T, K), dtype=torch.bfloat16, device="cuda") / 4
    w_bf16 = torch.randn((E, N, K), dtype=torch.bfloat16, device="cuda") / 4
    bias = torch.randn((E, N), dtype=torch.float32, device="cuda")
    gammas = torch.randn((T * topk,), dtype=torch.float32, device="cuda")
    x, xs = downcast_to_mxfp(x_bf16, torch.uint8, axis=-1)
    w, ws = downcast_to_mxfp(w_bf16.transpose(1, 2), torch.uint8, axis=1)
    y = torch.empty((1, T * topk, N // 2), dtype=torch.bfloat16, device="cuda")

    cfg = _base_cfg(128, N, K, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    cfg.update(
        SLOT_M=32,
        SLOT_N=128,
        WAIT_COMMIT_SCHEME=int(WaitCommitScheme.PER_OP),
        WARP_PIPELINE=int(WarpPipeline.NONE),
        B_SCALE_PRESHUFFLED=False,
        HALF_M_TILE=False,
    )
    kernel = host.moe_gemm_gluon(
        y,
        x,
        w,
        xs,
        ws,
        bias,
        gammas,
        route,
        gather,
        None,
        N,
        K,
        True,
        1.0,
        None,
        False,
        config=cfg,
        gate_up_split=True,
    )
    assert kernel.name == "_moe_gluon_gemm1"

    asm = kernel.asm["amdgcn"]
    lines = asm.splitlines()
    loop_waits = []
    in_loop = False
    for idx, line in enumerate(lines):
        if "This Inner Loop Header" in line:
            in_loop = True
            loop_label = line.split(":")[0].strip()
            continue
        if in_loop and re.search(rf"\bs_cbranch_\w+\s+{re.escape(loop_label)}\b", line):
            in_loop = False
            continue
        if not in_loop:
            continue
        m = re.search(r"wait_asyncmark\((\d+)\b", line)
        if not m:
            continue
        imm = int(m.group(1))
        assert imm <= _MAX_POST_JOIN_WAIT, (
            f"loop wait_asyncmark({imm}) exceeds {_MAX_POST_JOIN_WAIT}"
        )
        loop_waits.append(imm)
        # Inside the loop (after the loop-header join), every clamped wait must emit vmcnt.
        window = []
        for nxt in lines[idx + 1 : idx + 15]:
            stripped = nxt.strip()
            if (
                stripped.endswith(":")
                or "asyncmark" in stripped
                or stripped.startswith("ds_read")
            ):
                break
            window.append(stripped)
        assert any("s_waitcnt" in w and "vmcnt(" in w for w in window), (
            f"loop wait_asyncmark({imm}) at line {idx + 1} emitted no s_waitcnt vmcnt; "
            f"following lines: {window}"
        )
    assert loop_waits and max(loop_waits) == _MAX_POST_JOIN_WAIT


@gluon.jit
def _quant_probe_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    IS_FP8: gl.constexpr,
    LANE_ELEMS: gl.constexpr,
):
    in_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 4], threads_per_warp=[8, 8], warps_per_cta=[1, 1], order=[1, 0]
    )
    r = gl.arange(0, 8, layout=gl.SliceLayout(1, in_layout))[:, None]
    c = gl.arange(0, 32, layout=gl.SliceLayout(0, in_layout))[None, :]
    x = gl.load(x_ptr + r * 32 + c)
    if IS_FP8:
        q, s = mxfp8_quant_gluon(x, 32, 8, 32, LANE_ELEMS)
        q_cols: gl.constexpr = 32
        q_layout: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4],
            threads_per_warp=[8, 8],
            warps_per_cta=[1, 1],
            order=[1, 0],
        )
    else:
        q, s = mxfp4_quant_gluon(x, 32, 8, 32, LANE_ELEMS)
        q_cols: gl.constexpr = 16
        q_layout: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 2],
            threads_per_warp=[8, 8],
            warps_per_cta=[1, 1],
            order=[1, 0],
        )
    rq = gl.arange(0, 8, layout=gl.SliceLayout(1, q_layout))[:, None]
    cq = gl.arange(0, q_cols, layout=gl.SliceLayout(0, q_layout))[None, :]
    gl.store(q_ptr + rq * q_cols + cq, gl.convert_layout(q, q_layout, assert_trivial=False))
    s_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 1], threads_per_warp=[8, 8], warps_per_cta=[1, 1], order=[1, 0]
    )
    rs = gl.arange(0, 8, layout=gl.SliceLayout(1, s_layout))[:, None]
    cs = gl.arange(0, 1, layout=gl.SliceLayout(0, s_layout))[None, :]
    gl.store(
        s_ptr + rs, gl.convert_layout(s, s_layout, assert_trivial=False), mask=cs == 0
    )


@pytest.mark.parametrize("is_fp8", [False, True], ids=["mxfp4", "mxfp8"])
def test_gpu_mxfp_quantizers_extreme_values_agree(is_fp8):
    """Fast and fallback MXFP4/MXFP8 quantizers agree on zeros, subnormals, max-finite, and Inf."""
    _require_gfx950()
    rows = torch.zeros((8, 32), dtype=torch.float32, device="cuda")
    rows[0, :] = 0.0
    rows[1, :] = 1e-40  # subnormal
    rows[2, :] = 1.5
    rows[3, :] = -6.0
    rows[4, :] = 3.0e38  # >= 0x7f600000 rounding boundary
    rows[5, :] = 3.4e38  # near FLT_MAX
    rows[6, :] = float("inf")
    rows[7, :] = torch.linspace(-4.0, 4.0, 32, dtype=torch.float32, device="cuda")

    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.uint8
    q_cols = 32 if is_fp8 else 16
    results = {}
    for lane_elems in (0, 4):
        q = torch.empty((8, q_cols), dtype=q_dtype, device="cuda")
        s = torch.empty((8, 1), dtype=torch.uint8, device="cuda")
        _quant_probe_kernel[(1,)](
            rows, q, s, IS_FP8=is_fp8, LANE_ELEMS=lane_elems, num_warps=1
        )
        results[lane_elems] = (q.view(torch.uint8).cpu(), s.cpu())

    q0, s0 = results[0]
    q4, s4 = results[4]
    assert torch.equal(s0, s4), f"scale mismatch: fallback={s0.tolist()} fast={s4.tolist()}"
    expected_top = 247 if is_fp8 else 253
    assert int(s0[4, 0]) == expected_top
    assert int(s0[5, 0]) == expected_top
    assert int(s0[6, 0]) == expected_top
    assert torch.any(q0[4] != 0) and torch.any(q4[4] != 0)
    assert torch.any(q0[5] != 0) and torch.any(q4[5] != 0)
    for row_idx in (0, 1, 2, 3, 4, 5, 7):
        assert torch.equal(q0[row_idx], q4[row_idx]), (
            f"row {row_idx} payload mismatch: fallback={q0[row_idx][:4].tolist()} "
            f"fast={q4[row_idx][:4].tolist()}"
        )


def test_gpu_n_passes_gt_1_emits_cross_pass_barrier():
    """HALF_M_TILE with N_PASSES > 1 synchronizes LDS across passes with a barrier."""
    _require_gfx950()
    torch.manual_seed(11)
    # Exact mean 64 rows/expert, grid >= 512, K=2048 -> A8W4-GEMM2 attaches
    # bm128_half_tile with half.BLOCK_N=256 == 2 * full.BLOCK_N=128 (N_PASSES=2).
    rows = (1, 64, 65, 126) * 4
    E, N, K = len(rows), 4096, 2048
    M = sum(rows)
    expert = torch.repeat_interleave(
        torch.arange(E, device="cuda"),
        torch.tensor(rows, device="cuda"),
    )
    logits = torch.zeros((M, E), dtype=torch.float16, device="cuda")
    logits[torch.arange(M, device="cuda"), expert] = 1.0
    route, _gather, _ = routing(logits, 1)
    assert route.block_m == 128

    x_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") / 4
    w_bf16 = torch.randn((E, N, K), dtype=torch.bfloat16, device="cuda") / 4
    gammas = torch.randn((M,), dtype=torch.float32, device="cuda")
    x, xs = downcast_to_mxfp(x_bf16, torch.float8_e4m3fn, axis=-1)
    w, ws = downcast_to_mxfp(w_bf16.transpose(1, 2), torch.uint8, axis=1)
    ws_shuf = shuffle_scale_moe(ws, arch="gfx950")
    y_half = torch.empty((1, M, N), dtype=torch.bfloat16, device="cuda")
    y_full = torch.empty((1, M, N), dtype=torch.bfloat16, device="cuda")

    cfg_half = conf._default_launch_config(
        128, N, K, DtypeQuant.MXFP8, DtypeQuant.MXFP4, False, False, half_block=True
    )
    assert cfg_half.get("HALF_M_TILE") is True
    cfg_full = dict(cfg_half, HALF_M_TILE=False)
    swizzle = "CDNA4_SCALE" if cfg_half.get("B_SCALE_PRESHUFFLED", False) else None
    ws_in = ws_shuf if swizzle else ws

    host.moe_gemm_gluon(
        y_full,
        x,
        w,
        xs,
        ws_in,
        None,
        gammas,
        route,
        None,
        None,
        N,
        K,
        False,
        1.0,
        None,
        False,
        config=cfg_full,
        swizzle_mx_scale=swizzle,
    )
    # config=None lets the dispatcher attach CFG_TUNING_HALF (BLOCK_N=256 vs 128 -> N_PASSES=2).
    kernel = host.moe_gemm_gluon(
        y_half,
        x,
        w,
        xs,
        ws_in,
        None,
        gammas,
        route,
        None,
        None,
        N,
        K,
        False,
        1.0,
        None,
        False,
        config=None,
        swizzle_mx_scale=swizzle,
    )
    torch.cuda.synchronize()
    assert torch.equal(y_half, y_full)
    assert kernel.name == "_moe_gluon_gemm2"
    assert "ttg.barrier" in kernel.asm["ttgir"] or "gpu.barrier" in kernel.asm["ttgir"]
    assert "s_barrier" in kernel.asm["amdgcn"]


def test_gpu_soff_unroll_and_fused_split_bias_match_reference():
    """SOFF_UNROLL=True and SPLIT FUSE=True with bias match non-SOFF / INTERLEAVED."""
    _require_gfx950()
    torch.manual_seed(19)
    T, E, topk, N, K = 64, 4, 2, 512, 2048
    logits = torch.randn((T, E), dtype=torch.float16, device="cuda")
    route, gather, _ = routing(logits, topk)
    x_bf16 = torch.randn((T, K), dtype=torch.bfloat16, device="cuda") / 4
    w_bf16 = torch.randn((E, N, K), dtype=torch.bfloat16, device="cuda") / 4
    bias = torch.randn((E, N), dtype=torch.float32, device="cuda")
    x, xs = downcast_to_mxfp(x_bf16, torch.uint8, axis=-1)
    w, ws = downcast_to_mxfp(w_bf16.transpose(1, 2), torch.uint8, axis=1)

    cfg_base = _base_cfg(route.block_m, N, K, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    cfg_base.update(
        SOFF_UNROLL=False,
        B_SCALE_PRESHUFFLED=False,
        A_SCALE_SORTED_PRESHUFFLED=False,
        HALF_M_TILE=False,
    )
    cfg_soff = dict(cfg_base, SOFF_UNROLL=True)

    y_ref = torch.empty((1, T * topk, N // 2), dtype=torch.bfloat16, device="cuda")
    y_soff = torch.empty((1, T * topk, N // 2), dtype=torch.bfloat16, device="cuda")

    host.moe_gemm_gluon(
        y_ref,
        x,
        w,
        xs,
        ws,
        bias,
        None,
        route,
        gather,
        None,
        N,
        K,
        True,
        1.0,
        None,
        False,
        config=cfg_base,
        gate_up_split=True,
    )
    host.moe_gemm_gluon(
        y_soff,
        x,
        w,
        xs,
        ws,
        bias,
        None,
        route,
        gather,
        None,
        N,
        K,
        True,
        1.0,
        None,
        False,
        config=cfg_soff,
        gate_up_split=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(y_soff, y_ref)


@pytest.mark.parametrize(
    "scale_slot_n,b_scale_via_lds,warps,out_mode",
    [
        (64, True, (2, 2), "bf16"),
        (128, True, (2, 2), "bf16"),
        (256, True, (2, 2), "bf16"),
        (256, False, (2, 2), "bf16"),
        (128, True, (4, 2), "bf16"),
        (256, True, (2, 2), "mxfp8"),
        (256, True, (2, 2), "mxfp8_shuf"),
        (128, True, (2, 2), "mxfp4"),
    ],
)
def test_gpu_split_four_n_slots_matches_interleaved(
    scale_slot_n, b_scale_via_lds, warps, out_mode
):
    """SPLIT with num_n_slots == 4 matches INTERLEAVED / 2-slot SPLIT across outputs."""
    from aiter.ops.triton._triton_kernels.moe.activations import gate_up_split_perm

    _require_gfx950()
    torch.manual_seed(29)
    T, E, topk, N, K = 128, 4, 2, 512, 2048
    logits = torch.randn((T, E), dtype=torch.float16, device="cuda")
    route, gather, _ = routing(logits, topk)
    assert route.block_m == 128
    x_bf16 = torch.randn((T, K), dtype=torch.bfloat16, device="cuda") / 4
    w_bf16 = torch.randn((E, N, K), dtype=torch.bfloat16, device="cuda") / 4
    bias = torch.randn((E, N), dtype=torch.float32, device="cuda")

    if out_mode.startswith("mxfp8"):
        dq_a = DtypeQuant.MXFP8
        x, xs = downcast_to_mxfp(x_bf16, torch.float8_e4m3fn, axis=-1)
    else:
        dq_a = DtypeQuant.MXFP4
        x, xs = downcast_to_mxfp(x_bf16, torch.uint8, axis=-1)
    w, ws = downcast_to_mxfp(w_bf16.transpose(1, 2), torch.uint8, axis=1)

    perm = gate_up_split_perm(N).to(w.device)

    def _n_perm(t):
        return t[..., perm].transpose(-1, -2).contiguous().transpose(-1, -2)

    w_split = _n_perm(w)
    ws_split = _n_perm(ws)
    bias_split = bias[..., perm].contiguous()

    ws_shuf = shuffle_scale_moe(ws, arch="gfx950")
    ws_split_shuf = shuffle_scale_moe(ws_split, arch="gfx950")

    tiles_m = 64 // (16 * warps[0])
    cfg = _base_cfg(route.block_m, N, K, dq_a, DtypeQuant.MXFP4)
    cfg.update(
        BLOCK_M=128,
        SLOT_M=64,
        BLOCK_N=256,
        SLOT_N=64,
        BLOCK_K=256,
        VGPR_PREFETCH_K=256,
        SCALE_SLOT_N=scale_slot_n,
        warps_per_cta=warps,
        tiles_per_warp=(tiles_m, 2),
        B_SCALE_PRESHUFFLED=True,
        B_PRESHUFFLED=True,
        ALLOW_B_VIA_LDS=False,
        ALLOW_B_SCALE_VIA_LDS=b_scale_via_lds,
        A_SCALE_SORTED_PRESHUFFLED=False,
        HALF_M_TILE=False,
    )

    if out_mode == "bf16":
        y_ref = torch.empty((1, T * topk, N // 2), dtype=torch.bfloat16, device="cuda")
        y_split = torch.empty_like(y_ref)
        host.moe_gemm_gluon(
            y_ref,
            x,
            w,
            xs,
            ws_shuf,
            bias,
            None,
            route,
            gather,
            None,
            N,
            K,
            True,
            1.0,
            None,
            False,
            config=cfg,
            gate_up_split=False,
            swizzle_mx_scale="CDNA4_SCALE",
        )
        host.moe_gemm_gluon(
            y_split,
            x,
            w_split,
            xs,
            ws_split_shuf,
            bias_split,
            None,
            route,
            gather,
            None,
            N,
            K,
            True,
            1.0,
            None,
            False,
            config=cfg,
            gate_up_split=True,
            swizzle_mx_scale="CDNA4_SCALE",
        )
        torch.cuda.synchronize()
        assert torch.equal(y_split, y_ref)
    elif out_mode == "mxfp8_shuf":
        cfg_ref = dict(
            cfg,
            SLOT_N=128,
            SCALE_SLOT_N=128,
            OUT_PAYLOAD_SORTED_PRESHUFFLED=True,
            OUT_SCALE_SORTED_PRESHUFFLED=True,
        )
        cfg_split = dict(
            cfg,
            OUT_PAYLOAD_SORTED_PRESHUFFLED=True,
            OUT_SCALE_SORTED_PRESHUFFLED=True,
        )
        n_blocks = route.n_blocks(T * topk, route.block_m)
        padded_m = n_blocks * route.block_m
        y_ref = torch.zeros(
            (1, padded_m, N // 2), dtype=torch.float8_e4m3fn, device="cuda"
        )
        y_split = torch.zeros_like(y_ref)
        s_ref = torch.zeros(
            (n_blocks * (route.block_m // 32), N // 2),
            dtype=torch.uint8,
            device="cuda",
        )
        s_split = torch.zeros_like(s_ref)
        host.moe_gemm_gluon(
            y_ref,
            x,
            w_split,
            xs,
            ws_split_shuf,
            bias_split,
            None,
            route,
            gather,
            None,
            N,
            K,
            True,
            1.0,
            None,
            False,
            y_scales=s_ref,
            config=cfg_ref,
            gate_up_split=True,
            out_scale_sorted_preshuffled=True,
            out_payload_sorted_preshuffled=True,
            swizzle_mx_scale="CDNA4_SCALE",
        )
        host.moe_gemm_gluon(
            y_split,
            x,
            w_split,
            xs,
            ws_split_shuf,
            bias_split,
            None,
            route,
            gather,
            None,
            N,
            K,
            True,
            1.0,
            None,
            False,
            y_scales=s_split,
            config=cfg_split,
            gate_up_split=True,
            out_scale_sorted_preshuffled=True,
            out_payload_sorted_preshuffled=True,
            swizzle_mx_scale="CDNA4_SCALE",
        )
        torch.cuda.synchronize()
        assert torch.equal(y_split.view(torch.uint8), y_ref.view(torch.uint8))
        assert torch.equal(s_split, s_ref)
    elif out_mode == "mxfp8":
        cfg_ref = dict(cfg, SLOT_N=128, SCALE_SLOT_N=128)
        y_ref, s_ref = host.moe_gemm1_a8w4_mxfp8_out(
            x,
            w_split,
            xs,
            ws_split_shuf,
            bias_split,
            route,
            gather,
            config=cfg_ref,
            gate_up_split=True,
            swizzle_mx_scale="CDNA4_SCALE",
        )
        y_split, s_split = host.moe_gemm1_a8w4_mxfp8_out(
            x,
            w_split,
            xs,
            ws_split_shuf,
            bias_split,
            route,
            gather,
            config=cfg,
            gate_up_split=True,
            swizzle_mx_scale="CDNA4_SCALE",
        )
        torch.cuda.synchronize()
        assert torch.equal(y_split.view(torch.uint8), y_ref.view(torch.uint8))
        assert torch.equal(s_split, s_ref)
    else:
        cfg_ref = dict(cfg, SLOT_N=128, SCALE_SLOT_N=128)
        y_ref, s_ref = host.moe_gemm1_a4w4_mxfp4_out(
            x,
            w_split,
            xs,
            ws_split_shuf,
            bias_split,
            route,
            gather,
            config=cfg_ref,
            gate_up_split=True,
            swizzle_mx_scale="CDNA4_SCALE",
        )
        y_split, s_split = host.moe_gemm1_a4w4_mxfp4_out(
            x,
            w_split,
            xs,
            ws_split_shuf,
            bias_split,
            route,
            gather,
            config=cfg,
            gate_up_split=True,
            swizzle_mx_scale="CDNA4_SCALE",
        )
        torch.cuda.synchronize()
        assert torch.equal(y_split, y_ref)
        assert torch.equal(s_split, s_ref)


@pytest.mark.parametrize(
    "tile_sched,group_m,xcd_chunk",
    [
        (TileSched.XCD_EXPERT_NMAJOR, 0, 0),
        (TileSched.XCD_EXPERT_NMAJOR, 4, 0),
        (TileSched.XCD_EXPERT_NMAJOR, 16, 0),
        (TileSched.XCD_EXPERT_NMAJOR_SNAKE, 4, 0),
        (TileSched.XCD_EXPERT_NMAJOR, 8, 3),
        (TileSched.XCD_EXPERT_NMAJOR_SNAKE, 4, 3),
        (TileSched.XCD_GROUP_M, 4, 3),
    ],
)
def test_gpu_xcd_expert_nmajor_matches_xcd_group_m_on_skewed_experts(
    tile_sched, group_m, xcd_chunk
):
    """Check bitwise parity across XCD schedules with skewed experts."""
    _require_gfx950()
    torch.manual_seed(17)
    # Mix empty (0), partial (17, 65), exact (128), and multi-group (333, 600) experts.
    rows = (0, 17, 65, 128, 333, 600, 0, 195)
    E, N, K = len(rows), 1024, 2048
    M = sum(rows)
    expert = torch.repeat_interleave(
        torch.arange(E, device="cuda"),
        torch.tensor(rows, device="cuda"),
    )
    logits = torch.zeros((M, E), dtype=torch.float16, device="cuda")
    logits[torch.arange(M, device="cuda"), expert] = 1.0
    route, gather, _ = routing(logits, 1)
    assert route.block_m == 128

    x_bf16 = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") / 4
    w_bf16 = torch.randn((E, N, K), dtype=torch.bfloat16, device="cuda") / 4
    x, xs = downcast_to_mxfp(x_bf16, torch.uint8, axis=-1)
    w, ws = downcast_to_mxfp(w_bf16.transpose(1, 2), torch.uint8, axis=1)
    ws_shuf = shuffle_scale_moe(ws, arch="gfx950")

    base_cfg = conf._default_launch_config(
        128, N, K, DtypeQuant.MXFP4, DtypeQuant.MXFP4, False, True
    )
    cfg_ref = dict(
        base_cfg, TILE_SCHED=int(TileSched.XCD_GROUP_M), GROUP_M=4, XCD_CHUNK_SIZE=0
    )
    cfg_new = dict(
        base_cfg,
        TILE_SCHED=int(tile_sched),
        GROUP_M=group_m,
        XCD_CHUNK_SIZE=xcd_chunk,
    )

    y_ref = torch.empty((1, M, N // 2), dtype=torch.bfloat16, device="cuda")
    y_new = torch.empty((1, M, N // 2), dtype=torch.bfloat16, device="cuda")
    for out, cfg in ((y_ref, cfg_ref), (y_new, cfg_new)):
        host.moe_gemm_gluon(
            out,
            x,
            w,
            xs,
            ws_shuf,
            None,
            None,
            route,
            gather,
            None,
            N,
            K,
            True,
            1.0,
            None,
            False,
            config=cfg,
            gate_up_split=True,
            swizzle_mx_scale="CDNA4_SCALE",
        )
    torch.cuda.synchronize()
    assert torch.equal(y_new, y_ref)
