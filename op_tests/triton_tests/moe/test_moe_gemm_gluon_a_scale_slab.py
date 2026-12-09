# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The A-scale slab: all of a tile's raw A scales in LDS, filled before the K loop."""

import os

import pytest
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import maybe_unwrap
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import KernelLayout
from aiter.ops.triton._gluon_kernels.gfx950.moe._lds import LDSManager
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import Schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_SCALE,
    LDS_USABLE_BYTES,
    DtypeQuant,
)
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.test_moe_gemm_gluon_registers import (
    _build_register_case,
    _launch_register_case,
)

_MXFP4 = DtypeQuant.MXFP4


def _gemm1_config(K, preload, N=4096, block_m=64, **overrides):
    """The MXFP4 GEMM1 launch config with raw A scales, as when no sort pre-pass runs."""
    config = conf._default_launch_config(block_m, N, K, _MXFP4, _MXFP4, False, True)
    overrides = {"A_SCALE_SORTED_SHUFFLED": False, **overrides}
    return dict(config, A_SCALE_PRELOAD=preload, **overrides)


def _build(config, K):
    tc = conf._probe_tuning_config(config, _MXFP4, _MXFP4)
    layout = KernelLayout(tc)
    return tc, layout, Schedule(tc, layout, K)


def _steps(schedule):
    depth = maybe_unwrap(schedule.depth)
    steps = [schedule.prologue_step(x) for x in range(-depth, 0)]
    steps += [schedule.peeled_step(x) for x in range(maybe_unwrap(schedule.peeled))]
    steps += [schedule.loop_step(u) for u in range(maybe_unwrap(schedule.unroll))]
    return steps


@pytest.mark.parametrize("K", [2048, 4096, 7168])
def test_a_scale_preload_replaces_the_copies_with_a_slab(K):
    """The slab covers K in a power of two of K tiles, and no step copies A scales."""
    _, layout, schedule = _build(_gemm1_config(K, True), K)
    num_k = layout.num_k_tiles(K)
    assert maybe_unwrap(schedule.a_scale_slab_tiles) == 1 << (num_k - 1).bit_length()
    assert schedule.in_slab(A_SCALE)
    panes = maybe_unwrap(layout.num_m_slots) * maybe_unwrap(layout.num_n_slots)
    for step in _steps(schedule):
        assert not schedule.active(step, A_SCALE)
        assert not schedule.loads(step, A_SCALE)
        for pane in range(panes):
            assert schedule.issued(step, pane)[A_SCALE.index()] is None
            for group in schedule.commits(step, pane):
                assert all(copy.component != A_SCALE for copy in group)
    for u in range(maybe_unwrap(schedule.unroll)):
        assert schedule.ds_reads(schedule.loop_step(u), A_SCALE)

    _, _, streamed = _build(_gemm1_config(K, False), K)
    assert maybe_unwrap(streamed.a_scale_slab_tiles) == 0
    assert not streamed.in_slab(A_SCALE)
    assert schedule.depth == streamed.depth and schedule.unroll == streamed.unroll


@pytest.mark.parametrize(
    "overrides",
    [{"ALLOW_A_SCALE_VIA_LDS": False}, {"A_SCALE_SORTED_SHUFFLED": True}],
    ids=["a_scale_in_registers", "shuffled_a_scale"],
)
def test_a_scale_slab_needs_a_raw_a_scale_through_lds(overrides):
    K = 4096
    tc, layout, schedule = _build(_gemm1_config(K, True, **overrides), K)
    assert layout.a_scale_slab_tiles(tc, K) == 0
    assert maybe_unwrap(schedule.a_scale_slab_tiles) == 0


def test_a_scale_slab_keeps_the_lds_budget():
    """A slab that does not fit beside the other rings leaves the A scales streaming."""
    K = 4096
    config = dict(
        conf.get_gluon_config_uncached(128, 4096, K, _MXFP4, _MXFP4),
        A_SCALE_PRELOAD=True,
    )
    tc, layout, _ = _build(config, K)
    ring = tc.num_buffers(0, True) * 128 * layout.scale_block_k
    slab = 128 * layout.num_k_tiles(K) * layout.scale_block_k
    assert maybe_unwrap(layout.lds_bytes) <= LDS_USABLE_BYTES
    assert maybe_unwrap(layout.lds_bytes) - ring + slab > LDS_USABLE_BYTES
    assert layout.a_scale_slab_tiles(tc, K) == 0


@pytest.mark.parametrize("K", [4096, 7168])
def test_a_scale_slab_view_matches_the_ring_slots(K):
    """Scale (row, col) sits in raw scale slot ``tile * num_m_slots + slot``, row-major."""
    tc, layout, _ = _build(_gemm1_config(K, True), K)
    tiles = layout.a_scale_slab_tiles(tc, K)
    block_k, slot_m = maybe_unwrap(layout.scale_block_k), layout.slot_nonk(0)
    num_m_slots = maybe_unwrap(layout.num_m_slots)
    rows, cols = num_m_slots * slot_m, tiles * block_k
    assert layout.a_scale_slab_shape_tile(tiles) == [
        tiles * num_m_slots,
        slot_m,
        block_k,
    ]
    bases = layout.a_scale_slab_lds_view_layout(cols).offset_bases
    assert len(bases) == (rows * cols).bit_length() - 1
    for offset in range(rows * cols):
        row = sum(b[0] for bit, b in enumerate(bases) if offset >> bit & 1)
        col = sum(b[1] for bit, b in enumerate(bases) if offset >> bit & 1)
        slot = (col // block_k) * num_m_slots + row // slot_m
        assert offset == (slot * slot_m + row % slot_m) * block_k + col % block_k


@pytest.mark.parametrize(
    "dq_a, block_m, K",
    [
        (_MXFP4, 64, 2048),
        (_MXFP4, 64, 4096),
        (_MXFP4, 64, 7168),
        (_MXFP4, 128, 4096),
        (DtypeQuant.MXFP8, 64, 4096),
        (DtypeQuant.MXFP8, 128, 7168),
    ],
)
def test_a_scale_slab_store_has_no_bank_conflicts(dq_a, block_m, K):
    """Each DS write of the fill hits each 4 B bank no more often than its size needs."""
    config = conf._default_launch_config(block_m, 4096, K, dq_a, _MXFP4, False, True)
    config = dict(config, A_SCALE_SORTED_SHUFFLED=False, A_SCALE_PRELOAD=True)
    tc = conf._probe_tuning_config(config, dq_a, _MXFP4)
    layout = KernelLayout(tc)
    tiles = layout.a_scale_slab_tiles(tc, K)
    assert tiles > 0
    block_k = maybe_unwrap(layout.scale_block_k)
    load = layout.a_scale_slab_load_layout(tc, K)
    vec, lanes_k = load.size_per_thread[1], load.threads_per_warp[1]
    bases = layout.a_scale_slab_lds_view_layout(tiles * block_k).offset_bases
    rows, cols = block_m, tiles * block_k
    where = {}
    for offset in range(rows * cols):
        row = sum(b[0] for bit, b in enumerate(bases) if offset >> bit & 1)
        col = sum(b[1] for bit, b in enumerate(bases) if offset >> bit & 1)
        where[row, col] = offset

    piece = min(vec, block_k)
    for first in range(0, vec, piece):
        hits = {}
        for lane in range(64):
            row, col = lane // lanes_k, lane % lanes_k * vec + first
            for byte in range(0, piece, 4):
                bank = where[row, col + byte] // 4 % 64
                hits[bank] = hits.get(bank, 0) + 1
        assert max(hits.values()) <= max(1, 64 * piece // 256), (first, hits)


@gluon.jit
def _slab_round_trip(src, dst, tc: gl.constexpr, K: gl.constexpr):
    # Fill the slab from a [BLOCK_M, K // 32] tensor and DS-read every K tile back.
    layout = KernelLayout(tc)
    TILES: gl.constexpr = layout.a_scale_slab_tiles(tc, K)
    lds = LDSManager.alloc(tc.func_cfg, tc, layout, TILES)
    BLOCK_K: gl.constexpr = layout.scale_block_k
    SCALE_K: gl.constexpr = layout.num_k_tiles(K) * BLOCK_K
    COLS: gl.constexpr = TILES * BLOCK_K
    load: gl.constexpr = layout.a_scale_slab_load_layout(tc, K)
    rows = gl.arange(0, tc.BLOCK_M, layout=gl.SliceLayout(1, load))
    cols = gl.arange(0, COLS, layout=gl.SliceLayout(0, load))
    offs = rows[:, None] * SCALE_K + cols[None, :]
    if COLS > SCALE_K:
        hbm = (offs, cols[None, :] < SCALE_K)
    else:
        hbm = (offs,)
    lds.store_a_scale_slab(lds.load_a_scale_slab(src, hbm))
    frag: gl.constexpr = layout.fragment_layout(0, True)
    SLOT_M: gl.constexpr = layout.slot_nonk(0)
    r = gl.arange(0, SLOT_M, layout=gl.SliceLayout(1, frag))
    c = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, frag))
    for t in gl.static_range(layout.num_k_tiles(K)):
        for s in gl.static_range(layout.num_m_slots):
            value = lds.ds_read_scale(0, t, s)[0]
            out = (s * SLOT_M + r)[:, None] * SCALE_K + (t * BLOCK_K + c)[None, :]
            gl.store(dst + out, value)


@pytest.mark.parametrize("K", [1536, 4096, 7168])
def test_a_scale_slab_round_trip(K):
    """Each K step's DS read of the slab gives that K tile's scales, padded or not."""
    if get_arch() != "gfx950":
        pytest.skip("Gluon MoE kernels are gfx950 only.")
    tc, layout, _ = _build(_gemm1_config(K, True), K)
    assert layout.a_scale_slab_tiles(tc, K) > 0
    shape = (64, K // 32)
    src = (torch.arange(shape[0] * shape[1], device="cuda") % 251).to(torch.uint8)
    dst = torch.zeros(shape, dtype=torch.uint8, device="cuda")
    _slab_round_trip[(1,)](src, dst, tc, K, num_warps=maybe_unwrap(layout.num_warps))
    torch.testing.assert_close(dst, src.view(shape), rtol=0, atol=0)


@pytest.mark.parametrize("K", [4096, 7168])
def test_a_scale_preload_is_bit_exact(K, monkeypatch):
    """A GEMM1 launch gives the same bits with the A scales in a slab as streamed."""
    if get_arch() != "gfx950":
        pytest.skip("Gluon MoE kernels are gfx950 only.")
    for name in list(os.environ):
        if name.startswith("AITER_TRITON_MOE_GLUON_"):
            monkeypatch.delenv(name)
    # 600 routed rows on 16 experts: BLOCK_M 64, and some experts take two M blocks.
    case = _build_register_case("mxfp4", m=300, n=512, k=K, experts=16, topk=2)
    assert case.route.block_m == 64
    outputs = []
    for preload in (False, True):
        config = _gemm1_config(K, preload, N=case.n)
        _, _, schedule = _build(config, K)
        assert (maybe_unwrap(schedule.a_scale_slab_tiles) > 0) == preload
        case.output.fill_(float("nan"))
        _launch_register_case(case, config)
        outputs.append(case.output.clone())
    torch.testing.assert_close(outputs[1][0], case.expected, rtol=3e-4, atol=3e-5)
    assert torch.equal(outputs[0].view(torch.int32), outputs[1].view(torch.int32))
