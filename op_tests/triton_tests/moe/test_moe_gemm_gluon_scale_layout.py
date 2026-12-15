# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU oracles for packed E8M0 bytes and their K128 pipeline consumers."""

import math
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from itertools import product
from types import SimpleNamespace

import pytest
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe import _layout, _mfma
from aiter.ops.triton._gluon_kernels.gfx950.moe import _pipeline as buffered
from aiter.ops.triton._gluon_kernels.gfx950.moe._config import (
    KernelFuncConfig,
    KernelTuningConfig,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import maybe_unwrap
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import (
    compute_kernel_layout,
    hbm_stripe_rows,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import compute_schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    B_PAYLOAD,
    COMPONENTS,
    ActivationSpec,
    DtypeQuant,
    EpilogueMode,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._validate import (
    validate,
    validate_pipeline,
)


@pytest.fixture
def packed_scale_support(monkeypatch):
    # These CPU tests check the packed coordinate mapping. No test launches an MFMA.
    monkeypatch.setattr(_layout, "HAS_MFMA_SCALED_PACKED", gl.constexpr(True))


def _config(dtype=DtypeQuant.MXFP8, fused=True, **overrides):
    fc = KernelFuncConfig(
        dtype,
        dtype,
        gl.float32,
        ActivationSpec(1.0, None, False),
        None,
        False,
        False,
        True,
        False,
        fused,
        int(EpilogueMode.NOP),
    )
    args = {
        "BLOCK_M": 128,
        "BLOCK_N": 128,
        "BLOCK_K": 128,
        "K_UNROLL": 6,
        "SLOT_M": 64,
        "SLOT_N": 64,
        "NUM_LDS_BUFFER": 3,
        "mfma_instr_shape": (16, 16, 128),
        "warps_per_cta": (2, 2),
        "tiles_per_warp": (2, 2),
        "WAVES_PER_EU": 1,
        "TILE_SCHED": 0,
        "GROUP_M": 1,
        "NUM_XCDS": 8,
        "token_cache_modifier": "",
        "token_scale_cache_modifier": "",
        "expert_cache_modifier": "",
        "expert_scale_cache_modifier": "",
        "result_cache_modifier": "",
        "result_scale_cache_modifier": "",
        "WARP_PIPELINE": 0,
        "VGPR_PREFETCH_K": 128,
        "A_SCALE_SORTED_PRESHUFFLED": True,
        "B_SCALE_PRESHUFFLED": True,
    }
    args.update(overrides)
    return KernelTuningConfig(fc, **args)


def _coordinate(bases, index):
    result = [0, 0]
    for bit, basis in enumerate(bases):
        if index & (1 << bit):
            result = [x ^ y for x, y in zip(result, basis)]
    return result


def _thread_coordinate(layout, reg, lane, warp):
    parts = (
        _coordinate(layout.reg_bases, reg),
        _coordinate(layout.lane_bases, lane),
        _coordinate(layout.warp_bases, warp),
    )
    return tuple(parts[0][axis] ^ parts[1][axis] ^ parts[2][axis] for axis in (0, 1))


def _byte_fragment_layout(layout, operand, shape):
    """The u8 layout the MFMA takes a scale fragment of ``shape`` in.

    A packed scale never exists as u8, so the layout no longer stores it; it is the
    oracle the i32 layouts are checked against.
    """
    return gl.amd.cdna4.get_mfma_scale_layout(
        layout.component_fragment_layout.value[2 * operand], shape, 32
    )


def _producer_byte_coordinates(nonk):
    """Independent producer order for one K256 tile, without gate/up interleave.

    Each stripe contains 64 lane dwords. Byte order is two rows sixteen apart,
    then the same rows four scale groups later. A's row numbers are already in
    routing order; B's row numbers remain the supplied weight-row order.
    """
    return [
        (stripe * 32 + row + half_row * 16, group + half_k * 4)
        for stripe in range(nonk // 32)
        for group in range(4)
        for row in range(16)
        for half_k in range(2)
        for half_row in range(2)
    ]


@pytest.mark.parametrize(
    "block_k,dtype", [(128, DtypeQuant.MXFP8), (256, DtypeQuant.MXFP4)]
)
@pytest.mark.parametrize(
    "warps,slot_m,slot_n",
    [((2, 4), 64, 128), ((1, 4), 64, 128), ((4, 1), 128, 64), ((2, 2), 64, 64)],
)
@pytest.mark.parametrize("operand", [0, 1], ids=["A", "B"])
def test_packed_words_and_selectors_match_producer(
    packed_scale_support, block_k, dtype, warps, slot_m, slot_n, operand
):
    tc = _config(
        dtype,
        BLOCK_K=block_k,
        VGPR_PREFETCH_K=block_k,
        BLOCK_M=slot_m * 2,
        BLOCK_N=slot_n * 2,
        SLOT_M=slot_m,
        SLOT_N=slot_n,
        warps_per_cta=warps,
    )
    assert validate(tc, 4096, 7168)
    layout = compute_kernel_layout(tc)
    assert layout.scale_is_packed(operand)
    comp = 2 * operand + 1
    read = layout.component_read_unit.value[comp]
    mfma = layout.component_mfma_unit.value[comp]
    assert read.logical_shape == (32, 8)
    assert read.reg_storage_shape == (1, 2048)
    assert (read.num_instrs, read.layout[0]) == (1, 32)
    assert mfma.logical_shape == (32, 8)
    assert mfma.reg_storage_shape == (32, 64)
    assert (mfma.num_instrs, mfma.layout[0]) == (4, 32)
    assert mfma.layout[1] == read.layout[1] == layout.component_copy_unit.value[comp].layout[1]
    assert layout.scale_packed_sel.value[operand][0] is not None
    byte_layout = _byte_fragment_layout(
        layout,
        operand,
        [
            layout.accumulator_fragment_shape_pane.value[operand],
            layout.component_block_k_storage.value[2 * operand + 1],
        ],
    )
    word_layout = layout.component_fragment_layout.value[2 * operand + 1]
    word_shape = layout.component_fragment_shape.value[2 * operand + 1]
    producer = _producer_byte_coordinates((slot_m, slot_n)[operand])
    assert word_shape[0] * word_shape[1] * 4 == len(producer)

    # Invert the LDS read layout to find each fragment word's physical
    # address. The read views a whole scale slot, which by default is this one
    # fragment, as [stripe, dword]; the fragment is its row-major reshape to the
    # dot's shape.
    view_shape = layout.component_slot_fragment_layout.value[2 * operand + 1].shape
    assert view_shape[0] * view_shape[1] == word_shape[0] * word_shape[1]
    read_bases = layout.component_slot_lds_read_layout.value[
        2 * operand + 1
    ].offset_bases
    physical_word = {
        tuple(_coordinate(read_bases, offset)): offset
        for offset in range(len(producer) // 4)
    }
    assert len(physical_word) == len(producer) // 4
    for phase in (0, 1):
        selectors = layout.scale_packed_sel.value[operand][phase]
        # Retain the K256 contract, including its nontrivial byte order.
        assert selectors == (
            [0, 2, 1, 3] if block_k == 256 else [2 * phase, 2 * phase + 1]
        )
        reg_count = 1 << len(byte_layout.reg_bases)
        assert reg_count % len(selectors) == 0
        assert 1 << len(word_layout.reg_bases) == reg_count // len(selectors)
        for warp, lane, reg in product(
            range(maybe_unwrap(layout.num_warps)), range(64), range(reg_count)
        ):
            row, group = _thread_coordinate(byte_layout, reg, lane, warp)
            word_coord = _thread_coordinate(
                word_layout, reg // len(selectors), lane, warp
            )
            flat = word_coord[0] * word_shape[1] + word_coord[1]
            view_coord = (flat // view_shape[1], flat % view_shape[1])
            byte_offset = (
                physical_word[view_coord] * 4 + selectors[reg % len(selectors)]
            )
            expected_group = group + (4 * phase if block_k == 128 else 0)
            assert producer[byte_offset] == (row, expected_group), (
                operand,
                warps,
                warp,
                lane,
                reg,
                phase,
                word_coord,
                byte_offset,
            )


@pytest.mark.parametrize("scale_k", [8, 16, 32])
@pytest.mark.parametrize("operand", [0, 1], ids=["A", "B"])
def test_wide_packed_scale_slot_fragment_layout_matches_producer(
    packed_scale_support, scale_k, operand
):
    tc = _config(
        BLOCK_N=256,
        SLOT_N=128,
        warps_per_cta=(1, 4),
        SCALE_SLOT_M=128,
        SCALE_SLOT_N=256,
        SCALE_SLOT_K=scale_k,
    )
    layout = compute_kernel_layout(tc)
    nonk = layout.component_slot_extents.value[2 * operand + 1][0]
    producer = [
        (stripe * 32 + row + half_row * 16, ku * 8 + group + half_k * 4)
        for stripe in range(nonk // 32)
        for ku in range(scale_k // 8)
        for group in range(4)
        for row in range(16)
        for half_k in range(2)
        for half_row in range(2)
    ]
    assert layout.scale_is_packed(operand)
    word_bases = layout.component_slot_lds_read_layout.value[
        2 * operand + 1
    ].offset_bases
    physical_word = {
        tuple(_coordinate(word_bases, offset)): offset
        for offset in range(len(producer) // 4)
    }
    assert len(physical_word) == len(producer) // 4
    byte_layout = _byte_fragment_layout(layout, operand, [nonk, scale_k])
    word_layout = layout.component_slot_fragment_layout.value[2 * operand + 1]
    registers = [list(basis) for basis in byte_layout.reg_bases]
    nonk_bit, k_bit = registers.index([16, 0]), registers.index([0, 4])
    retained = [bit for bit in range(len(registers)) if bit not in (nonk_bit, k_bit)]
    for warp, lane, reg in product(
        range(maybe_unwrap(layout.num_warps)), range(64), range(1 << len(registers))
    ):
        selector = ((reg >> nonk_bit) & 1) + 2 * ((reg >> k_bit) & 1)
        word_reg = sum(((reg >> bit) & 1) << pos for pos, bit in enumerate(retained))
        word_coord = _thread_coordinate(word_layout, word_reg, lane, warp)
        assert producer[physical_word[word_coord] * 4 + selector] == _thread_coordinate(
            byte_layout, reg, lane, warp
        )


@pytest.mark.parametrize(
    "changes,k,diagnostic",
    [
        ({"BLOCK_K": 64, "VGPR_PREFETCH_K": 64}, 7168, None),
        ({}, 384, "complete"),
    ],
)
def test_invalid_packed_k128_configs_are_rejected(changes, k, diagnostic):
    with pytest.raises(AssertionError, match=diagnostic):
        validate(_config(**changes), 4096, k)


class _HostView:
    """Expose constexpr fields as ordinary values when executing Python bodies."""

    def __init__(self, config):
        self.config = config

    def __getattr__(self, name):
        value = maybe_unwrap(getattr(self.config, name))
        if callable(value):
            value = cache(value)
        setattr(self, name, value)
        return value


@pytest.mark.parametrize(
    "block_k,dtype", [(128, DtypeQuant.MXFP8), (256, DtypeQuant.MXFP4)]
)
@pytest.mark.parametrize("phase", [0, 1])
def test_dot_helpers_forward_scale_phase(
    monkeypatch, packed_scale_support, block_k, dtype, phase
):
    tc = _HostView(
        _config(
            dtype,
            BLOCK_K=block_k,
            VGPR_PREFETCH_K=block_k,
        )
    )
    layout = _HostView(compute_kernel_layout(tc.config))
    fc = _HostView(tc.func_cfg)
    calls = []

    def mfma(**operands):
        selectors = [0, 2, 1, 3] if block_k == 256 else [2 * phase, 2 * phase + 1]
        assert operands["a_scale_sel"] == operands["b_scale_sel"] == selectors
        assert (operands["a"], operands["a_scale"]) == ("A", "A-scale")
        assert (operands["b"], operands["b_scale"]) == ("B", "B-scale")
        calls.append(operands)
        return operands["acc"] + 1

    monkeypatch.setattr(gl, "static_range", range)
    monkeypatch.setattr(gl.amd.cdna4, "mfma_scaled_packed", mfma, raising=False)
    monkeypatch.setattr(_mfma, "_dot", _mfma._dot.fn)
    args = (("A", "A-scale"), ("B", "B-scale"), 13, fc, tc, layout)
    assert _mfma._maybe_block_dot.fn((), (), 13, fc, tc, layout, False, phase) == 13
    assert calls == []
    assert _mfma._maybe_block_dot.fn(*args, True, phase) == 14
    assert len(calls) == 1


@pytest.mark.parametrize("block_k", [128, 256, 512])
@pytest.mark.parametrize("via_lds", [False, True])
def test_bm16_a_scales_select_k512_bytes(
    monkeypatch, packed_scale_support, block_k, via_lds
):
    tc = _config(
        BLOCK_M=16, SLOT_M=16, BLOCK_N=256, SLOT_N=128,
        BLOCK_K=block_k, VGPR_PREFETCH_K=block_k,
        warps_per_cta=(1, 4), tiles_per_warp=(1, 2),
        ALLOW_A_SCALE_VIA_LDS=via_lds, ALLOW_B_VIA_LDS=False, B_PRESHUFFLED=True,
    )
    layout = compute_kernel_layout(tc)
    assert validate(tc, 4096, 7168, layout)
    sched = compute_schedule(tc, layout, 7168)
    validate_pipeline(tc, layout, 7168, sched)
    a_copy = layout.component_copy_unit.value[1]
    b_copy = layout.component_copy_unit.value[3]
    assert a_copy.logical_shape == (16, 16)
    assert b_copy.logical_shape == (32, 8)
    assert hbm_stripe_rows(a_copy) == 16
    assert hbm_stripe_rows(b_copy) == 32
    assert layout.component_slot_span.value[1] == (1, 512 // block_k)
    assert layout.component_via_lds.value[1] == via_lds
    assert layout.component_fragment_shape.value[1] == [16, 4]

    # The packed slot has exactly one dword per lane. The byte mapping specifies
    # all four K128 instructions for the same M row.
    word_layout = layout.component_slot_fragment_layout.value[1]
    for lane in range(64):
        assert _thread_coordinate(word_layout, 0, lane, 0) == (0, lane)

    def mfma(**operands):
        assert operands["a_scale_sel"] == a_sel
        assert operands["b_scale_sel"] == b_sel
        return operands["acc"]

    monkeypatch.setattr(gl.amd.cdna4, "mfma_scaled_packed", mfma, raising=False)
    fc = _HostView(tc.func_cfg)
    layout_host = _HostView(layout)
    instrs = block_k // 128
    for phase in range(8):
        byte = phase * instrs % 4
        a_sel = list(range(byte, byte + instrs))
        if block_k == 128:
            b_sel = [2 * (phase % 2), 2 * (phase % 2) + 1]
        elif block_k == 256:
            b_sel = [0, 2, 1, 3]
        else:
            b_sel = None
        k_phase = buffered._scale_k_phase(layout, block_k, phase)
        assert k_phase == phase % (512 // block_k)
        assert _mfma._dot.fn(
            "A", "A scale", "B", "B scale", 19, fc, _HostView(tc), layout_host, k_phase
        ) == 19


@dataclass
class _Pointers:
    a_hbm_ptr: int = 0
    b_hbm_ptr: int = 0
    a_scale_hbm_ptr: int = 0
    b_scale_hbm_ptr: int = 0


@dataclass(frozen=True)
class _Payload:
    stage: int
    operand: int
    tile: int


class _ScaleWord(int):
    def to(self, _dtype):
        return self

    def __rshift__(self, amount):
        return _ScaleWord(int(self) >> amount)


@dataclass
class _Fragments:
    a_payload: tuple
    a_scale: tuple
    b_payload: tuple
    b_scale: tuple
    acc: tuple


class _CopyRecorder:
    """Scalar HBM/LDS model with distinct values for both halves of a scale word."""

    def __init__(self, tc, layout, b_step):
        self.tc = tc
        self.layout = layout
        self.depths = {
            component: tc.num_buffers(
                component.operand_index.value, component.is_scale.value
            )
            for component in COMPONENTS
        }
        self.rs = {
            component: (
                maybe_unwrap(layout.component_slot_extents)[component.index()][1]
                // maybe_unwrap(layout.component_block_k_storage)[component.index()]
                if component.is_scale.value
                else 1
            )
            for component in COMPONENTS
        }
        self.b_step = b_step
        self.addresses = defaultdict(list)
        self.reads = defaultdict(list)
        self.lds = {}
        self.dot_tiles = defaultdict(list)

    def _record(self, component, buffer, tile, pointer, offsets, soffset):
        assert offsets == tile
        operand, is_scale = component.operand_index.value, component.is_scale.value
        history = self.addresses[component, tile]
        r = self.rs[component]
        stage = len(history) * r
        expected = (
            (stage // 2) * 256
            if is_scale
            else stage * (self.b_step if component == B_PAYLOAD else 128)
        )
        address = maybe_unwrap(pointer + soffset)
        assert address == expected, (component, tile, stage, address, expected)
        history.append(address)
        if is_scale:
            even = stage // 2 * 2
            value = _ScaleWord((even + 1) | ((even + 2) << 16))
        else:
            value = _Payload(stage, operand, tile)
        if buffer is not None:
            assert buffer == stage // r % self.depths[component]
            key = component, tile, buffer
            if key in self.lds:
                assert (
                    stage - self.depths[component] * r in self.reads[component, tile]
                ), ("LDS buffer overwritten before its read", key, stage)
            self.lds[key] = value
        return value

    def buffer_load_component(
        self, component, via_lds, buffer, tile, pointer, offsets, soffset
    ):
        value = self._record(component, buffer, tile, pointer, offsets, soffset)
        if not via_lds:
            return (value,) * self._k_fragments(component)

    def _k_fragments(self, component):
        return self.rs[component]

    def _read(self, component, tile, buffer):
        r = self.rs[component]
        stage = len(self.reads[component, tile]) * r
        assert buffer == stage // r % self.depths[component]
        self.reads[component, tile].append(stage)
        return self.lds[component, tile, buffer]

    def ds_read_component(self, component, buffer, tile):
        value = self._read(component, tile, buffer)
        return (value,) * self._k_fragments(component)

    def commit_buffer_load(self):
        pass

    def wait_buffer_load_groups(self, _groups):
        pass

    def dot(self, a, b, acc, _fc, _tc, _layout, enabled, phase):
        if not enabled:
            return acc
        ap, asc = a
        bp, bsc = b
        history = self.dot_tiles[ap.tile, bp.tile]
        stage = len(history)
        assert phase == stage % 2
        assert ap.stage == bp.stage == stage
        assert (
            (int(asc) >> (phase * 16)) & 0xFFFF
            == (int(bsc) >> (phase * 16)) & 0xFFFF
            == stage + 1
        )
        history.append(stage)
        return acc + 1


def _run_scalar_pipeline(monkeypatch, tc, layout, stages, fused):
    """Execute the production driver, reads, fills, ring updates and final MFMA."""
    fc = _HostView(tc.func_cfg)
    b_step = 128 * 16 if not tc.ALLOW_B_VIA_LDS else 128
    sink = _CopyRecorder(tc, layout, b_step)
    pc = SimpleNamespace(
        tuning_cfg=tc,
        layout=layout,
        func_cfg=fc,
        lds_ptrs=sink,
        a_hbm_offs=(0, 1),
        b_hbm_offs=(0, 1),
        a_scale_hbm_offs=(0, 1),
        b_scale_hbm_offs=(0, 1),
        s_step=4,
        a_scale_stride_k=32,
        b_scale_stride_k=32,
        schedule=_HostView(compute_schedule(tc.config, layout.config, stages * 128, 0)),
    )

    def check_assumption(condition, message=""):
        assert condition, message

    with monkeypatch.context() as patch:
        patch.setattr(gl, "static_range", range)
        patch.setattr(gl, "static_assert", check_assumption)
        patch.setattr(gl, "assume", check_assumption)
        patch.setattr(gl, "zeros", lambda *_args, **_kwargs: 0)
        patch.setattr(gl, "barrier", lambda: None)
        patch.setattr(buffered, "amd_sched_barrier", lambda: None)
        patch.setattr(gl.amd.cdna4, "sched_barrier", lambda *_: None, raising=False)
        patch.setattr(buffered.tl, "range", range)
        patch.setattr(buffered, "pick_stage", lambda _: lambda _name: nullcontext())
        for name in (
            "_index",
            "_replace_fragments",
            "_rotate",
            "_rotate_buffers",
            "_init_ring",
            "_init_buffers",
            "_load_comp",
            "_buffer_load_pane",
            "_advance",
            "_ds_read_comp",
            "_ds_read_pane",
            "_step",
            "_step_live",
            "_take_operand_pairs",
            "_final_operand",
        ):
            patch.setattr(buffered, name, getattr(buffered, name).fn)
        patch.setattr(buffered, "_PipelinePointers", _Pointers)
        patch.setattr(buffered, "_PipelineRegFragments", _Fragments)
        patch.setattr(buffered, "_maybe_block_dot", sink.dot)
        ptrs, queues, regs = buffered._run_buffered_pipeline.fn(pc, _Pointers(), stages)
        final = buffered._drain_buffered_pipeline.fn(pc, ptrs, queues, regs, stages)
        if fused:
            acc = buffered._last_mfma.fn(pc, final, FUSE=True)
        else:
            acc = buffered._last_mfma.fn(pc, final)
    assert acc == (stages,) * 4
    assert set(sink.addresses) == set(product(COMPONENTS, range(2)))
    assert all(
        len(history) == stages // (2 if component.is_scale.value else 1)
        for (component, _tile), history in sink.addresses.items()
    )
    assert all(history == list(range(stages)) for history in sink.dot_tiles.values())
    assert len(sink.dot_tiles) == 4


@pytest.mark.parametrize("counts", [(2, 2, 2, 2), (3, 3, 3, 3), (4, 2, 2, 3)])
@pytest.mark.parametrize("unroll", [1, 3, 4])
@pytest.mark.parametrize("registers", [False, True])
@pytest.mark.parametrize("soff", [False, True], ids=["pointer-per-stage", "soffset"])
@pytest.mark.parametrize("fused", [False, True], ids=["ordinary-drain", "fused-drain"])
def test_pipeline_phases_and_packed_scale_addresses(
    monkeypatch, counts, unroll, registers, soff, fused
):
    tc = _HostView(
        _config(
            fused=fused,
            K_UNROLL=unroll,
            SOFF_UNROLL=soff,
            A_NUM_BUFFER=counts[0],
            B_NUM_BUFFER=counts[1],
            A_SCALE_NUM_BUFFER=counts[2],
            B_SCALE_NUM_BUFFER=counts[3],
            ALLOW_B_VIA_LDS=not registers,
            B_PRESHUFFLED=registers,
            ALLOW_A_SCALE_VIA_LDS=not registers,
            ALLOW_B_SCALE_VIA_LDS=not registers,
        )
    )
    layout = _HostView(compute_kernel_layout(tc.config))
    sizing = compute_schedule(tc.config, layout.config, 128)
    minimum_tiles = (
        maybe_unwrap(sizing.depth)
        + maybe_unwrap(sizing.peeled)
        + maybe_unwrap(sizing.unroll)
    )
    minimum = (minimum_tiles + 1) // 2 * 2
    effective_unroll = maybe_unwrap(sizing.unroll)
    # Complete K256 scale words constrain NUM_K to even values. Visit the minimum,
    # every reachable remainder, and a longer strip with additional ring wraps.
    lengths = {
        minimum + 2 * offset
        for offset in range(effective_unroll // math.gcd(2, effective_unroll))
    }
    lengths.add(minimum + 2 * effective_unroll)
    for stages in sorted(lengths):
        assert validate(tc.config, 4096, stages * 128)
        assert validate_pipeline(tc.config, layout.config, stages * 128)
        _run_scalar_pipeline(monkeypatch, tc, layout, stages, fused)


def test_unpacked_register_scale_preserves_mapping_and_contiguity():
    """Unpacked register scales only hoist register lead bases and match load width."""
    # 32-row GEMM1 tile: [16, 0] is a warp basis and [0, 4] is a reg basis.
    tc_warp16 = _config(
        DtypeQuant.MXFP4,
        fused=False,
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
        ALLOW_B_VIA_LDS=False,
        B_PRESHUFFLED=True,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_SCALE_SORTED_PRESHUFFLED=False,
        B_SCALE_PRESHUFFLED=True,
    )
    assert validate(tc_warp16, 4096, 7168)
    layout = compute_kernel_layout(tc_warp16)
    assert not layout.scale_is_packed(1)
    frag = layout.component_slot_fragment_layout.value[3]
    hbm = layout.component_hbm_offset_layout.value[3]
    assert [list(b) for b in hbm.warp_bases] == [list(b) for b in frag.warp_bases]
    assert [list(b) for b in hbm.lane_bases] == [list(b) for b in frag.lane_bases]
    assert [16, 0] in [list(b) for b in hbm.warp_bases]
    assert [16, 0] not in [list(b) for b in hbm.reg_bases]
    assert sorted(map(tuple, hbm.reg_bases)) == sorted(map(tuple, frag.reg_bases))
    assert layout.scale_reg_load_contiguity(1) == 1
    coords = {
        _thread_coordinate(hbm, reg, lane, warp)
        for warp in range(maybe_unwrap(layout.num_warps))
        for lane in range(64)
        for reg in range(1 << len(hbm.reg_bases))
    }
    assert len(coords) == hbm.shape[0] * hbm.shape[1]

    # Unpacked K512 tile: both [16, 0] and [0, 4] are register bases -> contiguity 4.
    tc_both = _config(
        DtypeQuant.MXFP4,
        BLOCK_N=256,
        BLOCK_K=512,
        VGPR_PREFETCH_K=512,
        SLOT_N=128,
        NUM_LDS_BUFFER=2,
        K_UNROLL=2,
        warps_per_cta=(1, 4),
        tiles_per_warp=(2, 2),
        ALLOW_B_VIA_LDS=False,
        B_PRESHUFFLED=True,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_SCALE_SORTED_PRESHUFFLED=False,
        B_SCALE_PRESHUFFLED=True,
    )
    assert validate(tc_both, 4096, 7168)
    layout_both = compute_kernel_layout(tc_both)
    assert not layout_both.scale_is_packed(1)
    hbm_both = layout_both.component_hbm_offset_layout.value[3]
    assert [list(b) for b in hbm_both.reg_bases[:2]] == [[16, 0], [0, 4]]
    assert layout_both.scale_reg_load_contiguity(1) == 4

    # Only [16, 0] leading -> contiguity 2.
    tc_two = _config(
        DtypeQuant.MXFP8,
        BLOCK_K=128,
        VGPR_PREFETCH_K=128,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_SCALE_SORTED_PRESHUFFLED=False,
        B_SCALE_PRESHUFFLED=False,
    )
    assert compute_kernel_layout(tc_two).scale_reg_load_contiguity(1) == 2

    # Consumer-side conversion: [128, 8] keeps hoisted [[16, 0], [0, 4]] in the
    # register ring and converts at MFMA; [128, 4] drops [0, 4] on slice and
    # needs no conversion; tiles_per_warp=1 / raw / via-LDS need none.
    assert layout_both.scale_reg_needs_convert(1)
    reg_both = layout_both.scale_reg_fragment_layout(1)
    assert [list(b) for b in reg_both.reg_bases[:2]] == [[16, 0], [0, 4]]
    assert reg_both != layout_both.component_fragment_layout.value[3]

    assert not layout.scale_reg_needs_convert(1)
    assert layout.scale_reg_fragment_layout(1) == layout.component_fragment_layout.value[3]

    tc_k128 = _config(
        DtypeQuant.MXFP8,
        BLOCK_M=128,
        BLOCK_N=256,
        BLOCK_K=128,
        VGPR_PREFETCH_K=128,
        SLOT_M=64,
        SLOT_N=128,
        NUM_LDS_BUFFER=3,
        K_UNROLL=6,
        warps_per_cta=(1, 4),
        tiles_per_warp=(4, 2),
        ALLOW_B_VIA_LDS=False,
        B_PRESHUFFLED=True,
        ALLOW_B_SCALE_VIA_LDS=False,
        A_SCALE_SORTED_PRESHUFFLED=False,
        B_SCALE_PRESHUFFLED=True,
    )
    layout_k128 = compute_kernel_layout(tc_k128)
    assert not layout_k128.scale_reg_needs_convert(1)
    assert (
        layout_k128.scale_reg_fragment_layout(1)
        == layout_k128.component_fragment_layout.value[3]
    )
