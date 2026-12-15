# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe import _layout as _layout_mod
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import (
    COPY_PAYLOAD_PRESHUFFLED_LDS_UNITS,
    COPY_PAYLOAD_RAW_LDS_UNITS,
    COPY_PAYLOAD_REG_UNITS,
    COPY_SCALE_PRESHUFFLED_LDS_UNITS,
    COPY_SCALE_PRESHUFFLED_REG_UNITS,
    COPY_SCALE_RAW_LDS_UNITS,
    COPY_SCALE_RAW_REG_UNITS,
    MFMA_PAYLOAD_UNITS,
    MFMA_SCALE_PACKED_UNITS,
    MFMA_SCALE_RAW_UNITS,
    READ_PAYLOAD_UNITS,
    READ_SCALE_PACKED_UNITS,
    READ_SCALE_RAW_UNITS,
    READ_SCALE_UNPACKED_PRESHUFFLED_UNITS,
    CopyUnit,
    MfmaUnit,
    ReadUnit,
    _project_bit_bases,
    _project_bit_shape,
    _tile_bit_bases,
    compute_kernel_layout,
    hbm_stripe_rows,
    payload_unit_lds_layout,
    select_mfma_unit,
    select_payload_copy_unit,
    select_read_unit,
    select_scale_copy_unit,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._pipeline import (
    _payload_k_advance,
    _scale_k_phase,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_SCALE,
    COMPONENTS,
    DtypeQuant,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._validate import validate_kernel_config
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf


def _assert_conserves_bits(unit, elem_bits):
    total = unit.logical_shape[0] * unit.logical_shape[1] * elem_bits
    width_bits, bit_bases = unit.layout
    assert (1 << len(bit_bases)) == total
    assert all(isinstance(r, int) and isinstance(k, int) for r, k in bit_bases)
    assert hash(unit) is not None
    if isinstance(unit, CopyUnit):
        assert unit.hbm_storage_shape[0] * unit.hbm_storage_shape[1] == total
        if unit.lds_storage_shape is not None:
            assert unit.lds_storage_shape[0] * unit.lds_storage_shape[1] == total
        assert 64 * width_bits * unit.num_instrs == total
    else:
        assert unit.reg_storage_shape[0] * unit.reg_storage_shape[1] == total


def test_predefined_unit_catalogs_conserve_bits_and_are_bijective():
    catalogs = [
        (MFMA_PAYLOAD_UNITS, lambda key: key[0]),
        (MFMA_SCALE_RAW_UNITS, lambda key: 8),
        (MFMA_SCALE_PACKED_UNITS, lambda key: 8),
        (COPY_PAYLOAD_PRESHUFFLED_LDS_UNITS, lambda key: key[0]),
        (COPY_PAYLOAD_RAW_LDS_UNITS, lambda key: key),
        (COPY_PAYLOAD_REG_UNITS, lambda key: key[0]),
        (COPY_SCALE_PRESHUFFLED_LDS_UNITS, lambda key: 8),
        (COPY_SCALE_PRESHUFFLED_REG_UNITS, lambda key: 8),
        (COPY_SCALE_RAW_LDS_UNITS, lambda key: 8),
        (COPY_SCALE_RAW_REG_UNITS, lambda key: 8),
        (READ_PAYLOAD_UNITS, lambda key: key[0]),
        (READ_SCALE_PACKED_UNITS, lambda key: 8),
        (READ_SCALE_UNPACKED_PRESHUFFLED_UNITS, lambda key: 8),
        (READ_SCALE_RAW_UNITS, lambda key: 8),
    ]
    for catalog, elem_bits_fn in catalogs:
        assert catalog
        for key, unit in catalog.items():
            elem_bits = elem_bits_fn(key)
            _assert_conserves_bits(unit, elem_bits)
            nonk, k = unit.logical_shape
            k_bits = k * elem_bits
            total = nonk * k_bits
            seen = set()
            for idx in range(total):
                r = 0
                c = 0
                for bit, (br, bc) in enumerate(unit.layout[1]):
                    if (idx >> bit) & 1:
                        r ^= br
                        c ^= bc
                assert 0 <= r < nonk and 0 <= c < k_bits
                seen.add((r, c))
            assert len(seen) == total


@pytest.mark.parametrize("elem_bits,storage_bits", [(4, 8), (8, 8), (16, 16)])
def test_preshuffled_payload_copy_unit_bit_conservation_and_projection(
    elem_bits, storage_bits
):
    u = select_payload_copy_unit(
        slot_nonk=64,
        slot_k_bits=1024,
        elem_bits=elem_bits,
        preshuffled=True,
        via_lds=True,
        instr=(16, 16, 128),
        raw_unit_eligible=False,
        operand=0,
    )
    _assert_conserves_bits(u, elem_bits)
    assert u.logical_shape == (16, 512 // elem_bits)
    assert u.hbm_storage_shape == (1, 8192)
    assert u.lds_storage_shape == (16, 512)
    assert u.num_instrs == 1
    assert hbm_stripe_rows(u) == 16
    assert _project_bit_shape(u.lds_storage_shape, storage_bits, transpose=False) == [
        16,
        512 // storage_bits,
    ]
    assert _project_bit_shape(u.lds_storage_shape, storage_bits, transpose=True) == [
        512 // storage_bits,
        16,
    ]


def test_preshuffled_payload_copy_unit_below_64_bytes_k32():
    # BF16 k_bytes = 32 -> k_bits = 256, rows = 64 -> 1 wave = (32, 256) bits
    u = select_payload_copy_unit(
        slot_nonk=64,
        slot_k_bits=256,
        elem_bits=16,
        preshuffled=True,
        via_lds=True,
        instr=(32, 32, 16),
        raw_unit_eligible=False,
        operand=1,
    )
    _assert_conserves_bits(u, 16)
    assert u.logical_shape == (32, 16)
    assert u.hbm_storage_shape == (2, 4096)
    assert u.lds_storage_shape == (32, 256)
    assert hbm_stripe_rows(u) == 16
    lds = payload_unit_lds_layout([16, 64], 1, 16, preshuffled=True)
    assert lds is not None
    tiled = _tile_bit_bases((64, 256), u.lds_storage_shape, u.layout[1])
    assert _project_bit_bases(tiled, k_dim=0, storage_bits=16) == [
        [1, 0], [2, 0], [4, 0],
        [0, 1], [0, 2], [0, 4], [0, 8],
        [8, 0], [0, 16], [0, 32],
    ] == lds.offset_bases


@pytest.mark.parametrize("elem_bits,storage_bits", [(4, 8), (8, 8), (16, 16)])
def test_raw_payload_copy_unit_32x1024_bits(elem_bits, storage_bits):
    u = select_payload_copy_unit(
        slot_nonk=64,
        slot_k_bits=1024,
        elem_bits=elem_bits,
        preshuffled=False,
        via_lds=True,
        instr=(16, 16, 128),
        raw_unit_eligible=True,
        operand=0,
    )
    _assert_conserves_bits(u, elem_bits)
    assert u.logical_shape == (32, 1024 // elem_bits)
    assert u.hbm_storage_shape == (32, 1024)
    assert u.lds_storage_shape == (32, 1024)
    assert u.num_instrs == 4
    assert hbm_stripe_rows(u) == 1


@pytest.mark.parametrize(
    "block_m,operand,expected_shape,expected_stripe",
    [
        (16, 0, (16, 16), 16),
        (16, 1, (32, 8), 32),
        (32, 0, (32, 8), 32),
        (128, 1, (32, 8), 32),
    ],
)
@pytest.mark.parametrize(
    "via_lds,cw_bits,expected_instrs",
    [(True, 32, 1), (False, 32, 1), (False, 16, 2), (False, 8, 4)],
)
def test_preshuffled_scale_copy_unit_all_bm_and_contiguities(
    block_m, operand, expected_shape, expected_stripe, via_lds, cw_bits, expected_instrs
):
    u = select_scale_copy_unit(
        block_m=block_m,
        operand=operand,
        slot_k_bits=128,
        preshuffled=True,
        via_lds=via_lds,
        instr=(16, 16, 128),
        copy_width_bits=cw_bits,
    )
    _assert_conserves_bits(u, 8)
    assert u.logical_shape == expected_shape
    assert u.hbm_storage_shape == (1, 2048)
    assert u.lds_storage_shape == ((1, 2048) if via_lds else None)
    assert u.num_instrs == expected_instrs
    assert hbm_stripe_rows(u) == expected_stripe
    # Logical bit bases project cleanly to uint8 CDNA4 byte order
    u8_bases = _project_bit_bases(u.layout[1], k_dim=1, storage_bits=8)
    expected_byte_bases = (
        [[0, 4], [0, 8]] if expected_stripe == 16 else [[16, 0], [0, 4]]
    )
    assert u8_bases[:2] == expected_byte_bases
    assert u8_bases[2:] == [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]]


@pytest.mark.parametrize(
    "k_bits,expected_shape", [(32, (64, 4)), (64, (32, 8)), (128, (16, 16))]
)
def test_raw_scale_copy_unit_via_lds_and_reg(k_bits, expected_shape):
    u_lds = select_scale_copy_unit(
        block_m=64,
        operand=0,
        slot_k_bits=k_bits,
        preshuffled=False,
        via_lds=True,
        instr=(16, 16, 128),
        copy_width_bits=32,
    )
    _assert_conserves_bits(u_lds, 8)
    assert u_lds.logical_shape == expected_shape
    assert u_lds.hbm_storage_shape == (expected_shape[0], k_bits)
    assert u_lds.lds_storage_shape == (expected_shape[0], k_bits)
    assert u_lds.num_instrs == 1
    assert hbm_stripe_rows(u_lds) == 1

    u_reg = select_scale_copy_unit(
        block_m=16,
        operand=0,
        slot_k_bits=k_bits,
        preshuffled=False,
        via_lds=False,
        instr=(16, 16, 128),
        copy_width_bits=8,
    )
    _assert_conserves_bits(u_reg, 8)
    assert u_reg.logical_shape == (16, 4)
    assert u_reg.hbm_storage_shape == (16, 32)
    assert u_reg.lds_storage_shape is None
    assert u_reg.num_instrs == 1
    assert hbm_stripe_rows(u_reg) == 1


@pytest.mark.parametrize("operand,nonk", [(0, 16), (1, 32)])
def test_units_use_the_operand_instruction_width(operand, nonk):
    # Unequal instruction widths distinguish A from B without compiling a kernel.
    instr = (16, 32, 64)
    copy = select_payload_copy_unit(
        64, 1024, 4, False, False, instr, raw_unit_eligible=False, operand=operand
    )
    assert copy.logical_shape == (nonk, 2048 // nonk)
    mfma = select_mfma_unit(False, instr, 4, 8, operand=operand)
    assert mfma.logical_shape == (nonk, 64)

    payload_lds = select_payload_copy_unit(
        64, 1024, 4, True, True, instr, raw_unit_eligible=False, operand=operand
    )
    read = select_read_unit(
        False, True, payload_lds, mfma, instr, 4, 8, 1, operand=operand
    )
    assert read.logical_shape == (nonk, 2048 // nonk)

    scale_mfma = select_mfma_unit(True, instr, 8, 8, operand=operand)
    scale_lds = select_scale_copy_unit(64, operand, 64, False, True, instr, 32)
    read = select_read_unit(
        True, False, scale_lds, scale_mfma, instr, 8, 8, 1, operand=operand
    )
    assert read.logical_shape == (nonk, 2)
    scale_preshuffled = select_scale_copy_unit(64, operand, 64, True, True, instr, 32)
    read = select_read_unit(
        True, True, scale_preshuffled, scale_mfma, instr, 8, 8, 1, operand=operand
    )
    assert read.logical_shape == (nonk, 8)


def _layout(
    block_m=64,
    preshuffled=False,
    dq_a=DtypeQuant.MXFP4,
    dq_b=DtypeQuant.MXFP4,
    via_lds=True,
    **overrides,
):
    instr = (16, 16, 32 if dq_a == DtypeQuant.BF16 else 128)
    cfg = conf._default_launch_config(
        block_m, 4096, 7168, dq_a, dq_b, False, False, preshuffled
    )
    cfg.update(
        BLOCK_M=block_m,
        BLOCK_N=64,
        SLOT_M=block_m,
        SLOT_N=64,
        BLOCK_K=256,
        VGPR_PREFETCH_K=256,
        SCALE_SLOT_M=None,
        SCALE_SLOT_N=None,
        SCALE_SLOT_K=None,
        mfma_instr_shape=instr,
        warps_per_cta=(1, 2),
        tiles_per_warp=(min(block_m // 16, 2), 2),
        A_PAYLOAD_SORTED_PRESHUFFLED=preshuffled,
        B_PRESHUFFLED=preshuffled,
        A_SCALE_SORTED_PRESHUFFLED=preshuffled,
        B_SCALE_PRESHUFFLED=preshuffled,
        ALLOW_A_VIA_LDS=via_lds,
        ALLOW_B_VIA_LDS=via_lds or not preshuffled,
        ALLOW_A_SCALE_VIA_LDS=via_lds,
        ALLOW_B_SCALE_VIA_LDS=via_lds,
    )
    cfg.update(overrides)
    tc = conf._probe_tuning_config(cfg, dq_a, dq_b)
    validate_kernel_config(tc)
    return compute_kernel_layout(tc)


def test_kernel_layout_exposes_component_units():
    layout = _layout()
    assert len(layout.component_copy_unit.value) == len(COMPONENTS)
    assert len(layout.component_read_unit.value) == len(COMPONENTS)
    assert len(layout.component_mfma_unit.value) == len(COMPONENTS)
    assert len(layout.component_slot_lds_read_layout.value) == len(COMPONENTS)
    assert not hasattr(layout, "component_hbm_unit_shape")
    assert not hasattr(layout, "component_slot_lds_view_layout")
    assert not hasattr(_layout_mod, "hbm_unit_shape")


@pytest.mark.parametrize("via_lds", [False, True], ids=["registers", "lds"])
@pytest.mark.parametrize(
    "block_m,block_k,scale_sel",
    [
        (64, 128, ((0, 1), (2, 3))),
        (64, 256, ((0, 2, 1, 3), (0, 2, 1, 3))),
        (16, 128, ((0,), (1,), (2,), (3,))),
        (16, 256, ((0, 1), (2, 3))),
        (16, 512, ((0, 1, 2, 3), (0, 1, 2, 3))),
    ],
)
def test_packed_scale_units(monkeypatch, via_lds, block_m, block_k, scale_sel):
    monkeypatch.setattr(_layout_mod, "HAS_MFMA_SCALED_PACKED", gl.constexpr(True))
    layout = _layout(
        block_m,
        preshuffled=True,
        via_lds=via_lds,
        BLOCK_K=block_k,
        VGPR_PREFETCH_K=block_k,
    )
    assert layout.scale_is_packed(0)
    comp = A_SCALE.index()
    copy = layout.component_copy_unit.value[comp]
    read = layout.component_read_unit.value[comp]
    mfma = layout.component_mfma_unit.value[comp]
    logical_shape = (16, 16) if block_m == 16 else (32, 8)

    assert copy.logical_shape == mfma.logical_shape == logical_shape
    _assert_conserves_bits(copy, 8)
    _assert_conserves_bits(mfma, 8)
    assert copy.hbm_storage_shape == (1, 2048)
    assert (copy.num_instrs, copy.layout[0]) == (1, 32)
    assert mfma is MFMA_SCALE_PACKED_UNITS[logical_shape]
    assert mfma.reg_storage_shape == ((16, 128) if block_m == 16 else (32, 64))
    assert (mfma.num_instrs, mfma.layout[0]) == (4, 32)
    assert tuple(tuple(p) for p in layout.scale_packed_sel.value[0]) == scale_sel
    if via_lds:
        _assert_conserves_bits(read, 8)
        assert read is READ_SCALE_PACKED_UNITS[logical_shape]
        assert read.logical_shape == logical_shape
        assert read.reg_storage_shape == copy.lds_storage_shape == (1, 2048)
        assert (read.num_instrs, read.layout[0]) == (1, 32)
    else:
        assert read is copy.lds_storage_shape is None


@pytest.mark.parametrize("block_m", [16, 32, 64, 128])
@pytest.mark.parametrize("preshuffled", [False, True])
@pytest.mark.parametrize("via_lds", [False, True])
@pytest.mark.parametrize(
    "dq_a,dq_b",
    [
        (DtypeQuant.MXFP4, DtypeQuant.MXFP4),
        (DtypeQuant.MXFP8, DtypeQuant.MXFP4),
        (DtypeQuant.MXFP8, DtypeQuant.MXFP8),
        (DtypeQuant.FP8_E4M3, DtypeQuant.FP8_E4M3),
        (DtypeQuant.BF16, DtypeQuant.BF16),
    ],
)
def test_component_units_conserve_bits(block_m, preshuffled, via_lds, dq_a, dq_b):
    layout = _layout(block_m, preshuffled, dq_a, dq_b, via_lds)
    for comp in range(len(COMPONENTS)):
        copy = layout.component_copy_unit.value[comp]
        read = layout.component_read_unit.value[comp]
        mfma = layout.component_mfma_unit.value[comp]
        dq = (dq_a, dq_b)[comp // 2]
        if comp % 2 and dq in (DtypeQuant.BF16, DtypeQuant.FP8_E4M3):
            assert copy is read is mfma is None
            continue
        assert isinstance(copy, CopyUnit)
        assert isinstance(mfma, MfmaUnit)
        elem_bits = (
            8
            if comp % 2
            else {
                DtypeQuant.MXFP4: 4,
                DtypeQuant.MXFP8: 8,
                DtypeQuant.FP8_E4M3: 8,
                DtypeQuant.BF16: 16,
            }[dq]
        )
        _assert_conserves_bits(copy, elem_bits)
        _assert_conserves_bits(mfma, elem_bits)
        assert layout.component_fragment_layout.value[comp] is not None
        if layout.component_via_lds.value[comp]:
            assert isinstance(read, ReadUnit)
            _assert_conserves_bits(read, elem_bits)
            assert layout.component_slot_fragment_layout.value[comp] is not None
            hbm = layout.component_hbm_offset_layout.value[comp]
            assert isinstance(hbm, gl.DistributedLinearLayout)
            assert len(hbm.lane_bases) == 6
            assert len(hbm.warp_bases) == layout.num_warps.value.bit_length() - 1
        else:
            assert read is None


def test_scale_lds_copy_distributes_warps_across_k_units_when_stripes_lt_warps():
    layout = _layout(
        64,
        preshuffled=True,
        via_lds=True,
        BLOCK_K=512,
        VGPR_PREFETCH_K=512,
        warps_per_cta=(2, 2),
        tiles_per_warp=(2, 1),
    )
    comp = A_SCALE.index()
    assert layout.component_via_lds.value[comp]
    assert layout.component_storage_shape_slot.value[comp] == [2, 512]
    hbm = layout.component_hbm_offset_layout.value[comp]
    assert isinstance(hbm, gl.DistributedLinearLayout)
    assert hbm.reg_bases == [[0, 1], [0, 2]]
    assert hbm.warp_bases == [[1, 0], [0, 256]]


@pytest.mark.parametrize(
    "dtype,instr_k", [(DtypeQuant.MXFP4, 64), (DtypeQuant.BF16, 16)]
)
def test_32_wide_mfma_units(dtype, instr_k):
    layout = _layout(
        dq_a=dtype,
        dq_b=dtype,
        mfma_instr_shape=(32, 32, instr_k),
        tiles_per_warp=(1, 1),
    )
    assert layout.component_mfma_unit.value[0].logical_shape == (32, instr_k)
    assert layout.component_read_unit.value[0].reg_storage_shape == (32, 256)
    if dtype == DtypeQuant.MXFP4:
        assert layout.component_mfma_unit.value[3].logical_shape == (32, 2)
        assert layout.component_read_unit.value[3].num_instrs == 1


def test_raw_register_scale_contiguity():
    layout = _layout(BLOCK_K=128, VGPR_PREFETCH_K=128, ALLOW_B_SCALE_VIA_LDS=False)
    unit = layout.component_copy_unit.value[3]
    assert unit.logical_shape == (16, 4)
    assert hbm_stripe_rows(unit) == 1
    assert layout.scale_reg_load_contiguity(1) == 2


def test_preshuffled_register_scale_keeps_whole_stripe():
    layout = _layout(16, preshuffled=True, via_lds=False, tiles_per_warp=(1, 1))
    unit = layout.component_copy_unit.value[3]
    assert unit.logical_shape == (32, 8)
    assert unit.hbm_storage_shape == (1, 2048)
    assert hbm_stripe_rows(unit) == 32
    assert (unit.num_instrs, unit.layout[0]) == (4, 8)
    assert layout.component_storage_shape_slot.value[3] == [2, 256]
    assert layout.scale_reg_load_contiguity(1) == 1


@pytest.mark.parametrize("preshuffled,stripe_rows", [(False, 1), (True, 16)])
def test_payload_k_advance(preshuffled, stripe_rows):
    layout = _layout(preshuffled=preshuffled)
    unit = layout.component_copy_unit.value[2]
    if not preshuffled:
        assert unit.logical_shape[0] == 32
    assert hbm_stripe_rows(unit) == stripe_rows
    assert _payload_k_advance(layout, 1) == stripe_rows * 128


def test_raw_scale_phase_at_k512():
    layout = _layout(BLOCK_K=512, VGPR_PREFETCH_K=512)
    unit = layout.component_copy_unit.value[1]
    assert unit.logical_shape == (16, 16)
    assert hbm_stripe_rows(unit) == 1
    # This also checks that the phase helper uses the stripe, even when the
    # raw scale has the same shape as a BM16 preshuffled A scale.
    assert _scale_k_phase(layout, 128, 3) == 1
    assert _scale_k_phase(layout, 512, 3) == 0


@pytest.mark.parametrize("block_k,phases", [(128, [0, 1, 2, 3]), (256, [0, 1, 0, 1])])
def test_bm16_preshuffled_scale_phases(block_k, phases):
    layout = _layout(16, preshuffled=True, BLOCK_K=block_k, VGPR_PREFETCH_K=block_k)
    unit = layout.component_copy_unit.value[1]
    assert unit.logical_shape == (16, 16)
    assert hbm_stripe_rows(unit) == 16
    assert [_scale_k_phase(layout, block_k, step) for step in range(4)] == phases
