# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import (
    CopyUnit,
    MfmaUnit,
    ReadUnit,
    _build_payload_copy_unit,
    _build_scale_copy_unit,
    _project_bit_bases,
    _project_bit_shape,
    _tile_bit_bases,
    hbm_stripe_rows,
    payload_unit_lds_layout,
)


def _assert_conserves_bits(unit, elem_bits):
    total = unit.logical_shape[0] * unit.logical_shape[1] * elem_bits
    if isinstance(unit, CopyUnit):
        assert unit.hbm_storage_shape[0] * unit.hbm_storage_shape[1] == total
        if unit.lds_storage_shape is not None:
            assert unit.lds_storage_shape[0] * unit.lds_storage_shape[1] == total
        copy_width_bits, bit_bases = unit.layout
        assert 64 * copy_width_bits * unit.num_instrs == total
        assert (1 << len(bit_bases)) == total
        assert hash(unit) is not None
    else:
        assert unit.reg_storage_shape[0] * unit.reg_storage_shape[1] == total
        assert hash(unit) is not None


@pytest.mark.parametrize("elem_bits,storage_bits", [(4, 8), (8, 8), (16, 16)])
def test_preshuffled_payload_copy_unit_bit_conservation_and_projection(
    elem_bits, storage_bits
):
    u = _build_payload_copy_unit(
        slot_nonk=64,
        slot_k_bits=1024,
        elem_bits=elem_bits,
        preshuffled=True,
        via_lds=True,
        instr=(16, 16, 128),
        raw_unit_eligible=False,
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
    u = _build_payload_copy_unit(
        slot_nonk=64,
        slot_k_bits=256,
        elem_bits=16,
        preshuffled=True,
        via_lds=True,
        instr=(32, 32, 16),
        raw_unit_eligible=False,
    )
    _assert_conserves_bits(u, 16)
    assert u.logical_shape == (32, 16)
    assert u.hbm_storage_shape == (2, 4096)
    assert u.lds_storage_shape == (32, 256)
    assert hbm_stripe_rows(u) == 16
    lds = payload_unit_lds_layout([16, 64], 1, 16, preshuffled=True)
    assert lds is not None
    # Verify no duplicate bases in projected offset_bases
    bases = [tuple(b) for b in lds.offset_bases]
    assert len(bases) == len(set(bases)) == 10


@pytest.mark.parametrize("elem_bits,storage_bits", [(4, 8), (8, 8), (16, 16)])
def test_raw_payload_copy_unit_32x1024_bits(elem_bits, storage_bits):
    u = _build_payload_copy_unit(
        slot_nonk=64,
        slot_k_bits=1024,
        elem_bits=elem_bits,
        preshuffled=False,
        via_lds=True,
        instr=(16, 16, 128),
        raw_unit_eligible=True,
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
    u = _build_scale_copy_unit(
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
    u_lds = _build_scale_copy_unit(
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

    u_reg = _build_scale_copy_unit(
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
