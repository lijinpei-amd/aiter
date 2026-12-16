# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


from typing import NamedTuple

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    HAS_MFMA_SCALED_PACKED,
    MX_GROUP,
    MX_GROUP_CE,
    WARP_SIZE,
    require_constexpr,
    strip_annotate,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._packed_scale import (
    UNIT_K as SCALE_UNIT_K,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._packed_scale import (
    UNIT_NONK as SCALE_UNIT_NONK,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._packed_scale import (
    packed_scale_dot_layout,
    packed_scale_layout,
    packed_scale_lds_view_layout,
    packed_scale_sel,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    COMPONENTS,
    DtypeQuant,
    WeightGuHbmLayout,
)

__all__ = [
    "CopyUnit",
    "KernelLayout",
    "MfmaUnit",
    "ReadUnit",
    "compute_kernel_layout",
    "hbm_stripe_rows",
    "scale_shuffle_unit_shape",
    "scale_slot_extents",
]

_WEIGHT_GU_SPLIT: gl.constexpr = gl.constexpr(int(WeightGuHbmLayout.SPLIT))


@gluon.constexpr_function
def _bases_to_distributed(offset_bases, contiguity, num_warps, warp_size, shape):
    rank = len(shape)
    lg2_c = contiguity.bit_length() - 1
    lg2_nw = num_warps.bit_length() - 1
    lg2_ws = warp_size.bit_length() - 1

    i = 0
    reg = list(offset_bases[i : i + lg2_c])
    i += lg2_c
    lane = list(offset_bases[i : i + lg2_ws])
    i += lg2_ws
    warp = list(offset_bases[i : i + lg2_nw])
    i += lg2_nw
    warp = warp + [[0] * rank] * (lg2_nw - len(warp))
    reg = reg + list(offset_bases[i:])
    return gl.DistributedLinearLayout(
        reg_bases=[list(b) for b in reg],
        lane_bases=[list(b) for b in lane],
        warp_bases=[list(b) for b in warp],
        block_bases=[],
        shape=list(shape),
    )


LDS_LANE_BITS = 128
LDS_WAVE_SCALE_BITS = WARP_SIZE * 32
LDS_PAD_INTERVAL_BITS = 8192
LDS_PAD_BITS = 256
LDS_PAD_BITS_W32 = 128
PAYLOAD_HBM_TILE_NONK = 16
PAYLOAD_HBM_TILE_K_BITS = 128


class CopyUnit(NamedTuple):
    """Wave copies with bit bases in logical (non-K, K_bits) order."""

    logical_shape: tuple[int, int]
    hbm_storage_shape: tuple[int, int]
    lds_storage_shape: tuple[int, int] | None
    num_instrs: int
    layout: tuple[int, tuple[tuple[int, int], ...]]


class ReadUnit(NamedTuple):
    """Wave LDS reads with bit bases in logical (non-K, K_bits) order."""

    logical_shape: tuple[int, int]
    reg_storage_shape: tuple[int, int]
    num_instrs: int
    layout: tuple[int, tuple[tuple[int, int], ...]]


class MfmaUnit(NamedTuple):
    """Wave MFMA operands with bit bases in logical (non-K, K_bits) order."""

    logical_shape: tuple[int, int]
    reg_storage_shape: tuple[int, int]
    num_instrs: int
    layout: tuple[int, tuple[tuple[int, int], ...]]


@gluon.constexpr_function
def hbm_stripe_rows(copy_unit: CopyUnit) -> int:
    """Return the number of logical rows stored in one HBM row."""
    return copy_unit.logical_shape[0] // copy_unit.hbm_storage_shape[0]


@gluon.constexpr_function
def _component_elem_bits(func_cfg, component):
    if component.is_scale.value:
        return 8
    dtype = func_cfg.dtype_quant(component.operand_index.value)
    if dtype == DtypeQuant.MXFP4:
        return 4
    if dtype == DtypeQuant.BF16:
        return 16
    return 8


@gluon.constexpr_function
def scale_shuffle_unit_shape(block_m, operand):
    """Return the preshuffled scale unit in (non-K rows, scale columns)."""
    if operand == 0 and block_m == 16:
        return (16, 16)
    return (SCALE_UNIT_NONK, SCALE_UNIT_K)


@gluon.constexpr_function
def _ramp(lo, hi):
    out = []
    v = lo
    while v < hi:
        out.append(v)
        v *= 2
    return out


@gluon.constexpr_function
def _project_bit_shape(
    shape_bits: tuple[int, int], storage_bits: int, transpose: bool = False
) -> list[int]:
    nonk, k_bits = shape_bits
    shape = [nonk, k_bits // storage_bits]
    return shape[::-1] if transpose else shape


@gluon.constexpr_function
def _project_bit_bases(bit_bases, k_dim: int, storage_bits: int) -> list[list[int]]:
    return [
        _project_bit_shape((nonk, k), storage_bits, transpose=k_dim == 0)
        for nonk, k in bit_bases
        if k == 0 or k >= storage_bits
    ]


@gluon.constexpr_function
def _tile_bit_bases(slot_shape_bits, unit_shape_bits, unit_bit_bases):
    nonk, k_bits = slot_shape_bits
    unit_nonk, unit_k_bits = unit_shape_bits
    return [
        *unit_bit_bases,
        *((0, k) for k in _ramp(unit_k_bits, k_bits)),
        *((r, 0) for r in _ramp(unit_nonk, nonk)),
    ]


@gluon.constexpr_function
def _payload_bit_bases(nonk, k_bits, lane_nonk):
    return (
        *((0, k) for k in _ramp(1, LDS_LANE_BITS)),
        *((r, 0) for r in _ramp(1, lane_nonk)),
        *((0, k) for k in _ramp(LDS_LANE_BITS, k_bits)),
        *((r, 0) for r in _ramp(lane_nonk, nonk)),
    )


@gluon.constexpr_function
def _scale_dword_byte_bases_bits(unit_nonk):
    return ((0, 32), (0, 64)) if unit_nonk == 16 else ((16, 0), (0, 32))


@gluon.constexpr_function
def _preshuffled_scale_bit_bases(unit_nonk):
    return (
        (0, 1),
        (0, 2),
        (0, 4),
        *_scale_dword_byte_bases_bits(unit_nonk),
        *((r, 0) for r in (1, 2, 4, 8)),
        (0, 8),
        (0, 16),
    )


@gluon.constexpr_function
def _raw_scale_lane_bit_bases(nonk, k_bits):
    return (
        (0, 1),
        (0, 2),
        (0, 4),
        *((r, 0) for r in _ramp(1, nonk)),
        *((0, b) for b in _ramp(8, k_bits)),
    )


def _bit_copy_unit(rows, k_bits, stripe_rows, num_instrs, bases, via_lds=True):
    return CopyUnit(
        (rows, k_bits),
        (rows // stripe_rows, k_bits * stripe_rows),
        (rows, k_bits) if via_lds else None,
        num_instrs,
        (LDS_LANE_BITS, bases),
    )


def _raw_lds_bases(cont_k_bits, rest_bases):
    return (*((0, k) for k in _ramp(1, cont_k_bits)), *rest_bases)


# Predefined payload units in pure bit-space (rows, K_bits), named in K bytes.
PAYLOAD_COPY_LDS_PRESHUFFLED_16x64B = _bit_copy_unit(
    16, 512, PAYLOAD_HBM_TILE_NONK, 1, _payload_bit_bases(16, 512, 16)
)
PAYLOAD_COPY_LDS_PRESHUFFLED_32x32B = _bit_copy_unit(
    32, 256, PAYLOAD_HBM_TILE_NONK, 1, _payload_bit_bases(32, 256, 16)
)
PAYLOAD_COPY_LDS_RAW_32x128B = _bit_copy_unit(
    32, 1024, 1, 4, _raw_lds_bases(1024, ((1, 0), (4, 0), (16, 0), (2, 0), (8, 0)))
)
PAYLOAD_COPY_LDS_RAW_16x256B = _bit_copy_unit(
    16,
    2048,
    1,
    4,
    _raw_lds_bases(1024, ((1, 0), (0, 1024), (4, 0), (2, 0), (8, 0))),
)
PAYLOAD_COPY_LDS_RAW_16x128B = _bit_copy_unit(
    16,
    1024,
    1,
    2,
    _raw_lds_bases(512, ((1, 0), (2, 0), (0, 512), (4, 0), (8, 0))),
)
PAYLOAD_COPY_LDS_RAW_64x128B = _bit_copy_unit(
    64,
    1024,
    1,
    8,
    _raw_lds_bases(1024, ((8, 0), (16, 0), (32, 0), (1, 0), (2, 0), (4, 0))),
)
PAYLOAD_COPY_REG_16x64B = _bit_copy_unit(
    16, 512, 1, 1, _payload_bit_bases(16, 512, 16), via_lds=False
)
PAYLOAD_COPY_REG_32x32B = _bit_copy_unit(
    32, 256, 1, 1, _payload_bit_bases(32, 256, 32), via_lds=False
)
PAYLOAD_READ_16x64B = ReadUnit(
    (16, 512), (16, 512), 1, (LDS_LANE_BITS, PAYLOAD_COPY_REG_16x64B.layout[1])
)
PAYLOAD_READ_32x32B = ReadUnit(
    (32, 256), (32, 256), 1, (LDS_LANE_BITS, PAYLOAD_COPY_REG_32x32B.layout[1])
)

# Predefined preshuffled scale base units (2048-bit CDNA4 waves).
SCALE_BASE_32x8 = CopyUnit(
    (32, 8),
    (1, LDS_WAVE_SCALE_BITS),
    (1, LDS_WAVE_SCALE_BITS),
    1,
    (32, _preshuffled_scale_bit_bases(32)),
)
SCALE_BASE_16x16 = CopyUnit(
    (16, 16),
    (1, LDS_WAVE_SCALE_BITS),
    (1, LDS_WAVE_SCALE_BITS),
    1,
    (32, _preshuffled_scale_bit_bases(16)),
)


@gluon.constexpr_function
def select_payload_bit_copy_unit(
    slot_nonk, slot_k_bits, preshuffled, via_lds, instr_nonk
):
    """Select a predefined bit-space payload CopyUnit (dtype-independent)."""
    if not via_lds:
        base = PAYLOAD_COPY_REG_32x32B if instr_nonk == 32 else PAYLOAD_COPY_REG_16x64B
        if not preshuffled:
            return base
        rows, k_bits = base.logical_shape
        return CopyUnit(
            (rows, k_bits),
            (rows // PAYLOAD_HBM_TILE_NONK, k_bits * PAYLOAD_HBM_TILE_NONK),
            None,
            1,
            base.layout,
        )
    if preshuffled:
        if slot_nonk % PAYLOAD_HBM_TILE_NONK or slot_k_bits % PAYLOAD_HBM_TILE_K_BITS:
            return None
        unit = (
            PAYLOAD_COPY_LDS_PRESHUFFLED_32x32B
            if slot_k_bits == 256
            else PAYLOAD_COPY_LDS_PRESHUFFLED_16x64B
        )
        if slot_nonk % unit.logical_shape[0] or slot_k_bits % unit.logical_shape[1]:
            return None
        return unit
    if instr_nonk == 32:
        unit = PAYLOAD_COPY_LDS_RAW_64x128B
    elif slot_nonk == 16:
        unit = (
            PAYLOAD_COPY_LDS_RAW_16x128B
            if slot_k_bits == 1024
            else PAYLOAD_COPY_LDS_RAW_16x256B
        )
    else:
        unit = PAYLOAD_COPY_LDS_RAW_32x128B
    if slot_nonk % unit.logical_shape[0] or slot_k_bits % unit.logical_shape[1]:
        return None
    return unit


@gluon.constexpr_function
def select_scale_base_unit(block_m, operand, preshuffled):
    """Select the base preshuffled scale unit (SCALE_BASE_16x16 / SCALE_BASE_32x8) or None for raw."""
    if not preshuffled:
        return None
    if operand == 0 and block_m == 16:
        return SCALE_BASE_16x16
    return SCALE_BASE_32x8


@gluon.constexpr_function
def _derive_payload_copy_unit(bit_unit, elem_bits):
    rows, k_bits = bit_unit.logical_shape
    return CopyUnit(
        (rows, k_bits // elem_bits),
        bit_unit.hbm_storage_shape,
        bit_unit.lds_storage_shape,
        bit_unit.num_instrs,
        bit_unit.layout,
    )


@gluon.constexpr_function
def _derive_payload_mfma_unit(instr_nonk, instr_k, elem_bits, storage_bits):
    k_bits = instr_k * elem_bits
    lane_k_bits = min(LDS_LANE_BITS, instr_nonk * k_bits // WARP_SIZE)
    bases = (
        *((0, k) for k in _ramp(1, lane_k_bits)),
        *((r, 0) for r in _ramp(1, instr_nonk)),
        *((0, k) for k in _ramp(lane_k_bits, k_bits)),
    )
    return MfmaUnit(
        (instr_nonk, instr_k), (instr_nonk, k_bits), 1, (storage_bits, bases)
    )


@gluon.constexpr_function
def _derive_payload_read_unit(instr_nonk, elem_bits, storage_bits):
    wave = PAYLOAD_READ_32x32B if instr_nonk == 32 else PAYLOAD_READ_16x64B
    rows, k_bits = wave.logical_shape
    return ReadUnit(
        (rows, k_bits // elem_bits), (rows, k_bits), 1, (storage_bits, wave.layout[1])
    )


@gluon.constexpr_function
def _select_scale_mfma_unit(
    scale_base, instr, pane_nonk, block_k, row_half_in_warp, *, operand
):
    instr_nonk = instr[operand]
    scale_k = instr[2] // MX_GROUP
    if (
        HAS_MFMA_SCALED_PACKED.value
        and scale_base is not None
        and tuple(instr) == (16, 16, 128)
        and pane_nonk % scale_base.logical_shape[0] == 0
        and (
            scale_base.logical_shape[0] == 16
            or (not row_half_in_warp and block_k <= scale_base.logical_shape[1])
        )
    ):
        nonk, k = scale_base.logical_shape
        return MfmaUnit((nonk, k), (nonk, k * 8), 4, (32, scale_base.layout[1]))
    k_bits = scale_k * 8
    return MfmaUnit(
        (instr_nonk, scale_k),
        (instr_nonk, k_bits),
        1,
        (8, _raw_scale_lane_bit_bases(instr_nonk, k_bits)),
    )


@gluon.constexpr_function
def _select_scale_copy_unit(
    scale_base, slot_k_bits, via_lds, mfma_unit, row_half_in_warp
):
    if scale_base is not None:
        if via_lds:
            return scale_base
        cw = (
            8
            if mfma_unit.layout[0] != 32
            and scale_base.logical_shape[0] == 32
            and row_half_in_warp
            else 32
        )
        return CopyUnit(
            scale_base.logical_shape,
            scale_base.hbm_storage_shape,
            None,
            LDS_WAVE_SCALE_BITS // (WARP_SIZE * cw),
            (cw, scale_base.layout[1]),
        )
    if via_lds:
        nonk = LDS_WAVE_SCALE_BITS // slot_k_bits
        bases = (
            *((0, b) for b in _ramp(1, slot_k_bits)),
            *((r, 0) for r in _ramp(1, nonk)),
        )
        return CopyUnit(
            (nonk, slot_k_bits // 8),
            (nonk, slot_k_bits),
            (nonk, slot_k_bits),
            1,
            (32, bases),
        )
    return CopyUnit(
        mfma_unit.logical_shape, mfma_unit.reg_storage_shape, None, 1, mfma_unit.layout
    )


@gluon.constexpr_function
def _select_scale_read_unit(scale_base, mfma_unit, instr_nonk, tiles_per_warp_nk):
    if scale_base is None:
        return ReadUnit(
            mfma_unit.logical_shape, mfma_unit.reg_storage_shape, 1, mfma_unit.layout
        )
    if mfma_unit.layout[0] == 32:
        return ReadUnit(
            scale_base.logical_shape,
            scale_base.lds_storage_shape,
            1,
            (32, scale_base.layout[1]),
        )
    unit_nonk, unit_k = scale_base.logical_shape
    read_nonk = min(unit_nonk, instr_nonk * tiles_per_warp_nk)
    lane_bases = (
        (0, 1),
        (0, 2),
        (0, 4),
        *((r, 0) for r in (1, 2, 4, 8)),
        (0, 8),
        (0, 16),
    )
    rep_bases = (
        *((r, 0) for r in _ramp(16, read_nonk)),
        *((0, b) for b in _ramp(32, unit_k * 8)),
    )
    return ReadUnit(
        (read_nonk, unit_k),
        (read_nonk, unit_k * 8),
        read_nonk * unit_k // WARP_SIZE,
        (8, (*lane_bases, *rep_bases)),
    )


@gluon.constexpr_function
def _select_component_units(
    is_scale,
    idx,
    block_m,
    shape_bits,
    elem_bits,
    bits,
    preshuffled,
    via_lds,
    instr,
    warps_nk,
    tiles_per_warp_nk,
    pane_nonk,
    block_k_storage,
):
    """Select (CopyUnit, ReadUnit, MfmaUnit) first from config and base unit tables."""
    instr_nonk = instr[idx]
    if not is_scale:
        bit_copy = select_payload_bit_copy_unit(
            shape_bits[0], shape_bits[1], preshuffled, via_lds, instr_nonk
        )
        copy = _derive_payload_copy_unit(bit_copy, elem_bits)
        read = (
            _derive_payload_read_unit(instr_nonk, elem_bits, bits) if via_lds else None
        )
        mfma = _derive_payload_mfma_unit(instr_nonk, instr[2], elem_bits, bits)
        return copy, read, mfma

    scale_base = select_scale_base_unit(block_m, idx, preshuffled)
    row_half_in_warp = tiles_per_warp_nk == 1 and warps_nk > 1
    mfma = _select_scale_mfma_unit(
        scale_base, instr, pane_nonk, block_k_storage, row_half_in_warp, operand=idx
    )
    copy = _select_scale_copy_unit(
        scale_base, shape_bits[1], via_lds, mfma, row_half_in_warp
    )
    read = (
        _select_scale_read_unit(scale_base, mfma, instr_nonk, tiles_per_warp_nk)
        if via_lds
        else None
    )
    return copy, read, mfma


@gluon.constexpr_function
def _padded_slot_bytes(lds_layout, shape, elem_bytes):
    elems = shape[0] * shape[1]
    if isinstance(lds_layout, gl.PaddedSharedLayout):
        padded = elems + sum(
            (elems // interval) * pad
            for interval, pad in lds_layout.interval_padding_pairs
        )
        return padded * elem_bytes
    return elems * elem_bytes


@gluon.constexpr_function
def payload_unit_lds_layout(shape, nk_dim, storage_bits, preshuffled, instr_nonk=16):
    """Tile a predefined payload LDS unit across a slot that contains whole units."""
    nonk, k_bits = int(shape[nk_dim]), int(shape[1 - nk_dim]) * storage_bits
    bit_unit = select_payload_bit_copy_unit(
        nonk, k_bits, preshuffled, True, instr_nonk
    )
    if bit_unit is None:
        return None
    copy_unit = _derive_payload_copy_unit(bit_unit, storage_bits)
    return _payload_padded_layout(
        (nonk, k_bits), nk_dim, storage_bits, copy_unit, instr_nonk
    )


@gluon.constexpr_function
def _payload_padded_layout(shape_bits, nk_dim, storage_bits, copy_unit, instr_nonk=16):
    nonk, k_bits = shape_bits
    shape = _project_bit_shape(shape_bits, storage_bits, transpose=nk_dim == 1)
    preshuffled = hbm_stripe_rows(copy_unit) > 1
    if preshuffled:
        # A padding interval beyond the slot keeps the preshuffled bytes contiguous.
        padding = [1 << (nonk * k_bits // storage_bits).bit_length(), 16]
    else:
        pad_bits = LDS_PAD_BITS_W32 if instr_nonk == 32 else LDS_PAD_BITS
        padding = [LDS_PAD_INTERVAL_BITS // storage_bits, pad_bits // storage_bits]
    bases = _tile_bit_bases(
        shape_bits, copy_unit.lds_storage_shape, copy_unit.layout[1]
    )
    return gl.PaddedSharedLayout(
        interval_padding_pairs=[padding],
        offset_bases=_project_bit_bases(bases, 1 - nk_dim, storage_bits),
        cga_layout=[],
        shape=shape,
    )


@gluon.jit
def _gather_rows(
    rt,
    block_id,
    M_e,
    start_m,
    layout: gl.constexpr,
    BLOCK_M: gl.constexpr,
    ROW_OFFSET_SLOT: gl.constexpr,
    M_SLOT: gl.constexpr,
    HAS_GATHER: gl.constexpr,
):
    offsets_slot = (
        BLOCK_M * block_id + ROW_OFFSET_SLOT + gl.arange(0, M_SLOT, layout=layout)
    )
    live_slot = offsets_slot < M_e
    if require_constexpr(HAS_GATHER):
        rows_slot = (
            gl.load(
                rt.gather_indx + start_m + offsets_slot,
                mask=live_slot,
                other=0,
            )
            // rt.n_expts_act
        )
    else:
        rows_slot = start_m + gl.where(live_slot, offsets_slot, 0)
    return rows_slot.to(gl.int32)


@gluon.jit
def _preshuffled_stripe_offset(nonk, stripe_stride, unit_nonk: gl.constexpr):
    """Locate the contiguous stripe of K units containing a non-K coordinate."""
    return nonk // unit_nonk * stripe_stride


@gluon.constexpr_function
def _n_reduction_slot(func_cfg):
    if func_cfg.weight_gu_hbm_layout.value == WeightGuHbmLayout.SPLIT:
        return 1
    return func_cfg.activation_reduction_n()


@gluon.constexpr_function
def scale_slot_extents(tuning_cfg, operand, preshuffled):
    """Return a scale slot's non-K extent, K extent and minimum K extent."""
    tc = tuning_cfg
    slot = (tc.SLOT_M, tc.SLOT_N)[operand].value
    scale_block_k_storage = tc.BLOCK_K.value // MX_GROUP
    unit_k = (
        scale_shuffle_unit_shape(tc.BLOCK_M.value, operand)[1] if preshuffled else 1
    )
    stage_k = max(unit_k, scale_block_k_storage)
    if preshuffled:
        nonk = (tc.SCALE_SLOT_M, tc.SCALE_SLOT_N)[operand].value or slot
        return nonk, tc.SCALE_SLOT_K.value or stage_k, stage_k
    return slot, stage_k, stage_k


@gluon.constexpr_function
def _preshuffled_scale_reg_layout(copy_unit, frag):
    byte_bases = _project_bit_bases(copy_unit.layout[1], 1, 8)[:2]
    reg = [list(b) for b in frag.reg_bases]
    lead = [b for b in byte_bases if b in reg]
    return gl.DistributedLinearLayout(
        reg_bases=lead + [b for b in reg if b not in lead],
        lane_bases=[list(b) for b in frag.lane_bases],
        warp_bases=[list(b) for b in frag.warp_bases],
        block_bases=[],
        shape=list(frag.shape),
    )


@gluon.constexpr_function
def _derive_fragment_layouts(
    is_scale,
    idx,
    mfma,
    copy,
    fragment_shape,
    slot_shape,
    stage_k,
    dot_result_fragment_layout,
    payload_layout,
):
    """Derive pane/slot register layouts, fragment shape, and packed selectors from units."""
    if not is_scale:
        frag = gl.DotOperandLayout(
            operand_index=idx,
            parent=dot_result_fragment_layout,
            k_width=LDS_LANE_BITS // mfma.layout[0],
        )
        return frag, frag, fragment_shape, ()

    pane_nonk, block_k = fragment_shape
    nonk, k = slot_shape
    preshuffled = hbm_stripe_rows(copy) > 1
    unit_shape = copy.logical_shape
    phase_count = max(2, unit_shape[1] // block_k) if preshuffled else 2
    if mfma.layout[0] == 32:
        byte_bases = _project_bit_bases(mfma.layout[1], 1, 8)
        slot_frag = packed_scale_layout(
            payload_layout, nonk, k, mfma.logical_shape, byte_bases
        )
        sel = [
            packed_scale_sel(
                payload_layout,
                pane_nonk,
                block_k,
                phase * block_k % stage_k,
                mfma.logical_shape,
                byte_bases,
            )
            for phase in range(phase_count)
        ]
        frag = packed_scale_dot_layout(
            payload_layout, pane_nonk, block_k, sel[0], mfma.logical_shape, byte_bases
        )
        return frag, slot_frag, list(frag.shape), sel

    frag = gl.amd.cdna4.get_mfma_scale_layout(payload_layout, fragment_shape, MX_GROUP)
    slot_frag = (
        gl.amd.cdna4.get_mfma_scale_layout(payload_layout, [nonk, k], MX_GROUP)
        if preshuffled
        else frag
    )
    return frag, slot_frag, fragment_shape, [None] * phase_count


@gluon.constexpr_function
def _derive_slot_storage_shape(copy, shape_bits, bits, is_scale, transpose):
    """Derive a slot's storage shape from its CopyUnit."""
    nonk, k_bits = shape_bits
    stripe_rows = (
        copy.logical_shape[0] // copy.lds_storage_shape[0]
        if copy.lds_storage_shape is not None
        else (hbm_stripe_rows(copy) if is_scale else 1)
    )
    return _project_bit_shape(
        (nonk // stripe_rows, stripe_rows * k_bits), bits, transpose
    )


@gluon.constexpr_function
def _derive_lds_layout(
    copy, shape_bits, bits, idx, is_scale, instr_nonk, scale_lds_layout
):
    """Derive the shared-memory allocation layout from CopyUnit."""
    if is_scale:
        return scale_lds_layout
    if copy.lds_storage_shape is None:
        return None
    return _payload_padded_layout(shape_bits, idx, bits, copy, instr_nonk)


@gluon.constexpr_function
def _derive_hbm_offset_layout(
    copy, mfma, lds, shape, slot_frag_layout, bits, num_warps, is_scale
):
    """Derive the HBM offset layout from CopyUnit, MfmaUnit and LDS layout."""
    if copy.lds_storage_shape is None:
        if is_scale and hbm_stripe_rows(copy) > 1 and mfma.layout[0] != 32:
            return _preshuffled_scale_reg_layout(copy, slot_frag_layout)
        return slot_frag_layout

    copy_width = copy.layout[0] // bits
    if isinstance(lds, gl.PaddedSharedLayout):
        copy_bases = lds.offset_bases
    else:
        d0, d1 = shape
        wave_k = copy.lds_storage_shape[1] // bits
        copy_bases = [
            *([0, k] for k in _ramp(1, wave_k)),
            *([r, 0] for r in _ramp(1, d0)),
            *([0, k] for k in _ramp(wave_k, d1)),
        ]
    return _bases_to_distributed(copy_bases, copy_width, num_warps, WARP_SIZE, shape)


@gluon.constexpr_function
def _derive_lds_read_layout(copy, read, shape_bits, elem_bits, bits):
    """Derive the internal reinterpret layout when LDS storage differs from ReadUnit."""
    if read is None:
        return None
    if read.layout[0] != bits:
        return packed_scale_lds_view_layout(
            shape_bits[0], shape_bits[1] // bits, copy.logical_shape
        )
    if copy.logical_shape[0] != copy.lds_storage_shape[0]:
        unit_nonk, unit_k = copy.logical_shape
        bases = _tile_bit_bases(
            shape_bits, (unit_nonk, unit_k * elem_bits), copy.layout[1]
        )
        return gl.SharedLinearLayout(offset_bases=_project_bit_bases(bases, 1, bits))
    return None


@gluon.constexpr_function
def _scale_reg_load_contiguity(hbm, stripe_rows):
    reg = [list(b) for b in hbm.reg_bases]
    byte_bases = _project_bit_bases(_scale_dword_byte_bases_bits(stripe_rows), 1, 8)
    if reg[:2] == byte_bases:
        return 4
    if stripe_rows != 16 and reg[:1] == byte_bases[:1]:
        return 2
    return 1


@gluon.constexpr_function
def compute_kernel_layout(tuning_cfg, func_cfg=None):
    """Derive a tile's layouts and placements from a validated config."""
    tc = tuning_cfg
    fc = tc.func_cfg if func_cfg is None else func_cfg
    ops = (0, 1)

    BM, BN, BK = tc.BLOCK_M.value, tc.BLOCK_N.value, tc.BLOCK_K.value
    SLOT_M, SLOT_N = tc.SLOT_M.value, tc.SLOT_N.value
    instr = tc.mfma_instr_shape.value
    warps = tc.warps_per_cta.value
    tiles_per_warp = tc.tiles_per_warp.value

    scale_preshuffled = tuple(tc.preshuffled(idx, True) for idx in ops)
    scale_slot_nonk, scale_slot_k, scale_stage_k = zip(
        *(scale_slot_extents(tc, idx, scale_preshuffled[idx]) for idx in ops)
    )

    slot_nonk = (SLOT_M, SLOT_N)
    num_warps = warps[0] * warps[1]
    num_m_slots = BM // SLOT_M
    num_n_slots = BN // SLOT_N

    threads = num_warps * WARP_SIZE
    acc_vgprs_per_lane = BM * BN // threads
    accumulator_fragment_shape_pane = [SLOT_M, SLOT_N]
    dot_result_fragment_layout = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=instr,
        transposed=True,
        warps_per_cta=warps,
        tiles_per_warp=tiles_per_warp,
    )

    num_slots = (num_m_slots, num_n_slots)
    storage_dtype = tuple(fc.operand_storage_ty(idx) for idx in ops)
    storage_bits = tuple(ty.primitive_bitwidth for ty in storage_dtype)

    component_block_k_storage = []
    component_slot_extents = []
    component_slot_span = []
    component_fragment_shape = []
    component_storage_shape_slot = []
    component_storage_shape_tile = []
    component_via_lds = []
    component_present = []
    component_copy_unit = [None] * len(COMPONENTS)
    component_read_unit = [None] * len(COMPONENTS)
    component_mfma_unit = [None] * len(COMPONENTS)
    component_fragment_layout = [None] * len(COMPONENTS)
    component_slot_fragment_layout = [None] * len(COMPONENTS)
    component_slot_lds_read_layout = [None] * len(COMPONENTS)
    component_lds_layout = [None] * len(COMPONENTS)
    component_hbm_offset_layout = [None] * len(COMPONENTS)
    scale_packed_sel = [None] * len(ops)

    scale_lds_layout = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )

    for c in COMPONENTS:
        idx = c.operand_index.value
        comp = c.index()
        is_scale = c.is_scale.value
        bits = 8 if is_scale else storage_bits[idx]
        elem_bits = _component_elem_bits(fc, c)
        preshuffled = tc.preshuffled(idx, is_scale)
        present = not is_scale or fc.has_scale(idx)
        block_k_bits = (BK // MX_GROUP if is_scale else BK) * elem_bits
        block_k_storage = block_k_bits // bits
        component_block_k_storage.append(block_k_storage)
        pane_nonk = slot_nonk[idx]
        nonk = scale_slot_nonk[idx] if is_scale else pane_nonk
        slot_k_logical = scale_slot_k[idx] if is_scale else BK
        shape_bits = (nonk, slot_k_logical * elem_bits)
        slot_k_storage = shape_bits[1] // bits
        transpose = idx == 1 and not is_scale
        fragment_shape = _project_bit_shape((pane_nonk, block_k_bits), bits, transpose)

        copy_width_bits = 32 if is_scale else LDS_LANE_BITS
        copy_warps = 1 if is_scale else num_warps
        lds_ok = nonk * shape_bits[1] >= WARP_SIZE * copy_width_bits * copy_warps
        if is_scale:
            lds_ok = bool(preshuffled) or (
                lds_ok and shape_bits[1] % copy_width_bits == 0
            )
        else:
            lds_ok = (
                lds_ok
                and select_payload_bit_copy_unit(
                    nonk, shape_bits[1], preshuffled, True, instr[idx]
                )
                is not None
            )
        via_lds = bool(tc.allow_component_via_lds(c)) and lds_ok

        copy, read, mfma, hbm, read_layout = None, None, None, None, None
        lds = scale_lds_layout if is_scale else None
        shape = _project_bit_shape(shape_bits, bits, transpose)
        if is_scale:
            scale_packed_sel[idx] = [None, None]
        if present:
            copy, read, mfma = _select_component_units(
                is_scale,
                idx,
                BM,
                shape_bits,
                elem_bits,
                bits,
                preshuffled,
                via_lds,
                instr,
                warps[idx],
                tiles_per_warp[idx],
                pane_nonk,
                block_k_storage,
            )
            mfma_layout, slot_fragment_layout, fragment_shape, sel = (
                _derive_fragment_layouts(
                    is_scale,
                    idx,
                    mfma,
                    copy,
                    fragment_shape,
                    (nonk, slot_k_storage),
                    scale_stage_k[idx],
                    dot_result_fragment_layout,
                    component_fragment_layout[comp - 1] if is_scale else None,
                )
            )
            if is_scale:
                scale_packed_sel[idx] = sel
            shape = _derive_slot_storage_shape(copy, shape_bits, bits, is_scale, transpose)
            lds = _derive_lds_layout(
                copy, shape_bits, bits, idx, is_scale, instr[idx], scale_lds_layout
            )
            hbm = _derive_hbm_offset_layout(
                copy, mfma, lds, shape, slot_fragment_layout, bits, num_warps, is_scale
            )
            read_layout = _derive_lds_read_layout(
                copy, read, shape_bits, elem_bits, bits
            )
            component_fragment_layout[comp] = mfma_layout
            component_slot_fragment_layout[comp] = slot_fragment_layout
        component_copy_unit[comp] = copy
        component_read_unit[comp] = read
        component_mfma_unit[comp] = mfma
        component_lds_layout[comp] = lds
        component_slot_lds_read_layout[comp] = read_layout
        component_hbm_offset_layout[comp] = hbm
        component_slot_extents.append((nonk, slot_k_storage))
        component_slot_span.append((nonk // pane_nonk, slot_k_storage // block_k_storage))
        component_fragment_shape.append(fragment_shape)
        component_storage_shape_slot.append(shape)
        tile_slots = (BM, BN)[idx] // nonk
        buffers = tc.num_buffers(idx, is_scale)
        component_storage_shape_tile.append([buffers * tile_slots] + shape)
        component_via_lds.append(via_lds)
        component_present.append(present)

    output_n_slot = SLOT_N // _n_reduction_slot(fc)
    output_block_n = BN // fc.activation_reduction_n()
    epilogue_threads = threads
    epilogue_bias_per_thread = BN // epilogue_threads
    epilogue_inputs_via_lds = (
        epilogue_threads >= BM
        and BN % epilogue_threads == 0
        and epilogue_bias_per_thread in (1, 2, 4)
    )
    epilogue_bias_copies = 2 if epilogue_bias_per_thread == 2 else 1
    epilogue_input_lds_layout = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[0]
    )
    epilogue_gamma_buffer_load_lds_layout = None
    epilogue_bias_buffer_load_lds_layout = None
    if epilogue_inputs_via_lds:
        epilogue_gamma_buffer_load_lds_layout = gl.BlockedLayout(
            [1], [WARP_SIZE], [num_warps], [0]
        )
        epilogue_bias_buffer_load_lds_layout = gl.BlockedLayout(
            [epilogue_bias_per_thread // epilogue_bias_copies],
            [WARP_SIZE],
            [num_warps],
            [0],
        )
    gu_split = fc.weight_gu_hbm_layout.value == WeightGuHbmLayout.SPLIT
    quant_staging_rows = BM if gu_split else SLOT_M
    quant_staging_rotates = fc.output_quant.value == DtypeQuant.MXFP4 and not gu_split
    quant_staging_layout = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )

    lds_bytes = 0
    for c in COMPONENTS:
        comp = c.index()
        if component_present[comp] and component_via_lds[comp]:
            buffers, dim0, dim1 = component_storage_shape_tile[comp]
            idx = c.operand_index.value
            elem_bytes = 1 if c.is_scale.value else storage_bits[idx] // 8
            lds_bytes += buffers * dim0 * dim1 * elem_bytes

    return KernelLayout(
        {
            **locals(),
            "_BLOCK_N": BN,
            "_BLOCK_K": BK,
            "_mfma_instr_shape": list(instr),
            "_weight_gu_hbm_layout": fc.weight_gu_hbm_layout.value,
        }
    )


@aggregate
@strip_annotate
class KernelLayout:

    _BLOCK_N: gl.constexpr
    _BLOCK_K: gl.constexpr
    _mfma_instr_shape: gl.constexpr
    _weight_gu_hbm_layout: gl.constexpr
    num_warps: gl.constexpr
    num_slots: gl.constexpr
    num_m_slots: gl.constexpr
    num_n_slots: gl.constexpr
    component_via_lds: gl.constexpr
    #: Storage K extent consumed per K-loop step, in COMPONENTS order.
    component_block_k_storage: gl.constexpr
    #: Wave copy units in COMPONENTS order. Absent components use None.
    component_copy_unit: gl.constexpr
    #: Wave LDS read units in COMPONENTS order. Register copies use None.
    component_read_unit: gl.constexpr
    #: MFMA operand units in COMPONENTS order. Absent components use None.
    component_mfma_unit: gl.constexpr
    #: Storage shape of one slot, in COMPONENTS order.
    component_storage_shape_slot: gl.constexpr
    #: Buffered tile shape with a flattened buffer and slot axis, in COMPONENTS order.
    component_storage_shape_tile: gl.constexpr
    #: Distributed layouts for HBM offsets, in COMPONENTS order.
    component_hbm_offset_layout: gl.constexpr
    #: Shared-memory allocation layouts, in COMPONENTS order.
    component_lds_layout: gl.constexpr
    #: Slot (non-K, K) extents with K in storage elements, in COMPONENTS order.
    component_slot_extents: gl.constexpr
    #: Number of payload slots and K steps covered by a slot, in COMPONENTS order.
    component_slot_span: gl.constexpr
    #: Optional LDS reinterpretation layouts for a full slot, in COMPONENTS order.
    component_slot_lds_read_layout: gl.constexpr
    #: Register layouts for a full slot, in COMPONENTS order.
    component_slot_fragment_layout: gl.constexpr
    #: Register fragment shapes for one pane and K step, in COMPONENTS order.
    component_fragment_shape: gl.constexpr
    #: Register layouts for one pane and K-loop step, in COMPONENTS order.
    component_fragment_layout: gl.constexpr
    #: Packed MFMA byte selectors for each operand and K phase.
    scale_packed_sel: gl.constexpr
    acc_vgprs_per_lane: gl.constexpr
    accumulator_fragment_shape_pane: gl.constexpr
    dot_result_fragment_layout: gl.constexpr
    output_n_slot: gl.constexpr
    output_block_n: gl.constexpr
    epilogue_threads: gl.constexpr
    epilogue_inputs_via_lds: gl.constexpr
    epilogue_bias_copies: gl.constexpr
    epilogue_input_lds_layout: gl.constexpr
    epilogue_gamma_buffer_load_lds_layout: gl.constexpr
    epilogue_bias_buffer_load_lds_layout: gl.constexpr
    quant_staging_rows: gl.constexpr
    quant_staging_rotates: gl.constexpr
    quant_staging_layout: gl.constexpr
    lds_bytes: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, fields):
        list_shapes = ("_mfma_instr_shape", "accumulator_fragment_shape_pane")
        for name in type(self).__aggregate_fields__:
            value = fields[name]
            # Freeze only the outer sequence so nested shapes and selectors keep their types.
            if isinstance(value, list) and name not in list_shapes:
                value = tuple(value)
            setattr(self, name, gl.constexpr(value))

    @gluon.constexpr_function
    def grid_N(self, N):
        return N // self._BLOCK_N.value

    @gluon.constexpr_function
    def num_k_tiles(self, K):
        return K // self._BLOCK_K.value

    @gluon.constexpr_function
    def lds_padded_bytes(self, tuning_cfg):
        fc = tuning_cfg.func_cfg
        total = 0
        for c in COMPONENTS:
            comp = c.index()
            idx = c.operand_index.value
            is_scale = c.is_scale.value
            if not self.component_via_lds.value[comp] or (
                is_scale and not fc.has_scale(idx)
            ):
                continue
            tile = self.component_storage_shape_tile.value[comp]
            elem_bytes = (
                1 if is_scale else fc.operand_storage_ty(idx).primitive_bitwidth // 8
            )
            total += tile[0] * _padded_slot_bytes(
                self.component_lds_layout.value[comp],
                self.component_storage_shape_slot.value[comp],
                elem_bytes,
            )
        if self.epilogue_inputs_via_lds.value:
            if fc.applies_gammas():
                total += self.epilogue_threads.value * 4
            if fc.applies_bias():
                total += self._BLOCK_N.value * 4
        return total

    @gluon.constexpr_function
    def scale_is_packed(self, operand):
        mfma = self.component_mfma_unit.value[2 * operand + 1]
        return mfma is not None and mfma.layout[0] == 32

    # Extract values before indexing a NamedTuple in Gluon JIT code.
    @gluon.constexpr_function
    def component_hbm_stripe_rows(self, comp):
        copy = self.component_copy_unit.value[comp]
        return hbm_stripe_rows(copy) if copy is not None else 0

    @gluon.constexpr_function
    def payload_hbm_tile_k(self, func_cfg, operand):
        copy = self.component_copy_unit.value[2 * operand]
        return copy.layout[0] // func_cfg.operand_storage_ty(operand).primitive_bitwidth

    @gluon.constexpr_function
    def scale_copy_shape(self, operand):
        return self.component_copy_unit.value[2 * operand + 1].logical_shape

    @gluon.constexpr_function
    def read_storage_bits(self, comp):
        return self.component_read_unit.value[comp].layout[0]

    @gluon.constexpr_function
    def scale_reg_load_contiguity(self, idx):
        comp = 2 * idx + 1
        hbm = self.component_hbm_offset_layout.value[comp]
        return _scale_reg_load_contiguity(hbm, self.component_hbm_stripe_rows(comp))

    @gluon.constexpr_function
    def scale_reg_fragment_layout(self, idx):
        """Layout of one register-ring scale fragment before consumer conversion.

        Unpacked preshuffled scales keep load order through the register ring when
        the hoisted register bases survive the slot slice. Converting at the MFMA
        consumer keeps the load asynchronous in the producer step.
        """
        frag = self.component_fragment_layout.value[2 * idx + 1]
        hbm = self.component_hbm_offset_layout.value[2 * idx + 1]
        if (
            self.component_via_lds.value[2 * idx + 1]
            or self.scale_is_packed(idx)
            or not isinstance(hbm, gl.DistributedLinearLayout)
        ):
            return frag
        s0, s1 = frag.shape
        reg = [list(b) for b in hbm.reg_bases if b[0] < s0 and b[1] < s1]
        if reg == [list(b) for b in frag.reg_bases]:
            return frag
        return gl.DistributedLinearLayout(
            reg_bases=reg,
            lane_bases=[list(b) for b in frag.lane_bases],
            warp_bases=[list(b) for b in frag.warp_bases],
            block_bases=[],
            shape=list(frag.shape),
        )

    @gluon.constexpr_function
    def scale_reg_needs_convert(self, idx):
        """True when a register-ring scale needs layout conversion at MFMA."""
        frag = self.component_fragment_layout.value[2 * idx + 1]
        hbm = self.component_hbm_offset_layout.value[2 * idx + 1]
        if (
            self.component_via_lds.value[2 * idx + 1]
            or self.scale_is_packed(idx)
            or not isinstance(hbm, gl.DistributedLinearLayout)
        ):
            return False
        s0, s1 = frag.shape
        reg = [list(b) for b in hbm.reg_bases if b[0] < s0 and b[1] < s1]
        return reg != [list(b) for b in frag.reg_bases]

    @gluon.constexpr_function
    def result_store_layout(self, extent_m, extent_n, storage_bits):
        num_warps = self.num_warps.value
        ept = max(1, (extent_m * extent_n) // (num_warps * WARP_SIZE))
        vec = max(1, min(128 // storage_bits, extent_n, ept))
        lanes_n = max(1, min(WARP_SIZE, extent_n // vec))
        lanes_m = max(1, WARP_SIZE // lanes_n)
        warps_m = max(1, min(num_warps, extent_m // lanes_m))
        warps_n = max(1, num_warps // warps_m)
        return gl.BlockedLayout(
            size_per_thread=[1, vec],
            threads_per_warp=[lanes_m, lanes_n],
            warps_per_cta=[warps_m, warps_n],
            order=[1, 0],
        )

    @gluon.constexpr_function
    def quant_payload_storage_shape(self, rows, output_n=None):
        output_n = self.output_n_slot.value if output_n is None else output_n
        return [rows, output_n // 2]

    @gluon.constexpr_function
    def quant_scale_shape(self, rows, output_n=None):
        output_n = self.output_n_slot.value if output_n is None else output_n
        return [rows, output_n // MX_GROUP]

    @gluon.constexpr_function
    def quant_amax_lane_elems(self, extent_m=None, output_n=None):
        extent_m = (
            self.accumulator_fragment_shape_pane.value[0]
            if extent_m is None
            else extent_m
        )
        output_n = self.output_n_slot.value if output_n is None else output_n
        if self._weight_gu_hbm_layout.value == WeightGuHbmLayout.SPLIT:
            instr = self._mfma_instr_shape.value
            return max(1, min(MX_GROUP, (instr[0] * instr[1]) // WARP_SIZE))
        per_lane = (extent_m * output_n) // (self.num_warps.value * WARP_SIZE)
        return min(MX_GROUP, max(1, per_lane))

    @gluon.jit
    def n_start(self, pid_n, n_slot_idx: gl.constexpr, N):
        n_slot: gl.constexpr = self.accumulator_fragment_shape_pane[1]
        if require_constexpr(self._weight_gu_hbm_layout == _WEIGHT_GU_SPLIT):
            half_slots: gl.constexpr = self.num_n_slots // 2
            half_bn: gl.constexpr = self._BLOCK_N // 2
            pair: gl.constexpr = n_slot_idx % half_slots
            side: gl.constexpr = n_slot_idx // half_slots
            out = pid_n * half_bn + (pair * n_slot + side * (N // 2))
        else:
            out = pid_n * self._BLOCK_N + n_slot_idx * n_slot
        return out

    @gluon.jit
    def n_split_offs(self, pid_n, i, N):
        if require_constexpr(self._weight_gu_hbm_layout == _WEIGHT_GU_SPLIT):
            half_bn: gl.constexpr = self._BLOCK_N // 2
            out = pid_n * half_bn + (i // half_bn) * (N // 2) + i % half_bn
        else:
            out = pid_n * self._BLOCK_N + i
        return out

    @gluon.jit
    def _payload_slot_offsets_preshuffled(
        self,
        operand: gl.constexpr,
        pid,
        slot_idx: gl.constexpr,
        N,
        K,
        func_cfg,
        block_m,
    ):
        NONK_SLOT: gl.constexpr = self.accumulator_fragment_shape_pane[operand]
        comp: gl.constexpr = 2 * operand
        BLOCK_K_STORAGE: gl.constexpr = self.component_block_k_storage[comp]
        layout: gl.constexpr = self.component_hbm_offset_layout[comp]
        K_STORAGE: gl.constexpr = K // func_cfg.pack_divisor(operand)
        UNIT_NONK: gl.constexpr = self.component_hbm_stripe_rows(comp)
        UNIT_K: gl.constexpr = self.payload_hbm_tile_k(func_cfg, operand)
        STRIPE_STRIDE: gl.constexpr = K_STORAGE * UNIT_NONK

        layout_k: gl.constexpr = gl.SliceLayout(operand, layout)
        layout_nonk: gl.constexpr = gl.SliceLayout(1 - operand, layout)
        if require_constexpr(operand == 0):
            m0 = pid * block_m + slot_idx * NONK_SLOT
            nonk = gl.arange(0, NONK_SLOT, layout=layout_nonk)
            k = gl.arange(0, BLOCK_K_STORAGE, layout=layout_k)[None, :]
            offsets = (
                m0 * K_STORAGE
                + (
                    _preshuffled_stripe_offset(nonk, STRIPE_STRIDE, UNIT_NONK)
                    + nonk % UNIT_NONK * UNIT_K
                )[:, None]
                + (k // UNIT_K) * (UNIT_NONK * UNIT_K)
                + k % UNIT_K
            )
        else:
            n0 = self.n_start(pid, slot_idx, N)
            k = gl.arange(0, BLOCK_K_STORAGE, layout=layout_k)[:, None]
            nonk = (n0 + gl.arange(0, NONK_SLOT, layout=layout_nonk))[None, :]
            offsets = (
                _preshuffled_stripe_offset(nonk, STRIPE_STRIDE, UNIT_NONK)
                + (k // UNIT_K) * (UNIT_NONK * UNIT_K)
                + nonk % UNIT_NONK * UNIT_K
                + k % UNIT_K
            )
        return offsets

    @gluon.jit
    def _scale_stripe_offsets(
        self,
        operand: gl.constexpr,
        nonk0,
        K,
        split_extent: gl.constexpr,
        split_stride,
    ):
        comp: gl.constexpr = 2 * operand + 1
        layout: gl.constexpr = self.component_hbm_offset_layout[comp]
        UNIT_NONK: gl.constexpr = self.component_hbm_stripe_rows(comp)
        UNIT_K: gl.constexpr = self.scale_copy_shape(operand)[1]
        via_lds: gl.constexpr = self.component_via_lds[comp]
        stripe_stride = K if UNIT_NONK == MX_GROUP_CE else K // MX_GROUP_CE * UNIT_NONK
        if require_constexpr(via_lds or self.scale_is_packed(operand)):
            # Both paths return byte offsets. Each packed register element is a dword.
            storage_shape: gl.constexpr = self.component_storage_shape_slot[comp]
            elem_bytes: gl.constexpr = 1 if via_lds else 4
            stripe = gl.arange(0, storage_shape[0], layout=gl.SliceLayout(1, layout))[
                :, None
            ]
            elem = gl.arange(
                0, storage_shape[1] // elem_bytes, layout=gl.SliceLayout(0, layout)
            )[None, :]
            if require_constexpr(via_lds and not split_extent):
                base = (nonk0 // UNIT_NONK + stripe) * stripe_stride
            else:
                row = stripe * UNIT_NONK
                if require_constexpr(split_extent):
                    row = row // split_extent * split_stride + row % split_extent
                base = _preshuffled_stripe_offset(nonk0 + row, stripe_stride, UNIT_NONK)
            offsets = base + elem * elem_bytes
        else:
            nonk: gl.constexpr = self.component_slot_extents[comp][0]
            scale_slot_k: gl.constexpr = self.component_slot_extents[comp][1]
            nn = gl.arange(0, nonk, layout=gl.SliceLayout(1, layout))[:, None]
            if require_constexpr(split_extent):
                nn = nn // split_extent * split_stride + nn % split_extent
            nn += nonk0
            kk = gl.arange(0, scale_slot_k, layout=gl.SliceLayout(0, layout))[None, :]
            offsets = (
                _preshuffled_stripe_offset(nn, stripe_stride, UNIT_NONK)
                + (kk // UNIT_K) * (UNIT_NONK * UNIT_K)
                + (kk % 4) * 64
                + (nn % 16) * 4
                + ((kk % UNIT_K) // 4) * (UNIT_NONK // 16)
                + (nn % UNIT_NONK) // 16
            )
        return offsets

    @gluon.jit
    def scale_slot_offsets_preshuffled(
        self,
        operand: gl.constexpr,
        pid,
        slot_idx: gl.constexpr,
        N,
        K,
        block_m: gl.constexpr,
    ):
        NONK_SLOT: gl.constexpr = self.accumulator_fragment_shape_pane[operand]
        SCALE_SLOT_NONK: gl.constexpr = self.component_slot_extents[2 * operand + 1][0]
        SLOTS_PER_SCALE: gl.constexpr = SCALE_SLOT_NONK // NONK_SLOT
        SCALE_SLOT_IDX: gl.constexpr = slot_idx // SLOTS_PER_SCALE
        HALF_BN: gl.constexpr = self._BLOCK_N // 2
        SPLIT_EXTENT: gl.constexpr = (
            HALF_BN
            if operand == 1
            and self._weight_gu_hbm_layout == _WEIGHT_GU_SPLIT
            and SCALE_SLOT_NONK > HALF_BN
            else 0
        )
        if require_constexpr(operand == 0):
            nonk0 = pid * block_m + SCALE_SLOT_IDX * SCALE_SLOT_NONK
        else:
            nonk0 = self.n_start(pid, SCALE_SLOT_IDX * SLOTS_PER_SCALE, N)

        return self._scale_stripe_offsets(operand, nonk0, K, SPLIT_EXTENT, N // 2)

    @gluon.jit
    def _slot_offsets_raw(
        self,
        component,
        tensor,
        pid,
        slot_idx: gl.constexpr,
        N,
        block_m: gl.constexpr,
        has_gather: gl.constexpr,
        rt,
        block_id,
        M_e,
        start_m,
    ):
        operand: gl.constexpr = component.operand_index
        is_scale: gl.constexpr = component.is_scale
        comp: gl.constexpr = component.index()
        NONK_SLOT: gl.constexpr = self.accumulator_fragment_shape_pane[operand]
        BLOCK_K_STORAGE: gl.constexpr = self.component_block_k_storage[comp]
        layout: gl.constexpr = self.component_hbm_offset_layout[comp]
        if require_constexpr(operand == 1 and not is_scale):
            # B payload has its K axis first. Scales and A payload have it last.
            k = gl.arange(0, BLOCK_K_STORAGE, layout=gl.SliceLayout(1, layout))
            offsets = (
                k[:, None] * tensor.stride_k
                + (
                    self.n_start(pid, slot_idx, N)
                    + gl.arange(0, NONK_SLOT, layout=gl.SliceLayout(0, layout))
                )[None, :]
                * tensor.stride_n
            )
        else:
            if require_constexpr(operand == 0):
                rows = _gather_rows(
                    rt,
                    block_id,
                    M_e,
                    start_m,
                    gl.SliceLayout(1, layout),
                    block_m,
                    slot_idx * NONK_SLOT,
                    NONK_SLOT,
                    has_gather,
                )
                row_stride = tensor.scale_stride_m if is_scale else tensor.stride_m
            else:
                rows = self.n_start(pid, slot_idx, N) + gl.arange(
                    0, NONK_SLOT, layout=gl.SliceLayout(1, layout)
                )
                row_stride = tensor.scale_stride_n
            row_off = rows[:, None] * row_stride
            k = gl.arange(0, BLOCK_K_STORAGE, layout=gl.SliceLayout(0, layout))[None, :]
            if require_constexpr(is_scale):
                k *= tensor.scale_stride_k
            offsets = row_off + k
        return offsets

    @gluon.jit
    def component_hbm_offsets(
        self,
        component,
        tensor,
        pid,
        N,
        K,
        func_cfg,
        tuning_cfg,
        rt=None,
        block_id=None,
        M_e=None,
        start_m=None,
    ):
        """Build the source offsets for each slot index using its HBM layout."""
        operand: gl.constexpr = component.operand_index
        is_scale: gl.constexpr = component.is_scale
        comp: gl.constexpr = component.index()
        present: gl.constexpr = not is_scale or func_cfg.has_scale(operand)
        preshuffled: gl.constexpr = self.component_hbm_stripe_rows(comp) > 1
        num_slots: gl.constexpr = self.num_slots[operand] if present else 0
        offsets = () if require_constexpr(present) else None
        for slot_idx in gl.static_range(num_slots):
            if require_constexpr(not preshuffled):
                offs = self._slot_offsets_raw(
                    component,
                    tensor,
                    pid,
                    slot_idx,
                    N,
                    tuning_cfg.BLOCK_M,
                    func_cfg.has_gather,
                    rt,
                    block_id,
                    M_e,
                    start_m,
                )
            elif require_constexpr(is_scale):
                offs = self.scale_slot_offsets_preshuffled(
                    operand, pid, slot_idx, N, K, tuning_cfg.BLOCK_M
                )
            else:
                offs = self._payload_slot_offsets_preshuffled(
                    operand, pid, slot_idx, N, K, func_cfg, tuning_cfg.BLOCK_M
                )
            offsets += (offs,)
        return offsets
