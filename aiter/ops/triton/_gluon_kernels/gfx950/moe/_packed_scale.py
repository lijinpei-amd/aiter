# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Packed scales: the i32 layout of a preshuffled E8M0 scale and its MFMA byte selectors.

A preshuffled scale is a run of 256-byte units. Each unit has 64 dwords, one per
MFMA lane. Within a 16xK128 instruction, lane ``l`` supplies row ``l % 16``
and scale column ``l // 16``. In the 32xK256 unit, the dword holds two row halves
by two K128 steps, with byte ``2 * kstep + rowhalf``. In the 16xK512 A unit,
all four bytes belong to the same row, with byte ``kstep``.

Here ``k`` counts scale columns, one E8M0 byte per MX group. The i32 view has shape
``[nonk // unit_nonk, unit_nonk * k // 4]`` with the units of a stripe back to
back. :func:`packed_scale_layout` assigns dword ``l`` of each unit to lane ``l``
and makes the register and warp bases step whole units.

``gl.amd.cdna4.mfma_scaled_packed`` hands those dwords to the matrix instruction
untouched. Its lowering issues instruction ``i = non_k * num_rep_k + k`` with byte
``sel[i % len(sel)]`` of the scale tensor's register ``i // len(sel)``, and checks the
scale's shape as ``[nonk, k // len(sel)]``. :func:`packed_scale_sel` derives
``sel`` from the layouts, and :func:`packed_scale_dot_layout` gives the dot's view of
the same registers in the shape the instruction checks.

These belong beside ``get_mfma_scale_layout`` in ``gl.amd.cdna4``; they live here so
the Triton tree stays untouched.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import MX_GROUP, check

__all__ = [
    "packed_scale_dot_layout",
    "packed_scale_dot_shape",
    "packed_scale_layout",
    "packed_scale_lds_view_layout",
    "packed_scale_sel",
    "packed_scale_shape",
]

#: Non-K rows of one unit.
UNIT_NONK = 32
#: Scale columns of one unit: payload K256.
UNIT_K = 8
_SCALE_UNIT = (UNIT_NONK, UNIT_K)


@gluon.constexpr_function
def _default_unit_byte_bases(unit_shape):
    byte_bases = ([0, 4], [0, 8]) if unit_shape[0] == 16 else ([16, 0], [0, 4])
    return (*byte_bases, [1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2])


@gluon.constexpr_function
def _unit_byte_index(row, col, unit_shape, unit_byte_bases):
    """Map logical (row, col) within one unit to its linear byte index."""
    r = row % unit_shape[0]
    c = col % unit_shape[1]
    idx = 0
    for bit, basis in enumerate(unit_byte_bases):
        if (r & basis[0]) or (c & basis[1]):
            idx |= 1 << bit
    return idx


@gluon.constexpr_function
def _byte(row, col, unit_shape, unit_byte_bases):
    """Byte of scale ``(row, col)`` within its dword."""
    return _unit_byte_index(row, col, unit_shape, unit_byte_bases) & 3


@gluon.constexpr_function
def _dword(row, col, unit_shape, unit_byte_bases):
    """Dword of scale ``(row, col)`` within its unit: the lane that supplies it."""
    return _unit_byte_index(row, col, unit_shape, unit_byte_bases) >> 2


@gluon.constexpr_function
def _word(row, col, unit_shape, unit_byte_bases):
    """Packed coordinate ``[stripe, dword]`` of the dword holding scale ``(row, col)``."""
    nonk, k = unit_shape
    return [row // nonk, col // k * 64 + _dword(row, col, unit_shape, unit_byte_bases)]


@gluon.constexpr_function
def _span(bases, index):
    """The coordinate the set bits of ``index`` select from ``bases``."""
    out = [0, 0]
    for bit, basis in enumerate(bases):
        if index >> bit & 1:
            out = [out[0] ^ basis[0], out[1] ^ basis[1]]
    return out


@gluon.constexpr_function
def _unit_basis(basis, unit_shape):
    """A u8 basis that steps whole units, as a packed basis; ``None`` otherwise."""
    row, col = basis
    nonk, k = unit_shape
    if row % nonk or col % k:
        return None
    return [row // nonk, col // k * 64]


@gluon.constexpr_function
def packed_scale_shape(nonk, k, unit_shape=_SCALE_UNIT):
    """The i32 shape of a ``nonk x k`` preshuffled scale."""
    unit_nonk, unit_k = unit_shape
    check(
        nonk > 0 and k > 0 and nonk % unit_nonk == 0 and k % unit_k == 0,
        f"a packed scale holds whole {unit_nonk} x {unit_k} units, "
        f"got {nonk} x {k}",
    )
    return [nonk // unit_nonk, unit_nonk * k // 4]


@gluon.constexpr_function
def packed_scale_layout(
    dot_operand_layout, nonk, k, unit_shape=_SCALE_UNIT, unit_byte_bases=None
):
    """The i32 layout of a ``nonk x k`` preshuffled scale for ``dot_operand_layout``.

    Derived from the u8 layout the MFMA takes the scale in, over
    :func:`packed_scale_shape`. Each lane basis must name one dword bit of a unit, and
    the two bases that cross a dword's bytes must be register bases so they fold
    into the dword. Every other register and warp basis must step
    whole units. ``None`` when the u8 layout breaks any of that, e.g. when a warp basis
    is ``[16, 0]``, which puts a dword's row halves in different warps.
    """
    u8 = gl.amd.cdna4.get_mfma_scale_layout(dot_operand_layout, [nonk, k], MX_GROUP)
    unit_nonk, unit_k = unit_shape
    byte_bases = (
        _default_unit_byte_bases(unit_shape)
        if unit_byte_bases is None
        else unit_byte_bases
    )
    lane_bases = []
    for row, col in u8.lane_bases:
        if row >= unit_nonk or col >= unit_k or _byte(row, col, unit_shape, byte_bases):
            return None
        lane_bases.append([0, _dword(row, col, unit_shape, byte_bases)])
    reg_bases, folded = [], []
    for basis in u8.reg_bases:
        row, col = basis
        if (
            row < unit_nonk
            and col < unit_k
            and not _dword(row, col, unit_shape, byte_bases)
        ):
            folded.append(_byte(row, col, unit_shape, byte_bases))
            continue
        packed = _unit_basis(basis, unit_shape)
        if packed is None:
            return None
        reg_bases.append(packed)
    if sorted(folded) != [1, 2]:
        return None
    warp_bases = []
    for basis in u8.warp_bases:
        packed = [0, 0] if list(basis) == [0, 0] else _unit_basis(basis, unit_shape)
        if packed is None:
            return None
        warp_bases.append(packed)
    return gl.DistributedLinearLayout(
        reg_bases=reg_bases,
        lane_bases=lane_bases,
        warp_bases=warp_bases,
        block_bases=[],
        shape=packed_scale_shape(nonk, k, unit_shape),
    )


@gluon.constexpr_function
def packed_scale_lds_view_layout(nonk, k, unit_shape=_SCALE_UNIT):
    """The LDS view of a packed scale: :func:`packed_scale_shape`, row-major i32."""
    stripes, dwords = packed_scale_shape(nonk, k, unit_shape)
    check(
        (stripes & (stripes - 1)) == 0 and (dwords & (dwords - 1)) == 0,
        f"packed scale LDS view requires power-of-two shape, got {[stripes, dwords]}",
    )
    bases = [[0, 1 << bit] for bit in range(dwords.bit_length() - 1)]
    bases += [[1 << bit, 0] for bit in range(stripes.bit_length() - 1)]
    return gl.SharedLinearLayout(offset_bases=bases)


@gluon.constexpr_function
def packed_scale_sel(
    dot_operand_layout,
    nonk,
    k,
    k_offset=0,
    unit_shape=_SCALE_UNIT,
    unit_byte_bases=None,
):
    """Byte selectors for one ``nonk x k`` dot, or ``None`` if none exist.

    The dot reads the whole units that hold it, in :func:`packed_scale_layout`, and
    sits ``k_offset`` scale columns into them. Instruction ``i`` reads scale register ``i`` of the
    u8 layout, so it needs byte ``_byte`` of the packed register holding ``_word``.
    The lowering reads register ``i // len(sel)``, so the instructions one register
    serves must be consecutive and repeat the same bytes; otherwise, e.g. a K512 dot,
    whose consecutive instructions alternate K units, there is no selector list.
    """
    unit_nonk, unit_k = unit_shape
    byte_bases = (
        _default_unit_byte_bases(unit_shape)
        if unit_byte_bases is None
        else unit_byte_bases
    )
    check(
        nonk > 0 and nonk % unit_nonk == 0,
        f"a packed dot spans whole {unit_nonk}-row stripes, got {nonk}",
    )
    stage_k = max(k, unit_k)
    check(
        k > 0 and stage_k % k == 0 and k_offset % k == 0 and 0 <= k_offset < stage_k,
        f"invalid packed scale K slice: k={k}, k_offset={k_offset}, stage_k={stage_k}",
    )
    packed = packed_scale_layout(
        dot_operand_layout, nonk, stage_k, unit_shape, byte_bases
    )
    if packed is None:
        return None
    u8 = gl.amd.cdna4.get_mfma_scale_layout(dot_operand_layout, [nonk, k], MX_GROUP)
    held = {}
    for reg in range(1 << len(packed.reg_bases)):
        held[tuple(_span(packed.reg_bases, reg))] = reg
    regs, sel = [], []
    for i in range(1 << len(u8.reg_bases)):
        row, col = _span(u8.reg_bases, i)
        regs.append(held[tuple(_word(row, col + k_offset, unit_shape, byte_bases))])
        sel.append(_byte(row, col + k_offset, unit_shape, byte_bases))
    period = regs.count(0)
    for i in range(len(regs)):
        if regs[i] != i // period or sel[i] != sel[i % period]:
            return None
    return sel[:period]


@gluon.constexpr_function
def packed_scale_dot_shape(nonk, k, sel):
    """The shape ``mfma_scaled_packed`` checks a ``nonk x k`` dot's packed scale in."""
    return [nonk, k // len(sel)]


@gluon.constexpr_function
def packed_scale_dot_layout(
    dot_operand_layout, nonk, k, sel, unit_shape=_SCALE_UNIT, unit_byte_bases=None
):
    """:func:`packed_scale_layout` of the dot's units, reshaped to the dot's shape.

    A row-major reshape: the registers, and so the bytes ``sel`` names, do not move.
    """
    stage_k = max(k, unit_shape[1])
    packed = packed_scale_layout(
        dot_operand_layout, nonk, stage_k, unit_shape, unit_byte_bases
    )
    shape = packed_scale_dot_shape(nonk, k, sel)
    stripes, old_cols = packed_scale_shape(nonk, stage_k, unit_shape)
    check(stripes * old_cols == shape[0] * shape[1], f"{(nonk, k, sel)}")

    def reshape(bases):
        out = []
        for row, col in bases:
            flat = row * old_cols + col
            out.append([flat // shape[1], flat % shape[1]])
        return out

    return gl.DistributedLinearLayout(
        reg_bases=reshape(packed.reg_bases),
        lane_bases=reshape(packed.lane_bases),
        warp_bases=reshape(packed.warp_bases),
        block_bases=[],
        shape=shape,
    )
