# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""LDS allocation, filling and reading for the gfx950 Gluon MoE GEMMs."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton.utils.common_utils import strip_annotate

from aiter.ops.triton._gluon_kernels.gfx950.moe._config import (
    KernelFuncConfig,
    KernelTuningConfig,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    HAS_BUFFER_LOAD_CONTIGUITY,
    HAS_BUFFER_LOAD_SOFFSET,
    HAS_BUFFER_LOAD_TO_SHARED_SOFFSET,
    require_constexpr,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import optional as _opt
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import KernelLayout
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    A_SCALE,
    B_PAYLOAD,
    B_SCALE,
)

__all__ = ["LDSManager"]


@gluon.jit
def _buffer_load_to_lds(
    lds_ptr,
    hbm_ptr,
    hbm_offs,
    cache: gl.constexpr,
    SOFF: gl.constexpr = 0,
):
    """Copy one slot of a component directly from global memory to LDS.

    ``SOFF`` is a byte offset from ``hbm_ptr`` that is uniform across the block. It rides in
    the buffer op's ``soffset`` (SGPR) field, so unlike folding it into ``hbm_offs`` it
    costs no VGPRs and no per-lane arithmetic. See ``SOFF_UNROLL`` in ``_config.py``:
    it lets one base pointer serve every step of an unrolled body.
    """
    # A zero offset is left out: plain upstream Triton takes no ``soffset`` here.
    # When plain upstream Triton runs with SOFF != 0, fold the uniform byte offset
    # into the scalar base pointer instead.
    if require_constexpr(SOFF != 0 and not HAS_BUFFER_LOAD_TO_SHARED_SOFFSET):
        elem_bytes: gl.constexpr = hbm_ptr.dtype.element_ty.primitive_bitwidth // 8
        gl.static_assert(SOFF % elem_bytes == 0)
        hbm_ptr = hbm_ptr + SOFF // elem_bytes
        eff_soff: gl.constexpr = 0
    else:
        eff_soff: gl.constexpr = SOFF
    if require_constexpr(eff_soff == 0):
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            lds_ptr, hbm_ptr, hbm_offs, cache_modifier=cache
        )
    else:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            lds_ptr, hbm_ptr, hbm_offs, cache_modifier=cache, soffset=eff_soff
        )


@gluon.jit
def _buffer_load(
    ptr, offsets, cache: gl.constexpr, SOFF: gl.constexpr, CONTIG: gl.constexpr = 1
):
    """``cdna4.buffer_load``, passing ``soffset`` and ``contiguity`` only when they matter.

    Plain upstream Triton's ``buffer_load`` takes neither keyword, and a zero offset and a
    contiguity of 1 are the defaults anyway. Without contiguity support a contiguous
    register scale is loaded one element at a time; without ``soffset`` support a
    non-zero uniform byte offset is folded into the scalar base pointer.
    """
    if require_constexpr(SOFF != 0 and not HAS_BUFFER_LOAD_SOFFSET):
        elem_bytes: gl.constexpr = ptr.dtype.element_ty.primitive_bitwidth // 8
        gl.static_assert(SOFF % elem_bytes == 0)
        ptr = ptr + SOFF // elem_bytes
        eff_soff: gl.constexpr = 0
    else:
        eff_soff: gl.constexpr = SOFF
    if require_constexpr(CONTIG > 1 and HAS_BUFFER_LOAD_CONTIGUITY):
        if require_constexpr(eff_soff == 0):
            value = gl.amd.cdna4.buffer_load(
                ptr=ptr, offsets=offsets, cache=cache, contiguity=CONTIG
            )
        else:
            value = gl.amd.cdna4.buffer_load(
                ptr=ptr,
                offsets=offsets,
                cache=cache,
                contiguity=CONTIG,
                soffset=eff_soff,
            )
    else:
        if require_constexpr(eff_soff == 0):
            value = gl.amd.cdna4.buffer_load(ptr=ptr, offsets=offsets, cache=cache)
        else:
            value = gl.amd.cdna4.buffer_load(
                ptr=ptr, offsets=offsets, cache=cache, soffset=eff_soff
            )
    return value


@gluon.jit
def _scale_fragments(scale, layout, operand: gl.constexpr):
    """Split one preshuffled scale load in registers, retaining whole packed words."""
    sk: gl.constexpr = layout.component_slot_extents[2 * operand + 1][1]
    bk: gl.constexpr = layout.component_block_k_storage[2 * operand + 1]
    unit_shape: gl.constexpr = layout.scale_copy_shape(operand)
    unit_nonk: gl.constexpr = unit_shape[0]
    unit_k: gl.constexpr = unit_shape[1]
    stage_k: gl.constexpr = max(unit_k, bk)
    q: gl.constexpr = layout.component_slot_span[2 * operand + 1][0]
    r: gl.constexpr = layout.component_slot_span[2 * operand + 1][1]
    packed: gl.constexpr = layout.scale_is_packed(operand)
    slot_nonk: gl.constexpr = layout.accumulator_fragment_shape_pane[operand]
    fragment_shape: gl.constexpr = layout.component_fragment_shape[2 * operand + 1]
    fragments = ()
    for n in gl.static_range(q):
        for k in gl.static_range(r):
            if require_constexpr(packed):
                # The scale slot is in storage order as i32, [stripe, dword], a
                # unit per 64 dwords. A slot's units are whole register and warp
                # steps, so the slice never unpacks a dword or moves it across lanes;
                # the reshape to the dot's shape moves nothing.
                if require_constexpr(q == 1 and sk == stage_k):
                    fragment = gl.reshape(scale, fragment_shape)
                else:
                    words = gl.amd.slice(
                        scale,
                        [slot_nonk // unit_nonk, unit_nonk * stage_k // 4],
                        [
                            n * slot_nonk // unit_nonk,
                            k * bk // unit_k * (unit_nonk * unit_k // 4),
                        ],
                    )
                    fragment = gl.convert_layout(
                        gl.reshape(words, fragment_shape),
                        layout.component_fragment_layout[2 * operand + 1],
                    )
            else:
                fragment = gl.amd.slice(
                    scale,
                    fragment_shape,
                    [n * slot_nonk, k * bk],
                )
            fragments += (fragment,)
    return fragments


@gluon.jit
def _alloc_comp(func_cfg, layout, component):
    op: gl.constexpr = component.operand_index
    is_scale: gl.constexpr = component.is_scale
    if require_constexpr(
        (not is_scale or func_cfg.has_scale(op))
        and layout.component_via_lds[component.index()]
    ):
        ty: gl.constexpr = gl.uint8 if is_scale else func_cfg.operand_storage_ty(op)
        shape: gl.constexpr = layout.component_storage_shape_tile[component.index()]
        shared_layout: gl.constexpr = layout.component_lds_layout[component.index()]
        lds_ptr = gl.allocate_shared_memory(ty, shape, layout=shared_layout)
    else:
        lds_ptr: gl.constexpr = None
    return lds_ptr


@aggregate
@strip_annotate
class LDSManager:
    """Owns the multi-buffered operand staging area."""

    func_cfg: KernelFuncConfig
    tuning_cfg: KernelTuningConfig
    layout: KernelLayout
    a_payload_lds_ptr: gl.shared_memory_descriptor | gl.constexpr
    a_scale_lds_ptr: gl.shared_memory_descriptor | gl.constexpr
    b_payload_lds_ptr: gl.shared_memory_descriptor | gl.constexpr
    b_scale_lds_ptr: gl.shared_memory_descriptor | gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        func_cfg,
        tuning_cfg,
        layout,
        a_payload_lds_ptr,
        a_scale_lds_ptr,
        b_payload_lds_ptr,
        b_scale_lds_ptr,
    ):
        self.func_cfg = func_cfg
        self.tuning_cfg = tuning_cfg
        self.layout = layout
        self.a_payload_lds_ptr = _opt(a_payload_lds_ptr)
        self.a_scale_lds_ptr = _opt(a_scale_lds_ptr)
        self.b_payload_lds_ptr = _opt(b_payload_lds_ptr)
        self.b_scale_lds_ptr = _opt(b_scale_lds_ptr)

    @gluon.jit
    def alloc(func_cfg, tuning_cfg, layout):
        """Static factory -- invoked as ``LDSManager.alloc(...)``, no ``self``.

        The leading axis runs over pipeline buffer *and* slot
        (``num_m_slots`` for A, ``num_n_slots`` for B), flattened as
        ``buffer_idx * num_slots + slot``: a shared allocation takes a layout of its
        own rank, so two separate leading axes are not expressible. Each slot is a
        real allocation rather than a slice of one big tile so that each one keeps the
        padded layout ``compute_efficient_padded_shared_layout`` picked *for its own
        shape* -- that is what makes the per-slot direct-to-LDS copy as coalesced and as
        wide as the whole-tile copy was.
        """
        a_payload_lds_ptr = _alloc_comp(func_cfg, layout, A_PAYLOAD)
        b_payload_lds_ptr = _alloc_comp(func_cfg, layout, B_PAYLOAD)
        a_scale_lds_ptr = _alloc_comp(func_cfg, layout, A_SCALE)
        b_scale_lds_ptr = _alloc_comp(func_cfg, layout, B_SCALE)

        return LDSManager(
            func_cfg,
            tuning_cfg,
            layout,
            a_payload_lds_ptr,
            a_scale_lds_ptr,
            b_payload_lds_ptr,
            b_scale_lds_ptr,
        )

    @gluon.jit
    def _slot_ptr(self, component, buffer_idx, slot: gl.constexpr):
        layout: gl.constexpr = self.layout
        operand: gl.constexpr = component.operand_index
        q: gl.constexpr = layout.component_slot_span[component.index()][0]
        if require_constexpr(component.is_scale):
            lds_ptr = self.a_scale_lds_ptr if operand == 0 else self.b_scale_lds_ptr
        else:
            lds_ptr = self.a_payload_lds_ptr if operand == 0 else self.b_payload_lds_ptr
        return lds_ptr.index(buffer_idx * (layout.num_slots[operand] // q) + slot // q)

    @gluon.jit
    def buffer_load_component(
        self,
        component,
        via_lds: gl.constexpr,
        buffer_idx,
        slot: gl.constexpr,
        hbm_ptr,
        hbm_offs,
        SOFF: gl.constexpr = 0,
    ):
        """Copy a slot into LDS or return its MFMA fragments in registers."""
        cfg: gl.constexpr = self.tuning_cfg
        layout: gl.constexpr = self.layout
        operand: gl.constexpr = component.operand_index
        comp: gl.constexpr = component.index()
        is_scale: gl.constexpr = component.is_scale
        if require_constexpr(is_scale):
            cache: gl.constexpr = (
                cfg.token_scale_cache_modifier
                if operand == 0
                else cfg.expert_scale_cache_modifier
            )
        else:
            cache: gl.constexpr = (
                cfg.token_cache_modifier if operand == 0 else cfg.expert_cache_modifier
            )
        if require_constexpr(via_lds):
            q: gl.constexpr = layout.component_slot_span[comp][0]
            if require_constexpr(
                not is_scale
                or (
                    self.func_cfg.has_scale(operand)
                    and layout.component_via_lds[comp]
                    and slot % q == 0
                )
            ):
                _buffer_load_to_lds(
                    self._slot_ptr(component, buffer_idx, slot),
                    hbm_ptr,
                    hbm_offs,
                    cache,
                    SOFF,
                )
        else:
            if require_constexpr(is_scale):
                gl.static_assert(self.func_cfg.has_scale(operand))
                gl.static_assert(not layout.component_via_lds[comp])
            if require_constexpr(
                is_scale and layout.component_hbm_stripe_rows(comp) > 1
            ):
                if require_constexpr(layout.scale_is_packed(operand)):
                    scale = _buffer_load(
                        hbm_ptr.to(gl.pointer_type(gl.int32)),
                        hbm_offs // 4,
                        cache,
                        SOFF,
                    )
                else:
                    contig: gl.constexpr = layout.scale_reg_load_contiguity(operand)
                    scale = _buffer_load(hbm_ptr, hbm_offs, cache, SOFF, contig)
                fragments = _scale_fragments(scale, layout, operand)
            else:
                fragments = (_buffer_load(hbm_ptr, hbm_offs, cache, SOFF),)
            return fragments

    @gluon.jit
    def ds_read_component(self, component, buffer_idx, slot: gl.constexpr):
        """Read a full LDS slot and return its MFMA fragments in slot and K order."""
        layout: gl.constexpr = self.layout
        operand: gl.constexpr = component.operand_index
        comp: gl.constexpr = component.index()
        slot_layout: gl.constexpr = layout.component_slot_fragment_layout[comp]
        read_layout: gl.constexpr = layout.component_slot_lds_read_layout[comp]
        slot_ptr = self._slot_ptr(component, buffer_idx, slot)
        if require_constexpr(read_layout is None):
            fragments = (slot_ptr.load(slot_layout),)
        else:
            ty: gl.constexpr = (
                gl.int32 if layout.read_storage_bits(comp) == 32 else gl.uint8
            )
            scale = slot_ptr.reinterpret(ty, slot_layout.shape, read_layout).load(
                slot_layout
            )
            fragments = _scale_fragments(scale, layout, operand)
        return fragments

    @gluon.jit
    def commit_buffer_load(self):
        """Close the current async-copy group at the caller's configured boundary."""
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def wait_buffer_load_groups(self, num_group: gl.constexpr):
        """Block until at most ``num_group`` commit groups remain outstanding."""
        gl.amd.cdna4.async_copy.wait_group(num_group)
