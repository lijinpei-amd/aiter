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
    Component,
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
    """Split one shuffled scale load in registers, retaining whole packed words."""
    sk: gl.constexpr = layout.scale_slot_k(operand)
    bk: gl.constexpr = layout.scale_block_k
    # A step's whole units, 8 scale columns (K256) each.
    stage_k: gl.constexpr = max(8, bk)
    q: gl.constexpr = layout.scale_slot_span[operand][0]
    r: gl.constexpr = layout.scale_slot_span[operand][1]
    packed: gl.constexpr = layout.scale_packed_ok(operand)
    fragments = ()
    for n in gl.static_range(q):
        for k in gl.static_range(r):
            if require_constexpr(packed):
                # The scale slot is in storage order as i32, [stripe, dword], a
                # unit per 64 dwords. A slot's units are whole register and warp
                # steps, so the slice never unpacks a dword or moves it across lanes;
                # the reshape to the dot's shape moves nothing.
                if require_constexpr(q == 1 and sk == stage_k):
                    fragment = gl.reshape(
                        scale, layout.fragment_shape_slot(operand, True)
                    )
                else:
                    words = gl.amd.slice(
                        scale,
                        [layout.slot_nonk(operand) // 32, 32 * stage_k // 4],
                        [n * layout.slot_nonk(operand) // 32, k * bk // 8 * 64],
                    )
                    fragment = gl.convert_layout(
                        gl.reshape(words, layout.fragment_shape_slot(operand, True)),
                        layout.fragment_layout(operand, True),
                    )
            else:
                fragment = gl.amd.slice(
                    scale,
                    layout.fragment_shape_slot(operand, True),
                    [n * layout.slot_nonk(operand), k * bk],
                )
            fragments += (fragment,)
    return fragments


@gluon.jit
def _alloc_comp(func_cfg, layout, component, A_SCALE_SLAB_TILES: gl.constexpr = 0):
    op: gl.constexpr = component.operand_index
    is_scale: gl.constexpr = component.is_scale
    if require_constexpr(
        (not is_scale or func_cfg.has_scale(op))
        and layout.component_via_lds(component)
    ):
        ty: gl.constexpr = gl.uint8 if is_scale else func_cfg.operand_storage_ty(op)
        if require_constexpr(op == 0 and is_scale and A_SCALE_SLAB_TILES > 0):
            shape: gl.constexpr = layout.a_scale_slab_shape_tile(A_SCALE_SLAB_TILES)
        else:
            shape: gl.constexpr = layout.shape_tile(op, is_scale)
        lds_ptr = gl.allocate_shared_memory(
            ty, shape, layout=layout.lds_layout(op, is_scale)
        )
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
    def alloc(func_cfg, tuning_cfg, layout, A_SCALE_SLAB_TILES: gl.constexpr = 0):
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
        a_scale_lds_ptr = _alloc_comp(func_cfg, layout, A_SCALE, A_SCALE_SLAB_TILES)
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
    def buffer_load_payload(
        self,
        operand: gl.constexpr,
        VIA_LDS: gl.constexpr,
        BUFFER_LOAD_IDX,
        slot: gl.constexpr,
        hbm_ptr,
        hbm_offs,
        SOFF: gl.constexpr = 0,
    ):
        """Load one slot of the A (0) or B (1) payload into LDS or registers.

        The register path returns the complete BLOCK_K stage as one fragment; its
        offsets must already use the operand fragment layout. The caller owns
        the register ring, so this path never writes the LDS staging allocation.

        Gathered A rows are clamped modulo the expert's token count. No load
        mask is needed: the output store mask drops the padded rows.
        """
        cfg: gl.constexpr = self.tuning_cfg
        layout: gl.constexpr = self.layout
        cache: gl.constexpr = (
            cfg.token_cache_modifier if operand == 0 else cfg.expert_cache_modifier
        )
        if require_constexpr(VIA_LDS):
            if require_constexpr(operand == 0):
                lds_ptr = self.a_payload_lds_ptr
            else:
                lds_ptr = self.b_payload_lds_ptr
            _buffer_load_to_lds(
                lds_ptr.index(BUFFER_LOAD_IDX * layout.num_slots(operand) + slot),
                hbm_ptr,
                hbm_offs,
                cache,
                SOFF,
            )
        else:
            payload = _buffer_load(hbm_ptr, hbm_offs, cache, SOFF)
            return (payload,)

    @gluon.jit
    def buffer_load_scale(
        self,
        operand: gl.constexpr,
        VIA_LDS: gl.constexpr,
        BUFFER_LOAD_IDX,
        slot: gl.constexpr,
        hbm_ptr,
        hbm_offs,
        SOFF: gl.constexpr = 0,
    ):
        """Load one slot of a scale, covering one or more whole K steps."""
        cfg: gl.constexpr = self.tuning_cfg
        layout: gl.constexpr = self.layout
        cache: gl.constexpr = (
            cfg.token_scale_cache_modifier
            if operand == 0
            else cfg.expert_scale_cache_modifier
        )
        q: gl.constexpr = layout.scale_slot_span[operand][0]
        if require_constexpr(VIA_LDS):
            if require_constexpr(
                self.func_cfg.has_scale(operand)
                and layout.component_via_lds(Component(operand, True))
                and slot % q == 0
            ):
                if require_constexpr(operand == 0):
                    lds_ptr = self.a_scale_lds_ptr
                else:
                    lds_ptr = self.b_scale_lds_ptr
                _buffer_load_to_lds(
                    lds_ptr.index(
                        BUFFER_LOAD_IDX * (layout.num_slots(operand) // q) + slot // q
                    ),
                    hbm_ptr,
                    hbm_offs,
                    cache,
                    SOFF,
                )
        else:
            gl.static_assert(self.func_cfg.has_scale(operand))
            gl.static_assert(layout.component_in_reg(Component(operand, True)))
            if require_constexpr(cfg.preshuffled(operand, True)):
                if require_constexpr(layout.scale_packed_ok(operand)):
                    scale = _buffer_load(
                        hbm_ptr.to(gl.pointer_type(gl.int32)), hbm_offs // 4, cache, SOFF
                    )
                else:
                    contig: gl.constexpr = layout.scale_reg_load_contiguity(operand)
                    scale = _buffer_load(hbm_ptr, hbm_offs, cache, SOFF, contig)
                fragments = _scale_fragments(scale, layout, operand)
            else:
                scale = _buffer_load(hbm_ptr, hbm_offs, cache, SOFF)
                fragments = (scale,)
            return fragments

    @gluon.jit
    def load_a_scale_slab(self, hbm_ptr, hbm_offs):
        """Load the A-scale slab into registers. ``hbm_offs`` is the offsets and the
        optional mask that ``KernelLayout.scale_hbm_offsets`` gives for the slab."""
        if require_constexpr(len(hbm_offs) > 1):
            mask = hbm_offs[1]
        else:
            mask: gl.constexpr = None
        return gl.amd.cdna4.buffer_load(
            ptr=hbm_ptr,
            offsets=hbm_offs[0],
            mask=mask,
            cache=self.tuning_cfg.token_scale_cache_modifier,
        )

    @gluon.jit
    def store_a_scale_slab(self, slab):
        """Write the A-scale slab to LDS. A K step then DS-reads K tile ``t`` of slot
        ``s`` through ``ds_read_scale(0, t, s)``, as from a ring buffer."""
        view: gl.constexpr = self.layout.a_scale_slab_lds_view_layout(slab.shape[1])
        self.a_scale_lds_ptr.reinterpret(gl.uint8, slab.shape, view).store(slab)

    @gluon.jit
    def ds_read_scale(self, operand: gl.constexpr, SCALE_READ_IDX, slot: gl.constexpr):
        """Read each scale slot once and retain all of its consumer fragments."""
        cfg: gl.constexpr = self.tuning_cfg
        layout: gl.constexpr = self.layout
        if require_constexpr(operand == 0):
            lds_ptr = self.a_scale_lds_ptr
        else:
            lds_ptr = self.b_scale_lds_ptr
        if require_constexpr(cfg.preshuffled(operand, True)):
            q: gl.constexpr = layout.scale_slot_span[operand][0]
            scale_ptr = lds_ptr.index(
                SCALE_READ_IDX * (layout.num_slots(operand) // q) + slot // q
            )
            scale = scale_ptr.reinterpret(
                layout.scale_fragment_dtype(operand),
                layout.scale_slot_shape_fragment(operand),
                layout.scale_slot_lds_view_layout(operand),
            ).load(layout.scale_slot_fragment_layout(operand))
            fragments = _scale_fragments(scale, layout, operand)
        else:
            fragments = (
                lds_ptr.index(SCALE_READ_IDX * layout.num_slots(operand) + slot).load(
                    layout.fragment_layout(operand, True)
                ),
            )
        return fragments

    @gluon.jit
    def commit_buffer_load(self):
        """Close the current async-copy group at the caller's configured boundary."""
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def wait_buffer_load_groups(self, num_group: gl.constexpr):
        """Block until at most ``num_group`` commit groups remain outstanding."""
        gl.amd.cdna4.async_copy.wait_group(num_group)

    @gluon.jit
    def ds_read_payload(
        self, operand: gl.constexpr, PAYLOAD_READ_IDX, slot: gl.constexpr
    ):
        """Read one payload slot of A (0) or B (1) from LDS."""
        layout: gl.constexpr = self.layout
        if require_constexpr(operand == 0):
            lds_ptr = self.a_payload_lds_ptr
        else:
            lds_ptr = self.b_payload_lds_ptr
        return lds_ptr.index(PAYLOAD_READ_IDX * layout.num_slots(operand) + slot).load(
            layout.fragment_layout(operand, False)
        )
