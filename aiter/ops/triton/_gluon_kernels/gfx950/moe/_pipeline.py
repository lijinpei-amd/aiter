# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton._triton_kernels.moe.activations import _swiglu_gate
from aiter.ops.triton.utils.common_utils import strip_annotate

from aiter.ops.triton._gluon_kernels.gfx950.moe._config import (
    KernelFuncConfig,
    KernelTuningConfig,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    HAS_IGLP_OPT,
    HAS_SCHED_GROUP_BARRIER,
    amd_sched_barrier,
    require_constexpr,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import optional as _opt
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    pick_warp_pipeline_stage as pick_stage,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import KernelLayout
from aiter.ops.triton._gluon_kernels.gfx950.moe._lds import LDSManager
from aiter.ops.triton._gluon_kernels.gfx950.moe._mfma import _maybe_block_dot
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import Schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    A_SCALE,
    B_PAYLOAD,
    B_SCALE,
    Component,
    CompSlot,
    Pane,
    WeightGuHbmLayout,
)

_SG_MFMA: gl.constexpr = gl.constexpr(8)
_SG_DS_READ: gl.constexpr = gl.constexpr(256)
_SG_VMEM: gl.constexpr = gl.constexpr(16)
_WEIGHT_GU_SPLIT: gl.constexpr = gl.constexpr(int(WeightGuHbmLayout.SPLIT))


@gluon.jit
def _sched_hint(MODE: gl.constexpr):
    if require_constexpr(MODE == 1 and HAS_IGLP_OPT):
        gl.amd.cdna4.iglp_opt(0)
    elif require_constexpr(MODE == 2 and HAS_IGLP_OPT):
        gl.amd.cdna4.iglp_opt(1)
    elif require_constexpr(MODE == 3 and HAS_SCHED_GROUP_BARRIER):
        for _ in gl.static_range(4):
            gl.amd.cdna4.sched_group_barrier(_SG_MFMA, 16, 0)
            gl.amd.cdna4.sched_group_barrier(_SG_DS_READ, 6, 0)
            gl.amd.cdna4.sched_group_barrier(_SG_VMEM, 4, 0)
    elif require_constexpr(MODE == 4 and HAS_SCHED_GROUP_BARRIER):
        for _ in gl.static_range(8):
            gl.amd.cdna4.sched_group_barrier(_SG_MFMA, 8, 0)
            gl.amd.cdna4.sched_group_barrier(_SG_DS_READ, 3, 0)
            gl.amd.cdna4.sched_group_barrier(_SG_VMEM, 2, 0)


@aggregate
@strip_annotate
class _PipelineConst:

    lds_ptrs: LDSManager
    a_hbm_offs: tl.tuple | tuple
    b_hbm_offs: tl.tuple | tuple
    a_scale_hbm_offs: tl.tuple | tuple | gl.constexpr
    b_scale_hbm_offs: tl.tuple | tuple | gl.constexpr
    a_scale_stride_k: gl.constexpr
    b_scale_stride_k: gl.constexpr
    a_step: gl.constexpr
    b_step: gl.constexpr
    s_step: gl.constexpr
    func_cfg: KernelFuncConfig
    tuning_cfg: KernelTuningConfig
    layout: KernelLayout
    schedule: Schedule

    @gluon.constexpr_function
    def __init__(
        self,
        lds_ptrs,
        a_hbm_offs,
        b_hbm_offs,
        a_scale_hbm_offs,
        b_scale_hbm_offs,
        a_scale_stride_k,
        b_scale_stride_k,
        a_step,
        b_step,
        s_step,
        func_cfg,
        tuning_cfg,
        layout,
        schedule,
    ):
        self.lds_ptrs = lds_ptrs
        self.a_hbm_offs = a_hbm_offs
        self.b_hbm_offs = b_hbm_offs
        self.a_scale_hbm_offs = _opt(a_scale_hbm_offs)
        self.b_scale_hbm_offs = _opt(b_scale_hbm_offs)
        self.a_scale_stride_k = gl.constexpr(a_scale_stride_k)
        self.b_scale_stride_k = gl.constexpr(b_scale_stride_k)
        self.a_step = gl.constexpr(a_step)
        self.b_step = gl.constexpr(b_step)
        self.s_step = gl.constexpr(s_step)
        self.func_cfg = func_cfg
        self.tuning_cfg = tuning_cfg
        self.layout = layout
        self.schedule = schedule


@aggregate
@strip_annotate
class _PipelinePointers:

    a_hbm_ptr: gl.tensor
    b_hbm_ptr: gl.tensor
    a_scale_hbm_ptr: gl.tensor | gl.constexpr
    b_scale_hbm_ptr: gl.tensor | gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        a_hbm_ptr,
        b_hbm_ptr,
        a_scale_hbm_ptr,
        b_scale_hbm_ptr,
    ):
        self.a_hbm_ptr = a_hbm_ptr
        self.b_hbm_ptr = b_hbm_ptr
        self.a_scale_hbm_ptr = _opt(a_scale_hbm_ptr)
        self.b_scale_hbm_ptr = _opt(b_scale_hbm_ptr)


@aggregate
@strip_annotate
class _PipelineRegFragments:

    a_payload: tl.tuple | tuple
    a_scale: tl.tuple | tuple
    b_payload: tl.tuple | tuple
    b_scale: tl.tuple | tuple
    acc: tl.tuple | tuple

    @gluon.constexpr_function
    def __init__(self, a_payload, a_scale, b_payload, b_scale, acc):
        self.a_payload = a_payload
        self.a_scale = a_scale
        self.b_payload = b_payload
        self.b_scale = b_scale
        self.acc = acc


@gluon.jit
def _index(
    sched,
    ds_read_tile,
    STEP: gl.constexpr,
    component,
    BUFFER_LOAD: gl.constexpr,
):
    # The LDS buffer of the K tile this step DS-reads, `ds_read_tile`, or of the one
    # its buffer load copies, F - 1 tiles later. The A-scale slab holds every K tile.
    static: gl.constexpr = sched.static_lds_index(STEP, component, BUFFER_LOAD)
    if require_constexpr(sched.in_slab(component)):
        out = ds_read_tile
    elif require_constexpr(static is not None):
        out = static
    else:
        depth: gl.constexpr = sched.num_buffers(component)
        r: gl.constexpr = sched.steps_per_buffer(component)
        advance: gl.constexpr = (
            sched.load_to_mfma_distance(component) - 1 if BUFFER_LOAD else 0
        )
        k_tile = (ds_read_tile + advance) // r
        if require_constexpr(sched.reg_buffer_period == 1):
            gl.assume(k_tile >= 0)
        out = k_tile % depth
    return out


@gluon.jit
def _replace_fragments(queue, fragments, OFFSET: gl.constexpr):
    out = ()
    for j in gl.static_range(len(queue)):
        if require_constexpr(
            OFFSET <= j and j < OFFSET + len(fragments)  # noqa: PLR1716
        ):
            out += (fragments[j - OFFSET],)
        else:
            out += (queue[j],)
    return out


@gluon.jit
def _rotate(queue, SHIFT: gl.constexpr):
    out = ()
    for j in gl.static_range(len(queue)):
        out += (queue[(j + SHIFT) % len(queue)],)
    return out


@gluon.jit
def _rotate_buffers(buffers, sched, layout, PHASE: gl.constexpr = 0):
    if require_constexpr(sched.ds_reads_at_phase(A_SCALE, PHASE + 1)):
        a_scale = _rotate(
            buffers[2], layout.num_m_slots * sched.steps_per_buffer(A_SCALE)
        )
    else:
        a_scale = buffers[2]
    if require_constexpr(sched.ds_reads_at_phase(B_SCALE, PHASE + 1)):
        b_scale = _rotate(
            buffers[3], layout.num_n_slots * sched.steps_per_buffer(B_SCALE)
        )
    else:
        b_scale = buffers[3]
    return (
        _rotate(buffers[0], layout.num_m_slots),
        _rotate(buffers[1], layout.num_n_slots),
        a_scale,
        b_scale,
    )


@gluon.jit
def _init_ring(pc, component):
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    op: gl.constexpr = component.operand_index
    is_scale: gl.constexpr = component.is_scale
    ring = ()
    if require_constexpr(
        sched.component_present(component) and layout.component_in_reg(component)
    ):
        ty: gl.constexpr = (
            layout.scale_fragment_dtype(op)
            if is_scale
            else pc.func_cfg.operand_storage_ty(op)
        )
        ring_layout: gl.constexpr = (
            layout.scale_reg_fragment_layout(op)
            if is_scale
            else layout.fragment_layout(op, False)
        )
        for _ in gl.static_range(
            sched.num_buffers(component)
            * layout.num_slots(op)
            * sched.steps_per_buffer(component)
        ):
            ring += (
                gl.zeros(
                    layout.fragment_shape_slot(op, is_scale),
                    ty,
                    ring_layout,
                ),
            )
    return ring


@gluon.jit
def _init_buffers(pc):
    return (
        _init_ring(pc, A_PAYLOAD),
        _init_ring(pc, B_PAYLOAD),
        _init_ring(pc, A_SCALE),
        _init_ring(pc, B_SCALE),
    )


@gluon.jit
def _load_comp(
    pc,
    ptrs,
    ring,
    ds_read_tile,
    STEP: gl.constexpr,
    component,
    slot: gl.constexpr,
):
    if require_constexpr(slot is not None):
        layout: gl.constexpr = pc.layout
        sched: gl.constexpr = pc.schedule
        op: gl.constexpr = component.operand_index
        is_scale: gl.constexpr = component.is_scale
        offset_step: gl.constexpr = sched.ki(STEP) if sched.soff_unroll(STEP) else 0
        if require_constexpr(is_scale):
            ptr = ptrs.a_scale_hbm_ptr if op == 0 else ptrs.b_scale_hbm_ptr
            offs = (
                pc.a_scale_hbm_offs[slot] if op == 0 else pc.b_scale_hbm_offs[slot]
            )
            stride_k: gl.constexpr = (
                pc.a_scale_stride_k if op == 0 else pc.b_scale_stride_k
            )
            soff: gl.constexpr = (
                sched.scale_soff_steps(component, offset_step) * pc.s_step * stride_k
                if offset_step and pc.func_cfg.has_scale(op)
                else 0
            )
        else:
            ptr = ptrs.a_hbm_ptr if op == 0 else ptrs.b_hbm_ptr
            offs = pc.a_hbm_offs[slot] if op == 0 else pc.b_hbm_offs[slot]
            hbm_step: gl.constexpr = pc.a_step if op == 0 else pc.b_step
            soff: gl.constexpr = (
                offset_step
                * hbm_step
                * (pc.func_cfg.operand_storage_ty(op).primitive_bitwidth // 8)
            )
        if require_constexpr(layout.component_via_lds(component)):
            buf = _index(sched, ds_read_tile, STEP, component, True)
            if require_constexpr(is_scale):
                pc.lds_ptrs.buffer_load_scale(op, True, buf, slot, ptr, offs, soff)
            else:
                pc.lds_ptrs.buffer_load_payload(op, True, buf, slot, ptr, offs, soff)
            if require_constexpr(sched.commit_per_copy):
                pc.lds_ptrs.commit_buffer_load()
        else:
            if require_constexpr(is_scale):
                fragments = pc.lds_ptrs.buffer_load_scale(
                    op, False, None, slot, ptr, offs, soff
                )
            else:
                fragments = pc.lds_ptrs.buffer_load_payload(
                    op, False, None, slot, ptr, offs, soff
                )
            ring = _replace_fragments(
                ring,
                fragments,
                (
                    sched.register_index(STEP, component, True)
                    * layout.num_slots(op)
                    + slot
                )
                * sched.steps_per_buffer(component),
            )
    return ring


@gluon.jit
def _buffer_load_pane(
    pc,
    ptrs,
    buffers,
    ds_read_tile,
    STEP: gl.constexpr,
    mi: gl.constexpr,
    ni: gl.constexpr,
    MARK_TILE: gl.constexpr = True,
):
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    pane_index: gl.constexpr = Pane(mi, ni).linear_index(layout.num_m_slots)
    ops: gl.constexpr = sched.issued(STEP, pane_index)
    a, b, a_scale, b_scale = buffers
    a = _load_comp(pc, ptrs, a, ds_read_tile, STEP, A_PAYLOAD, ops[0])
    a_scale = _load_comp(pc, ptrs, a_scale, ds_read_tile, STEP, A_SCALE, ops[1])
    b = _load_comp(pc, ptrs, b, ds_read_tile, STEP, B_PAYLOAD, ops[2])
    b_scale = _load_comp(pc, ptrs, b_scale, ds_read_tile, STEP, B_SCALE, ops[3])
    if require_constexpr(
        (
            sched.commit_per_pane
            or (
                MARK_TILE
                and sched.commit_per_tile
                and mi == layout.num_m_slots - 1
                and ni == layout.num_n_slots - 1
            )
        )
        and sched.closes_group(STEP, pane_index)
    ):
        pc.lds_ptrs.commit_buffer_load()
    return a, b, a_scale, b_scale


@gluon.jit
def _advance(pc, ptrs, STEP: gl.constexpr):
    sched: gl.constexpr = pc.schedule
    a, b, a_scale, b_scale = (
        ptrs.a_hbm_ptr,
        ptrs.b_hbm_ptr,
        ptrs.a_scale_hbm_ptr,
        ptrs.b_scale_hbm_ptr,
    )
    soff: gl.constexpr = sched.soff_unroll(STEP)
    steps: gl.constexpr = sched.unroll if soff else 1
    if require_constexpr(not soff or sched.ki(STEP) + 1 == sched.unroll):
        if require_constexpr(sched.loads(STEP, A_PAYLOAD)):
            a += steps * pc.a_step
        if require_constexpr(sched.loads(STEP, B_PAYLOAD)):
            b += steps * pc.b_step
        if require_constexpr(
            sched.active(STEP, A_SCALE) and (soff or sched.loads(STEP, A_SCALE))
        ):
            a_scale += (
                (steps if soff else sched.steps_per_buffer(A_SCALE))
                * pc.s_step
                * pc.a_scale_stride_k
            )
        if require_constexpr(
            sched.active(STEP, B_SCALE) and (soff or sched.loads(STEP, B_SCALE))
        ):
            b_scale += (
                (steps if soff else sched.steps_per_buffer(B_SCALE))
                * pc.s_step
                * pc.b_scale_stride_k
            )
    return _PipelinePointers(a, b, a_scale, b_scale)


@gluon.jit
def _ds_read_payload(
    pc,
    ds_read_tile,
    STEP: gl.constexpr,
    slot: gl.constexpr,
    operand: gl.constexpr,
):
    sched: gl.constexpr = pc.schedule
    component: gl.constexpr = Component(operand, False)
    return (
        pc.lds_ptrs.ds_read_payload(
            operand,
            _index(sched, ds_read_tile, STEP, component, False),
            slot,
        ),
    )


@gluon.jit
def _ds_read_scale(
    pc,
    ds_read_tile,
    STEP: gl.constexpr,
    slot: gl.constexpr,
    operand: gl.constexpr,
):
    sched: gl.constexpr = pc.schedule
    component: gl.constexpr = Component(operand, True)
    return pc.lds_ptrs.ds_read_scale(
        operand,
        _index(sched, ds_read_tile, STEP, component, False),
        slot,
    )


@gluon.jit
def _ds_read_comp(
    pc,
    ds_read_tile,
    STEP: gl.constexpr,
    pane_index: gl.constexpr,
    component,
    MFMA: gl.constexpr,
):
    sched: gl.constexpr = pc.schedule
    slot: gl.constexpr = sched.ds_read_slot(pane_index, component)
    frags = ()
    if require_constexpr(
        slot is not None
        and sched.ds_reads(STEP, component)
        and sched.ds_read_in_mfma(CompSlot(component, slot)) == MFMA
    ):
        op: gl.constexpr = component.operand_index
        if require_constexpr(component.is_scale):
            frags = _ds_read_scale(pc, ds_read_tile, STEP, slot, op)
        else:
            frags = _ds_read_payload(pc, ds_read_tile, STEP, slot, op)
    return frags


@gluon.jit
def _ds_read_pane(
    pc,
    ds_read_tile,
    STEP: gl.constexpr,
    mi: gl.constexpr,
    ni: gl.constexpr,
    MFMA: gl.constexpr,
):
    pane_index: gl.constexpr = Pane(mi, ni).linear_index(pc.layout.num_m_slots)
    a = _ds_read_comp(pc, ds_read_tile, STEP, pane_index, A_PAYLOAD, MFMA)
    a_scale = _ds_read_comp(pc, ds_read_tile, STEP, pane_index, A_SCALE, MFMA)
    b = _ds_read_comp(pc, ds_read_tile, STEP, pane_index, B_PAYLOAD, MFMA)
    b_scale = _ds_read_comp(pc, ds_read_tile, STEP, pane_index, B_SCALE, MFMA)
    return a, b, a_scale, b_scale


@gluon.jit
def _take_operand_pairs(
    payload,
    scale,
    buffers,
    tc,
    layout,
    operand: gl.constexpr,
    slot: gl.constexpr,
    PHASE: gl.constexpr,
    PAYLOAD_BUFFER: gl.constexpr,
    SCALE_BUFFER: gl.constexpr,
):
    # An LDS component's fragments come from its DS reads, `payload` / `scale`; a
    # register component's straight from its ring, buffer PAYLOAD_BUFFER /
    # SCALE_BUFFER of `buffers`.
    num_slots: gl.constexpr = layout.num_slots(operand)
    r: gl.constexpr = layout.scale_slot_span[operand][1]
    has_scale: gl.constexpr = tc.func_cfg.has_scale(operand)
    payload_in_reg: gl.constexpr = layout.component_in_reg(Component(operand, False))
    scale_in_reg: gl.constexpr = has_scale and layout.component_in_reg(
        Component(operand, True)
    )
    if require_constexpr(payload_in_reg):
        p = buffers[operand][PAYLOAD_BUFFER * num_slots + slot]
    else:
        p = payload[slot]
    if require_constexpr(not has_scale):
        s = p
    elif require_constexpr(scale_in_reg):
        s = buffers[operand + 2][(SCALE_BUFFER * num_slots + slot) * r + PHASE % r]
    else:
        s = scale[slot * r + PHASE % r]
    return (p, s)


@gluon.jit
def _step_live(pc, ptrs, buffers, regs, step, STEP: gl.constexpr):
    # Step `step` issues the MFMAs of K tile `step` and DS-reads K tile `step + 1`.
    ds_read_tile = step + 1
    tc: gl.constexpr = pc.tuning_cfg
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    PHASE: gl.constexpr = sched.phase(STEP)
    IN_LOOP: gl.constexpr = sched.in_loop(STEP)
    DOT: gl.constexpr = sched.dot(STEP)
    warp: gl.constexpr = tc.warp_pipeline_compiler() and IN_LOOP
    region: gl.constexpr = pick_stage(warp)
    nm: gl.constexpr = layout.num_m_slots
    nn: gl.constexpr = layout.num_n_slots
    a, b, acc = (), (), ()
    a_scale = () if sched.ds_reads(STEP, A_SCALE) else regs.a_scale
    b_scale = () if sched.ds_reads(STEP, B_SCALE) else regs.b_scale
    # The register buffers this step's MFMAs read, for components in registers.
    a_buffer: gl.constexpr = sched.register_index(STEP, A_PAYLOAD)
    a_scale_buffer: gl.constexpr = sched.register_index(STEP, A_SCALE)
    b_buffer: gl.constexpr = sched.register_index(STEP, B_PAYLOAD)
    b_scale_buffer: gl.constexpr = sched.register_index(STEP, B_SCALE)
    tile_wait: gl.constexpr = sched.wait(STEP)
    if require_constexpr(tile_wait is not None):
        pc.lds_ptrs.wait_buffer_load_groups(tile_wait)
    if require_constexpr(tc.SCHED_MODE != 0 and not warp):
        _sched_hint(tc.SCHED_MODE)
    for ni in gl.static_range(nn):
        for mi in gl.static_range(nm):
            if require_constexpr(
                sched.wait(STEP, Pane(mi, ni).linear_index(nm)) is not None
            ):
                pc.lds_ptrs.wait_buffer_load_groups(
                    sched.wait(STEP, Pane(mi, ni).linear_index(nm))
                )
            if require_constexpr(not DOT and mi == 0 and ni == 0):
                amd_sched_barrier()
            with region("mem"):
                am, bm, asm, bsm = _ds_read_pane(pc, ds_read_tile, STEP, mi, ni, False)
                buffers = _buffer_load_pane(
                    pc,
                    ptrs,
                    buffers,
                    ds_read_tile,
                    STEP,
                    mi,
                    ni,
                    MARK_TILE=not sched.tile_commit_after_mfma,
                )
            with region("mfma"):
                if require_constexpr(DOT):
                    dot_a = _take_operand_pairs(
                        regs.a_payload,
                        regs.a_scale,
                        buffers,
                        tc,
                        layout,
                        0,
                        mi,
                        PHASE,
                        a_buffer,
                        a_scale_buffer,
                    )
                    dot_b = _take_operand_pairs(
                        regs.b_payload,
                        regs.b_scale,
                        buffers,
                        tc,
                        layout,
                        1,
                        ni,
                        PHASE,
                        b_buffer,
                        b_scale_buffer,
                    )
                else:
                    dot_a, dot_b = (), ()
                value = _maybe_block_dot(
                    dot_a,
                    dot_b,
                    regs.acc[Pane(mi, ni).linear_index(nm)],
                    pc.func_cfg,
                    tc,
                    layout,
                    DOT,
                    PHASE * tc.BLOCK_K // 128 % 2,
                )
                af, bf, asf, bsf = _ds_read_pane(pc, ds_read_tile, STEP, mi, ni, True)
                if require_constexpr(mi == nm - 1 and ni == nn - 1):
                    ptrs = _advance(pc, ptrs, STEP)
            if require_constexpr(
                sched.commit_per_tile
                and sched.tile_commit_after_mfma
                and mi == nm - 1
                and ni == nn - 1
                and sched.closes_group(STEP, Pane(mi, ni).linear_index(nm))
            ):
                with region("commit"):
                    pc.lds_ptrs.commit_buffer_load()
            a += am + af
            b += bm + bf
            a_scale += asm + asf
            b_scale += bsm + bsf
            acc += (value,)
    has_register_component: gl.constexpr = (
        layout.component_in_reg(A_PAYLOAD)
        or layout.component_in_reg(B_PAYLOAD)
        or (sched.component_present(A_SCALE) and layout.component_in_reg(A_SCALE))
        or (sched.component_present(B_SCALE) and layout.component_in_reg(B_SCALE))
    )
    if require_constexpr(IN_LOOP and has_register_component and not warp):
        amd_sched_barrier()
    if require_constexpr(not IN_LOOP):
        buffers = _rotate_buffers(buffers, sched, layout, PHASE)
    if require_constexpr(not pc.func_cfg.has_scale(0)):
        a_scale = a
    if require_constexpr(not pc.func_cfg.has_scale(1)):
        b_scale = b
    return ptrs, buffers, _PipelineRegFragments(a, a_scale, b, b_scale, acc)


_step = _step_live


@gluon.jit
def _run_buffered_pipeline(pc, ptrs, NUM_K):
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    depth: gl.constexpr = sched.depth
    unroll: gl.constexpr = sched.unroll
    peeled: gl.constexpr = sched.peeled
    main = NUM_K - depth
    gl.assume(main >= peeled + unroll)
    remaining = main - peeled
    unroll_end = remaining // unroll * unroll
    buffers = _init_buffers(pc)
    if require_constexpr(sched.a_scale_slab_tiles > 0):
        # Issued before the prologue copies, so the LDS store below waits only for
        # these loads.
        a_scale_slab = pc.lds_ptrs.load_a_scale_slab(
            ptrs.a_scale_hbm_ptr, pc.a_scale_hbm_offs
        )
    # Prologue steps before -1 only copy; step -1 also waits and DS-reads K tile 0.
    for x in gl.static_range(-depth, -1):
        for ni in gl.static_range(layout.num_n_slots):
            for mi in gl.static_range(layout.num_m_slots):
                buffers = _buffer_load_pane(
                    pc,
                    ptrs,
                    buffers,
                    x + 1,
                    sched.prologue_step(x),
                    mi,
                    ni,
                )
        ptrs = _advance(pc, ptrs, sched.prologue_step(x))
        buffers = _rotate_buffers(buffers, sched, layout, x)
    if require_constexpr(sched.a_scale_slab_tiles > 0):
        pc.lds_ptrs.store_a_scale_slab(a_scale_slab)
    acc = ()
    for ni in gl.static_range(layout.num_n_slots):
        for mi in gl.static_range(layout.num_m_slots):
            acc += (
                gl.zeros(
                    layout.accumulator_fragment_shape_pane,
                    pc.func_cfg.mma_acc_dtype,
                    layout.dot_result_fragment_layout,
                ),
            )
    regs = _PipelineRegFragments((), (), (), (), acc)
    ptrs, buffers, regs = _step(pc, ptrs, buffers, regs, -1, sched.prologue_step(-1))
    for x in gl.static_range(peeled):
        ptrs, buffers, regs = _step(pc, ptrs, buffers, regs, x, sched.peeled_step(x))
    for base in tl.range(0, unroll_end, unroll):
        for u in gl.static_range(unroll):
            ptrs, buffers, regs = _step(
                pc,
                ptrs,
                buffers,
                regs,
                peeled + base + u,
                sched.loop_step(u),
            )
    if require_constexpr(sched.static_remainder and pc.tuning_cfg.STATIC_K_TAIL):
        # The host passes NUM_K == sched.num_k, so the remainder count is static. With
        # no runtime guard there is no CFG join, and a register ring's rotation stays
        # a renaming: no PHI copies that wait on the ring's in-flight loads.
        for u in gl.static_range(sched.remainder_count()):
            ptrs, buffers, regs = _step(
                pc,
                ptrs,
                buffers,
                regs,
                peeled + unroll_end + u,
                sched.remainder_step(u),
            )
    elif require_constexpr(sched.static_remainder):
        for u in gl.static_range(unroll - 1):
            if unroll_end + u < remaining:
                ptrs, buffers, regs = _step(
                    pc,
                    ptrs,
                    buffers,
                    regs,
                    peeled + unroll_end + u,
                    sched.remainder_step(u),
                )
    else:
        for u in tl.range(0, remaining - unroll_end):
            ptrs, buffers, regs = _step(
                pc,
                ptrs,
                buffers,
                regs,
                peeled + unroll_end + u,
                sched.remainder_step(0),
            )
    return ptrs, buffers, regs


@gluon.jit
def _final_operand(pc, buffers, regs, operand: gl.constexpr):
    tc: gl.constexpr = pc.tuning_cfg
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    payload_buf: gl.constexpr = sched.final_register_index(Component(operand, False))
    scale_buf: gl.constexpr = sched.final_register_index(Component(operand, True))
    in_payload = regs.a_payload if operand == 0 else regs.b_payload
    in_scale = regs.a_scale if operand == 0 else regs.b_scale
    out_payload, out_scale = (), ()
    for slot in gl.static_range(layout.num_slots(operand)):
        pairs = _take_operand_pairs(
            in_payload,
            in_scale,
            buffers,
            tc,
            layout,
            operand,
            slot,
            sched.num_k - 1,
            payload_buf,
            scale_buf,
        )
        out_payload += (pairs[0],)
        out_scale += (pairs[1],)
    return out_payload, out_scale


@gluon.jit
def _drain_buffered_pipeline(pc, ptrs, buffers, regs, NUM_K):
    sched: gl.constexpr = pc.schedule
    main = NUM_K - sched.depth
    if require_constexpr(sched.static_drain):
        phase = main % sched.buffer_period
        for p in gl.static_range(sched.buffer_period):
            if phase == p:
                for j in gl.static_range(sched.depth - 1):
                    ptrs, buffers, regs = _step(
                        pc,
                        ptrs,
                        buffers,
                        regs,
                        main + j,
                        sched.drain_step(p, j),
                    )
    else:
        for j in gl.static_range(sched.depth - 1):
            ptrs, buffers, regs = _step(
                pc,
                ptrs,
                buffers,
                regs,
                main + j,
                sched.drain_step(0, j),
            )
    # The final MFMA's operands, one (payload, scale) pair per slot.
    a_payload, a_scale = _final_operand(pc, buffers, regs, 0)
    b_payload, b_scale = _final_operand(pc, buffers, regs, 1)
    return _PipelineRegFragments(a_payload, a_scale, b_payload, b_scale, regs.acc)


@gluon.jit
def _last_mfma(
    pc,
    regs,
    FUSE: gl.constexpr = False,
    bias_tiles=None,
    x_static_scale=None,
):
    """Final K-tile MFMA step, optionally fusing the gate-half activation.

    ``Pane.linear_index`` is N outer, so every gate accumulator (``ni < nn // 2``)
    finishes before the matching up MFMAs (``ni >= nn // 2``) issue. Under ``FUSE`` the
    gate activation overlaps the following MFMA clusters, and ``_epilogue_pane`` takes
    ``GATE_PRE`` to skip recomputing it.
    """
    tc: gl.constexpr = pc.tuning_cfg
    layout: gl.constexpr = pc.layout
    func_cfg: gl.constexpr = pc.func_cfg
    nm: gl.constexpr = layout.num_m_slots
    nn: gl.constexpr = layout.num_n_slots
    half_nn: gl.constexpr = nn // 2
    if require_constexpr(FUSE):
        gl.static_assert(
            func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT
            and nn >= 2
            and nn % 2 == 0
        )
        act: gl.constexpr = func_cfg.activation
    acc = ()
    for ni in gl.static_range(nn):
        for mi in gl.static_range(nm):
            pane_acc = _maybe_block_dot(
                (regs.a_payload[mi], regs.a_scale[mi]),
                (regs.b_payload[ni], regs.b_scale[ni]),
                regs.acc[Pane(mi, ni).linear_index(nm)],
                func_cfg,
                tc,
                layout,
                True,
                (pc.schedule.num_k - 1) * tc.BLOCK_K // 128 % 2,
            )
            if require_constexpr(FUSE and ni < half_nn):
                # Gate side: everything up to and including the reciprocal, issued here
                # so it overlaps the following MFMA clusters still to come.
                if require_constexpr(func_cfg.has_x_static_scale):
                    pane_acc = pane_acc * x_static_scale
                if require_constexpr(func_cfg.applies_bias()):
                    pane_acc = pane_acc + bias_tiles[ni][None, :]
                if require_constexpr(func_cfg.applies_activation()):
                    pane_acc = _swiglu_gate(
                        pane_acc, act.alpha, act.limit, tc.ACT_FAST_RCP
                    )
            acc += (pane_acc,)
    return acc
