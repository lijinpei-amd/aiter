#!/usr/bin/env python3
"""Standalone prototype persistent Gluon MoE GEMM kernels (Option A & Option B).

Portable Track-5 reference prototype (Option A1/A2/A3 & Option B1/B2).
Note: uses XCD_GROUP_M pid_grid; see persistent_xcd_nmajor.py for XCD_EXPERT_NMAJOR.

Variants:
  - PERSIST_MODE = 1: OptA_xcd_strided  (persistent, XCD-local strided by 32)
  - PERSIST_MODE = 2: OptA_xcd_contig   (persistent, per-CU contiguous slice inside XCD)
  - PERSIST_MODE = 3: OptA_dyn_xcd      (persistent, per-XCD self-resetting atomic counter)
  - PERSIST_MODE = 4: OptB1_lds_overlap (persistent XCD-strided + next-tile LDS prefetch before epilogue store)
  - PERSIST_MODE = 5: OptB2_full_overlap(persistent XCD-strided + next-tile LDS + B_reg K=0 prefetch before epilogue store)
"""

import os
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import pid_grid
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

from aiter.ops.triton._gluon_kernels.gfx950.moe._config import (
    KernelFuncConfig,
    KernelTuningConfig,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._epilogue import (
    _EpilogueOutputs,
    _epilogue_store,
    _stage_epilogue_inputs,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    constexpr_fields,
    require_constexpr,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import compute_kernel_layout
from aiter.ops.triton._gluon_kernels.gfx950.moe._lds import LDSManager
from aiter.ops.triton._gluon_kernels.gfx950.moe._pipeline import (
    _PipelineConst,
    _PipelinePointers,
    _PipelineRegFragments,
    _advance,
    _buffer_load_pane,
    _drain_buffered_pipeline,
    _init_buffers,
    _last_mfma,
    _load_comp,
    _payload_k_advance,
    _rotate_buffers,
    _run_buffered_pipeline,
    _step,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import compute_schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    A_SCALE,
    B_PAYLOAD,
    B_SCALE,
    Pane,
    QuantExpertTensor,
    QuantTokenTensor,
    ResultTensor,
    RoutingMeta,
    WeightGuHbmLayout,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._validate import (
    validate,
    validate_kernel_config,
    validate_pipeline,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe.moe_gemm import _moe_gemm_tile

_WEIGHT_GU_SPLIT: gl.constexpr = gl.constexpr(int(WeightGuHbmLayout.SPLIT))


_A_SCALE_INDEX: gl.constexpr = gl.constexpr(A_SCALE.index())


# =============================================================================
# Helper: XCD bounds calculation (computed ONCE per persistent CTA!)
# =============================================================================
@gluon.jit
def _xcd_range(cta_id, total_tiles, NUM_XCDS: gl.constexpr):
    """Return (xcd, cu_in_xcd, xcd_start, xcd_end) matching remap_xcd exactly."""
    xcd = cta_id % NUM_XCDS
    cu_in_xcd = cta_id // NUM_XCDS
    pids_per_xcd = (total_tiles + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = total_tiles % NUM_XCDS
    tall_xcds = gl.where(tall_xcds == 0, NUM_XCDS, tall_xcds)
    is_tall = xcd < tall_xcds
    xcd_start = gl.where(
        is_tall,
        xcd * pids_per_xcd,
        tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1),
    )
    xcd_len = gl.where(is_tall, pids_per_xcd, pids_per_xcd - 1)
    return xcd, cu_in_xcd, xcd_start, xcd_start + xcd_len


# =============================================================================
# Helper: Tile routing lookup + offset/pointer preparation
# =============================================================================
@gluon.jit
def _lookup_tile(tile_id, unpadded_m, grid_n, rt, GROUP_M: gl.constexpr):
    pid_m, pid_n = pid_grid(tile_id, unpadded_m, grid_n, GROUP_M)
    expt_data = gl.load(rt.expt_block_pid_map + pid_m)
    expt_id = expt_data & 0x0000FFFF
    block_id = (expt_data.to(gl.uint32) >> 16).to(gl.int32)
    M_e = gl.load(rt.expt_hist + expt_id)
    start_m = gl.load(rt.expt_offs_raw + expt_id)
    return pid_m, pid_n, expt_id, block_id, M_e, start_m


@gluon.jit
def _build_tile_pc_and_ptrs(
    a,
    b,
    rt,
    lds_ptrs,
    pid_m,
    pid_n,
    expt_id,
    block_id,
    M_e,
    start_m,
    func_cfg,
    tuning_cfg,
    layout,
    schedule,
    N: gl.constexpr,
    K: gl.constexpr,
):
    a_hbm_offs = layout.payload_hbm_offsets(
        0, a, pid_m, N, K, func_cfg, tuning_cfg, rt, block_id, M_e, start_m
    )
    b_hbm_ptr = b.ptr + expt_id.to(gl.int64) * b.stride_e
    if require_constexpr(func_cfg.has_scale(0)):
        a_scale_hbm_ptr = a.scale_ptr
        a_scale_stride_k: gl.constexpr = a.scale_stride_k
    else:
        a_scale_hbm_ptr: gl.constexpr = None
        a_scale_stride_k: gl.constexpr = None
    if require_constexpr(func_cfg.has_scale(1)):
        b_scale_hbm_ptr = b.scale_ptr + expt_id.to(gl.int64) * b.scale_stride_e
        b_scale_stride_k: gl.constexpr = b.scale_stride_k
    else:
        b_scale_hbm_ptr: gl.constexpr = None
        b_scale_stride_k: gl.constexpr = None

    b_hbm_offs = layout.payload_hbm_offsets(1, b, pid_n, N, K, func_cfg, tuning_cfg)
    a_scale_hbm_offs = layout.scale_hbm_offsets(
        0, a, pid_m, N, K, func_cfg, tuning_cfg, rt, block_id, M_e, start_m
    )
    b_scale_hbm_offs = layout.scale_hbm_offsets(1, b, pid_n, N, K, func_cfg, tuning_cfg)

    s_step: gl.constexpr = layout.component_block_k_storage[_A_SCALE_INDEX]

    hbm_ptrs = _PipelinePointers(a.ptr, b_hbm_ptr, a_scale_hbm_ptr, b_scale_hbm_ptr)
    pc = _PipelineConst(
        lds_ptrs,
        a_hbm_offs,
        b_hbm_offs,
        a_scale_hbm_offs,
        b_scale_hbm_offs,
        a_scale_stride_k,
        b_scale_stride_k,
        s_step,
        func_cfg,
        tuning_cfg,
        layout,
        schedule,
    )
    return pc, hbm_ptrs


# =============================================================================
# Option B helpers: Split prologue (LDS-only vs Full) & post-prologue K-loop
# =============================================================================
@gluon.jit
def _load_lds_only_pane(pc, ptrs, ds_read_tile, STEP: gl.constexpr, mi: gl.constexpr, ni: gl.constexpr):
    """Issue ONLY the LDS-placed component copies of STEP for pane (mi, ni), plus commit."""
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    pane_index: gl.constexpr = Pane(mi, ni).linear_index(layout.num_m_slots)
    ops: gl.constexpr = sched.issued(STEP, pane_index)
    if require_constexpr(ops[0] is not None and layout.component_via_lds[0]):
        _load_comp(pc, ptrs, (), ds_read_tile, STEP, A_PAYLOAD, ops[0])
    if require_constexpr(ops[1] is not None and layout.component_via_lds[1]):
        _load_comp(pc, ptrs, (), ds_read_tile, STEP, A_SCALE, ops[1])
    if require_constexpr(ops[2] is not None and layout.component_via_lds[2]):
        _load_comp(pc, ptrs, (), ds_read_tile, STEP, B_PAYLOAD, ops[2])
    if require_constexpr(ops[3] is not None and layout.component_via_lds[3]):
        _load_comp(pc, ptrs, (), ds_read_tile, STEP, B_SCALE, ops[3])
    if require_constexpr(
        (
            sched.commit_per_pane
            or (
                sched.commit_per_tile
                and mi == layout.num_m_slots - 1
                and ni == layout.num_n_slots - 1
            )
        )
        and sched.closes_group(STEP, pane_index)
    ):
        pc.lds_ptrs.commit_buffer_load()


@gluon.jit
def _load_reg_only_pane(pc, ptrs, buffers, ds_read_tile, STEP: gl.constexpr, mi: gl.constexpr, ni: gl.constexpr):
    """Issue ONLY the register-placed component copies of STEP for pane (mi, ni)."""
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    pane_index: gl.constexpr = Pane(mi, ni).linear_index(layout.num_m_slots)
    ops: gl.constexpr = sched.issued(STEP, pane_index)
    a, b, a_scale, b_scale = buffers
    if require_constexpr(ops[0] is not None and not layout.component_via_lds[0]):
        a = _load_comp(pc, ptrs, a, ds_read_tile, STEP, A_PAYLOAD, ops[0])
    if require_constexpr(ops[1] is not None and not layout.component_via_lds[1]):
        a_scale = _load_comp(pc, ptrs, a_scale, ds_read_tile, STEP, A_SCALE, ops[1])
    if require_constexpr(ops[2] is not None and not layout.component_via_lds[2]):
        b = _load_comp(pc, ptrs, b, ds_read_tile, STEP, B_PAYLOAD, ops[2])
    if require_constexpr(ops[3] is not None and not layout.component_via_lds[3]):
        b_scale = _load_comp(pc, ptrs, b_scale, ds_read_tile, STEP, B_SCALE, ops[3])
    return a, b, a_scale, b_scale


@gluon.jit
def _advance_subset(pc, ptrs, STEP: gl.constexpr, VIA_LDS: gl.constexpr):
    """Advance ONLY the pointers for components matching VIA_LDS."""
    sched: gl.constexpr = pc.schedule
    layout: gl.constexpr = pc.layout
    a, b, a_scale, b_scale = (
        ptrs.a_hbm_ptr,
        ptrs.b_hbm_ptr,
        ptrs.a_scale_hbm_ptr,
        ptrs.b_scale_hbm_ptr,
    )
    if require_constexpr(
        sched.loads(STEP, A_PAYLOAD) and layout.component_via_lds[0] == VIA_LDS
    ):
        a += _payload_k_advance(layout, pc.tuning_cfg, 0)
    if require_constexpr(
        sched.loads(STEP, B_PAYLOAD) and layout.component_via_lds[2] == VIA_LDS
    ):
        b += _payload_k_advance(layout, pc.tuning_cfg, 1)
    if require_constexpr(
        sched.active(STEP, A_SCALE)
        and sched.loads(STEP, A_SCALE)
        and layout.component_via_lds[1] == VIA_LDS
    ):
        a_scale += sched.steps_per_buffer(A_SCALE) * pc.s_step * pc.a_scale_stride_k
    if require_constexpr(
        sched.active(STEP, B_SCALE)
        and sched.loads(STEP, B_SCALE)
        and layout.component_via_lds[3] == VIA_LDS
    ):
        b_scale += sched.steps_per_buffer(B_SCALE) * pc.s_step * pc.b_scale_stride_k
    return _PipelinePointers(a, b, a_scale, b_scale)


@gluon.jit
def _prologue_lds_only(pc, ptrs):
    """Run prologue steps -depth .. -2 for LDS components ONLY (0 data VGPRs)."""
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    depth: gl.constexpr = sched.depth
    for x in gl.static_range(-depth, -1):
        for ni in gl.static_range(layout.num_n_slots):
            for mi in gl.static_range(layout.num_m_slots):
                _load_lds_only_pane(pc, ptrs, x + 1, sched.prologue_step(x), mi, ni)
        ptrs = _advance_subset(pc, ptrs, sched.prologue_step(x), True)
    return ptrs


@gluon.jit
def _prologue_reg_only(pc, ptrs):
    """Run prologue steps -depth .. -2 for register components ONLY (after epilogue)."""
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    depth: gl.constexpr = sched.depth
    buffers = _init_buffers(pc)
    for x in gl.static_range(-depth, -1):
        for ni in gl.static_range(layout.num_n_slots):
            for mi in gl.static_range(layout.num_m_slots):
                buffers = _load_reg_only_pane(
                    pc, ptrs, buffers, x + 1, sched.prologue_step(x), mi, ni
                )
        ptrs = _advance_subset(pc, ptrs, sched.prologue_step(x), False)
        buffers = _rotate_buffers(buffers, sched, layout, x)
    return ptrs, buffers


@gluon.jit
def _prologue_full(pc, ptrs):
    """Run FULL prologue steps -depth .. -2 (both LDS and register components)."""
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    depth: gl.constexpr = sched.depth
    buffers = _init_buffers(pc)
    for x in gl.static_range(-depth, -1):
        for ni in gl.static_range(layout.num_n_slots):
            for mi in gl.static_range(layout.num_m_slots):
                buffers = _buffer_load_pane(
                    pc, ptrs, buffers, x + 1, sched.prologue_step(x), mi, ni
                )
        ptrs = _advance(pc, ptrs, sched.prologue_step(x))
        buffers = _rotate_buffers(buffers, sched, layout, x)
    return ptrs, buffers


@gluon.jit
def _run_pipeline_from_step_m1(pc, ptrs, buffers, NUM_K):
    """Execute step -1, peeled steps, main K-loop, and remainder (after prologue -depth..-2)."""
    layout: gl.constexpr = pc.layout
    sched: gl.constexpr = pc.schedule
    depth: gl.constexpr = sched.depth
    unroll: gl.constexpr = sched.unroll
    peeled: gl.constexpr = sched.peeled
    main = NUM_K - depth
    gl.assume(main >= peeled + unroll)
    remaining = main - peeled
    unroll_end = remaining // unroll * unroll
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
                pc, ptrs, buffers, regs, peeled + base + u, sched.loop_step(u)
            )
    if require_constexpr(sched.static_remainder):
        for u in gl.static_range(unroll - 1):
            if unroll_end + u < remaining:
                ptrs, buffers, regs = _step(
                    pc, ptrs, buffers, regs, peeled + unroll_end + u, sched.remainder_step(u)
                )
    else:
        for u in tl.range(0, remaining - unroll_end):
            ptrs, buffers, regs = _step(
                pc, ptrs, buffers, regs, peeled + unroll_end + u, sched.remainder_step(0)
            )
    return ptrs, buffers, regs


@gluon.jit
def _finish_tile_drain_and_last_mfma(
    pc,
    hbm_ptrs,
    buffers,
    regs,
    bias_hbm_ptr,
    stride_bias_e,
    x_static_scale_hbm_ptr,
    rt,
    expt_id,
    start_m,
    block_id,
    pid_n,
    N: gl.constexpr,
    M_e,
    NUM_K,
):
    func_cfg: gl.constexpr = pc.func_cfg
    tuning_cfg: gl.constexpr = pc.tuning_cfg
    layout: gl.constexpr = pc.layout
    schedule: gl.constexpr = pc.schedule
    epi = _stage_epilogue_inputs(
        bias_hbm_ptr,
        stride_bias_e,
        rt,
        expt_id,
        start_m,
        block_id,
        pid_n,
        N,
        M_e,
        func_cfg,
        tuning_cfg,
        layout,
        schedule,
    )
    FUSE: gl.constexpr = func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT
    regs = _drain_buffered_pipeline(pc, hbm_ptrs, buffers, regs, NUM_K)
    if require_constexpr(not FUSE):
        regs = _PipelineRegFragments(
            regs.a_payload,
            regs.a_scale,
            regs.b_payload,
            regs.b_scale,
            _last_mfma(pc, regs),
        )
    if require_constexpr(func_cfg.has_x_static_scale):
        x_static_scale = gl.load(x_static_scale_hbm_ptr)
    else:
        x_static_scale: gl.constexpr = None
    if require_constexpr(schedule.epilogue_wait() is not None):
        gl.amd.cdna4.async_copy.wait_group(schedule.epilogue_wait())
        gl.barrier()
    if require_constexpr(FUSE):
        bias_tiles = epi.bias_tiles(pid_n, N, func_cfg, tuning_cfg, layout)
        acc = _last_mfma(
            pc, regs, FUSE=True, bias_tiles=bias_tiles, x_static_scale=x_static_scale
        )
    else:
        bias_tiles: gl.constexpr = None
        acc = regs.acc
    return acc, epi, bias_tiles, x_static_scale


@gluon.jit
def _run_epilogue_store(
    acc,
    res,
    epi,
    bias_tiles,
    x_static_scale,
    pid_m,
    pid_n,
    block_id,
    M_e,
    start_m,
    func_cfg,
    tuning_cfg,
    layout,
    N: gl.constexpr,
):
    FUSE: gl.constexpr = func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT
    if require_constexpr(tuning_cfg.OUT_PAYLOAD_SORTED_PRESHUFFLED):
        y_hbm_ptr = res.ptr
    else:
        y_hbm_ptr = res.ptr + start_m.to(gl.int64) * res.stride_m
    if require_constexpr(tuning_cfg.OUT_SCALE_SORTED_PRESHUFFLED):
        ys_hbm_ptr = res.scale_ptr
    elif require_constexpr(func_cfg.output_quant is not None):
        ys_hbm_ptr = res.scale_ptr + start_m.to(gl.int64) * res.scale_stride_m
    else:
        ys_hbm_ptr: gl.constexpr = None
    out = _EpilogueOutputs(
        y_hbm_ptr,
        res.stride_m,
        res.stride_n,
        ys_hbm_ptr,
        res.scale_stride_m,
        res.scale_stride_n,
    )
    _epilogue_store(
        acc,
        out,
        epi,
        block_id,
        pid_n,
        N,
        M_e,
        x_static_scale,
        func_cfg,
        tuning_cfg,
        layout,
        GATE_PRE=FUSE,
        pid_m=pid_m,
        bias_tiles=bias_tiles,
    )


# =============================================================================
# Persistent Kernel Bodies (Option A and Option B)
# =============================================================================
@gluon.jit
def _moe_gemm_persistent_body(
    a,
    b,
    res,
    rt,
    bias_hbm_ptr,
    stride_bias_e,
    x_static_scale_hbm_ptr,
    xcd_counters,
    grid_m,
    grid_n,
    func_cfg,
    tuning_cfg,
    layout,
    N: gl.constexpr,
    K: gl.constexpr,
    NUM_K,
    NUM_SMS: gl.constexpr,
    PERSIST_MODE: gl.constexpr,
):
    NUM_XCDS: gl.constexpr = tuning_cfg.NUM_XCDS
    CUS_PER_XCD: gl.constexpr = NUM_SMS // NUM_XCDS
    GROUP_M: gl.constexpr = tuning_cfg.GROUP_M

    cta_id = gl.program_id(0)
    unpadded_m = gl.load(rt.expt_offs_sum)
    total_tiles = unpadded_m * grid_n
    xcd, cu_in_xcd, xcd_start, xcd_end = _xcd_range(cta_id, total_tiles, NUM_XCDS)

    # -------------------------------------------------------------------------
    # OPTION A1: XCD-local strided (exact prod wave ordering)
    # -------------------------------------------------------------------------
    if require_constexpr(PERSIST_MODE == 1):
        tile_id = xcd_start + cu_in_xcd
        first = True
        while tile_id < xcd_end:
            if not first:
                gl.barrier()
            pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
                tile_id, unpadded_m, grid_n, rt, GROUP_M
            )
            _moe_gemm_tile(
                a, b, res, rt, bias_hbm_ptr, stride_bias_e, x_static_scale_hbm_ptr,
                pid_m, pid_n, expt_id, block_id, M_e, start_m,
                func_cfg, tuning_cfg, N, K, NUM_K,
            )
            first = False
            tile_id += CUS_PER_XCD

    # -------------------------------------------------------------------------
    # OPTION A2: Per-CU contiguous chunk inside XCD
    # -------------------------------------------------------------------------
    elif require_constexpr(PERSIST_MODE == 2):
        xcd_len = xcd_end - xcd_start
        base_per_cu = xcd_len // CUS_PER_XCD
        rem_cus = xcd_len % CUS_PER_XCD
        is_tall_cu = cu_in_xcd < rem_cus
        cu_start = xcd_start + gl.where(
            is_tall_cu,
            cu_in_xcd * (base_per_cu + 1),
            rem_cus * (base_per_cu + 1) + (cu_in_xcd - rem_cus) * base_per_cu,
        )
        cu_end = cu_start + gl.where(is_tall_cu, base_per_cu + 1, base_per_cu)
        tile_id = cu_start
        first = True
        while tile_id < cu_end:
            if not first:
                gl.barrier()
            pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
                tile_id, unpadded_m, grid_n, rt, GROUP_M
            )
            _moe_gemm_tile(
                a, b, res, rt, bias_hbm_ptr, stride_bias_e, x_static_scale_hbm_ptr,
                pid_m, pid_n, expt_id, block_id, M_e, start_m,
                func_cfg, tuning_cfg, N, K, NUM_K,
            )
            first = False
            tile_id += 1

    # -------------------------------------------------------------------------
    # OPTION A3: Dynamic per-XCD self-resetting atomic counter
    # -------------------------------------------------------------------------
    elif require_constexpr(PERSIST_MODE == 3):
        xcd_len = xcd_end - xcd_start
        cnt_ptr = xcd_counters + xcd
        first = True
        local_idx = gl.atomic_add(cnt_ptr, 1, sem="relaxed")
        while local_idx < xcd_len:
            if not first:
                gl.barrier()
            tile_id = xcd_start + local_idx
            pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
                tile_id, unpadded_m, grid_n, rt, GROUP_M
            )
            _moe_gemm_tile(
                a, b, res, rt, bias_hbm_ptr, stride_bias_e, x_static_scale_hbm_ptr,
                pid_m, pid_n, expt_id, block_id, M_e, start_m,
                func_cfg, tuning_cfg, N, K, NUM_K,
            )
            first = False
            local_idx = gl.atomic_add(cnt_ptr, 1, sem="relaxed")
        # Last exiting CTA on this XCD resets the counter for the next launch!
        if local_idx == xcd_len + CUS_PER_XCD - 1:
            gl.atomic_xchg(cnt_ptr, 0, sem="relaxed")

    # -------------------------------------------------------------------------
    # OPTION B1: Persistent XCD-strided + Cross-Tile LDS Prefetch Overlap
    # (Issues next tile's K=0 & K=1 LDS copies BEFORE current tile's epilogue store!)
    # -------------------------------------------------------------------------
    elif require_constexpr(PERSIST_MODE == 4):
        gl.static_assert(validate(tuning_cfg, N, K, layout))
        schedule = compute_schedule(tuning_cfg, layout, K)
        gl.static_assert(validate_pipeline(tuning_cfg, layout, K, schedule))

        tile_id = xcd_start + cu_in_xcd
        if tile_id >= xcd_end:
            return

        # Single shared LDS allocation live across the entire persistent loop ->
        # Triton allocates _epilogue_store's convert_layout scratch in a DISJOINT LDS region!
        lds_ptrs = LDSManager.alloc(func_cfg, tuning_cfg, layout)

        # Prime tile 0: lookup + offsets + LDS-only prologue (-depth..-2)
        pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
            tile_id, unpadded_m, grid_n, rt, GROUP_M
        )
        pc, hbm_ptrs = _build_tile_pc_and_ptrs(
            a, b, rt, lds_ptrs, pid_m, pid_n, expt_id, block_id, M_e, start_m,
            func_cfg, tuning_cfg, layout, schedule, N, K,
        )
        hbm_ptrs = _prologue_lds_only(pc, hbm_ptrs)

        keep_going = True
        while keep_going:
            # 1. Issue register-component prologue (-depth..-2: B_pay K=0) now that previous acc is dead
            hbm_ptrs, buffers = _prologue_reg_only(pc, hbm_ptrs)
            # 2. Run step -1 -> peeled -> K-loop -> remainder
            hbm_ptrs, buffers, regs = _run_pipeline_from_step_m1(pc, hbm_ptrs, buffers, NUM_K)
            # 3. Drain + _last_mfma (all LDS reads of current tile finish inside Drain!)
            acc, epi, bias_tiles, x_static_scale = _finish_tile_drain_and_last_mfma(
                pc, hbm_ptrs, buffers, regs,
                bias_hbm_ptr, stride_bias_e, x_static_scale_hbm_ptr,
                rt, expt_id, start_m, block_id, pid_n, N, M_e, NUM_K,
            )

            cur_pid_m, cur_pid_n, cur_block_id, cur_M_e, cur_start_m = (
                pid_m, pid_n, block_id, M_e, start_m
            )

            next_tile_id = tile_id + CUS_PER_XCD
            if next_tile_id < xcd_end:
                if require_constexpr(schedule.epilogue_wait() is None):
                    gl.barrier()
                pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
                    next_tile_id, unpadded_m, grid_n, rt, GROUP_M
                )
                pc, hbm_ptrs = _build_tile_pc_and_ptrs(
                    a, b, rt, lds_ptrs, pid_m, pid_n, expt_id, block_id, M_e, start_m,
                    func_cfg, tuning_cfg, layout, schedule, N, K,
                )
                hbm_ptrs = _prologue_lds_only(pc, hbm_ptrs)
                _run_epilogue_store(
                    acc, res, epi, bias_tiles, x_static_scale,
                    cur_pid_m, cur_pid_n, cur_block_id, cur_M_e, cur_start_m,
                    func_cfg, tuning_cfg, layout, N,
                )
                tile_id = next_tile_id
                keep_going = True
            else:
                _run_epilogue_store(
                    acc, res, epi, bias_tiles, x_static_scale,
                    cur_pid_m, cur_pid_n, cur_block_id, cur_M_e, cur_start_m,
                    func_cfg, tuning_cfg, layout, N,
                )
                keep_going = False

    # -------------------------------------------------------------------------
    # OPTION B2: Persistent XCD-strided + FULL Cross-Tile Prefetch Overlap
    # (Issues next tile's K=0..1 LDS copies AND K=0 B_pay reg loads BEFORE epilogue store!)
    # -------------------------------------------------------------------------
    elif require_constexpr(PERSIST_MODE == 5):
        gl.static_assert(validate(tuning_cfg, N, K, layout))
        schedule = compute_schedule(tuning_cfg, layout, K)
        gl.static_assert(validate_pipeline(tuning_cfg, layout, K, schedule))

        tile_id = xcd_start + cu_in_xcd
        if tile_id >= xcd_end:
            return

        lds_ptrs = LDSManager.alloc(func_cfg, tuning_cfg, layout)

        pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
            tile_id, unpadded_m, grid_n, rt, GROUP_M
        )
        pc, hbm_ptrs = _build_tile_pc_and_ptrs(
            a, b, rt, lds_ptrs, pid_m, pid_n, expt_id, block_id, M_e, start_m,
            func_cfg, tuning_cfg, layout, schedule, N, K,
        )
        hbm_ptrs, buffers = _prologue_full(pc, hbm_ptrs)

        keep_going = True
        while keep_going:
            hbm_ptrs, buffers, regs = _run_pipeline_from_step_m1(pc, hbm_ptrs, buffers, NUM_K)
            acc, epi, bias_tiles, x_static_scale = _finish_tile_drain_and_last_mfma(
                pc, hbm_ptrs, buffers, regs,
                bias_hbm_ptr, stride_bias_e, x_static_scale_hbm_ptr,
                rt, expt_id, start_m, block_id, pid_n, N, M_e, NUM_K,
            )
            cur_pid_m, cur_pid_n, cur_block_id, cur_M_e, cur_start_m = (
                pid_m, pid_n, block_id, M_e, start_m
            )
            next_tile_id = tile_id + CUS_PER_XCD
            if next_tile_id < xcd_end:
                if require_constexpr(schedule.epilogue_wait() is None):
                    gl.barrier()
                pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
                    next_tile_id, unpadded_m, grid_n, rt, GROUP_M
                )
                pc, hbm_ptrs = _build_tile_pc_and_ptrs(
                    a, b, rt, lds_ptrs, pid_m, pid_n, expt_id, block_id, M_e, start_m,
                    func_cfg, tuning_cfg, layout, schedule, N, K,
                )
                hbm_ptrs, buffers = _prologue_full(pc, hbm_ptrs)
                _run_epilogue_store(
                    acc, res, epi, bias_tiles, x_static_scale,
                    cur_pid_m, cur_pid_n, cur_block_id, cur_M_e, cur_start_m,
                    func_cfg, tuning_cfg, layout, N,
                )
                tile_id = next_tile_id
                keep_going = True
            else:
                _run_epilogue_store(
                    acc, res, epi, bias_tiles, x_static_scale,
                    cur_pid_m, cur_pid_n, cur_block_id, cur_M_e, cur_start_m,
                    func_cfg, tuning_cfg, layout, N,
                )
                keep_going = False


def _make_persistent_kernel(name: str):
    entry_name = gl.constexpr(name)

    def _entry(
        a_ptr,
        a_scale_ptr,
        a_stride_m,
        a_scale_stride_m: gl.constexpr,
        b_ptr,
        b_scale_ptr,
        b_stride_e,
        b_stride_n,
        b_scale_stride_e,
        res_ptr,
        res_scale_ptr,
        res_stride_m,
        res_scale_stride_m,
        res_scale_stride_n,
        rt_expt_block_pid_map,
        rt_expt_hist,
        rt_expt_offs_raw,
        rt_expt_offs_sum,
        rt_gather_indx,
        rt_gammas,
        bias_ptr,
        stride_bias_e,
        x_static_scale_ptr,
        xcd_counters,
        grid_m,
        grid_n,
        NUM_K,
        A_SCALE_STRIDE_K: gl.constexpr,
        B_STRIDE_K: gl.constexpr,
        B_SCALE_STRIDE_N: gl.constexpr,
        B_SCALE_STRIDE_K: gl.constexpr,
        RES_STRIDE_N: gl.constexpr,
        RT_N_EXPTS_ACT: gl.constexpr,
        CFG_FUNC: gl.constexpr,
        CFG_TUNING: gl.constexpr,
        CFG_N: gl.constexpr,
        CFG_K: gl.constexpr,
        NUM_SMS: gl.constexpr,
        PERSIST_MODE: gl.constexpr,
    ):
        gl.static_assert(entry_name != "")
        func_cfg = KernelFuncConfig(*constexpr_fields(CFG_FUNC))
        tuning_cfg = KernelTuningConfig(func_cfg, *constexpr_fields(CFG_TUNING))
        gl.static_assert(validate_kernel_config(tuning_cfg))
        layout = compute_kernel_layout(tuning_cfg)
        _moe_gemm_persistent_body(
            QuantTokenTensor(
                a_ptr, a_scale_ptr, a_stride_m, a_scale_stride_m, A_SCALE_STRIDE_K
            ),
            QuantExpertTensor(
                b_ptr, b_scale_ptr, b_stride_e, B_STRIDE_K, b_stride_n,
                b_scale_stride_e, B_SCALE_STRIDE_N, B_SCALE_STRIDE_K,
            ),
            ResultTensor(
                res_ptr, res_scale_ptr, res_stride_m, RES_STRIDE_N,
                res_scale_stride_m, res_scale_stride_n,
            ),
            RoutingMeta(
                rt_expt_block_pid_map, rt_expt_hist, rt_expt_offs_raw,
                rt_expt_offs_sum, rt_gather_indx, rt_gammas, RT_N_EXPTS_ACT,
            ),
            bias_ptr,
            stride_bias_e,
            x_static_scale_ptr,
            xcd_counters,
            grid_m,
            grid_n,
            func_cfg,
            tuning_cfg,
            layout,
            CFG_N,
            CFG_K,
            NUM_K,
            NUM_SMS,
            PERSIST_MODE,
        )

    _entry.__name__ = name
    _entry.__qualname__ = name
    return gluon.jit(
        repr=make_kernel_repr(name, []),
        do_not_specialize=["grid_m", "grid_n", "NUM_K"],
    )(_entry)


_moe_gluon_gemm1_persistent = _make_persistent_kernel("_moe_gluon_gemm1_persistent")
_moe_gluon_gemm2_persistent = _make_persistent_kernel("_moe_gluon_gemm2_persistent")
