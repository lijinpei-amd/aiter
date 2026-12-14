# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon (gfx950 / CDNA4) MoE grouped GEMM body and helpers.

The entry points in :mod:`._entry` build the layout and call this body:

* :func:`_moe_gluon_gemm1` -- gemm1 + fused activation. Gathers tokens according to the
  routing metadata and writes its output contiguously (dense, expert-sorted
  ``[n_gates, I]``), optionally already quantised to gemm2's operand-A format.
* :func:`_moe_gluon_gemm2` -- gemm2 + router-combine-weight multiply. Reads
  contiguously, multiplies by ``gammas``, writes contiguously.

They differ only in the ``KernelFuncConfig`` instantiated in-kernel. The reduce/combine
step stays in the existing ``moe/reduce.py::reduce_grouped``.

Operand dtypes are independent -- everything derived from one (LDS element type, tile
shape, copy width, ``k_width``, the MFMA shape) is per operand, because the mixed pairs
are real:

===============  =============  ==================================================
 A                B              dot
===============  =============  ==================================================
 MXFP4            MXFP4          mfma_scaled e2m1 x e2m1        (a4w4)
 MXFP8            MXFP8          mfma_scaled e4m3 x e4m3        (a8w8)
 MXFP8 / FP8      MXFP4          mfma_scaled e4m3 x e2m1        (a8w4)
 BF16             BF16           mfma
 BF16             MXFP4          unsupported -- refused by gluon_supported and dot_kind
===============  =============  ==================================================

FP8 without a scale still goes through ``mfma_scaled`` with ``a_scale=None``: the
backend folds the synthesized unit scales back into ``V_MFMA_*_F8F6F4`` and only that
path reaches the double-rate K=64/128 pipes. Its per-tensor scale is applied to the raw
accumulator in the epilogue instead.

Memory layout contract (the wrapper hard-asserts it), with ``pack`` = 2 for MXFP4 and
1 otherwise:

* activations  ``(M, K/pack)`` row-major, ``stride(-1) == 1``
* weights      ``(E, K/pack, N)`` with ``stride(-2) == 1``  (K contiguous)
* scales       ``(E, K/32, N)`` strided view, K contiguous, strides carried explicitly,
               or the ``CDNA4_SCALE`` tile ``(E, K, N/32)`` that the caller made with
               ``shuffle_scale_moe``. The host never copies the weight scales.
* stage 1: ``N = 2*I``, ``K = H``; stage 2: ``N = H``, ``K = I``
* stage 1 gate/up arrive pre-fused, in one of two packings along N, selected by
  ``KernelFuncConfig.weight_gu_hbm_layout``:

  - ``INTERLEAVED`` (default) -- column-interleaved, even = gate, odd = up
  - ``SPLIT`` -- whole halves, gate in ``[0, I)`` and up in ``[I, 2I)``. An N slot
    is then one entire operand side, so the activation pairs two accumulator *tiles*
    with identical layouts instead of two registers within a lane's quad, and a warp's
    32 emitted channels are exactly one MX group. See ``KernelLayout.n_start``. The
    caller permutes weights, weight scales and bias with
    ``activations.py::gate_up_split_perm``; the emitted output is bit-identical either
    way.

``N`` and ``K`` remain compile-time layout parameters. ``NUM_K`` is a separate
runtime scalar controlling the main loop and remainder. Buffer depths, prologue
predicates and drain predicates are compile-time, independent of that loop bound.

There is no split-K (``moe_op_gemm_a4w4.py`` already hardcodes ``split_k == 1``), and
fusing the activation and the output quant into the epilogue forecloses turning it back
on -- partial sums cannot be activated, and the MX group amax needs the final value.
The output buffer still carries the leading ``(1, M, N)`` axis that ``reduce_grouped``
indexes.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx950.moe._epilogue import (
    _epilogue_store,
    _EpilogueOutputs,
    _stage_epilogue_inputs,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import require_constexpr
from aiter.ops.triton._gluon_kernels.gfx950.moe._lds import LDSManager
from aiter.ops.triton._gluon_kernels.gfx950.moe._pipeline import (
    _drain_buffered_pipeline,
    _last_mfma,
    _PipelineConst,
    _PipelinePointers,
    _PipelineRegFragments,
    _run_buffered_pipeline,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import Schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    TileSched,
    WeightGuHbmLayout,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._validate import (
    validate,
    validate_pipeline,
)
from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
    remap_xcd_chunked,
)

_TS_XCD_GROUP_M: gl.constexpr = gl.constexpr(int(TileSched.XCD_GROUP_M))
_TS_GROUP_M: gl.constexpr = gl.constexpr(int(TileSched.GROUP_M))
_TS_XCD_EXPERT_NMAJOR: gl.constexpr = gl.constexpr(int(TileSched.XCD_EXPERT_NMAJOR))
_TS_XCD_EXPERT_NMAJOR_SNAKE: gl.constexpr = gl.constexpr(
    int(TileSched.XCD_EXPERT_NMAJOR_SNAKE)
)
_WEIGHT_GU_SPLIT: gl.constexpr = gl.constexpr(int(WeightGuHbmLayout.SPLIT))


@gluon.jit
def _moe_gemm_body(
    a,  # QuantTokenTensor
    b,  # QuantExpertTensor
    res,  # ResultTensor
    rt,  # RoutingMeta
    bias_hbm_ptr,
    stride_bias_e,
    x_static_scale_hbm_ptr,
    grid_m,
    grid_n,
    func_cfg,
    tuning_cfg,
    layout,
    N: gl.constexpr,
    K: gl.constexpr,
    NUM_K,
    half_cfg=None,
    half_layout=None,
):
    """Map the program to its tile and run the tile.

    ``half_cfg`` and ``half_layout`` are the half-height tile's config and layout, or
    None. With them, an M block that holds at most ``half_cfg.BLOCK_M`` rows runs that
    tile instead of the ``tuning_cfg`` one. The N grid is then the half-height tile's,
    and the ``tuning_cfg`` tile covers its N block in ``half_cfg.BLOCK_N /
    tuning_cfg.BLOCK_N`` passes.
    """
    gl.static_assert(tuning_cfg.HALF_M_TILE == (half_cfg is not None))
    pid = gl.program_id(0)
    if require_constexpr(
        tuning_cfg.TILE_SCHED == _TS_XCD_EXPERT_NMAJOR
        or tuning_cfg.TILE_SCHED == _TS_XCD_EXPERT_NMAJOR_SNAKE
    ):
        # Drop padded tail first so remap_xcd is a bijection over real tiles.
        unpadded_m = gl.load(rt.expt_offs_sum)
        total_tiles = unpadded_m * grid_n
        if pid >= total_tiles:
            return
        if require_constexpr(tuning_cfg.XCD_CHUNK_SIZE > 0):
            rp = remap_xcd_chunked(
                pid,
                total_tiles,
                tuning_cfg.NUM_XCDS,
                tuning_cfg.XCD_CHUNK_SIZE,
            )
        else:
            rp = remap_xcd(pid, total_tiles, tuning_cfg.NUM_XCDS)
        # Every expert occupies a contiguous span in expt_block_pid_map with
        # block_id = 0..bpe_e-1, so m_probe = rp // grid_n identifies the expert
        # without extra HBM loads.
        m_probe = rp // grid_n
        expt_data = gl.load(rt.expt_block_pid_map + m_probe)
        if expt_data == -1:
            return
        expt_id = expt_data & 0x0000FFFF
        block_probe = (expt_data.to(gl.uint32) >> 16).to(gl.int32)
        expt_m_start = m_probe - block_probe
        M_e = gl.load(rt.expt_hist + expt_id)
        start_m = gl.load(rt.expt_offs_raw + expt_id)
        bpe_e = (M_e + tuning_cfg.BLOCK_M - 1) // tuning_cfg.BLOCK_M
        e_local = rp - expt_m_start * grid_n
        if require_constexpr(tuning_cfg.GROUP_M == 0):
            pid_n = e_local // bpe_e
            block_id = e_local - pid_n * bpe_e
        else:
            gm = gl.minimum(bpe_e, tuning_cfg.GROUP_M)
            num_in_grp = gm * grid_n
            grp_id = e_local // num_in_grp
            first_m = grp_id * gm
            gs_m = gl.minimum(bpe_e - first_m, gm)
            rem = e_local - first_m * grid_n
            pid_n = rem // gs_m
            block_id = first_m + (rem - pid_n * gs_m)
            if require_constexpr(tuning_cfg.TILE_SCHED == _TS_XCD_EXPERT_NMAJOR_SNAKE):
                pid_n = gl.where((grp_id & 1) != 0, grid_n - 1 - pid_n, pid_n)
        pid_m = expt_m_start + block_id
    else:
        if require_constexpr(tuning_cfg.TILE_SCHED == _TS_XCD_GROUP_M):
            # Drop the padded tiles first so the swizzle is a bijection over real work; a
            # grid-persistent mode would forfeit this early return, which is why it is out
            # of scope here.
            unpadded_m = gl.load(rt.expt_offs_sum)
            total_tiles = unpadded_m * grid_n
            if pid >= total_tiles:
                return
            if require_constexpr(tuning_cfg.XCD_CHUNK_SIZE > 0):
                pid = remap_xcd_chunked(
                    pid,
                    total_tiles,
                    tuning_cfg.NUM_XCDS,
                    tuning_cfg.XCD_CHUNK_SIZE,
                )
            else:
                pid = remap_xcd(pid, total_tiles, tuning_cfg.NUM_XCDS)
            pid_m, pid_n = pid_grid(pid, unpadded_m, grid_n, tuning_cfg.GROUP_M)
        elif require_constexpr(tuning_cfg.TILE_SCHED == _TS_GROUP_M):
            pid_m, pid_n = pid_grid(pid, grid_m, grid_n, tuning_cfg.GROUP_M)
        else:
            pid_m = pid // grid_n
            pid_n = pid % grid_n

        expt_data = gl.load(rt.expt_block_pid_map + pid_m)
        if expt_data == -1:
            # No work. Nothing has been committed yet, so no async group is left dangling.
            return
        expt_id = expt_data & 0x0000FFFF
        block_id = (expt_data.to(gl.uint32) >> 16).to(gl.int32)
        M_e = gl.load(rt.expt_hist + expt_id)
        start_m = gl.load(rt.expt_offs_raw + expt_id)
    if require_constexpr(half_cfg is not None):
        # The tiles share the tile order. The half-height tile's N block covers
        # whole tuning_cfg N blocks (GEMM1: the same BLOCK_N).
        gl.static_assert(tuning_cfg.BLOCK_M == 2 * half_cfg.BLOCK_M)
        gl.static_assert(half_cfg.BLOCK_N % tuning_cfg.BLOCK_N == 0)
        if M_e - block_id * tuning_cfg.BLOCK_M <= half_cfg.BLOCK_M:
            # M block 2 * block_id of half_cfg.BLOCK_M rows holds the same rows.
            # Sorted-shuffled A scales and preshuffled A/output payloads in BLOCK_M
            # blocks are addressed by pid_m * BLOCK_M.
            _moe_gemm_tile(
                a,
                b,
                res,
                rt,
                bias_hbm_ptr,
                stride_bias_e,
                x_static_scale_hbm_ptr,
                2 * pid_m,
                pid_n,
                expt_id,
                2 * block_id,
                M_e,
                start_m,
                func_cfg,
                half_cfg,
                half_layout,
                N,
                K,
                NUM_K * tuning_cfg.BLOCK_K // half_cfg.BLOCK_K,
            )
            return
        N_PASSES: gl.constexpr = half_cfg.BLOCK_N // tuning_cfg.BLOCK_N
    else:
        N_PASSES: gl.constexpr = 1
    if require_constexpr(N_PASSES == 1):
        _moe_gemm_tile(
            a,
            b,
            res,
            rt,
            bias_hbm_ptr,
            stride_bias_e,
            x_static_scale_hbm_ptr,
            pid_m,
            pid_n,
            expt_id,
            block_id,
            M_e,
            start_m,
            func_cfg,
            tuning_cfg,
            layout,
            N,
            K,
            NUM_K,
        )
    else:
        # A runtime loop keeps one copy of the tile's code.
        for n_pass in range(N_PASSES):
            if n_pass > 0:
                # Drain all LDS reads from the prior pass before refilling LDS.
                gl.barrier()
            _moe_gemm_tile(
                a,
                b,
                res,
                rt,
                bias_hbm_ptr,
                stride_bias_e,
                x_static_scale_hbm_ptr,
                pid_m,
                pid_n * N_PASSES + n_pass,
                expt_id,
                block_id,
                M_e,
                start_m,
                func_cfg,
                tuning_cfg,
                layout,
                N,
                K,
                NUM_K,
            )


@gluon.jit
def _moe_gemm_tile(
    a,  # QuantTokenTensor
    b,  # QuantExpertTensor
    res,  # ResultTensor
    rt,  # RoutingMeta
    bias_hbm_ptr,
    stride_bias_e,
    x_static_scale_hbm_ptr,
    pid_m,
    pid_n,
    expt_id,
    block_id,
    M_e,
    start_m,
    func_cfg,
    tuning_cfg,
    layout,
    N: gl.constexpr,
    K: gl.constexpr,
    NUM_K,
):
    """Compute one tile: M block ``block_id`` of expert ``expt_id`` (``BLOCK_M`` rows
    of ``tuning_cfg``) by N block ``pid_n``, then run its epilogue. ``pid_m`` is the
    block's index in ``BLOCK_M`` blocks, which addresses sorted A scales."""
    gl.static_assert(validate(tuning_cfg, N, K, layout))
    schedule = Schedule(tuning_cfg, layout, K)
    gl.static_assert(validate_pipeline(tuning_cfg, layout, K, schedule))

    # Issued right after the routing scalars it depends on: the gather's table loads are
    # the longest-latency thing in the prologue, so everything below overlaps with them.
    a_hbm_offs = layout.payload_hbm_offsets(
        0, a, pid_m, N, K, func_cfg, tuning_cfg, rt, block_id, M_e, start_m
    )

    # Buffer ops carry a 32-bit offset (2 GB window) and V4-Pro's stacked gemm1 weight is
    # ~8.5 GB, so the expert stride is folded into the scalar base in 64-bit; a single
    # expert is ~22 MB and fits comfortably.
    b_hbm_ptr = b.ptr + expt_id.to(gl.int64) * b.stride_e
    if require_constexpr(func_cfg.has_scale(0)):
        a_scale_hbm_ptr = a.scale_ptr
    else:
        a_scale_hbm_ptr: gl.constexpr = None
    if require_constexpr(func_cfg.has_scale(1)):
        b_scale_hbm_ptr = b.scale_ptr + expt_id.to(gl.int64) * b.scale_stride_e
    else:
        b_scale_hbm_ptr: gl.constexpr = None

    b_hbm_offs = layout.payload_hbm_offsets(1, b, pid_n, N, K, func_cfg, tuning_cfg)

    a_scale_hbm_offs = layout.scale_hbm_offsets(
        0, a, pid_m, N, K, func_cfg, tuning_cfg, rt, block_id, M_e, start_m
    )
    b_scale_hbm_offs = layout.scale_hbm_offsets(1, b, pid_n, N, K, func_cfg, tuning_cfg)

    lds_ptrs = LDSManager.alloc(func_cfg, tuning_cfg, layout)

    # per-fill pointer bumps (K is the contiguous axis of every operand)
    a_step: gl.constexpr = layout.payload_hbm_step(0)
    b_step: gl.constexpr = layout.payload_hbm_step(1)
    s_step: gl.constexpr = layout.scale_block_k

    hbm_ptrs = _PipelinePointers(
        a.ptr,
        b_hbm_ptr,
        a_scale_hbm_ptr,
        b_scale_hbm_ptr,
    )
    # The scale strides only exist on a quantised operand, so they can only be read
    # behind the same predicate that guards every other use of them.
    if require_constexpr(func_cfg.has_scale(0)):
        a_scale_stride_k: gl.constexpr = a.scale_stride_k
    else:
        a_scale_stride_k: gl.constexpr = None
    if require_constexpr(func_cfg.has_scale(1)):
        b_scale_stride_k: gl.constexpr = b.scale_stride_k
    else:
        b_scale_stride_k: gl.constexpr = None
    pc = _PipelineConst(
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
    )

    hbm_ptrs, buffers, regs = _run_buffered_pipeline(pc, hbm_ptrs, NUM_K)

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

    # Shallower streams finish their remaining fills during the drain. The final
    # MFMA is separate and consumes only the fragments already in registers.
    # Fuse its activation where supported by the live step.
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

    # Hoisted out of the pane loop: one scalar load, not one per tile.
    if require_constexpr(func_cfg.has_x_static_scale):
        x_static_scale = gl.load(x_static_scale_hbm_ptr)
    else:
        x_static_scale: gl.constexpr = None
    if require_constexpr(schedule.epilogue_wait() is not None):
        # Retire the epilogue copies and any newer operand groups issued during
        # the drain. The cooperative fill needs a barrier before each warp reads
        # its slot. Under FUSE this also makes bias available to the final
        # MFMA's activation; that step issues no further copies or waits.
        gl.amd.cdna4.async_copy.wait_group(schedule.epilogue_wait())
        gl.barrier()

    if require_constexpr(FUSE):
        bias_tiles = epi.bias_tiles(pid_n, N, func_cfg, tuning_cfg, layout)
        acc = _last_mfma(
            pc,
            regs,
            FUSE=True,
            bias_tiles=bias_tiles,
            x_static_scale=x_static_scale,
        )
    else:
        bias_tiles: gl.constexpr = None
        acc = regs.acc

    if require_constexpr(tuning_cfg.OUT_PAYLOAD_SORTED_PRESHUFFLED):
        # Sorted-preshuffled output payloads are addressed by the padded block pid_m,
        # not by the expert's raw row offset.
        y_hbm_ptr = res.ptr
    else:
        y_hbm_ptr = res.ptr + start_m.to(gl.int64) * res.stride_m
    if require_constexpr(tuning_cfg.OUT_SCALE_SORTED_SHUFFLED):
        # Sorted-shuffled output scales are addressed by the padded block pid_m, not
        # by the expert's raw row offset.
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
