# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Bias, activation, quantization, and output stores for gfx950 Gluon MoE GEMMs."""

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton._triton_kernels.moe.activations import (
    _swiglu,
    _swiglu_combine,
    _swiglu_pair,
)
from aiter.ops.triton.utils.common_utils import strip_annotate

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import MX_GROUP_CE as MX_GROUP
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import optional as _opt
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import require_constexpr
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import scale_shuffle_unit_shape
from aiter.ops.triton._gluon_kernels.gfx950.moe._quant import (
    mxfp4_quant_gluon,
    mxfp8_quant_gluon,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    DtypeQuant,
    Pane,
    WeightGuHbmLayout,
)

_DQ_MXFP4: gl.constexpr = gl.constexpr(int(DtypeQuant.MXFP4))
_DQ_MXFP8: gl.constexpr = gl.constexpr(int(DtypeQuant.MXFP8))
_WEIGHT_GU_SPLIT: gl.constexpr = gl.constexpr(int(WeightGuHbmLayout.SPLIT))


@gluon.constexpr_function
def _field(value):
    """An aggregate field value: a tensor as is, a raw value as a constexpr."""
    return value if isinstance(value, gl.tensor) else gl.constexpr(value)


@aggregate
@strip_annotate
class _EpilogueInputs:
    """Optional epilogue vectors, in HBM and, when staged, in LDS."""

    bias_hbm_base: gl.tensor | gl.constexpr
    gammas_hbm_ptr: gl.tensor | gl.constexpr
    gamma_lds_ptr: gl.shared_memory_descriptor | gl.constexpr
    bias_lds_ptr: gl.shared_memory_descriptor | gl.constexpr

    @gluon.constexpr_function
    def __init__(self, bias_hbm_base, gammas_hbm_ptr, gamma_lds_ptr, bias_lds_ptr):
        self.bias_hbm_base = _opt(bias_hbm_base)
        self.gammas_hbm_ptr = _opt(gammas_hbm_ptr)
        self.gamma_lds_ptr = _opt(gamma_lds_ptr)
        self.bias_lds_ptr = _opt(bias_lds_ptr)

    @gluon.jit
    def bias_tiles(self, pid_n, N, func_cfg, tuning_cfg, layout):
        """The bias of the CTA tile, one tensor per N slot, or () when no bias applies.

        The bias does not change with mi. It is read from LDS when staged, else from
        HBM, in the N slice layout of the accumulator.
        """
        SLOT_N: gl.constexpr = tuning_cfg.SLOT_N
        NN: gl.constexpr = layout.num_n_slots
        RFL: gl.constexpr = layout.dot_result_fragment_layout
        out = ()
        if require_constexpr(func_cfg.applies_bias()):
            for hn in gl.static_range(NN):
                if require_constexpr(self.bias_lds_ptr is not None):
                    out = out + (
                        self.bias_lds_ptr.slice(hn * SLOT_N, SLOT_N).load(
                            gl.SliceLayout(0, RFL)
                        ),
                    )
                else:
                    out = out + (
                        gl.load(
                            self.bias_hbm_base
                            + layout.n_start(pid_n, hn, N)
                            + gl.arange(0, SLOT_N)
                        ),
                    )
        return out

    @gluon.jit
    def gamma_tiles(self, block_id, M_e, func_cfg, tuning_cfg, layout):
        """The gammas of the CTA tile from HBM, one tensor per M slot.

        Returns () when the gammas are staged in LDS. Only the layout of the activation
        output can read them, so :func:`_epilogue_pane` reads them from LDS itself.
        """
        BM: gl.constexpr = tuning_cfg.BLOCK_M
        SLOT_M: gl.constexpr = tuning_cfg.SLOT_M
        NM: gl.constexpr = layout.num_m_slots
        out = ()
        if require_constexpr(func_cfg.applies_gammas() and self.gamma_lds_ptr is None):
            for hm in gl.static_range(NM):
                hoffs = BM * block_id + hm * SLOT_M + gl.arange(0, SLOT_M)
                out = out + (
                    gl.load(self.gammas_hbm_ptr + hoffs, mask=hoffs < M_e, other=0.0),
                )
        return out


@aggregate
@strip_annotate
class _EpilogueOutputs:
    """Where the epilogue stores: the result and, with an MX output quant, its scales.

    The pointers are at the first row of the expert, except for sorted-preshuffled
    payloads and sorted-preshuffled scales, which are addressed in the padded block space
    of the launch.
    """

    y_hbm_ptr: gl.tensor
    y_stride_m: gl.tensor | gl.constexpr
    y_stride_n: gl.tensor | gl.constexpr
    ys_hbm_ptr: gl.tensor | gl.constexpr
    ys_stride_m: gl.tensor | gl.constexpr
    ys_stride_n: gl.tensor | gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self, y_hbm_ptr, y_stride_m, y_stride_n, ys_hbm_ptr, ys_stride_m, ys_stride_n
    ):
        # A stride that Triton specialized to 1, or an absent scale pointer, arrives
        # here as a raw value; the fields hold it as a constexpr.
        self.y_hbm_ptr = y_hbm_ptr
        self.y_stride_m = _field(y_stride_m)
        self.y_stride_n = _field(y_stride_n)
        self.ys_hbm_ptr = _field(ys_hbm_ptr)
        self.ys_stride_m = _field(ys_stride_m)
        self.ys_stride_n = _field(ys_stride_n)


@gluon.jit
def _stage_epilogue_inputs(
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
):
    """Prepare the bias and gammas that the epilogue applies, and copy them into LDS.

    The caller issues the copies before the pipeline drain, so they overlap its MFMAs.
    The buffers are allocated here, so the allocator sees that they do not overlap the
    buffers of the K loop.
    """
    BM: gl.constexpr = tuning_cfg.BLOCK_M
    BN: gl.constexpr = tuning_cfg.BLOCK_N
    if require_constexpr(func_cfg.applies_bias()):
        bias_hbm_base = bias_hbm_ptr + expt_id.to(gl.int64) * stride_bias_e
    else:
        bias_hbm_base: gl.constexpr = None
    if require_constexpr(func_cfg.applies_gammas()):
        gammas_hbm_ptr = rt.gammas + start_m
    else:
        gammas_hbm_ptr: gl.constexpr = None

    # buffer_load_to_shared moves exactly 32 or 128 bits per thread. So the gammas
    # vector has one element per thread (EPI_T), and the rows after BLOCK_M are unused.
    EPI_T: gl.constexpr = layout.epilogue_threads
    EPI_LDS: gl.constexpr = layout.epilogue_inputs_via_lds
    if require_constexpr(EPI_LDS and func_cfg.applies_gammas()):
        gamma_lds_ptr = gl.allocate_shared_memory(
            gl.float32,
            [EPI_T],
            layout=layout.epilogue_input_lds_layout,
        )
    else:
        gamma_lds_ptr: gl.constexpr = None
    if require_constexpr(EPI_LDS and func_cfg.applies_bias()):
        bias_lds_ptr = gl.allocate_shared_memory(
            gl.float32,
            [BN],
            layout=layout.epilogue_input_lds_layout,
        )
    else:
        bias_lds_ptr: gl.constexpr = None

    if require_constexpr(EPI_LDS):
        if require_constexpr(func_cfg.applies_gammas()):
            g_offs = BM * block_id + gl.arange(
                0,
                EPI_T,
                layout=layout.epilogue_gamma_buffer_load_lds_layout,
            )
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                gamma_lds_ptr, gammas_hbm_ptr, g_offs, mask=g_offs < M_e, other=0.0
            )
        if require_constexpr(func_cfg.applies_bias()):
            COPIES: gl.constexpr = layout.epilogue_bias_copies
            CN: gl.constexpr = BN // COPIES
            for c in gl.static_range(COPIES):
                epi_b_offs = layout.n_split_offs(
                    pid_n,
                    c * CN
                    + gl.arange(
                        0,
                        CN,
                        layout=layout.epilogue_bias_buffer_load_lds_layout,
                    ),
                    N,
                )
                # The vector is 1-D, so `.slice()` gives the view of one copy.
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    bias_lds_ptr.slice(c * CN, CN), bias_hbm_base, epi_b_offs
                )
        # Commit the copies as the groups that the schedule counts, so that only the
        # waits that read them wait for them. An empty group would take a FIFO position.
        for _ in gl.static_range(schedule.epilogue_groups):
            gl.amd.cdna4.async_copy.commit_group()
    return _EpilogueInputs(bias_hbm_base, gammas_hbm_ptr, gamma_lds_ptr, bias_lds_ptr)


@gluon.jit
def _out_n0(pid_n, ni: gl.constexpr, layout):
    """The first emitted column of N slot ``ni``.

    The CTA tile is BLOCK_N // ARN emitted columns wide: ``num_n_slots`` slots when
    interleaved, ``num_n_slots // 2`` gate/up pairs under SPLIT.
    """
    return pid_n * layout.output_block_n + ni * layout.output_n_slot


@gluon.jit
def _store_2d(
    val,
    out,
    block_id,
    mi: gl.constexpr,
    n0,
    M_e,
    tuning_cfg,
    IS_SCALE: gl.constexpr = False,
    COL_DIV: gl.constexpr = 1,
    pid_m=None,
    OUT_N: gl.constexpr = 0,
):
    """Store a 2-D tile at ``(block_id, mi, n0 // COL_DIV)`` with mask ``row < M_e``."""
    BM: gl.constexpr = tuning_cfg.BLOCK_M
    SLOT_M: gl.constexpr = tuning_cfg.SLOT_M
    L: gl.constexpr = val.type.layout
    sm = gl.arange(0, val.shape[0], layout=gl.SliceLayout(1, L))
    rows = BM * block_id + mi * SLOT_M + sm
    cols = gl.arange(0, val.shape[1], layout=gl.SliceLayout(0, L))
    ptr = out.ys_hbm_ptr if IS_SCALE else out.y_hbm_ptr
    cache: gl.constexpr = (
        tuning_cfg.result_scale_cache_modifier
        if IS_SCALE
        else tuning_cfg.result_cache_modifier
    )
    col_base = n0 if COL_DIV == 1 else n0 // COL_DIV
    if require_constexpr(not IS_SCALE and tuning_cfg.OUT_PAYLOAD_SORTED_PRESHUFFLED):
        OUT_N_STORAGE: gl.constexpr = OUT_N if COL_DIV == 1 else OUT_N // COL_DIV
        RUN: gl.constexpr = 128 // ptr.dtype.element_ty.primitive_bitwidth
        gl.static_assert(OUT_N_STORAGE % RUN == 0 and val.shape[1] % RUN == 0)
        p0 = pid_m * BM + mi * SLOT_M
        offs = (
            (p0 * OUT_N_STORAGE + col_base * 16)
            + ((sm // 16) * (OUT_N_STORAGE * 16) + (sm % 16) * RUN)[:, None]
            + ((cols // RUN) * (16 * RUN) + (cols % RUN))[None, :]
        )
        gl.amd.cdna4.buffer_store(
            val,
            ptr,
            offs,
            mask=(rows < M_e)[:, None],
            cache=cache,
        )
    else:
        stride_m = out.ys_stride_m if IS_SCALE else out.y_stride_m
        stride_n = out.ys_stride_n if IS_SCALE else out.y_stride_n
        row_offs = rows[:, None] * stride_m
        gl.amd.cdna4.buffer_store(
            val,
            ptr,
            row_offs + (col_base + cols)[None, :] * stride_n,
            mask=(rows < M_e)[:, None],
            cache=cache,
        )


@gluon.jit
def _epi_flush_staged(
    qp_lds_ptr,
    qs_lds_ptr,
    ROWS: gl.constexpr,
    mi: gl.constexpr,
    ni: gl.constexpr,
    pid_n,
    out,
    block_id,
    M_e,
    tuning_cfg,
    layout,
    pid_m=None,
    OUT_N: gl.constexpr = 0,
):
    """Store the MXFP4 payload and scales that are staged in LDS.

    They are ``ROWS`` rows from M slot ``mi``, at the emitted columns of N slot ``ni``.
    The caller puts a barrier between the staging writes and this read.
    """
    OUT_SLOT_N: gl.constexpr = layout.output_n_slot
    P_COLS: gl.constexpr = layout.quant_payload_storage_shape(ROWS, OUT_SLOT_N)[1]
    S_COLS: gl.constexpr = layout.quant_scale_shape(ROWS, OUT_SLOT_N)[1]
    PL: gl.constexpr = layout.result_store_layout(ROWS, P_COLS, 8)
    SL: gl.constexpr = layout.result_store_layout(ROWS, S_COLS, 8)
    n0 = _out_n0(pid_n, ni, layout)
    pv = gl.amd.cdna4.async_copy.load_shared_relaxed(qp_lds_ptr, PL)
    sv = gl.amd.cdna4.async_copy.load_shared_relaxed(qs_lds_ptr, SL)
    _store_2d(
        pv,
        out,
        block_id,
        mi,
        n0,
        M_e,
        tuning_cfg,
        COL_DIV=2,
        pid_m=pid_m,
        OUT_N=OUT_N,
    )
    _store_2d(
        sv, out, block_id, mi, n0, M_e, tuning_cfg, IS_SCALE=True, COL_DIV=MX_GROUP
    )


@gluon.jit
def _epilogue_pane(
    sub,
    mi: gl.constexpr,
    ni: gl.constexpr,
    bias_tiles,
    gamma_tiles,
    epi,
    out,
    block_id,
    pid_n,
    M_e,
    x_static_scale,
    func_cfg,
    tuning_cfg,
    layout,
    qp_lds_ptr=None,
    qs_lds_ptr=None,
    lin=None,
    STAGE_ROW: gl.constexpr = 0,
    GATE_PRE: gl.constexpr = False,
    pid_m=None,
    OUT_SCALE_CK1: gl.constexpr = 0,
    OUT_N: gl.constexpr = 0,
):
    """bias -> activation -> gammas -> output quant -> store, for the pane (mi, ni).

    ``sub`` is the final accumulator of the pane. Under ``WeightGuHbmLayout.SPLIT``,
    ``sub`` is the gate side (N slot ``ni``) and ``lin`` the linear side (slot
    ``ni + num_n_slots // 2``) of the same emitted columns, so the activation is
    elementwise.

    An MXFP4 output is only staged in ``qp_lds_ptr`` and ``qs_lds_ptr``, at row
    ``STAGE_ROW`` under SPLIT. The caller stores it with :func:`_epi_flush_staged`.
    """
    BM: gl.constexpr = tuning_cfg.BLOCK_M
    SLOT_M: gl.constexpr = tuning_cfg.SLOT_M
    ARN: gl.constexpr = func_cfg.activation_reduction_n()
    OUT_SLOT_N: gl.constexpr = layout.output_n_slot
    act: gl.constexpr = func_cfg.activation

    # GATE_PRE: the final drain step (_last_mfma with FUSE=True) already applied the
    # static scale, the bias and the gate activation to `sub`. `lin` still needs them.
    if require_constexpr(func_cfg.has_x_static_scale):
        # The FP8_E4M3 MMA runs with unit scales, so the per-tensor activation
        # scale is applied here, before the bias, as in the Triton kernels.
        if require_constexpr(not GATE_PRE):
            sub = sub * x_static_scale
        if require_constexpr(func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT):
            lin = lin * x_static_scale

    if require_constexpr(func_cfg.applies_bias()):
        # fp32 and per expert, on the raw N axis. Under SPLIT each side has its own.
        if require_constexpr(not GATE_PRE):
            sub = sub + bias_tiles[ni][None, :]
        if require_constexpr(func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT):
            lin = lin + bias_tiles[ni + layout.num_n_slots // 2][None, :]

    if require_constexpr(
        func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT
        and not func_cfg.applies_activation()
    ):
        # Ablation: the gate * linear reduction without the activation.
        res = sub * lin
        gl.static_assert(res.shape[1] == OUT_SLOT_N)
    elif require_constexpr(GATE_PRE):
        res = _swiglu_combine(sub, lin, act.limit, ADD_RESIDUAL=act.add_residual)
        gl.static_assert(res.shape[1] == OUT_SLOT_N)
    elif require_constexpr(func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT):
        res = _swiglu_pair(
            sub,
            lin,
            act.alpha,
            act.limit,
            ADD_RESIDUAL=act.add_residual,
            FAST_RCP=tuning_cfg.ACT_FAST_RCP,
        )
        gl.static_assert(res.shape[1] == OUT_SLOT_N)
    elif require_constexpr(
        func_cfg.has_activation() and not func_cfg.applies_activation()
    ):
        # Ablation: the reshape/split reduction of _swiglu without the activation.
        gate, linear = tl.split(tl.reshape(sub, (sub.shape[0], sub.shape[1] // 2, 2)))
        res = gate * linear
        gl.static_assert(res.shape[1] == OUT_SLOT_N)
    elif require_constexpr(func_cfg.has_activation()):
        res = _swiglu(
            sub,
            act.alpha,
            act.limit,
            ADD_RESIDUAL=act.add_residual,
            FAST_RCP=tuning_cfg.ACT_FAST_RCP,
        )
        gl.static_assert(res.shape[1] == OUT_SLOT_N)
    else:
        gl.static_assert(ARN == 1)
        res = sub

    if require_constexpr(func_cfg.applies_gammas()):
        if require_constexpr(epi.gamma_lds_ptr is not None):
            # Only `res.type.layout` names the layout after the activation, so the DS
            # read of the gammas is here.
            g = epi.gamma_lds_ptr.slice(mi * SLOT_M, SLOT_M).load(
                gl.SliceLayout(1, res.type.layout)
            )
        else:
            g = gamma_tiles[mi]
        res = res * g[:, None]

    out_n0 = _out_n0(pid_n, ni, layout)
    if require_constexpr(func_cfg.output_quant is None):
        out_ty: gl.constexpr = out.y_hbm_ptr.dtype.element_ty
        store_layout: gl.constexpr = layout.result_store_layout(
            SLOT_M, OUT_SLOT_N, out_ty.primitive_bitwidth
        )
        # Keep this store inline so operand emission order stays unchanged for codegen.
        val = gl.convert_layout(res.to(out_ty), store_layout, assert_trivial=False)
        sm = gl.arange(0, SLOT_M, layout=gl.SliceLayout(1, store_layout))
        sn = gl.arange(0, OUT_SLOT_N, layout=gl.SliceLayout(0, store_layout))
        rows = BM * block_id + mi * SLOT_M + sm
        if require_constexpr(tuning_cfg.OUT_PAYLOAD_SORTED_PRESHUFFLED):
            RUN: gl.constexpr = 128 // out_ty.primitive_bitwidth
            gl.static_assert(OUT_N % RUN == 0 and OUT_SLOT_N % RUN == 0)
            p0 = pid_m * BM + mi * SLOT_M
            offs = (
                (p0 * OUT_N + out_n0 * 16)
                + ((sm // 16) * (OUT_N * 16) + (sm % 16) * RUN)[:, None]
                + ((sn // RUN) * (16 * RUN) + (sn % RUN))[None, :]
            )
            gl.amd.cdna4.buffer_store(
                val,
                out.y_hbm_ptr,
                offs,
                mask=(rows < M_e)[:, None],
                cache=tuning_cfg.result_cache_modifier,
            )
        else:
            gl.amd.cdna4.buffer_store(
                val,
                out.y_hbm_ptr,
                rows[:, None] * out.y_stride_m
                + (out_n0 + sn)[None, :] * out.y_stride_n,
                mask=(rows < M_e)[:, None],
                cache=tuning_cfg.result_cache_modifier,
            )
    elif require_constexpr(func_cfg.output_quant == _DQ_MXFP8):
        # One E8M0 scale per 32 emitted columns, with the power-of-two amax scale of
        # dynamic_mxfp8_quant. One byte per value needs no LDS staging.
        gl.static_assert(OUT_SLOT_N % MX_GROUP == 0)
        LANE8: gl.constexpr = layout.quant_amax_lane_elems(SLOT_M, OUT_SLOT_N)
        x_fp8, bs = mxfp8_quant_gluon(res, OUT_SLOT_N, SLOT_M, MX_GROUP, LANE8)
        PL8: gl.constexpr = layout.result_store_layout(SLOT_M, OUT_SLOT_N, 8)
        pv = gl.convert_layout(x_fp8, PL8, assert_trivial=False)
        _store_2d(
            pv,
            out,
            block_id,
            mi,
            out_n0,
            M_e,
            tuning_cfg,
            pid_m=pid_m,
            OUT_N=OUT_N,
        )
        S8_COLS: gl.constexpr = OUT_SLOT_N // MX_GROUP
        SL8: gl.constexpr = layout.result_store_layout(SLOT_M, S8_COLS, 8)
        sv = gl.convert_layout(bs, SL8, assert_trivial=False)
        if require_constexpr(tuning_cfg.OUT_SCALE_SORTED_PRESHUFFLED):
            UNIT: gl.constexpr = scale_shuffle_unit_shape(
                tuning_cfg.OUT_SCALE_BLOCK_M or BM, 0
            )
            UNIT_NONK: gl.constexpr = UNIT[0]
            UNIT_K: gl.constexpr = UNIT[1]
            sl8 = mi * SLOT_M + gl.arange(0, SLOT_M, layout=gl.SliceLayout(1, SL8))
            sm8 = BM * block_id + sl8
            sn8 = gl.arange(0, S8_COLS, layout=gl.SliceLayout(0, SL8))
            prow = pid_m * BM + sl8
            col = out_n0 // MX_GROUP + sn8
            stripe = (prow // UNIT_NONK)[:, None]
            im_a = ((prow % UNIT_NONK) // 16)[:, None]
            n_lane = (prow % 16)[:, None]
            ku = (col // UNIT_K)[None, :]
            ikxdl = ((col % UNIT_K) // 4)[None, :]
            k_lane = (col % 4)[None, :]
            offs = (
                (((stripe * OUT_SCALE_CK1 + ku) * 4 + k_lane) * 16 + n_lane) * 4
                + ikxdl * (UNIT_NONK // 16)
                + im_a
            )
            gl.amd.cdna4.buffer_store(
                sv,
                out.ys_hbm_ptr,
                offs,
                mask=(sm8 < M_e)[:, None],
                cache=tuning_cfg.result_scale_cache_modifier,
            )
        else:
            _store_2d(
                sv, out, block_id, mi, out_n0, M_e, tuning_cfg,
                IS_SCALE=True, COL_DIV=MX_GROUP,
            )
    else:
        # The MX group is 32 emitted columns. Under SPLIT a warp holds a whole group
        # (validate() checks this), so the amax reduction stays in the wave.
        gl.static_assert(func_cfg.output_quant == _DQ_MXFP4)
        gl.static_assert(OUT_SLOT_N % MX_GROUP == 0)
        # The elements of the pane that one lane holds: the amax reduces them in the
        # lane, then across lanes.
        LANE_ELEMS: gl.constexpr = layout.quant_amax_lane_elems(SLOT_M, OUT_SLOT_N)
        payload, scale = mxfp4_quant_gluon(
            res, OUT_SLOT_N, SLOT_M, MX_GROUP, LANE_ELEMS
        )
        # Stage the packed payload in LDS, so each lane stores contiguous bytes, not
        # single bytes. Under SPLIT each mi stages into its own rows of one buffer.
        if require_constexpr(func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT):
            qp_lds_ptr = qp_lds_ptr.slice(STAGE_ROW, SLOT_M)
            qs_lds_ptr = qs_lds_ptr.slice(STAGE_ROW, SLOT_M)
        qp_lds_ptr.store(payload)
        qs_lds_ptr.store(scale)


@gluon.jit
def _epilogue_store(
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
    GATE_PRE: gl.constexpr = False,
    pid_m=None,
    bias_tiles=None,
):
    """bias -> activation -> gammas -> output quant -> store, for each pane.

    The order matches ``_triton_kernels/moe/moe_op_gemm_a4w4.py``: the clamp and the
    multiplies are in fp32, before any cast. ``acc`` holds one accumulator per pane,
    and the walk uses them one at a time, so each pane's registers are free before
    the next pane. ``out`` is an :class:`_EpilogueOutputs` and ``epi`` an
    :class:`_EpilogueInputs`.
    """
    BM: gl.constexpr = tuning_cfg.BLOCK_M
    SLOT_M: gl.constexpr = tuning_cfg.SLOT_M
    OUT_SLOT_N: gl.constexpr = layout.output_n_slot
    OUT_N: gl.constexpr = N // func_cfg.activation_reduction_n()
    OUT_SCALE_UNIT: gl.constexpr = scale_shuffle_unit_shape(
        tuning_cfg.OUT_SCALE_BLOCK_M or BM, 0
    )
    CK1: gl.constexpr = OUT_N // (OUT_SCALE_UNIT[1] * MX_GROUP)
    NN: gl.constexpr = layout.num_n_slots
    NM: gl.constexpr = layout.num_m_slots

    # The bias does not change with mi and the gammas do not change with ni.
    # Reuse bias_tiles when _last_mfma(FUSE=True) already loaded them.
    if require_constexpr(bias_tiles is None):
        bias_tiles = epi.bias_tiles(pid_n, N, func_cfg, tuning_cfg, layout)
    gamma_tiles = epi.gamma_tiles(block_id, M_e, func_cfg, tuning_cfg, layout)

    # LDS staging of the MXFP4 output. These buffers overlay the dead pipeline buffers,
    # so the LDS footprint does not grow.
    QSH: gl.constexpr = layout.quant_staging_layout
    ROT: gl.constexpr = layout.quant_staging_rotates
    QROWS: gl.constexpr = layout.quant_staging_rows
    if require_constexpr(func_cfg.output_quant == _DQ_MXFP4):
        qp_lds_ptr = gl.allocate_shared_memory(
            gl.uint8, layout.quant_payload_storage_shape(QROWS, OUT_SLOT_N), layout=QSH
        )
        qs_lds_ptr = gl.allocate_shared_memory(
            gl.uint8, layout.quant_scale_shape(QROWS, OUT_SLOT_N), layout=QSH
        )
    else:
        qp_lds_ptr: gl.constexpr = None
        qs_lds_ptr: gl.constexpr = None
    if require_constexpr(ROT):
        qp2_lds_ptr = gl.allocate_shared_memory(
            gl.uint8, layout.quant_payload_storage_shape(SLOT_M, OUT_SLOT_N), layout=QSH
        )
        qs2_lds_ptr = gl.allocate_shared_memory(
            gl.uint8, layout.quant_scale_shape(SLOT_M, OUT_SLOT_N), layout=QSH
        )
    else:
        qp2_lds_ptr: gl.constexpr = None
        qs2_lds_ptr: gl.constexpr = None

    if require_constexpr(func_cfg.weight_gu_hbm_layout == _WEIGHT_GU_SPLIT):
        # Slots [0, HALF_NN) are the gate side and [HALF_NN, NN) the matching linear
        # side of the same emitted columns.
        HALF_NN: gl.constexpr = NN // 2
        for ni in gl.static_range(HALF_NN):
            if require_constexpr(func_cfg.output_quant == _DQ_MXFP4 and ni > 0):
                # Finish reading the previous pair from LDS before reusing the buffer.
                gl.barrier()
            for mi in gl.static_range(NM):
                _epilogue_pane(
                    acc[Pane(mi, ni).linear_index(NM)],
                    mi,
                    ni,
                    bias_tiles,
                    gamma_tiles,
                    epi,
                    out,
                    block_id,
                    pid_n,
                    M_e,
                    x_static_scale,
                    func_cfg,
                    tuning_cfg,
                    layout,
                    qp_lds_ptr,
                    qs_lds_ptr,
                    lin=acc[Pane(mi, ni + HALF_NN).linear_index(NM)],
                    STAGE_ROW=mi * SLOT_M,
                    GATE_PRE=GATE_PRE,
                    pid_m=pid_m,
                    OUT_SCALE_CK1=CK1,
                    OUT_N=OUT_N,
                )
            if require_constexpr(func_cfg.output_quant == _DQ_MXFP4):
                # Each warp reads rows that other warps staged.
                gl.barrier()
                _epi_flush_staged(
                    qp_lds_ptr,
                    qs_lds_ptr,
                    BM,
                    0,
                    ni,
                    pid_n,
                    out,
                    block_id,
                    M_e,
                    tuning_cfg,
                    layout,
                    pid_m=pid_m,
                    OUT_N=OUT_N,
                )
    elif require_constexpr(ROT):
        # Store the previous pane, stage this one, then one barrier. The two banks
        # alternate, so each pane needs one barrier, not two.
        for k in gl.static_range(NM * NN):
            if require_constexpr(k > 0):
                _epi_flush_staged(
                    qp2_lds_ptr if (k - 1) % 2 else qp_lds_ptr,
                    qs2_lds_ptr if (k - 1) % 2 else qs_lds_ptr,
                    SLOT_M,
                    (k - 1) // NN,
                    (k - 1) % NN,
                    pid_n,
                    out,
                    block_id,
                    M_e,
                    tuning_cfg,
                    layout,
                    pid_m=pid_m,
                    OUT_N=OUT_N,
                )
            _epilogue_pane(
                acc[Pane(k // NN, k % NN).linear_index(NM)],
                k // NN,
                k % NN,
                bias_tiles,
                gamma_tiles,
                epi,
                out,
                block_id,
                pid_n,
                M_e,
                x_static_scale,
                func_cfg,
                tuning_cfg,
                layout,
                qp2_lds_ptr if k % 2 else qp_lds_ptr,
                qs2_lds_ptr if k % 2 else qs_lds_ptr,
                pid_m=pid_m,
                OUT_N=OUT_N,
            )
            gl.barrier()
        LK: gl.constexpr = NM * NN - 1
        _epi_flush_staged(
            qp2_lds_ptr if LK % 2 else qp_lds_ptr,
            qs2_lds_ptr if LK % 2 else qs_lds_ptr,
            SLOT_M,
            LK // NN,
            LK % NN,
            pid_n,
            out,
            block_id,
            M_e,
            tuning_cfg,
            layout,
            pid_m=pid_m,
            OUT_N=OUT_N,
        )
    else:
        for mi in gl.static_range(NM):
            for ni in gl.static_range(NN):
                _epilogue_pane(
                    acc[Pane(mi, ni).linear_index(NM)],
                    mi,
                    ni,
                    bias_tiles,
                    gamma_tiles,
                    epi,
                    out,
                    block_id,
                    pid_n,
                    M_e,
                    x_static_scale,
                    func_cfg,
                    tuning_cfg,
                    layout,
                    pid_m=pid_m,
                    OUT_SCALE_CK1=CK1,
                    OUT_N=OUT_N,
                )
