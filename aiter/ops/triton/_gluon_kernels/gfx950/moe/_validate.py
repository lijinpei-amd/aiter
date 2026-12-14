# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Build-time validation for the gfx950 Gluon MoE GEMMs.

Every precondition the kernel body then assumes, as constexpr asserts rather than
comments -- a violated one is either a miscompile or a silent over-read. The kernel
``static_assert``s these and the host runs the same functions before launch, so both
reject exactly the same configurations.

Kept apart from what it checks: the tuning config only rephrases its fields, the
layout only derives shapes and placement, and the schedule only models the pipeline.
Validation reads all three, so it sits after them in the import order.
"""

from triton.experimental import gluon

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import MX_GROUP, check
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import KernelLayout
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import Schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    LDS_CAP_BYTES,
    LDS_EPILOGUE_RESERVE_BYTES,
    LDS_USABLE_BYTES,
    DtypeQuant,
    EpilogueMode,
    SchedMode,
    TileSched,
    WaitCommitScheme,
    WarpPipeline,
    WeightGuHbmLayout,
    dq_pack_divisor,
)

__all__ = [
    "validate",
    "validate_buffer_counts",
    "validate_layout",
    "validate_pipeline",
    "validate_resources",
]


@gluon.constexpr_function
def validate(tc, N, K, layout=None):
    """Validate one build: the tuning enums, the layout and the resource budgets.

    ``layout`` is ``KernelLayout(tc)``; a caller that already holds it passes it in,
    anything else gets one computed here. That optionality is why it comes last here
    rather than right after ``tc`` as everywhere else.
    """
    if layout is None:
        layout = KernelLayout(tc)
    fc = tc.func_cfg
    BK = tc.BLOCK_K.value

    valid_dqs = (
        int(DtypeQuant.BF16),
        int(DtypeQuant.FP8_E4M3),
        int(DtypeQuant.MXFP4),
        int(DtypeQuant.MXFP8),
    )
    for idx, label in ((0, "token_dtype_quant"), (1, "expert_dtype_quant")):
        dq = fc.dtype_quant(idx)
        check(dq in valid_dqs, f"{label} {dq} is not a DtypeQuant")
    check(
        fc.output_quant.value
        in (None, int(DtypeQuant.MXFP4), int(DtypeQuant.MXFP8)),
        f"output_quant {fc.output_quant.value} must be None, MXFP4 or MXFP8",
    )
    fc.dot_kind()
    check(
        fc.epilogue.value
        in (
            int(EpilogueMode.DEFAULT),
            int(EpilogueMode.NOP_ACTIVATION),
            int(EpilogueMode.NOP),
        ),
        f"epilogue {fc.epilogue.value} is not an EpilogueMode",
    )
    check(
        fc.weight_gu_hbm_layout.value
        in (
            int(WeightGuHbmLayout.INTERLEAVED),
            int(WeightGuHbmLayout.SPLIT),
        ),
        f"{fc.weight_gu_hbm_layout.value} is not a WeightGuHbmLayout",
    )
    check(
        tc.TILE_SCHED.value
        in (
            int(TileSched.LINEAR),
            int(TileSched.GROUP_M),
            int(TileSched.XCD_GROUP_M),
            int(TileSched.XCD_EXPERT_NMAJOR),
            int(TileSched.XCD_EXPERT_NMAJOR_SNAKE),
        ),
        f"TILE_SCHED {tc.TILE_SCHED.value} is not a TileSched",
    )
    min_group_m = (
        0
        if tc.TILE_SCHED.value
        in (
            int(TileSched.XCD_EXPERT_NMAJOR),
            int(TileSched.XCD_EXPERT_NMAJOR_SNAKE),
        )
        else 1
    )
    check(
        tc.GROUP_M.value >= min_group_m,
        f"GROUP_M ({tc.GROUP_M.value}) must be at least {min_group_m}",
    )
    num_xcds = tc.NUM_XCDS.value
    chunk_size = tc.XCD_CHUNK_SIZE.value
    check(num_xcds >= 1, f"NUM_XCDS ({num_xcds}) must be at least 1")
    check(chunk_size >= 0, f"XCD_CHUNK_SIZE ({chunk_size}) must be non-negative")
    check(
        num_xcds * chunk_size < (1 << 31),
        f"XCD_CHUNK_SIZE ({chunk_size}) times NUM_XCDS ({num_xcds}) "
        "must fit in signed int32",
    )
    check(
        tc.SCHED_MODE.value
        in (
            int(SchedMode.NONE),
            int(SchedMode.IGLP_0),
            int(SchedMode.IGLP_1),
            int(SchedMode.MFMA_16),
            int(SchedMode.MFMA_8),
        ),
        f"SCHED_MODE {tc.SCHED_MODE.value} is not a SchedMode",
    )
    validate_layout(tc, layout, N, K)

    if not tc.UNROLL_EPILOGUE.value:
        for idx in (0, 1):
            check(
                not fc.has_scale(idx) or layout.scale_slot_span.value[idx][1] == 1,
                "UNROLL_EPILOGUE=False requires every active scale to advance "
                "once per payload step",
            )

    # -- warp pipelining (the inter-wave ping-pong) --
    # A pane's MFMAs are handed to TritonAMDGPUWarpPipeline as the `mfma` stage and
    # its ds_reads plus global->LDS copies as the `mem` stage. That is only a legal
    # split when the MFMAs read nothing the same pane loads, i.e. when the whole
    # BLOCK_K window is carried in registers from the previous stage. The pass also
    # rejects a wait inside a stage region, which is why the per-pane wait_group is
    # emitted before the `mfma` region rather than inside the `mem` one.
    check(
        tc.WARP_PIPELINE.value
        in (
            int(WarpPipeline.NONE),
            int(WarpPipeline.COMPILER),
        ),
        f"WARP_PIPELINE {tc.WARP_PIPELINE.value} is not a WarpPipeline: "
        f"NONE {int(WarpPipeline.NONE)}, COMPILER {int(WarpPipeline.COMPILER)}",
    )

    # -- register prefetch depth --
    # The live driver carries the complete BLOCK_K stage in registers from the
    # preceding step. There is no partial or disabled handoff after removing the
    # payload K split.
    pk = tc.VGPR_PREFETCH_K.value
    check(
        pk == BK,
        f"VGPR_PREFETCH_K must equal BLOCK_K (got {pk} vs {BK}): "
        "the pipeline carries one whole payload K stage",
    )

    # -- commit-group granularity --
    # Reject unknown schemes before building the shared copy/group schedule.
    check(
        tc.WAIT_COMMIT_SCHEME.value
        in (
            int(WaitCommitScheme.PER_OP),
            int(WaitCommitScheme.PER_PANE),
            int(WaitCommitScheme.PER_STAGE_WARP_PIPELINE),
            int(WaitCommitScheme.PER_STAGE_WHOLE),
        ),
        f"WAIT_COMMIT_SCHEME {tc.WAIT_COMMIT_SCHEME.value} is not a WaitCommitScheme: "
        f"PER_OP {int(WaitCommitScheme.PER_OP)}, "
        f"PER_PANE {int(WaitCommitScheme.PER_PANE)}, "
        f"PER_STAGE_WARP_PIPELINE {int(WaitCommitScheme.PER_STAGE_WARP_PIPELINE)}, "
        f"PER_STAGE_WHOLE {int(WaitCommitScheme.PER_STAGE_WHOLE)}",
    )

    validate_resources(tc, layout)
    return True


@gluon.constexpr_function
def validate_buffer_counts(tc):
    """Only components present in the operand formats participate."""
    for operand in (0, 1):
        for scale in (False, True):
            if scale and not tc.func_cfg.has_scale(operand):
                continue
            depth = tc.num_buffers(operand, scale)
            check(
                depth >= 2,
                f"{'A' if operand == 0 else 'B'}{'_SCALE' if scale else ''}_NUM_BUFFER "
                f"({depth}) must be at least 2",
            )
    check(tc.K_UNROLL.value >= 1, "K_UNROLL must be at least 1")
    return True


@gluon.constexpr_function
def validate_layout(tc, layout, N, K):
    """Validate storage placement and every tensor/tile shape contract."""
    fc = tc.func_cfg
    BN, BK = tc.BLOCK_N.value, tc.BLOCK_K.value
    instr = tc.mfma_instr_shape.value
    tiles = tc.tiles_per_warp.value

    check(
        tc.ALLOW_B_VIA_LDS.value or tc.preshuffled(1),
        "ALLOW_B_VIA_LDS=False requires B_PRESHUFFLED",
    )
    validate_buffer_counts(tc)

    # -- host preconditions (no N tail, no K tail; only the even case exists) --
    check(N % BN == 0, f"N {N} % BLOCK_N {BN} != 0; the wrapper must fall back")
    check(K % BK == 0, f"K {K} % BLOCK_K {BK} != 0; the wrapper must fall back")

    # -- shuffled scale K extent; KernelLayout asserts the tile and slot geometry --
    for idx in (0, 1):
        if tc.preshuffled(idx, True):
            check(
                K // MX_GROUP % layout.scale_slot_k(idx) == 0,
                "K must contain complete SCALE_SLOT_K tiles",
            )

    # -- shuffled A scale tile: whole 32-row stripes and MFMA 16x16x128 --
    if tc.preshuffled(0, True):
        nonk = layout.scale_slot_nonk(0)
        check(
            nonk > 0 and nonk % 32 == 0,
            f"A_SCALE_SORTED_SHUFFLED needs the A scale slot M extent ({nonk}) to be a "
            "positive multiple of 32",
        )
        check(
            layout.payload_a_sorted_shuffled_ok.value,
            "A_SCALE_SORTED_SHUFFLED requires MFMA 16x16x128 "
            "and whole 32-row A stripes",
        )
        check(
            BK != 128 or tiles[0] >= 2,
            "A_SCALE_SORTED_SHUFFLED with BLOCK_K 128 needs tiles_per_warp M >= 2 for "
            f"the A scale slot (got {tiles[0]})",
        )

    # -- shuffled B scale tile: whole 32-row stripes --
    if tc.preshuffled(1, True):
        nonk = layout.scale_slot_nonk(1)
        check(
            nonk > 0 and nonk % 32 == 0,
            f"B_SCALE_SHUFFLED needs the B scale slot N extent ({nonk}) to be a "
            "positive multiple of 32",
        )
        check(
            tc.SLOT_N.value % 32 == 0,
            f"B_SCALE_SHUFFLED needs SLOT_N ({tc.SLOT_N.value}) to be a "
            "multiple of 32 (whole 32-row scale stripes)",
        )
        check(
            instr[2] == 128,
            f"B_SCALE_SHUFFLED needs MFMA K 128 for the B scale slot (got {instr[2]})",
        )
        # K128 needs both 16-row halves of a 32-row stripe in one wave
        # (tiles_per_warp N >= 2).
        check(
            BK != 128 or tiles[1] >= 2,
            "B_SCALE_SHUFFLED with BLOCK_K 128 needs tiles_per_warp N >= 2 for "
            f"the B scale slot (got {tiles[1]})",
        )

    for idx in (0, 1):
        if tc.preshuffled(idx):
            # The 16x16 B blocked global offsets only stay inside the slot while
            # every extent is a whole number of 16-row, 16-byte blocks.
            axis = "MN"[idx]
            block = tc.BLOCK_M.value if idx == 0 else BN
            slot = tc.SLOT_M.value if idx == 0 else tc.SLOT_N.value
            flag = "A_PAYLOAD_SORTED_PRESHUFFLED" if idx == 0 else "B_PRESHUFFLED"
            pk = BK // fc.pack_divisor(idx)
            pk_bytes = pk * fc.operand_storage_ty(idx).primitive_bitwidth // 8
            check(
                block % 16 == 0 and slot % 16 == 0,
                f"{flag} needs BLOCK_{axis} ({block}) and SLOT_{axis} "
                f"({slot}) to be multiples of the 16-row block",
            )
            check(
                pk_bytes % 16 == 0,
                f"{flag} needs BLOCK_K/pack ({pk} elements, {pk_bytes} B) "
                "to be a multiple of the 16-byte block",
            )
            if idx == 0:
                check(
                    not fc.has_gather.value,
                    "A_PAYLOAD_SORTED_PRESHUFFLED requires sorted rows "
                    "(has_gather=False)",
                )

    # -- WeightGuHbmLayout.SPLIT: N slots partition evenly into gate and up halves --
    if fc.weight_gu_hbm_layout.value == WeightGuHbmLayout.SPLIT:
        nn = layout.num_n_slots.value
        check(
            nn >= 2 and nn % 2 == 0,
            f"WeightGuHbmLayout.SPLIT needs an even number of N slots >= 2: got "
            f"BLOCK_N {BN} / SLOT_N {tc.SLOT_N.value} = {nn}",
        )
        # The whole point of the layout: a warp's emitted N extent has to contain a
        # whole MX group, or the fused quant's amax crosses the warp boundary. That
        # extent is instr_n * tiles_per_warp_n -- warps tile *above* it, so the
        # warp count is irrelevant here.
        if fc.output_quant.value is not None:
            warp_n = instr[1] * tiles[1]
            check(
                warp_n % MX_GROUP == 0,
                f"WeightGuHbmLayout.SPLIT with a fused MX output quant needs a "
                f"warp's emitted N extent (instr_n {instr[1]} * tiles_per_warp_n "
                f"{tiles[1]} = {warp_n}) to be a multiple of {MX_GROUP}, else the "
                "amax reduction still crosses warps",
            )

    # -- the fused MX output quant groups 32 *emitted* columns, so the raw tile has
    #    to carry 32 * activation_reduction_n of them --
    elif fc.output_quant.value is not None:
        arn = fc.activation_reduction_n()
        check(
            BN % (MX_GROUP * arn) == 0,
            f"BLOCK_N {BN} must be a multiple of {MX_GROUP * arn} in raw "
            f"(pre-halving) terms so every MX group is tile-local",
        )
        check(
            tc.SLOT_N.value % (MX_GROUP * arn) == 0,
            f"SLOT_N ({tc.SLOT_N.value}) must be a multiple of {MX_GROUP * arn}",
        )

    # -- sorted-shuffled output scales: only the MXFP8 store writes them, in whole
    #    K256 runs of 8 scale columns --
    if tc.OUT_SCALE_SORTED_SHUFFLED.value:
        check(
            fc.output_quant.value == DtypeQuant.MXFP8,
            "OUT_SCALE_SORTED_SHUFFLED needs the fused MXFP8 output quant, got "
            f"output_quant {fc.output_quant.value}",
        )
        out_n = N // fc.activation_reduction_n()
        check(
            out_n % 256 == 0,
            f"OUT_SCALE_SORTED_SHUFFLED writes whole K256 runs: the output width "
            f"{out_n} must be a multiple of 256",
        )

    # -- sorted-preshuffled output payload: 16x16 B tiles in padded BLOCK_M space --
    if tc.OUT_PAYLOAD_SORTED_PRESHUFFLED.value:
        BM = tc.BLOCK_M.value
        SLOT_M = tc.SLOT_M.value
        check(
            BM % 16 == 0 and SLOT_M % 16 == 0,
            f"OUT_PAYLOAD_SORTED_PRESHUFFLED needs BLOCK_M ({BM}) and SLOT_M "
            f"({SLOT_M}) to be multiples of 16",
        )
        oq = fc.output_quant.value
        out_pack = dq_pack_divisor(oq) if oq is not None else 1
        out_elem_bytes = 1 if oq is not None else 2
        out_n = N // fc.activation_reduction_n()
        out_slot_n = layout.output_n_slot.value
        check(
            out_n % out_pack == 0 and (out_n // out_pack * out_elem_bytes) % 16 == 0,
            f"OUT_PAYLOAD_SORTED_PRESHUFFLED needs emitted storage width "
            f"({out_n} // {out_pack} * {out_elem_bytes} B) to be a multiple of 16 B",
        )
        check(
            out_slot_n % out_pack == 0
            and (out_slot_n // out_pack * out_elem_bytes) % 16 == 0,
            f"OUT_PAYLOAD_SORTED_PRESHUFFLED needs output_n_slot storage width "
            f"({out_slot_n} // {out_pack} * {out_elem_bytes} B) to be a multiple of 16 B",
        )

    return True


@gluon.constexpr_function
def validate_resources(tc, layout):
    """Validate layout-dependent LDS and accumulator resource budgets."""
    # -- resource budgets --
    lds = layout.lds_bytes.value
    check(
        lds <= LDS_USABLE_BYTES,
        f"LDS {lds} B > {LDS_USABLE_BYTES} B usable ({LDS_CAP_BYTES} cap minus "
        f"{LDS_EPILOGUE_RESERVE_BYTES} B of epilogue scratch): reduce "
        f"NUM_LDS_BUFFER ({tc.NUM_LDS_BUFFER.value}) or the block sizes",
    )
    padded_lds = layout.lds_padded_bytes(tc)
    check(
        padded_lds <= LDS_CAP_BYTES,
        f"Padded LDS {padded_lds} B > {LDS_CAP_BYTES} B hardware cap: reduce "
        f"NUM_LDS_BUFFER ({tc.NUM_LDS_BUFFER.value}) or the block sizes",
    )
    acc = layout.acc_vgprs_per_lane.value
    check(
        acc <= 256,
        f"fp32 accumulator alone needs {acc} VGPR/lane; 256 is the architectural "
        f"cap and WAVES_PER_EU=2 needs <= 256 total",
    )
    return True


@gluon.constexpr_function
def validate_pipeline(tc, layout, K, schedule=None):
    """Validate the live component rings, copy ownership and runtime-loop lower bound.

    ``schedule`` is ``Schedule(tc, layout, K)``; a caller that already holds it passes
    it in, anything else gets one built here once the ring depths are known to be
    sound.
    """
    validate_buffer_counts(tc)
    if schedule is None:
        schedule = Schedule(tc, layout, K)
    num_k = schedule.num_k.value
    depth = schedule.depth.value
    peeled = schedule.peeled.value
    unroll = schedule.unroll.value
    check(
        num_k >= depth + peeled + unroll,
        f"NUM_K ({num_k}) must be at least PIPELINE_DEPTH ({depth}) "
        f"+ PEELED ({peeled}) + UNROLL ({unroll}) = {depth + peeled + unroll}",
    )
    return True
