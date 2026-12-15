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

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    MX_GROUP,
    check,
    check_tile_extent,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import (
    compute_kernel_layout,
    hbm_stripe_rows,
    scale_shuffle_unit_shape,
    scale_slot_extents,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import compute_schedule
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
    "compute_layout_and_schedule",
    "validate",
    "validate_buffer_counts",
    "validate_kernel_config",
    "validate_layout",
    "validate_pipeline",
    "validate_resources",
    "validate_tile_extents",
]


@gluon.constexpr_function
def _is_pow2(x):
    return (
        isinstance(x, int)
        and not isinstance(x, bool)
        and x > 0
        and (x & (x - 1)) == 0
    )


@gluon.constexpr_function
def validate_kernel_config(tuning_cfg):
    """Validate tile geometry using the tuning config and its function config."""
    tc = tuning_cfg
    BM, BN, BK = tc.BLOCK_M.value, tc.BLOCK_N.value, tc.BLOCK_K.value
    SLOT_M, SLOT_N = tc.SLOT_M.value, tc.SLOT_N.value
    instr = tc.mfma_instr_shape.value
    warps = tc.warps_per_cta.value
    tiles_per_warp = tc.tiles_per_warp.value
    slot_nonk = (SLOT_M, SLOT_N)
    scale_block_k = BK // MX_GROUP

    check(len(instr) == 3, f"mfma_instr_shape must have length 3, got {instr}")
    check(len(warps) == 2, f"warps_per_cta must have length 2, got {warps}")
    check(
        len(tiles_per_warp) == 2,
        f"tiles_per_warp must have length 2, got {tiles_per_warp}",
    )
    check(
        BM > 0 and BN > 0 and BK > 0,
        f"BLOCK_M/N/K must be positive, got {(BM, BN, BK)}",
    )
    check(
        SLOT_M > 0 and SLOT_N > 0, f"SLOT_M/N must be positive, got {(SLOT_M, SLOT_N)}"
    )
    check(
        instr[0] > 0 and instr[1] > 0 and instr[2] > 0,
        f"mfma_instr_shape entries must be positive, got {instr}",
    )
    check(
        warps[0] > 0 and warps[1] > 0,
        f"warps_per_cta entries must be positive, got {warps}",
    )
    check(
        tiles_per_warp[0] > 0 and tiles_per_warp[1] > 0,
        f"tiles_per_warp entries must be positive, got {tiles_per_warp}",
    )
    check(
        BK % instr[2] == 0,
        f"BLOCK_K {BK} must be a multiple of MFMA K {instr[2]}",
    )
    check(BK % MX_GROUP == 0, f"BLOCK_K {BK} must be a multiple of {MX_GROUP}")
    check(BM % SLOT_M == 0, f"SLOT_M {SLOT_M} must divide BLOCK_M {BM}")
    check(BN % SLOT_N == 0, f"SLOT_N {SLOT_N} must divide BLOCK_N {BN}")
    for name, val in (
        ("BLOCK_M", BM),
        ("BLOCK_N", BN),
        ("BLOCK_K", BK),
        ("SLOT_M", SLOT_M),
        ("SLOT_N", SLOT_N),
        ("mfma_instr_shape[0]", instr[0]),
        ("mfma_instr_shape[1]", instr[1]),
        ("mfma_instr_shape[2]", instr[2]),
        ("warps_per_cta[0]", warps[0]),
        ("warps_per_cta[1]", warps[1]),
        ("tiles_per_warp[0]", tiles_per_warp[0]),
        ("tiles_per_warp[1]", tiles_per_warp[1]),
    ):
        check(_is_pow2(val), f"{name} ({val}) must be a power of two")
    for idx in (0, 1):
        axis = "MN"[idx]
        slot, gran = slot_nonk[idx], instr[idx] * warps[idx] * tiles_per_warp[idx]
        check(
            slot % gran == 0,
            f"SLOT_{axis} {slot} must be a multiple of "
            f"instr[{idx}]*warps[{idx}]*tiles[{idx}] = {gran}",
        )
        if not tc.preshuffled(idx, True):
            continue
        tile = (BM, BN)[idx]
        nonk, sk, stage_k = scale_slot_extents(tc, idx, preshuffled=True)
        check(
            tile >= nonk >= slot,
            f"BLOCK_{axis} >= SCALE_SLOT_{axis} >= SLOT_{axis} is required",
        )
        check(
            tile % nonk == 0 and nonk % slot == 0,
            f"SCALE_SLOT_{axis} must divide BLOCK_{axis} and be a multiple of "
            f"SLOT_{axis}",
        )
        check(
            _is_pow2(nonk),
            f"SCALE_SLOT_{axis} ({nonk}) must be a power of two",
        )
        unit_nonk, unit_k = scale_shuffle_unit_shape(BM, idx)
        check(
            nonk % unit_nonk == 0,
            f"SCALE_SLOT_{axis} must contain whole {unit_nonk}-row stripes",
        )
        check(
            sk >= stage_k,
            f"SCALE_SLOT_K must be at least {unit_k} (K{unit_k * MX_GROUP}) and at least BLOCK_K / 32",
        )
        check(
            _is_pow2(sk) and sk % scale_block_k == 0 and sk % unit_k == 0,
            "SCALE_SLOT_K must be a power of two and a multiple of BLOCK_K / 32",
        )
    return True


@gluon.constexpr_function
def validate_tile_extents(tuning_cfg, *, N=None, K=None):
    """Check that the supplied launch extents contain whole tiles."""
    if K is not None:
        check_tile_extent(K, tuning_cfg.BLOCK_K.value, "K")
    if N is not None:
        check_tile_extent(N, tuning_cfg.BLOCK_N.value, "N")
    return True


@gluon.constexpr_function
def compute_layout_and_schedule(func_cfg, tuning_cfg, K, *, N=None):
    """Build a tile's layout and schedule from its paired configs.

    Tile geometry is checked before layout construction. Pass N to also check
    the launch extents, resources and the schedule's minimum K.
    """
    validate_kernel_config(tuning_cfg)
    layout = compute_kernel_layout(tuning_cfg, func_cfg)
    if N is not None:
        _validate_launch(tuning_cfg, N, K, layout)
    schedule = compute_schedule(tuning_cfg, layout, K)
    if N is not None:
        validate_pipeline(tuning_cfg, layout, K, schedule)
    return layout, schedule


@gluon.constexpr_function
def validate(tc, N, K, layout=None):
    """Validate the configs, layout and launch extents."""
    validate_kernel_config(tc)
    if layout is None:
        layout = compute_kernel_layout(tc)
    return _validate_launch(tc, N, K, layout)


@gluon.constexpr_function
def _validate_launch(tc, N, K, layout):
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
                not fc.has_scale(idx) or layout.component_slot_span.value[2 * idx + 1][1] == 1,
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

    validate_tile_extents(tc, N=N, K=K)

    # -- preshuffled scale K extent --
    for idx in (0, 1):
        if tc.preshuffled(idx, True):
            check(
                K // MX_GROUP % layout.component_slot_extents.value[2 * idx + 1][1] == 0,
                "K must contain complete SCALE_SLOT_K tiles",
            )

    # -- preshuffled A scale tile: whole stripes and MFMA 16x16x128 --
    if tc.preshuffled(0, True):
        unit_nonk, _ = scale_shuffle_unit_shape(tc.BLOCK_M.value, 0)
        nonk = layout.component_slot_extents.value[1][0]
        check(
            nonk > 0 and nonk % unit_nonk == 0,
            f"A_SCALE_SORTED_PRESHUFFLED needs the A scale slot M extent ({nonk}) to be a "
            f"positive multiple of {unit_nonk}",
        )
        check(
            list(instr) == [16, 16, 128]
            and tc.BLOCK_M.value % unit_nonk == 0
            and tc.SLOT_M.value % unit_nonk == 0,
            "A_SCALE_SORTED_PRESHUFFLED requires MFMA 16x16x128 "
            f"and whole {unit_nonk}-row A stripes",
        )
        check(
            unit_nonk == 16 or BK != 128 or tiles[0] >= 2,
            "A_SCALE_SORTED_PRESHUFFLED with BLOCK_K 128 needs tiles_per_warp M >= 2 for "
            f"the A scale slot (got {tiles[0]})",
        )

    # -- preshuffled B scale tile: whole 32-row stripes --
    if tc.preshuffled(1, True):
        nonk = layout.component_slot_extents.value[3][0]
        check(
            nonk > 0 and nonk % 32 == 0,
            f"B_SCALE_PRESHUFFLED needs the B scale slot N extent ({nonk}) to be a "
            "positive multiple of 32",
        )
        check(
            tc.SLOT_N.value % 32 == 0,
            f"B_SCALE_PRESHUFFLED needs SLOT_N ({tc.SLOT_N.value}) to be a "
            "multiple of 32 (whole 32-row scale stripes)",
        )
        check(
            instr[2] == 128,
            f"B_SCALE_PRESHUFFLED needs MFMA K 128 for the B scale slot (got {instr[2]})",
        )
        # K128 needs both 16-row halves of a 32-row stripe in one wave
        # (tiles_per_warp N >= 2).
        check(
            BK != 128 or tiles[1] >= 2,
            "B_SCALE_PRESHUFFLED with BLOCK_K 128 needs tiles_per_warp N >= 2 for "
            f"the B scale slot (got {tiles[1]})",
        )

    for idx in (0, 1):
        if tc.preshuffled(idx):
            axis = "MN"[idx]
            block = tc.BLOCK_M.value if idx == 0 else BN
            slot = tc.SLOT_M.value if idx == 0 else tc.SLOT_N.value
            flag = "A_PAYLOAD_SORTED_PRESHUFFLED" if idx == 0 else "B_PRESHUFFLED"
            copy = layout.component_copy_unit.value[2 * idx]
            unit_nonk = hbm_stripe_rows(copy)
            unit_k = copy.layout[0] // fc.operand_storage_ty(idx).primitive_bitwidth
            pk = layout.component_block_k_storage.value[2 * idx]
            pk_bytes = pk * fc.operand_storage_ty(idx).primitive_bitwidth // 8
            check(
                block % unit_nonk == 0 and slot % unit_nonk == 0,
                f"{flag} needs BLOCK_{axis} ({block}) and SLOT_{axis} "
                f"({slot}) to be multiples of the 16-row block",
            )
            check(
                pk % unit_k == 0,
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

    # -- sorted-preshuffled output scales: only the MXFP8 store writes them --
    if tc.OUT_SCALE_SORTED_PRESHUFFLED.value:
        check(
            fc.output_quant.value == DtypeQuant.MXFP8,
            "OUT_SCALE_SORTED_PRESHUFFLED needs the fused MXFP8 output quant, got "
            f"output_quant {fc.output_quant.value}",
        )
        out_n = N // fc.activation_reduction_n()
        out_block_m = tc.OUT_SCALE_BLOCK_M.value or tc.BLOCK_M.value
        unit_nonk, unit_k = scale_shuffle_unit_shape(out_block_m, 0)
        unit_k *= MX_GROUP
        check(
            out_block_m % unit_nonk == 0 and out_n % unit_k == 0,
            f"OUT_SCALE_SORTED_PRESHUFFLED writes whole K{unit_k} runs of {unit_nonk} rows: "
            f"the output width {out_n} must be a multiple of {unit_k}",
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

    ``schedule`` is ``compute_schedule(tc, layout, K)``; a caller that already holds it passes
    it in, anything else gets one built here once the ring depths are known to be
    sound.
    """
    validate_buffer_counts(tc)
    if schedule is None:
        schedule = compute_schedule(tc, layout, K)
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
