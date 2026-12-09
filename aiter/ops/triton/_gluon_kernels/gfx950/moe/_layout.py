# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import (
    HAS_MFMA_SCALED_PACKED,
    MX_GROUP,
    WARP_SIZE,
    check,
    require_constexpr,
    strip_annotate,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._packed_scale import (
    packed_scale_dot_layout,
    packed_scale_dot_shape,
    packed_scale_layout,
    packed_scale_lds_view_layout,
    packed_scale_sel,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_SCALE,
    LDS_CAP_BYTES,
    LDS_USABLE_BYTES,
    Component,
    DtypeQuant,
    WeightGuHbmLayout,
)

__all__ = ["KernelLayout"]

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


LDS_UNIT_K_BYTES = 128
LDS_LANE_BYTES = 16
LDS_PAD_INTERVAL_BYTES = 1024
LDS_PAD_BYTES = 32


@gluon.constexpr_function
def _pow2_bases(dim, rank, values):
    return [[v if i == dim else 0 for i in range(rank)] for v in values]


@gluon.constexpr_function
def _ramp(lo, hi):
    out = []
    v = lo
    while v < hi:
        out.append(v)
        v *= 2
    return out


@gluon.constexpr_function
def _is_pow2(x):
    return (
        isinstance(x, int)
        and not isinstance(x, bool)
        and x > 0
        and (x & (x - 1)) == 0
    )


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
def preshuffled_payload_lds_layout(shape, nk_dim, storage_bits):
    shape = [int(x) for x in shape]
    rank = len(shape)
    kd = 1 - nk_dim
    rows, k_storage = shape[nk_dim], shape[kd]
    V = LDS_LANE_BYTES * 8 // storage_bits
    K = lambda vs: _pow2_bases(kd, rank, vs)
    NK = lambda vs: _pow2_bases(nk_dim, rank, vs)
    bases = (
        K(_ramp(1, V))
        + NK(_ramp(1, 16))
        + K(_ramp(V, k_storage))
        + NK(_ramp(16, rows))
    )
    return gl.PaddedSharedLayout(
        interval_padding_pairs=[[1 << (rows * k_storage).bit_length(), 16]],
        offset_bases=bases,
        cga_layout=[],
        shape=shape,
    )


@gluon.constexpr_function
def raw_payload_lds_layout(shape, nk_dim, storage_bits):
    shape = [int(x) for x in shape]
    rank = len(shape)
    kd = 1 - nk_dim
    els = lambda nbytes: nbytes * 8 // storage_bits
    rows, k_storage = shape[nk_dim], shape[kd]
    U = els(LDS_UNIT_K_BYTES)
    K = lambda vs: _pow2_bases(kd, rank, vs)
    NK = lambda vs: _pow2_bases(nk_dim, rank, vs)
    bases = (
        K(_ramp(1, U))
        + NK([1, 4, 16, 2, 8])
        + K(_ramp(U, k_storage))
        + NK(_ramp(32, rows))
    )
    return gl.PaddedSharedLayout(
        interval_padding_pairs=[[els(LDS_PAD_INTERVAL_BYTES), els(LDS_PAD_BYTES)]],
        offset_bases=bases,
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


@gluon.constexpr_function
def _n_reduction_slot(func_cfg):
    if func_cfg.weight_gu_hbm_layout.value == WeightGuHbmLayout.SPLIT:
        return 1
    return func_cfg.activation_reduction_n()


@aggregate
@strip_annotate
class KernelLayout:

    _BLOCK_N: gl.constexpr
    _BLOCK_K: gl.constexpr
    _mfma_instr_shape: gl.constexpr
    _weight_gu_hbm_layout: gl.constexpr
    num_warps: gl.constexpr
    num_m_slots: gl.constexpr
    num_n_slots: gl.constexpr
    _component_via_lds: gl.constexpr
    _payload_block_k_storage: gl.constexpr
    _payload_hbm_step: gl.constexpr
    _payload_preshuffled_lds_ok: gl.constexpr
    _payload_raw_lds_ok: gl.constexpr
    payload_a_sorted_shuffled_ok: gl.constexpr
    _payload_storage_shape_tile: gl.constexpr
    _payload_storage_shape_slot: gl.constexpr
    _payload_hbm_offset_layout: gl.constexpr
    _payload_lds_layout: gl.constexpr
    _payload_fragment_layout: gl.constexpr
    scale_block_k: gl.constexpr
    _scale_slot_nonk: gl.constexpr
    _scale_slot_k: gl.constexpr
    scale_slot_span: gl.constexpr
    _scale_packed_ok: gl.constexpr
    _scale_packed_sel: gl.constexpr
    any_scale_packed: gl.constexpr
    _scale_shape_tile: gl.constexpr
    _scale_slot_shape_storage: gl.constexpr
    _scale_fragment_shape_slot: gl.constexpr
    _scale_hbm_offset_layout: gl.constexpr
    _scale_lds_layout: gl.constexpr
    _scale_slot_lds_view_layout: gl.constexpr
    _scale_slot_fragment_layout: gl.constexpr
    _scale_fragment_layout_slot: gl.constexpr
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
    def __init__(self, tuning_cfg):
        tc = tuning_cfg
        fc = tc.func_cfg
        ops = (0, 1)

        BM, BN, BK = tc.BLOCK_M.value, tc.BLOCK_N.value, tc.BLOCK_K.value
        SLOT_M, SLOT_N = tc.SLOT_M.value, tc.SLOT_N.value
        instr = tc.mfma_instr_shape.value
        warps = tc.warps_per_cta.value
        tiles_per_warp = tc.tiles_per_warp.value

        scale_preshuffled = tuple(tc.preshuffled(idx, True) for idx in ops)
        scale_block_k = BK // MX_GROUP
        scale_unit_nonk = tuple(32 if scale_preshuffled[idx] else 1 for idx in ops)
        scale_unit_k = tuple(8 if scale_preshuffled[idx] else 1 for idx in ops)
        scale_stage_k = tuple(max(k, scale_block_k) for k in scale_unit_k)
        scale_slot_nonk = (
            (tc.SCALE_SLOT_M.value or SLOT_M) if scale_preshuffled[0] else SLOT_M,
            (tc.SCALE_SLOT_N.value or SLOT_N) if scale_preshuffled[1] else SLOT_N,
        )
        scale_slot_k = tuple(
            (tc.SCALE_SLOT_K.value if scale_preshuffled[idx] else 0)
            or scale_stage_k[idx]
            for idx in ops
        )

        slot_nonk = (SLOT_M, SLOT_N)
        check(len(instr) == 3, f"mfma_instr_shape must have length 3, got {instr}")
        check(len(warps) == 2, f"warps_per_cta must have length 2, got {warps}")
        check(
            len(tiles_per_warp) == 2,
            f"tiles_per_warp must have length 2, got {tiles_per_warp}",
        )
        check(BM > 0 and BN > 0 and BK > 0, f"BLOCK_M/N/K must be positive, got {(BM, BN, BK)}")
        check(SLOT_M > 0 and SLOT_N > 0, f"SLOT_M/N must be positive, got {(SLOT_M, SLOT_N)}")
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
        for idx in ops:
            axis = "MN"[idx]
            slot, gran = slot_nonk[idx], instr[idx] * warps[idx] * tiles_per_warp[idx]
            check(
                slot % gran == 0,
                f"SLOT_{axis} {slot} must be a multiple of "
                f"instr[{idx}]*warps[{idx}]*tiles[{idx}] = {gran}",
            )
            if not scale_preshuffled[idx]:
                continue
            tile, nonk, sk = (BM, BN)[idx], scale_slot_nonk[idx], scale_slot_k[idx]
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
            check(
                nonk % scale_unit_nonk[idx] == 0,
                f"SCALE_SLOT_{axis} must contain whole 32-row stripes",
            )
            check(
                sk >= scale_stage_k[idx],
                "SCALE_SLOT_K must be at least 8 (K256) and at least BLOCK_K / 32",
            )
            check(
                _is_pow2(sk) and sk % scale_block_k == 0,
                "SCALE_SLOT_K must be a power of two and a multiple of BLOCK_K / 32",
            )
        scale_slot_span = tuple(
            (scale_slot_nonk[idx] // slot_nonk[idx], scale_slot_k[idx] // scale_block_k)
            for idx in ops
        )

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

        payload_block_k_storage = tuple(BK // fc.pack_divisor(idx) for idx in ops)
        payload_preshuffled = tuple(tc.preshuffled(idx) for idx in ops)
        payload_hbm_step = tuple(
            step * 16 if pre else step
            for step, pre in zip(payload_block_k_storage, payload_preshuffled)
        )
        payload_storage_shape_slot = (
            [SLOT_M, payload_block_k_storage[0]],
            [payload_block_k_storage[1], SLOT_N],
        )
        num_slots = (num_m_slots, num_n_slots)
        payload_storage_shape_tile = tuple(
            [tc.num_buffers(idx) * num_slots[idx]] + payload_storage_shape_slot[idx]
            for idx in ops
        )

        storage_dtype = tuple(fc.operand_storage_ty(idx) for idx in ops)
        storage_bits = tuple(ty.primitive_bitwidth for ty in storage_dtype)
        payload_storage_copy_contiguity = tuple(128 // bits for bits in storage_bits)
        payload_via_lds = tuple(
            bool(tc.allow_component_via_lds(Component(idx, False)))
            and (
                payload_storage_shape_slot[idx][0] * payload_storage_shape_slot[idx][1]
                >= WARP_SIZE * payload_storage_copy_contiguity[idx] * num_warps
            )
            for idx in ops
        )
        is_16x16x128 = list(instr) == [16, 16, 128]
        k_width_for = payload_storage_copy_contiguity
        payload_preshuffled_lds_ok = tuple(
            payload_preshuffled[idx]
            and payload_storage_shape_slot[idx][idx] % 16 == 0
            and payload_storage_shape_slot[idx][1 - idx]
            % (LDS_LANE_BYTES * 8 // storage_bits[idx])
            == 0
            for idx in ops
        )
        payload_raw_lds_ok = tuple(
            not payload_preshuffled[idx]
            and list(instr[:2]) == [16, 16]
            and (storage_bits[idx] != 8 or tiles_per_warp[idx] >= 2)
            and payload_storage_shape_slot[idx][idx] % 32 == 0
            and payload_storage_shape_slot[idx][1 - idx]
            % (LDS_UNIT_K_BYTES * 8 // storage_bits[idx])
            == 0
            for idx in ops
        )
        payload_a_sorted_shuffled_ok = (
            is_16x16x128 and BM % 32 == 0 and SLOT_M % 32 == 0
        )
        payload_fragment_layout = tuple(
            gl.DotOperandLayout(
                operand_index=idx,
                parent=dot_result_fragment_layout,
                k_width=k_width_for[idx],
            )
            for idx in ops
        )
        payload_lds_layout = [None, None]
        dot_operand_buffer_load_lds_layout = [None, None]
        for idx in ops:
            if not payload_via_lds[idx]:
                continue
            shape = payload_storage_shape_slot[idx]
            if payload_preshuffled_lds_ok[idx]:
                layout = preshuffled_payload_lds_layout(shape, idx, storage_bits[idx])
            elif payload_raw_lds_ok[idx]:
                layout = raw_payload_lds_layout(shape, idx, storage_bits[idx])
            else:
                layout = gl.amd.cdna4.compute_efficient_padded_shared_layout(
                    payload_fragment_layout[idx],
                    shape,
                    storage_dtype[idx],
                    True,
                )
                if layout is None:
                    vec = payload_storage_copy_contiguity[idx]
                    layout = gl.PaddedSharedLayout.with_identity_for(
                        [[WARP_SIZE * vec, vec]],
                        shape,
                        [1, 0] if idx == 0 else [0, 1],
                    )
            payload_lds_layout[idx] = layout
            dot_operand_buffer_load_lds_layout[idx] = _bases_to_distributed(
                layout.offset_bases,
                payload_storage_copy_contiguity[idx],
                num_warps,
                WARP_SIZE,
                shape,
            )
        payload_lds_layout = tuple(payload_lds_layout)
        dot_operand_buffer_load_lds_layout = tuple(dot_operand_buffer_load_lds_layout)
        payload_hbm_offset_layout = tuple(
            (
                dot_operand_buffer_load_lds_layout[idx]
                if payload_via_lds[idx]
                else payload_fragment_layout[idx]
            )
            for idx in ops
        )

        scale_slot_shape_storage = tuple(
            [
                scale_slot_nonk[idx] // scale_unit_nonk[idx],
                scale_unit_nonk[idx] * scale_slot_k[idx],
            ]
            for idx in ops
        )
        scale_shape_tile = tuple(
            [tc.num_buffers(idx, True) * (BM, BN)[idx] // scale_slot_nonk[idx]]
            + scale_slot_shape_storage[idx]
            for idx in ops
        )

        component_via_lds = []
        for idx in ops:
            scale = scale_slot_shape_storage[idx]
            component_via_lds.append(
                (
                    payload_via_lds[idx],
                    bool(tc.allow_component_via_lds(Component(idx, True)))
                    and (
                        bool(scale_preshuffled[idx])
                        or (
                            scale[0] * scale[1] >= WARP_SIZE * 4
                            and scale[1] % 4 == 0
                        )
                    ),
                )
            )
        component_via_lds = tuple(component_via_lds)
        has_scale = tuple(fc.has_scale(idx) for idx in ops)
        scale_via_lds = tuple(
            has_scale[idx] and component_via_lds[idx][1] for idx in ops
        )
        scale_lds_layout = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0]
        )
        scale_fragment_shape_slot = [[nonk, scale_block_k] for nonk in (SLOT_M, SLOT_N)]
        scale_fragment_layout_slot = [None, None]
        scale_slot_fragment_layout = [None, None]
        dot_operand_scale_buffer_load_lds_layout = [None, None]
        scale_slot_lds_view_layout = [None, None]
        for idx in ops:
            if not has_scale[idx]:
                continue
            frag = payload_fragment_layout[idx]
            nonk, k = scale_slot_nonk[idx], scale_slot_k[idx]
            scale_fragment_layout_slot[idx] = gl.amd.cdna4.get_mfma_scale_layout(
                frag, scale_fragment_shape_slot[idx], MX_GROUP
            )
            scale_slot_fragment_layout[idx] = gl.amd.cdna4.get_mfma_scale_layout(
                frag, [nonk, k], MX_GROUP
            )
            if scale_via_lds[idx]:
                lanes_k = WARP_SIZE if scale_preshuffled[idx] else scale_block_k // 4
                dot_operand_scale_buffer_load_lds_layout[idx] = gl.BlockedLayout(
                    size_per_thread=[1, 4],
                    threads_per_warp=[WARP_SIZE // lanes_k, lanes_k],
                    warps_per_cta=[num_warps, 1],
                    order=[1, 0],
                )
            scale_slot_lds_view_layout[idx] = gl.SharedLinearLayout(
                offset_bases=[[16, 0], [0, 4]]
                + _pow2_bases(0, 2, [1, 2, 4, 8])
                + _pow2_bases(1, 2, [1, 2])
                + _pow2_bases(1, 2, _ramp(8, k))
                + _pow2_bases(0, 2, _ramp(32, nonk))
            )
        dot_operand_scale_buffer_load_lds_layout = tuple(
            dot_operand_scale_buffer_load_lds_layout
        )

        scale_packed_sel = []
        for idx in ops:
            frag = payload_fragment_layout[idx]
            nonk, k = scale_slot_nonk[idx], scale_slot_k[idx]
            packed = (
                packed_scale_layout(frag, nonk, k)
                if HAS_MFMA_SCALED_PACKED.value
                and scale_preshuffled[idx]
                and slot_nonk[idx] % 32 == 0
                else None
            )
            sel = (None, None)
            if packed is not None:
                sel = tuple(
                    packed_scale_sel(
                        frag,
                        slot_nonk[idx],
                        scale_block_k,
                        k_phase * scale_block_k % scale_stage_k[idx],
                    )
                    for k_phase in (0, 1)
                )
                if None in sel:
                    sel = (None, None)
            scale_packed_sel.append(sel)
            if sel[0] is not None:
                scale_fragment_shape_slot[idx] = packed_scale_dot_shape(
                    slot_nonk[idx], scale_block_k, sel[0]
                )
                scale_fragment_layout_slot[idx] = packed_scale_dot_layout(
                    frag, slot_nonk[idx], scale_block_k, sel[0]
                )
                scale_slot_fragment_layout[idx] = packed
                scale_slot_lds_view_layout[idx] = packed_scale_lds_view_layout(nonk, k)
        scale_packed_sel = tuple(scale_packed_sel)
        scale_packed_ok = tuple(sel[0] is not None for sel in scale_packed_sel)
        any_scale_packed = scale_packed_ok[0] or scale_packed_ok[1]
        scale_fragment_shape_slot = tuple(scale_fragment_shape_slot)
        scale_fragment_layout_slot = tuple(scale_fragment_layout_slot)
        scale_slot_fragment_layout = tuple(scale_slot_fragment_layout)
        scale_slot_lds_view_layout = tuple(scale_slot_lds_view_layout)

        scale_hbm_offset_layout = [None, None]
        for idx in ops:
            if not has_scale[idx]:
                continue
            if scale_via_lds[idx]:
                layout = dot_operand_scale_buffer_load_lds_layout[idx]
            elif not scale_preshuffled[idx]:
                layout = scale_fragment_layout_slot[idx]
            elif scale_packed_ok[idx]:
                layout = scale_slot_fragment_layout[idx]
            else:
                frag = scale_slot_fragment_layout[idx]
                reg = [list(b) for b in frag.reg_bases]
                lead = [b for b in ([16, 0], [0, 4]) if b in reg]
                rest = [b for b in reg if b not in lead]
                layout = gl.DistributedLinearLayout(
                    reg_bases=lead + rest,
                    lane_bases=[list(b) for b in frag.lane_bases],
                    warp_bases=[list(b) for b in frag.warp_bases],
                    block_bases=[],
                    shape=list(frag.shape),
                )
            scale_hbm_offset_layout[idx] = layout
        scale_hbm_offset_layout = tuple(scale_hbm_offset_layout)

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
        quant_staging_rotates = (
            fc.output_quant.value == DtypeQuant.MXFP4 and not gu_split
        )
        quant_staging_layout = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[1, 0]
        )

        lds_bytes = 0
        for idx in ops:
            if payload_via_lds[idx]:
                tile = payload_storage_shape_tile[idx]
                lds_bytes += tile[0] * tile[1] * tile[2] * (storage_bits[idx] // 8)
            if scale_via_lds[idx]:
                tile = scale_shape_tile[idx]
                lds_bytes += tile[0] * tile[1] * tile[2]

        self._BLOCK_N = gl.constexpr(BN)
        self._BLOCK_K = gl.constexpr(BK)
        self._mfma_instr_shape = gl.constexpr(list(instr))
        self._weight_gu_hbm_layout = gl.constexpr(fc.weight_gu_hbm_layout.value)
        self.num_warps = gl.constexpr(num_warps)
        self.num_m_slots = gl.constexpr(num_m_slots)
        self.num_n_slots = gl.constexpr(num_n_slots)

        self._component_via_lds = gl.constexpr(component_via_lds)

        self._payload_block_k_storage = gl.constexpr(payload_block_k_storage)
        self._payload_hbm_step = gl.constexpr(payload_hbm_step)
        self._payload_preshuffled_lds_ok = gl.constexpr(payload_preshuffled_lds_ok)
        self._payload_raw_lds_ok = gl.constexpr(payload_raw_lds_ok)
        self.payload_a_sorted_shuffled_ok = gl.constexpr(payload_a_sorted_shuffled_ok)
        self._payload_storage_shape_tile = gl.constexpr(payload_storage_shape_tile)
        self._payload_storage_shape_slot = gl.constexpr(payload_storage_shape_slot)
        self._payload_hbm_offset_layout = gl.constexpr(payload_hbm_offset_layout)
        self._payload_lds_layout = gl.constexpr(payload_lds_layout)
        self._payload_fragment_layout = gl.constexpr(payload_fragment_layout)

        self.scale_block_k = gl.constexpr(scale_block_k)
        self._scale_slot_nonk = gl.constexpr(scale_slot_nonk)
        self._scale_slot_k = gl.constexpr(scale_slot_k)
        self.scale_slot_span = gl.constexpr(scale_slot_span)
        self._scale_packed_ok = gl.constexpr(scale_packed_ok)
        self._scale_packed_sel = gl.constexpr(scale_packed_sel)
        self.any_scale_packed = gl.constexpr(any_scale_packed)
        self._scale_shape_tile = gl.constexpr(scale_shape_tile)
        self._scale_slot_shape_storage = gl.constexpr(scale_slot_shape_storage)
        self._scale_fragment_shape_slot = gl.constexpr(scale_fragment_shape_slot)
        self._scale_hbm_offset_layout = gl.constexpr(scale_hbm_offset_layout)
        self._scale_lds_layout = gl.constexpr(scale_lds_layout)
        self._scale_slot_lds_view_layout = gl.constexpr(scale_slot_lds_view_layout)
        self._scale_slot_fragment_layout = gl.constexpr(scale_slot_fragment_layout)
        self._scale_fragment_layout_slot = gl.constexpr(scale_fragment_layout_slot)

        self.acc_vgprs_per_lane = gl.constexpr(acc_vgprs_per_lane)
        self.accumulator_fragment_shape_pane = gl.constexpr(
            accumulator_fragment_shape_pane
        )
        self.dot_result_fragment_layout = gl.constexpr(dot_result_fragment_layout)

        self.output_n_slot = gl.constexpr(output_n_slot)
        self.output_block_n = gl.constexpr(output_block_n)
        self.epilogue_threads = gl.constexpr(epilogue_threads)
        self.epilogue_inputs_via_lds = gl.constexpr(epilogue_inputs_via_lds)
        self.epilogue_bias_copies = gl.constexpr(epilogue_bias_copies)
        self.epilogue_input_lds_layout = gl.constexpr(epilogue_input_lds_layout)
        self.epilogue_gamma_buffer_load_lds_layout = gl.constexpr(
            epilogue_gamma_buffer_load_lds_layout
        )
        self.epilogue_bias_buffer_load_lds_layout = gl.constexpr(
            epilogue_bias_buffer_load_lds_layout
        )
        self.quant_staging_rows = gl.constexpr(quant_staging_rows)
        self.quant_staging_rotates = gl.constexpr(quant_staging_rotates)
        self.quant_staging_layout = gl.constexpr(quant_staging_layout)

        self.lds_bytes = gl.constexpr(lds_bytes)

    @gluon.constexpr_function
    def grid_N(self, N):
        BN = self._BLOCK_N.value
        check(N % BN == 0, f"N ({N}) must be a multiple of BLOCK_N ({BN})")
        return N // BN

    @gluon.constexpr_function
    def num_k_tiles(self, K):
        BK = self._BLOCK_K.value
        check(K % BK == 0, f"K ({K}) must be a multiple of BLOCK_K ({BK})")
        return K // BK

    @gluon.constexpr_function
    def lds_padded_bytes(self, tuning_cfg):
        fc = tuning_cfg.func_cfg
        total = 0
        for idx in (0, 1):
            if self._component_via_lds.value[idx][0]:
                tile = self._payload_storage_shape_tile.value[idx]
                elem_bytes = fc.operand_storage_ty(idx).primitive_bitwidth // 8
                total += tile[0] * _padded_slot_bytes(
                    self._payload_lds_layout.value[idx],
                    self._payload_storage_shape_slot.value[idx],
                    elem_bytes,
                )
            if fc.has_scale(idx) and self._component_via_lds.value[idx][1]:
                tile = self._scale_shape_tile.value[idx]
                total += tile[0] * tile[1] * tile[2]
        if self.epilogue_inputs_via_lds.value:
            if fc.applies_gammas():
                total += self.epilogue_threads.value * 4
            if fc.applies_bias():
                total += self._BLOCK_N.value * 4
        return total

    @gluon.constexpr_function
    def a_scale_slab_tiles(self, tuning_cfg, K):
        """K tiles in the A-scale slab, or 0 when the A scales stream through a ring.

        The slab holds the tile's raw A scales for all of ``K`` in LDS, filled once
        before the K loop (``A_SCALE_PRELOAD``). Its tile count is ``num_k_tiles(K)``
        rounded up to a power of two, so that one tensor fills it. It replaces the
        A-scale ring only when the LDS still fits and the workgroups per CU that the
        LDS allows at ``WAVES_PER_EU`` do not drop.
        """
        tc = tuning_cfg
        if not (
            tc.A_SCALE_PRELOAD.value
            and tc.func_cfg.has_scale(0)
            and not tc.preshuffled(0, True)
            and self.component_via_lds(A_SCALE)
        ):
            return 0
        tiles = 1 << (self.num_k_tiles(K) - 1).bit_length()
        slot = self._scale_slot_shape_storage.value[0]
        ring = self._scale_shape_tile.value[0][0] * slot[0] * slot[1]
        grow = tiles * self.num_m_slots.value * slot[0] * slot[1] - ring
        padded = self.lds_padded_bytes(tc)
        if (
            self.lds_bytes.value + grow > LDS_USABLE_BYTES
            or padded + grow > LDS_CAP_BYTES
        ):
            return 0
        # Each CU has four SIMDs; WAVES_PER_EU 0 asks for no occupancy.
        groups = tc.WAVES_PER_EU.value * 4 // self.num_warps.value
        if groups > 1 and (padded + grow) * groups > LDS_CAP_BYTES >= padded * groups:
            return 0
        return tiles

    @gluon.constexpr_function
    def a_scale_slab_shape_tile(self, tiles):
        """Allocation shape of an A-scale slab of ``tiles`` K tiles: the raw scale slot
        of K tile ``t`` and M slot ``s`` is at leading index ``t * num_m_slots + s``, as
        in a ring with one buffer per K tile."""
        return [tiles * self.num_m_slots.value] + self.lds_shape_slot(0, True)

    @gluon.constexpr_function
    def a_scale_slab_load_layout(self, tuning_cfg, K):
        """Register layout of the slab fill, ``[BLOCK_M, slab columns]`` ``uint8``.

        A lane loads up to 16 B of consecutive scales of one row. The vector never
        crosses the end of the row's ``K // 32`` scales. A warp's lanes run down the
        rows first, because the slab keeps one K tile of all rows contiguous: 256 B of
        rows fill the 64 banks, and the LDS store of each K tile is free of bank
        conflicts. Lanes along K would hit the same banks, since one K tile of the
        slab is ``BLOCK_M * scale_block_k`` bytes.
        """
        cols = self.a_scale_slab_tiles(tuning_cfg, K) * self.scale_block_k.value
        rows = tuning_cfg.BLOCK_M.value
        scale_k = K // MX_GROUP
        num_warps = self.num_warps.value
        per_thread = max(1, rows * cols // (num_warps * WARP_SIZE))
        vec = min(16, cols, scale_k & -scale_k, per_thread)
        # The bytes of one K tile that a lane stores with one DS write.
        piece = min(vec, self.scale_block_k.value)
        lanes_m = min(WARP_SIZE, rows, 256 // piece)
        warps_m = min(num_warps, rows // lanes_m)
        return gl.BlockedLayout(
            size_per_thread=[1, vec],
            threads_per_warp=[lanes_m, WARP_SIZE // lanes_m],
            warps_per_cta=[warps_m, num_warps // warps_m],
            order=[1, 0],
        )

    @gluon.constexpr_function
    def a_scale_slab_lds_view_layout(self, cols):
        """The A-scale slab as ``[BLOCK_M, cols]`` ``uint8`` over its allocation
        (``a_scale_slab_shape_tile``): a row's scales split at each K tile into the
        raw scale slots that the K steps DS-read."""
        block_k = self.scale_block_k.value
        slot_m = self.slot_nonk(0)
        return gl.SharedLinearLayout(
            offset_bases=_pow2_bases(1, 2, _ramp(1, block_k))
            + _pow2_bases(0, 2, _ramp(1, slot_m))
            + _pow2_bases(0, 2, _ramp(slot_m, slot_m * self.num_m_slots.value))
            + _pow2_bases(1, 2, _ramp(block_k, cols))
        )

    @gluon.constexpr_function
    def num_slots(self, idx):
        return (self.num_m_slots.value, self.num_n_slots.value)[idx]

    @gluon.constexpr_function
    def payload_block_k_storage(self, idx):
        return self._payload_block_k_storage.value[idx]

    @gluon.constexpr_function
    def fragment_shape_slot(self, idx, is_scale):
        if is_scale:
            return list(self._scale_fragment_shape_slot.value[idx])
        return list(self._payload_storage_shape_slot.value[idx])

    @gluon.constexpr_function
    def lds_shape_slot(self, idx, is_scale):
        if is_scale:
            return list(self._scale_slot_shape_storage.value[idx])
        return list(self._payload_storage_shape_slot.value[idx])

    @gluon.constexpr_function
    def shape_tile(self, idx, is_scale):
        if is_scale:
            return list(self._scale_shape_tile.value[idx])
        return list(self._payload_storage_shape_tile.value[idx])

    @gluon.constexpr_function
    def payload_hbm_step(self, idx):
        return self._payload_hbm_step.value[idx]

    @gluon.constexpr_function
    def payload_preshuffled_lds_ok(self, idx):
        return self._payload_preshuffled_lds_ok.value[idx]

    @gluon.constexpr_function
    def payload_raw_lds_ok(self, idx):
        return self._payload_raw_lds_ok.value[idx]

    @gluon.constexpr_function
    def component_via_lds(self, component):
        operand, is_scale = component.operand_index.value, component.is_scale.value
        return self._component_via_lds.value[operand][int(is_scale)]

    @gluon.constexpr_function
    def component_in_reg(self, component):
        return not self.component_via_lds(component)

    @gluon.constexpr_function
    def fragment_layout(self, idx, is_scale):
        if is_scale:
            return self._scale_fragment_layout_slot.value[idx]
        return self._payload_fragment_layout.value[idx]

    @gluon.constexpr_function
    def lds_layout(self, idx, is_scale):
        if is_scale:
            return self._scale_lds_layout.value
        return self._payload_lds_layout.value[idx]

    @gluon.constexpr_function
    def hbm_offset_layout(self, idx, is_scale):
        if is_scale:
            return self._scale_hbm_offset_layout.value[idx]
        return self._payload_hbm_offset_layout.value[idx]

    @gluon.constexpr_function
    def slot_nonk(self, idx):
        return self.accumulator_fragment_shape_pane.value[idx]

    @gluon.constexpr_function
    def scale_slot_nonk(self, idx):
        return self._scale_slot_nonk.value[idx]

    @gluon.constexpr_function
    def scale_slot_k(self, idx):
        return self._scale_slot_k.value[idx]

    @gluon.constexpr_function
    def scale_slot_shape_storage(self, idx):
        return list(self._scale_slot_shape_storage.value[idx])

    @gluon.constexpr_function
    def scale_packed_ok(self, idx):
        return self._scale_packed_ok.value[idx]

    @gluon.constexpr_function
    def scale_fragment_dtype(self, idx):
        return gl.int32 if self._scale_packed_ok.value[idx] else gl.uint8

    @gluon.constexpr_function
    def scale_packed_sel(self, idx, k_phase=0):
        return self._scale_packed_sel.value[idx][k_phase]

    @gluon.constexpr_function
    def scale_slot_shape_fragment(self, idx):
        return list(self._scale_slot_fragment_layout.value[idx].shape)

    @gluon.constexpr_function
    def scale_slot_lds_view_layout(self, idx):
        return self._scale_slot_lds_view_layout.value[idx]

    @gluon.constexpr_function
    def scale_slot_fragment_layout(self, idx):
        return self._scale_slot_fragment_layout.value[idx]

    @gluon.constexpr_function
    def scale_reg_load_contiguity(self, idx):
        reg = [list(b) for b in self._scale_hbm_offset_layout.value[idx].reg_bases]
        if reg[:2] == [[16, 0], [0, 4]]:
            return 4
        if reg[:1] == [[16, 0]]:
            return 2
        return 1

    @gluon.constexpr_function
    def scale_reg_fragment_layout(self, idx):
        """Layout of one register-ring scale fragment before consumer conversion.

        Matches ``fragment_layout(idx, True)`` except for unpacked preshuffled
        register scales whose hoisted ``reg_bases`` survive the slot slice; those
        stay in load order through the register ring and convert at the consumer
        so ``buffer_load`` is not drained in the producer step.
        """
        frag = self._scale_fragment_layout_slot.value[idx]
        hbm = self._scale_hbm_offset_layout.value[idx]
        if (
            self._component_via_lds.value[idx][1]
            or self._scale_packed_ok.value[idx]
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
        frag = self._scale_fragment_layout_slot.value[idx]
        hbm = self._scale_hbm_offset_layout.value[idx]
        if (
            self._component_via_lds.value[idx][1]
            or self._scale_packed_ok.value[idx]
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
    def payload_hbm_offsets(
        self,
        operand: gl.constexpr,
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
        NONK_SLOT: gl.constexpr = self.slot_nonk(operand)
        PAYLOAD_BLOCK_K_STORAGE: gl.constexpr = self.payload_block_k_storage(operand)
        layout: gl.constexpr = self.hbm_offset_layout(operand, False)
        layout_k: gl.constexpr = gl.SliceLayout(operand, layout)
        PRESHUFFLED: gl.constexpr = tuning_cfg.preshuffled(operand)
        K_STORAGE: gl.constexpr = K // func_cfg.pack_divisor(operand)
        RUN: gl.constexpr = 128 // func_cfg.operand_storage_ty(operand).primitive_bitwidth

        offsets = ()
        for slot_idx in gl.static_range(self.num_slots(operand)):
            if require_constexpr(PRESHUFFLED):
                if require_constexpr(operand == 0):
                    m0 = pid * tuning_cfg.BLOCK_M + slot_idx * NONK_SLOT
                    m_local = gl.arange(
                        0, NONK_SLOT, layout=gl.SliceLayout(1, layout)
                    )
                    kk = gl.arange(0, PAYLOAD_BLOCK_K_STORAGE, layout=layout_k)[None, :]
                    offs = (
                        m0 * K_STORAGE
                        + ((m_local // 16) * (K_STORAGE * 16) + (m_local % 16) * RUN)[
                            :, None
                        ]
                        + (kk // RUN) * (16 * RUN)
                        + kk % RUN
                    )
                else:
                    n0 = self.n_start(pid, slot_idx, N)
                    kk = gl.arange(0, PAYLOAD_BLOCK_K_STORAGE, layout=layout_k)[:, None]
                    nn = (
                        n0 + gl.arange(0, NONK_SLOT, layout=gl.SliceLayout(0, layout))
                    )[None, :]
                    offs = (
                        (nn // 16) * (K_STORAGE * 16)
                        + (kk // RUN) * (16 * RUN)
                        + (nn % 16) * RUN
                        + kk % RUN
                    )
            elif require_constexpr(operand == 0):
                rows = _gather_rows(
                    rt,
                    block_id,
                    M_e,
                    start_m,
                    gl.SliceLayout(1, layout),
                    tuning_cfg.BLOCK_M,
                    slot_idx * NONK_SLOT,
                    NONK_SLOT,
                    func_cfg.has_gather,
                )
                offs = (
                    rows[:, None] * tensor.stride_m
                    + gl.arange(0, PAYLOAD_BLOCK_K_STORAGE, layout=layout_k)[None, :]
                )
            else:
                offs = (
                    gl.arange(0, PAYLOAD_BLOCK_K_STORAGE, layout=layout_k)[:, None]
                    * tensor.stride_k
                    + (
                        self.n_start(pid, slot_idx, N)
                        + gl.arange(0, NONK_SLOT, layout=gl.SliceLayout(0, layout))
                    )[None, :]
                    * tensor.stride_n
                )
            offsets = offsets + (offs,)
        return offsets

    @gluon.jit
    def scale_slot_fragment_offsets_preshuffled(
        self,
        operand: gl.constexpr,
        nonk0,
        K,
        split_extent: gl.constexpr,
        split_stride,
    ):
        layout: gl.constexpr = self.hbm_offset_layout(operand, True)
        nonk: gl.constexpr = self.scale_slot_nonk(operand)
        scale_slot_k: gl.constexpr = self.scale_slot_k(operand)
        if require_constexpr(self.scale_packed_ok(operand)):
            stripe = gl.arange(0, nonk // 32, layout=gl.SliceLayout(1, layout))[:, None]
            dword = gl.arange(0, scale_slot_k * 8, layout=gl.SliceLayout(0, layout))[
                None, :
            ]
            row = stripe * 32
            if require_constexpr(split_extent):
                row = row // split_extent * split_stride + row % split_extent
            offsets = ((nonk0 + row) // 32) * K + dword * 4
        else:
            nn = gl.arange(0, nonk, layout=gl.SliceLayout(1, layout))[:, None]
            if require_constexpr(split_extent):
                nn = nn // split_extent * split_stride + nn % split_extent
            nn += nonk0
            kk = gl.arange(0, scale_slot_k, layout=gl.SliceLayout(0, layout))[None, :]
            offsets = (
                (nn // 32) * K
                + (kk // 8) * 256
                + (kk % 4) * 64
                + (nn % 16) * 4
                + ((kk % 8) // 4) * 2
                + (nn % 32) // 16
            )
        return offsets

    @gluon.jit
    def scale_slot_lds_offsets_preshuffled(
        self,
        operand: gl.constexpr,
        nonk0,
        K,
        split_extent: gl.constexpr,
        split_stride,
    ):
        layout: gl.constexpr = self.hbm_offset_layout(operand, True)
        fill_shape: gl.constexpr = self.scale_slot_shape_storage(operand)
        stripe = gl.arange(0, fill_shape[0], layout=gl.SliceLayout(1, layout))[:, None]
        byte = gl.arange(0, fill_shape[1], layout=gl.SliceLayout(0, layout))[None, :]
        if require_constexpr(not split_extent):
            return (nonk0 // 32 + stripe) * K + byte
        row = stripe * 32
        row = row // split_extent * split_stride + row % split_extent
        return ((nonk0 + row) // 32) * K + byte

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
        NONK_SLOT: gl.constexpr = self.slot_nonk(operand)
        SCALE_SLOT_NONK: gl.constexpr = self.scale_slot_nonk(operand)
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

        if require_constexpr(self.component_in_reg(Component(operand, True))):
            offsets = self.scale_slot_fragment_offsets_preshuffled(
                operand, nonk0, K, SPLIT_EXTENT, N // 2
            )
        else:
            offsets = self.scale_slot_lds_offsets_preshuffled(
                operand, nonk0, K, SPLIT_EXTENT, N // 2
            )
        return offsets

    @gluon.jit
    def scale_slot_offsets_raw(
        self,
        operand: gl.constexpr,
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
        NONK_SLOT: gl.constexpr = self.slot_nonk(operand)
        layout: gl.constexpr = self.hbm_offset_layout(operand, True)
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
            row_offs = rows[:, None] * tensor.scale_stride_m
        else:
            rows = self.n_start(pid, slot_idx, N) + gl.arange(
                0, NONK_SLOT, layout=gl.SliceLayout(1, layout)
            )
            row_offs = rows[:, None] * tensor.scale_stride_n
        return (
            row_offs
            + gl.arange(0, self.scale_block_k, layout=gl.SliceLayout(0, layout))[
                None, :
            ]
            * tensor.scale_stride_k
        )

    @gluon.jit
    def scale_hbm_offsets(
        self,
        operand: gl.constexpr,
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
        HAS_SCALE: gl.constexpr = func_cfg.has_scale(operand)
        if require_constexpr(not HAS_SCALE):
            return None
        # The A-scale slab takes one fill for all of K instead of per-slot copies.
        SLAB: gl.constexpr = operand == 0 and self.a_scale_slab_tiles(tuning_cfg, K) > 0

        PRESHUFFLED: gl.constexpr = tuning_cfg.preshuffled(operand, True)

        if require_constexpr(
            operand == 0 and PRESHUFFLED and self.component_via_lds(Component(0, True))
        ):
            gl.static_assert(
                self.payload_a_sorted_shuffled_ok,
                "A_SCALE_SORTED_SHUFFLED requires MFMA 16x16x128 "
                "and whole 32-row A stripes",
            )

        # The code after the early return still compiles, so keep the HAS_SCALE guards.
        NUM_SLOTS: gl.constexpr = (
            self.num_slots(operand) if HAS_SCALE and not SLAB else 0
        )
        if require_constexpr(SLAB):
            offsets = self.a_scale_slab_hbm_offsets(
                tensor, K, func_cfg, tuning_cfg, rt, block_id, M_e, start_m
            )
        else:
            offsets = () if require_constexpr(HAS_SCALE) else None
        for slot_idx in gl.static_range(NUM_SLOTS):
            if require_constexpr(PRESHUFFLED):
                offs = self.scale_slot_offsets_preshuffled(
                    operand, pid, slot_idx, N, K, tuning_cfg.BLOCK_M
                )
            else:
                offs = self.scale_slot_offsets_raw(
                    operand,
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
            offsets = offsets + (offs,)
        return offsets

    @gluon.jit
    def a_scale_slab_hbm_offsets(
        self, tensor, K, func_cfg, tuning_cfg, rt, block_id, M_e, start_m
    ):
        """The A-scale slab fill's ``(offsets, mask)``, in ``a_scale_slab_load_layout``.

        The mask drops the columns past the row's ``K // 32`` scales, which the
        power-of-two slab pads. Without such columns, the tuple holds only the offsets.
        """
        BLOCK_M: gl.constexpr = tuning_cfg.BLOCK_M
        COLS: gl.constexpr = self.a_scale_slab_tiles(tuning_cfg, K) * self.scale_block_k
        SCALE_K: gl.constexpr = self.num_k_tiles(K) * self.scale_block_k
        layout: gl.constexpr = self.a_scale_slab_load_layout(tuning_cfg, K)
        rows = _gather_rows(
            rt,
            block_id,
            M_e,
            start_m,
            gl.SliceLayout(1, layout),
            BLOCK_M,
            0,
            BLOCK_M,
            func_cfg.has_gather,
        )
        cols = gl.arange(0, COLS, layout=gl.SliceLayout(0, layout))
        offs = (
            rows[:, None] * tensor.scale_stride_m
            + cols[None, :] * tensor.scale_stride_k
        )
        if require_constexpr(COLS > SCALE_K):
            out = (offs, cols[None, :] < SCALE_K)
        else:
            out = (offs,)
        return out
