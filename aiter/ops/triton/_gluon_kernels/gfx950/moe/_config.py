# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Functionality and tuning configuration aggregates for the gfx950 Gluon MoE GEMMs.

Both are ``@gluon.aggregate``s built entirely out of ``gl.constexpr`` scalars, so the
*same* object can be constructed on the host (for the grid tuple) and inside the kernel
(for the layouts) from the same numbers -- an aggregate itself cannot be a launch
argument, only its class can. Keeping the arithmetic in the aggregate is what stops the
host grid math and the device tile math from drifting.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import check, strip_annotate
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    DotKind,
    DtypeQuant,
    EpilogueMode,
    FuncSpec,
    TuningSpec,
    WarpPipeline,
    WeightGuHbmLayout,
    dq_has_scale,
    dq_mx_format,
    dq_pack_divisor,
)

__all__ = ["KernelFuncConfig", "KernelTuningConfig"]


@aggregate
@strip_annotate
class KernelFuncConfig:
    """What the kernel *computes*. Every field is constexpr; optional behaviour is a
    ``None`` sentinel because an aggregate has fixed fields -- "does not exist for
    gemm2" is not expressible, ``activation is None`` is.
    """

    # token / expert dtype and quant-scheme as stored in HBM
    token_dtype_quant: gl.constexpr
    expert_dtype_quant: gl.constexpr
    mma_acc_dtype: gl.constexpr
    activation: gl.constexpr  # ActivationSpec | None
    output_quant: gl.constexpr  # DtypeQuant | None
    has_bias: gl.constexpr
    has_gammas: gl.constexpr
    has_gather: gl.constexpr
    # per-tensor fp8 activation scale, applied to the raw accumulator before bias --
    # the FP8_E4M3 operand carries unit scales through the MMA, so the whole tensor
    # scale has to come back somewhere and the Triton kernels put it exactly here.
    has_x_static_scale: gl.constexpr
    # WeightGuHbmLayout. Under SPLIT an N slot is one whole side, so the pair for
    # an emitted channel is two *tiles*, not two registers. Folded to INTERLEAVED
    # without a gated activation, where it is inert, so no use site re-checks that.
    weight_gu_hbm_layout: gl.constexpr
    epilogue: gl.constexpr  # EpilogueMode

    @gluon.constexpr_function
    def __init__(self, *args, **kwargs):
        spec = FuncSpec(*args, **kwargs)
        spec = spec._replace(
            weight_gu_hbm_layout=(
                int(spec.weight_gu_hbm_layout)
                if spec.activation is not None
                else int(WeightGuHbmLayout.INTERLEAVED)
            ),
            epilogue=int(spec.epilogue),
        )
        for name, value in spec._asdict().items():
            setattr(self, name, gl.constexpr(value))

    # -- activation --
    @gluon.constexpr_function
    def has_activation(self):
        return self.activation.value is not None

    @gluon.constexpr_function
    def activation_reduction_n(self):
        """Emitted columns per raw column. 2 for a gated activation, 1 otherwise."""
        return 2 if self.activation.value is not None else 1

    @gluon.constexpr_function
    def applies_activation(self):
        """Whether the epilogue applies the activation. The ablation modes keep only the
        gate * linear reduction."""
        return (
            self.activation.value is not None
            and self.epilogue.value == EpilogueMode.DEFAULT
        )

    # -- epilogue inputs --
    @gluon.constexpr_function
    def applies_bias(self):
        """Whether the epilogue adds the bias. ``EpilogueMode.NOP`` drops it."""
        return bool(self.has_bias.value) and self.epilogue.value != EpilogueMode.NOP

    @gluon.constexpr_function
    def applies_gammas(self):
        """Whether the epilogue applies the gammas. ``EpilogueMode.NOP`` drops them."""
        return bool(self.has_gammas.value) and self.epilogue.value != EpilogueMode.NOP

    # -- dtype accessors --
    #
    # Everything below is indexed by operand (0 = token / LHS, 1 = expert / RHS). The
    # two operands genuinely differ in the mixed configurations -- a16w4 is bf16 x fp4,
    # a8w4 is fp8 x fp4 -- so nothing here may be keyed on one dtype and applied to
    # both.
    @gluon.constexpr_function
    def dtype_quant(self, idx):
        if idx == 0:
            return self.token_dtype_quant.value
        return self.expert_dtype_quant.value

    @gluon.constexpr_function
    def dot_kind(self):
        """Which dot the operand pair maps onto.

        * ``DotKind.MFMA`` -- both operands already bf16; the CDNA3-class pipe is the
          only one that takes them.
        * ``DotKind.MFMA_SCALED`` -- neither operand is bf16. Every fp4/fp8 combination
          goes here, including FP8 x FP8 with both scales ``None``: the backend folds
          the synthesized unit scales back into ``V_MFMA_*_F8F6F4`` and only that path
          reaches the double-rate K=64/128 pipes.
        """
        a_bf16 = self.dtype_quant(0) == int(DtypeQuant.BF16)
        b_bf16 = self.dtype_quant(1) == int(DtypeQuant.BF16)
        check(
            a_bf16 == b_bf16,
            "mixed BF16 and low-precision operands are not supported",
        )
        if a_bf16:
            return int(DotKind.MFMA)
        return int(DotKind.MFMA_SCALED)

    @gluon.constexpr_function
    def mx_format(self, idx):
        return dq_mx_format(self.dtype_quant(idx))

    @gluon.constexpr_function
    def has_scale(self, idx):
        return dq_has_scale(self.dtype_quant(idx))

    @gluon.constexpr_function
    def pack_divisor(self, idx):
        return dq_pack_divisor(self.dtype_quant(idx))

    @gluon.constexpr_function
    def operand_storage_ty(self, idx):
        """Storage element type of one operand's payload, in LDS and in HBM.

        MXFP4 is two E2M1 values per byte, so it is stored and loaded as ``uint8`` and
        only ``mfma_scaled``'s ``e2m1`` format string tells the hardware otherwise.
        """
        dq = self.dtype_quant(idx)
        if dq == int(DtypeQuant.BF16):
            return gl.bfloat16
        if dq in (int(DtypeQuant.FP8_E4M3), int(DtypeQuant.MXFP8)):
            return gl.float8e4nv
        return gl.uint8


@aggregate
@strip_annotate
class KernelTuningConfig:
    """How the kernel *runs*. Holds the func config so ``compute_kernel_layout``
    can see the operand dtypes (an aggregate may hold another aggregate as a typed
    field). Every derived shape and layout lives in the resulting ``KernelLayout``,
    and so does the resolved LDS/register placement: this config only says whether
    tuning *allows* a component through LDS.

    Methods here only rephrase the config's own fields. Anything derived from shapes
    belongs in ``KernelLayout``, and the build preconditions live in ``_validate.py``.
    """

    func_cfg: KernelFuncConfig
    BLOCK_M: gl.constexpr
    BLOCK_N: gl.constexpr
    BLOCK_K: gl.constexpr
    K_UNROLL: gl.constexpr
    SLOT_M: gl.constexpr
    SLOT_N: gl.constexpr
    NUM_LDS_BUFFER: gl.constexpr
    mfma_instr_shape: gl.constexpr
    warps_per_cta: gl.constexpr
    tiles_per_warp: gl.constexpr
    WAVES_PER_EU: gl.constexpr
    TILE_SCHED: gl.constexpr
    GROUP_M: gl.constexpr
    NUM_XCDS: gl.constexpr
    token_cache_modifier: gl.constexpr
    token_scale_cache_modifier: gl.constexpr
    expert_cache_modifier: gl.constexpr
    expert_scale_cache_modifier: gl.constexpr
    result_cache_modifier: gl.constexpr
    result_scale_cache_modifier: gl.constexpr
    WARP_PIPELINE: gl.constexpr
    VGPR_PREFETCH_K: gl.constexpr
    A_SCALE_SORTED_PRESHUFFLED: gl.constexpr
    B_SCALE_PRESHUFFLED: gl.constexpr
    B_PRESHUFFLED: gl.constexpr
    ACT_FAST_RCP: gl.constexpr
    WAIT_COMMIT_SCHEME: gl.constexpr
    DS_READ_A_PAYLOAD_IN_MFMA: gl.constexpr
    DS_READ_A_SCALE_IN_MFMA: gl.constexpr
    DS_READ_B_PAYLOAD_IN_MFMA: gl.constexpr
    DS_READ_B_SCALE_IN_MFMA: gl.constexpr
    SCHED_MODE: gl.constexpr
    SOFF_UNROLL: gl.constexpr
    SCALE_FILL_MID: gl.constexpr
    ALLOW_B_VIA_LDS: gl.constexpr
    ALLOW_B_SCALE_VIA_LDS: gl.constexpr
    ALLOW_A_SCALE_VIA_LDS: gl.constexpr
    A_NUM_BUFFER: gl.constexpr
    B_NUM_BUFFER: gl.constexpr
    A_SCALE_NUM_BUFFER: gl.constexpr
    B_SCALE_NUM_BUFFER: gl.constexpr
    SCALE_SLOT_M: gl.constexpr
    SCALE_SLOT_N: gl.constexpr
    SCALE_SLOT_K: gl.constexpr
    UNROLL_EPILOGUE: gl.constexpr
    #: A short M block (at most BLOCK_M / 2 rows) runs a second, half-height tile
    #: from its own config (agents/CONCEPTS.md); the launch passes that config.
    HALF_M_TILE: gl.constexpr
    OUT_SCALE_SORTED_PRESHUFFLED: gl.constexpr
    OUT_PAYLOAD_SORTED_PRESHUFFLED: gl.constexpr
    A_PAYLOAD_SORTED_PRESHUFFLED: gl.constexpr
    #: Tiles assigned to each XCD per remap cycle. Zero remaps the whole grid.
    XCD_CHUNK_SIZE: gl.constexpr
    #: Launch M block inherited by the half-height tile for preshuffled output scales.
    OUT_SCALE_BLOCK_M: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, func_cfg, *args, **kwargs):
        spec = TuningSpec(*args, **kwargs)
        self.func_cfg = func_cfg
        annotations = TuningSpec.__annotations__
        for name, value in spec._asdict().items():
            kind = annotations[name]
            if kind is tuple:
                value = list(value)
            elif kind is bool:
                value = bool(value)
            elif kind is int:
                # int, not bool: e.g. WarpPipeline True still lands on COMPILER.
                value = int(value)
            setattr(self, name, gl.constexpr(value))

    @gluon.constexpr_function
    def num_buffers(self, operand, scale=False):
        """Ring depth for one payload or scale; zero inherits NUM_LDS_BUFFER."""
        check(operand in (0, 1), "operand must be 0 (A) or 1 (B)")
        if scale:
            depth = self.A_SCALE_NUM_BUFFER if operand == 0 else self.B_SCALE_NUM_BUFFER
        else:
            depth = self.A_NUM_BUFFER if operand == 0 else self.B_NUM_BUFFER
        return depth.value or self.NUM_LDS_BUFFER.value

    # -- storage placement policy and format decisions -----------------------------
    # Yes/no policy read from the knobs above, and nothing else: no shapes. Which
    # components *actually* go through LDS also depends on whether the tile admits a
    # direct-to-LDS copy, so the final placement is resolved in _layout.py
    # (``KernelLayout.component_via_lds``) from these.

    @gluon.constexpr_function
    def allow_component_via_lds(self, component):
        """Whether tuning permits staging a :class:`Component` through LDS.

        A payload reads ``ALLOW_B_VIA_LDS`` for B; A has no knob and is always
        permitted. A scale reads ``ALLOW_A_SCALE_VIA_LDS`` / ``ALLOW_B_SCALE_VIA_LDS``.
        A permitted component can still land in registers when its tile cannot take
        the copy; see ``KernelLayout.component_via_lds``.
        """
        operand, is_scale = component.operand_index.value, component.is_scale.value
        if is_scale:
            flag = (
                self.ALLOW_A_SCALE_VIA_LDS
                if operand == 0
                else self.ALLOW_B_SCALE_VIA_LDS
            )
            return bool(flag.value)
        return operand == 0 or bool(self.ALLOW_B_VIA_LDS.value)

    @gluon.constexpr_function
    def preshuffled(self, idx, is_scale=False):
        """Is this component already stored in HBM in the order the MFMA reads it?

        A payload is blocked 16 x 16 B: ``A_PAYLOAD_SORTED_PRESHUFFLED`` for A
        (sorted rows in padded ``BLOCK_M`` block space, no gather) and
        ``B_PRESHUFFLED`` for B, which the caller honours by handing over the permuted
        tensor. A scale is in MFMA fragment order, set by ``A_SCALE_SORTED_PRESHUFFLED``
        or ``B_SCALE_PRESHUFFLED``; never for an unscaled operand.
        """
        if not is_scale:
            if idx == 0:
                return self.A_PAYLOAD_SORTED_PRESHUFFLED.value
            return self.B_PRESHUFFLED.value
        if not self.func_cfg.has_scale(idx):
            return False
        if idx == 0:
            return self.A_SCALE_SORTED_PRESHUFFLED.value
        return self.B_SCALE_PRESHUFFLED.value

    @gluon.constexpr_function
    def ds_read_in_mfma(self, operand, scale=False):
        """Whether one component's read is assigned to the MFMA region.

        ``operand`` is 0 for A (tokens), 1 for B (experts); ``scale`` selects its
        scale rather than its payload. A component absent from a dtype emits no read.
        """
        check(operand in (0, 1), "operand must be 0 (A) or 1 (B)")
        if operand == 0:
            flag = (
                self.DS_READ_A_SCALE_IN_MFMA
                if scale
                else self.DS_READ_A_PAYLOAD_IN_MFMA
            )
        else:
            flag = (
                self.DS_READ_B_SCALE_IN_MFMA
                if scale
                else self.DS_READ_B_PAYLOAD_IN_MFMA
            )
        return bool(flag.value)

    # -- inter-wave ping-pong (WarpPipeline) ----------------------------------------
    # See _lang.pick_warp_pipeline_stage.

    @gluon.constexpr_function
    def warp_pipeline_compiler(self):
        """Hand the mfma/mem halves to TritonAMDGPUWarpPipeline."""
        return self.WARP_PIPELINE.value == int(WarpPipeline.COMPILER)
