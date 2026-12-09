# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dtype / quant-scheme enums, the LDS budget, the component, slot and pane
aggregates and the host->device NamedTuples of the gfx950 Gluon MoE grouped GEMMs.
"""

from enum import IntEnum, IntFlag
from typing import NamedTuple

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import check, strip_annotate

__all__ = [
    "A_PAYLOAD",
    "A_SCALE",
    "B_PAYLOAD",
    "B_SCALE",
    "COMPONENTS",
    "LDS_CAP_BYTES",
    "LDS_EPILOGUE_RESERVE_BYTES",
    "LDS_USABLE_BYTES",
    "OPERANDS",
    "PAYLOAD",
    "SCALE",
    "A",
    "ActivationSpec",
    "B",
    "CompSlot",
    "Component",
    "DSReadOperand",
    "DotKind",
    "DtypeQuant",
    "EpilogueMode",
    "FuncSpec",
    "Pane",
    "QuantExpertTensor",
    "QuantTokenTensor",
    "ResultTensor",
    "RoutingMeta",
    "SchedMode",
    "TileSched",
    "TuningSpec",
    "WaitCommitScheme",
    "WarpPipeline",
    "WeightGuHbmLayout",
    "dq_has_scale",
    "dq_mx_format",
    "dq_pack_divisor",
]


A = 0
B = 1
PAYLOAD = False
SCALE = True

OPERANDS = (A, B)


@aggregate
@strip_annotate
class Component:
    """One of an operand's payload and its scale. Equal by value, so it keys dicts
    and sets."""

    #: ``A`` or ``B``.
    operand_index: gl.constexpr
    #: ``SCALE`` for the operand's scale, ``PAYLOAD`` for its payload.
    is_scale: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, operand_index, is_scale):
        check(operand_index in OPERANDS, f"operand {operand_index} is not A or B")
        self.operand_index = gl.constexpr(operand_index)
        self.is_scale = gl.constexpr(bool(is_scale))

    @gluon.constexpr_function
    def index(self) -> int:
        """The component index, this component's position in ``COMPONENTS``."""
        return 2 * self.operand_index.value + int(self.is_scale.value)

    @gluon.constexpr_function
    def __eq__(self, other):
        return type(other) is type(self) and other.index() == self.index()

    @gluon.constexpr_function
    def __hash__(self):
        return self.index()

    @gluon.constexpr_function
    def __repr__(self):
        return f"Component({self.operand_index.value}, {self.is_scale.value})"

    @gluon.constexpr_function
    def __deepcopy__(self, memo):
        # A kernel deep-copies the globals its constexpr functions read, COMPONENTS
        # among them, to check them again at every launch. A component is immutable,
        # and its constructor needs arguments the copy protocol does not pass.
        return self


@aggregate
@strip_annotate
class CompSlot:
    """One slot of one component: what one copy fetches and one DS read takes."""

    component: Component
    #: The slot, in ``[0, num_slots(component.operand_index))``.
    index: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, component, index):
        self.component = component
        self.index = gl.constexpr(index)

    @gluon.constexpr_function
    def __eq__(self, other):
        return (
            type(other) is type(self)
            and other.component == self.component
            and other.index.value == self.index.value
        )

    @gluon.constexpr_function
    def __hash__(self):
        return hash((self.component.index(), self.index.value))

    @gluon.constexpr_function
    def __repr__(self):
        return f"CompSlot({self.component!r}, {self.index.value})"


@aggregate
@strip_annotate
class Pane:
    """The ``SLOT_M x SLOT_N`` part of the tile that A's slot ``m_index`` and B's slot
    ``n_index`` multiply into."""

    #: A's slot, in ``[0, num_m_slots)``.
    m_index: gl.constexpr
    #: B's slot, in ``[0, num_n_slots)``.
    n_index: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, m_index, n_index):
        self.m_index = gl.constexpr(m_index)
        self.n_index = gl.constexpr(n_index)

    @gluon.constexpr_function
    def linear_index(self, num_m_slots) -> int:
        """The pane index, this pane's position in the N-outer, M-inner traversal.

        This one number is the pane's place in three orderings at once -- the
        visitation order of the pane loop, the index of its accumulator in the
        carried tuple, and (under the even schedule) the position of its fill in
        ``_schedule._payload_buffer_load_order``. They have to agree, which is why
        they all come from here.

        Down the M axis first, so with two slots on each axis the four panes are
        visited ``(0,0), (1,0), (0,1), (1,1)`` -- the region order of the reference
        kernel in gfx950-gluon-tutorials .../a16w16/v8_sliceMN, whose four DOTs are
        ``(A_top, B_left), (A_bot, B_left), (A_top, B_right), (A_bot, B_right)``.

        With one slot on either axis this is the identity on the old row-major
        order, so only a genuinely 2-D slot split sees any change.
        """
        return self.n_index.value * num_m_slots + self.m_index.value

    @gluon.constexpr_function
    def __eq__(self, other):
        return (
            type(other) is type(self)
            and other.m_index.value == self.m_index.value
            and other.n_index.value == self.n_index.value
        )

    @gluon.constexpr_function
    def __hash__(self):
        return hash((self.m_index.value, self.n_index.value))

    @gluon.constexpr_function
    def __repr__(self):
        return f"Pane({self.m_index.value}, {self.n_index.value})"


A_PAYLOAD = Component(A, PAYLOAD)
A_SCALE = Component(A, SCALE)
B_PAYLOAD = Component(B, PAYLOAD)
B_SCALE = Component(B, SCALE)

# Canonical component order, the one Component.index counts in. The live schedule
# also uses it as its copy issue order, so changing it requires updating PER_OP
# wait-count expectations.
COMPONENTS = (A_PAYLOAD, A_SCALE, B_PAYLOAD, B_SCALE)

#: gfx950 LDS capacity, mirrors utils/_triton/arch_info.py::_LDS_CAP_BYTES["gfx950"].
LDS_CAP_BYTES = 163840
#: Headroom the operand buffers must leave for LDS the *compiler* allocates on top of
#: them -- the epilogue's convert_layout from the MFMA layout to the store layout needs
#: scratch that `lds_bytes` cannot see. Empirical: a bf16 64x256 / BLOCK_K=128 tile
#: whose explicit buffers came to exactly 163840 B was rejected at launch at 166368 B.
#: Kept small on purpose -- the tuned MXFP4 configs sit at ~153 KiB and must not move.
LDS_EPILOGUE_RESERVE_BYTES = 4096
#: What the operand buffers may actually use.
LDS_USABLE_BYTES = LDS_CAP_BYTES - LDS_EPILOGUE_RESERVE_BYTES


class DtypeQuant(IntEnum):
    """Tensor payload dtype together with its quantisation scheme."""

    BF16 = 0  # bf16, no scale
    FP8_E4M3 = 1  # fp8 e4m3, unit scales (folded into V_MFMA_*_F8F6F4)
    MXFP4 = 2  # E2M1, 2 per byte packed along K, uint8 E8M0 group 32 along K
    MXFP8 = 3  # E4M3, uint8 E8M0 group 32 along K


@gluon.constexpr_function
def dq_has_scale(dq):
    return dq in (int(DtypeQuant.MXFP4), int(DtypeQuant.MXFP8))


@gluon.constexpr_function
def dq_pack_divisor(dq):
    """Logical elements per stored container along K."""
    return 2 if dq == int(DtypeQuant.MXFP4) else 1


@gluon.constexpr_function
def dq_mx_format(dq):
    """The ``a_format`` / ``b_format`` string ``mfma_scaled`` wants."""
    if dq == int(DtypeQuant.MXFP4):
        return "e2m1"
    if dq in (int(DtypeQuant.MXFP8), int(DtypeQuant.FP8_E4M3)):
        return "e4m3"
    return None


class EpilogueMode(IntEnum):
    """Epilogue arithmetic, including shape-preserving benchmark ablations.

    Both NOP modes keep the gated reduction (gate * up), output quantisation and
    stores, so they preserve the output shape and traffic. NOP_ACTIVATION omits the
    activation function; NOP also omits bias and gammas. Operand dequantisation,
    including a per-tensor activation scale, still applies in every mode.
    """

    DEFAULT = 0
    NOP_ACTIVATION = 1
    NOP = 2


class SchedMode(IntEnum):
    """Backend scheduling hint for a K stage without compiler warp pipelining."""

    NONE = 0
    IGLP_0 = 1
    IGLP_1 = 2
    MFMA_16 = 3  # 4 x (16 MFMA, 6 LDS reads, 4 VMEM operations)
    MFMA_8 = 4  # 8 x (8 MFMA, 3 LDS reads, 2 VMEM operations)


class DotKind(IntEnum):
    """Which CDNA4 matrix instruction an operand pair maps onto."""

    MFMA = 0  # bf16 x bf16
    MFMA_SCALED = 1  # any fp4/fp8 pair, incl. FP8 x FP8 with unit scales


class WarpPipeline(IntEnum):
    """Which inter-wave ping-pong the K-loop step is built for.

    The step places MFMA and memory work in regions selected by
    ``_lang.pick_warp_pipeline_stage``.

    * ``NONE`` -- no borders. One wave group, the MFMAs and the memory work overlapped
      only by the machine scheduler.
    * ``COMPILER`` -- hand the ``mfma``/``mem`` halves to
      ``TritonAMDGPUWarpPipeline``, which turns the interleave into a two-wave-group
      ping-pong. Needs ``VGPR_PREFETCH_K == BLOCK_K`` and only applies inside the
      ``tl.range`` body.
    """

    NONE = 0
    COMPILER = 1


class WaitCommitScheme(IntEnum):
    """Commit granularity and wait placement for the live HBM-to-LDS pipeline.

    ``PER_OP`` commits each asynchronous copy separately, ``PER_PANE`` commits after
    each pane, and the per-stage modes commit once at their respective pipeline
    boundary. Direct-register loads contribute no asynchronous group.
    """

    PER_OP = 1
    PER_PANE = 2
    # Preserve the whole-stage setting used by existing cold-bench recipes.
    PER_STAGE_WHOLE = 3
    PER_STAGE_WARP_PIPELINE = 4


class DSReadOperand(IntFlag):
    """Components whose reads belong to the MFMA region instead of the memory region.

    Payload and scale placement are independent for both operands. Components that
    do not use LDS follow the same placement for their register loads.
    """

    NONE = 0
    A = 1
    B = 2
    A_SCALE = 4
    B_SCALE = 8
    ALL = A | B | A_SCALE | B_SCALE


class TileSched(IntEnum):
    LINEAR = 0  # plain row-major (pid_m, pid_n), no swizzle
    GROUP_M = 1  # pid_grid GROUP_M blocking, for L2 reuse of the token tile
    XCD_GROUP_M = 2  # remap_xcd first, then GROUP_M blocking
    # remap_xcd first, then per-expert N-major / M-inner blocking capped by GROUP_M
    # (0 = uncapped). Keeps each expert's tiles together without cross-expert slabs.
    XCD_EXPERT_NMAJOR = 3
    # Same as XCD_EXPERT_NMAJOR with serpentine pid_n across M-groups within an expert.
    XCD_EXPERT_NMAJOR_SNAKE = 4


class WeightGuHbmLayout(IntEnum):
    """Where a gated activation's gate and up columns sit along the weight's raw N
    axis in HBM.

    A contract with the caller, not a tuning knob: the kernel never permutes, so the
    weights, weight scales and bias must already be stored this way. Both layouts
    emit the same ``N / 2`` channels in the same order. Inert without a gated
    activation.
    """

    INTERLEAVED = 0  # (g, u, g, u, ...): the pair for channel j is columns 2j, 2j + 1
    # gate in [0, N/2), up in [N/2, N): the pair for channel j is columns j, N/2 + j.
    # One N slot then holds one whole side; see activations.py::gate_up_split_perm.
    SPLIT = 1


class FuncSpec(NamedTuple):
    """Plain-Python mirror of :class:`KernelFuncConfig`'s fields, carried as a single
    ``gl.constexpr`` leaf so the launch-time argument specializer walks one item instead
    of ten. Field order must match the aggregate's constructor."""

    token_dtype_quant: int
    expert_dtype_quant: int
    mma_acc_dtype: object
    activation: object  # ActivationSpec | None
    output_quant: int | None
    has_bias: bool
    has_gammas: bool
    has_gather: bool
    has_x_static_scale: bool
    # Trailing, with a default: every construction site is positional, so a new field
    # anywhere else would silently reinterpret the existing ones.
    weight_gu_hbm_layout: int = int(WeightGuHbmLayout.INTERLEAVED)
    epilogue: int = int(EpilogueMode.DEFAULT)


class TuningSpec(NamedTuple):
    """Plain-Python mirror of :class:`KernelTuningConfig`'s fields, carried as a single
    ``gl.constexpr`` leaf so the launch-time argument specializer walks one item.
    Field order must match the aggregate's constructor, skipping its
    leading ``func_cfg`` field -- that one is rebuilt from :class:`FuncSpec`."""

    BLOCK_M: int
    BLOCK_N: int
    BLOCK_K: int
    #: Requested unroll factor. The effective factor is its LCM with every active
    #: LDS/register buffer period and shuffled-scale K cadence.
    K_UNROLL: int
    SLOT_M: int
    SLOT_N: int
    NUM_LDS_BUFFER: int
    mfma_instr_shape: tuple
    warps_per_cta: tuple
    tiles_per_warp: tuple
    WAVES_PER_EU: int
    TILE_SCHED: int
    GROUP_M: int
    NUM_XCDS: int
    token_cache_modifier: str
    token_scale_cache_modifier: str
    expert_cache_modifier: str
    expert_scale_cache_modifier: str
    result_cache_modifier: str
    result_scale_cache_modifier: str
    #: :class:`WarpPipeline` -- which ping-pong the K-loop step is built for. Was a
    #: bool; ``True``/``1`` is still ``COMPILER``, so old configs keep their meaning.
    WARP_PIPELINE: int
    VGPR_PREFETCH_K: int
    #: read operand A's scales from the moe_sort_scales pre-pass output (already in
    #: routing order and MFMA fragment order) rather than the raw (M, K/32) tensor
    A_SCALE_SORTED_SHUFFLED: bool = False
    #: read operand B's scales from a CDNA4_SCALE-preshuffled tensor. The weights are
    #: static, so unlike the A-side shuffle this costs nothing at run time.
    B_SCALE_SHUFFLED: bool = False
    #: read operand B from a 16-column-blocked weight tensor -- aiter's
    #: aiter/ops/shuffle.py::shuffle_weight(w, (16, 16)), 16 x 16 B tiles for every
    #: dtype. The LDS tile takes the matching permutation, which drops the staging
    #: unit from 32 rows to 16 and removes its padding. Changes the operand contract,
    #: so the caller supplies the permuted tensor.
    B_PRESHUFFLED: bool = False
    #: use the hardware reciprocal in the fused SwiGLU instead of an IEEE divide,
    #: as the FlyDSL port does. ~1 ulp, well inside the bf16 the result is stored as.
    ACT_FAST_RCP: bool = False
    #: :class:`WaitCommitScheme` -- how coarsely the global->LDS copies are committed,
    #: and hence how many groups a ``wait_group`` count has to walk past.
    WAIT_COMMIT_SCHEME: int = int(WaitCommitScheme.PER_OP)
    #: DS-read each component in its pane's MFMA region rather than its memory
    #: region. Only LDS components have a DS read: the MFMA reads a register ring
    #: itself, so the flag does nothing for a component in registers.
    DS_READ_A_PAYLOAD_IN_MFMA: bool = False
    DS_READ_A_SCALE_IN_MFMA: bool = False
    DS_READ_B_PAYLOAD_IN_MFMA: bool = False
    DS_READ_B_SCALE_IN_MFMA: bool = False
    SCHED_MODE: int = int(SchedMode.NONE)
    #: Advance HBM pointers per unrolled body and address its steps through soffset.
    SOFF_UNROLL: bool = False
    #: At a 2x2 slot split, fill scales in the two middle panes.
    SCALE_FILL_MID: bool = False
    #: Allow B's payload through LDS. False forces preshuffled B directly into
    #: registers at its global-load pane. Either payload may also resolve to registers
    #: automatically when its LDS copy is illegal.
    ALLOW_B_VIA_LDS: bool = True
    #: Allow each operand's scales through LDS, independently. False forces
    #: direct-register scale storage. A scale may also resolve to registers
    #: automatically when its LDS copy is not legal.
    ALLOW_B_SCALE_VIA_LDS: bool = True
    ALLOW_A_SCALE_VIA_LDS: bool = True
    #: Per-component ring depths. Zero inherits NUM_LDS_BUFFER; every active
    #: component must resolve to at least two buffers, including register storage.
    A_NUM_BUFFER: int = 0
    B_NUM_BUFFER: int = 0
    A_SCALE_NUM_BUFFER: int = 0
    B_SCALE_NUM_BUFFER: int = 0
    #: Scale slot extents (agents/CONCEPTS.md): the shuffled-scale load extents,
    #: independent of the payload slot. K counts scale columns, one E8M0 byte per
    #: MX group of 32 payload K. Zero follows the payload slot extent, with K at least
    #: 8 scale columns (payload K256). A configured K extent must be a power-of-two
    #: multiple of BLOCK_K / 32 that divides total K / 32, so one physical scale load
    #: covers complete payload K steps.
    #: These fields are ignored for operands whose scales are not shuffled.
    SCALE_SLOT_M: int = 0
    SCALE_SLOT_N: int = 0
    SCALE_SLOT_K: int = 0
    #: Statically expand the finite main-loop remainder after complete unrolled bodies.
    UNROLL_EPILOGUE: bool = True
    #: An M block that holds at most BLOCK_M / 2 rows runs a second tile, BLOCK_M / 2
    #: rows high, from its own config (the half-height tile, agents/CONCEPTS.md).
    HALF_M_TILE: bool = False
    #: Fused MX output quant: write the output's E8M0 scales in the sorted-shuffled
    #: layout gemm2 reads with A_SCALE_SORTED_SHUFFLED (moe_sort_scales.cuh: one 256 B
    #: run per 32-row stripe and K256, rows at their padded routing position) instead
    #: of the raw (M, N/32) tensor. The payload stays in sorted, unpadded rows unless
    #: OUT_PAYLOAD_SORTED_PRESHUFFLED is also set.
    OUT_SCALE_SORTED_SHUFFLED: bool = False
    #: Write the output payload in the 16x16 B preshuffled order in padded
    #: ``pid_m * BLOCK_M`` block space so gemm2 can read it directly with
    #: ``A_PAYLOAD_SORTED_PRESHUFFLED``.
    OUT_PAYLOAD_SORTED_PRESHUFFLED: bool = False
    #: Read operand A's payload from a 16x16 B preshuffled tensor in padded
    #: ``pid_m * BLOCK_M`` block space (sorted rows, no gather).
    A_PAYLOAD_SORTED_PRESHUFFLED: bool = False
    #: Emit only the remainder steps that the static K runs, with no runtime guard.
    #: The host passes ``NUM_K == K // BLOCK_K``, so the count is static. The binary
    #: then runs only that ``NUM_K``: a smaller runtime ``NUM_K`` gives wrong results.
    STATIC_K_TAIL: bool = False
    #: Load the tile's raw A scales for all of K into LDS once, before the K loop,
    #: with wide coalesced loads, in place of one A-scale copy per K step. A layout
    #: takes it only for a raw A scale through LDS whose slab fits the LDS budget
    #: (``KernelLayout.a_scale_slab_tiles``); otherwise the A scales stream as before.
    A_SCALE_PRELOAD: bool = False


class ActivationSpec(NamedTuple):
    """Parameterisation of the fused gemm1 epilogue.

    Mirrors ``_triton_kernels/moe/activations.py::_swiglu`` exactly -- the kernel calls
    that very function, so the numerics cannot drift from the Triton path.
    """

    alpha: float  # 1.0 (GLM, DSv4) | 1.702 (M3)
    limit: float | None  # None (GLM) | 10.0 (DSv4) | 7.0 (M3)
    add_residual: bool  # False | False | True


class QuantTokenTensor(NamedTuple):
    """Token activations plus their optional E8M0 scales."""

    ptr: gl.tensor
    scale_ptr: gl.tensor
    stride_m: gl.tensor  # payload elements, i.e. hidden_dim // 2 for MXFP4
    # Preserve row alignment below 16 bytes for direct-to-LDS scale copies.
    scale_stride_m: gl.constexpr
    scale_stride_k: gl.constexpr  # constexpr: folds the stage bump into the address


class QuantExpertTensor(NamedTuple):
    """Expert weights, ``(E, K/pack, N)`` with ``stride(-2) == 1``, plus optional scales."""

    ptr: gl.tensor
    scale_ptr: gl.tensor
    stride_e: gl.tensor
    stride_k: gl.tensor
    stride_n: gl.tensor
    scale_stride_e: gl.tensor
    scale_stride_n: gl.tensor
    scale_stride_k: gl.constexpr  # constexpr: folds the stage bump into the address


class ResultTensor(NamedTuple):
    """Destination of the GEMM.

    ``ptr`` addresses a ``(1, M, N)`` buffer -- ``reduce_grouped`` indexes the leading
    split-k axis even though ``split_k`` is unconditionally 1 here, so the axis must
    not be dropped. ``scale_ptr`` is non-None only for the fused MX output quant,
    in which case ``ptr`` holds the quantized payload.
    """

    ptr: gl.tensor
    scale_ptr: gl.tensor
    stride_m: gl.tensor
    stride_n: gl.tensor
    scale_stride_m: gl.tensor
    scale_stride_n: gl.tensor


class RoutingMeta(NamedTuple):
    """Family-A routing convention (``RoutingData`` + ``reduce_grouped``)."""

    # packed (block_id << 16) | expt_id per launched pid; -1 means "no work, skip"
    expt_block_pid_map: gl.tensor
    expt_hist: gl.tensor  # int32 [n_expts_tot]
    expt_offs_raw: gl.tensor  # int32 [n_expts_tot + 1]
    expt_offs_sum: gl.tensor  # int32 scalar (token_offs_pad[-1])
    gather_indx: gl.tensor  # uint16 if n_gates <= 65535 else int32
    gammas: gl.tensor  # fp32 [n_gates]; may be None
    n_expts_act: gl.constexpr
