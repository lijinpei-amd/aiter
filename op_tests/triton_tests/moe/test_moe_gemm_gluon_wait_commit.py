# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check emitted async groups against an independent CPU completion queue."""

from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from aiter.ops.triton._gluon_kernels.gfx950.moe import _lds
from aiter.ops.triton._gluon_kernels.gfx950.moe import _pipeline as buffered
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import maybe_unwrap
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import CopyUnit
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import compute_schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    A_SCALE,
    B_PAYLOAD,
    B_SCALE,
    COMPONENTS,
    SCALE,
    A,
    B,
    Component,
    CompSlot,
    WaitCommitScheme,
)


@dataclass
class _ScheduleConfig:
    """Small scheduling inputs, independent of MFMA layout/resource constraints.

    One duck-typed object stands in for the func config, the tuning config and the
    ``KernelLayout`` alike: it is passed wherever production passes any of the three.
    """

    nm: int
    nn: int
    WAIT_COMMIT_SCHEME: WaitCommitScheme
    SCALE_FILL_MID: bool
    scales: tuple = (True, True)
    scale_async: tuple = (True, True)
    payload_async: tuple = (True, True)
    a_scale_q: int = 1
    SOFF_UNROLL: bool = False
    K_UNROLL: int = 1
    UNROLL_EPILOGUE: bool = True
    BLOCK_K: int = 256
    output_quant = None
    has_gammas = False
    has_bias = False
    token_cache_modifier: str = ""
    token_scale_cache_modifier: str = ""
    expert_cache_modifier: str = ""
    expert_scale_cache_modifier: str = ""

    @property
    def func_cfg(self):
        return self

    def has_scale(self, idx):
        return self.scales[idx]

    @property
    def num_m_slots(self):
        return self.nm

    @property
    def num_n_slots(self):
        return self.nn

    @property
    def num_slots(self):
        return self.nm, self.nn

    @property
    def component_via_lds(self):
        return tuple(
            flag
            for operand in zip(self.payload_async, self.scale_async)
            for flag in operand
        )

    def preshuffled(self, idx, is_scale=False):
        return is_scale and idx == 0 and self.a_scale_q > 1

    accumulator_fragment_shape_pane = (32, 32)

    @property
    def scale_slot_nonk(self):
        a, b = self.accumulator_fragment_shape_pane
        return a * self.a_scale_q, b

    @property
    def scale_block_k_storage(self):
        return self.BLOCK_K // 32

    @property
    def component_copy_unit(self):
        raw = CopyUnit((1, 1), (1, 8), None, 1, (8, ((0, 1), (0, 2), (0, 4))))
        return (raw,) * len(COMPONENTS)

    @property
    def component_block_k_storage(self):
        return (self.BLOCK_K, self.scale_block_k_storage) * 2

    scale_slot_k = (8, 8)

    @property
    def component_slot_extents(self):
        return tuple(
            (self.scale_slot_nonk[idx], self.scale_slot_k[idx])
            if component.is_scale.value
            else (self.accumulator_fragment_shape_pane[idx], self.BLOCK_K)
            for component in COMPONENTS
            for idx in (component.operand_index.value,)
        )

    @property
    def component_slot_span(self):
        return tuple(
            (
                nonk // self.accumulator_fragment_shape_pane[component.operand_index.value],
                k // self.component_block_k_storage[component.index()],
            )
            for (nonk, k), component in zip(self.component_slot_extents, COMPONENTS)
        )

    def buffer_live_span(self, idx, scale=False):
        return self.num_buffers(idx, scale)

    def num_buffers(self, idx, scale=False):
        return 3

    def ds_read_in_mfma(self, operand, scale=False):
        return False

    epilogue_inputs_via_lds = False

    def num_k_tiles(self, K):
        assert K % self.BLOCK_K == 0
        return K // self.BLOCK_K

    def make_schedule(self, num_k=64, epilogue_groups=0):
        """The build's schedule; the default K is long enough for any test depth."""
        return compute_schedule(self, self, num_k * self.BLOCK_K, epilogue_groups)


def _config(shape, scheme, middle, traffic):
    tc = _ScheduleConfig(*shape, scheme, middle)
    if traffic == "no-scales":
        tc.scales = (False, False)
    elif traffic == "a-direct-scale":
        tc.scale_async = (False, True)
    elif traffic == "b-direct-scale":
        tc.scale_async = (True, False)
    elif traffic == "direct-scales":
        tc.scale_async = (False, False)
    elif traffic == "shared-a-pair":
        tc.a_scale_q = 2
    elif traffic == "shared-a-whole":
        tc.a_scale_q = tc.nm
    elif traffic == "a-register-payload":
        tc.scales = (False, False)
        tc.payload_async = (False, True)
    elif traffic == "register-payloads":
        tc.scales = (False, False)
        tc.payload_async = (False, False)
    return tc


def _reference_panes(tc):
    # State the copy order independently of production's pane/group helpers.
    if (tc.nm, tc.nn) == (2, 2):
        payloads = [
            CompSlot(B_PAYLOAD, 0),
            CompSlot(A_PAYLOAD, 0),
            CompSlot(A_PAYLOAD, 1),
            CompSlot(B_PAYLOAD, 1),
        ]
    else:
        payloads = []
        for tile in range(max(tc.nm, tc.nn)):
            if tile < tc.nm:
                payloads.append(CompSlot(A_PAYLOAD, tile))
            if tile < tc.nn:
                payloads.append(CompSlot(B_PAYLOAD, tile))
    copies = [[] for _ in range(tc.nm * tc.nn)]
    reads = [set() for _ in copies]
    for pane, payload in enumerate(payloads):
        component, tile = payload.component, payload.index.value
        operand = component.operand_index.value
        assert not component.is_scale.value
        copies[pane].append(payload)
        if tc.component_via_lds[component.index()]:
            reads[pane].add(payload)
        scale_component = Component(operand, SCALE)
        if not (
            tc.has_scale(operand) and tc.component_via_lds[scale_component.index()]
        ):
            continue
        owner = tile - tile % tc.a_scale_q if operand == A else tile
        if tile == owner:
            reads[pane].add(CompSlot(scale_component, owner))
            scale_slot = (
                1 + tile if tc.SCALE_FILL_MID and (tc.nm, tc.nn) == (2, 2) else pane
            )
            copies[scale_slot].append(CompSlot(scale_component, tile))
    # Within a pane, components issue in A, A-scale, B, B-scale order.
    component_rank = {
        A_PAYLOAD: 0,
        A_SCALE: 1,
        B_PAYLOAD: 2,
        B_SCALE: 3,
    }
    ordered = [
        tuple(sorted(pane, key=lambda copy: component_rank[copy.component]))
        for pane in copies
    ]
    return ordered, reads


def _reference_groups(tc, copies):
    def is_async(copy):
        return tc.component_via_lds[copy.component.index()]

    # A pane or step that copies nothing through LDS commits no group.
    asynchronous = [tuple(copy for copy in pane if is_async(copy)) for pane in copies]
    if tc.WAIT_COMMIT_SCHEME == WaitCommitScheme.PER_OP:
        return tuple(tuple((copy,) for copy in pane) for pane in asynchronous)
    if tc.WAIT_COMMIT_SCHEME == WaitCommitScheme.PER_PANE:
        return tuple((pane,) if pane else () for pane in asynchronous)
    whole = tuple(copy for pane in asynchronous for copy in pane)
    return ((),) * (len(copies) - 1) + (((whole,) if whole else ()),)


class _Descriptor:
    def __init__(self, component, tc):
        self.component = component
        operand = component.operand_index.value
        self.q = tc.a_scale_q if component == A_SCALE else 1
        self.tiles = (tc.nm if operand == A else tc.nn) // self.q

    def index(self, index):
        stage, tile = divmod(maybe_unwrap(index), self.tiles)
        return stage, self.component, tile * self.q


class _LDSRecorder:
    """Run actual LDS copy guards; replace only the hardware copy operation."""

    def __init__(self, tc):
        self.func_cfg = self.tuning_cfg = self.layout = tc
        self.a_payload_lds_ptr = _Descriptor(A_PAYLOAD, tc)
        self.a_scale_lds_ptr = _Descriptor(A_SCALE, tc)
        self.b_payload_lds_ptr = _Descriptor(B_PAYLOAD, tc)
        self.b_scale_lds_ptr = _Descriptor(B_SCALE, tc)
        self.pane = 0
        self.pending = []
        self.copies = [[] for _ in range(tc.nm * tc.nn)]
        self.groups = [[] for _ in self.copies]

    def _slot_ptr(self, component, buffer, tile):
        return _lds.LDSManager._slot_ptr.fn(self, component, buffer, tile)

    def buffer_load_component(self, component, via_lds, buffer, tile, *args):
        if via_lds:
            _lds.LDSManager.buffer_load_component.fn(
                self, component, via_lds, buffer, tile, *args
            )
        else:
            # A register load has no LDS destination and owns no async-copy group.
            if not component.is_scale.value:
                self.copies[self.pane].append(CompSlot(component, tile))
            return (0,)

    def copy(self, descriptor, base, offsets, modifier, soffset):
        stage, component, tile = descriptor
        assert stage == 2, "The emitter must index the requested LDS stage."
        self.copies[self.pane].append(CompSlot(component, tile))
        self.pending.append(CompSlot(component, tile))

    def commit_buffer_load(self):
        self.groups[self.pane].append(tuple(self.pending))
        self.pending.clear()


def _steady_step(tc):
    """A schedule and its runtime-remainder step: steady state at K phase zero.

    Every component fills there and nothing is unrolled, so the step's copies are the
    pane ownership itself, with dynamic ring indices.
    """
    tc.UNROLL_EPILOGUE = False
    schedule = tc.make_schedule()
    return schedule, schedule.remainder_step(0)


def _trace_emitter(tc, monkeypatch, defer_stage_commit=False):
    tc.ALLOW_B_VIA_LDS = True
    tc.num_buffers = lambda operand, scale=False: 3
    tc.operand_storage_ty = lambda operand: SimpleNamespace(primitive_bitwidth=8)
    sink = _LDSRecorder(tc)
    schedule, step = _steady_step(tc)
    pc = SimpleNamespace(
        lds_ptrs=sink,
        func_cfg=tc,
        tuning_cfg=tc,
        layout=tc,
        schedule=schedule,
        a_hbm_offs=(0,) * tc.nm,
        b_hbm_offs=(0,) * tc.nn,
        a_scale_hbm_offs=(0,) * tc.nm,
        b_scale_hbm_offs=(0,) * tc.nn,
        s_step=0,
        a_scale_stride_k=0,
        b_scale_stride_k=0,
    )
    pointers = SimpleNamespace(
        a_hbm_ptr=1,
        a_scale_hbm_ptr=2,
        b_hbm_ptr=3,
        b_scale_hbm_ptr=4,
    )
    buffers = (
        (0,) * (3 * tc.nm) if not tc.component_via_lds[A_PAYLOAD.index()] else (),
        (0,) * (3 * tc.nn) if not tc.component_via_lds[B_PAYLOAD.index()] else (),
        (
            (0,) * (3 * tc.nm)
            if tc.has_scale(A) and not tc.component_via_lds[A_SCALE.index()]
            else ()
        ),
        (
            (0,) * (3 * tc.nn)
            if tc.has_scale(B) and not tc.component_via_lds[B_SCALE.index()]
            else ()
        ),
    )

    def check_assumption(value):
        assert value

    with monkeypatch.context() as patch:
        patch.setattr(_lds, "_buffer_load_to_lds", sink.copy)
        patch.setattr(buffered, "_index", buffered._index.fn)
        patch.setattr(buffered, "_replace_fragments", buffered._replace_fragments.fn)
        patch.setattr(buffered, "_load_comp", buffered._load_comp.fn)
        patch.setattr(buffered.gl, "static_range", range)
        patch.setattr(buffered.gl, "assume", check_assumption)
        for pane in range(tc.nm * tc.nn):
            sink.pane = pane
            buffers = buffered._buffer_load_pane.fn(
                pc,
                pointers,
                buffers,
                0,
                step,
                pane % tc.nm,
                pane // tc.nm,
                MARK_TILE=not defer_stage_commit,
            )
    if defer_stage_commit:
        assert not any(sink.groups)
        sink.commit_buffer_load()
    assert not sink.pending
    return tuple(tuple(pane) for pane in sink.copies), tuple(
        tuple(pane) for pane in sink.groups
    )


@pytest.mark.parametrize("shape", [(2, 2), (4, 2), (2, 4), (4, 4)])
@pytest.mark.parametrize(
    "scheme", list(WaitCommitScheme), ids=lambda scheme: scheme.name
)
@pytest.mark.parametrize(
    "middle", [False, True], ids=["paired-scales", "middle-scales"]
)
@pytest.mark.parametrize(
    "traffic",
    [
        "both-scales",
        "no-scales",
        "a-direct-scale",
        "b-direct-scale",
        "direct-scales",
        "shared-a-pair",
        "shared-a-whole",
        "a-register-payload",
        "register-payloads",
    ],
)
def test_emitted_groups_and_waits_retire_required_copies(
    shape, scheme, middle, traffic, monkeypatch
):
    tc = _config(shape, scheme, middle, traffic)
    copies, reads = _reference_panes(tc)
    expected = _reference_groups(tc, copies)
    emitted_copies, emitted_groups = _trace_emitter(tc, monkeypatch)
    assert emitted_copies == tuple(copies)
    assert emitted_groups == expected
    # Tie the schedule's commit plan to the traced emitter, not a parallel model. At
    # a steady-state step every component is active, which is the situation this
    # reference describes.
    schedule, step = _steady_step(tc)
    assert (
        tuple(schedule.commits(step, pane) for pane in range(tc.nm * tc.nn)) == expected
    )
    for pane, operations in enumerate(copies):
        # Ownership keeps direct-register destinations because the schedule still
        # issues them; only scales are dropped from the async view, since a register
        # scale has no commit group while a register payload still occupies its pane.
        nominal = tuple(
            (
                slot
                if (
                    not component.is_scale.value
                    or slot is None
                    or tc.component_via_lds[component.index()]
                )
                else None
            )
            for component, slot in zip(COMPONENTS, schedule.buffer_load_slots(pane))
        )
        slot_of = {copy.component: copy.index.value for copy in operations}
        assert nominal == tuple(slot_of.get(component) for component in COMPONENTS)

    # The wait plan is not re-derived here. It is covered end to end by two
    # independent FIFO oracles that model every pipeline region rather than a
    # nominal steady-state step: `_Machine` in
    # test_moe_gemm_gluon_buffered_schedule.py, which drives the real emitter, and
    # `_audit_buffer_schedule` in gluon_buffer_audit.py. This test's job is
    # the ownership/grouping half of the contract, above.


@pytest.mark.parametrize(
    "scheme",
    [
        WaitCommitScheme.PER_STAGE_WARP_PIPELINE,
        WaitCommitScheme.PER_STAGE_WHOLE,
    ],
)
def test_stage_commit_can_close_after_the_pane_walk(scheme, monkeypatch):
    tc = _config((4, 2), scheme, False, "shared-a-pair")
    copies, _ = _reference_panes(tc)
    _, emitted = _trace_emitter(tc, monkeypatch, defer_stage_commit=True)
    assert emitted == _reference_groups(tc, copies)


@pytest.mark.parametrize(
    "scheme", list(WaitCommitScheme), ids=lambda scheme: scheme.name
)
def test_register_only_panes_need_no_cooperative_fence(scheme, monkeypatch):
    from aiter.ops.triton._gluon_kernels.gfx950.moe import _pipeline as pipeline

    waits, barriers = [], []
    tc = _config((4, 2), scheme, False, "register-payloads")
    tc.warp_pipeline_compiler = lambda: False
    tc.SCHED_MODE = 0
    tc.BLOCK_K = 256
    tc.ds_read_in_mfma = lambda *args: False
    schedule, step = _steady_step(tc)
    pc = SimpleNamespace(
        tuning_cfg=tc,
        layout=tc,
        func_cfg=tc,
        schedule=schedule,
        lds_ptrs=SimpleNamespace(
            wait_buffer_load_groups=waits.append, commit_buffer_load=lambda: None
        ),
    )
    regs = SimpleNamespace(
        a_payload=(), a_scale=(), b_payload=(), b_scale=(), acc=(0,) * 8
    )
    monkeypatch.setattr(pipeline.gl, "barrier", lambda: barriers.append(True))
    monkeypatch.setattr(pipeline.gl, "static_range", range)
    monkeypatch.setattr(pipeline, "amd_sched_barrier", lambda: None)
    monkeypatch.setattr(pipeline, "_ds_read_pane", lambda *args: ((), (), (), ()))
    monkeypatch.setattr(
        pipeline,
        "_buffer_load_pane",
        lambda pc, ptrs, buffers, *args, **kwargs: buffers,
    )
    monkeypatch.setattr(pipeline, "_advance", lambda pc, ptrs, *args: ptrs)
    monkeypatch.setattr(pipeline, "_rotate_buffers", lambda buffers, *args: buffers)
    monkeypatch.setattr(pipeline, "_take_operand_pairs", lambda *args: ())
    monkeypatch.setattr(pipeline, "_PipelineRegFragments", lambda *args: args)
    monkeypatch.setattr(pipeline, "_maybe_block_dot", lambda *args: 0)
    pipeline._step_live.fn(pc, None, ((), (), (), ()), regs, 1, step)
    assert not waits
    assert not barriers


@pytest.mark.parametrize(
    "scheme",
    [
        WaitCommitScheme.PER_STAGE_WARP_PIPELINE,
        WaitCommitScheme.PER_STAGE_WHOLE,
    ],
    ids=lambda scheme: scheme.name,
)
@pytest.mark.parametrize("compiler", [False, True], ids=["none", "compiler"])
@pytest.mark.parametrize(
    "dot,in_loop,drain,a_depth",
    [
        (False, False, False, 3),
        (True, True, False, 3),
        (True, False, True, 2),
        (True, False, True, 3),
    ],
    ids=["prefetch", "loop", "drain", "drain-copies-nothing"],
)
def test_pipeline_stage_commit_boundaries(
    scheme, compiler, dot, in_loop, drain, a_depth, monkeypatch
):
    """Execute the unified step and record ordering at its actual region borders.

    The drain's first step still copies A (F = 2 against depth 3) at ``a_depth = 2``,
    and copies nothing at ``a_depth = 3``, when it must commit no group.
    """
    from aiter.ops.triton._gluon_kernels.gfx950.moe import _pipeline as pipeline

    events = []
    tc = _config((2, 2), scheme, False, "no-scales")
    tc.num_buffers = lambda operand, scale=False: a_depth if operand == 0 else 3
    tc.warp_pipeline_compiler = lambda: compiler
    tc.SCHED_MODE = 0
    tc.BLOCK_K = 256
    tc.ds_read_in_mfma = lambda *args: False
    schedule = tc.make_schedule(epilogue_groups=2)
    if not dot:
        step = schedule.prologue_step(-1)
    elif in_loop:
        step = schedule.loop_step(0)
    else:
        step = schedule.drain_step(0, 0)
    assert schedule.dot(step) == dot and schedule.in_loop(step) == in_loop
    assert schedule.is_drain(step) == drain
    wait = schedule.wait(step)
    assert wait is not None, "a per-tile step that reads LDS waits once, at its head"
    pc = SimpleNamespace(
        func_cfg=tc,
        tuning_cfg=tc,
        layout=tc,
        schedule=schedule,
        lds_ptrs=SimpleNamespace(
            wait_buffer_load_groups=lambda count: events.append(("wait", count)),
            commit_buffer_load=lambda: events.append(("commit",)),
        ),
    )
    regs = SimpleNamespace(
        a_payload=(), a_scale=(), b_payload=(), b_scale=(), acc=(0,) * 4
    )

    @contextmanager
    def stage(name):
        events.append(("enter", name))
        yield
        events.append(("exit", name))

    def pick_stage(enabled):
        assert bool(maybe_unwrap(enabled)) == (compiler and in_loop)
        return stage

    buffer_load_fn = pipeline._buffer_load_pane.fn

    def buffer_load(pc, ptrs, buffers, *args, **kwargs):
        assert bool(maybe_unwrap(kwargs["MARK_TILE"])) == (
            scheme == WaitCommitScheme.PER_STAGE_WARP_PIPELINE
        )
        events.append(("load",))
        return buffer_load_fn(pc, ptrs, buffers, *args, **kwargs)

    monkeypatch.setattr(pipeline, "pick_stage", pick_stage)
    monkeypatch.setattr(pipeline.gl, "static_range", range)
    monkeypatch.setattr(pipeline, "amd_sched_barrier", lambda: None)
    monkeypatch.setattr(
        pipeline.gl.amd.cdna4, "sched_barrier", lambda mask: None, raising=False
    )
    monkeypatch.setattr(pipeline, "_load_comp", lambda pc, ptrs, ring, *args: ring)
    monkeypatch.setattr(pipeline, "_buffer_load_pane", buffer_load)
    monkeypatch.setattr(pipeline, "_ds_read_pane", lambda *args: ((), (), (), ()))
    monkeypatch.setattr(pipeline, "_take_operand_pairs", lambda *args: ())
    monkeypatch.setattr(pipeline, "_PipelineRegFragments", lambda *args: args)
    monkeypatch.setattr(pipeline, "_rotate_buffers", lambda buffers, *args: buffers)
    monkeypatch.setattr(pipeline, "_advance", lambda pc, ptrs, *args: ptrs)
    monkeypatch.setattr(
        pipeline, "_maybe_block_dot", lambda *args: events.append(("dot",))
    )
    pipeline._step_live.fn(pc, None, ((), (), (), ()), regs, 1, step)
    assert [event for event in events if event[0] == "wait"] == [("wait", wait)]
    assert events[0] == ("wait", wait)
    if drain and a_depth == 3:
        # Nothing copied through LDS: no group, and no commit region either.
        assert ("commit",) not in events and ("enter", "commit") not in events
        return
    assert events.count(("commit",)) == 1
    commit = events.index(("commit",))
    assert events[:commit].count(("load",)) == 4
    if scheme == WaitCommitScheme.PER_STAGE_WARP_PIPELINE:
        assert events[commit - 1] == ("load",)
        assert events[commit + 1] == ("exit", "mem")
        assert events[commit + 2] == ("enter", "mfma")
    else:
        assert events[commit - 2] == ("exit", "mfma")
        assert events[commit - 1] == ("enter", "commit")
        assert events[commit + 1] == ("exit", "commit")
        assert commit == len(events) - 2
