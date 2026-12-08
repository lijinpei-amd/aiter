# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Execute the unified schedule on CPU with symbolic HBM/LDS/register values.

Only hardware operations and Gluon aggregates are replaced.  The actual driver,
fill guards, pointer advances, register tuple updates, DS reads and waits
run as Python, so the oracle observes their issue history rather than reproducing
the pipeline implementation.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from aiter.ops.triton._gluon_kernels.gfx950.moe import _pipeline as pipeline
from aiter.ops.triton._gluon_kernels.gfx950.moe import moe_gemm as kernel
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import maybe_unwrap
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import Schedule, StepKind
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    A_SCALE,
    B_PAYLOAD,
    B_SCALE,
    COMPONENTS,
    OPERANDS,
    PAYLOAD,
    SCALE,
    A,
    Component,
    CompSlot,
    Pane,
    WaitCommitScheme,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._validate import validate
from op_tests.triton_tests.moe.test_moe_gemm_gluon_scale_layout import _HostView
from op_tests.triton_tests.moe.test_moe_gemm_gluon_wait_commit import _ScheduleConfig


class _Config(_ScheduleConfig):
    """Like its base: one duck-typed func config, tuning config and layout."""

    def __init__(
        self,
        scheme,
        depths,
        register_mask,
        *,
        shape=(2, 2),
        scales=True,
        packed=False,
        read_mask=0,
        middle=False,
        unroll=3,
        unroll_epilogue=True,
        static_k_tail=False,
        soff=False,
        scale_steps=None,
        slots_per_scale_slot=(1, 1),
        compiler_pipeline=False,
    ):
        super().__init__(*shape, scheme, middle)
        self.depths = dict(zip(COMPONENTS, depths, strict=True))
        self.scales = (scales, scales)
        self.payload_async = (
            not bool(register_mask & 8),
            not bool(register_mask & 1),
        )
        self.scale_async = (not bool(register_mask & 2), not bool(register_mask & 4))
        self.ALLOW_B_VIA_LDS = not (register_mask & 1)
        self.packed = packed
        self.scale_steps = scale_steps or ((2, 2) if packed else (1, 1))
        self.slots_per_scale_slot = slots_per_scale_slot
        self.compiler_pipeline = compiler_pipeline
        self.read_mask = read_mask
        self.K_UNROLL = unroll
        self.UNROLL_EPILOGUE = unroll_epilogue
        self.STATIC_K_TAIL = static_k_tail
        self.SOFF_UNROLL = soff
        self.SCHED_MODE = 0
        self.SLOT_M = self.SLOT_N = 1
        self.BLOCK_K = 128 if packed else 256
        self.mma_acc_dtype = None
        self.output_quant = None

    def num_buffers(self, operand, scale=False):
        return self.depths[Component(operand, scale)]

    def buffer_live_span(self, operand, scale=False):
        return (self.num_buffers(operand, scale) - 1) * (
            self.scale_r(operand) if scale else 1
        ) + 1

    def active_components(self):
        return tuple(
            component
            for component in COMPONENTS
            if not component.is_scale.value
            or self.has_scale(component.operand_index.value)
        )

    def sizing(self):
        """``(depth, peeled, unroll)``, which do not depend on K."""
        schedule = Schedule(self, self, self.BLOCK_K)
        return (
            maybe_unwrap(schedule.depth),
            maybe_unwrap(schedule.peeled),
            maybe_unwrap(schedule.unroll),
        )

    def minimum_num_k(self):
        return sum(self.sizing())

    def slot_nonk(self, operand):
        return (self.SLOT_M, self.SLOT_N)[operand]

    def scale_slot_nonk(self, operand):
        return self.slot_nonk(operand) * self.slots_per_scale_slot[operand]

    @property
    def scale_block_k(self):
        return self.BLOCK_K // 32

    def scale_slot_k(self, operand):
        steps = self.scale_steps[operand] if self.has_scale(operand) else 1
        return self.scale_block_k * steps

    def scale_r(self, operand):
        """``R``, the steps one scale slot spans: ``scale_slot_k / scale_block_k``."""
        return self.scale_slot_k(operand) // self.scale_block_k

    def scale_q(self, operand):
        """``Q``, the slots one scale slot spans: ``scale_slot_nonk / slot_nonk``."""
        return self.scale_slot_nonk(operand) // self.slot_nonk(operand)


    def operand_storage_ty(self, operand):
        return SimpleNamespace(primitive_bitwidth=8)

    def ds_read_in_mfma(self, operand, scale=False):
        return bool(self.read_mask & (1 << (operand + 2 * scale)))

    def warp_pipeline_compiler(self):
        return self.compiler_pipeline

    dot_result_fragment_layout = None

    @property
    def accumulator_fragment_shape_pane(self):
        return [self.SLOT_M, self.SLOT_N]


@dataclass(frozen=True)
class _Fragment:
    component: Component
    tile: int
    mini: int
    k: int

    def to(self, dtype):
        return self


def _pointers(a, b, a_scale, b_scale):
    return SimpleNamespace(
        a_hbm_ptr=a, b_hbm_ptr=b, a_scale_hbm_ptr=a_scale, b_scale_hbm_ptr=b_scale
    )


def _fragments(a, a_scale, b, b_scale, acc):
    return SimpleNamespace(
        a_payload=a, a_scale=a_scale, b_payload=b, b_scale=b_scale, acc=acc
    )


class _Machine:
    """Literal copy FIFO and immutable fragment lifetimes, with absolute K tiles.

    Step ``x`` issues the MFMAs of K tile ``x``, DS-reads tile ``x + 1`` and copies
    tile ``x + F``.
    """

    def __init__(self, tc, num_k):
        self.tc, self.num_k = tc, num_k
        self.current_step = None
        self.loads, self.reads, self.mfmas = set(), set(), set()
        self.pending, self.committed, self.outstanding = [], [], []
        self.copy_events = {}
        self.completed = set()
        self.lds = {}
        self.steps = []
        self.current_in_loop = False
        self.current_drain = False
        self.current_post_join = False
        self.events = []
        # The latest wait as (immediate, groups committed and events recorded when it
        # issued), held until the reads it guards are checked against it.
        self.wait = None
        # Per group, the events index of its last LDS copy; per checked wait,
        # (step, pane, in loop, (immediate, window)), the window read off the
        # emitted loads as LLVM's asyncmark wait counts them.
        self.group_ends, self.windows = [], []

    @property
    def ds_read_tile(self):
        return self.current_step + 1

    def load(self, component, ring, mini, pointer):
        tc = self.tc
        operand, is_scale = component.operand_index.value, component.is_scale.value
        tile = pointer
        r = tc.scale_r(operand) if is_scale else 1
        q = tc.scale_q(operand) if is_scale else 1
        assert 0 <= tile < self.num_k, "HBM load exceeded the K strip"
        live_span = (tc.depths[component] - 1) * r + 1
        load_to_mfma_distance = live_span - int(tc.component_in_reg(component))
        assert tile == self.current_step + load_to_mfma_distance
        assert tile % r == 0 and mini % q == 0
        token = component, mini, tile
        assert token not in self.loads, "HBM tile loaded more than once"
        self.loads.add(token)
        self.events.append(
            (
                self.current_step,
                self.current_in_loop,
                self.current_drain,
                "load",
                component,
                tile,
                mini,
            )
        )
        fragments = tuple(
            _Fragment(component, tile + k, mini + mn, 0)
            for mn in range(q)
            for k in range(r)
        )
        if tc.component_via_lds(component):
            self.copy_events[token] = len(self.events) - 1
            key = component, mini, ring
            if key in self.lds:
                old = self.lds[key][0]
                assert (
                    component,
                    mini,
                    old,
                ) in self.reads, "LDS overwritten before its DS read"
            assert ring == tile // r % tc.depths[component]
            self.lds[key] = tile, fragments
            self.pending.append(token)
        return fragments

    def buffer_load_payload(
        self, operand, VIA_LDS, ring, mini, pointer, offset, soff=0
    ):
        fragments = self.load(Component(operand, PAYLOAD), ring, mini, pointer + soff)
        if not VIA_LDS:
            return fragments

    def buffer_load_scale(self, operand, VIA_LDS, ring, mini, pointer, offset, soff=0):
        fragments = self.load(Component(operand, SCALE), ring, mini, pointer + soff)
        if not VIA_LDS:
            return fragments

    def commit_buffer_load(self):
        group = tuple(self.pending)
        assert group, "committed an empty group"
        self.pending.clear()
        self.committed.append(group)
        self.outstanding.append(group)
        self.group_ends.append(max(self.copy_events[t] for t in group))

    def commit_epilogue_group(self):
        # `_stage_epilogue_inputs`' bias and gamma copies: a group with no copy of
        # the pipeline's. Its mark repeats the previous one, as an asyncmark does.
        self.committed.append(())
        self.outstanding.append(())
        self.group_ends.append(self.group_ends[-1] if self.group_ends else -1)

    def wait_buffer_load_groups(self, count):
        assert self.wait is None, "two waits before one read point"
        self.wait = count, len(self.committed), len(self.events)
        while len(self.outstanding) > count:
            self.completed.update(self.outstanding.pop(0))

    def required(self, pane):
        tc = self.tc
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
        required = set()
        for pos, payload in enumerate(payloads):
            if pane is not None and pane != pos:
                continue
            operand, mini = payload.component.operand_index.value, payload.index.value
            for component in (Component(operand, PAYLOAD), Component(operand, SCALE)):
                if component in tc.active_components() and tc.component_via_lds(
                    component
                ):
                    if component.is_scale.value and (
                        self.ds_read_tile % tc.scale_r(operand)
                        or mini % tc.scale_q(operand)
                    ):
                        continue
                    required.add((component, mini, self.ds_read_tile))
        return required

    def check_wait(self, pane):
        """The wait before this read point retires exactly the copies it reads.

        Checked when the pane first reads, against the FIFO as it stood when the wait
        issued: the immediate must leave the newest required group retired and every
        newer one in flight. A per-tile scheme waits once, before pane zero, for the
        whole step (``pane=None``).
        """
        required = self.required(pane)
        if required:
            assert self.wait is not None, (self.current_step, pane, "no wait")
            actual, committed, issued = self.wait
            youngest = max(
                i
                for i, group in enumerate(self.committed[:committed])
                if required.intersection(group)
            )
            window = sorted(
                (event[4].index(), event[6])
                for event in self.events[self.group_ends[youngest] + 1 : issued]
                if event[3] == "load"
            )
            self.windows.append(
                (self.current_step, pane, self.current_in_loop, (actual, tuple(window)))
            )
            expected = committed - youngest - 1
            if self.current_post_join:
                expected = min(15, expected)
            assert actual == expected, (
                self.current_step,
                pane,
                actual,
                expected,
                youngest,
                self.committed[:committed],
            )
        else:
            assert self.wait is None, (self.current_step, pane, self.wait)
        self.wait = None

    def ds_read_payload(self, operand, ring, mini):
        component = Component(operand, PAYLOAD)
        token = component, mini, self.ds_read_tile
        assert token in self.completed, "DS read issued before its async copy completed"
        actual, fragments = self.lds[component, mini, ring]
        assert actual == self.ds_read_tile
        self.reads.add(token)
        return fragments[0]

    def ds_read_scale(self, operand, ring, mini):
        component = Component(operand, SCALE)
        token = component, mini, self.ds_read_tile
        assert token in self.completed, "Scale DS read issued before its copy completed"
        actual, fragments = self.lds[component, mini, ring]
        assert actual == self.ds_read_tile
        self.reads.add(token)
        return fragments

    def dot(self, a, b, accumulator, fc, tc, layout, enabled, phase):
        if not enabled:
            return accumulator
        self.events.append(
            (
                self.current_step,
                self.current_in_loop,
                self.current_drain,
                "mfma",
                None,
                accumulator,
                None,
            )
        )
        assert 0 <= accumulator < self.num_k
        assert phase == accumulator * tc.BLOCK_K // 128 % 2
        for operand, (payload, scale) in zip(OPERANDS, (a, b)):
            assert payload.component == Component(operand, PAYLOAD)
            assert payload.k == 0
            assert payload.tile == accumulator, (
                "MFMA consumed stale or overwritten registers"
            )
            if tc.has_scale(operand):
                assert scale == _Fragment(
                    Component(operand, SCALE), accumulator, payload.mini, 0
                )
            self.reads.add((payload.component, payload.mini, accumulator))
            if tc.has_scale(operand):
                self.reads.add(
                    (
                        scale.component,
                        scale.mini - scale.mini % tc.scale_q(operand),
                        accumulator - accumulator % tc.scale_r(operand),
                    )
                )
        token = a[0].mini, b[0].mini, accumulator
        assert token not in self.mfmas, "K tile accumulated twice"
        self.mfmas.add(token)
        return accumulator + 1


def _execute(tc, num_k, monkeypatch, epilogue_groups=2):
    machine = _Machine(tc, num_k)
    machine.runtime_ranges = []
    schedule = Schedule(tc, tc, num_k * tc.BLOCK_K, epilogue_groups)
    per_tile = tc.WAIT_COMMIT_SCHEME in (
        WaitCommitScheme.PER_STAGE_WARP_PIPELINE,
        WaitCommitScheme.PER_STAGE_WHOLE,
    )
    pc = SimpleNamespace(
        tuning_cfg=tc,
        layout=tc,
        func_cfg=tc,
        # Plain field values: the emulated steps key their FIFO on raw K tiles.
        schedule=_HostView(schedule),
        lds_ptrs=machine,
        a_hbm_offs=tuple(range(tc.nm)),
        b_hbm_offs=tuple(range(tc.nn)),
        a_scale_hbm_offs=tuple(range(tc.nm)),
        b_scale_hbm_offs=tuple(range(tc.nn)),
        a_step=1,
        b_step=1,
        s_step=1,
        a_scale_stride_k=1,
        b_scale_stride_k=1,
    )
    step_fn, buffer_load_fn = pipeline._step.fn, pipeline._buffer_load_pane.fn
    ds_read_pane_fn = pipeline._ds_read_pane.fn

    # Positional layouts: _step(pc, ptrs, buffers, regs, step, STEP),
    # _buffer_load_pane(pc, ptrs, buffers, ds_read_tile, STEP, mi, ni),
    # _ds_read_pane(pc, ds_read_tile, STEP, mi, ni, MFMA).
    def step(*args, **kwargs):
        assert machine.wait is None, "a wait guarded no read"
        machine.current_step = args[4]
        machine.current_in_loop = schedule.in_loop(args[5])
        machine.current_drain = schedule.is_drain(args[5])
        machine.current_post_join = maybe_unwrap(args[5].kind) >= StepKind.LOOP
        machine.steps.append((args[4], machine.current_in_loop))
        return step_fn(*args, **kwargs)

    def buffer_load(*args, **kwargs):
        machine.current_step = args[3] - 1
        machine.current_in_loop = schedule.in_loop(args[4])
        machine.current_drain = schedule.is_drain(args[4])
        return buffer_load_fn(*args, **kwargs)

    def ds_read_pane(*args, **kwargs):
        if not args[5]:  # the pane's first read, right after its wait
            pane = Pane(args[3], args[4]).linear_index(tc.nm)
            if not per_tile:
                machine.check_wait(pane)
            elif pane == 0:
                machine.check_wait(None)
        return ds_read_pane_fn(*args, **kwargs)

    def check_assumption(value):
        assert value

    def sched_barrier(mask):
        machine.events.append(
            (
                machine.current_step,
                machine.current_in_loop,
                machine.current_drain,
                "sched_barrier",
                None,
                mask,
                None,
            )
        )

    def runtime_range(*args):
        machine.runtime_ranges.append(args)
        return range(*args)

    def init_buffers(pc):
        return tuple(
            (
                (None,)
                * (
                    tc.depths[component]
                    * (tc.nm if component.operand_index.value == A else tc.nn)
                    * (
                        tc.scale_r(component.operand_index.value)
                        if component.is_scale.value
                        else 1
                    )
                )
                if component in tc.active_components()
                and not tc.component_via_lds(component)
                else ()
            )
            for component in (A_PAYLOAD, B_PAYLOAD, A_SCALE, B_SCALE)
        )

    with monkeypatch.context() as patch:
        for name in (
            "_index",
            "_replace_fragments",
            "_rotate",
            "_rotate_buffers",
            "_load_comp",
            "_advance",
            "_ds_read_payload",
            "_ds_read_scale",
            "_ds_read_comp",
            "_ds_read_pane",
            "_step_live",
            "_take_operand_pairs",
            "_final_operand",
        ):
            patch.setattr(pipeline, name, getattr(pipeline, name).fn)
        patch.setattr(kernel, "_PipelineRegFragments", _fragments)
        patch.setattr(pipeline, "_PipelineRegFragments", _fragments)
        patch.setattr(pipeline, "_PipelinePointers", _pointers)
        patch.setattr(pipeline, "_step", step)
        patch.setattr(pipeline, "_buffer_load_pane", buffer_load)
        patch.setattr(pipeline, "_ds_read_pane", ds_read_pane)
        patch.setattr(pipeline, "_init_buffers", init_buffers)
        patch.setattr(pipeline, "_maybe_block_dot", machine.dot)
        patch.setattr(
            pipeline, "pick_stage", lambda enabled: lambda name: nullcontext()
        )
        patch.setattr(pipeline.gl, "static_range", range)
        patch.setattr(pipeline.tl, "range", runtime_range)
        patch.setattr(pipeline.gl, "static_assert", lambda value, message: None)
        patch.setattr(pipeline.gl, "assume", check_assumption)
        patch.setattr(pipeline.gl, "zeros", lambda *args, **kwargs: 0)
        patch.setattr(pipeline.gl, "barrier", lambda: None)
        patch.setattr(pipeline.gl.amd.cdna4, "sched_barrier", sched_barrier, raising=False)
        patch.setattr(pipeline, "amd_sched_barrier", lambda: sched_barrier(0))
        pointers, buffers, regs = pipeline._run_buffered_pipeline.fn(
            pc, _pointers(0, 0, 0, 0), num_k
        )
        main = num_k - maybe_unwrap(schedule.depth)
        assert regs.acc == (main,) * (tc.nm * tc.nn)
        for _ in range(epilogue_groups):
            machine.commit_epilogue_group()
        regs = pipeline._drain_buffered_pipeline.fn(pc, pointers, buffers, regs, num_k)
        assert regs.acc == (num_k - 1,) * (tc.nm * tc.nn)
        assert machine.wait is None, "a wait guarded no read"
        assert pipeline._last_mfma.fn(pc, regs) == (num_k,) * (tc.nm * tc.nn)

    expected = {
        (component, mini, tile)
        for component in tc.active_components()
        for mini in range(
            0,
            tc.nm if component.operand_index.value == A else tc.nn,
            (
                tc.scale_q(component.operand_index.value)
                if component.is_scale.value
                else 1
            ),
        )
        for tile in range(
            0,
            num_k,
            tc.scale_r(component.operand_index.value) if component.is_scale.value else 1,
        )
    }
    assert machine.loads == expected
    assert machine.reads == expected
    assert machine.mfmas == {
        (mi, ni, tile)
        for mi in range(tc.nm)
        for ni in range(tc.nn)
        for tile in range(num_k)
    }
    assert [step for step, in_loop in machine.steps] == list(range(-1, num_k - 1))
    assert any(in_loop for step, in_loop in machine.steps)
    assert not machine.pending
    return machine


@pytest.mark.parametrize(
    "unroll_epilogue,has_runtime_tail", [(True, False), (False, True)]
)
def test_unroll_epilogue_selects_remainder_loop(
    unroll_epilogue, has_runtime_tail, monkeypatch
):
    tc = _Config(
        WaitCommitScheme.PER_STAGE_WHOLE,
        (3, 1, 3, 1),
        0,
        scales=False,
        unroll_epilogue=unroll_epilogue,
    )
    num_k = tc.minimum_num_k() + 1
    machine = _execute(tc, num_k, monkeypatch)
    assert any(len(args) == 2 for args in machine.runtime_ranges) is has_runtime_tail


@pytest.mark.parametrize(
    "scheme", list(WaitCommitScheme), ids=lambda scheme: scheme.name
)
@pytest.mark.parametrize(
    "depths,register_mask,options",
    [
        ((2, 2, 2, 2), 0, {}),
        ((2, 1, 2, 1), 0, {"scales": False, "unroll": 2}),
        ((3, 3, 3, 3), 0, {}),
        ((3, 1, 3, 1), 0, {"scales": False}),
        ((3, 1, 3, 1), 0, {"scales": False, "unroll": 2}),
        ((3, 3, 3, 3), 1, {}),
        ((3, 3, 3, 3), 8, {}),
        ((3, 3, 3, 3), 2, {"read_mask": 5}),
        ((3, 3, 3, 3), 4, {"read_mask": 10}),
        ((3, 3, 3, 3), 15, {"read_mask": 15}),
        ((5, 5, 2, 2), 0, {"read_mask": 10}),
        ((5, 5, 2, 2), 1, {"packed": True}),
        ((5, 2, 2, 3), 15, {"middle": True, "soff": True}),
        ((2, 4, 3, 2), 6, {"shape": (4, 2), "read_mask": 5}),
        ((3, 2, 4, 3), 0, {"shape": (2, 4), "read_mask": 10}),
        ((2, 1, 3, 1), 1, {"scales": False}),
        ((3, 2, 2, 3), 6, {"packed": True, "middle": True, "soff": True}),
        ((3, 3, 3, 3), 6, {"packed": True, "soff": True}),
        ((2, 4, 3, 2), 15, {"packed": True}),
        (
            (3, 2, 3, 2),
            0,
            {"packed": True, "scale_steps": (4, 4), "slots_per_scale_slot": (2, 2)},
        ),
        (
            (2, 2, 2, 2),
            6,
            {
                "packed": True,
                "scale_steps": (8, 8),
                "slots_per_scale_slot": (2, 2),
                "soff": True,
            },
        ),
        (
            (3, 2, 2, 3),
            4,
            {
                "packed": True,
                "scale_steps": (1, 4),
                "slots_per_scale_slot": (1, 2),
                "middle": True,
            },
        ),
        (
            (2, 3, 3, 2),
            2,
            {
                "packed": True,
                "scale_steps": (4, 1),
                "slots_per_scale_slot": (2, 1),
                "shape": (4, 2),
            },
        ),
    ],
)
def test_emitted_unified_pipeline_all_reachable_remainders(
    scheme,
    depths,
    register_mask,
    options,
    monkeypatch,
):
    tc = _Config(scheme, depths, register_mask, **options)
    _, _, unroll = tc.sizing()
    quantum = math.lcm(*tc.scale_steps)
    first = math.ceil(tc.minimum_num_k() / quantum) * quantum
    period = math.lcm(quantum, unroll)
    for num_k in range(first, first + period, quantum):
        _execute(tc, num_k, monkeypatch)
    # Re-enter the same static register-ring mapping from another runtime loop body.
    _execute(tc, first + 2 * unroll, monkeypatch)


@pytest.mark.parametrize(
    "scheme", list(WaitCommitScheme), ids=lambda scheme: scheme.name
)
@pytest.mark.parametrize(
    "depths,register_mask,options",
    [
        ((2, 1, 2, 1), 0, {"scales": False, "unroll": 2}),
        ((3, 3, 3, 3), 0, {}),
        ((3, 3, 3, 3), 1, {}),
        ((3, 3, 3, 3), 15, {"read_mask": 15}),
        ((5, 2, 2, 3), 15, {"middle": True, "soff": True}),
        ((3, 3, 3, 3), 6, {"packed": True, "soff": True}),
    ],
)
def test_static_k_tail_runs_each_reachable_remainder(
    scheme, depths, register_mask, options, monkeypatch
):
    """Without remainder guards, each static K still runs every K tile in order."""
    tc = _Config(scheme, depths, register_mask, static_k_tail=True, **options)
    _, _, unroll = tc.sizing()
    quantum = math.lcm(*tc.scale_steps)
    first = math.ceil(tc.minimum_num_k() / quantum) * quantum
    for num_k in range(first, first + math.lcm(quantum, unroll), quantum):
        _execute(tc, num_k, monkeypatch)


@pytest.mark.parametrize(
    "scheme", list(WaitCommitScheme), ids=lambda scheme: scheme.name
)
@pytest.mark.parametrize(
    "depths,register_mask,options",
    [
        ((5, 5, 2, 2), 1, {"packed": True}),
        ((2, 4, 6, 3), 0, {"packed": True}),
        ((2, 4, 6, 3), 1, {"packed": True, "middle": True}),
        ((3, 3, 3, 3), 9, {"scale_steps": (2, 4), "shape": (1, 1)}),
    ],
)
def test_emitted_loop_waits_leave_steady_windows(
    scheme, depths, register_mask, options, monkeypatch
):
    """Each loop wait leaves the same loads in flight in every iteration.

    Read off the emitted program: a wait's window is every load `_Machine` saw issued
    after the last LDS copy of the newest group it needs, which is what LLVM's
    asyncmark wait counts into the vmcnt. A first iteration with a smaller window
    would give the loop's one vmcnt that smaller value in every iteration, so the
    peel must keep such a step out of the loop. The configs are ones whose peel the
    windows lengthen.
    """
    tc = _Config(scheme, depths, register_mask, **options)
    _, peeled, unroll = tc.sizing()
    machine = _execute(tc, tc.minimum_num_k() + 2 * unroll, monkeypatch)
    loop = {}
    for step, pane, in_loop, wait in machine.windows:
        if in_loop:
            loop.setdefault(((step - peeled) % unroll, pane), []).append(wait)
    assert loop
    for key, waits in loop.items():
        assert len(waits) == 3 and len(set(waits)) == 1, (key, waits)


def _sched_barrier_stream(machine):
    return [
        (event_step, in_loop, drain, value)
        for event_step, in_loop, drain, op, component, value, mini in machine.events
        if op == "sched_barrier"
    ]


def _assert_direct_b_stage_barriers(machine):
    in_loop_steps = [step for step, in_loop in machine.steps if in_loop]
    assert _sched_barrier_stream(machine) == [
        (-1, False, False, 0),  # Existing seed barrier for DOT=False.
        *((step, True, False, 0) for step in in_loop_steps),
    ]
    return in_loop_steps


@pytest.mark.parametrize(
    "component,register_mask",
    [
        (A_PAYLOAD, 8),
        (A_SCALE, 2),
        (B_PAYLOAD, 1),
        (B_SCALE, 4),
    ],
    ids=["a-payload", "a-scale", "b-payload", "b-scale"],
)
def test_depth_two_direct_component_mfma_reads_its_ring(
    component, register_mask, monkeypatch
):
    """At depth two a register component has F == 1 and no DS read.

    Its copy of tile ``t`` lands at step ``t - 1``, and the MFMA of step ``t`` reads
    it from the ring itself; the machine's MFMA check rejects a stale fragment.
    """
    depths = [3, 3, 3, 3]
    depths[component.index()] = 2
    tc = _Config(
        WaitCommitScheme.PER_STAGE_WHOLE,
        tuple(depths),
        register_mask,
        unroll=2,
    )
    assert Schedule(tc, tc, tc.BLOCK_K).load_to_mfma_distance(component) == 1
    num_k = tc.minimum_num_k() + 1
    machine = _execute(tc, num_k, monkeypatch)

    loads = [
        (event_step, tile)
        for event_step, _, _, op, loaded, tile, _ in machine.events
        if op == "load" and loaded == component
    ]
    assert loads
    assert all(event_step + 1 == tile for event_step, tile in loads)


def test_middle_direct_b_scale_ignores_ds_read_placement(monkeypatch):
    """DS_READ_B_SCALE_IN_MFMA changes nothing for a B scale in registers.

    With SCALE_FILL_MID the B scale is copied at panes 1 and 2, not with the B payload
    at panes 0 and 3. At depth two (F == 1) the next step's MFMA reads each copy
    straight from the ring, so the configured DS-read region does not enter.
    """
    streams = []
    for read_mask in (0, 8):
        tc = _Config(
            WaitCommitScheme.PER_STAGE_WHOLE,
            (3, 3, 3, 2),
            4,
            middle=True,
            read_mask=read_mask,
        )
        streams.append(_execute(tc, tc.minimum_num_k() + 1, monkeypatch).events)
    assert streams[0] == streams[1]


@pytest.mark.parametrize("component,register_mask", [(A_SCALE, 2), (B_SCALE, 4)])
@pytest.mark.parametrize("r", [2, 4])
def test_direct_scale_producer_phase_and_soffset_stream_match(
    component, register_mask, r, monkeypatch
):
    machines = []
    for soff in (False, True):
        tc = _Config(
            WaitCommitScheme.PER_STAGE_WHOLE,
            (2, 2, 2, 2),
            register_mask,
            packed=True,
            scale_steps=(r, r),
            unroll=2,
            soff=soff,
        )
        minimum = tc.minimum_num_k()
        num_k = math.ceil(minimum / r) * r
        machines.append(_execute(tc, num_k, monkeypatch))

    load_streams = []
    for machine in machines:
        loads = [
            (event_step, in_loop, drain, tile, mini)
            for event_step, in_loop, drain, op, loaded, tile, mini in machine.events
            if op == "load" and loaded == component
        ]
        assert loads
        assert {event_step % r for event_step, *_ in loads} == {0}
        load_streams.append(loads)
    assert load_streams[0] == load_streams[1]


@pytest.mark.parametrize("soff", [False, True], ids=["pointer-step", "soffset-unroll"])
def test_direct_b3_fills_k_plus_2_while_mfma_consumes_k(soff, monkeypatch):
    tc = _Config(
        WaitCommitScheme.PER_STAGE_WHOLE,
        (3, 3, 3, 3),
        1,  # Direct-register B payload.
        scales=False,
        soff=soff,
    )
    # Exercise one non-loop remainder stage as well as the steady loop and drain.
    num_k = tc.minimum_num_k() + 1
    machine = _execute(tc, num_k, monkeypatch)

    in_loop_steps = _assert_direct_b_stage_barriers(machine)
    assert len(in_loop_steps) == tc.sizing()[2] == 3
    for step in in_loop_steps:
        assert [
            op
            for event_step, in_loop, drain, op, component, tile, mini in machine.events
            if in_loop and not drain and event_step == step
        ][-1] == "sched_barrier"
        mfma_tiles = [
            tile
            for event_step, in_loop, drain, op, component, tile, mini in machine.events
            if in_loop and not drain and event_step == step and op == "mfma"
        ]
        assert mfma_tiles == [step] * (tc.nm * tc.nn)

        loads = [
            (component, tile, mini)
            for event_step, in_loop, drain, op, component, tile, mini in machine.events
            if in_loop and not drain and event_step == step and op == "load"
        ]
        assert {
            (tile, mini) for component, tile, mini in loads if component == A_PAYLOAD
        } == {(step + 3, mi) for mi in range(tc.nm)}
        assert {
            (tile, mini) for component, tile, mini in loads if component == B_PAYLOAD
        } == {(step + 2, ni) for ni in range(tc.nn)}

    drain_b_loads = {
        (event_step, tile, mini)
        for event_step, in_loop, drain, op, component, tile, mini in machine.events
        if drain and op == "load" and component == B_PAYLOAD
    }
    assert drain_b_loads == {(num_k - 3, num_k - 1, ni) for ni in range(tc.nn)}


@pytest.mark.parametrize("soff", [False, True], ids=["pointer-step", "soffset-unroll"])
def test_direct_b2_fills_k_plus_1_while_mfma_consumes_k(soff, monkeypatch):
    tc = _Config(
        WaitCommitScheme.PER_STAGE_WHOLE,
        (3, 3, 2, 3),
        1,
        scales=False,
        soff=soff,
    )
    # Exercise one non-loop remainder stage as well as the steady loop and drain.
    num_k = tc.minimum_num_k() + 1
    machine = _execute(tc, num_k, monkeypatch)

    assert {
        (event_step, tile, mini)
        for event_step, in_loop, drain, op, component, tile, mini in machine.events
        if event_step < -1 and op == "load" and component == B_PAYLOAD
    } == set()
    assert {
        (tile, mini)
        for event_step, in_loop, drain, op, component, tile, mini in machine.events
        if event_step == -1 and op == "load" and component == B_PAYLOAD
    } == {(0, ni) for ni in range(tc.nn)}

    in_loop_steps = _assert_direct_b_stage_barriers(machine)
    assert len(in_loop_steps) == tc.sizing()[2] == 6
    for step in in_loop_steps:
        assert [
            op
            for event_step, in_loop, drain, op, component, tile, mini in machine.events
            if in_loop and not drain and event_step == step
        ][-1] == "sched_barrier"
        mfma_tiles = [
            tile
            for event_step, in_loop, drain, op, component, tile, mini in machine.events
            if in_loop and not drain and event_step == step and op == "mfma"
        ]
        assert mfma_tiles == [step] * (tc.nm * tc.nn)
        assert {
            (tile, mini)
            for event_step, in_loop, drain, op, component, tile, mini in machine.events
            if in_loop
            and not drain
            and event_step == step
            and op == "load"
            and component == B_PAYLOAD
        } == {(step + 1, ni) for ni in range(tc.nn)}

    drain_b_loads = {
        (event_step, tile, mini)
        for event_step, in_loop, drain, op, component, tile, mini in machine.events
        if drain and op == "load" and component == B_PAYLOAD
    }
    assert drain_b_loads == {
        (step, step + 1, ni)
        for step in range(num_k - 3, num_k - 1)
        for ni in range(tc.nn)
    }


def test_lds_b_has_only_the_existing_seed_sched_barrier(monkeypatch):
    tc = _Config(
        WaitCommitScheme.PER_STAGE_WHOLE,
        (3, 3, 3, 3),
        0,
        scales=False,
    )
    num_k = tc.minimum_num_k() + 1
    machine = _execute(tc, num_k, monkeypatch)

    assert any(in_loop for step, in_loop in machine.steps)
    assert _sched_barrier_stream(machine) == [(-1, False, False, 0)]


def test_compiler_pipeline_owns_register_stage_ordering(monkeypatch):
    tc = _Config(
        WaitCommitScheme.PER_STAGE_WHOLE,
        (3, 3, 3, 3),
        4,
        compiler_pipeline=True,
    )
    num_k = tc.minimum_num_k() + 1
    machine = _execute(tc, num_k, monkeypatch)

    assert any(in_loop for _, in_loop in machine.steps)
    assert _sched_barrier_stream(machine) == [(-1, False, False, 0)]


def _straight_line_waits(schedule, layout, last):
    """The waits of K steps ``-1..last`` as if every one were emitted in a line.

    An independent FIFO over the schedule's public copy and commit plan and DS reads:
    the prologue steps as emitted, then one step per K tile with the loop body's
    pattern for that K phase -- which is what every step after the prologue issues. A wait is ``(immediate, window)``, or ``None`` when it needs no copy. Its
    window is what LLVM's asyncmark wait counts into the vmcnt: every copy, LDS or
    register, issued after the last LDS copy of the newest group it needs, as a
    sorted ``(component index, slot)`` multiset. Returns ``{step: tile wait}`` for a
    per-tile scheme, else ``{step: per-pane waits}``.
    """
    panes = maybe_unwrap(layout.num_m_slots) * maybe_unwrap(layout.num_n_slots)
    per_tile = maybe_unwrap(schedule.commit_per_tile)
    depth, peeled, unroll = (
        maybe_unwrap(schedule.depth),
        maybe_unwrap(schedule.peeled),
        maybe_unwrap(schedule.unroll),
    )
    committed, issued, position, waits = [], [], {}, {}

    def required(step, pane):
        # Step `step` DS-reads K tile `step + 1`, copied F steps before its MFMAs.
        return {
            (
                step + 1 - schedule.load_to_mfma_distance(c),
                c,
                schedule.ds_read_slot(pane, c),
            )
            for c in COMPONENTS
            if schedule.ds_read_slot(pane, c) is not None
            and layout.component_via_lds(c)
            and schedule.ds_reads_at_phase(c, step)
        }

    def wait(need):
        if not need:
            return None
        youngest = max(i for i, group in enumerate(committed) if need & set(group))
        last_copy = max(position[copy] for copy in committed[youngest])
        window = sorted((c.index(), slot) for _, c, slot in issued[last_copy + 1 :])
        return len(committed) - youngest - 1, tuple(window)

    for step in range(-depth, last + 1):
        if step < 0:
            index = schedule.prologue_step(step)
        else:
            index = schedule.loop_step((step - peeled) % unroll)
        if step >= -1 and per_tile:
            waits[step] = wait(
                set().union(*(required(step, pane) for pane in range(panes)))
            )
        vector = []
        for pane in range(panes):
            if step >= -1 and not per_tile:
                vector.append(wait(required(step, pane)))
            # A pane copies in COMPONENTS order, the order `_buffer_load_pane` issues.
            for c, slot in zip(COMPONENTS, schedule.issued(index, pane)):
                if slot is not None:
                    position[(step, c, slot)] = len(issued)
                    issued.append((step, c, slot))
            for group in schedule.commits(index, pane):
                committed.append(
                    tuple((step, cs.component, cs.index.value) for cs in group)
                )
        if step >= -1 and not per_tile:
            waits[step] = tuple(vector)
    return waits


def _assert_minimal_peel(schedule, layout):
    """The peel covers exactly the startup steps whose wait differs from the loop's.

    A wait differs when its immediate or its window does: a loop wait whose first
    iteration leaves fewer loads in flight than later ones gets that smaller vmcnt in
    every iteration, because LLVM takes the smallest over the paths into the loop.
    Compared *at the same K phase*, against a steady step far out. Also checks that
    every loop wait's first-iteration window is the steady one, that the emitted waits
    are the straight-line ones, and that the peel stays under the closed-form bound
    (PIPELINE.md, Peeling).
    """
    depth, peeled, unroll = (
        maybe_unwrap(schedule.depth),
        maybe_unwrap(schedule.peeled),
        maybe_unwrap(schedule.unroll),
    )
    panes = maybe_unwrap(layout.num_m_slots) * maybe_unwrap(layout.num_n_slots)
    per_tile = maybe_unwrap(schedule.commit_per_tile)
    settled = unroll * -(-(4 * depth) // unroll)
    waits = _straight_line_waits(schedule, layout, settled + 2 * depth + unroll)

    def steady(step):
        return waits[step + settled]

    def emitted(index):
        if per_tile:
            return schedule.wait(index)
        return tuple(schedule.wait(index, pane) for pane in range(panes))

    def immediates(step):
        if per_tile:
            return None if waits[step] is None else waits[step][0]
        return tuple(None if wait is None else wait[0] for wait in waits[step])

    def clamp(val):
        if per_tile:
            return None if val is None else min(15, val)
        return tuple(None if w is None else min(15, w) for w in val)

    differs = [x for x in range(depth * 2) if waits[x] != steady(x)]
    assert peeled == max(1, (max(differs) + 1) if differs else 0)
    for u in range(unroll):
        assert waits[peeled + u] == steady(peeled + u)
    assert emitted(schedule.prologue_step(-1)) == immediates(-1)
    for x in range(peeled):
        assert emitted(schedule.peeled_step(x)) == immediates(x)
    for u in range(unroll):
        assert emitted(schedule.loop_step(u)) == clamp(immediates(peeled + u + settled))

    # The bound: a wait of step x reaches back to the newest copy it needs, and every
    # component copies from step -min(F) on, so step x is steady once
    # x + 1 - reach >= -min(F).
    def reach(x):
        needs = [
            {
                x + 1 - schedule.load_to_mfma_distance(c)
                for c in COMPONENTS
                if schedule.ds_read_slot(pane, c) is not None
                and layout.component_via_lds(c)
                and schedule.ds_reads_at_phase(c, x)
            }
            for pane in range(panes)
        ]
        if per_tile:
            needs = [set().union(*needs)]
        return max((x + 1 - max(need) for need in needs if need), default=0)

    first_steady = -min(
        schedule.load_to_mfma_distance(c)
        for c in COMPONENTS
        if schedule.component_present(c)
    )
    failing = [x for x in range(depth) if x + 1 - reach(x) < first_steady]
    assert peeled <= max([1] + [x + 1 for x in failing])


@pytest.mark.parametrize(
    "scheme", list(WaitCommitScheme), ids=lambda scheme: scheme.name
)
@pytest.mark.parametrize("register_mask", range(16))
@pytest.mark.parametrize(
    "extra",
    [{}, {"packed": True}, {"packed": True, "scale_steps": (2, 4)},
     {"scale_steps": (4, 1)}],
    ids=["R1", "R2", "R2R4", "R4R1"],
)
@pytest.mark.parametrize(
    "shape,middle",
    [((2, 2), True), ((2, 2), False), ((1, 2), False)],
    ids=["2x2-middle", "2x2", "1x2"],
)
def test_peeled_wait_prefix_is_minimal(scheme, register_mask, extra, shape, middle):
    """The peel covers exactly the startup steps whose wait differs from the loop's.

    Compared *at the same K phase*: with a scale K-step ratio above one the phases
    interleave, and pinning the steady reference to one phase is a different, much
    weaker criterion that reports a peel far larger than the schedule needs. The
    emitted wait plan must also be the straight-line one: peeled steps keep their own
    immediates and the loop body carries the steady ones.
    """
    tc = _Config(
        scheme, (2, 4, 6, 3), register_mask, shape=shape, middle=middle, **extra
    )
    unroll = tc.sizing()[2]
    schedule = Schedule(tc, tc, (tc.minimum_num_k() + 2 * unroll) * tc.BLOCK_K)
    _assert_minimal_peel(schedule, tc)


def _emitted_steps(schedule):
    """Every emitted step index, through the schedule's step-kind accessors."""
    depth, peeled, unroll = (
        maybe_unwrap(schedule.depth),
        maybe_unwrap(schedule.peeled),
        maybe_unwrap(schedule.unroll),
    )
    steps = [schedule.prologue_step(x) for x in range(-depth, 0)]
    steps += [schedule.peeled_step(x) for x in range(peeled)]
    steps += [schedule.loop_step(u) for u in range(unroll)]
    remainders = unroll - 1 if maybe_unwrap(schedule.static_remainder) else 1
    steps += [schedule.remainder_step(u) for u in range(remainders)]
    phases = (
        maybe_unwrap(schedule.buffer_period)
        if maybe_unwrap(schedule.static_drain)
        else 1
    )
    steps += [
        schedule.drain_step(p, j) for p in range(phases) for j in range(depth - 1)
    ]
    return steps


@pytest.mark.parametrize(
    "scheme", list(WaitCommitScheme), ids=lambda scheme: scheme.name
)
@pytest.mark.parametrize("register_mask", range(16))
@pytest.mark.parametrize(
    "extra", [{}, {"packed": True}, {"scale_steps": (4, 1)}], ids=["R1", "R2", "R4R1"]
)
def test_no_step_commits_an_empty_group(scheme, register_mask, extra):
    """A pane or step that copies nothing through LDS commits no group.

    An empty group would count toward a wait's immediate without holding a copy. The
    emitted program agrees: `_Machine` rejects an empty commit from the emitter.
    """
    tc = _Config(scheme, (2, 4, 6, 3), register_mask, middle=True, **extra)
    unroll = tc.sizing()[2]
    schedule = Schedule(tc, tc, (tc.minimum_num_k() + 2 * unroll) * tc.BLOCK_K)
    for step in _emitted_steps(schedule):
        for pane in range(tc.nm * tc.nn):
            groups = schedule.commits(step, pane)
            assert all(groups), (step, pane, groups)
            assert schedule.closes_group(step, pane) == bool(groups)


@pytest.mark.parametrize("nn", [1, 2, 3, 4])
@pytest.mark.parametrize("nm", [1, 2, 3, 4])
@pytest.mark.parametrize("middle", [False, True])
def test_every_payload_tile_is_filled_exactly_once(nm, nn, middle):
    """Copy ownership must be a total, injective map from slots to panes.

    A step needs `NM + NN` payload copies and has `NM * NN` panes. While a pane
    could copy only one slot, that held only for `NM, NN >= 2`; below it a copy
    was assigned a pane index that does not exist and was silently never issued, so
    the kernel read whichever stale value the ring still held.
    """
    tc = _Config(WaitCommitScheme.PER_OP, (3, 3, 3, 3), 0, shape=(nm, nn),
                 middle=middle)
    schedule = Schedule(tc, tc, tc.BLOCK_K)
    for component in COMPONENTS:
        operand = component.operand_index.value
        num_slots = nm if operand == A else nn
        loaded_slots = [
            slot
            for pane in range(nm * nn)
            for slot in (
                schedule.buffer_load_slots(pane)[component.index()],
            )
            if slot is not None
        ]
        q = tc.scale_q(operand) if component.is_scale.value else 1
        expected = [t for t in range(num_slots) if t % q == 0]
        assert sorted(loaded_slots) == expected, (
            component,
            loaded_slots,
            expected,
        )


@pytest.mark.parametrize("shape", [(2, 2), (2, 3), (3, 2), (2, 4), (4, 2)])
def test_scale_fill_mid_moves_only_the_scale_buffer_load_panes(shape):
    """`SCALE_FILL_MID` is a copy-ownership knob and nothing else.

    It must not disturb payload ownership, the DS-read panes, or the configured
    DS-read region. It is also inert outside the guarded 2x2 split, which is easy to
    forget when reading a config that sets it on a rectangular tile.
    """
    off = _Config(WaitCommitScheme.PER_OP, (3, 3, 3, 3), 0, shape=shape, middle=False)
    on = _Config(WaitCommitScheme.PER_OP, (3, 3, 3, 3), 0, shape=shape, middle=True)
    off_schedule = Schedule(off, off, off.BLOCK_K)
    on_schedule = Schedule(on, on, on.BLOCK_K)
    nm, nn = shape
    for component in (A_PAYLOAD, B_PAYLOAD):
        slots = range(nm if component.operand_index.value == A else nn)
        assert [
            off_schedule.buffer_load_pane(CompSlot(component, t)) for t in slots
        ] == [
            on_schedule.buffer_load_pane(CompSlot(component, t)) for t in slots
        ], component
    for component in COMPONENTS:
        operand, is_scale = component.operand_index.value, component.is_scale.value
        slots = range(nm if operand == A else nn)
        assert [off_schedule.ds_read_pane(CompSlot(component, t)) for t in slots] == [
            on_schedule.ds_read_pane(CompSlot(component, t)) for t in slots
        ], component
        assert off.ds_read_in_mfma(operand, is_scale) == on.ds_read_in_mfma(
            operand, is_scale
        )

    scale_off = [off_schedule.buffer_load_pane(CompSlot(A_SCALE, t)) for t in range(nm)]
    scale_on = [on_schedule.buffer_load_pane(CompSlot(A_SCALE, t)) for t in range(nm)]
    b_off = [off_schedule.buffer_load_pane(CompSlot(B_SCALE, t)) for t in range(nn)]
    b_on = [on_schedule.buffer_load_pane(CompSlot(B_SCALE, t)) for t in range(nn)]
    if shape == (2, 2):
        # The guarded case: A scale already owns the middle panes, so only B moves.
        assert scale_off == scale_on == [1, 2]
        assert b_off == [0, 3] and b_on == [1, 2]
    else:
        # Outside 2x2 the flag is inert -- a config that sets it here tests nothing.
        assert scale_off == scale_on and b_off == b_on


def test_epilogue_groups_stop_adding_slack_after_a_drain_producer():
    tc = _Config(WaitCommitScheme.PER_OP, (5, 5, 2, 2), 0, scales=False)
    K = (tc.minimum_num_k() + 3) * tc.BLOCK_K
    two, none = Schedule(tc, tc, K, 2), Schedule(tc, tc, K, 0)
    first, second = two.drain_step(0, 0), two.drain_step(0, 1)
    # B's first N slot is DS-read in pane zero. Its depth-two producer moves past
    # the epilogue commit at drain iteration one; globally adding slack is unsafe.
    assert two.wait(first, 0) == none.wait(first, 0) + 2
    assert two.wait(second, 0) == none.wait(second, 0)


@pytest.mark.parametrize("scale_depths", [(0, 0), (-1, 0), (-7, -3), (1, 1)])
def test_absent_scale_ring_indices_ignore_invalid_unused_depths(scale_depths):
    from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import KernelLayout
    from aiter.ops.triton._gluon_kernels.gfx950.moe._types import DtypeQuant
    from aiter.ops.triton.moe import moe_op_gemm_gluon as host
    from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf
    from op_tests.triton_tests.moe.test_moe_gemm_gluon_registers import (
        _register_config,
    )

    config = _register_config("bf16")
    config.update(
        NUM_LDS_BUFFER=0,
        A_NUM_BUFFER=2,
        B_NUM_BUFFER=2,
        A_SCALE_NUM_BUFFER=scale_depths[0],
        B_SCALE_NUM_BUFFER=scale_depths[1],
    )
    tc = host._launch_spec(
        128,
        512,
        960,
        DtypeQuant.BF16,
        DtypeQuant.BF16,
        False,
        False,
        False,
        True,
        False,
        None,
        None,
        tuple((key, conf._hashable(value)) for key, value in config.items()),
    )[5]
    assert validate(tc, 512, 960)
    schedule = Schedule(tc, KernelLayout(tc), 960)
    assert maybe_unwrap(schedule.depth) == 2
    assert maybe_unwrap(schedule.reg_buffer_period) == 1
    for component in (A_SCALE, B_SCALE):
        for step in (schedule.prologue_step(-1), schedule.loop_step(1)):
            for buffer_load in (False, True):
                index = pipeline._index.fn(schedule, 7, step, component, buffer_load)
                assert index == 0


@pytest.mark.parametrize("unroll_epilogue", [True, False], ids=["static-rem", "dynamic-rem"])
@pytest.mark.parametrize("depths", [(3, 3, 3, 3), (4, 4, 4, 4)], ids=["static-drain", "dynamic-drain"])
def test_post_join_waits_clamp_to_15_while_straight_line_stays_exact(
    unroll_epilogue, depths, monkeypatch
):
    """Post-join (loop, remainder, drain) waits clamp to 15; prologue/peeled stay exact.

    Matches the 4x2 PER_OP schedule from test_rectangular_read_schedule (where raw
    pane waits reach 22..23 with epilogue_groups=1) across both static and dynamic
    remainder/drain emission.
    """
    from op_tests.triton_tests.moe.gluon_buffer_audit import _audit_buffer_schedule

    tc = _Config(
        WaitCommitScheme.PER_OP,
        depths,
        0,
        shape=(4, 2),
        unroll_epilogue=unroll_epilogue,
    )
    num_k = tc.minimum_num_k() + 2
    schedule = Schedule(tc, tc, num_k * tc.BLOCK_K, epilogue_groups=1)
    assert maybe_unwrap(schedule.static_remainder) is unroll_epilogue
    assert maybe_unwrap(schedule.static_drain) is (depths[0] == 3)

    raw_steady = (depths[0] - 1) * 12 - 2
    assert raw_steady > 15
    assert [schedule.wait(schedule.prologue_step(-1), p) for p in range(8)] == [
        raw_steady
    ] * 6 + [None, None]
    assert [schedule.wait(schedule.peeled_step(0), p) for p in range(8)] == [
        raw_steady
    ] * 6 + [None, None]

    for step in _emitted_steps(schedule):
        if maybe_unwrap(step.kind) >= StepKind.LOOP:
            tile = schedule.wait(step)
            assert tile is None or tile <= 15
            for pane in range(8):
                w = schedule.wait(step, pane)
                assert w is None or w <= 15

    # Loop and remainder active panes clamp from raw_steady to 15; idle panes stay None.
    assert [schedule.wait(schedule.loop_step(0), p) for p in range(8)] == [15] * 6 + [
        None,
        None,
    ]
    assert [schedule.wait(schedule.remainder_step(0), p) for p in range(8)] == [
        15
    ] * 6 + [None, None]
    # Drain step 0 starts above 15 and drops below 15 on later panes (kept exact).
    drain0 = [schedule.wait(schedule.drain_step(0, 0), p) for p in range(8)]
    assert drain0[0] == 15
    if depths[0] == 3:
        assert drain0 == [15, 15, 15, 15, 15, 13, None, None]
        assert [schedule.wait(schedule.drain_step(0, 1), p) for p in range(8)] == [
            11,
            9,
            7,
            5,
            3,
            1,
            None,
            None,
        ]
    # Both the emitter oracle and the chronological buffer audit confirm the clamped
    # waits retire all required copies across every region.
    _execute(tc, num_k, monkeypatch, epilogue_groups=1)
    _audit_buffer_schedule(tc, tc, num_k, epilogue_groups=1)


def test_post_join_tile_wait_clamps_to_15():
    """Per-stage tile waits above 15 also clamp on loop, remainder, and drain steps."""
    tc = _Config(
        WaitCommitScheme.PER_STAGE_WHOLE,
        (18, 18, 18, 18),
        0,
        scales=False,
        unroll=1,
    )
    num_k = tc.minimum_num_k() + 1
    schedule = Schedule(tc, tc, num_k * tc.BLOCK_K, epilogue_groups=1)
    # D=18 (F=18): prologue steps -18..-2 commit 17 groups (0..16), so step -1 waits
    # for group 0 before committing its own group: count - latest - 1 = 17 - 0 - 1 = 16.
    assert schedule.wait(schedule.prologue_step(-1)) == 16
    assert schedule.wait(schedule.peeled_step(0)) == 16
    assert schedule.wait(schedule.loop_step(0)) == 15
    assert schedule.wait(schedule.remainder_step(0)) == 15
    assert schedule.wait(schedule.drain_step(0, 0)) == 15
    assert schedule.wait(schedule.drain_step(0, 1)) == 15
    assert schedule.wait(schedule.drain_step(0, 2)) == 15
    assert schedule.wait(schedule.drain_step(0, 3)) == 14
