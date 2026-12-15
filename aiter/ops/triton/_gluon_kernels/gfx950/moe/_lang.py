# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton/Gluon constants and language plumbing shared by the gfx950 MoE modules."""

import inspect

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import warp_pipeline_stage

from aiter.ops.triton.utils.common_utils import strip_annotate

__all__ = [
    "HAS_BUFFER_LOAD_CONTIGUITY",
    "HAS_BUFFER_LOAD_SOFFSET",
    "HAS_BUFFER_LOAD_TO_SHARED_SOFFSET",
    "HAS_IGLP_OPT",
    "HAS_MFMA_SCALED_PACKED",
    "HAS_SCHED_GROUP_BARRIER",
    "amd_sched_barrier",
    "MX_GROUP",
    "MX_GROUP_CE",
    "WARP_SIZE",
    "check",
    "check_tile_extent",
    "constexpr_fields",
    "maybe_unwrap",
    "nop_warp_pipeline_stage",
    "optional",
    "pick_warp_pipeline_stage",
    "require_constexpr",
    "strip_annotate",
    "unwrap_attr",
]

#: MX group size along K, and the CDNA4 wave width. Plain ints: every use is host-side
#: or inside a ``constexpr_function``, where they take part in ordinary Python
#: arithmetic and f-string formatting.
MX_GROUP = 32
WARP_SIZE = 64

#: The same group size for ``@gluon.jit`` bodies, which may only read ``gl.constexpr``
#: globals -- a plain module-level int is rejected at compile time.
MX_GROUP_CE: gl.constexpr = gl.constexpr(MX_GROUP)


@gluon.constexpr_function
def maybe_unwrap(x):
    """Return ``x`` raw, whether or not it arrived as a ``gl.constexpr``.

    For a value of unknown kind only: one nested in a dict or aggregate argument, or
    one that may come from a duck-typed test fake. Read a known-wrapped value with
    ``.value`` and use a raw one as is (``agents/CODING_STYLE.md``).

    The ``constexpr_function`` wrapper does the unwrapping: it unwraps every argument,
    through lists and tuples, before the body runs, so the body only returns it. A
    plain function would not do, because Triton's dependency finder rejects one
    reachable from a jit body ("Unsupported function referenced").
    """
    return x


def unwrap_attr(x):
    """Duck-typed unwrap for the host-side launch-metadata callback, whose arguments are
    not all ``gl.constexpr`` but any of which may carry a ``.value``."""
    return x.value if hasattr(x, "value") else x


@gluon.constexpr_function
def constexpr_fields(spec):
    """Box spec fields so starred arguments preserve nested tuples and None."""
    return tuple(gl.constexpr(value) for value in spec)


@gluon.constexpr_function
def optional(buf):
    """Wrap an optional shared buffer so an absent one is a constexpr, not raw None."""
    if buf is None:
        return gl.constexpr(None)
    return buf


@gluon.constexpr_function
def check(cond, msg=""):
    """Raise ``AssertionError(msg)`` when ``cond`` is false, even under ``python -O``.

    Python's ``assert`` statement is compiled out when the interpreter runs with
    ``-O``, which would silently disable every compile-time and host-side contract
    check in this package.
    """
    if not cond:
        raise AssertionError(msg)


@gluon.constexpr_function
def check_tile_extent(extent, block_size, axis):
    check(
        extent % block_size == 0,
        f"{axis} ({extent}) must be a multiple of BLOCK_{axis} ({block_size})",
    )


@gluon.constexpr_function
def require_constexpr(cond):
    """Return ``cond``, failing the compile if it is not compile-time.

    Tests for a ``gl.tensor`` rather than a ``gl.constexpr``: the frontend unwraps
    constexpr arguments before a ``constexpr_function`` sees them, so a compile-time
    value arrives as a plain ``bool``/``int``. ``gl.static_assert`` is unusable here --
    it needs the ``@gluon.jit`` semantic context -- and :func:`check` stays active
    even under ``python -O``.
    """
    check(
        not isinstance(cond, gl.tensor),
        f"expected a compile-time value, got a runtime {type(cond).__name__}",
    )
    return cond


class nop_warp_pipeline_stage:
    """``warp_pipeline_stage``'s do-nothing twin: a ``with`` block that emits no IR.

    ``warp_pipeline_stage`` is not a region -- it emits a single *border* op on
    ``__exit__`` and nothing on entry, so the ops it wraps are emitted exactly where they
    were written. A stand-in that emits no border therefore leaves the instruction stream
    untouched, which is what lets one body serve both the pipelined and the un-pipelined
    kernel: same source, same emission order, and the only difference is whether the
    borders that group them into stages are there. Without it, "no warp pipeline" needs a
    second copy of the schedule, and the two drift.

    ``__triton_builtin__`` is what makes the class reachable from a ``@gluon.jit`` body;
    the frontend rejects any other non-constexpr global. It constructs every context
    manager with ``_semantic=`` injected, hence the ``**kwargs``, and passes ``label`` and
    ``priority`` already boxed as ``gl.constexpr`` -- all ignored here.
    """

    __triton_builtin__ = True
    __slots__ = ()

    def __init__(self, label=None, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@gluon.constexpr_function
def pick_warp_pipeline_stage(enabled):
    """The stage context manager to use: the real one, or :class:`nop_warp_pipeline_stage`.

    Written at the use site as ``with pick_warp_pipeline_stage(FLAG)("mfma", priority=0):``
    -- the frontend evaluates the picker at trace time and constructs whichever class it
    returned, so an off switch costs nothing at all in the emitted IR.
    """
    return warp_pipeline_stage if enabled else nop_warp_pipeline_stage


def _takes(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# Builtins that only a patched Triton provides. Each is True when the running Triton has
# it; when it is False the kernel takes a path that plain upstream Triton can compile,
# trading some performance: unpacked scales (one v_perm_b32 per scale word), scalar
# loads of preshuffled register scales, and no scheduling-group hints.
HAS_MFMA_SCALED_PACKED = gl.constexpr(hasattr(gl.amd.cdna4, "mfma_scaled_packed"))
HAS_BUFFER_LOAD_CONTIGUITY = gl.constexpr(
    _takes(gl.amd.cdna4.buffer_load, "contiguity")
)
HAS_BUFFER_LOAD_SOFFSET = gl.constexpr(_takes(gl.amd.cdna4.buffer_load, "soffset"))
HAS_BUFFER_LOAD_TO_SHARED_SOFFSET = gl.constexpr(
    _takes(gl.amd.cdna4.async_copy.buffer_load_to_shared, "soffset")
)
HAS_SCHED_GROUP_BARRIER = gl.constexpr(hasattr(gl.amd.cdna4, "sched_group_barrier"))
HAS_IGLP_OPT = gl.constexpr(hasattr(gl.amd.cdna4, "iglp_opt"))
_HAS_CDNA4_SCHED_BARRIER = gl.constexpr(hasattr(gl.amd.cdna4, "sched_barrier"))


@gluon.jit
def amd_sched_barrier():
    """``sched_barrier`` letting nothing cross, from whichever API the Triton has."""
    if require_constexpr(_HAS_CDNA4_SCHED_BARRIER):
        gl.amd.cdna4.sched_barrier(0)
    else:
        gl.amd.hint.sched_barrier()
