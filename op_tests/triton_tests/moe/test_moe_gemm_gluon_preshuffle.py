# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The 16x16 B payload preshuffle for A and B across every storage width."""

import numpy as np
import pytest
import torch
from triton.experimental.gluon import language as gl

from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton._gluon_kernels.gfx950.moe import _layout
from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import maybe_unwrap
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import (
    KernelLayout,
    compute_kernel_layout,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._pipeline import _payload_k_advance
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    DtypeQuant,
)
from aiter.ops.triton.moe import moe_op_gemm_gluon as host
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf
from op_tests.triton_tests.moe.test_moe_gemm_gluon_byte_unit_lds import (
    _byte_addresses,
    _worst_read,
)
from op_tests.triton_tests.moe.test_moe_gemm_gluon_registers import _register_config

# (storage dtype, quant, logical elements per stored element)
_STORAGE = {
    "bf16": (torch.bfloat16, DtypeQuant.BF16, 1),
    "mxfp8": (torch.uint8, DtypeQuant.MXFP8, 1),
    "mxfp4": (torch.uint8, DtypeQuant.MXFP4, 2),
}


def _hbm_offset(n, k, k_storage, itemsize):
    """Storage-element offset of ``(n, k)`` in the 16 x 16 B order."""
    kb, row_bytes = k * itemsize, k_storage * itemsize
    byte = (n // 16) * (row_bytes * 16) + (kb // 16) * 256 + (n % 16) * 16 + kb % 16
    return byte // itemsize


@pytest.mark.parametrize("dtype", list(_STORAGE))
def test_host_preshuffle_matches_shuffle_weight(dtype):
    storage, quant, pack = _STORAGE[dtype]
    experts, n, k = 2, 64, 512
    torch.manual_seed(0)
    w = torch.randint(0, 255, (experts, k // pack, n), dtype=torch.uint8)
    if storage == torch.bfloat16:
        w = torch.randn((experts, k, n)).bfloat16()
    preshuffled = host._preshuffled_b(w, {"BLOCK_K": 128}, n, k, quant)
    expected = shuffle_weight(w.transpose(-1, -2).contiguous(), (16, 16))
    assert torch.equal(
        preshuffled.contiguous().view(torch.uint8).flatten(),
        expected.contiguous().view(torch.uint8).flatten(),
    )


@pytest.mark.parametrize(
    "dtype, instr, block_k",
    [
        ("mxfp4", (16, 16, 128), None),
        ("mxfp8", (16, 16, 128), None),
        ("bf16", (32, 32, 16), None),
        ("bf16", (16, 16, 32), None),
        # 64 B of K, narrower than the 128 B unit of a non-preshuffled payload.
        ("bf16", (32, 32, 16), 32),
        ("bf16", (16, 16, 32), 32),
    ],
)
def test_preshuffled_b_lds_keeps_hbm_order(dtype, instr, block_k):
    storage, quant, _ = _STORAGE[dtype]
    config = dict(_register_config(dtype), B_PRESHUFFLED=True, mfma_instr_shape=instr)
    if block_k is not None:
        config["BLOCK_K"] = block_k
    layout = compute_kernel_layout(conf._probe_tuning_config(config, quant, quant))
    shape = [int(x) for x in layout.component_storage_shape_slot.value[2]]
    bases = layout.component_lds_layout.value[2].offset_bases
    k_storage, itemsize = shape[0], storage.itemsize
    # With K equal to one K step the HBM preshuffle of the slot is one linear run,
    # so the direct-to-LDS copy is linear exactly when LDS keeps the HBM order.
    for offset in range(shape[0] * shape[1]):
        k = n = 0
        for bit, (bk, bn) in enumerate(bases):
            if offset >> bit & 1:
                k ^= bk
                n ^= bn
        assert _hbm_offset(n, k, k_storage, itemsize) == offset, (offset, k, n)


@pytest.mark.parametrize(
    "dtype, block_m, slot_m, instr, block_k, warps, tiles",
    [
        ("mxfp4", 16, 16, (16, 16, 128), 512, (1, 4), (1, 1)),
        ("mxfp8", 16, 16, (16, 16, 128), 256, (1, 4), (1, 1)),
        ("bf16", 16, 16, (16, 16, 32), 128, (1, 4), (1, 1)),
        ("mxfp4", 64, 32, (16, 16, 128), 256, (1, 4), (2, 2)),
        ("mxfp8", 128, 64, (16, 16, 128), 256, (1, 4), (2, 2)),
        ("bf16", 64, 32, (32, 32, 16), 64, (1, 4), (1, 1)),
    ],
)
def test_preshuffled_a_lds_keeps_hbm_order_and_reads_conflict_free(
    dtype, block_m, slot_m, instr, block_k, warps, tiles
):
    storage, quant, pack = _STORAGE[dtype]
    config = dict(
        _register_config(dtype),
        BLOCK_M=block_m,
        SLOT_M=slot_m,
        BLOCK_K=block_k,
        VGPR_PREFETCH_K=block_k,
        mfma_instr_shape=instr,
        warps_per_cta=warps,
        tiles_per_warp=tiles,
        A_SCALE_SORTED_PRESHUFFLED=False,
        A_PAYLOAD_SORTED_PRESHUFFLED=True,
    )
    tc = conf._probe_tuning_config(config, quant, quant)
    assert maybe_unwrap(tc.preshuffled(0)) is True
    layout = compute_kernel_layout(tc)
    assert layout.component_via_lds.value[A_PAYLOAD.index()] is True
    assert _payload_k_advance(layout, 0) == (block_k // pack) * 16
    shape = [int(x) for x in layout.component_storage_shape_slot.value[0]]
    assert shape == [slot_m, block_k // pack]
    lds = layout.component_lds_layout.value[0]
    bases = lds.offset_bases
    k_storage, itemsize = shape[1], storage.itemsize
    for offset in range(shape[0] * shape[1]):
        m = k = 0
        for bit, (bm_bit, bk_bit) in enumerate(bases):
            if offset >> bit & 1:
                m ^= bm_bit
                k ^= bk_bit
        assert _hbm_offset(m, k, k_storage, itemsize) == offset, (offset, m, k)
    addresses = _byte_addresses(lds, shape, 1, itemsize)
    assert _worst_read(addresses, shape[0], shape[1] * itemsize, instr[0]) == 1


def test_preshuffled_a_register_fallback_at_small_bm16_mxfp4():
    """BM=16, BK=256 MXFP4 has a 2048 B A slot (< 4096 B for 4 warps), so A
    resolves cleanly to direct registers with preshuffled HBM step and fragment layout."""
    config = dict(
        _register_config("mxfp4"),
        BLOCK_M=16,
        SLOT_M=16,
        BLOCK_K=256,
        VGPR_PREFETCH_K=256,
        mfma_instr_shape=(16, 16, 128),
        warps_per_cta=(1, 4),
        tiles_per_warp=(1, 1),
        A_SCALE_SORTED_PRESHUFFLED=False,
        A_PAYLOAD_SORTED_PRESHUFFLED=True,
    )
    tc = conf._probe_tuning_config(config, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    layout = compute_kernel_layout(tc)
    assert layout.component_via_lds.value[A_PAYLOAD.index()] is False
    assert _payload_k_advance(layout, 0) == 128 * 16
    assert (
        layout.component_hbm_offset_layout.value[0]
        == layout.component_fragment_layout.value[0]
    )


@pytest.mark.parametrize(
    "dtype, block_m, slot_m, block_k, K, pid_m",
    [
        ("mxfp8", 16, 16, 256, 512, 3),
        ("mxfp8", 128, 64, 256, 1024, 2),
        ("mxfp4", 16, 16, 256, 512, 5),
        ("mxfp4", 64, 32, 256, 1024, 1),
        ("bf16", 32, 16, 64, 256, 4),
    ],
)
def test_payload_hbm_offsets_preshuffled_a_matches_16x16_order(
    monkeypatch, dtype, block_m, slot_m, block_k, K, pid_m
):
    """Execute KernelLayout.component_hbm_offsets(A_PAYLOAD, ...) on CPU and verify every
    (slot, m, k) lands at the exact 16x16 B preshuffled offset in padded block space."""
    storage, quant, pack = _STORAGE[dtype]
    config = dict(
        _register_config(dtype),
        BLOCK_M=block_m,
        SLOT_M=slot_m,
        BLOCK_K=block_k,
        VGPR_PREFETCH_K=block_k,
        mfma_instr_shape=(16, 16, 32) if dtype == "bf16" else (16, 16, 128),
        warps_per_cta=(1, 4),
        tiles_per_warp=(1, 1),
        A_SCALE_SORTED_PRESHUFFLED=False,
        A_PAYLOAD_SORTED_PRESHUFFLED=True,
    )
    tc = conf._probe_tuning_config(config, quant, quant)
    layout = compute_kernel_layout(tc)

    class _HostProxy:
        def __init__(self, obj):
            self._obj = obj

        def _payload_slot_offsets_preshuffled(self, *args):
            return KernelLayout._payload_slot_offsets_preshuffled.fn(self, *args)

        def __getattr__(self, name):
            val = maybe_unwrap(getattr(self._obj, name))
            if callable(val):
                return lambda *a, **kw: maybe_unwrap(val(*a, **kw))
            return val

    monkeypatch.setattr(gl, "static_range", range)
    monkeypatch.setattr(gl, "SliceLayout", lambda dim, lay: (dim, lay))
    monkeypatch.setattr(gl, "arange", lambda lo, hi, layout=None: np.arange(lo, hi))

    fc_host = _HostProxy(tc.func_cfg)
    tc_host = _HostProxy(tc)
    layout_host = _HostProxy(layout)
    monkeypatch.setattr(
        _layout, "_preshuffled_stripe_offset", _layout._preshuffled_stripe_offset.fn
    )
    offsets = KernelLayout.component_hbm_offsets.fn(
        layout_host,
        _HostProxy(A_PAYLOAD),
        None,
        pid_m,
        256,
        K,
        fc_host,
        tc_host,
    )
    k_storage = K // pack
    bk_storage = block_k // pack
    itemsize = storage.itemsize
    assert len(offsets) == block_m // slot_m
    for slot_idx, offs in enumerate(offsets):
        assert offs.shape == (slot_m, bk_storage)
        for m_local in range(slot_m):
            prow = pid_m * block_m + slot_idx * slot_m + m_local
            for k in range(bk_storage):
                expected = _hbm_offset(prow, k, k_storage, itemsize)
                assert int(offs[m_local, k]) == expected, (
                    slot_idx,
                    prow,
                    k,
                    int(offs[m_local, k]),
                    expected,
                )
