# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GPU correctness and ISA tests for the GEMM1 sorted-preshuffled payload output
and GEMM2 preshuffled-A payload consumer chain on gfx950 Gluon MoE kernels.
"""

import re

import pytest
import torch

from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import compute_kernel_layout
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    A_PAYLOAD,
    DtypeQuant,
)
from aiter.ops.triton._triton_kernels.moe.activations import gate_up_split_perm
from aiter.ops.triton.moe import moe_op_gemm_gluon as host
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf
from aiter.ops.triton.moe.moe_op_gemm_a4w4 import moe_gemm_a4w4
from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
from aiter.ops.triton.moe.moe_op_gemm_a8w8 import moe_gemm_a8w8
from aiter.ops.triton.moe.moe_routing.routing import routing
from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.triton_tests.moe.moe_test_utils import (
    clean_gluon_tuning_environment,
    clear_gluon_config_caches,
)
from op_tests.triton_tests.moe.test_moe_gemm_gluon_isa import _isa_blocks_with

EXPERTS = 33
# Exact per-expert row counts exercising 0, partial (<16, >16), half-block,
# boundary, and multi-block experts while targeting block_m in {16, 32, 64, 128}.
_CUSTOM_ROWS = {
    16: (0, 1, 7, 15, 16, 17, 23, 33) + (8,) * 15 + (7,) * 10,
    32: (0, 1, 7, 15, 16, 17, 30, 40) + (16,) * 23 + (17,) * 2,
    64: (0, 1, 15, 32, 33, 62, 75) + (32,) * 20 + (33,) * 6,
    128: (0, 1, 15, 64, 65, 126, 150) + (65,) * 25 + (66,),
}


def _skip_unless_gfx950():
    if get_arch() != "gfx950":
        pytest.skip("Gluon MoE kernels are gfx950 only.")


@pytest.fixture
def clean_env(monkeypatch):
    _skip_unless_gfx950()
    monkeypatch.delenv("AITER_TRITON_MOE_DISABLE_GLUON", raising=False)
    yield from clean_gluon_tuning_environment(monkeypatch)


def _split_gu(w, w_scale, bias):
    perm = gate_up_split_perm(w.shape[-1]).to(w.device)

    def n_perm(t):
        if t is None:
            return None
        return t[..., perm].transpose(-1, -2).contiguous().transpose(-1, -2)

    return (
        n_perm(w),
        n_perm(w_scale),
        None if bias is None else bias[..., perm].contiguous(),
    )


def _payload_preshuffle_reference(raw: torch.Tensor, rdata):
    """Host reference 16x16 B preshuffle of raw sorted rows in padded block_m space.

    Returns ``(preshuffled_bytes_flat, live_bytes_mask_flat)``.
    """
    bm = int(rdata.block_m)
    ed = rdata.expt_data
    offs_raw = ed.token_offs_raw.long()
    pad = ed.token_offs_pad
    if isinstance(pad, dict):
        pad = pad[bm] if bm in pad else next(iter(pad.values()))
    pad = pad.long()
    m, cols = raw.shape
    elem_size = raw.element_size()
    raw_bytes = raw.contiguous().view(torch.uint8)
    row_bytes = cols * elem_size
    rows = torch.arange(m, device=raw.device)
    e = torch.searchsorted(offs_raw[1:].contiguous(), rows, right=True)
    dst_rows = pad[e] * bm + (rows - offs_raw[e])
    padded_rows = rdata.n_blocks(m, bm) * bm
    dense = torch.zeros((padded_rows, row_bytes), dtype=torch.uint8, device=raw.device)
    dense[dst_rows] = raw_bytes
    live = torch.zeros_like(dense, dtype=torch.bool)
    live[dst_rows] = True

    def shuffle(t):
        return (
            t.view(padded_rows // 16, 16, row_bytes // 16, 16)
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(-1)
        )

    return shuffle(dense), shuffle(live)


def _scale_shuffle_reference(raw: torch.Tensor, rdata):
    """Host reference of moe_sort_scales.cuh's CDNA4 MX-scale layout."""
    bm = int(rdata.block_m)
    ed = rdata.expt_data
    offs_raw = ed.token_offs_raw.long()
    pad = ed.token_offs_pad
    if isinstance(pad, dict):
        pad = pad[bm] if bm in pad else next(iter(pad.values()))
    pad = pad.long()
    m, cols = raw.shape
    rows = torch.arange(m, device=raw.device)
    e = torch.searchsorted(offs_raw[1:].contiguous(), rows, right=True)
    dst = pad[e] * bm + (rows - offs_raw[e])
    dense = torch.zeros(
        (rdata.n_blocks(m, bm) * bm, cols), dtype=torch.uint8, device=raw.device
    )
    dense[dst] = raw
    live = torch.zeros_like(dense, dtype=torch.bool)
    live[dst] = True

    def shuffle(t):
        return t.view(-1, 2, 16, cols // 8, 2, 4).permute(0, 3, 5, 2, 4, 1).reshape(-1)

    return shuffle(dense), shuffle(live)


def _custom_routing(block_m: int, device: str):
    rows = _CUSTOM_ROWS[block_m]
    assert len(rows) == EXPERTS
    expert = torch.repeat_interleave(
        torch.arange(EXPERTS, device=device), torch.tensor(rows, device=device)
    )
    total = sum(rows)
    logits = torch.full(
        (total, EXPERTS), float("-inf"), dtype=torch.float16, device=device
    )
    logits[torch.arange(total, device=device), expert] = 1.0
    rdata, gindx, sindx = routing(logits, 1)
    rdata.gate_scal = None
    assert rdata.block_m == block_m
    return total, rdata, gindx, sindx


def _topk_routing(block_m: int, device: str, topk: int = 4, seed: int = 0):
    # n_tokens chosen so n_tokens * topk / EXPERTS picks the exact target block_m,
    # and for block_m >= 32 sits right at the half-block boundary (block_m / 2).
    n_tokens_for = {16: 64, 32: 132, 64: 264, 128: 528}
    n_tokens = n_tokens_for[block_m]
    torch.manual_seed(seed)
    logits = torch.randn((n_tokens, EXPERTS), dtype=torch.float16, device=device)
    rdata, gindx, sindx = routing(logits, topk)
    rdata.gate_scal = None
    assert rdata.block_m == block_m
    return n_tokens, rdata, gindx, sindx


def _make_gemm1_tensors(n_tokens, n, k, fmt, device, seed=0):
    torch.manual_seed(seed)
    x_bf16 = torch.randn((n_tokens, k), device=device, dtype=torch.bfloat16)
    w_bf16 = (
        torch.randn((EXPERTS, n, k), device=device, dtype=torch.bfloat16).transpose(
            1, 2
        )
        / 8
    )
    bias = torch.randn((EXPERTS, n), device=device, dtype=torch.float32)
    if fmt == "mxfp8":
        x, xs = downcast_to_mxfp(x_bf16, torch.float8_e4m3fn, axis=-1)
        w, ws = downcast_to_mxfp(w_bf16, torch.uint8, axis=1)
    elif fmt == "mxfp4":
        x, xs = downcast_to_mxfp(x_bf16, torch.uint8, axis=-1)
        w, ws = downcast_to_mxfp(w_bf16, torch.uint8, axis=1)
    elif fmt == "bf16":
        x, xs = x_bf16, None
        w, ws = w_bf16.contiguous().transpose(1, 2).contiguous().transpose(1, 2), None
        # Ensure K-contiguous ((E, K, N) with stride(-2) == 1).
        w = w_bf16.transpose(1, 2).contiguous().transpose(1, 2)
    else:
        raise ValueError(fmt)
    return x, xs, w, ws, bias


def _make_gemm2_weights(k2, n2, fmt, device, seed=1):
    torch.manual_seed(seed)
    w2_bf16 = (
        torch.randn((EXPERTS, n2, k2), device=device, dtype=torch.bfloat16).transpose(
            1, 2
        )
        / 8
    )
    b2 = torch.randn((EXPERTS, n2), device=device, dtype=torch.float32)
    if fmt == "a8w4" or fmt == "a4w4":
        w2, w2s = downcast_to_mxfp(w2_bf16, torch.uint8, axis=1)
    elif fmt == "a8w8":
        w2, w2s = downcast_to_mxfp(w2_bf16, torch.float8_e4m3fn, axis=1)
    elif fmt == "bf16":
        w2, w2s = w2_bf16.transpose(1, 2).contiguous().transpose(1, 2), None
    else:
        raise ValueError(fmt)
    return w2, w2s, b2


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4", "bf16"])
@pytest.mark.parametrize("gate_up_split", [False, True], ids=["interleaved", "split"])
@pytest.mark.parametrize("block_m", [16, 32, 64, 128])
def test_gemm1_sorted_preshuffled_payload_matches_host_reference(
    fmt, gate_up_split, block_m, clean_env, device="cuda"
):
    """GEMM1 with OUT_PAYLOAD_SORTED_PRESHUFFLED writes the exact 16x16 B shuffle
    of the raw GEMM1 output for MXFP8, MXFP4 (SPLIT & INTERLEAVED/ROT), and BF16,
    across partial expert tiles and HALF_M_TILE."""
    n, k = 2048, 2048
    n_tokens, rdata, gindx, _ = _custom_routing(block_m, device)
    x, xs, w, ws, bias = _make_gemm1_tensors(n_tokens, n, k, fmt, device)
    if gate_up_split:
        w, ws, bias = _split_gu(w, ws, bias)

    # Check if the default tile supports gate_up_split (needs 2 N slots, and for
    # fused MX output quant a warp N extent of at least 32).
    cfg = None
    if gate_up_split:
        dq_a = host.infer_dtype_quant(x, xs)
        dq_b = host.infer_dtype_quant(w, ws)
        default = conf._default_launch_config(
            block_m,
            n,
            k,
            dq_a,
            dq_b,
            host._small_grid(rdata, gindx.shape[0], n),
            True,
            half_block=host._half_block(rdata, gindx.shape[0]),
        )
        need_warp_n32 = (
            fmt != "bf16"
            and default["mfma_instr_shape"][1] * default["tiles_per_warp"][1] < 32
        )
        if need_warp_n32:
            tn = 2
            slot_n = default["mfma_instr_shape"][1] * default["warps_per_cta"][1] * tn
            cfg = dict(
                default,
                BLOCK_N=slot_n * 2,
                SLOT_N=slot_n,
                BLOCK_K=256,
                VGPR_PREFETCH_K=256,
                tiles_per_warp=(default["tiles_per_warp"][0], tn),
                B_SCALE_PRESHUFFLED=False,
            )
        elif default["BLOCK_N"] // default["SLOT_N"] != 2:
            cfg = dict(default, SLOT_N=default["BLOCK_N"] // 2, B_SCALE_PRESHUFFLED=False)

    m_routed = gindx.shape[0]
    padded_rows = rdata.n_blocks(m_routed, block_m) * block_m

    if fmt == "mxfp8":
        y_raw, s_raw = host.moe_gemm1_a8w4_mxfp8_out(
            x,
            w,
            xs,
            ws,
            bias,
            rdata,
            gindx,
            gate_up_split=gate_up_split,
            config=cfg,
        )
        scale_layout = "sorted_preshuffled" if block_m >= 32 else "raw"
        y_pre, s_pre = host.moe_gemm1_a8w4_mxfp8_out(
            x,
            w,
            xs,
            ws,
            bias,
            rdata,
            gindx,
            gate_up_split=gate_up_split,
            config=cfg,
            payload_layout="sorted_preshuffled",
            scale_layout=scale_layout,
        )
        assert y_pre.shape == (padded_rows, n // 2)
        if scale_layout == "sorted_preshuffled":
            s_ref, s_live = _scale_shuffle_reference(s_raw, rdata)
            assert torch.equal(s_pre.reshape(-1)[s_live], s_ref[s_live])
        else:
            assert torch.equal(s_pre, s_raw)
    elif fmt == "mxfp4":
        y_raw, s_raw = host.moe_gemm1_a4w4_mxfp4_out(
            x,
            w,
            xs,
            ws,
            bias,
            rdata,
            gindx,
            gate_up_split=gate_up_split,
            config=cfg,
        )
        y_pre, s_pre = host.moe_gemm1_a4w4_mxfp4_out(
            x,
            w,
            xs,
            ws,
            bias,
            rdata,
            gindx,
            gate_up_split=gate_up_split,
            config=cfg,
            payload_layout="sorted_preshuffled",
        )
        assert y_pre.shape == (padded_rows, n // 4)
        assert torch.equal(s_pre, s_raw)
    else:
        y_raw_3d = torch.empty((1, m_routed, n // 2), dtype=torch.bfloat16, device=device)
        y_pre_3d = torch.empty(
            (1, padded_rows, n // 2), dtype=torch.bfloat16, device=device
        )
        host.moe_gemm_gluon(
            y_raw_3d,
            x,
            w,
            None,
            None,
            bias,
            None,
            rdata,
            gindx,
            None,
            n,
            k,
            True,
            1.0,
            None,
            False,
            config=cfg,
            gate_up_split=gate_up_split,
        )
        host.moe_gemm_gluon(
            y_pre_3d,
            x,
            w,
            None,
            None,
            bias,
            None,
            rdata,
            gindx,
            None,
            n,
            k,
            True,
            1.0,
            None,
            False,
            config=cfg,
            gate_up_split=gate_up_split,
            out_payload_sorted_preshuffled=True,
        )
        y_raw, y_pre = y_raw_3d[0], y_pre_3d[0]

    ref_bytes, live = _payload_preshuffle_reference(y_raw, rdata)
    got_bytes = y_pre.contiguous().view(torch.uint8).reshape(-1)
    assert got_bytes.numel() == ref_bytes.numel()
    assert torch.equal(got_bytes[live], ref_bytes[live])


@pytest.mark.parametrize("block_m", [32, 64, 128])
@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
def test_gemm1_preshuffled_output_half_m_tile_matches_full_tile(
    block_m, fmt, clean_env, device="cuda"
):
    """HALF_M_TILE=1 and HALF_M_TILE=0 produce bit-identical preshuffled live bytes."""
    n, k = 2048, 3584
    n_tokens, rdata, gindx, _ = _custom_routing(block_m, device)
    x, xs, w, ws, bias = _make_gemm1_tensors(n_tokens, n, k, fmt, device)

    def run(half_flag):
        clean_env.setenv("AITER_TRITON_MOE_GLUON_HALF_M_TILE", str(half_flag))
        clear_gluon_config_caches()
        if fmt == "mxfp8":
            return host.moe_gemm1_a8w4_mxfp8_out(
                x,
                w,
                xs,
                ws,
                bias,
                rdata,
                gindx,
                payload_layout="sorted_preshuffled",
                scale_layout="sorted_preshuffled",
            )
        return host.moe_gemm1_a4w4_mxfp4_out(
            x,
            w,
            xs,
            ws,
            bias,
            rdata,
            gindx,
            payload_layout="sorted_preshuffled",
        )

    y_full, s_full = run(0)
    y_half, s_half = run(1)
    # Build live byte mask using dummy raw tensor of the same shape/dtype.
    out_cols = n // 2 if fmt == "mxfp8" else n // 4
    _, live = _payload_preshuffle_reference(
        torch.empty((gindx.shape[0], out_cols), dtype=y_full.dtype, device=device),
        rdata,
    )
    assert torch.equal(
        y_half.view(torch.uint8).reshape(-1)[live],
        y_full.view(torch.uint8).reshape(-1)[live],
    )
    if fmt == "mxfp8":
        _, s_live = _scale_shuffle_reference(
            torch.empty((gindx.shape[0], n // 64), dtype=torch.uint8, device=device),
            rdata,
        )
        assert torch.equal(s_half.reshape(-1)[s_live], s_full.reshape(-1)[s_live])
    else:
        assert torch.equal(s_half, s_full)


@pytest.mark.parametrize("block_m", [16, 32, 64, 128])
@pytest.mark.parametrize("chain", ["a8w4", "a8w8", "a4w4", "bf16"])
def test_gemm1_to_gemm2_preshuffled_chain_bit_exact(
    block_m, chain, clean_env, device="cuda"
):
    """Full GEMM1 -> GEMM2 chain with sorted-preshuffled payload (and sorted-preshuffled
    scales for MXFP8 at block_m >= 32) matches the unshuffled chain bit-for-bit."""
    n1, k1 = 4096, 4096
    k2, n2 = n1 // 2, k1
    n_tokens, rdata, gindx, sindx = _topk_routing(block_m, device, topk=4)
    m_routed = gindx.shape[0]
    fmt1 = "mxfp8" if chain in ("a8w4", "a8w8") else ("mxfp4" if chain == "a4w4" else "bf16")
    x, xs, w1, w1s, b1 = _make_gemm1_tensors(n_tokens, n1, k1, fmt1, device, seed=0)
    w2, w2s, b2 = _make_gemm2_weights(k2, n2, chain, device, seed=1)
    torch.manual_seed(2)
    gammas = 2.0 ** torch.randint(
        -5, 0, (m_routed,), device=device, dtype=torch.float32
    )

    if chain in ("a8w4", "a8w8"):
        y1_raw, s1_raw = host.moe_gemm1_a8w4_mxfp8_out(
            x, w1, xs, w1s, b1, rdata, gindx
        )
        use_shuf_scales = block_m >= 32
        y1_pre, s1_pre = host.moe_gemm1_a8w4_mxfp8_out(
            x,
            w1,
            xs,
            w1s,
            b1,
            rdata,
            gindx,
            payload_layout="sorted_preshuffled",
            scale_layout="sorted_preshuffled" if use_shuf_scales else "raw",
        )
        # Confirm y1_pre is genuinely padded (larger than routed M).
        assert y1_pre.shape[0] > m_routed
        gemm2_fn = moe_gemm_a8w4 if chain == "a8w4" else moe_gemm_a8w8
        ref = gemm2_fn(
            y1_raw,
            w2,
            s1_raw,
            w2s,
            bias=b2,
            routing_data=rdata,
            gather_indx=None,
            scatter_indx=sindx,
            gammas=gammas,
            out_dtype=torch.bfloat16,
            apply_swiglu=False,
        )
        got = gemm2_fn(
            y1_pre,
            w2,
            s1_pre,
            w2s,
            bias=b2,
            routing_data=rdata,
            gather_indx=None,
            scatter_indx=sindx,
            gammas=gammas,
            out_dtype=torch.bfloat16,
            apply_swiglu=False,
            x_scales_sorted_preshuffled=use_shuf_scales,
            x_payload_sorted_preshuffled=True,
        )
        assert got.shape == ref.shape == (n_tokens, n2)
        assert torch.equal(got, ref), (got.float() - ref.float()).abs().max()
    elif chain == "a4w4":
        y1_raw, s1_raw = host.moe_gemm1_a4w4_mxfp4_out(
            x, w1, xs, w1s, b1, rdata, gindx
        )
        y1_pre, s1_pre = host.moe_gemm1_a4w4_mxfp4_out(
            x,
            w1,
            xs,
            w1s,
            b1,
            rdata,
            gindx,
            payload_layout="sorted_preshuffled",
        )
        assert y1_pre.shape[0] > m_routed
        ref = moe_gemm_a4w4(
            y1_raw,
            w2,
            s1_raw,
            w2s,
            bias=b2,
            routing_data=rdata,
            gather_indx=None,
            scatter_indx=sindx,
            gammas=gammas,
            out_dtype=torch.bfloat16,
            apply_swiglu=False,
        )
        got = moe_gemm_a4w4(
            y1_pre,
            w2,
            s1_pre,
            w2s,
            bias=b2,
            routing_data=rdata,
            gather_indx=None,
            scatter_indx=sindx,
            gammas=gammas,
            out_dtype=torch.bfloat16,
            apply_swiglu=False,
            x_payload_sorted_preshuffled=True,
        )
        assert got.shape == ref.shape == (n_tokens, n2)
        assert torch.equal(got, ref), (got.float() - ref.float()).abs().max()
    else:
        padded_rows = rdata.n_blocks(m_routed, block_m) * block_m
        y1_raw = torch.empty((1, m_routed, k2), dtype=torch.bfloat16, device=device)
        y1_pre = torch.empty((1, padded_rows, k2), dtype=torch.bfloat16, device=device)
        host.moe_gemm_gluon(
            y1_raw, x, w1, None, None, b1, None, rdata, gindx, None,
            n1, k1, True, 1.0, None, False,
        )
        host.moe_gemm_gluon(
            y1_pre, x, w1, None, None, b1, None, rdata, gindx, None,
            n1, k1, True, 1.0, None, False,
            out_payload_sorted_preshuffled=True,
        )
        ref = torch.empty((1, m_routed, n2), dtype=torch.bfloat16, device=device)
        got = torch.empty((1, m_routed, n2), dtype=torch.bfloat16, device=device)
        host.moe_gemm_gluon(
            ref, y1_raw[0], w2, None, None, b2, gammas, rdata, None, None,
            n2, k2, False, 1.0, None, False,
        )
        host.moe_gemm_gluon(
            got, y1_pre[0], w2, None, None, b2, gammas, rdata, None, None,
            n2, k2, False, 1.0, None, False,
            x_payload_sorted_preshuffled=True,
        )
        assert torch.equal(got, ref), (got.float() - ref.float()).abs().max()


def test_gemm2_preshuffled_a_register_path_bm16_mxfp4(clean_env, device="cuda"):
    """BM=16, BK=256 MXFP4 places the A payload in registers.
    Verify bit-exact correctness and ISA (register buffer_load_dwordx4, no convert_layout).
    """
    n1, k1 = 4096, 2048
    k2, n2 = n1 // 2, k1
    n_tokens, rdata, gindx, _ = _topk_routing(16, device, topk=4)
    m_routed = gindx.shape[0]
    x, xs, w1, w1s, b1 = _make_gemm1_tensors(n_tokens, n1, k1, "mxfp4", device)
    w2, w2s, b2 = _make_gemm2_weights(k2, n2, "a4w4", device)
    gammas = 2.0 ** torch.randint(-5, 0, (m_routed,), device=device, dtype=torch.float32)

    y1_raw, s1_raw = host.moe_gemm1_a4w4_mxfp4_out(x, w1, xs, w1s, b1, rdata, gindx)
    y1_pre, s1_pre = host.moe_gemm1_a4w4_mxfp4_out(
        x, w1, xs, w1s, b1, rdata, gindx, payload_layout="sorted_preshuffled"
    )

    cfg = conf.get_gluon_config_uncached(16, n2, k2, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    cfg.update(
        BLOCK_K=256,
        VGPR_PREFETCH_K=256,
        SLOT_M=16,
        mfma_instr_shape=(16, 16, 128),
        warps_per_cta=(1, 4),
        tiles_per_warp=(1, 1),
        A_SCALE_SORTED_PRESHUFFLED=False,
        A_PAYLOAD_SORTED_PRESHUFFLED=True,
    )
    tc = conf._probe_tuning_config(cfg, DtypeQuant.MXFP4, DtypeQuant.MXFP4)
    assert not compute_kernel_layout(tc).component_via_lds.value[A_PAYLOAD.index()]

    ref = torch.empty((1, m_routed, n2), dtype=torch.bfloat16, device=device)
    got = torch.empty((1, m_routed, n2), dtype=torch.bfloat16, device=device)
    host.moe_gemm_gluon(
        ref, y1_raw, w2, s1_raw, w2s, b2, gammas, rdata, None, None,
        n2, k2, False, 1.0, None, False,
        config=dict(cfg, A_PAYLOAD_SORTED_PRESHUFFLED=False),
    )
    pgm = host.moe_gemm_gluon(
        got, y1_pre, w2, s1_pre, w2s, b2, gammas, rdata, None, None,
        n2, k2, False, 1.0, None, False,
        config=cfg,
        x_payload_sorted_preshuffled=True,
    )
    assert torch.equal(got, ref), (got.float() - ref.float()).abs().max()

    amdgcn = pgm.asm["amdgcn"]
    ttgir = pgm.asm["ttgir"]
    # Register A load must emit non-LDS 128-bit buffer_load_dwordx4.
    reg_loads = [
        line
        for line in re.findall(r"^\s*buffer_load_dwordx4[^\n]*", amdgcn, re.MULTILINE)
        if " lds" not in line
    ]
    assert reg_loads, "expected 128-bit register buffer_load_dwordx4 for preshuffled A"
    for blk in _isa_blocks_with(amdgcn, "v_mfma"):
        assert "ds_bpermute" not in blk and "v_permlane" not in blk
    _assert_no_k_loop_convert_layout(ttgir)


def _assert_no_k_loop_convert_layout(ttgir: str):
    depth, in_loop = 0, []
    for line in ttgir.splitlines():
        if "scf.for" in line:
            depth += 1
        if depth:
            in_loop.append(line)
        if depth and re.match(r"^\s*\}", line):
            depth -= 1
    loop_text = "\n".join(in_loop)
    assert "ttg.convert_layout" not in loop_text, (
        "ttg.convert_layout inside the K loop:\n"
        + "\n".join(li for li in in_loop if "convert_layout" in li)
    )


@pytest.mark.parametrize(
    "block_m, chain",
    [
        (16, "a4w4"),
        (16, "bf16"),
        (64, "a8w4"),
        (128, "a8w4"),
    ],
)
def test_gemm2_preshuffled_a_lds_isa(block_m, chain, clean_env, device="cuda"):
    """Consuming preshuffled A through LDS emits 128-bit direct-to-LDS
    buffer_load_dwordx4 ... lds and zero ttg.convert_layout in the K loop."""
    k2, n2 = (4096, 4096) if (block_m == 16 and chain == "a4w4") else (2048, 4096)
    n_tokens, rdata, gindx, _ = _topk_routing(block_m, device, topk=4)
    m_routed = gindx.shape[0]
    padded_rows = rdata.n_blocks(m_routed, block_m) * block_m
    fmt1 = "mxfp8" if chain == "a8w4" else ("mxfp4" if chain == "a4w4" else "bf16")
    w2, w2s, b2 = _make_gemm2_weights(k2, n2, chain, device, seed=3)
    gammas = torch.ones((m_routed,), device=device, dtype=torch.float32)

    if fmt1 == "mxfp8":
        x_a = torch.zeros((padded_rows, k2), dtype=torch.float8_e4m3fn, device=device)
        xs = torch.full((padded_rows, k2 // 32), 127, dtype=torch.uint8, device=device)
        xs_shuf = block_m >= 32
    elif fmt1 == "mxfp4":
        x_a = torch.zeros((padded_rows, k2 // 2), dtype=torch.uint8, device=device)
        xs = torch.full((m_routed, k2 // 32), 127, dtype=torch.uint8, device=device)
        xs_shuf = False
    else:
        x_a = torch.zeros((padded_rows, k2), dtype=torch.bfloat16, device=device)
        xs = None
        xs_shuf = False

    y = torch.empty((1, m_routed, n2), dtype=torch.bfloat16, device=device)
    pgm = host.moe_gemm_gluon(
        y,
        x_a,
        w2,
        xs,
        w2s,
        b2,
        gammas,
        rdata,
        None,
        None,
        n2,
        k2,
        False,
        1.0,
        None,
        False,
        x_scales_sorted_preshuffled=xs_shuf,
        x_payload_sorted_preshuffled=True,
    )
    amdgcn = pgm.asm["amdgcn"]
    ttgir = pgm.asm["ttgir"]
    assert re.search(r"buffer_load_dwordx4[^\n]*lds", amdgcn), (
        "expected 128-bit direct-to-LDS buffer_load_dwordx4 ... lds for preshuffled A"
    )
    for blk in _isa_blocks_with(amdgcn, "v_mfma"):
        assert "ds_bpermute" not in blk and "v_permlane" not in blk
    _assert_no_k_loop_convert_layout(ttgir)


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4", "bf16"])
def test_gemm1_preshuffled_output_vectorized_store_isa(fmt, clean_env, device="cuda"):
    """GEMM1 with OUT_PAYLOAD_SORTED_PRESHUFFLED emits 128-bit buffer_store_dwordx4."""
    n, k = 4096, 4096
    n_tokens, rdata, gindx, _ = _topk_routing(128, device, topk=4)
    m_routed = gindx.shape[0]
    padded_rows = rdata.n_blocks(m_routed, 128) * 128
    x, xs, w, ws, bias = _make_gemm1_tensors(n_tokens, n, k, fmt, device)
    w, ws, bias = _split_gu(w, ws, bias)
    if fmt == "mxfp8":
        y = torch.empty((1, padded_rows, n // 2), dtype=torch.float8_e4m3fn, device=device)
        ys = torch.empty((padded_rows, n // 64), dtype=torch.uint8, device=device)
    elif fmt == "mxfp4":
        y = torch.empty((1, padded_rows, n // 4), dtype=torch.uint8, device=device)
        ys = torch.empty((m_routed, n // 64), dtype=torch.uint8, device=device)
    else:
        y = torch.empty((1, padded_rows, n // 2), dtype=torch.bfloat16, device=device)
        ys = None
    pgm = host.moe_gemm_gluon(
        y,
        x,
        w,
        xs,
        ws,
        bias,
        None,
        rdata,
        gindx,
        None,
        n,
        k,
        True,
        1.0,
        None,
        False,
        y_scales=ys,
        gate_up_split=True,
        out_scale_sorted_preshuffled=(fmt == "mxfp8"),
        out_payload_sorted_preshuffled=True,
    )
    assert re.search(r"buffer_store_dwordx4", pgm.asm["amdgcn"]), (
        f"expected 128-bit buffer_store_dwordx4 for preshuffled {fmt} output"
    )
