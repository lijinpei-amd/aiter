# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU checks for packed-scale preparation and the public raw-scale launch API."""

import os
from types import SimpleNamespace

import pytest
import torch

from aiter.ops.triton._gluon_kernels.gfx950.moe._lang import maybe_unwrap
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import compute_kernel_layout
from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import compute_schedule
from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
    ActivationSpec,
    DtypeQuant,
    WeightGuHbmLayout,
)
from aiter.ops.triton._gluon_kernels.gfx950.moe._validate import validate
from aiter.ops.triton.moe import moe_op_gemm_gluon as host
from aiter.ops.triton.moe import moe_op_gemm_gluon_config as conf


@pytest.fixture(autouse=True)
def _clean_tuning_environment(monkeypatch):
    for name in os.environ:
        if name.startswith("AITER_TRITON_MOE_GLUON_"):
            monkeypatch.delenv(name)
    host._launch_spec.cache_clear()
    host._validate_launch_config.cache_clear()
    conf._get_gluon_config_cached.cache_clear()
    yield
    host._launch_spec.cache_clear()
    host._validate_launch_config.cache_clear()
    conf._get_gluon_config_cached.cache_clear()


def _spec(**overrides):
    args = {
        "block_m": 128, "N": 512, "K": 2560,
        "dq_a": DtypeQuant.MXFP8, "dq_b": DtypeQuant.MXFP8,
        "small_grid": False, "has_bias": False, "has_gammas": False,
        "has_gather": True, "has_x_static_scale": False,
        "act": ActivationSpec(1.0, None, False),
        "out_quant": None, "config_items": None, "gate_up_split": False,
    }
    args.update(overrides)
    return host._launch_spec(**args)


def _config(block_k=128):
    config = dict(_spec()[4], BLOCK_K=block_k, VGPR_PREFETCH_K=block_k)
    if block_k == 256:
        config.update(BLOCK_N=128, SLOT_N=64, NUM_LDS_BUFFER=2,
                      warps_per_cta=(2, 2))
    return config


@pytest.mark.parametrize("split", [False, True])
def test_mxfp8_gemm1_default_uses_paired_k128_scales(split):
    spec = _spec(gate_up_split=split)
    cfg = spec[4]
    assert tuple(cfg[name] for name in (
        "BLOCK_M", "BLOCK_N", "BLOCK_K", "SLOT_M", "SLOT_N",
        "NUM_LDS_BUFFER", "K_UNROLL", "VGPR_PREFETCH_K",
    )) == (128, 256, 128, 64, 128, 3, 6, 128)
    assert cfg["mfma_instr_shape"] == (16, 16, 128)
    assert cfg["warps_per_cta"] == (1, 4)
    assert cfg["tiles_per_warp"] == (2, 2)
    assert cfg["A_SCALE_SORTED_PRESHUFFLED"] and cfg["B_SCALE_PRESHUFFLED"]
    assert not cfg["B_PRESHUFFLED"]
    assert conf._cval(spec[1][0]).weight_gu_hbm_layout == (
        WeightGuHbmLayout.SPLIT if split else WeightGuHbmLayout.INTERLEAVED
    )


@pytest.mark.parametrize("overrides", [
    {"act": None},
    {"dq_b": DtypeQuant.MXFP4},
    {"block_m": 64},
    {"N": 384},
    {"K": 1408},
])
def test_other_launches_keep_the_existing_tuning_ladder(overrides):
    cfg = dict(_spec(**overrides)[4])
    if overrides == {"act": None}:
        # GEMM2 has its own measured tile (test_moe_gemm_gluon_config.py::
        # test_gemm2_large_block_m_tile), not the ladder and not GEMM1's tile.
        assert (cfg["GROUP_M"], cfg["A_SCALE_SORTED_PRESHUFFLED"]) == (8, False)
        return
    if overrides == {"block_m": 64}:
        # The A8W8-GEMM1 family sets the block_m 64 tile (the block_m 128 geometry).
        names = conf._gemm1_tile_names("A8W8-GEMM1", 64, 512, 2560, False)
        entry = conf._family_tuned("A8W8-GEMM1", names)
        tile = {k: v for k, v in entry.items() if k not in conf._GEMM1_ENV}
        assert tile and {name: cfg[name] for name in tile} == tile
        return
    expected = dict(conf.get_gluon_config(
        overrides.get("block_m", 128), overrides.get("N", 512),
        overrides.get("K", 2560), overrides.get("dq_a", DtypeQuant.MXFP8),
        overrides.get("dq_b", DtypeQuant.MXFP8), False,
    ))
    if overrides == {"K": 1408}:
        # The ladder picks BLOCK_K 128 here, and an MXFP8 B scale row of 4 bytes
        # copied through LDS takes the `.cg` hint on top of the ladder (see
        # test_mxfp8_weight_scale_hint_cases).
        assert cfg.pop("expert_scale_cache_modifier") == ".cg"
        assert expected.pop("expert_scale_cache_modifier") == ""
    assert cfg == expected


@pytest.mark.parametrize("block_m", [16, 32, 64, 128])
@pytest.mark.parametrize("small_grid", [False, True])
def test_a4_defaults_are_unchanged(block_m, small_grid):
    expected = conf.get_gluon_config(
        block_m, 4096, 7168, DtypeQuant.MXFP4, DtypeQuant.MXFP4, small_grid
    )
    cfg = _spec(block_m=block_m, N=4096, K=7168, small_grid=small_grid,
                dq_a=DtypeQuant.MXFP4, dq_b=DtypeQuant.MXFP4)[4]
    assert cfg == expected
    assert not cfg["A_SCALE_SORTED_PRESHUFFLED"] and not cfg["B_SCALE_PRESHUFFLED"]


@pytest.mark.parametrize("k", [1280, 2560, 7168])
def test_stage1_capability_uses_the_selected_default_geometry(k):
    cfg = _spec(K=k)[4]
    tc = _spec(K=k)[5]
    assert conf._cval(validate(tc, 512, k))
    assert conf._probe_lds_bytes(cfg, DtypeQuant.MXFP8, DtypeQuant.MXFP8) <= host.LDS_USABLE_BYTES
    case = _inputs(k=k)
    ok, why = host.gluon_supported(
        x=case.x, w=case.w, x_scales=case.xs, w_scales=case.ws,
        y=case.y, bias=None, routing_data=case.routing_data,
        swizzle_mx_scale=None, split_k=1, x_static_scale=None,
        quant_static_scale=None, out_quant=None, N=case.n, K=case.k,
        apply_swiglu=True,
    )
    assert ok, why


def test_explicit_configs_keep_their_geometry():
    cfg = conf.get_gluon_config(128, 512, 2560, DtypeQuant.MXFP8, DtypeQuant.MXFP8)
    explicit = _spec(config_items=tuple(sorted(cfg.items())))[4]
    assert explicit == cfg


@pytest.mark.parametrize("field,value", [
    ("BLOCK_K", 64),
    ("mfma_instr_shape", (32, 32, 64)),
])
def test_incompatible_k128_geometry_refuses_scale_preparation(field, value):
    cfg = dict(_config(), **{field: value})
    assert not conf._scale_shuffle_supported(cfg, 0)
    assert not conf._scale_shuffle_supported(cfg, 1)


@pytest.mark.parametrize(
    "block_k,scale_k,expected",
    [
        (256, 16, True),
        (512, 0, True),
        (512, 8, False),
        (256, 12, False),
    ],
)
def test_scale_shuffle_requires_valid_scale_k(block_k, scale_k, expected):
    cfg = _config(block_k)
    cfg["SCALE_SLOT_K"] = scale_k
    assert conf._scale_shuffle_supported(cfg, 0) is expected
    assert conf._scale_shuffle_supported(cfg, 1) is expected


@pytest.mark.parametrize("operand", [0, 1])
def test_k128_packing_requires_both_non_k_tiles_in_the_wave(operand):
    tiles = [2, 2]
    tiles[operand] = 1
    cfg = dict(_config(), tiles_per_warp=tuple(tiles))
    assert not conf._scale_shuffle_supported(cfg, operand)
    assert conf._scale_shuffle_supported(cfg, 1 - operand)


def _inputs(k=2560):
    m, n, experts, topk = 4, 512, 2, 2
    expt_data = SimpleNamespace(
        hist=torch.tensor([4, 4], dtype=torch.int32),
        token_offs_raw=torch.tensor([0, 4, 8], dtype=torch.int32),
        token_offs_pad=torch.tensor([0, 1, 2], dtype=torch.int32),
        block_pid_map=torch.tensor([0, 1], dtype=torch.int32),
    )
    routing_data = SimpleNamespace(
        block_m=128, n_expts_tot=experts, n_expts_act=topk, expt_data=expt_data,
        n_blocks=lambda *_: experts,
    )
    return SimpleNamespace(
        n=n, k=k, routing_data=routing_data,
        x=torch.empty(m, k, dtype=torch.float8_e4m3fn),
        w=torch.empty(experts, n, k, dtype=torch.float8_e4m3fn).transpose(1, 2),
        xs=torch.empty(m, k // 32, dtype=torch.uint8),
        ws=torch.empty(experts, n, k // 32, dtype=torch.uint8).transpose(1, 2),
        ws_cdna4=torch.empty(experts, n // 32, k, dtype=torch.uint8).transpose(1, 2),
        y=torch.empty(1, m * topk, n // 2),
        gather=torch.arange(m * topk, dtype=torch.int32),
    )


def _capture_launch(case, config, split, monkeypatch, cdna4=False):
    captured = {}
    sentinel = object()

    def launch(kernel, grid, args, *metadata):
        captured.update(zip(kernel.arg_names, args))
        return sentinel

    monkeypatch.setattr(host, "_fast_launch", launch)
    result = host.moe_gemm_gluon(
        case.y, case.x, case.w, case.xs, case.ws_cdna4 if cdna4 else case.ws,
        None, None, case.routing_data, case.gather, None, case.n, case.k,
        True, 1.0, None, False, config=config, gate_up_split=split,
        swizzle_mx_scale="CDNA4_SCALE" if cdna4 else None,
    )
    assert result is sentinel
    assert captured["a_ptr"] is case.x and captured["b_ptr"] is case.w
    assert captured["NUM_K"] == case.k // conf._cval(captured["CFG_TUNING"]).BLOCK_K
    assert conf._cval(captured["CFG_FUNC"]).weight_gu_hbm_layout == (
        WeightGuHbmLayout.SPLIT if split else WeightGuHbmLayout.INTERLEAVED
    )
    return captured


@pytest.mark.parametrize("routing_block_m,config_block_m", [(64, 128), (128, 64)])
def test_block_m_mismatch_is_rejected_before_preparation(
    routing_block_m, config_block_m, monkeypatch
):
    case = _inputs()
    case.routing_data.block_m = routing_block_m
    cfg = dict(_config(), BLOCK_M=config_block_m, B_SCALE_PRESHUFFLED=False)

    def unexpected_work(*_):
        pytest.fail("incompatible routing must be rejected before preparation")

    monkeypatch.setattr(host, "_sorted_shuffle_a_scales", unexpected_work)
    monkeypatch.setattr(host, "_fast_launch", unexpected_work)
    with pytest.raises(AssertionError, match="BLOCK_M.*must match routing block_m"):
        host.moe_gemm_gluon(
            case.y, case.x, case.w, case.xs, case.ws, None, None,
            case.routing_data, case.gather, None, case.n, case.k,
            True, 1.0, None, False, config=cfg,
        )


@pytest.mark.parametrize("k", [0, 256, 640, 768])
def test_short_strips_are_rejected_before_launch(k, monkeypatch):
    case = _inputs(k=k)
    cfg = dict(_config(), B_SCALE_PRESHUFFLED=False)

    def unexpected_launch(*_):
        pytest.fail("an invalid pipeline must be rejected before launch")

    monkeypatch.setattr(host, "_sorted_shuffle_a_scales", lambda *_: None)
    monkeypatch.setattr(host, "_fast_launch", unexpected_launch)
    with pytest.raises(
        AssertionError, match="NUM_K.*PIPELINE_DEPTH.*PEELED.*UNROLL"
    ):
        host.moe_gemm_gluon(
            case.y, case.x, case.w, case.xs, case.ws, None, None,
            case.routing_data, case.gather, None, case.n, case.k,
            True, 1.0, None, False, config=cfg,
        )


@pytest.mark.parametrize("cdna4", [False, True], ids=["raw-input", "cdna4-input"])
def test_minimum_uses_resolved_scale_storage_after_preparation(cdna4, monkeypatch):
    case = _inputs(k=768)
    cfg = dict(_config(), K_UNROLL=1, A_SCALE_NUM_BUFFER=4, B_SCALE_NUM_BUFFER=4,
               A_SCALE_SORTED_PRESHUFFLED=False, B_SCALE_PRESHUFFLED=cdna4)
    raw_tc = conf._probe_tuning_config(
        dict(cfg, A_SCALE_SORTED_PRESHUFFLED=False, B_SCALE_PRESHUFFLED=False),
        DtypeQuant.MXFP8, DtypeQuant.MXFP8,
    )
    raw = compute_schedule(raw_tc, compute_kernel_layout(raw_tc), case.k)
    assert (
        maybe_unwrap(raw.depth) + maybe_unwrap(raw.peeled) + maybe_unwrap(raw.unroll)
        == 9
    )
    packed_tc = conf._probe_tuning_config(
        dict(cfg, A_SCALE_SORTED_PRESHUFFLED=True, B_SCALE_PRESHUFFLED=True),
        DtypeQuant.MXFP8, DtypeQuant.MXFP8,
    )
    packed = compute_schedule(packed_tc, compute_kernel_layout(packed_tc), case.k)
    assert (
        maybe_unwrap(packed.depth)
        + maybe_unwrap(packed.peeled)
        + maybe_unwrap(packed.unroll)
        == 6
    )
    # The A sort switch packs the A scales. CDNA4_SCALE input also packs the B
    # scales. Raw input keeps the B scales raw, so their four buffers still need
    # UNROLL 4.
    monkeypatch.setenv("AITER_TRITON_MOE_GLUON_SORTED_SCALES", "1")
    packed_a = torch.empty(2 * 128 * case.k // 32, dtype=torch.uint8)
    monkeypatch.setattr(host, "_sorted_shuffle_a_scales", lambda *_: packed_a)
    if cdna4:
        args = _capture_launch(case, cfg, True, monkeypatch, cdna4=True)
        assert args["NUM_K"] == 6
        assert conf._cval(args["CFG_TUNING"]).A_SCALE_SORTED_PRESHUFFLED
    else:
        with pytest.raises(AssertionError, match="NUM_K.*UNROLL \\(4\\)"):
            _capture_launch(case, cfg, True, monkeypatch)


@pytest.mark.parametrize("k", [256, 640, 768])
def test_capability_rejects_strips_below_selected_pipeline_minimum(k, monkeypatch):
    monkeypatch.setattr(host, "get_arch", lambda: "gfx950")
    case = _inputs(k=k)
    ok, why = host.gluon_supported(
        x=case.x, w=case.w, x_scales=case.xs, w_scales=case.ws,
        y=case.y, bias=None, routing_data=case.routing_data,
        swizzle_mx_scale=None, split_k=1, x_static_scale=None,
        quant_static_scale=None, out_quant=None, N=case.n, K=case.k,
        apply_swiglu=True,
    )
    assert not ok
    assert "NUM_K" in why and "PEELED" in why and "UNROLL" in why


@pytest.mark.parametrize("block_k", [128, 256])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("cdna4", [False, True], ids=["raw-input", "cdna4-input"])
@pytest.mark.parametrize("requested,available", [
    (True, True), (True, False), (False, True),
])
def test_b_scale_layout_follows_the_input_and_a_sort_is_prepared_or_restored(
    block_k, split, cdna4, requested, available, monkeypatch
):
    case = _inputs()
    cfg = dict(_config(block_k), A_SCALE_SORTED_PRESHUFFLED=requested,
               B_SCALE_PRESHUFFLED=cdna4)
    prepared_a = torch.empty(2 * 128 * case.k // 32, dtype=torch.uint8)
    seen = []

    def prepare_a(raw, *_):
        assert raw is case.xs
        seen.append(0)
        return prepared_a if available else None

    monkeypatch.setattr(host, "_sorted_shuffle_a_scales", prepare_a)
    args = _capture_launch(case, cfg, split, monkeypatch, cdna4=cdna4)
    # Each scale operand follows its own layout: the B input does not change the
    # A sort.
    assert seen == ([0] if requested else [])
    a_preshuffled = requested and available
    tuning = conf._cval(args["CFG_TUNING"])
    assert (tuning.A_SCALE_SORTED_PRESHUFFLED, tuning.B_SCALE_PRESHUFFLED) == (
        a_preshuffled, cdna4
    )
    assert args["a_scale_ptr"] is (prepared_a if a_preshuffled else case.xs)
    if cdna4:
        # The kernel reads the caller's tile as given, as an (E, N/32, K) view.
        assert args["b_scale_ptr"].data_ptr() == case.ws_cdna4.data_ptr()
    else:
        assert args["b_scale_ptr"] is case.ws
    assert args["a_scale_stride_m"] == (0 if a_preshuffled else case.xs.stride(0))
    assert args["A_SCALE_STRIDE_K"] == (32 if a_preshuffled else case.xs.stride(1))
    assert args["B_SCALE_STRIDE_K"] == (32 if cdna4 else case.ws.stride(1))


@pytest.mark.parametrize(
    "block_k,cdna4", [(128, True), (256, False), (256, True)]
)
def test_legacy_sorted_scales_switch_still_prepares_raw_a_scales(
    block_k, cdna4, monkeypatch
):
    case = _inputs()
    cfg = dict(_config(block_k), A_SCALE_SORTED_PRESHUFFLED=False,
               B_SCALE_PRESHUFFLED=cdna4)
    monkeypatch.setenv("AITER_TRITON_MOE_GLUON_SORTED_SCALES", "1")
    # This switch does not prepare B scales: the B layout is the input's.
    packed_a = torch.empty(2 * 128 * case.k // 32, dtype=torch.uint8)
    monkeypatch.setattr(host, "_sorted_shuffle_a_scales", lambda *_: packed_a)
    args = _capture_launch(case, cfg, True, monkeypatch, cdna4=cdna4)
    assert args["a_scale_ptr"] is packed_a
    if cdna4:
        assert args["b_scale_ptr"].data_ptr() == case.ws_cdna4.data_ptr()
    else:
        assert args["b_scale_ptr"] is case.ws


@pytest.mark.parametrize("block_k", [128, 256])
@pytest.mark.parametrize("available", [False, True])
def test_a_sorter_uses_the_same_k256_allocation(block_k, available, monkeypatch):
    from aiter.ops import moe_mxfp4_aux

    case = _inputs()
    seen = []

    def sort_scales(raw, token_ids, cumsum, out, *shape):
        assert raw is case.xs
        assert token_ids.numel() == 2 * 128
        assert cumsum.item() == 2 * 128
        seen.append(shape)
        out.fill_(47)

    # A missing instance aborts the torch-free aux module, so the host checks the
    # shape table and never calls it for a shape without one.
    shapes = {(2, case.k, 256, 2)} if available else set()
    monkeypatch.setattr(moe_mxfp4_aux, "MXFP4_MOE_SUPPORTED_SHAPES", shapes)
    monkeypatch.setattr(moe_mxfp4_aux, "mxfp4_moe_sort_scales", sort_scales)
    out = host._sorted_shuffle_a_scales(
        case.xs, case.routing_data, case.gather, case.k, _config(block_k)
    )
    if available:
        assert seen == [(2, 2, case.k, 128, 2 * 128)]
        assert out.shape == (2 * 128 * case.k // 32,)
        assert torch.all(out == 47)
    else:
        assert seen == []
        assert out is None


def test_a_sorter_refuses_noncontiguous_raw_scales():
    case = _inputs()
    raw = torch.empty(case.xs.shape[0], case.k // 16, dtype=torch.uint8)[:, ::2]
    assert not raw.is_contiguous()
    assert host._sorted_shuffle_a_scales(
        raw, case.routing_data, case.gather, case.k, _config()
    ) is None


def test_bm16_a_sorter_packs_four_k128_scales_per_lane():
    k, block_m = 1024, 16
    raw = torch.arange(5 * (k // 32), dtype=torch.uint8).reshape(5, k // 32)
    gather = torch.tensor([4, 0, 3, 2, 1], dtype=torch.int32)
    routing = SimpleNamespace(
        expt_data=SimpleNamespace(
            hist=torch.tensor([2, 3], dtype=torch.int32),
            token_offs_raw=torch.tensor([0, 2, 5], dtype=torch.int32),
            token_offs_pad=torch.tensor([0, 1, 2], dtype=torch.int32),
        ),
        n_expts_act=1,
        n_blocks=lambda *_: 2,
    )
    cfg = dict(
        BLOCK_M=16, SLOT_M=16, BLOCK_K=128,
        mfma_instr_shape=(16, 16, 128), tiles_per_warp=(1, 2),
    )
    packed = host._sorted_shuffle_a_scales(raw, routing, gather, k, cfg).view(2, 2, 64, 4)
    source_ids = ([4, 0] + [0] * 14, [3, 2, 1] + [0] * 13)
    for stripe in range(2):
        for unit in range(2):
            for lane in range(64):
                row, group = lane % block_m, lane // block_m
                source = source_ids[stripe][row]
                assert packed[stripe, unit, lane].tolist() == [
                    raw[source, unit * 16 + group + phase * 4].item()
                    for phase in range(4)
                ]


def test_bm16_launch_uses_packed_a_stripe_stride(monkeypatch):
    case = _inputs(k=4096)
    case.routing_data.block_m = 16
    config = dict(
        _config(),
        BLOCK_M=16,
        SLOT_M=16,
        BLOCK_N=128,
        SLOT_N=64,
        warps_per_cta=(1, 4),
        tiles_per_warp=(1, 1),
        K_UNROLL=4,
        NUM_LDS_BUFFER=2,
        A_SCALE_SORTED_PRESHUFFLED=True,
        B_SCALE_PRESHUFFLED=False,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    args = _capture_launch(case, config, True, monkeypatch)
    assert conf._cval(args["CFG_TUNING"]).A_SCALE_SORTED_PRESHUFFLED
    assert args["a_scale_stride_m"] == 0
    assert args["A_SCALE_STRIDE_K"] == 16
    assert args["B_SCALE_STRIDE_K"] == 1
    assert args["a_scale_ptr"].numel() == 2 * 16 * case.k // 32
