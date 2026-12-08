#!/usr/bin/env python3
"""Self-contained routing and ASM K-loop helpers for the WIP combined-stack bench."""

import re
import torch

from aiter.ops.triton._gluon_kernels.gfx950.moe._types import DtypeQuant
from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData

DTYPES = {
    "a4w4": (DtypeQuant.MXFP4, DtypeQuant.MXFP4, torch.uint8, torch.uint8, True),
    "a8w4": (DtypeQuant.MXFP8, DtypeQuant.MXFP4, torch.float8_e4m3fn, torch.uint8, True),
    "a8w8": (DtypeQuant.MXFP8, DtypeQuant.MXFP8, torch.float8_e4m3fn, torch.float8_e4m3fn, True),
    "a16w16": (DtypeQuant.BF16, DtypeQuant.BF16, torch.bfloat16, torch.bfloat16, False),
}


def make_routing(E: int, topk: int, bm: int, blocks_per_expt: int, device="cuda"):
    """Construct balanced deterministic RoutingData with exact blocks_per_expt per expert."""
    rows_per_expt = bm * blocks_per_expt
    M = E * rows_per_expt
    assert M % topk == 0
    T = M // topk
    hist_cpu = torch.full((E,), rows_per_expt, dtype=torch.int32)
    raw_cpu = torch.cat(
        (torch.zeros(1, dtype=torch.int32), hist_cpu.cumsum(0).to(torch.int32))
    )
    blocks_cpu = (hist_cpu + bm - 1) // bm
    pad_cpu = torch.cat(
        (torch.zeros(1, dtype=torch.int32), blocks_cpu.cumsum(0).to(torch.int32))
    )
    dummy = RoutingData(bm, None, hist_cpu.to(device), E, topk)
    grid_m = dummy.n_blocks(M, bm)
    block_map = torch.full((grid_m,), -1, dtype=torch.int32)
    offset = 0
    for e, cnt in enumerate(blocks_cpu.tolist()):
        block_map[offset : offset + cnt] = (
            torch.arange(cnt, dtype=torch.int32) << 16
        ) | e
        offset += cnt
    rdata = RoutingData(bm, None, hist_cpu.to(device), E, topk)
    rdata.expt_data = ExptData(
        hist_cpu.to(device),
        raw_cpu.to(device),
        pad_cpu.to(device),
        block_map.to(device),
    )
    assert E >= topk and E % topk == 0
    gather = torch.cat(
        [torch.arange(e, M, E, dtype=torch.int32) for e in range(E)]
    ).to(device)
    return T, M, grid_m, rdata, gather


def find_kloop_ranges(lines):
    """Return all K-loop backedge (lo, hi, label) spans: loops with v_mfma and no ds_write."""
    labels = {}
    for i, line in enumerate(lines):
        m = re.match(r"^\s*(\.?L?BB\d+_\d+):", line)
        if m:
            labels[m.group(1)] = i
    ranges = []
    for i, line in enumerate(lines):
        s = line.strip().split(";")[0].split("//")[0].strip()
        if s.startswith(("s_cbranch_", "s_branch ")):
            tgt = s.split()[-1]
            if tgt in labels and labels[tgt] < i:
                lo, hi = labels[tgt], i
                sub = lines[lo : hi + 1]
                has_mfma = any(x.strip().startswith("v_mfma") for x in sub)
                has_dsw = any(x.strip().startswith("ds_write") for x in sub)
                if has_mfma and not has_dsw:
                    ranges.append((lo, hi, tgt))
    return ranges
