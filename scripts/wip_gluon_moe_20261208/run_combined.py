#!/usr/bin/env python3
"""Portable isolated runner for end-to-end combined stack evaluation.

Runs one (case, step) per process so TRITON_AMD_CODEGEN_PATH, LLVM flags,
coexec scheduler, cache dir, and noalias IR hook never leak across steps.
"""

import argparse
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("AITER_TRITON_USE_HERD", "0")
os.environ.setdefault("TRITON_AMD_NT_ONLY", "0")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

CASES = {
    # All three have M = 8192 (T=1024, topk=8), E=8, many_blocks=True.
    "G1_a4w4": dict(stage=1, dt="a4w4", bm=64, E=8, bpe=16, N=4096, K=4096),
    "G2_a4w4": dict(stage=2, dt="a4w4", bm=128, E=8, bpe=8, N=7168, K=2048),
    "G2_a8w4": dict(stage=2, dt="a8w4", bm=128, E=8, bpe=8, N=7168, K=2048),
    # Large K at BM=128 (K-serpentine regime: wA + wB > 4 MiB per XCD).
    "G2_a4w4_k4096": dict(stage=2, dt="a4w4", bm=128, E=8, bpe=8, N=7168, K=4096),
    # Uneven wave tails: 1568 (bpe7) and 1120 (bpe5) CTAs on 256 CUs.
    "G2_a4w4_bpe7": dict(stage=2, dt="a4w4", bm=128, E=8, bpe=7, N=7168, K=2048),
    "G2_a4w4_bpe5": dict(stage=2, dt="a4w4", bm=128, E=8, bpe=5, N=7168, K=2048),
    # GEMM1 static-K-tail spread: remainder count 0 (K7168) and 1 (K2048), and BM=128.
    "G1_a4w4_k7168": dict(stage=1, dt="a4w4", bm=64, E=8, bpe=16, N=4096, K=7168),
    "G1_a4w4_k2048": dict(stage=1, dt="a4w4", bm=64, E=8, bpe=16, N=4096, K=2048),
    "G1_a4w4_bm128": dict(stage=1, dt="a4w4", bm=128, E=8, bpe=8, N=4096, K=4096),
    "G1_a4w4_bm128_k7168": dict(stage=1, dt="a4w4", bm=128, E=8, bpe=8, N=4096, K=7168),
    # K7168 at a TP8 width: takes the bm64_any entry, unlike the September shape.
    "G1_a4w4_n512_k7168": dict(stage=1, dt="a4w4", bm=64, E=8, bpe=16, N=512, K=7168),
    "G1_a8w4_n512_k7168": dict(stage=1, dt="a8w4", bm=64, E=8, bpe=16, N=512, K=7168),
    "G1_a4w4_n1024_k7168": dict(stage=1, dt="a4w4", bm=64, E=8, bpe=16, N=1024, K=7168),
    "G1_a4w4_n2048_k7168": dict(stage=1, dt="a4w4", bm=64, E=8, bpe=16, N=2048, K=7168),
    "G1_a8w4": dict(stage=1, dt="a8w4", bm=64, E=8, bpe=16, N=4096, K=4096),
    "G1_a8w4_k7168": dict(stage=1, dt="a8w4", bm=64, E=8, bpe=16, N=4096, K=7168),
    "G1_a8w4_bm128": dict(stage=1, dt="a8w4", bm=128, E=8, bpe=8, N=4096, K=4096),
    "G1_a8w4_bm128_k7168": dict(stage=1, dt="a8w4", bm=128, E=8, bpe=8, N=4096, K=7168),
    # E256 top-8, T=4096: the A-scale sort pre-pass has an instance at these K.
    "G1_a4w4_e256": dict(stage=1, dt="a4w4", bm=64, E=256, bpe=2, N=4096, K=4096),
    "G1_a4w4_e256_k7168": dict(stage=1, dt="a4w4", bm=64, E=256, bpe=2, N=4096, K=7168),
}

DEFAULT_REBUILT_LLVM = os.environ.get(
    "REBUILT_LLVM",
    os.path.expanduser(
        "~/.local/share/plumbcompiler/l1-hazard-coexec-main/amd-codegen-build/libtriton_amd_codegen.so"
    ),
)
# LLVM e0718cb1affa calibrates the gfx950 L1 defaults, so the bare flag is enough.
L1_FLAGS = os.environ.get("L1_FLAGS", "amdgpu-l1-hazard")

# Incremental ablation ladder:
#   S0:  Stock LLVM, pre-patch config (G1: .cg + XCD_GROUP_M GM=4; G2: bm128_multi + XCD_GROUP_M GM=8)
#   S1:  Stock LLVM + .cg fix only (XCD_GROUP_M, old GROUP_M)
#   S2:  Stock LLVM + .cg fix + XCD_EXPERT_NMAJOR (applied aiter_moe default)
#   S3:  Rebuilt LLVM (coexec + L1HR) + .cg fix + XCD_EXPERT_NMAJOR
#   S4:  S3 + DS_READ_IN_MFMA=15
#   S5:  S4 + OptA1 persistent (with XCD_EXPERT_NMAJOR + noalias IR hook)
#   S5b: S3 + OptA1 persistent (DS_READ_IN_MFMA=0, with XCD_EXPERT_NMAJOR + noalias IR hook)
STEPS = {
    "S0_stock_base": dict(
        llvm="stock",
        coexec=False,
        l1=False,
        cg_fix=False,
        xcd_nmajor=False,
        ds15=False,
        persist=False,
    ),
    "S1_cg_fix": dict(
        llvm="stock",
        coexec=False,
        l1=False,
        cg_fix=True,
        xcd_nmajor=False,
        ds15=False,
        persist=False,
    ),
    "S2_cg_xcd": dict(
        llvm="stock",
        coexec=False,
        l1=False,
        cg_fix=True,
        xcd_nmajor=True,
        ds15=False,
        persist=False,
    ),
    "S3_llvm_coexec": dict(
        llvm="rebuilt",
        coexec=True,
        l1=True,
        cg_fix=True,
        xcd_nmajor=True,
        ds15=False,
        persist=False,
    ),
    "S4_add_ds15": dict(
        llvm="rebuilt",
        coexec=True,
        l1=True,
        cg_fix=True,
        xcd_nmajor=True,
        ds15=True,
        persist=False,
    ),
    "S5_full_opta1": dict(
        llvm="rebuilt",
        coexec=True,
        l1=True,
        cg_fix=True,
        xcd_nmajor=True,
        ds15=True,
        persist=True,
    ),
    "S5b_opta1_ds0": dict(
        llvm="rebuilt",
        coexec=True,
        l1=True,
        cg_fix=True,
        xcd_nmajor=True,
        ds15=False,
        persist=True,
    ),
}


def analyze_cached_asm(cache_dir: str):
    asm_files = glob.glob(os.path.join(cache_dir, "**", "*.amdgcn"), recursive=True)
    moe_asms = [p for p in asm_files if "moe_gluon" in os.path.basename(p)]
    if not moe_asms:
        return {}
    path = max(moe_asms, key=os.path.getmtime)
    with open(path) as f:
        text = f.read()
    lines = text.splitlines()

    def get_int(pat, default=0):
        m = re.search(pat, text)
        return int(m.group(1)) if m else default

    scratch = get_int(r"\.amdhsa_private_segment_fixed_size\s+(\d+)")
    vgpr = get_int(r"\.amdhsa_next_free_vgpr\s+(\d+)")
    agpr = get_int(r"\.amdhsa_accum_offset\s+(\d+)")
    sgpr = get_int(r"\.sgpr_count:\s+(\d+)")
    gload = len(re.findall(r"\bglobal_load_dword", text))
    bl_cg = sum(
        1
        for ln in lines
        if ln.strip().startswith("buffer_load_") and (" sc0" in ln or " nt" in ln)
    )
    bs_nt = sum(
        1 for ln in lines if ln.strip().startswith("buffer_store_") and " nt" in ln
    )

    from bench_helpers import find_kloop_ranges

    ranges = find_kloop_ranges(lines)
    stats = {
        "asm": path,
        "scratch": scratch,
        "vgpr": vgpr,
        "accum_offset": agpr,
        "sgpr": sgpr,
        "gload": gload,
        "bl_cg": bl_cg,
        "bs_nt": bs_nt,
    }
    if not ranges:
        return stats
    lo, hi, tgt = ranges[0]
    insts = []
    for ln in lines[lo : hi + 1]:
        s = ln.strip()
        if not s or s.startswith((".", ";", "//")):
            continue
        insts.append(s.split(";")[0].strip())
    mfma_idx = [i for i, x in enumerate(insts) if x.startswith("v_mfma")]
    non_salu_hist = collections.Counter()
    dma_then_m0 = 0
    ds2 = 0
    m0_nop = sum(
        1
        for a, b in zip(insts, insts[1:])
        if a.startswith("s_mov_b32 m0") and b.startswith("s_nop")
    )
    for a, b in zip(mfma_idx, mfma_idx[1:]):
        mid = insts[a + 1 : b]
        if any(x.startswith(("s_barrier", "s_cbranch")) for x in mid):
            continue
        tags = []
        non_salu = 0
        ds_cnt = 0
        for x in mid:
            if x.startswith("s_waitcnt"):
                continue
            elif x.startswith("s_mov_b32 m0"):
                tags.append("M0")
            elif x.startswith("s_nop"):
                tags.append("NOP")
            elif x.startswith("s_"):
                tags.append("S")
            elif x.startswith("ds_read"):
                tags.append("DS")
                non_salu += 1
                ds_cnt += 1
            elif " lds" in x:
                tags.append("DMA")
                non_salu += 1
            elif x.startswith("buffer_load"):
                tags.append("VM")
                non_salu += 1
            else:
                tags.append("V")
                non_salu += 1
        if ds_cnt >= 2:
            ds2 += 1
        if "DMA" in tags and "M0" in tags and tags.index("M0") > tags.index("DMA"):
            dma_then_m0 += 1
        non_salu_hist[non_salu] += 1
    stats.update(
        {
            "kloop": tgt,
            "kloop_mfmas": len(mfma_idx),
            "non_salu_ge2": sum(v for k, v in non_salu_hist.items() if k >= 2),
            "ds_pairs": ds2,
            "dma_then_m0": dma_then_m0,
            "m0_nop": m0_nop,
        }
    )
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=tuple(CASES.keys()), required=True)
    ap.add_argument("--step", choices=tuple(STEPS.keys()), required=True)
    ap.add_argument(
        "--mode", choices=("bench", "pmc", "att", "compile"), default="bench"
    )
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--rebuilt-llvm", default=DEFAULT_REBUILT_LLVM)
    ap.add_argument("--y-path", default="")
    ap.add_argument("--ref-y-path", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument(
        "--prof-b2b",
        type=int,
        default=0,
        help="pmc/att: after the 3 synced launches, run N more back to back "
        "(no host sync), as in the warm bench",
    )
    ap.add_argument(
        "--wiring",
        choices=("env", "patch"),
        default="env",
        help="env: AITER_TRITON_MOE_GLUON_{COEXEC,L1_HAZARD} through llvm_fn_attrs/"
        "llvm_cl_opts; patch: legacy global knob + get_llvm_flags monkeypatch",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        help="extra KEY=VALUE env set after the step's own env (kernel knobs)",
    )
    args = ap.parse_args()

    sp = CASES[args.case]
    st = STEPS[args.step]
    is_g1 = sp["stage"] == 1

    # 1. Configure compiler environment BEFORE importing triton / aiter
    if st["llvm"] == "rebuilt":
        assert os.path.exists(
            args.rebuilt_llvm
        ), f"Missing rebuilt LLVM codegen lib: {args.rebuilt_llvm}"
        os.environ["TRITON_AMD_CODEGEN_PATH"] = args.rebuilt_llvm
    else:
        os.environ.pop("TRITON_AMD_CODEGEN_PATH", None)
    os.environ["TRITON_HIP_USE_COEXEC_SCHEDULER"] = (
        "1" if st["coexec"] and args.wiring == "patch" else "0"
    )
    os.environ["TRITON_CACHE_DIR"] = args.cache_dir
    os.makedirs(args.cache_dir, exist_ok=True)

    for k in list(os.environ):
        if k.startswith("AITER_TRITON_MOE_GLUON_"):
            del os.environ[k]

    if st["ds15"]:
        os.environ["AITER_TRITON_MOE_GLUON_DS_READ_IN_MFMA"] = "15"

    if not st["cg_fix"] and is_g1:
        os.environ["AITER_TRITON_MOE_GLUON_EXPERT_CACHE_MODIFIER"] = ".cg"
        os.environ["AITER_TRITON_MOE_GLUON_EXPERT_SCALE_CACHE_MODIFIER"] = ".cg"
        os.environ["AITER_TRITON_MOE_GLUON_RESULT_CACHE_MODIFIER"] = ""

    if not st["xcd_nmajor"]:
        os.environ["AITER_TRITON_MOE_GLUON_TILE_SCHED"] = "2"
        os.environ["AITER_TRITON_MOE_GLUON_GROUP_M"] = "4" if is_g1 else "8"

    if args.wiring == "env":
        if st["coexec"]:
            os.environ["AITER_TRITON_MOE_GLUON_COEXEC"] = "1"
        if st["l1"]:
            os.environ["AITER_TRITON_MOE_GLUON_L1_HAZARD"] = "1"
            extra = ",".join(
                f for f in L1_FLAGS.split(",") if f and f != "amdgpu-l1-hazard"
            )
            if extra:
                os.environ["AITER_TRITON_MOE_GLUON_LLVM_CL_OPTS"] = extra

    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v

    import torch
    import triton
    import triton.backends.amd.compiler as amd_tc

    triton.knobs.cache.dir = args.cache_dir

    # 2. Install LLVM L1-hazard flags (WITHOUT leading '-') if requested
    if st["l1"] and args.wiring == "patch":
        extra_flags = [f.strip().lstrip("-") for f in L1_FLAGS.split(",") if f.strip()]
        orig_get_llvm_flags = amd_tc.get_llvm_flags

        def patched_get_llvm_flags(options):
            flags = orig_get_llvm_flags(options)
            flags.extend(extra_flags)
            return flags

        amd_tc.get_llvm_flags = patched_get_llvm_flags

    # 3. Install noalias LLVM IR hook for persistent kernel so routing stays in SMEM
    if st["persist"]:
        orig_make_llir = amd_tc.HIPBackend.make_llir

        @staticmethod
        def patched_make_llir(src, metadata, options):
            llir = orig_make_llir(src, metadata, options)

            def add_noalias(m):
                return re.sub(
                    r"ptr addrspace\(1\)(?!\s+noalias)",
                    "ptr addrspace(1) noalias",
                    m.group(0),
                )

            return re.sub(
                r"define amdgpu_kernel void @[^\{]+", add_noalias, llir, count=1
            )

        amd_tc.HIPBackend.make_llir = patched_make_llir

    from aiter.ops.triton._gluon_kernels.gfx950.moe._entry import (
        _moe_gluon_gemm1,
        _moe_gluon_gemm2,
    )
    from aiter.ops.triton._gluon_kernels.gfx950.moe._types import (
        ActivationSpec,
        EpilogueMode,
    )
    from aiter.ops.triton.moe.moe_op_gemm_gluon import (
        _a_sort_requested,
        _launch_spec,
        _preshuffled_b,
        _sorted_shuffle_a_scales,
        moe_gemm_gluon,
        _LLVM_COMPILE_OPTIONS,
    )
    from aiter.ops.triton.moe.moe_op_gemm_gluon_config import (
        _cfg_key,
        _default_launch_config,
    )
    from aiter.ops.triton.utils.shuffle import shuffle_scale_moe
    from bench_helpers import DTYPES, make_routing
    from persistent_xcd_nmajor import _moe_gluon_gemm1_opta1, _moe_gluon_gemm2_opta1

    stage, dt, bm, E, bpe, N, K = (
        sp["stage"],
        sp["dt"],
        sp["bm"],
        sp["E"],
        sp["bpe"],
        sp["N"],
        sp["K"],
    )
    device = "cuda"
    torch.manual_seed(42)
    dq_a, dq_b, x_ty, w_ty, _ = DTYPES[dt]
    T, M, grid_m, rdata, gather = make_routing(E, 8, bm, bpe, device)

    x_k_storage = K // 2 if dt == "a4w4" else K
    w_k_storage = K // 2
    # RC_PAD_{A,AS,B}_BYTES pad the row stride of x, x scales and w (same values).
    pad_a, pad_as, pad_b = (
        int(os.environ.get(f"RC_PAD_{n}_BYTES", "0")) for n in ("A", "AS", "B")
    )
    x = torch.randint(
        0, 120, (T if is_g1 else M, x_k_storage), dtype=torch.uint8, device=device
    )
    x = torch.nn.functional.pad(x, (0, pad_a))[:, :x_k_storage].view(x_ty)
    xs = torch.randint(
        122, 130, (T if is_g1 else M, K // 32), dtype=torch.uint8, device=device
    )
    xs = torch.nn.functional.pad(xs, (0, pad_as))[:, : K // 32]
    w = torch.randint(0, 120, (E, N, w_k_storage), dtype=torch.uint8, device=device)
    w = (
        torch.nn.functional.pad(w, (0, pad_b))[:, :, :w_k_storage]
        .view(w_ty)
        .transpose(-1, -2)
    )
    if pad_a or pad_as or pad_b:
        print(
            f"PAD x.stride={x.stride()} xs.stride={xs.stride()} w.stride={w.stride()}"
        )
    ws_raw = torch.randint(
        122, 130, (E, N, K // 32), dtype=torch.uint8, device=device
    ).transpose(-1, -2)
    ws, swizzle = shuffle_scale_moe(ws_raw, arch="gfx950", return_layout=True)

    y = torch.empty(
        (1, M, N // (2 if is_g1 else 1)), dtype=torch.bfloat16, device=device
    )
    gammas = (
        None if is_g1 else (0.5 + torch.rand((M,), dtype=torch.float32, device=device))
    )
    g_indx = gather if is_g1 else None

    small_grid = grid_m * max(1, N // 128) < 512
    multi_block = M >= 2 * bm * E
    many_blocks = M > 4 * bm * E
    half_block = 2 * M <= bm * E
    cfg = _default_launch_config(
        bm,
        N,
        K,
        dq_a,
        dq_b,
        small_grid,
        is_g1,
        False,
        multi_block,
        False,
        half_block,
        swizzle == "CDNA4_SCALE",
        many_blocks=many_blocks,
    )
    gu_split = is_g1 and (cfg["BLOCK_N"] // cfg["SLOT_N"]) >= 2

    # Pre-prepare sorted-shuffled A scales and preshuffled B weights ONCE outside
    # timing so S0..S4 (non-persistent) and S5/S5b (OptA1 persistent) execute the
    # exact same kernel config and zero auxiliary kernels run inside the timed window.
    a_scales, a_shuffled = xs, False
    a_scale_stride_m, a_scale_stride_k = xs.stride(0), xs.stride(1)
    # RC_RAW_A_SCALES=1 keeps the raw A scales even where the sort pre-pass runs.
    raw_a = os.environ.get("RC_RAW_A_SCALES", "0") == "1"
    if not raw_a and _a_sort_requested(cfg, is_g1, g_indx):
        shuffled_a = _sorted_shuffle_a_scales(xs, rdata, g_indx, K, cfg)
        if shuffled_a is not None:
            a_scales, a_shuffled = shuffled_a, True
            a_scale_stride_m, a_scale_stride_k = 0, 32
            # The pre-pass the launch runs per call, timed here (sort map memoised).
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            for _ in range(20):
                _sorted_shuffle_a_scales(xs, rdata, g_indx, K, cfg)
            ev1.record()
            torch.cuda.synchronize()
            print(f"APREP us={ev0.elapsed_time(ev1) * 1000 / 20:.2f}")

    cfg_eff = dict(
        cfg,
        A_SCALE_SORTED_SHUFFLED=a_shuffled,
        B_SCALE_SHUFFLED=True,
        HALF_M_TILE=False,
    )
    w_payload = w
    if not cfg_eff.get("ALLOW_B_VIA_LDS", True):
        shuf_b = _preshuffled_b(w, cfg_eff, N, K, dq_b)
        assert shuf_b is not None
        w_payload = shuf_b
        cfg_eff["B_PRESHUFFLED"] = True

    act = ActivationSpec(1.0, None, False) if is_g1 else None
    grid_n, constexpr_args, num_warps, waves_per_eu, eff_cfg, _tc, _half_tc = (
        _launch_spec(
            bm,
            N,
            K,
            dq_a,
            dq_b,
            small_grid,
            False,
            gammas is not None,
            g_indx is not None,
            False,
            act,
            None,
            _cfg_key(cfg_eff),
            gu_split,
            int(EpilogueMode.DEFAULT),
            False,
            multi_block,
            False,
            False,
            swizzle == "CDNA4_SCALE",
            many_blocks=many_blocks,
        )
    )
    assert (
        _half_tc is None and len(constexpr_args) == 4
    ), f"Unexpected constexpr_args len={len(constexpr_args)}, _half_tc={_half_tc}"
    b_scales = ws.transpose(-1, -2)
    expt_data = rdata.expt_data
    num_k = K // int(eff_cfg["BLOCK_K"])
    common_args = (
        x,
        a_scales,
        x.stride(0),
        a_scale_stride_m,
        w_payload,
        b_scales,
        w_payload.stride(0),
        w.stride(2),
        b_scales.stride(0),
        y,
        None,
        y.stride(1),
        0,
        0,
        expt_data.block_pid_map,
        expt_data.hist,
        expt_data.token_offs_raw,
        expt_data.token_offs_pad[-1],
        g_indx,
        gammas,
        None,
        0,
        None,
        grid_m,
        grid_n,
        num_k,
        a_scale_stride_k,
        w.stride(1),
        b_scales.stride(b_scales.ndim - 1),
        32,
        y.stride(2),
        rdata.n_expts_act,
    )

    if not st["persist"]:
        kernel = _moe_gluon_gemm1 if is_g1 else _moe_gluon_gemm2
        kargs = (*common_args, *constexpr_args)
        grid_x = grid_m * grid_n

        def run():
            kernel[(grid_x,)](
                *kargs,
                num_warps=num_warps,
                waves_per_eu=waves_per_eu,
                **_LLVM_COMPILE_OPTIONS,
            )

    else:
        pers_kernel = _moe_gluon_gemm1_opta1 if is_g1 else _moe_gluon_gemm2_opta1
        kargs = (*common_args, *constexpr_args, 256)

        def run():
            pers_kernel[(256,)](
                *kargs,
                num_warps=num_warps,
                waves_per_eu=waves_per_eu,
                **_LLVM_COMPILE_OPTIONS,
            )

    if args.mode == "compile":
        if not st["persist"]:
            kernel.warmup(
                *kargs,
                grid=(grid_x,),
                num_warps=num_warps,
                waves_per_eu=waves_per_eu,
                **_LLVM_COMPILE_OPTIONS,
            )
        else:
            pers_kernel.warmup(
                *kargs,
                grid=(256,),
                num_warps=num_warps,
                waves_per_eu=waves_per_eu,
                **_LLVM_COMPILE_OPTIONS,
            )
        print("ASM", json.dumps(analyze_cached_asm(args.cache_dir)))
        from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import KernelLayout
        from aiter.ops.triton._gluon_kernels.gfx950.moe._schedule import Schedule

        sch = Schedule(_tc, KernelLayout(_tc), K)
        print(
            "SCHED",
            json.dumps(
                {
                    k: getattr(sch, k).value
                    for k in (
                        "num_k",
                        "a_scale_slab_tiles",
                        "depth",
                        "unroll",
                        "peeled",
                        "buffer_period",
                        "reg_buffer_period",
                        "static_remainder",
                        "static_drain",
                    )
                }
            ),
        )
        return

    if args.mode in ("pmc", "att"):
        for _ in range(3):
            run()
            torch.cuda.synchronize()
        for _ in range(args.prof_b2b):
            run()
        torch.cuda.synchronize()
        return

    y.zero_()
    run()
    torch.cuda.synchronize()

    if args.y_path:
        # Sanity-check direct S0 launch matches public moe_gemm_gluon bit-for-bit.
        y_pub = torch.zeros_like(y)
        moe_gemm_gluon(
            y_pub,
            x,
            w,
            xs,
            ws,
            None,
            gammas,
            rdata,
            g_indx,
            None,
            N,
            K,
            is_g1,
            1.0,
            None,
            False,
            gate_up_split=gu_split,
            swizzle_mx_scale=swizzle,
        )
        torch.cuda.synchronize()
        assert torch.equal(y, y_pub), (
            f"Direct S0 launch differs from moe_gemm_gluon: "
            f"max_err={(y.float() - y_pub.float()).abs().max().item()}"
        )
        torch.save(y.cpu(), args.y_path)

    exact = True
    max_err = 0.0
    if args.ref_y_path:
        ref = torch.load(args.ref_y_path, weights_only=True)
        diff = (y.cpu().float() - ref.float()).abs()
        max_err = float(diff.max().item())
        exact = bool(torch.equal(y.cpu(), ref))
        assert (
            exact
        ), f"BIT-EXACT MISMATCH for {args.case}/{args.step}: max_err={max_err}"

    for _ in range(15):
        run()
    torch.cuda.synchronize()

    asm_stats = analyze_cached_asm(args.cache_dir)

    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(args.reps)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(args.reps)]
    for i in range(args.reps):
        ev_s[i].record()
        run()
        ev_e[i].record()
    torch.cuda.synchronize()
    warm = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(ev_s, ev_e))
    warm_med = warm[len(warm) // 2]
    warm_p25 = warm[len(warm) // 4]

    flush_buf = torch.empty(
        (192 * 1024 * 1024,), dtype=torch.int32, device=device
    )  # 768 MiB
    cold_reps = 15
    for _ in range(5):
        flush_buf.fill_(0)
        run()
    c_s = [torch.cuda.Event(enable_timing=True) for _ in range(cold_reps)]
    c_e = [torch.cuda.Event(enable_timing=True) for _ in range(cold_reps)]
    for i in range(cold_reps):
        flush_buf.fill_(0)
        c_s[i].record()
        run()
        c_e[i].record()
    torch.cuda.synchronize()
    cold = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(c_s, c_e))
    cold_med = cold[len(cold) // 2]

    rec = {
        "case": args.case,
        "step": args.step,
        "cfg_summary": {
            "TILE_SCHED": cfg["TILE_SCHED"],
            "GROUP_M": cfg["GROUP_M"],
            "expert_cache_modifier": cfg["expert_cache_modifier"],
            "expert_scale_cache_modifier": cfg["expert_scale_cache_modifier"],
            "result_cache_modifier": cfg["result_cache_modifier"],
            "DS_READ_IN_MFMA": st["ds15"],
            "persist": st["persist"],
            "llvm": st["llvm"],
            "coexec": st["coexec"],
            "l1": st["l1"],
        },
        "warm_us": warm_med,
        "warm_p25_us": warm_p25,
        "cold_us": cold_med,
        "exact": exact,
        "max_err": max_err,
        "asm_stats": asm_stats,
    }
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(rec, f, indent=2)

    print(
        f"BENCH {args.case:8s} | {args.step:16s} | "
        f"warm={warm_med:6.2f} us | cold={cold_med:6.2f} us | "
        f"TS={cfg['TILE_SCHED']} GM={cfg['GROUP_M']:2d} cg={asm_stats.get('bl_cg',-1):2d} "
        f"ntS={asm_stats.get('bs_nt',-1):2d} gld={asm_stats.get('gload',-1):2d} "
        f"scr={asm_stats.get('scratch',-1)} vgpr={asm_stats.get('vgpr',-1):3d} "
        f"ds2={asm_stats.get('ds_pairs',-1)} ge2={asm_stats.get('non_salu_ge2',-1)} "
        f"m0={asm_stats.get('dma_then_m0',-1)} | exact={exact}",
        flush=True,
    )


if __name__ == "__main__":
    main()
