"""Benchmark the gfx950 Gluon MoE GEMM1 CoExec presets against stock."""

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path

from case_config import REPO, ROOT, load_cases
from repro_allb_ff1_llir import (
    patch_llir_all_b_before_wait_nosb,
    patch_llir_b_before_a,
    patch_llir_mfma_mkn_order,
)


def patch_llir_b_addr(llir: str) -> str:
    """Share one lane offset across the 16 preshuffled B addresses."""
    lines = llir.splitlines()
    loop_idx = next((i for i, l in enumerate(lines) if l.startswith(".lr.ph:")), None)
    assert loop_idx is not None, "Could not find .lr.ph:"

    # Index SSA definitions before .lr.ph
    defs = {}
    tid_var = None
    wave_id_var = None
    for i in range(loop_idx):
        m = re.match(r"^\s*(%[^\s=]+)\s*=\s*(.*)$", lines[i])
        if m:
            var, rhs = m.group(1), m.group(2).split(", !")[0].strip()
            defs[var] = (i, rhs)
            if "@llvm.amdgcn.workitem.id.x()" in rhs:
                tid_var = var
            elif "@llvm.amdgcn.wave.id()" in rhs:
                wave_id_var = var
    assert tid_var is not None and wave_id_var is not None

    load_pat = re.compile(
        r"(tail call <4 x i32> @llvm\.amdgcn\.raw\.ptr\.buffer\.load\.v4i32\()"
        r"(ptr addrspace\(8\)\s+(%[^\s,]+),\s*i32\s+(%[^\s,]+),\s*i32\s+0,\s*i32\s+(\d+)\))"
    )

    # Collect unique B voffsets and B rsrcs across the entire function
    voff_order = []
    first_b_rsrc_line = None
    for i, l in enumerate(lines):
        m = load_pat.search(l)
        if m:
            rsrc, voff = m.group(3), m.group(4)
            if voff not in voff_order:
                voff_order.append(voff)
            if first_b_rsrc_line is None:
                first_b_rsrc_line = defs[rsrc][0] if rsrc in defs else i

    assert (
        len(voff_order) == 16
    ), f"Expected 16 unique B voffsets, got {len(voff_order)}: {voff_order}"

    # Parse each voff's exact (slot_base_var, stripe_s, khalf, stripe_elems) from its def tree
    voff_info = {}
    slot_bases_order = []
    stripe_elems_set = set()
    for voff in voff_order:
        # %voff = shl i32 %add, 1
        rhs0 = defs[voff][1]
        m0 = re.match(r"shl\s+(?:nuw\s+|nsw\s+)*i32\s+(%[^\s,]+),\s*1\b", rhs0)
        assert m0, f"Unexpected voff def {voff} = {rhs0}"
        add_var = m0.group(1)

        # %add = add i32 %or_k, %rem_shl3
        rhs1 = defs[add_var][1]
        m1 = re.match(r"add\s+(?:nuw\s+|nsw\s+)*i32\s+(%[^\s,]+),\s*(%[^\s,]+)", rhs1)
        assert m1, f"Unexpected add def {add_var} = {rhs1}"
        or_k_var = m1.group(1)

        # %or_k = or disjoint i32 %mul_stripe, %k_off
        rhs2 = defs[or_k_var][1]
        m2 = re.match(r"or\s+(?:disjoint\s+)?i32\s+(%[^\s,]+),\s*(%[^\s,]+)", rhs2)
        assert m2, f"Unexpected or_k def {or_k_var} = {rhs2}"
        mul_stripe_var, k_off_var = m2.group(1), m2.group(2)

        # Check khalf from k_off_var
        rhs_k = defs[k_off_var][1]
        if rhs_k.startswith("shl "):
            khalf = 0
        elif re.match(r"or\s+(?:disjoint\s+)?i32\s+%[^\s,]+,\s*512\b", rhs_k):
            khalf = 1
        else:
            raise AssertionError(f"Unexpected k_off def {k_off_var} = {rhs_k}")

        # %mul_stripe = mul i32 %sdiv, STRIPE_ELEMS
        rhs3 = defs[mul_stripe_var][1]
        m3 = re.match(r"mul\s+(?:nuw\s+|nsw\s+)*i32\s+(%[^\s,]+),\s*(\d+)", rhs3)
        assert m3, f"Unexpected mul def {mul_stripe_var} = {rhs3}"
        sdiv_var, stripe_elems = m3.group(1), int(m3.group(2))
        stripe_elems_set.add(stripe_elems)

        # %sdiv = sdiv i32 %frozen, 16
        rhs4 = defs[sdiv_var][1]
        m4 = re.match(r"sdiv\s+i32\s+(%[^\s,]+),\s*16\b", rhs4)
        assert m4, f"Unexpected sdiv def {sdiv_var} = {rhs4}"
        frozen_var = m4.group(1)

        # %frozen = freeze i32 %n_or
        rhs5 = defs[frozen_var][1]
        m5 = re.match(r"freeze\s+i32\s+(%[^\s,]+)", rhs5)
        assert m5, f"Unexpected freeze def {frozen_var} = {rhs5}"
        n_or_var = m5.group(1)

        # %n_or = or disjoint i32 %slot_base, %wl_stripe
        rhs6 = defs[n_or_var][1]
        m6 = re.match(r"or\s+(?:disjoint\s+)?i32\s+(%[^\s,]+),\s*(%[^\s,]+)", rhs6)
        assert m6, f"Unexpected n_or def {n_or_var} = {rhs6}"
        slot_base_var, wl_stripe_var = m6.group(1), m6.group(2)

        rhs_wl = defs[wl_stripe_var][1]
        if re.match(r"and\s+i32\s+%[^\s,]+,\s*207\b", rhs_wl):
            stripe_s = 0
        else:
            m_wl = re.match(r"or\s+(?:disjoint\s+)?i32\s+%[^\s,]+,\s*(\d+)\b", rhs_wl)
            assert m_wl and int(m_wl.group(1)) in (
                16,
                32,
                48,
            ), f"Unexpected wl_stripe {wl_stripe_var} = {rhs_wl}"
            stripe_s = int(m_wl.group(1)) // 16

        if slot_base_var not in slot_bases_order:
            slot_bases_order.append(slot_base_var)
        slot_idx = slot_bases_order.index(slot_base_var)
        voff_info[voff] = (slot_idx, stripe_s, khalf)

    assert len(stripe_elems_set) == 1
    assert len(slot_bases_order) == 2
    stripe_bytes = next(iter(stripe_elems_set)) * 2  # BF16 = 2 bytes

    # Build uniform SGPR stripe offset definitions to insert right before first_b_rsrc_line
    pre_insns = [
        f"  %b_warp_stripe = shl nuw nsw i32 {wave_id_var}, 2",
    ]
    for si, sb_var in enumerate(slot_bases_order):
        pre_insns.extend(
            [
                f"  %b_s{si}_base_st = lshr exact i32 {sb_var}, 4",
                f"  %b_s{si}_st0 = add nuw nsw i32 %b_s{si}_base_st, %b_warp_stripe",
                f"  %b_soff_s{si}_0 = mul i32 %b_s{si}_st0, {stripe_bytes}",
                f"  %b_soff_s{si}_1 = add i32 %b_soff_s{si}_0, {stripe_bytes}",
                f"  %b_soff_s{si}_2 = add i32 %b_soff_s{si}_0, {stripe_bytes * 2}",
                f"  %b_soff_s{si}_3 = add i32 %b_soff_s{si}_0, {stripe_bytes * 3}",
            ]
        )
    pre_insns.extend(
        [
            f"  %b_lane_id = and i32 {tid_var}, 63",
            "  %b_lane_off = shl nuw nsw i32 %b_lane_id, 4",
        ]
    )

    out_lines = []
    uid = 0
    loads_patched = 0
    for i, l in enumerate(lines):
        if i == first_b_rsrc_line:
            out_lines.extend(pre_insns)

        ml = load_pat.search(l)
        if ml:
            rsrc, voff, aux = ml.group(3), ml.group(4), ml.group(5)
            slot_idx, stripe_s, khalf = voff_info[voff]
            soff_var = f"%b_soff_s{slot_idx}_{stripe_s}"
            lane_offset = "%b_lane_off"
            if khalf == 1:
                uid += 1
                lane_offset = f"%b_voff1024_{uid}"
                # SelectionDAG folds this into the load's immediate offset.
                out_lines.append(f"  {lane_offset} = add nuw nsw i32 %b_lane_off, 1024")
            new_args = f"ptr addrspace(8) {rsrc}, i32 {lane_offset}, i32 {soff_var}, i32 {aux})"
            l = l[: ml.start(2)] + new_args + l[ml.end(2) :]
            loads_patched += 1

        out_lines.append(l)

    assert loads_patched == 96, f"Expected 96 B loads, got {loads_patched}"
    return "\n".join(out_lines)


def patch_llir_remat_epilogue(llir: str) -> str:
    """Rematerialize the 6 pure epilogue threadIdx.x roots via inline asm v_mbcnt_lo/hi."""
    lines = llir.splitlines()
    loop_idx = next((i for i, l in enumerate(lines) if l.startswith(".lr.ph:")), None)
    crit_idx = next(
        (i for i, l in enumerate(lines) if l.startswith("._crit_edge:")), None
    )
    assert loop_idx is not None and crit_idx is not None
    epi_idx = None
    for i in range(crit_idx + 1, len(lines)):
        if re.match(r"^\d+:\s*;.*preds =.*%._crit_edge", lines[i]):
            epi_idx = i
    assert epi_idx is not None, "Could not find the epilogue block"

    defs_before = {}
    tid_var = None
    warp_shl6_var = None
    for i in range(loop_idx):
        m = re.match(r"^\s*(%\w+)\s*=\s*(.*)$", lines[i])
        if m:
            v, rhs = m.group(1), m.group(2)
            defs_before[v] = (i, rhs)
            if "@llvm.amdgcn.workitem.id.x()" in rhs:
                tid_var = v
    assert tid_var is not None

    for v, (ln, rhs) in sorted(defs_before.items(), key=lambda kv: kv[1][0]):
        if (
            re.match(r"shl\s+(?:nuw\s+|nsw\s+)*i32\s+%\w+,\s*6\b", rhs)
            and ln > defs_before[tid_var][0]
        ):
            warp_shl6_var = v
            break
    assert warp_shl6_var is not None

    end_fn = next(
        (i for i in range(epi_idx, len(lines)) if lines[i].startswith("}")), len(lines)
    )
    in_loop_and_drain = "\n".join(lines[loop_idx:epi_idx])
    epi_txt = "\n".join(lines[epi_idx:end_fn])
    used_loop_drain = set(re.findall(r"%\w+", in_loop_and_drain))
    used_epi = set(re.findall(r"%\w+", epi_txt))

    BIT_OPS = ("and ", "or ", "xor ", "lshr ", "ashr ", "shl ")
    pure_set = {tid_var}
    pure_order = []
    for v, (ln, rhs) in sorted(defs_before.items(), key=lambda kv: kv[1][0]):
        if v in (tid_var, warp_shl6_var):
            continue
        if not any(rhs.startswith(op) for op in BIT_OPS):
            continue
        rhs_code = rhs.split(", !")[0]
        refs = set(re.findall(r"%\w+", rhs_code))
        if refs and (refs & pure_set) and refs.issubset(pure_set | {warp_shl6_var}):
            pure_set.add(v)
            pure_order.append(v)

    roots = (pure_set & used_epi) - used_loop_drain
    assert len(roots) == 6, f"Expected 6 epilogue roots, got {sorted(roots)}"

    needed = set(roots)
    changed = True
    while changed:
        changed = False
        for v in list(needed):
            if v == tid_var:
                continue
            rhs_code = defs_before[v][1].split(", !")[0]
            for r in re.findall(r"%\w+", rhs_code):
                if r in pure_set and r not in needed:
                    needed.add(r)
                    changed = True

    rename = {tid_var: "%remat_tid"}
    for v in pure_order:
        if v in needed:
            rename[v] = f"%remat_{v[1:]}"

    remat_insns = [
        '  %remat_lane = tail call i32 asm sideeffect "v_mbcnt_lo_u32_b32 $0, -1, 0\\0A\\09v_mbcnt_hi_u32_b32 $0, -1, $0", "=v"()',
        f"  %remat_tid = or disjoint i32 %remat_lane, {warp_shl6_var}",
    ]
    for v in pure_order:
        if v in needed:
            rhs_code = defs_before[v][1].split(", !")[0]
            for old, new in sorted(rename.items(), key=lambda kv: -len(kv[0])):
                rhs_code = re.sub(rf"{re.escape(old)}\b", new, rhs_code)
            remat_insns.append(f"  {rename[v]} = {rhs_code}")

    ins_at = epi_idx + 1
    while ins_at < end_fn and re.match(r"^\s*%[^\s=]+\s*=\s*phi\b", lines[ins_at]):
        ins_at += 1

    patched_epi = []
    for ln in lines[ins_at:end_fn]:
        for old in sorted(roots, key=lambda s: -len(s)):
            ln = re.sub(rf"{re.escape(old)}\b", rename[old], ln)
        patched_epi.append(ln)

    return "\n".join(lines[:ins_at] + remat_insns + patched_epi + lines[end_fn:])


COEXEC_FLAGS = (
    "amdgpu-lirp-vgpr-reduction=85",
    "amdgpu-ds-read-issue-gap=4",
    "amdgpu-coexec-preserve-mfma-bload-order=2",
    "amdgpu-coexec-close-shadow-after-buffer-load=1",
    "amdgpu-coexec-reserve-waitcnt-shadow=1",
)


def install_rewrites(compiler, llvm_flags, b_first):
    original_flags = compiler.get_llvm_flags
    original_make_llir = compiler.HIPBackend.make_llir

    def get_llvm_flags(options):
        return original_flags(options) + list(llvm_flags)

    def make_llir(src, metadata, options):
        llir = original_make_llir(src, metadata, options)
        llir = patch_llir_b_addr(llir)
        if b_first:
            llir = patch_llir_b_before_a(llir)
            llir = patch_llir_all_b_before_wait_nosb(llir)
            llir = patch_llir_mfma_mkn_order(llir)
        return patch_llir_remat_epilogue(llir)

    compiler.get_llvm_flags = get_llvm_flags
    compiler.HIPBackend.make_llir = staticmethod(make_llir)


def measure(torch, call, warmups, samples, before_dispatch):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    for _ in range(warmups):
        before_dispatch()
        call()
    torch.cuda.synchronize()
    for start, end in zip(starts, ends):
        before_dispatch()
        start.record()
        call()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(
        start.elapsed_time(end) * 1000 for start, end in zip(starts, ends)
    )


def main():
    presets = json.loads((ROOT / "repro_gemm1_coexec.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=tuple(presets["presets"]), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--save-ref", action="store_true")
    parser.add_argument(
        "--codegen", type=Path, help="Build the tuned preset with this patched library"
    )
    args = parser.parse_args()
    if args.save_ref and args.codegen:
        parser.error("Build the reference with the stock compiler")

    cache = args.out.resolve() / "cache"
    cache.mkdir(parents=True)
    os.environ["TRITON_CACHE_DIR"] = str(cache)
    os.environ["TRITON_HIP_USE_COEXEC_SCHEDULER"] = "1" if args.codegen else "0"
    if args.codegen:
        os.environ["TRITON_AMD_CODEGEN_PATH"] = str(args.codegen.resolve())
    else:
        os.environ.pop("TRITON_AMD_CODEGEN_PATH", None)

    sys.path.insert(0, str(REPO))

    import bench_common as bench
    import torch
    import triton.backends.amd.compiler as amd_compiler
    from worker import build_gluon

    from aiter import logger

    gpu = torch.cuda.get_device_properties(0)
    if gpu.gcnArchName.split(":")[0] != "gfx950":
        raise RuntimeError(f"Expected gfx950, found {gpu.gcnArchName}")
    preset = presets["presets"][args.preset]
    llvm_flags = ()
    if args.codegen:
        llvm_flags = (*preset["l1_flags"], *COEXEC_FLAGS)
        install_rewrites(amd_compiler, llvm_flags, b_first=args.preset == "allb_ff1")

    tuning = load_cases(4096)["gluon_a16w16"]["tuning"]
    tuning.update(presets["common_tuning"])
    tuning.update(preset["tuning"])
    bench.configure(k=7168, block_m=tuning["BLOCK_M"], tokens=4096)
    data = bench.make_inputs("a16w16")
    built = build_gluon(data, tuning, args.out)
    metadata = built["metadata"]
    effective = metadata["effective_tuning"]
    if effective["A_NUM_BUFFER"] not in (0, 2) or effective["NUM_LDS_BUFFER"] != 2:
        raise RuntimeError("Expected a two-buffer A LDS ring")
    torch.cuda.synchronize()
    output = built["output"].squeeze(0)
    if args.save_ref:
        torch.save(output.cpu(), args.ref)
    reference = torch.load(args.ref, map_location="cuda", weights_only=True)
    if not torch.equal(output, reference):
        raise RuntimeError(f"{args.out.name} output differs from the stock reference")

    assembly = (args.out / "kernel.amdgcn").read_text()
    scratch = int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1])
    if args.codegen and scratch:
        raise RuntimeError(f"{args.preset} uses {scratch} scratch bytes")
    if not re.search(r"buffer_load_dwordx4.*\blds\b", assembly):
        raise RuntimeError("Expected direct global-to-LDS loads")
    flush = torch.empty(768 << 20, device="cuda", dtype=torch.uint8)
    cold = measure(torch, built["call"], 50, 100, lambda: flush.zero_())
    warm = measure(torch, built["call"], 15, 40, lambda: None)
    codegen_sha256 = None
    if args.codegen:
        with args.codegen.open("rb") as library:
            codegen_sha256 = hashlib.file_digest(library, "sha256").hexdigest()
    bench.write_json(
        args.out / "result.json",
        {
            "variant": args.out.name,
            "preset": args.preset,
            "gpu": gpu.name,
            "arch": gpu.gcnArchName,
            "shape": bench.SHAPE,
            "llvm_flags": llvm_flags,
            "codegen_sha256": codegen_sha256,
            "cold_us": cold,
            "warm_us": warm,
            "scratch_bytes": scratch,
            "exact": True,
            **metadata,
        },
    )
    logger.info(
        "%s cold=%.1f µs, warm=%.1f µs, scratch=%d B, exact=True",
        args.out.name,
        cold,
        warm,
        scratch,
    )


if __name__ == "__main__":
    main()
