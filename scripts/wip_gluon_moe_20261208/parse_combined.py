#!/usr/bin/env python3
"""Parse end-to-end combined stack benchmarks, PMC counters, and ATT traces."""

import csv
import glob
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

OUT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OUT", "/tmp/gluon_moe_combined_stack")

CASES = ["G1_a4w4", "G2_a4w4", "G2_a8w4"]
STEPS = [
    "S0_stock_base",
    "S1_cg_fix",
    "S2_cg_xcd",
    "S3_llvm_coexec",
    "S4_add_ds15",
    "S5_full_opta1",
    "S5b_opta1_ds0",
]
PROF_STEPS = [
    "S0_stock_base",
    "S2_cg_xcd",
    "S3_llvm_coexec",
    "S4_add_ds15",
    "S5_full_opta1",
    "S5b_opta1_ds0",
]


def load_json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def parse_pmc(key):
    csvs = glob.glob(os.path.join(OUT, "pmc", key, "**", "*counter_collection.csv"), recursive=True)
    if not csvs:
        return None
    by_disp = defaultdict(dict)
    dur_ns = {}
    with open(csvs[0]) as f:
        for row in csv.DictReader(f):
            kn = row.get("Kernel_Name", "")
            if "moe_gluon" not in kn:
                continue
            did = row["Dispatch_Id"]
            by_disp[did][row["Counter_Name"]] = float(row["Counter_Value"])
            if "Start_Timestamp" in row and "End_Timestamp" in row:
                dur_ns[did] = float(row["End_Timestamp"]) - float(row["Start_Timestamp"])
    dids = sorted(by_disp.keys(), key=int)
    if not dids:
        return None
    if len(dids) >= 3:
        dids = dids[1:]
    dids.sort(key=lambda x: by_disp[x].get("GRBM_GUI_ACTIVE", 0))
    pick = dids[len(dids) // 2]
    d = by_disp[pick]
    ns = dur_ns.get(pick, 0.0)
    grbm = d.get("GRBM_GUI_ACTIVE", 1.0)
    xcd_cyc = grbm / 8.0
    sclk = (xcd_cyc / ns) if ns > 0 else 0.0
    tcp_rd = d.get("TCP_TOTAL_READ_sum", 0.0)
    vmem_rd = max(1.0, d.get("SQ_INSTS_VMEM_RD", 1.0))
    b_per_req = 16.0 if (tcp_rd / vmem_rd) > 32.0 else 64.0
    tcc_hit = d.get("TCC_HIT_sum", 0.0)
    tcc_miss = d.get("TCC_MISS_sum", 0.0)
    pend = d.get("TCP_PENDING_STALL_CYCLES_sum", 0.0)
    waves = d.get("SQ_WAVES", 0.0)
    return {
        "us": ns / 1e3,
        "xcd_kc": xcd_cyc / 1e3,
        "sclk_ghz": sclk,
        "vl1d_b_c": (tcp_rd * b_per_req) / (256.0 * xcd_cyc) if xcd_cyc > 0 else 0.0,
        "l2hit_pct": 100.0 * tcc_hit / max(1.0, tcc_hit + tcc_miss),
        "pend_pct": 100.0 * pend / (256.0 * xcd_cyc) if xcd_cyc > 0 else 0.0,
        "waves": int(waves),
    }


def classify(op_str):
    s = op_str.strip()
    if s.startswith("buffer_load_dwordx4"):
        return "BL4_LDS" if " lds" in s else "BL4_REG"
    if s.startswith("buffer_load_dword "):
        return "BL1_LDS" if " lds" in s else "BL1_REG"
    if s.startswith("buffer_load"):
        return "BL_OTH"
    if s.startswith("v_mfma"):
        return "MFMA"
    if s.startswith("ds_read"):
        return "DS_RD"
    if s.startswith("s_waitcnt"):
        return "WAIT"
    if s.startswith("s_barrier"):
        return "BAR"
    return "OTH"


def bl_bytes(op_str):
    if op_str.startswith("buffer_load_dwordx4"):
        return 1024
    if op_str.startswith("buffer_load_dwordx2"):
        return 512
    if op_str.startswith("buffer_load_dword "):
        return 256
    return 0


def parse_att(key, is_a8w4: bool):
    ui_dirs = glob.glob(os.path.join(OUT, "att", key, "**", "ui_output_*"), recursive=True)
    if not ui_dirs:
        return None
    ui = sorted(ui_dirs)[-1]
    code = json.load(open(os.path.join(ui, "code.json")))["code"]
    isa = {row[2]: row[0] for row in code}
    waves = []
    for wf in sorted(glob.glob(os.path.join(ui, "se*_sm*_sl*_wv*.json"))):
        d = json.load(open(wf))["wave"]
        ins = d["instructions"]
        if not ins:
            continue
        t0, t1 = ins[0][0], ins[-1][0] + ins[-1][3]
        if t1 - t0 > 1000:
            waves.append((t0, t1, os.path.basename(wf), ins))
    if not waves:
        return None
    waves.sort()
    ref0, ref1 = waves[0][0], waves[0][1]
    cohort = [w for w in waves if min(w[1], ref1) - max(w[0], ref0) > 0.5 * (ref1 - ref0)]

    cnts0 = Counter(r[4] for r in cohort[0][3])
    mfma_rep = max((n for c, n in cnts0.items() if isa.get(c, "").startswith("v_mfma")), default=0)
    is_persist = mfma_rep >= 12

    if not is_persist:
        bl_starts, bl_ends = [], []
        for _, _, _, ins in cohort:
            bls = [r[0] for r in ins if isa.get(r[4], "").startswith("buffer_load")]
            if bls:
                bl_starts.append(bls[0])
                bl_ends.append(bls[-1])
        if not bl_starts:
            return None
        g0, g1 = max(bl_starts), min(bl_ends)
        span = g1 - g0
        win_lo, win_hi = g0 + 0.20 * span, g0 + 0.80 * span
        tile_span_kc = statistics.median([w[1] - w[0] for w in cohort]) / 1e3
    else:
        tile_bounds = []
        for _, _, _, ins in cohort:
            st_times = [r[0] for r in ins if isa.get(r[4], "").startswith("buffer_store")]
            clusters = []
            for st in st_times:
                if not clusters or st - clusters[-1][1] > 4000:
                    clusters.append([st, st])
                else:
                    clusters[-1][1] = st
            if len(clusters) >= 3:
                tile_bounds.append((clusters[1][1], clusters[2][0]))
        if tile_bounds:
            g0 = max(b[0] for b in tile_bounds)
            g1 = min(b[1] for b in tile_bounds)
            span = max(1.0, g1 - g0)
            win_lo, win_hi = g0 + 0.20 * span, g0 + 0.80 * span
            tile_span_kc = statistics.median([b[1] - b[0] for b in tile_bounds]) / 1e3
        else:
            win_lo, win_hi = ref0 + 0.20 * (ref1 - ref0), ref0 + 0.80 * (ref1 - ref0)
            tile_span_kc = (ref1 - ref0) / 1e3

    win_cyc = max(1.0, win_hi - win_lo)

    cat_cyc = Counter()
    cat_stl = Counter()
    tot_bytes = 0
    mfma_gaps = Counter()
    mfma_dilat_cyc = 0
    mfma_pairs = 0
    nominal = 32 if is_a8w4 else 16

    for _, _, _, ins in cohort:
        prev_mfma_iss = None
        had_bar_or_wait = False
        for idx, rec in enumerate(ins):
            t, typ, stl, dur, cidx = rec
            op = isa.get(cidx, "")
            cls = classify(op)
            iss = t + stl
            delta = (ins[idx + 1][0] - t) if idx + 1 < len(ins) else dur
            if win_lo <= iss < win_hi:
                cat_cyc[cls] += delta
                cat_stl[cls] += stl
                if cls.startswith("BL"):
                    tot_bytes += bl_bytes(op)
                if cls in ("BAR", "WAIT"):
                    had_bar_or_wait = True
                if cls == "MFMA":
                    if prev_mfma_iss is not None and not had_bar_or_wait:
                        dt = iss - prev_mfma_iss
                        if nominal <= dt <= nominal + 32:
                            mfma_gaps[dt] += 1
                            mfma_pairs += 1
                            if dt > nominal:
                                mfma_dilat_cyc += dt - nominal
                    prev_mfma_iss = iss
                    had_bar_or_wait = False

    tot_wc = sum(cat_cyc.values()) or 1
    bl_stl = sum(cat_stl[k] for k in ("BL4_LDS", "BL4_REG", "BL1_LDS", "BL1_REG", "BL_OTH"))
    return {
        "nw": len(cohort),
        "med_span_kc": tile_span_kc,
        "wave_span_kc": statistics.median([w[1] - w[0] for w in cohort]) / 1e3,
        "bw": tot_bytes / win_cyc,
        "mfma_pct": 100.0 * cat_cyc["MFMA"] / tot_wc,
        "blst_pct": 100.0 * bl_stl / tot_wc,
        "ds_pct": 100.0 * cat_cyc["DS_RD"] / tot_wc,
        "wait_pct": 100.0 * cat_cyc["WAIT"] / tot_wc,
        "bar_pct": 100.0 * cat_cyc["BAR"] / tot_wc,
        "mfma_nom_pct": 100.0 * mfma_gaps.get(nominal, 0) / max(1, mfma_pairs),
        "mfma_avg_dilat": mfma_dilat_cyc / max(1, mfma_pairs),
    }


def main():
    summary = {"bench": {}, "pmc_att": {}}
    print("=== END-TO-END COMBINED STACK: WALL-CLOCK & STATIC ASM (R1+R2 alternating) ===")
    for case in CASES:
        print(f"\n--- {case} ---")
        hdr = (
            f"{'Step':16s} | {'Warm(us)':>8s} {'vsS0':>7s} | {'Cold(us)':>8s} {'vsS0':>7s} | "
            f"{'R1/R2 W':>13s} | {'VGPR':>4s} {'Scr':>3s} {'gld':>3s} {'ds2':>3s} {'ge2':>3s} {'m0':>2s} | {'Exact':>5s}"
        )
        print(hdr)
        print("-" * len(hdr))
        summary["bench"][case] = {}
        base_w = base_c = None
        for step in STEPS:
            r1 = load_json(os.path.join(OUT, "results", f"{case}_{step}_r1.json"))
            r2 = load_json(os.path.join(OUT, "results", f"{case}_{step}_r2.json"))
            if not r1:
                continue
            w = statistics.mean([x["warm_us"] for x in (r1, r2) if x])
            c = statistics.mean([x["cold_us"] for x in (r1, r2) if x])
            if base_w is None:
                base_w, base_c = w, c
            dw = 100.0 * (w - base_w) / base_w
            dc = 100.0 * (c - base_c) / base_c
            a = r1["asm_stats"]
            ex = r1["exact"] and (r2["exact"] if r2 else True)
            r12 = f"{r1['warm_us']:.1f}/{r2['warm_us']:.1f}" if r2 else f"{r1['warm_us']:.1f}"
            print(
                f"{step:16s} | {w:8.2f} {dw:+6.2f}% | {c:8.2f} {dc:+6.2f}% | "
                f"{r12:>13s} | {a.get('vgpr',-1):4d} {a.get('scratch',-1):3d} {a.get('gload',-1):3d} "
                f"{a.get('ds_pairs',-1):3d} {a.get('non_salu_ge2',-1):3d} {a.get('dma_then_m0',-1):2d} | "
                f"{'OK' if ex else 'FAIL':>5s}"
            )
            summary["bench"][case][step] = {
                "warm_us": w,
                "cold_us": c,
                "delta_warm_pct": dw,
                "delta_cold_pct": dc,
                "r1_warm_us": r1["warm_us"],
                "r2_warm_us": r2["warm_us"] if r2 else None,
                "exact": ex,
                "asm": a,
            }

    print("\n=== PMC + ATT BREAKDOWN ===")
    hdr2 = (
        f"{'Case/Step':25s} | {'PMC us':>6s} {'XCDkc':>6s} {'SCLK':>5s} {'vL1D':>5s} {'L2H%':>5s} {'Pnd%':>5s} {'Waves':>5s} || "
        f"{'MedSp':>6s} {'K B/c':>5s} {'MFMA%':>5s} {'BLSt%':>5s} {'DS%':>5s} {'Wt%':>5s} {'Nom%':>5s} {'Dil/M':>5s}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for case in CASES:
        is_a8w4 = "a8w4" in case
        for step in PROF_STEPS:
            key = f"{case}_{step}"
            p = parse_pmc(key)
            a = parse_att(key, is_a8w4)
            summary["pmc_att"][key] = {"pmc": p, "att": a}
            ps = (
                f"{p['us']:6.1f} {p['xcd_kc']:6.1f} {p['sclk_ghz']:5.2f} "
                f"{p['vl1d_b_c']:5.2f} {p['l2hit_pct']:5.1f} {p['pend_pct']:5.1f} {p['waves']:5d}"
                if p else "  -      -     -     -     -     -     -"
            )
            as_ = (
                f"{a['med_span_kc']:5.1f}k {a['bw']:5.2f} {a['mfma_pct']:5.1f} {a['blst_pct']:5.1f} "
                f"{a['ds_pct']:5.1f} {a['wait_pct']:5.1f} {a['mfma_nom_pct']:5.1f} {a['mfma_avg_dilat']:+5.2f}"
                if a else "MISSING"
            )
            print(f"{key:25s} | {ps} || {as_}")
        print("-" * len(hdr2))

    with open(os.path.join(OUT, "combined_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {os.path.join(OUT, 'combined_summary.json')}")


if __name__ == "__main__":
    main()
