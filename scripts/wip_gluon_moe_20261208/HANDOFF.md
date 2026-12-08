# Handoff: gfx950 Gluon MoE CoExec + L1 Hazard + `.cg` Fix + `XCD_EXPERT_NMAJOR` + `OptA1` Persistent

**Date:** 2026-12-08  
**Target arch:** `gfx950` (CDNA4 / MI350X, 8 XCDs, 256 CUs, 4 MiB L2/XCD)  
**Original session environment:** Python 3.12, PyTorch `2.11.0+rocm7.13.0`, Triton `3.9.0`.

This document captures all completed work, exact git state across both repositories, verified benchmark/PMC/ATT findings, known pitfalls, and step-by-step instructions to finish the investigation on another `gfx950` machine.

---

## 1. Git Branches & Commits to Transfer

Both repos are clean and committed locally (not pushed yet). Push both branches from the old machine before pulling on the new machine:

```bash
# On the old machine:
git -C /home/jinpli/workspace/home/jinpli/development/aiter_moe \
  push -u lijinpei-amd 2026-12-08-wip-moe-cg-xcd-nmajor

git -C /home/jinpli/workspace/home/jinpli/.local/share/plumbcompiler/l1-hazard-coexec/llvm-project \
  push -u lijinpei-amd 2026-12-07-l1-hazard-coexec
```

### A. `aiter` (`git@github.com:lijinpei-amd/aiter.git`)
- **Branch:** `2026-12-08-wip-moe-cg-xcd-nmajor`
- **Base:** `5d16275b3` (`lijinpei-amd/2026-11-02-gluon-moe-rebase-main`)
- **Commits:**
  1. `3ff50e3df` — `[Gluon][MoE] WIP: drop .cg on many_blocks and add XCD_EXPERT_NMAJOR tile schedule`
     - 19 files (`+471/-80`): Track 3 `.cg` fix (`_many_blocks` + `bm*_many` across `{a4w4,a8w4,a8w8}_gemm{1,2}/DEFAULT.json`) + Track 6 `TileSched.XCD_EXPERT_NMAJOR = 3` / `XCD_EXPERT_NMAJOR_SNAKE = 4` + L2-sized `GROUP_M` caps + docs (`README.md`, `configs/AGENTS.md`, `aiter-ops-triton.instructions.md`) + CPU/GPU/ISA unit tests.
  2. *(HEAD of this branch)* — `[WIP] Add portable combined-stack bench harness and handoff doc`
     - Adds `scripts/wip_gluon_moe_20261208/` (`HANDOFF.md`, `bench_helpers.py`, `persistent_xcd_nmajor.py`, `run_combined.py`, `parse_combined.py`, `run_all.sh`).
     - Drop this commit (`git reset --hard 3ff50e3df`) and split `3ff50e3df` into two separate PRs (PR 1: `.cg` fix / `bm*_many`, PR 2: `XCD_EXPERT_NMAJOR`) before upstreaming per `.github/instructions/aiter-ops-triton.instructions.md`.

### B. `llvm-project` (`git@github.com:lijinpei-amd/llvm-project.git`)
- **Branch:** `2026-12-07-l1-hazard-coexec`
- **Base:** `f27958e05143` (Triton AMDGPU LLVM base: `[AMDGPU] Lower llvm.amdgcn.wave.id without architected SGPRs`, right above `293a85c048f7` AsyncMark Stages)
- **Commits (`f27958e05143..ad54f268ed87`, 6 commits):**
  1. `1b1da65b031f` — `[AMDGPU][MISched] Add L1 data cache capacity hazard recognizer`
  2. `fc8ac53dafdf` — `[AMDGPU][MISched] Integrate L1 cache capacity hazard recognizer with coexec scheduler`
  3. `6dec2feee800` — `[AMDGPU][CoExec] Allow CTRL, SMEM, and TRANS in gfx950 MFMA co-exec windows`
  4. `6d4e9ba463af` — `[AMDGPU][MISched] Handle LDS-DMA and MMO-less loads in L1 hazard recognizer`
  5. `ffaa59dc2cfa` — `[AMDGPU][CoExec] Model 2-slot LD_SCALE + XDL2x issue for gfx950 V_MFMA_SCALE`
  6. `ad54f268ed87` — `[AMDGPU][CoExec] Avoid MFMA slot steals by m0/DMA and model PreRA m0->LDSDMA hazard`

---

## 2. Setting Up on the New Machine

### A. Checkout `aiter` & ensure C++ JIT extensions exist
```bash
git fetch lijinpei-amd
git checkout -b 2026-12-08-wip-moe-cg-xcd-nmajor lijinpei-amd/2026-12-08-wip-moe-cg-xcd-nmajor
```
Verify `aiter/jit/module_{aiter_core,moe_mxfp4_aux,quant}.so` exist (otherwise `_sorted_shuffle_a_scales` silently falls back and `tests/gate.sh` / `tests/run_suite.sh` differ).

### B. Build `libtriton_amd_codegen.so` from `2026-12-07-l1-hazard-coexec`
On the old machine, `libtriton_amd_codegen.so` was built via PlumbCompiler (LLVM Release build with `AMDGPU` target + Triton's `third_party/amd/backend/codegen` pointing `LLVM_DIR` at `llvm-build/lib/cmake/llvm`).

```bash
# 1. Checkout LLVM branch
git fetch lijinpei-amd
git checkout -b 2026-12-07-l1-hazard-coexec lijinpei-amd/2026-12-07-l1-hazard-coexec

# 2. Build LLVM (Release, AMDGPU target)
cmake -G Ninja -S llvm -B ../llvm-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_TARGETS_TO_BUILD="AMDGPU" \
  -DLLVM_ENABLE_ASSERTIONS=ON
ninja -C ../llvm-build

# Optional: run AMDGPU scheduler/hazard lit tests (expect 194/194 runnable pass)
../llvm-build/bin/llvm-lit -sv llvm/test/CodeGen/AMDGPU/*sched* llvm/test/CodeGen/AMDGPU/*hazard*

# 3. Build Triton's libtriton_amd_codegen.so against ../llvm-build
# (or use plumbcompiler rebuild against this LLVM checkout)
cmake -G Ninja -S <triton-src>/third_party/amd/backend/codegen -B ../amd-codegen-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR=$(realpath ../llvm-build/lib/cmake/llvm)
ninja -C ../amd-codegen-build
# Produces: ../amd-codegen-build/libtriton_amd_codegen.so
```

---

## 3. Summary of Completed Investigation & Verified Results

### Track 3 — `.cg` (`sc0 nt`) Cache Policy Fix
- **Root cause:** On MI350X (`gfx950`), `nt` (not `sc0`) throttles L2 read throughput by ~20% (`ATT BW 42.0 -> 34.6 B/c`, `+19–22 us`). Keeping `.cg` unconditionally on GEMM1 hurt high-reuse launches (`M > 4 * block_m * E`).
- **Fix (in `3ff50e3df`):** Added `_many_blocks(routing_data, M)` (`M > 4 * block_m * n_expts_tot`) and `bm{64,128}_many` overlays across all 6 `{a4w4,a8w4,a8w8}_gemm{1,2}/DEFAULT.json` files setting `expert_cache_modifier=""`, `expert_scale_cache_modifier=""`, `result_cache_modifier=".cs"` while preserving `.cg` for `<= 4` M blocks/expert (`bpe <= 4`, where `nt` protects `A` in L2).
- **Measured on `G1_a4w4` (`E=8, bpe=16, BM=64, N=4096, K=4096`):** Warm `138.7 -> 125.4 us` (`-9.6%`) from `.cg` fix alone.

### Track 6 — `TileSched.XCD_EXPERT_NMAJOR` (+ `_SNAKE`)
- **Root cause:** `XCD_GROUP_M` (`GROUP_M=4` on G1) split `bpe=16` experts into 4 slabs and merged cold experts across expert boundaries.
- **Fix (in `3ff50e3df`):** Zero-extra-HBM-load per-expert bijection in `_moe_gemm_body` on `rp = remap_xcd(pid, unpadded_m * grid_n, NUM_XCDS)`. Reuses the exact 4 existing scalar loads (`expt_offs_sum`, `expt_block_pid_map`, `expt_hist`, `expt_offs_raw`). L2-sized `GROUP_M` caps keep `cap * A_tile <= 2 MiB` (half of 4 MiB/XCD L2): `a4w4 BM64 -> 16`, `a4w4 BM128 -> 8`, `a8w4/a8w8 BM64 -> 8`, `a8w4/a8w8 BM128 -> 4` (G1) / `8` (G2).
- **Measured (stock LLVM, bit-exact `max_err = 0`):**
  - `G1_E8` (`E=8, bpe=16, BM=64, N=4096, K=4096`): warm `138.7 -> 105.6 us` (`-23.9%` vs base, `-15.8%` vs `.cg`-fix-only), L2 hit `80.9% -> 92.5%` (read L2 hit `94.2%`), ATT BW `31.1 -> 42.0 B/c`.
  - `G1_E32_skew` (`E=32` skewed): cold `161.0 -> 152.6 us` (`-5.2%`), warm `158.6 -> 131.1 us` (`-17.3%`), L2 hit `60.8% -> 74.4%`.
  - `G2_E32_skew` (`E=32` skewed, `BM=128, K=4096`): warm `201.1 -> 194.5 us` (`-3.3%`, `GROUP_M=8`), L2 hit `72.0% -> 75.3%`.
  - Warning: `GROUP_M=16` on `BM=128, K=4096` (`G2_E128`) overflows 4 MiB/XCD L2 (`+3.1%` warm); keep `GROUP_M=8` for `BM=128`.

### Track 7 — Rebuilt LLVM CoExec + L1 Hazard Recognizer (`ad54f268ed87`)
- **Root causes fixed:**
  1. `Gfx9_Shader_Programming_rev180.docx` (last chapter): gfx950 `V_MFMA_SCALE` consumes an implicit LDS-scale (`LD_SCALE`) issue slot before the `XDL2x` slot -> modeled as 2-slot `LD_SCALE + XDL2x` issue (`ffaa59dc2cfa`).
  2. `s_mov_b32 m0` and LDS-DMA (`buffer_load ... lds`) stole MFMA issue slots and inserted `s_nop`s -> prevented slot steals and modeled PreRA `m0 -> LDSDMA` hazard (`ad54f268ed87`).
- **Verified results (`1slot -> stage4` at `ad54f268ed87`, `amdgpu-l1-hazard,amdgpu-l1-bytes=16,amdgpu-l1-speed=5/4`, all 30/30 GPU runs bit-exact, `scratch=0`, `194/194` lit tests pass):**
  - `G2_a4w4_bm128`: `ds2: 11 -> 0`, `ge2: 22 -> 0`, `dma_then_m0: 14 -> 0`, `m0_nop: 3 -> 0`, VGPR `428 -> 424`; ATT `MedSp 25.2k -> 22.8k`, `Nom% 70.6% -> 76.0%`, `Dil/MFMA +1.56c -> +1.17c`, PMC `130.1 -> 126.5 us`.
  - `G2_a4w4_bm128 DS15`: `ds2: 39 -> 1`, `ge2: 61 -> 2`, `dma_then_m0: 18 -> 0`, `m0_nop: 3 -> 0`, VGPR `436 -> 400` (`-36` VGPRs!), ATT `BW 40.66 -> 42.08 B/c`, `Dil/MFMA +1.82c -> +1.30c`.
  - `G1_a4w4_bm64 (no_cg)`: `ds2: 3 -> 0`, `ge2: 9 -> 0`, `dma_then_m0: 3 -> 0`, `m0_nop: 3 -> 0`, VGPR `292 -> 288`; ATT `MedSp 32.9k -> 28.1k`, `BW 28.66 -> 41.78 B/c`, `MFMA% 27.7% -> 41.8%`, `BLSt% 37.9% -> 16.4%`.
  - `G2_a8w4_bm128` (`BLOCK_K=128, K_UNROLL=6`): `m0_nop: 6 -> 0`, VGPR `460 -> 436`, PMC `130.6 -> 127.1 us`, `XCDkc 257.3 -> 247.6k`. **Open item:** still has `ds2=20, ge2=30, m0=17` (higher DS/DMA density per MFMA at `BLOCK_K=128`) — worth investigating in CoExec next.

### Track 5 — `OptA1` XCD-Strided Persistent Kernel + `noalias` IR Hook
- **Key finding:** Without `noalias`, LLVM conservatively lowers persistent routing loads inside the tile loop to `global_load_dword` + `s_waitcnt vmcnt(0)`. Adding `ptr addrspace(1) noalias` on kernel pointer params keeps all routing loads in SMEM (`s_load_dword`, `gload=0`, `scratch=0`) and eliminates inter-wave CTA launch/teardown stalls while keeping exact XCD-local tile ordering.
- **Combined with Track 6 (`scripts/wip_gluon_moe_20261208/persistent_xcd_nmajor.py`):** `OptA1` already iterates `tile_id = xcd_start + cu_in_xcd; tile_id += CUS_PER_XCD` over `[xcd_start, xcd_end)` (= post-`remap_xcd` `rp`), so `_lookup_tile` directly applies the `XCD_EXPERT_NMAJOR` bijection on `rp = tile_id`.

---

## 4. Current Verification Status & Immediate Next Steps

### What Already Passed on `3ff50e3df`
- **CPU tests:** `846 passed, 0 failed` (`test_moe_gemm_gluon_{config,gemm1_family,safety}.py`).
- **New GPU tests:** `4/4 passed` (`test_gpu_xcd_expert_nmajor_matches_xcd_group_m_on_skewed_experts`) + `1/1 passed` (`test_gemm1_many_blocks_cache_hints`).
- **Interrupted full regression suite (`run_suite.sh cg_xcd 0`):** Reached `68/76` units (`2466 passed, 30 failed, 23 skipped, 0 error`) before a server restart stopped the task. All 30 failures seen were pre-existing:
  - 4 in `test_moe_gemm_gluon_a8_scales.py::test_independent_scale_slots[register-k1024-*]` (present in baseline `data/baseline/suite_base`).
  - 26 in `test_moe_gemm_gluon_scale_layout.py` (`assert layout.scale_packed_ok(0)` failed because Triton 3.9.0 in that venv lacked `gl.amd.cdna4.mfma_scaled_packed`).

### Step 1: Finish the Full Regression Suite on `3ff50e3df`
Wrap in `gpu-lock.sh` (or pick dedicated idle GPU(s) on the new machine):

```bash
cd <aiter_repo>
export PY=/path/to/venv/bin/python
export TRITON_HIP_DS_AGPR_LLC=""

# Run full 3158-test correctness suite (pass 1+ HIP GPU ordinals, e.g. "0" or "0 1 2 3")
bash aiter/ops/triton/_gluon_kernels/gfx950/moe/tests/run_suite.sh cg_xcd 0

# Compare against repo baseline (note: data/baseline/suite_base is legacy Nov-23;
# check for zero new failures outside known scale_prep/a8_scales/triton-packed-scale mismatches)
"$PY" aiter/ops/triton/_gluon_kernels/gfx950/moe/tests/compare_suite.py \
  aiter/ops/triton/_gluon_kernels/gfx950/moe/data/baseline/suite_base cg_xcd

# Also run T2b/T2c determinism SHAs & correctness check:
"$PY" aiter/ops/triton/_gluon_kernels/gfx950/moe/tests/gemm1_check.py \
  --correctness --quick --gpu 0 --job bench_out/gluon_moe_regression/tmp_cg_xcd
```

*(Note: `data/baseline/gate/` in the repo was recorded at an older commit `96a384028`, so `gate.sh` diffs against it reflect earlier `num_k_slots` / `B_NUM_BUFFER` changes. To run a clean T0/T0b/T2d diff for our commit alone, record `gate.sh baseline` on `5d16275b3` first, then run `gate.sh cg_xcd --full` on `3ff50e3df`.)*

### Step 2: Run the End-to-End Combined-Stack Suite (Part 2)
This tests the full incremental ablation ladder (`S0_stock_base` -> `S1_cg_fix` -> `S2_cg_xcd` -> `S3_llvm_coexec` -> `S4_add_ds15` -> `S5_full_opta1` + `S5b_opta1_ds0`) on **`G1_a4w4`** (`E=8, bpe=16, BM=64, N=4096, K=4096`), **`G2_a4w4`** (`E=8, bpe=8, BM=128, N=7168, K=2048`), and **`G2_a8w4`** (`E=8, bpe=8, BM=128, N=7168, K=2048`), verifying bit-exact output (`max_err == 0`) against `S0_stock_base`, plus 2 alternating timing rounds (warm + cold), PMC counters, and ATT traces:

```bash
cd <aiter_repo>
unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
PY=/path/to/venv/bin/python \
REBUILT_LLVM=/path/to/amd-codegen-build/libtriton_amd_codegen.so \
OUT="$PWD/bench_out/wip_combined_stack_20261208" \
  bash <path/to/gpu-lock.sh> bash scripts/wip_gluon_moe_20261208/run_all.sh
```

To run a single quick smoke test before the full suite (~30s):
```bash
PY=/path/to/venv/bin/python \
  "$PY" scripts/wip_gluon_moe_20261208/run_combined.py \
  --case G1_a4w4 --step S5_full_opta1 --mode bench \
  --rebuilt-llvm /path/to/libtriton_amd_codegen.so \
  --cache-dir /tmp/smoke_s5
```

### Step 3: Follow-Up Investigations After Part 2 Numbers
1. **Compare `S5_full_opta1` (`DS15`) vs `S5b_opta1_ds0` (`DS0`)** across all 3 shapes to see whether `DS_READ_IN_MFMA=15` helps or hurts once combined with `ad54f268ed87` + `OptA1`.
2. **Audit `G2_a8w4` (`BLOCK_K=128, K_UNROLL=6`) remaining CoExec dilators** (`ds2=20, ge2=30, m0=17` in `ad54f268ed87`) — inspect the compiled `.amdgcn` from `OUT/cache/G2_a8w4_S3_llvm_coexec/` to see why `BLOCK_K=128` still packs multiple DS-reads / `DMA+M0` between MFMAs.
3. **Productionize `OptA1` persistent + `noalias`** (if `S5`/`S5b` wins cleanly across warm & cold): replace the `make_llir` regex monkey-patch with proper Gluon/Triton pointer `noalias` attributes, and decide gating criteria (`total_tiles >= 2 * NUM_SMS`, non-`HALF_M_TILE` or half-tile-aware).
4. **Upstream PR split:**
   - PR 1 (`aiter`): `.cg` fix (`_many_blocks` + `bm*_many` cache modifiers).
   - PR 2 (`aiter`): `TileSched.XCD_EXPERT_NMAJOR` / `XCD_EXPERT_NMAJOR_SNAKE` + `bm*_many` schedule tuning.
   - Upstream LLVM PR(s) from `2026-12-07-l1-hazard-coexec` (`1b1da65b031f..ad54f268ed87`).

---

## 5. Known Pitfalls (Do Not Re-Hit)

1. **Triton `get_llvm_flags` leading-dash silent ignore:**
   `triton.backends.amd.compiler.get_llvm_flags(options)` requires bare flag names **WITHOUT leading `-`** (e.g., `"amdgpu-l1-hazard"`, `"amdgpu-l1-bytes=16"`, `"amdgpu-l1-speed=5/4"`). Passing `"-amdgpu-l1-hazard"` is silently ignored! Always `.lstrip("-")` and verify ASM differs from non-L1HR.
2. **FP8 NaN from random `uint8`:**
   Always generate synthetic quantized payloads with `torch.randint(0, 120, ...)` (never `0..255`) so FP8 `0x7F` NaN never appears.
3. **MI350X (`gfx950`) PMC counter rules:**
   - Keep `<= 4` `TCP_*` counters per `rocprofv3 --pmc` pass.
   - Divide `GRBM_GUI_ACTIVE` by `8` (8 XCDs) for per-XCD cycles and SCLK (`GHz`).
   - Check `TCP_TOTAL_READ_sum / SQ_INSTS_VMEM_RD > 32` -> `16 B/req` (else `64 B/req`).
4. **Always lock GPUs on shared machines:**
   `unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES` before calling `gpu-lock.sh`.
5. **ATT parsing for persistent kernels:**
   `parse_combined.py` automatically detects persistent waves (`mfma_rep >= 12`) and segments by epilogue `buffer_store` clusters to measure steady-state tile #2 apples-to-apples against single-tile non-persistent waves.
