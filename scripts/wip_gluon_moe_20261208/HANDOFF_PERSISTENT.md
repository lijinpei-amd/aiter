# Handoff: Productionizing Persistent Gluon MoE Kernels (`noalias` + `OptA1` + `OptB1`)

- **Date:** 2026-12-08
- **Target arch:** `gfx950` (CDNA4 / MI350X / MI355X, 8 XCDs, 256 CUs, 4 MiB L2/XCD)
- **Scope:** Implement and productionize the **3 persistence-dependent optimizations** on top of the already-working `.cg` fix, `TileSched.XCD_EXPERT_NMAJOR`, and rebased LLVM CoExec + L1 hazard stack:

1. **Production `noalias` / `!invariant.load` lowering** (eliminate the `HIPBackend.make_llir` regex monkeypatch so persistent routing loads stay in SMEM).
2. **Production `OptA1` XCD-strided persistent kernel** inside `aiter/ops/triton/_gluon_kernels/gfx950/moe/` and `aiter/ops/triton/moe/moe_op_gemm_gluon.py`.
3. **`OptB1` cross-tile LDS-only prefetch** combined with `OptA1` + `XCD_EXPERT_NMAJOR` + LLVM `e0718cb1affa` (primarily targeting memory-bound `G1_a4w4`).

All 6 remaining non-persistent optimizations (K-serpentine, G2 epilogue store interleaving / barrier reduction, G1 post-K `vmcnt(3)` drain, Split-K/Stream-K, CoExec/L1HR config wiring, `G2_a8w4` 32c MFMA `dma_then_m0`) are out of scope for this handoff.

---

## 1. Starting Git State & Environment Setup

### Repositories & Branches (pushed to `lijinpei-amd`)
1. **`aiter`** (`git@github.com:lijinpei-amd/aiter.git`)
   - **Branch:** `2026-12-08-wip-moe-cg-xcd-nmajor` (base: `5d16275b3`)
   - Already contains:
     - `3ff50e3df`: Track 3 `.cg` fix (`_many_blocks` + `bm*_many` overlays) + Track 6 `TileSched.XCD_EXPERT_NMAJOR` / `XCD_EXPERT_NMAJOR_SNAKE` + L2-sized `GROUP_M` caps + unit tests.
     - `scripts/wip_gluon_moe_20261208/`:
       - `persistent_xcd_nmajor.py` — working, bit-exact `OptA1` + `XCD_EXPERT_NMAJOR` prototype.
       - `persistent_optb1_ref.py` — working, bit-exact Track-5 prototype containing `OptB1` (`PERSIST_MODE == 4`, currently using `XCD_GROUP_M` `pid_grid`).
       - `run_combined.py`, `parse_combined.py`, `bench_helpers.py`, `run_all.sh` — combined-stack benchmark / PMC / ATT harness.
       - `HANDOFF.md` — earlier general handoff (pre-LLVM-rebase).
2. **`llvm-project`** (`git@github.com:lijinpei-amd/llvm-project.git`)
   - **Branch:** `2026-12-08-l1-hazard-coexec` @ `e0718cb1affa` (10 commits cleanly rebased onto `origin/main` `fbbe79f3de08`).
   - **PR link:** https://github.com/lijinpei-amd/llvm-project/pull/new/2026-12-08-l1-hazard-coexec
   - Note: commit `e0718cb1affa` calibrates gfx950 L1 hazard defaults (`bytes=16`, `speed=5/4` built-in, pure stores skipped), so **`-amdgpu-l1-hazard` alone** is sufficient (no manual `amdgpu-l1-bytes`/`amdgpu-l1-speed` flags needed).

### Machine Setup
```bash
# 1. Checkout aiter WIP branch
git fetch lijinpei-amd
git checkout -b 2026-12-08-wip-moe-cg-xcd-nmajor lijinpei-amd/2026-12-08-wip-moe-cg-xcd-nmajor
# Ensure C++ JIT extensions exist: aiter/jit/module_{aiter_core,moe_mxfp4_aux,quant}.so
# (without them, _sorted_shuffle_a_scales silently falls back and tests/gate.sh diverges).

# 2. Checkout and build LLVM + libtriton_amd_codegen.so
git fetch lijinpei-amd
git checkout -b 2026-12-08-l1-hazard-coexec lijinpei-amd/2026-12-08-l1-hazard-coexec
cmake -G Ninja -S llvm -B ../llvm-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_TARGETS_TO_BUILD="AMDGPU" \
  -DLLVM_ENABLE_ASSERTIONS=ON
ninja -C ../llvm-build llc AMDGPUTests FileCheck count not llvm-config

cmake -G Ninja -S <triton-src>/third_party/amd/backend/codegen -B ../amd-codegen-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR=$(realpath ../llvm-build/lib/cmake/llvm)
ninja -C ../amd-codegen-build
# Pass ../amd-codegen-build/libtriton_amd_codegen.so via TRITON_AMD_CODEGEN_PATH
# (or --rebuilt-llvm in scripts/wip_gluon_moe_20261208/run_combined.py).
```

### Mandatory Folder Rules to Read Before Editing Production Code
Read these files in `aiter/ops/triton/_gluon_kernels/gfx950/moe/`:
- `AGENTS.md` and `agents/ARCHITECTURE.md` (strict acyclic module dependency order: `_lang` → `_types` → `_quant` / `_packed_scale` → `_config` → `_layout` → `_schedule` → `_validate` → `_lds` / `_epilogue` / `_mfma` → `_pipeline` → `moe_gemm` → `_entry`).
- `agents/CODING_STYLE.md`, `agents/CONCEPTS.md`, `agents/LAYOUT.md`, `agents/PIPELINE.md`.
- `agents/REGRESSION_TESTS.md` (required gate/suite checks).
- `.github/instructions/aiter-ops-triton.instructions.md`.

---

## 2. Verified Baseline & Reference Numbers (GPU 0, `gfx950`, 256 CUs)

All shapes: `M = 8192` (`T = 1024, topk = 8, E = 8, many_blocks = True`), bit-exact `max_diff = 0`, `scratch = 0`:
- `G1_a4w4`: Stage 1, `BM=64, bpe=16, N=4096, K=4096`
- `G2_a4w4`: Stage 2, `BM=128, bpe=8, N=7168, K=2048`
- `G2_a8w4`: Stage 2, `BM=128, bpe=8, N=7168, K=2048`

### A. Combined Stack with Rebased LLVM `e0718cb1affa` (`run_combined.py`)
| Case | Step | Warm (us) | Cold (us) | PMC (us)¹ | XCD (kc) | Whole-kernel vL1D Read (B/c/CU) |
|---|---|---:|---:|---:|---:|---:|
| **`G1_a4w4`** | `S0_stock_base` | 166.74 | 154.30 | 146.0 | 296.4 | 20.23 (41.1 GB/s/CU) |
| | `S3_final` (non-persistent) | 137.44 (-17.6%) | 168.24 | 115.1 (-21.2%) | 224.7 (-24.2%) | 26.68 (52.1 GB/s/CU) |
| | **`S5_final` (`+ OptA1`)** | **134.72 (-19.2%)** | **159.04** | **104.4 (-28.5%)** | **211.7 (-28.6%)** | **28.33 (57.4 GB/s/CU)** |
| **`G2_a4w4`** | `S0_stock_base` | 123.40 | 125.48 | 97.3 | 197.7 | 15.99 (32.5 GB/s/CU) |
| | `S3_final` (non-persistent) | **108.40 (-12.2%)** | **118.64 (-5.5%)** | 143.4² | 286.9² | 11.02² (warm: 29.2 GB/s/CU) |
| | **`S5_final` (`+ OptA1`)** | 119.12 (-3.5%) | 122.80 (-2.1%) | **94.5 (-2.9%)** | **189.2 (-4.3%)** | **16.71 (33.5 GB/s/CU)** |
| **`G2_a8w4`** | `S0_stock_base` | 165.82 | 166.04 | 131.5 | 261.8 | 16.01 (31.9 GB/s/CU) |
| | `S3_final` (non-persistent) | **163.00 (-1.7%)** | **156.28 (-5.9%)** | 141.6 | 265.3 | 15.80 (29.6 GB/s/CU) |
| | `S5b_final` (`+ OptA1, DS0`) | 168.24 (+1.5%) | 164.40 (-1.0%) | 133.2 (+1.3%) | 262.6 (+0.3%) | 15.97 (31.5 GB/s/CU) |

¹ *3rd (warmest) MoE dispatch in `rocprofv3` PMC capture.*

² *`G2_a4w4 S3_final` suffers a 256-CU lockstep epilogue-store convoy after a full GPU sync; `S5_final` persistent removes this convoy.*

### B. Earlier Track-5 `OptB1` vs. `OptA1` Prototype Results (Stock LLVM + `XCD_GROUP_M` + `noalias`)
| Shape | `OptA1` Warm / Cold vs. Base | `OptB1` Warm / Cold vs. Base | ATT `PostSt → Next MFMA` (Base → OptA1 → OptB1) |
|---|---:|---:|---:|
| **`G1_even` (`.cg`)** | -1.96% / -5.11% | -1.17% / **-5.91%** | 4,852c → 3,184c (-34%) → **1,349c (-72%)** |
| **`G1_even_nocg`** | -4.72% / -5.60% | **-4.78% / -7.74%** | (same ~72% drop, 0 SCLK droop) |
| **`G2_even` (`K=4096`)** | **-4.92% / -2.02%** | -2.02% / -0.24% | 5,805c → 4,500c → 3,046c (-48%) |
| **`G1_bpe5` (2.5w uneven)** | +0.40% / +0.93% | **-1.80% / -4.86%** | — |
| **`G2_bpe7` (6.12w uneven)** | +0.21% / -1.59% | -1.52% / +0.64% | — |

---

## 3. Workstream 1 — Production `noalias` / `!invariant.load` Lowering

### Why This Is Mandatory Before Anything Else
In a persistent tile loop, tile `t`'s epilogue executes `buffer_store` to `res_ptr` (`ptr addrspace(1)`) on a backedge that feeds tile `t+1`'s routing loads (`rt.expt_block_pid_map`, `rt.expt_hist`, `rt.expt_offs_raw`). Triton emits `readonly` on input pointers **without `noalias`**, so LLVM's AMDGPU backend conservatively assumes `res_ptr` may alias the routing tables and demotes all 3 scalar `s_load_dword`s into `global_load_dword` + `s_waitcnt vmcnt(0)`.

- **Measured penalty without `noalias`:** `+2% to +6%` slowdown (erased all `OptA1` gains: `G2_even` swung from `-4.92%` to `+1.02%`, `G1_even_nocg` from `-4.72%` to `0.00%`).
- **Current prototype hack (`run_combined.py` lines 230–246):**
  ```python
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
      return re.sub(r"define amdgpu_kernel void @[^\{]+", add_noalias, llir, count=1)
  ```

### Production Implementation Paths (Choose Based on Triton Repo Access)
1. **Preferred (Triton PR):** Emit `noalias` on non-aliasing kernel `ptr addrspace(1)` arguments (or `!invariant.load` on marked/const loads) **before `llvm.optimize_module(...)`** in `triton/backends/amd/compiler.py::HIPBackend.make_llir` (right next to `amd.set_all_fn_arg_inreg(kernel_fn)` — or via MLIR `llvm.noalias` argument attributes in `ttgpuir-to-llvmir`, or an opt-in compile option like `llvm_arg_noalias` analogous to `options.llvm_fn_attrs`). Running before `llvm.optimize_module` is strictly better than post-`make_llir` regex patching because O3 LICM/GVN/AA also benefit.
   - **Safety check:** Only mark pointer args `noalias` when the host wrapper guarantees disjoint input/output/routing buffers (already true for `moe_gemm_gluon`: `a`, `a_scale`, `b`, `b_scale`, `res`, `res_scale`, `rt_*`, `bias`, `x_static_scale` are distinct allocations; assert `y.data_ptr() != x.data_ptr()` if needed).
2. **Alternative (`!invariant.load` or scalar load intrinsic inside `aiter` if Triton cannot be modified):** Check whether your Triton build exposes an invariant-load flag on `gl.load` / `tl.load` or an `llvm_fn_attrs` / compile-option hook. Do **not** ship a global monkeypatch of `HIPBackend.make_llir` in production `aiter`.

### Verification Gate for Workstream 1
Inspect compiled `.amdgcn` of the persistent kernel:
- `len(re.findall(r"\bglobal_load_dword", asm)) == 0` (all 3 routing loads inside the tile loop lower to `s_load_dword`).
- `.amdhsa_private_segment_fixed_size == 0` (`scratch == 0`).

---

## 4. Workstream 2 — Production `OptA1` XCD-Strided Persistent Kernel

### Core Algorithm (Reference: `scripts/wip_gluon_moe_20261208/persistent_xcd_nmajor.py`)
1. Launch exactly `NUM_SMS` CTAs (`cta_id = gl.program_id(0)`).
2. Hoist once per CTA:
   - `unpadded_m = gl.load(rt.expt_offs_sum)`
   - `total_tiles = unpadded_m * grid_n`
   - `_xcd, cu_in_xcd, xcd_start, xcd_end = _xcd_range(cta_id, total_tiles, NUM_XCDS)`
   - `_xcd_range` reproduces `remap_xcd` exactly, giving each XCD its contiguous `[xcd_start, xcd_end)` slice of real tiles (zero padded CTAs ever run).
3. Stride by `CUS_PER_XCD = NUM_SMS // NUM_XCDS` (32 on MI350X/MI355X):
   ```python
   tile_id = xcd_start + cu_in_xcd
   first = True
   while tile_id < xcd_end:
       if not first:
           gl.barrier()  # ensure previous tile's LDS/epilogue reads complete across warps before next tile reuses LDS
       pid_m, pid_n, expt_id, block_id, M_e, start_m = _lookup_tile(
           tile_id, unpadded_m, grid_n, rt, tuning_cfg
       )
       # run tile ...
       first = False
       tile_id += CUS_PER_XCD
   ```
   - Striding by `CUS_PER_XCD` preserves exact 32-CU XCD lockstep weight reuse in the 4 MiB L2 (`L2Hit%` stays at `92.0%` on `G1_a4w4` and `82.6%` on `G2_a4w4`).

### Production Gaps the Prototype Did NOT Solve (Must Implement)
1. **Architecture & Clean Decomposition (`agents/ARCHITECTURE.md`):**
   - Factor `_lookup_tile` in `moe_gemm.py` so both non-persistent `_moe_gemm_body` and persistent `_moe_gemm_persistent_body` share the exact same `XCD_EXPERT_NMAJOR` / `XCD_EXPERT_NMAJOR_SNAKE` / `XCD_GROUP_M` mapping with zero duplicated math.
   - Keep the **non-persistent path 100% codegen-identical** (verify with `tests/gate.sh` T2d ASM hash when persistent is disabled!).
   - Decide whether persistent mode is a `KernelTuningConfig` field (e.g., `PERSISTENT: bool = False` or `PersistMode(IntEnum)` in `_types.py` / `_config.py`) plus `NUM_SMS: gl.constexpr` on `_entry.py`. Check `tests/layout_fields.py` (T0b) and `scripts/gluon_moe_sched_dump.py` (T0) — adding a field to `TuningSpec`/`KernelTuningConfig` requires updating config tests (`test_moe_gemm_gluon_config.py`). Keeping `PERSISTENT` / `NUM_SMS` cleanly defaulted so existing configs don't break is critical.
2. **`HALF_M_TILE` Handling (`moe_gemm.py` lines 200–255):**
   - The prototype omits `half_cfg`/`half_layout` and `N_PASSES > 1`.
   - In production, inside the persistent `while tile_id < xcd_end:` loop, a short M-block (`M_e - block_id * tuning_cfg.BLOCK_M <= half_cfg.BLOCK_M`) must **NOT** `return` (that would drop all remaining tiles assigned to the CTA!); it must run `_moe_gemm_tile(..., half_cfg, half_layout, ...)` in an `if / else` branch and continue the loop.
   - **Watch register/LDS pressure:** compiling both `half_cfg` and `tuning_cfg` inside a loop may increase peak VGPRs or scratch vs. early-return non-persistent. Verify `scratch == 0` and no VGPR cliff on `a8w4 dsv4-pro T=4096` (the `HALF_M_TILE` cell); if it hurts register pressure, gate persistent **off** whenever `half_cfg is not None` (which only triggers on low-M/expert launches anyway).
3. **`NUM_SMS` Device Query & Divisibility:**
   - Do **not** hardcode `256`. Query `torch.cuda.get_device_properties(x.device).multi_processor_count` (cached per device ordinal in `moe_op_gemm_gluon.py`).
   - Require `num_sms % tuning_cfg.NUM_XCDS == 0` (fall back to non-persistent otherwise).
4. **Defensive `expt_data == -1` Guard & Empty Experts:**
   - Inside `[0, unpadded_m * grid_n)`, every real block should have `expt_data != -1`. Still test with skewed routing and zero-token experts (`E=32`, some experts with `M_e == 0`), and guard with `if expt_data != -1:` (skip tile, do **not** `return`).
5. **Host Launch Wrapper (`moe_op_gemm_gluon.py` lines 1403–1453):**
   - Pass `grid_x = num_sms` (not `grid_m * grid_n`) when persistent is selected.
   - Ensure `_fast_launch` / `_fast_launch_memoise` keys distinguish persistent vs. non-persistent launches and include `num_sms`.
   - **Never add a host-device sync** (`token_offs_pad[-1].item()` is forbidden on the hot path).
6. **Conservative Launch Gating Policy:**
   - Based on measured data, **do not enable `OptA1` unconditionally**:
     - **Gate ON when:** large enough grid to run multiple waves per CU (host-side estimate e.g. `expected_tiles = M // block_m * grid_n >= 2 * num_sms`, or `grid_m * grid_n >= 2 * num_sms` with `many_blocks`), `half_cfg is None`, `noalias` is active, and `TILE_SCHED` is XCD-aware (`XCD_EXPERT_NMAJOR*` or `XCD_GROUP_M`).
     - **Gate OFF when:**
       - Small grids (`< 2` waves) — launching 256 persistent CTAs adds idle CTAs with no overlap benefit.
       - Uneven small wave counts (`bpe=5`, `bpe=7` / partial final wave) — measured `+4.2%` PMC regression on `G2_bpe7` because static persistent loses SPI's opportunistic CU placement on the partial wave.
       - `G2_a8w4` (unless re-benchmarked with a clear win; currently `+1.5%` warm / `+0.3%` cycles flat).
   - Provide an override env var (e.g., `AITER_TRITON_MOE_GLUON_PERSISTENT=0/1`) for controlled A/B benchmarking.

---

## 5. Workstream 3 — `OptB1` Cross-Tile LDS-Only Prefetch

### Core Algorithm (Reference: `scripts/wip_gluon_moe_20261208/persistent_optb1_ref.py`, lines 185–470 & 585–651)
`OptA1` eliminates CTA launch gaps and overlaps `E3` (`s_endpgm` store drain) with tile `t+1`'s address setup, cutting `PostSt → Next MFMA` by 34%. `OptB1` overlaps tile `t+1`'s **LDS-component prologue (`K=0..depth-2`)** with tile `t`'s **output epilogue (`_epilogue_store`)**, cutting `PostSt → Next MFMA` by **72%** (`4,852c → 1,349c` on `G1`).

Key mechanics that make `OptB1` work without spilling registers:
1. **Single live `LDSManager` allocation across the persistent loop:**
   ```python
   lds_ptrs = LDSManager.alloc(func_cfg, tuning_cfg, layout)
   ```
   Because `lds_ptrs` remains live across `_run_epilogue_store`, Triton automatically places `_epilogue_store`'s `convert_layout` staging buffer (~8 KiB) in a **disjoint** LDS region, so tile `t+1`'s async LDS-DMA copies cannot corrupt tile `t`'s epilogue staging!
2. **Split prologue (LDS-only vs. Reg-only):**
   - `_prologue_lds_only(pc, ptrs)`: runs prologue steps `-depth .. -2` for **LDS-placed components only** (e.g., `A_PAYLOAD` + `A_SCALE`, **0 data VGPRs** held live across the epilogue!) and advances only LDS pointers (`_advance_subset(..., VIA_LDS=True)`).
   - `_prologue_reg_only(pc, ptrs)`: runs **at the top of the next iteration**, after tile `t`'s `acc` VGPRs are dead, issuing register-placed prologue loads (e.g., `B_PAYLOAD` `K=0`) and advancing non-LDS pointers (`_advance_subset(..., VIA_LDS=False)`).
3. **Exact loop body:**
   - Prime tile 0 before the loop: `_lookup_tile` → `_build_tile_pc_and_ptrs` → `_prologue_lds_only`.
   - Inside `while keep_going:`:
     1. `_prologue_reg_only(pc, hbm_ptrs)`
     2. `_run_pipeline_from_step_m1(pc, hbm_ptrs, buffers, NUM_K)`
     3. `_finish_tile_drain_and_last_mfma(...)` (all LDS reads of tile `t` finish here!)
     4. If `next_tile_id < xcd_end`:
        - `if require_constexpr(schedule.epilogue_wait() is None): gl.barrier()` (critical: if `_finish_tile_drain_and_last_mfma` didn't already barrier on `epilogue_wait`, barrier now so all warps finish reading tile `t`'s LDS before tile `t+1`'s LDS-DMA overwrites `lds_ptrs`!).
        - `_lookup_tile(next_tile_id, ...)` → `_build_tile_pc_and_ptrs` → `_prologue_lds_only`
        - `_run_epilogue_store(...)` for **current** tile while tile `t+1`'s LDS copies are in flight!
     5. Else: `_run_epilogue_store(...)` and exit loop.

### Engineering Tasks to Productionize `OptB1`
1. **Combine with `XCD_EXPERT_NMAJOR` (+ `_SNAKE`):** `persistent_optb1_ref.py` still uses `XCD_GROUP_M` `pid_grid`. Wire it to the shared `_lookup_tile` from Workstream 2.
2. **LDS Budget Validation (`_validate.py` / `_types.py`):**
   - Holding `lds_ptrs` live across `_epilogue_store` adds **~8 KiB** disjoint epilogue scratch (`LDS_EPILOGUE_RESERVE_BYTES` is currently 4096 B because non-persistent kernels alias LDS once the K-loop ends).
   - Add an explicit validation check when `OptB1` is enabled (verify `layout.lds_padded_bytes(tc) + epilogue_scratch <= LDS_CAP_BYTES`, i.e. 160 KiB on gfx950). This naturally restricts `OptB1` to **`B-in-reg`** configs with LDS headroom (`G1_a4w4` `BM=64` has ample room; check exact shared memory bytes in compiled metadata JSON).
3. **Verify All Epilogue & Pipeline Modes:**
   - Test both `WeightGuHbmLayout.INTERLEAVED` and `SPLIT` (`FUSE=True`), both `bf16` and fused `mxfp4`/`mxfp8` output quant (`OUT_SCALE_SORTED_PRESHUFFLED`, `OUT_PAYLOAD_SORTED_PRESHUFFLED`), bias, gammas, `x_static_scale`, and small `NUM_K` edge cases (`gl.assume(main >= peeled + unroll)`).
   - Keep `OptB1`'s split-prologue helpers inside `_pipeline.py` so `moe_gemm.py` does not reach into internal pipeline helpers directly (`agents/ARCHITECTURE.md`).
4. **Target & Evaluate Carefully:**
   - Primary target is **`G1_a4w4`** (short 16 KiB epilogue, 4 stores, memory-bound — `OptB1` gave `-4.78%` warm / `-7.74%` cold on `G1_nocg`).
   - Re-evaluate `OptB1` + `XCD_EXPERT_NMAJOR` + LLVM `e0718cb1affa` against `OptA1` (`S5_final`: `134.72 us` warm / `104.4 us` PMC / `211.7 kc`) on `G1_a4w4`, `G2_a4w4`, and `G2_a8w4`.
   - **Check `SCLK` in PMC:** verify `OptB1` does **not** trigger the `-11%` power-cap `SCLK` droop seen in `OptB2`. Only enable `OptB1` on configs where it beats `OptA1` cleanly on both wall-clock warm/cold AND PMC.

---

## 6. Do Not Repeat (Already Tested & Failed / Regressed)

| Idea | Measured Result | Why It Failed |
|---|---|---|
| **`OptA2` (contiguous per-CU slicing inside XCD)** | **+17.5% to +39%** slowdown (`G2_even`), `+20%` (`G1_bpe5`) | Destroys 32-CU XCD lockstep weight sharing in 4 MiB L2 (`L2Hit% 84.9% → 48.2%`). Never use contiguous slicing. |
| **`OptA3` (dynamic per-XCD atomic counter)** | **+0.35% to +1.31%** warm slowdown | Atomic overhead without load-balance gain when per-XCD wave counts match. |
| **`OptB2` (full A+B+LDS cross-tile prefetch)** | **+1.9% to +3.4%** PMC slowdown (`G1_nocg` / `G2_even`) | Cut cycles `-9.5%` on `G1_nocg` but triggered `-11%` SCLK power-cap droop; on `G2`, overlapping 28 loads with 16 `sc0 nt` stores raised TCP `Pend%` (`3.9% → 4.9%`). |
| **`DS_READ_IN_MFMA=15` (`S4` / `S5` vs `S5b`)** | Hurt non-persistent `S4` across all 3 cases & hurt `G2_a8w4` persistent | Adds LDS/issue pressure under CoExec + L1HR; keep default `DS_READ_IN_MFMA=0` unless proven better on a specific shape. |
| **Persistent without `noalias`** | **+2% to +6%** regression | Demotes 3 routing `s_load_dword`s to `global_load_dword` + `vmcnt(0)`. |
| **In-kernel last-producer combine** (`agents/TODO.md`) | **1.02–1.11×** slower | At 1 CTA/CU (`B-in-reg`), each CTA's atomic-combine tail runs exposed. |

---

## 7. Verification & Acceptance Checklist

Always run benchmarks on an **idle, locked GPU** (`amd-smi process` clean) with alternating multi-round warm/cold timing, PMC (`GRBM_COUNT`, `TCP_TOTAL_READ_sum`, `TCP_TOTAL_WRITE_sum`, `TCC_HIT_sum`, `TCC_MISS_sum`, `SQ_WAIT_ANY`, `SQ_WAVES`), and ATT (`rocprofv3 --att`).

1. **ASM & Resource Audit (every persistent build):**
   - `gload == 0` (no `global_load_dword` routing demotion)
   - `scratch == 0` (`.amdhsa_private_segment_fixed_size == 0`)
   - LDS usage within `163,840 B` cap (check `shared` in Triton metadata JSON)
   - `test_gemm1_mxfp8_mxfp4_block_m128_tile_does_not_spill` passes with 0 spills.
2. **Bit-Exact Correctness (`max_diff == 0.0`):**
   - `G1_a4w4`, `G2_a4w4`, `G2_a8w4` (both `INTERLEAVED` and `SPLIT`, `bf16` and `mxfp4`/`mxfp8` output quant)
   - Skewed routing + zero-token experts + uneven `bpe` (`bpe=5, 7`) + `HALF_M_TILE` (`a8w4 dsv4-pro T=4096`).
3. **Repo Regression Suite (`aiter/ops/triton/_gluon_kernels/gfx950/moe/agents/REGRESSION_TESTS.md`):**
   - `tests/gate.sh <label> --fast` between edits; `tests/gate.sh <label> --full` + `tests/run_suite.sh <label> <gpus>` + `python tests/compare_suite.py <base> <label>` at completion.
   - Verify non-persistent path remains byte-identical on `T2d` (`asm_hash.py`) when persistent is disabled.
4. **End-to-End Perf Comparison (`run_combined.py` / full MoE matrix):**
   - Compare against both `S0_stock_base` and `S3_final` (non-persistent with `e0718cb1affa`) on Warm, Cold, PMC `us`, `XCDkc`, `SCLK`, `vL1D B/c/CU`, and `L2Hit%`.
   - Check the 72-cell FlyDSL/Gluon matrix (`agents/TODO.md`) for any regressions on small/uneven cells to validate the launch gate.
5. **PR Hygiene Before Upstreaming:**
   - Drop `scripts/wip_gluon_moe_20261208/` before opening upstream PRs.
   - Split changes into clean PRs: (1) Triton `noalias`/`!invariant.load`, (2) `aiter` `.cg` fix (`bm*_many`), (3) `aiter` `XCD_EXPERT_NMAJOR`, (4) `aiter` `OptA1` persistent kernel (+ optional follow-up PR for `OptB1` if it beats `OptA1` cleanly).
