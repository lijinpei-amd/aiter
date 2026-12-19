# Regression tests

Run these after any change in this folder. The scripts are in `tests/`. Everything
they need is in the repo: run them from a clone plus the venv, with no `bench_out/`
or home-directory files. See [Vendored dependencies](#vendored-dependencies).

Run the commands below from this folder, where `tests/` resolves. The shell scripts
change to the repo root themselves. The compare scripts take labels and find the
runs under `$OUT` (see [Environment](#rules-that-apply-to-every-check)). A path
given instead is relative to this folder.

Which checks a change needs:

- **Pure refactor** (code must not change): all three below. The codegen gate is the
  real proof; the cold bench only confirms it.
- **Intentional codegen or perf change**: the correctness suite plus the cold bench.
  The assembly and sha comparisons will differ by design, so explain the differences
  instead of gating on them.

When to run them during a refactor, cheapest first:

1. **Between edit steps:** `tests/gate.sh <label> --fast`, T0 and T0b only, about
   16 s. Any change to a schedule table or to a `KernelLayout` field shows up here.
2. **After each round** (each commit-sized step): `tests/gate.sh <label>`, T0–T2a,
   about 3 minutes cold and 2 warm.
3. **Once at the end:** `gate.sh --full` and the correctness suite at the same time.
   Each takes about 5 minutes cold on HIP 4–7, and together they finish in about 5
   minutes (286 s). With a serial T2d and one process per test file they took 8 and
   35 minutes:

   ```bash
   tests/run_suite.sh <label> 4 5 6 7 > /tmp/suite_<label>.txt 2>&1 &
   GPU=6 ASM_GPU=7 tests/gate.sh <label> --full
   wait; sed -n '/^total:/,$p' /tmp/suite_<label>.txt
   python tests/compare_suite.py <base label> <label>
   ```

   The gate must end in `### verdict: PASS`, and `compare_suite.py` must print
   `SUITE PASS`. Then run the cold bench, alone on its GPU.

## Rules that apply to every check

- **Run the baseline and the change on the same code paths.** Either use one
  checkout (`git stash` or check out the base commit, run the baseline, then restore
  your change), or a git worktree per side. A worktree is a valid control once its
  `aiter/jit/*.so` are symlinked from a built tree
  (`ln -s <built>/aiter/jit/*.so aiter/jit/`). `tests/_env.sh` exports
  `PYTHONPATH=$REPO`, so `import aiter` resolves to the checkout that holds the
  script, not to the venv's editable install (the main checkout). Without the `.so`
  files the sorted-scale pre-pass silently falls back and 11 of the 20 asm-hash cells
  compile different kernels; `_env.sh` prints a `WARNING` when they are missing. The
  same holds for a fresh clone. Python run by hand, outside these scripts, needs
  `PYTHONPATH=<checkout>` as well. On 2026-10-14 a worktree set up this way
  reproduced the main checkout's gate references, T2b and T2d included.
- **GPU numbering.** HIP ordinals (`HIP_VISIBLE_DEVICES`, the `GPU=` variables of
  `gate.sh` and `run_suite.sh`) are not amd-smi indices on this machine. HIP 7 is
  physical GPU 5. The cold bench takes the physical (amd-smi) index and maps it to
  HIP itself. Check `amd-smi process` before using a GPU, and never put a side job on
  the GPU a benchmark is using.
- **Weight-scale layout.** The input sets the layout. The harness passes
  `swizzle_mx_scale="CDNA4_SCALE"` (made with `shuffle_scale_moe`) for each case whose
  config has `B_SCALE_PRESHUFFLED`. Times of raw input on such a config are reported, not
  gated: the kernel reads the raw scales, which is slower.
- **Environment.** Defaults are set in `tests/_env.sh`. Override `PY`, `ROCM_PATH`,
  `TRITON_HIP_DS_AGPR_LLC` (the patched llc), `HARNESS` or `OUT` from the
  environment. The `PY` and llc defaults assume `venv/01/` and `llvm-project/` next
  to the checkout. Outputs and baselines go to `$OUT` (default
  `bench_out/gluon_moe_regression/`, untracked); nothing is written into `tests/`.

## 1. Codegen and determinism gate: `tests/gate.sh`

```bash
GPU=6 ASM_GPU=7 tests/gate.sh baseline --full   # on the unmodified tree, once
GPU=6 ASM_GPU=7 tests/gate.sh <label> --fast    # between edit steps
GPU=6 ASM_GPU=7 tests/gate.sh <label>           # after each round
GPU=6 ASM_GPU=7 tests/gate.sh <label> --full    # at the end, beside the suite
```

The last line must be `### verdict: PASS`.

| Mode | Runs | Time |
|---|---|---|
| `--fast` | T0 and T0b, side by side | about 16 s |
| default | T0–T2a | about 3 min cold, 2 min warm |
| `--full` | T0–T2d | about 5 min cold |

| Check | What it covers | Must be |
|---|---|---|
| T0 | `scripts/gluon_moe_sched_dump.py`: schedule tables of 35 configs, CPU only, about 16 s | byte-identical |
| T0b | `tests/layout_fields.py`: all 65 `KernelLayout` fields of 224 tuning configs, CPU only, about 9 s beside T0 | byte-identical |
| T1 | Symbolic emitter and config tests: `buffered_schedule`, `wait_commit`, `config`, `scale_slots`, about 1.5 min | all pass (869 since the slot rename, which added 14 legacy-name tests; 855 after the `Schedule` refactor, which removed two memo tests; 857 at commit `1b24ca9db`) |
| T2a | `test_moe_gemm_gluon_runtime_num_k.py`, about 1 min cold, 10 s warm | all pass (8) |
| T2b | Two tuned gemm1 builds (`tests/gemm1_check.py --correctness --quick`), about 1.5 min | build identity SAME |
| T2c | Bit-identical output over 5 runs, both epilogues (part of T2b's run) | sha `59d442f663991659` (bf16) and `0cfa77fb04450594` (mxfp4-out) |
| T2d | `tests/asm_hash/asm_hash.py`: md5 of the assembly of all 20 dispatchable cells (4 dtypes × 5 token counts), compile only, about 1 min | byte-identical |

Notes:

- T2d is the decisive check for a pure refactor. Byte-identical assembly rules out
  any runtime perf change. The cold bench cannot resolve differences much below
  about 1%, but the hash catches any change at all.
- T2b prints `CHANGED ... <- instrs, regs, md5 differ`. That compares against stale
  reference values inside the script, so ignore it. The gate judges build identity
  against its own baseline.
- T2d's 20 cells are the 2026-09-09 dtype/token definitions, frozen in
  `tests/asm_hash/cells.json`. Its hashes are comparable with older baselines from
  `scripts/gluon_moe_asm_hash.py`.
- T2d compiles `ASM_HASH_JOBS` cells at a time, 4 by default. Each holds about 5 GB of
  VRAM while it compiles, so 4 fit beside a nearly full GPU. On a free GPU,
  `ASM_HASH_JOBS=20` takes about 20 s and needs about 95 GB. The rows print in the
  fixed cell order, and a cell that times out prints a `FAILED` row.
- T2d compiles every cell into a fresh Triton cache, so it takes the same time cold
  or warm. So do T2b's five builds; its probes reuse caches in `$OUT/tmp`.
- T0b's baseline is `$OUT/layout_fields_baseline.txt` when recorded, otherwise
  `tests/reference/gate/layout_fields_baseline.txt`, re-recorded when the
  whole-build `KernelLayout` values became public fields and again by the slot
  rename (both times names changed, values did not), and when `KernelLayout` began
  asserting its tile geometry (the 14 unsound cases now record the assert) (T0's `sched_baseline.txt` was
  re-recorded by the `Schedule` refactor, which changed the dump to one block per
  emitted step; T2d's `asm_baseline.txt` by the bf16 byte-unit LDS gate, which
  moved only a16w16 t16/t64; the other gate references are from `1d3431e50`). T0b differs by
  design when a
  change renames, adds or removes a `KernelLayout` field, or adds a sched-dump case
  (`layout_fields.py` imports that case list, so T0 differs too). Check that the diff
  shows only that, then accept it with `tests/gate.sh baseline --fast` on the changed
  tree. To check, keep the old reference and run `tests/layout_ref_diff.py OLD NEW
  --drop-field <added field> --drop-cfg-item <added config field>`: it drops those
  and the `#mangle_sha256` lines and prints every other difference by case. A tuning
  value that a config change moved (not a field) shows up there and needs its own
  paired measurement. Last done at `374b6bcad`: the `HALF_M_TILE` config field (it
  changes each config's serialization and mangle) and the `epilogue_bias_copies`
  layout field, plus one tuning value, `result_cache_modifier` `''` -> `'.cs'` in
  `prod/g2-a8w4-t256-bm64-noact/raw` (the a8w4 `bm64_any` entry of `49081e874`,
  paired in that commit); T0 was unchanged. The previous `$OUT` references (recorded
  at `b38920e09`) are kept in `$OUT/gate_ref_archive_b38920e09/`; `--fast` does not
  touch the T2b and T2d references, which stay those of `b38920e09`. T0b SAME after
  that means equal to the re-recorded reference, not to `b38920e09`'s. Re-recorded
  again at `a993fb920` for tuning values only, each paired in its commit:
  `result_cache_modifier` `''` -> `'.cs'` and `TILE_SCHED` 2 -> 0 in the three
  `prod/g2-*-t128-bm32-noact/raw` cases (`f4a05f5ff`), and `result_cache_modifier`
  `''` -> `'.cs'` in `prod/g2-a8w8-t1024-bm128-noact/raw`,
  `prod/g2-a8w8-t4096-bm128-noact/raw` and `prod/scale_prep-mxfp8-noact`
  (`a993fb920`); T0 was unchanged. The references it replaced are in
  `$OUT/gate_ref_archive_946f4a07f/`.
- A differing check prints its number of hunks, the full diff command, and the
  first 20 lines of `diff -U0 -F '^== '` (a few hunks), cut to 200 columns. Each
  hunk is labelled with the `== <config>` it belongs to.

## 2. Correctness suite: `tests/run_suite.sh` and `tests/compare_suite.py`

```bash
tests/run_suite.sh base 4 5 6 7        # baseline tree; arguments are HIP ordinals
tests/run_suite.sh new 4 5 6 7         # changed tree
python tests/compare_suite.py base new # labels: $OUT/suite_base, $OUT/suite_new
```

`compare_suite.py` also takes suite directories: any argument holding a `/`. It
fails when a side has no logs or a log lacks a pytest summary, so a mistyped label
cannot pass.

- **What it runs:** every `op_tests/triton_tests/moe/test_moe_gemm_gluon*.py` (14
  files, 1892 tests). `tests/run_suite.py` collects them, keeps light files whole and
  cuts heavy ones into contiguous work units of about `UNIT_SECONDS` (60 s) of
  estimated test time, 63 units in all. It runs the units longest first from one
  queue on `JOBS_PER_GPU` (8) pytest workers per GPU. `UNIT_TIMEOUT` (1800 s) bounds
  one unit and `COLLECT_TIMEOUT` (300 s) one collection. All four are environment
  variables. The HIP ordinals have no default: 8 workers per GPU need GPUs that
  other users' jobs leave mostly free.
- **Run time:** about 5 minutes cold (286 s) and 1.5 minutes warm on HIP 4–7. The
  floor is the slowest single test,
  `test_minimum_k_and_every_reachable_unroll_remainder[packed_registers-mxfp8]` in
  `registers`, at about 280 s cold. The old runner, one process per file, took 35
  minutes cold (2088 s) back to back with the new one.
- **Outputs:** one `$OUT/suite_<label>/<file>[.NN].log` per unit, whose last line is
  the pytest summary, `units.json` with each unit's tests, GPU and duration, and
  `outcomes.json` with the outcome of every test, read from each unit's JUnit
  XML (`<file>[.NN].xml`). A unit whose JUnit outcomes do not match its summary
  is broken. A rerun of a label deletes the old outputs first. The console ends
  with the per-file totals, `accounted N of N collected tests, 0 broken units: OK`,
  the longest unit and the wall time.
- **Broken units fail the comparison.** A unit that crashes, times out or leaves
  tests unaccounted for gets one `ERROR <test>` line per test.
- **Collection failures:** a file that fails collection is collected again once, and
  the console prints the tail of each failed attempt. If the second attempt fails
  too, the file runs whole as one unit, as `COLLECTION FAILED <file>: running it
  whole` says. After the run the file is collected once more: the unit counts only
  if that gives its node ids and its JUnit outcomes cover exactly those ids and
  match its pytest summary. The console then ends with `collected only when run
  whole`. Otherwise the unit is broken.
- **Stopping it:** ending the runner kills every pytest process it started, for any
  signal including SIGKILL. A signal it inherits as ignored stays ignored, so
  `nohup` still keeps it alive through a hangup.
- **Out of GPU memory:** a unit whose failures mention it is rerun once at the end,
  one worker per GPU. The first log stays as `<unit>.log.oom`, and the console prints
  `rerun after running out of GPU memory`. If the rerun passes, `compare_suite.py`
  does not see the first failure.
- **Weights:** `tests/suite_weights.json` holds the seconds of each test, per test
  function in collection order, from a cold run. A test it does not know costs its
  function's or its file's mean. Stale weights only unbalance the units, never the
  results. To refresh them after adding heavy tests:

  ```bash
  TRITON_CACHE_DIR=$(mktemp -d) PYTEST_ADDOPTS='--durations=0 --durations-min=0' \
    tests/run_suite.sh weigh 4 5 6 7
  python tests/run_suite.py --weigh weigh   # rewrites tests/suite_weights.json
  ```

  `--weigh` takes the label or the run directory. It replaces the table only once
  the new one is complete, and refuses a run without durations. Do not redirect its
  output onto the table: the shell empties the file before the script runs.

- **Pass criterion:** `compare_suite.py` prints `SUITE PASS`, meaning no test that
  passes on the base fails or errors after the change.
- **Added tests:** when both runs have `units.json` with node ids, the comparison
  also checks the test inventory. A base test that is missing after the change
  fails (`MISSING TEST`), and so does a broken unit after it. A test added since the
  base counts by its outcome in the new run's `outcomes.json`: an added pass or skip
  raises the expected count, an added failure is a `NEW FAILURE`. A new run without
  `outcomes.json` (made before 2026-11-02) cannot account for added tests and fails.
  When both runs have `outcomes.json`, a base pass that is now skipped fails too.
  A `units.json` with a unit that has no node ids or with a node id twice fails,
  and so does an `outcomes.json` that does not list exactly the run's tests, has an
  unknown outcome, or whose failures and errors differ from the logs' FAILED/ERROR
  lines. Only a run without `units.json` is compared by counts alone. A unit that
  ran whole after its planning collection failed is collected again after the run;
  without node ids it is broken.
  `op_tests/triton_tests/moe/test_moe_gemm_gluon_suite_compare.py` tests these rules.
- **Expected numbers:** 2664 passed / 20 failed / 22 skipped on 2026-11-02 (round 2
  of the GEMM2 work: 2602 at `dac620634` plus 62 added tests). Earlier: 1862 passed /
  20 failed / 22 skipped since the slot rename,
  which added 14 tests and renamed `scale_miniblocks` to `scale_slots` and its
  `mini_block` tests to `slot`. Against an older base, rename those IDs in a copy
  of the base logs first. 1848 / 20 / 22 after the `Schedule` refactor. Before it: 1812 / 58 / 22 at commit `1b24ca9db` (1811 / 58 / 22 at
  `1d3431e50`, before one more test was added). The refactor fixed the 38
  `buffered_schedule` failures, whose oracle checked each wait when the old model
  computed it rather than when the wait issued, and removed two tests of the deleted
  wait memo, so against an older base `compare_suite.py` reports `SUITE FAIL` on the
  pass count alone.
- **The 20 failures already fail before the refactor and are tracked separately:**
  - 16 in `scale_prep`;
  - 4 in `a8_scales`.

  The criterion is the same failure set, compared test by test, not zero failures.

## 3. Cold performance benchmark: `tests/cold_bench.sh` and `tests/compare_cold.py`

```bash
tests/cold_bench.sh before 0           # baseline tree; 0 = physical (amd-smi) GPU index
tests/cold_bench.sh after 0            # changed tree, SAME physical GPU
python tests/compare_cold.py before after
```

Runs land in `$OUT/harness/` (`val_<label>/`, `cold_<label>/`). A label takes about
15 MB: each finished process keeps its results and gzipped rocprofv3 trace but drops
its kernel copies (`gluon_artifact/`, `fly_artifact/`, ~90% of a process's disk; their
hashes stay in `worker.json`). Set `BENCH_KEEP_ARTIFACTS=1` to keep them. The compile
cache is `$OUT/harness/cache_<label>/`, deleted once both passes succeed; a failed run
keeps it, so rerunning the label resumes without recompiling. Extra arguments go to the harness, e.g. a 2-process smoke run:
`tests/cold_bench.sh smoke 6 --tolerant --precisions a4w4 --tokens 16 --rounds 1`.
`compare_cold.py` also accepts the path of any run directory holding a
`summary.json`.

FlyDSL needs the `flydsl` version `requirements.txt` pins (0.4.1 since the
2026-11-02 rebase onto origin/main). If the venv has an older one, put a newer site
dir after the repo on the processes' path with
`HARNESS_EXTRA_PYTHONPATH=<site dir>`; on this machine,
`../flydsl-0.4.1-site` next to the checkout.

Add `--tolerant` to `cold_bench.sh` when other users' jobs on other GPUs leave small
idle driver contexts on yours. Without it, the harness waits forever; see
`tests/run_bench_tolerant.py`. A real tenant on the same GPU still blocks the run.

**Harness.** `tests/harness/` (`run_bench.py`, `worker.py`), vendored from
`bench_out/gluon_flydsl_final_20260924/`.

- **Matrix:** GEMM1 with K=7168, N=4096 (intermediate size 2048), 33 experts, top-k 8,
  SiLU(gate)·up with gate/up split. Four dtypes (a4w4, a8w4, a8w8, a16w16) times five
  token counts (16, 64, 256, 1024, 4096).
- **Gluon config:** what the production ladder emits for each cell.
- **FlyDSL config:** the per-shape tuned winners, restricted to configs that pass
  correctness.
- **Run time:** about 1 hour on an idle GPU, 160 processes.

**Cold method:**

1. Setup work is excluded from timing: routing, quantization, scale sorting,
   shuffling, allocation, compilation and launch preparation all run before the loop.
2. Each loop iteration is a 768 MiB `flush.zero_()` followed by one prepared GEMM1, on
   the same stream. Nothing else runs inside the loop.
3. The first 40 warmup iterations are discarded, then 100 are measured. Early
   warmups run up to 25% slow.
4. Launches are queued asynchronously with no host sync inside the loop, so the GPU
   stays busy at least 99.86% of the measured window.
5. Durations come from the rocprofv3 kernel trace. 4 rounds alternate the backend
   order and are pooled into 400 samples per cell.

**Checks the harness enforces:**

- The traced window holds exactly the alternating fill/GEMM kernels, with
  consecutive dispatch IDs on one queue.
- Fill/GEMM timestamps overlap by at most 1 µs.
- The profiled GPU's PCI address matches the requested GPU.
- The GPU must be idle before each process starts.
- Before timing, every case must match a torch reference and pass 16 exact cold
  replays into a poisoned output buffer.

**Reading the result:**

- Compare labels only when they ran on the same physical GPU. Absolute medians
  differ by up to 3–5% between GPUs for identical code.
- FlyDSL code does not change with a Gluon change, so FlyDSL's movement measures the
  session drift. Judge Gluon by the "net" column of `compare_cold.py`.
- Treat net changes within about ±1% as noise.
- Reference numbers are in `docs/perf_gemm1_gluon_vs_flydsl.md`. On this machine,
  the original harness's label `cold1` on physical GPU 0 is the pre-KernelLayout
  baseline.
- Known failure: the trace auditor sometimes rejects one FlyDSL process for timestamp
  overlap. Resuming does not help, because the stored trace is re-parsed. Delete that
  process's `rNN_<case>_t<T>/` directory and `failures.json`, then rerun the same
  label.
- Do not benchmark with the asm-hash cells. They pin 2026-09-09 configs, for
  example 143.6 µs instead of 112 µs for a4w4 at T=16.

### BF16 GEMM1 CoExec reproducers

```bash
PY=/path/to/rocm-venv/bin/python \
SO=/path/to/amd-codegen-build/libtriton_amd_codegen.so \
LOCK=/path/to/gpu-lock.sh \
tests/repro_gemm1_coexec.sh allb_ff1
```

Use Triton `0010f41c` and a Triton AMD codegen library built against
[LLVM `7fcd62546758`](https://github.com/lijinpei-amd/llvm-project/commit/7fcd62546758).
The runner uses the AITER checkout that contains the script.

Both presets use 4096 tokens, K=7168, N=4096, 33 experts, and top-k 8. The
128×512×64 tile uses two LDS buffers for A and preshuffled B in VGPRs. Both
tuned builds share one lane-offset VGPR across B loads and rematerialize the
lane ID in the epilogue.

- `allb_ff1` uses `TILE_SCHED=2`, `GROUP_M=4`, and `.cg` for B. It hoists
  16 B loads ahead of the A LDS copies in each K-step, removes two loop
  `sched.barrier` intrinsics, and uses M-fastest MFMA order. Its L1 settings
  are 24 B, speed 8/13, latency 0, with fill on the first load.
- `1vr_16` uses `TILE_SCHED=3`, `GROUP_M=8`, and default B caching. It keeps
  the default N-fastest MFMA order. Select it with
  `tests/repro_gemm1_coexec.sh 1vr_16` or `tests/repro_1vr_16.sh`.

The [preset file](../tests/harness/repro_gemm1_coexec.json) records the launch
and L1 settings. The [driver](../tests/harness/repro_gemm1_coexec.py) adds the
shared CoExec flags.

The runner builds a stock reference and measures stock, tuned, tuned, and
stock under one GPU lock. Each run must match the reference bit for bit.
Cold timing uses 50 warmups, 100 samples, and a 768 MiB flush before each
dispatch. Warm timing uses 15 warmups and 40 samples. The log, effective
launch config, LLVM IR, assembly, and code objects go under
`bench_out/gluon_moe_regression/<preset>_*`. Set `OUT_DIR` to change the parent
directory.

## Current baselines (commit `96a384028`, 2026-11-02)

Stored in `data/baseline/` (see its `README.md`): gate files, a trimmed base suite and
the `hv_new` cold run on physical GPU 5. `gate.sh` uses `data/baseline/gate/` when
`$OUT` holds no baseline. The T0b baseline there is stored in parts of under 2000
lines, `layout_fields_baseline.partNN.txt`; `gate.sh` joins them in order into
`$OUT/joined_layout_fields_baseline.txt` before the compare. To re-record it, split the
new `layout_fields_<label>.txt` at `== ` case lines the same way. It was re-recorded on
2026-11-02 for the GEMM2 launch config (only `prod/g2-*` and
`prod/scale_prep-mxfp8-noact` changed). Pass the directories to `compare_suite.py` and
`compare_cold.py` as the "before" side. They supersede the 2026-10-13 references below
for this toolchain.

## Reference results (commit `1d3431e50`, 2026-10-13)

Stored in `tests/reference/`. Use them as the "before" side when the base commit is
`1d3431e50` or a codegen-neutral descendant, on the same machine and toolchain.
Otherwise record a fresh baseline.

| Check | Reference | Result |
|---|---|---|
| Gate | `reference/gate/{sched,build_id,asm}_baseline.txt`, used automatically by `gate.sh` when `$OUT` has none. `layout_fields_baseline.txt` (T0b) was recorded later, at `1b24ca9db`, and re-recorded when the `KernelLayout` fields went public and by the slot rename; `sched_baseline.txt` (T0) by the `Schedule` refactor | verdict PASS. T1 856 passed, T2a 18 passed, determinism shas `59d442f663991659` / `0cfa77fb04450594` 5/5 |
| Suite | `reference/suite_1d3431e50/*.txt`, the FAILED lines and summary per file | 1811 passed / 58 failed / 22 skipped. Compare with `compare_suite.py tests/reference/suite_1d3431e50 <label>`. A test was added by `1b24ca9db`, so against that tree or later it reports `SUITE FAIL` on the pass count; run the base suite instead |
| Cold bench | `reference/cold_1d3431e50_phys5/`, `summary.json` and `report.md`. `summary.json` is the run as recorded, with the pre-`dcef897ca` knob names (`B_IN_REG`, ...); `summary_allow_via_lds.json` is the same run with them renamed to `ALLOW_*_VIA_LDS` and inverted | physical GPU 5 (BDF `0000:96:00.0`), `--tolerant`, 160/160 processes, 0 failures. Compare with `compare_cold.py tests/reference/cold_1d3431e50_phys5 <label>`, on physical GPU 5 only |

Run conditions for the cold bench: physical GPUs 0–3 were running other users' jobs
throughout. The same code measured on the same GPU on 2026-10-13 (`cold_klayout_v3_g5`)
agrees within −0.32%..+0.23% for Gluon and −0.56%..+0.59% for FlyDSL.

Cold medians and p99 in µs. Gluon/FlyDSL below 1 means Gluon is faster. Gluon is
faster in 14 cells, tied in 1 (a8w4 T=4096 at 0.997; ties are within ±0.5%) and slower in 5.

| dtype | T | Gluon median | Gluon p99 | FlyDSL median | FlyDSL p99 | Gluon/FlyDSL |
|---|---:|---:|---:|---:|---:|---:|
| a4w4 | 16 | 112.5 | 116.4 | 140.1 | 143.7 | 0.803 |
| a4w4 | 64 | 114.2 | 118.4 | 140.7 | 144.2 | 0.812 |
| a4w4 | 256 | 122.8 | 127.0 | 179.0 | 183.5 | 0.686 |
| a4w4 | 1024 | 199.5 | 208.6 | 237.5 | 244.4 | 0.840 |
| a4w4 | 4096 | 625.1 | 667.2 | 698.3 | 726.9 | 0.895 |
| a8w4 | 16 | 126.1 | 129.5 | 127.1 | 130.8 | 0.992 |
| a8w4 | 64 | 132.5 | 136.0 | 129.8 | 132.9 | 1.021 |
| a8w4 | 256 | 138.9 | 143.4 | 146.0 | 149.8 | 0.951 |
| a8w4 | 1024 | 270.1 | 283.6 | 279.0 | 300.0 | 0.968 |
| a8w4 | 4096 | 970.7 | 1030.7 | 974.0 | 1030.8 | 0.997 |
| a8w8 | 16 | 234.6 | 239.6 | 227.0 | 230.9 | 1.034 |
| a8w8 | 64 | 242.8 | 246.8 | 230.4 | 237.5 | 1.054 |
| a8w8 | 256 | 254.0 | 257.7 | 256.2 | 260.8 | 0.992 |
| a8w8 | 1024 | 361.4 | 370.5 | 382.2 | 392.3 | 0.946 |
| a8w8 | 4096 | 1151.1 | 1210.8 | 1159.3 | 1217.3 | 0.993 |
| a16w16 | 16 | 461.0 | 469.4 | 419.6 | 433.6 | 1.099 |
| a16w16 | 64 | 464.7 | 472.8 | 422.2 | 433.2 | 1.101 |
| a16w16 | 256 | 434.2 | 441.6 | 504.6 | 516.8 | 0.860 |
| a16w16 | 1024 | 683.1 | 698.5 | 1072.5 | 1100.3 | 0.637 |
| a16w16 | 4096 | 2227.2 | 2285.7 | 3468.2 | 3502.6 | 0.642 |

The a16w16 rows predate the 2026-10-17 bf16 ladder retune, which also repinned
`gluon_a16w16` in `cases.json`. Against them, a run of the retuned tree shows the
retune, not a regression. Same GPU and protocol, before against after
(`cold_a16_before` / `cold_a16_after2`): Gluon 459.7 / 463.7 / 433.4 / 684.2 /
2230.6 → 356.3 / 365.7 / 400.3 / 644.5 / 2067.7 µs at T=16 / 64 / 256 / 1024 / 4096,
net of the FlyDSL control −22.2 / −21.1 / −6.1 / −6.1 / −7.4%, and faster than FlyDSL
in all five cells.

The a8w4 T=1024 and T=4096 rows predate the 2026-11-25 B ring change (`B_NUM_BUFFER`
2), which also repinned `gluon_a8w4` in `cases.json`. Same GPU and protocol, without
the patched llc (`a8w4_base` / `a8w4_bnum2`): Gluon 330.7 / 1158.7 → 284.0 / 1003.4 µs,
net of the FlyDSL control −14.4 / −13.4%.

## Vendored dependencies

Copied, not moved; the originals are untouched. Edits are limited to paths
(`Path(__file__)`-relative), lint fixes, and the cuts listed here.

| In `tests/` | Origin | Changes |
|---|---|---|
| `harness/run_bench.py`, `worker.py`, `bench_common.py`, `case_config.py`, `fly_build.py`, `cases.json`, `base_cases.json` | `bench_out/gluon_flydsl_final_20260924/` | Runs, cache and lock go to `$HARNESS_OUT`. `cases.json` points at the local `base_cases.json`. Its Gluon configs use the slot key names (`SLOT_*`, `SCALE_SLOT_*`) and drop the removed `MINI_BLOCK_K`; the host still accepts the old names. The hashed-source list names the vendored files. `libtriton.so` is located through the imported `triton` package. `worker.py` flushes with `fill_(0)` instead of `zero_()`: torch 2.15 nightlies run `zero_()` as a `hipMemset` (`__amd_rocclr_fillBufferAligned`), which the trace auditor rejects; `fill_(0)` keeps the `FillFunctor<unsigned char>` kernel the auditor expects. `run_bench.py` appends `HARNESS_EXTRA_PYTHONPATH` to the processes' `PYTHONPATH` and deletes a finished process's kernel copies, gzips its trace, and takes the compile cache from `HARNESS_CACHE`. |
| `harness/bench_utils.py` | `bench_out/gluon_scale_ptr_unify_20260907/a4/bench_utils.py` | Only the functions the harness calls. `PY` is the running interpreter, the llc comes from `TRITON_HIP_DS_AGPR_LLC`, and the inert `CLAUDE_JOB_DIR` is no longer set. |
| `harness/legacy_a4_common.py`, `harness/legacy_fly_build.py` | `bench_out/gluon_flydsl_small_tokens_20260908/{bench_common,fly_build}.py` | Renamed. Lint-only edits. |
| `harness/legacy_dense_common.py` | `bench_out/gluon_flydsl_a8a16_20260907/bench_common.py` | Renamed. Lint-only edits. |
| `asm_hash/asm_hash.py`, `asm_hash/cells.json` | `scripts/gluon_moe_asm_hash.py`; cells resolved from `bench_out/gluon_flydsl_dtype_tokens_20260909/cases.json` | Reads the frozen cells. The cells use the slot key names and drop the removed `MINI_BLOCK_K`; values are unchanged. Shares `harness/bench_common.py`: the 0909 and final harnesses had byte-identical copies. Compiles the cells concurrently (`-j`, `ASM_HASH_JOBS`). |
| `layout_fields.py` | throwaway `dump_layout_fields.py` of the `KernelLayout`-constructor refactor, outside the repo | Paths from `__file__`; refuses to run when `aiter` resolves outside its checkout; clears `AITER_TRITON_MOE_GLUON_*`. The op_tests config builders are copied as literals; the case list is imported from `scripts/gluon_moe_sched_dump.py`. |
| `gemm1_check.py` | `scripts/gluon_moe_gemm1_check.py` | Correctness path only. The perf path needed `~/moe_rerun/cold_bench.py`. Takes `--job` instead of `CLAUDE_JOB_DIR`. |
| `probes/ref_probe.py`, `corr_probe.py`, `corr_probe_q.py` | `~/moe_rerun/` | Repo path from `__file__`. Lint-only edits. |

Outside the repo and not vendored (toolchain): the venv (`PY`, which provides
torch, Triton, FlyDSL, ROCm and the `amd-smi`/`rocm-smi`/`rocprofv3` tools), the
patched llc (`TRITON_HIP_DS_AGPR_LLC`), and the built `aiter/jit/*.so`.
