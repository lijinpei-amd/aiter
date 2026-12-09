# Pipeline

The pipelined K loop is split across two files:

- `_schedule.py`: `Schedule(tuning_cfg, layout, K)` precomputes every per-step decision
  once at build time into tables keyed by emitted step (`Step`).
- `_pipeline.py`: `@gluon.jit` emitters read those tables via constexpr lookups and make
  no scheduling decisions themselves.

Step, pane, slot, component, ring, `D`, `R` and `Q` are defined in `CONCEPTS.md`.

## Life of a K tile

Two per-component distances (in steps) set all timing:

- **Live span** `L = (D - 1) * R + 1` (`buffer_live_span`): steps one ring value lives.
  `Schedule.depth = max(L)` over present components.
- **Load-to-MFMA distance** `F` (`Schedule.load_to_mfma_distance`): steps between a copy
  (`s`) and its first MFMA (`t = s + F`): `F = L` through LDS (DS read at `t - 1`),
  `F = L - 1` in registers (no DS read). Since `D >= 2`, `F >= 2` (LDS) and `F >= 1`
  (registers).

Example (`D = 3`, `R = 2`, `L = 5`; `x` = instruction, `=` = storage live):

| step | t-5 | t-4 | t-3 | t-2 | t-1 | t | t+1 | t+2 |
|---|---|---|---|---|---|---|---|---|
| **LDS (`F = 5`, `s = t - 5`)** `buffer_load` / refill (`s + D*R`) | x | | | | | | x | |
| LDS buffer live | = | = | = | = | = | | | |
| `ds_read` (`t-1`) -> reg live (`t-1..t+1`) | | | | | x | = | = | |
| MFMA (`t, t+1`) | | | | | | x | x | |
| **Registers (`F = 4`, `s = t - 4`)** `buffer_load` / refill (`s + D*R`) | | x | | | | | | x |
| register buffer live | | = | = | = | = | = | = | |
| MFMA (`t, t+1`) | | | | | | x | x | |

- A value's first MFMA step `t` is a multiple of `R`, so LDS copies issue at
  `s % R == R - 1` (buffer idles `R - 1` steps after `ds_read` at `t - 1`) and register
  copies at `s % R == 0` (refilled right after the last MFMA at `t + R - 1`).
- Because `F = (D - 1) * R` (reg) or `(D - 1) * R + 1` (LDS), a step's copy never
  overwrites the buffer its own MFMAs read.

## Loop structure: unrolling and peeling

Step `x` (`-depth .. num_k - 1`) executes:
- `buffer_load` K tile `k = x + F(c)` for each component `c` when `0 <= k < num_k` and `k % R(c) == 0`;
- `ds_read` K tile `x + 1` for LDS components when `0 <= x + 1 < num_k` and `(x + 1) % R(c) == 0`;
- MFMA K tile `x` when `x >= 0`.

To eliminate runtime guards and keep ring indices / `R`-phase masks compile-time:

1. **Unroll**: ring indices `((x + F) // R) % D` and `R`-phases repeat every
   `buffer_period = lcm(D * R)` over present components, so
   `unroll = lcm(K_UNROLL, buffer_period)`.
2. **Front peel (`depth + peeled` steps)**:
   - `-depth .. -1` (`depth` prologue steps) cover the guard `x >= 0` and staggered copy starts.
   - `0 .. peeled - 1` (`peeled >= 1`) pull out step 0 (so the compiler sees the zero
     accumulator) and any early step whose wait immediate or window differs from steady
     state. Copies become steady at `-min(F)`, and a wait at `x` looks back
     `reach(x) <= max(F)` steps, bounding `1 <= bound <= max(1, max(F) - min(F) - 1)`.
     When `bound > 1`, `_compute_wait_plan(..., windows=True)` replays
     `0 .. bound + copy_period - 1` (`copy_period = lcm(R)`) and sets `peeled` to one
     past the **last** step below `bound` whose wait immediate or window differs from its
     twin modulo `copy_period` (last, not first, because differing steps can have gaps).
3. **Back peel (`depth` steps)**: `main = num_k - depth` through `num_k - 1` peel off the
   copy-stop guard (`x + F(c) < num_k`, equivalent to `j < depth - F(c)` independent of
   `num_k`) and split into `depth - 1` drain steps plus 1 final MFMA (`x = num_k - 1`).

Emitted execution order (`validate_pipeline` requires `num_k >= depth + peeled + unroll`):

```
for x in -depth .. -1:                         # prologue: prologue_step(x)
for x in 0 .. peeled - 1:                      # peeled:   peeled_step(x)
for i in 0 .. iters - 1:                       # loop (tl.range, unrolled): loop_step(u)
    for u in 0 .. unroll - 1: step(peeled + i * unroll + u)
for u in 0 .. rem - 1:                         # remainder: remainder_step(u)
for j in 0 .. depth - 2:                       # drain:     drain_step(p, j)
step(num_k - 1)                                # final MFMA: _last_mfma (optional FUSE)
```

## Step kinds

Each emitted body is a `Step(kind, index)` (independent of `num_k`):

| kind | steps `x` | emitted bodies | `buffer_load` | `ds_read` | MFMA | notes |
|---|---|---|---|---|---|---|
| prologue | `-depth .. -1` | `depth` | `x >= -F` | `x = -1` only | - | `-depth..-2` inline copies; `-1` is one `_step` (DS-reads tile 0) |
| peeled | `0 .. peeled - 1` | `peeled` | all | yes | yes | straight-line `_step`s |
| loop | `peeled .. peeled + iters*unroll - 1` | `unroll` | all | yes | yes | unrolled `tl.range` body |
| remainder | `peeled + iters*unroll .. main - 1` | `unroll - 1` (`static_remainder`) or `1` | all | yes | yes | `UNROLL_EPILOGUE`: guarded straight-line with static LDS idx; with `STATIC_K_TAIL`, only the `remainder_count()` steps of the static `K`, unguarded; else runtime loop at phase 0 (`R == 1` only) |
| drain | `main .. num_k - 2` | `drain_phases * (depth - 1)` | `j < depth - F` | yes | yes | `static_drain` (`buffer_period <= 3`, `reg_buffer_period == 1`, no output quant): one copy per `main % buffer_period`; else 1 runtime copy |
| final MFMA | `num_k - 1` | - | - | - | yes | `_last_mfma` (no wait) |

Per emitted step, `Schedule` stores:
- `stage`: `x` (prologue/peeled), `j` (drain), or `None` (loop/remainder: all components copy).
- `phase`: `x` (prologue/peeled/drain), `peeled + u` (loop/static remainder), or `0` (dynamic remainder).
- `ki`: `u` (loop/static remainder), `p + j - peeled` (static drain phase `p`), else `0`.
- `static_lds_index`: compile-time LDS buffer index (loop, static remainder, static drain only).

Note: `depth = max(L)`, not `max(F)`, so if the deepest ring is in registers, prologue step `-depth` copies nothing.

**A-scale slab (`A_SCALE_PRELOAD`, `Schedule.a_scale_slab_tiles > 0`)**: the A scale is
present but not streamed. It takes no part in `depth`, `buffer_period`, peeling, copies,
commit groups or waits, and `_advance` never moves its pointer. `_run_buffered_pipeline`
issues the slab's loads before the prologue copies and stores them to LDS after them,
before step `-1`. The store then waits only for the slab's loads, and Triton's barrier
pass puts one barrier between the store and the first DS read. Every step DS-reads its K
tile from the slab (`_index` returns `ds_read_tile` for it, `Schedule.in_slab`). The slab
holds every K tile, so a runtime `NUM_K` below `num_k_tiles(K)` still reads the right
scales.

## Pane walk and slot ownership

`_step_live` walks panes in `pane_index` order (`N` outer, `M` inner):

1. Tile wait `wait(STEP)` (per-stage schemes) and `SCHED_MODE` hint.
2. Per pane:
   - Pane wait `wait(STEP, pane_index)` (`PER_OP`, `PER_PANE`), **outside** all regions (`TritonAMDGPUWarpPipeline` rejects waits inside a stage).
   - `mem` region: memory-region DS reads, then copies (`issued`) in `COMPONENTS` order with their commits.
   - `mfma` region: MFMAs for K tile `x` (when `dot`), then MFMA-region DS reads; last pane advances HBM pointers.
   - `commit` region: `PER_STAGE_WHOLE` commit after the last pane (when the step copied through LDS).
3. `sched_barrier` after a loop step with a register ring (when not under `WARP_PIPELINE=1`); straight-line steps rotate register rings. Prologue step `-1` also emits `sched_barrier` before pane 0's `mem` region.

`WARP_PIPELINE=1` marks the regions as `TritonAMDGPUWarpPipeline` stages in loop steps only.

**Slot ownership (`Schedule.__init__`)**:
- `buffer_load_pane`: at 2x2, payloads map `B0, A0, A1, B1` -> panes `0..3`; other split-both shapes map `A0, B0, A1, B1, ...`; unsplit-axis shapes map slot `i` of both operands to pane `i`. Scales follow their payload except `SCALE_FILL_MID` at 2x2 moves scale slot 0 -> pane 1 and slot 1 -> pane 2. A `Q > 1` scale slot is copied by its first slot only. Asserted: every slot maps to a valid pane and no pane copies two slots of one component.
- `ds_read_pane`: same pane as that operand's payload copy (LDS components only), placed in `mem` or `mfma` per `DS_READ_*_IN_MFMA`.
- **Unasserted invariant**: DS-read fragments append in pane order (`a += am + af`) and `_take_operand_pairs` indexes them by slot, so each component's DS-read panes must increase with slot index.

## Ring indices

A copy at step `s` writes buffer `((s + F) // R) % D == (t // R) % D`:

- **LDS ring (`_index`)**: uses compile-time `static_lds_index` when available (immediate LDS offsets); otherwise computes `(ds_read_tile // R) % D` at runtime from `ds_read_tile = step + 1` with `gl.assume(k_tile >= 0)` (`_step_live` adds `+ 1` once up front to preserve drain codegen).
- **Register ring**: tuples have no runtime index. Straight-line steps call `_rotate_buffers` so index 0 always holds K tile `x + 1`. Loop steps never rotate; they index statically via `register_index(step, comp[, for_load])` from step `peeled` (requiring `reg_buffer_period | unroll`). `final_register_index` gives the final MFMA's buffer.

## Commit and wait plans

Only LDS copies close async commit groups (`closes_group`); register copies commit nothing. No empty groups are emitted (an empty group repeats the previous `asyncmark` without changing `vmcnt`).

| `WAIT_COMMIT_SCHEME` | commit point | groups / step | waits |
|---|---|---|---|
| `PER_OP` (1) | after each LDS copy (`COMPONENTS` order) | 1 per LDS copy | per pane |
| `PER_PANE` (2) | after each pane's copies | 1 per copying pane | per pane |
| `PER_STAGE_WHOLE` (3) | `commit` region after last pane's `mfma` | 0 or 1 | per step |
| `PER_STAGE_WARP_PIPELINE` (4) | end of last pane's `mem` region | 0 or 1 | per step |

In inline prologue steps (`-depth .. -2`), both per-stage schemes commit after the last pane's copies (`MARK_TILE`).

**Wait calculation (`_compute_wait_plan`)**:
- `wait_group(n)` waits until `<= n` groups remain in flight. For a DS read at step `t - 1` needing the copy from `s = t - F` in group `j` out of `count` committed groups, the tightest safe immediate is `n = count - j - 1` (no demand -> `None`).
- **Hardware lowering**: gfx950 lowers commits/waits to `llvm.amdgcn.asyncmark` / `wait.asyncmark(n)`, and `SIInsertWaitcnts` turns the `(n + 1)`-th newest mark's **window** (all LDS *and* register `buffer_load`s issued after group `j`'s last LDS copy) into `s_waitcnt vmcnt`. At CFG joins (loop header, remainder `if`s), LLVM keeps the smallest window across incoming paths.
- **16-mark join clamp**: LLVM keeps at most 16 marks across a CFG join; a commit after a join that dropped marks can leave an immediate `>= 16` emitting *no* `s_waitcnt vmcnt`. `Schedule` therefore clamps every post-join step (loop, remainder, drain) to `<= 15`, keeping prologue, peeled, and peeling replay exact.
- **Replay & runtime `NUM_K`**: replays prologue -> peeled -> loop -> remainder -> `epilogue_groups` (staged bias/gamma LDS copies retired after drain via `epilogue_wait()` + barrier) -> drain, taking the min immediate per loop step and borrowing unexecuted remainder steps from a max-remainder replay (and unexecuted drain phases from the executed phase). Because loop waits are steady from `peeled` on and drain history depends only on `j` when `NUM_K % R == 0`, the table is valid for any runtime `NUM_K >= depth + peeled + unroll` divisible by every `R`. `STATIC_K_TAIL` gives up this: its binary runs only `NUM_K == num_k_tiles(K)`, and in return it has no remainder join, so a register ring's rotation needs no PHI copies (each waits on the ring's in-flight loads).

## Emission invariants

Keep these when modifying `_pipeline.py`:

- Waits sit outside every region.
- `_buffer_load_pane` copies in `COMPONENTS` order (matching `PER_OP` group order).
- DS-read fragments append in pane order (`a += am + af`).
- `_rotate_buffers` runs only on straight-line steps (rotating in-loop spikes register pressure).
- `_init_buffers` allocates register rings only for register-placed components.
- Keep `gl.assume(main >= peeled + unroll)` in `_run_buffered_pipeline` and `gl.assume(k_tile >= 0)` in `_index`.
- Preserve both `sched_barrier` sites and their conditions (pinned by symbolic tests).
- `SOFF_UNROLL` (off by default): loop copies take constant `soff` and `_advance` advances pointers once at the last step of the loop body — keep both paired.
- Keep `_step = _step_live` (replaced by symbolic tests).
