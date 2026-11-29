# Gluon MoE weight scales in the caller's layout (PR 1 of 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The gfx950 Gluon MoE framework reads the weight (B) scales in the layout the caller declares, raw or `CDNA4_SCALE`, and no longer makes its own shuffled copy.

**Architecture:** `swizzle_mx_scale` flows from every entry into `moe_gemm_gluon`. The host derives the kernel's `B_SCALE_SHUFFLED` flag and B-scale pointer from the input (a `CDNA4_SCALE` tensor goes in zero-copy as `w_scales.transpose(-1, -2)`), refuses what no config can read, and deletes `_shuffled_b_scales`. PR 2 (weights) and PR 3 (activation scales) follow on top.

**Tech Stack:** Python, PyTorch, Triton/Gluon (gfx950), pytest.

**Spec:** `docs/superpowers/specs/2026-11-23-gluon-moe-caller-owned-layouts-design.md` (PR 1 = "Delivery" item 1).

## Global Constraints

- Repository: `/home/jinpli/workspace/home/jinpli/development/aiter_moe`, branch `2026-11-02-gluon-moe-rebase-main`. Do not touch PR 2/3 scope: `_preshuffled_b`, `B_PRESHUFFLED`, `_sorted_shuffle_a_scales`, `A_SCALE_SORTED_SHUFFLED` keep their current behavior.
- `swizzle_mx_scale` values: `None` (raw `(E, K/32, N)`, K contiguous) or `"CDNA4_SCALE"` (output of `aiter/ops/triton/utils/shuffle.py::shuffle_scale_moe`, shape `(E, K, N/32)`, with `w_scales.transpose(-1, -2).is_contiguous()`). Any other value is refused.
- A declared layout whose tensor has the wrong shape or strides is refused, never read as raw.
- Unreadable `CDNA4_SCALE` input: `gluon_supported` returns `(False, reason)` (so `try_gluon_grouped_gemm` falls back to Triton); a direct `moe_gemm_gluon` call raises `ValueError`.
- An explicit `config=` whose `B_SCALE_SHUFFLED` disagrees with the input raises `ValueError`.
- Delete the env override `AITER_TRITON_MOE_GLUON_SHUFFLED_W_SCALES`.
- Rules: `aiter/ops/triton/README.md` (ASD-STE100 comments, `%` logging, no `print`), `op_tests/triton_tests/README.md` (tensors made on `device="cuda"` with explicit dtype, `torch.testing.assert_close`), `_gluon_kernels/gfx950/moe/AGENTS.md` and `agents/CODING_STYLE.md`.
- Running on this machine: GPU runs go through `bash ~/.claude/skills/locking-gpus/scripts/gpu-lock.sh` (as user `jinpli` with group `render`: prefix `sudo -n -u jinpli env PATH="$PATH" HOME="$HOME"` in a shell started before the group change). Import triton before torch (TheRock LLVM clash): run pytest as `python -c "import triton, sys, pytest; sys.exit(pytest.main(sys.argv[1:]))" <args>` with `PYTHONPATH=<repo>`.

## Review Focus

1. A caller that calls `.contiguous()` on the `shuffle_scale_moe` view (bytes reordered to `(E, K, N/32)` row-major): must be refused, not read. Test in Task 1.
2. `CDNA4_SCALE` with `N % 32 != 0` or `K % 256 != 0`, or a padded tensor (`unpadded_N`/`unpadded_K`): `try_gluon_grouped_gemm` returns `False`, `moe_gemm_gluon` raises. Test in Task 1.
3. A `BLOCK_K == 128` config with `CDNA4_SCALE` input when the A scales end up raw (the K128 pairing rule needs both or neither shuffled): refused, not read with a mismatched pair. Test in Task 2.
4. `CDNA4_SCALE` input under CUDA-graph capture or as an inference tensor: no copy, and the scale side no longer sets `direct_b`. Test in Task 2.
5. Raw input on a tuned entry with `B_SCALE_SHUFFLED: true`: runs with the flag forced `False` (raw read), with the correct answer. Test in Task 4.

---

### Task 1: Entry plumbing and `CDNA4_SCALE` validation

**Files:**
- Modify: `aiter/ops/triton/moe/moe_op_gemm_gluon.py` (`gluon_supported` ~154-292, `try_gluon_grouped_gemm` ~1326-1400, `moe_gemm_gluon` signature ~955, `moe_gemm1_a4w4_mxfp4_out` ~1403, `moe_gemm1_a8w4_mxfp8_out` ~1490)
- Test: `op_tests/triton_tests/moe/test_moe_gemm_gluon_b_scale_layout.py` (create)

**Interfaces:**
- Produces: `_cdna4_scale_error(w_scales: torch.Tensor, N: int, K: int) -> str | None` in `moe_op_gemm_gluon.py` (None when valid). `moe_gemm_gluon(..., swizzle_mx_scale: str | None = None)`, same keyword on `moe_gemm1_a4w4_mxfp4_out` and `moe_gemm1_a8w4_mxfp8_out`. `try_gluon_grouped_gemm` forwards its existing `swizzle_mx_scale` to `moe_gemm_gluon`.

- [ ] **Step 1: Write the failing tests** (CPU only; build tensors with `device="cpu"` as the existing `test_moe_gemm_gluon_scale_prep.py::_inputs` does)

```python
def test_cdna4_scale_view_is_accepted():
    raw = torch.randint(0, 255, (2, 512 // 32, 256), dtype=torch.uint8, device="cpu")
    tile = shuffle_scale_moe(raw, arch="gfx950")
    assert host._cdna4_scale_error(tile, 256, 512) is None

def test_contiguous_copy_of_the_view_is_refused():
    tile = shuffle_scale_moe(torch.zeros(2, 16, 256, dtype=torch.uint8), arch="gfx950")
    assert "contiguous" in host._cdna4_scale_error(tile.contiguous(), 256, 512)

@pytest.mark.parametrize("n,k", [(256 + 16, 512), (256, 512 + 128)])
def test_cdna4_needs_n32_and_k256(n, k): ...  # error names the failed rule

def test_raw_tensor_declared_as_cdna4_is_refused():  # shape (E, K/32, N)
    ...

def test_gluon_supported_refuses_unreadable_cdna4_and_unknown_swizzle():
    # swizzle "GFX1250_SCALE" -> (False, reason); bad CDNA4 -> (False, reason)

def test_moe_gemm_gluon_raises_on_unreadable_cdna4(monkeypatch):
    # monkeypatch host._fast_launch to fail if reached; expect ValueError
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `pytest op_tests/triton_tests/moe/test_moe_gemm_gluon_b_scale_layout.py -v`
Expected: FAIL (`_cdna4_scale_error` missing; `swizzle_mx_scale` unexpected keyword).

- [ ] **Step 3: Implement**

`_cdna4_scale_error` checks, in order, and returns the first failure: `uint8` dtype (an e8m0 tensor viewed as `uint8` is fine), 3 dims, `N % 32 == 0`, `K % 256 == 0`, shape `(E, K, N // 32)`, `w_scales.transpose(-1, -2).is_contiguous()`. In `gluon_supported`, replace the "not implemented" refusal with: `None` passes; `"CDNA4_SCALE"` passes when `_cdna4_scale_error` is None (else `(False, reason)`); any other value is `(False, reason)`. Add the keyword to the entries and forward it.

- [ ] **Step 4: Run the tests and see them pass**

Run: same command. Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add aiter/ops/triton/moe/moe_op_gemm_gluon.py op_tests/triton_tests/moe/test_moe_gemm_gluon_b_scale_layout.py
git commit -m "[Gluon] MoE: accept CDNA4_SCALE weight scales at every entry"
```

### Task 2: The B-scale layout comes from the input; delete the scale copy

**Files:**
- Modify: `aiter/ops/triton/moe/moe_op_gemm_gluon.py` (the B-scale block ~1125-1145, `_shuffled_b_scales` ~741-774, `_B_SCALE_SHUFFLE_COPY` ~593, `drop_weight_copies` ~672-687, `_reads_b_directly` ~776-798 and its two callers)
- Modify: `aiter/ops/triton/moe/moe_op_gemm_gluon_config.py` (docstring of `direct_b` ~1060)
- Test: `op_tests/triton_tests/moe/test_moe_gemm_gluon_b_scale_layout.py`

**Interfaces:**
- Consumes: `_cdna4_scale_error`, the `swizzle_mx_scale` keyword (Task 1); `conf._b_scale_shuffle_fits(cfg)`.
- Produces: `_reads_b_directly(w, N, K, dq_b) -> bool` (payload only; the scale arguments are gone). The kernel gets `B_SCALE_SWIZZLE == ScaleSwizzle.CDNA4_SCALE`, `b_scale_ptr` = the tile, `B_SCALE_STRIDE_K == 32` exactly when the input is `CDNA4_SCALE`.

- [ ] **Step 1: Write the failing tests** (reuse the `_capture_launch` pattern from `test_moe_gemm_gluon_scale_prep.py`: monkeypatch `host._fast_launch`, read the captured args)

```python
@pytest.mark.parametrize("tuned_flag", [True, False])
def test_cdna4_input_is_read_zero_copy(tuned_flag, monkeypatch):
    # config with B_SCALE_SHUFFLED=tuned_flag, BLOCK_K=256, A shuffled or not
    # expect: ValueError when tuned_flag is False (explicit config disagrees);
    # else b_scale_ptr is tile.transpose(-1, -2) storage (same data_ptr), CDNA4, stride 32

def test_raw_input_with_shuffled_explicit_config_raises(monkeypatch): ...

def test_tuned_shuffled_entry_with_raw_input_reads_raw(monkeypatch):
    # config=None, default ladder entry has B_SCALE_SHUFFLED True (patch
    # conf._default_launch_config to return such an entry): B_SCALE_SWIZZLE NONE,
    # b_scale_ptr is case.ws

def test_k128_cdna4_without_shuffled_a_is_refused(monkeypatch):
    # BLOCK_K=128, A sorted-shuffle unavailable (monkeypatch _sorted_shuffle_a_scales
    # -> None): ValueError, _fast_launch never reached

def test_cdna4_scales_do_not_set_direct_b():
    # inference-mode CDNA4 tile and a normal weight: _reads_b_directly(w, N, K, dq) is False

def test_scale_copy_and_env_override_are_gone():
    assert not hasattr(host, "_shuffled_b_scales")
    # AITER_TRITON_MOE_GLUON_SHUFFLED_W_SCALES=1 with raw input changes nothing
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `pytest op_tests/triton_tests/moe/test_moe_gemm_gluon_b_scale_layout.py -v`
Expected: FAIL on the new tests.

- [ ] **Step 3: Implement**

In `moe_gemm_gluon`: before `_spec`, if `config` is given and `bool(config.get("B_SCALE_SHUFFLED", False)) != (swizzle_mx_scale == "CDNA4_SCALE")`, raise `ValueError`. After the A block, set the B scale from the input: raw keeps `w_scales`, `ScaleSwizzle.NONE`, `w_scales.stride(1)`; `CDNA4_SCALE` raises `ValueError` if `_cdna4_scale_error` is not None or `not conf._b_scale_shuffle_fits(_cfg)` or (`BLOCK_K == 128` and A is not sorted-shuffled), else uses `w_scales.transpose(-1, -2)`, `ScaleSwizzle.CDNA4_SCALE`, stride 32. Keep the existing "rebuild the spec when a flag changes" block, now driven by the input. Mirror the `_b_scale_shuffle_fits` and K128 checks in `gluon_supported` on its resolved `cfg` (for K128, A counts as shuffled only when `x_scales_sorted_shuffled` is set or the config asks for the A sort and the sorter has the shape: reuse the check `_sorted_shuffle_a_scales` already makes). Delete `_shuffled_b_scales`, `_B_SCALE_SHUFFLE_COPY` (and its entry in `drop_weight_copies`), the env override, and the scale terms of `_reads_b_directly`.

- [ ] **Step 4: Run the tests and see them pass**

Run: same command, plus `pytest op_tests/triton_tests/moe/test_moe_gemm_gluon_config.py op_tests/triton_tests/moe/test_moe_gemm_gluon_scale_slots.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git commit -am "[Gluon] MoE: take the weight-scale layout from the input, remove the scale copy"
```

### Task 3: Validate the shuffled B-scale tile in the kernel build (CODE_REVIEW_FINDINGS M3)

**Files:**
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/_validate.py` (`validate_layout`)
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/CODE_REVIEW_FINDINGS.md` (mark M3 fixed)
- Test: `op_tests/triton_tests/moe/test_moe_gemm_gluon_b_scale_layout.py`

**Interfaces:**
- Produces: `validate_layout` asserts, when `B_SCALE_SHUFFLED`: the B scale slot's non-K extent is a positive multiple of 32, and the scale K per stage is K128 (with the existing paired-K128 rule) or K256.

- [ ] **Step 1: Write the failing test**: `test_validate_layout_rejects_short_b_scale_slot` builds a host `KernelTuningConfig` with `B_SCALE_SHUFFLED=True`, `SLOT_N=16` (and one with `SCALE_SLOT_N=48`) and expects `validate`'s assertion message to name the B scale slot.
- [ ] **Step 2: Run it and see it fail.** Run: `pytest op_tests/triton_tests/moe/test_moe_gemm_gluon_b_scale_layout.py -k validate -v`. Expected: FAIL (no assertion raised).
- [ ] **Step 3: Add the asserts to `validate_layout`**, with the same message style as the A-side `payload_a_sorted_shuffled_ok` check.
- [ ] **Step 4: Run the test and the T1 suite.** Run: `pytest op_tests/triton_tests/moe/test_moe_gemm_gluon_b_scale_layout.py op_tests/triton_tests/moe/test_moe_gemm_gluon_buffered_schedule.py op_tests/triton_tests/moe/test_moe_gemm_gluon_wait_commit.py op_tests/triton_tests/moe/test_moe_gemm_gluon_config.py op_tests/triton_tests/moe/test_moe_gemm_gluon_scale_slots.py -q`. Expected: PASS.
- [ ] **Step 5: Commit** `[Gluon] MoE: validate the shuffled B-scale slot geometry`.

### Task 4: GPU correctness, raw against `CDNA4_SCALE`

**Files:**
- Modify: `op_tests/triton_tests/moe/test_moe_gemm_gluon_dtypes.py` (`test_operand_dtype_pairs`)
- Modify: `op_tests/triton_tests/moe/test_moe_gemm_a8w4.py`, `test_moe_gemm_a8w8.py`, `test_moe_gemm_a4w4.py` (the `CDNA4_SCALE` / `hbm_swizzling` cases)

**Interfaces:**
- Consumes: `moe_gemm_gluon(..., swizzle_mx_scale=...)`, `shuffle_scale_moe(raw, arch="gfx950")`.

- [ ] **Step 1: Write the failing test**: add `@pytest.mark.parametrize("w_scale_layout", ["raw", "cdna4"])` to `test_operand_dtype_pairs` for pairs whose B is MX (skip `cdna4` when B has no scale or `N % 32`/`K % 256` fail). For `cdna4`, pass `shuffle_scale_moe(w_scales_raw, arch="gfx950")` and `swizzle_mx_scale="CDNA4_SCALE"`, and use a config with `B_SCALE_SHUFFLED=True`. Assert against the same reference with the existing tolerances, and assert the raw and `cdna4` outputs are equal (`torch.testing.assert_close(out_raw, out_cdna4, rtol=0, atol=0)`), for stage 1 (`apply_swiglu=True`, gather) and stage 2 (scatter).
- [ ] **Step 2: Run it and see the `cdna4` cases fail** before Tasks 1-2 are merged into the branch under test, or pass if they are (this task can run after Task 2; then Step 2 is a check that the new cases are collected: `pytest ... --collect-only -q | grep cdna4`).
- [ ] **Step 3: Wrappers**: in the a8w4/a8w8/a4w4 tests, the cases that exist to test the Triton `CDNA4_SCALE` kernel set `monkeypatch.setenv("AITER_TRITON_MOE_DISABLE_GLUON", "1")`; add one case per op that runs `CDNA4_SCALE` through the Gluon path (assert it took Gluon by monkeypatching `moe_op_gemm_gluon.moe_gemm_gluon` with a counting wrapper).
- [ ] **Step 4: Run on the GPU.** Run (under `gpu-lock.sh`): `pytest op_tests/triton_tests/moe/test_moe_gemm_gluon_dtypes.py op_tests/triton_tests/moe/test_moe_gemm_a8w4.py op_tests/triton_tests/moe/test_moe_gemm_a8w8.py op_tests/triton_tests/moe/test_moe_gemm_a4w4.py -q`. Expected: PASS; report the `gpu-lock` line.
- [ ] **Step 5: Commit** `[Gluon] MoE: test raw and CDNA4_SCALE weight scales end to end`.

### Task 5: Update the tests that used the scale copy

**Files:**
- Modify: `op_tests/triton_tests/moe/test_moe_gemm_gluon_scale_prep.py`, `test_moe_gemm_gluon_a8_scales.py`, `test_moe_gemm_gluon_weight_copies.py`, `test_moe_gemm_gluon_registers.py`, `test_moe_gemm_gluon_config.py`, `test_moe_gemm_gluon_gemm1_family.py`, `test_moe_gemm_gluon_lds.py`, `test_moe_gemm_gluon_scale_layout.py`, `test_moe_gemm_gluon_scale_slots.py`

- [ ] **Step 1: List the failures.** Run: `pytest op_tests/triton_tests/moe/test_moe_gemm_gluon_*.py -q -x --co -q` then `pytest op_tests/triton_tests/moe/test_moe_gemm_gluon_*.py -q` (GPU tests under `gpu-lock.sh`). Expected: failures only in tests that reference `_shuffled_b_scales`, the env override, scale copies, or pass raw scales with an explicit `B_SCALE_SHUFFLED: true` config.
- [ ] **Step 2: Fix each by intent.** A test of the copy (`test_b_preshuffle_preserves_n_order_and_reuses_the_k256_format`, the scale halves of `test_raw_scale_inputs_are_prepared_or_restored_atomically` and `test_legacy_environment_switches_still_prepare_raw_scales`, the scale assertions in `test_moe_gemm_gluon_weight_copies.py`) is deleted or rewritten to assert the input-driven layout (the byte-order assertion moves to a `shuffle_scale_moe` test in `test_moe_gemm_gluon_b_scale_layout.py`). A test that only needs the shuffled read passes `CDNA4_SCALE` input. The weight-copy tests keep their payload (`_preshuffled_b`) cases unchanged.
- [ ] **Step 3: Run all Gluon MoE tests.** Same command as Step 1. Expected: PASS.
- [ ] **Step 4: Commit** `[Gluon] MoE: update the tests for caller-owned weight scales`.

### Task 6: Harness, tuners and benchmarks give shuffled candidates `CDNA4_SCALE` input

**Files:**
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/tests/harness/bench_common.py`, `worker.py`, `legacy_dense_common.py`, `legacy_a4_common.py`, `run_bench.py`; `tests/layout_fields.py`; `tests/asm_hash/asm_hash.py`; `tests/probes/*.py` that pass configs with the flag
- Modify: `scripts/gluon_moe_gemm1_best.py`, `scripts/gluon_moe_sched_dump.py`, `scripts/gluon_moe_register_tune.py`
- Modify: `op_tests/op_benchmarks/triton/bench_moe_gemm_gluon.py`

**Interfaces:**
- Consumes: `shuffle_scale_moe(raw, arch="gfx950")`, `swizzle_mx_scale`.

- [ ] **Step 1: Find every launch with a config.** Run: `grep -rn "B_SCALE_SHUFFLED\|moe_gemm_gluon(\|try_gluon_grouped_gemm(" aiter/ops/triton/_gluon_kernels/gfx950/moe/tests scripts op_tests/op_benchmarks/triton/bench_moe_gemm_gluon.py`.
- [ ] **Step 2: At each launch**, when the config (pinned or candidate) has `B_SCALE_SHUFFLED: true`, build `shuffle_scale_moe(ws)` once per input set (outside any timed region) and pass it with `swizzle_mx_scale="CDNA4_SCALE"`; otherwise pass raw. `cases.json` and `cells.json` pins keep their values. A tuner that sweeps `B_SCALE_SHUFFLED` gives each candidate the matching input.
- [ ] **Step 3: Smoke-run.** Run (under `gpu-lock.sh`): `python aiter/ops/triton/_gluon_kernels/gfx950/moe/tests/run_suite.py` T1 and the asm-hash check from `agents/REGRESSION_TESTS.md`. Expected: T1 passes; the asm hashes of the pinned cells are unchanged (same kernels).
- [ ] **Step 4: Commit** `[Gluon] MoE: feed CDNA4_SCALE scales to shuffled-scale harness and tuner cases`.

### Task 7: Docs

**Files:**
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/moe_gemm.py` (memory contract: scales line), `agents/CONCEPTS.md` (`B_SCALE_SHUFFLED` bullet: input-driven, no `_shuffled_b_scales`), `agents/REGRESSION_TESTS.md` (the harness passes `CDNA4_SCALE` for shuffled cases; raw-input times are reported, not gated), `aiter/ops/triton/configs/AGENTS.md` (the Gluon MoE operand-layout line ~301: `B_SCALE_SHUFFLED` records the layout the entry was tuned for and must match the input), the docstrings of `moe_gemm_gluon`, `try_gluon_grouped_gemm`, `gluon_supported` and the two `moe_gemm1_*_out` entries.

- [ ] **Step 1: Edit**, in ASD-STE100, short sentences.
- [ ] **Step 2: Check names.** Run: `grep -rn "_shuffled_b_scales\|SHUFFLED_W_SCALES\|cdna4_scale_shuffled" aiter op_tests scripts`. Expected: no output.
- [ ] **Step 3: Commit** `[Gluon] MoE: document caller-owned weight-scale layouts`.

### Task 8: Performance check

**Files:** none (results go in the PR description).

- [ ] **Step 1: Baseline.** On the branch head before Task 1 (a separate worktree), run the cold-bench harness from `agents/REGRESSION_TESTS.md` (raw input, as today) on one locked GPU, eager and under CUDA-graph capture.
- [ ] **Step 2: After.** On the PR head, in the same `gpu-lock.sh bash -c '...'` call as Step 1 (one GPU for both), run the same cases with `CDNA4_SCALE` input for the shuffled pins, eager and graph; then raw input for all cases.
- [ ] **Step 3: Compare** with `compare_suite.py`. Expected: `CDNA4_SCALE` eager matches the baseline within noise per dtype and token count; graph mode is the same or faster (the scale side no longer forces `direct_b`; the payload copy still does until PR 2). Report raw-input times and the list of tuned entries that fall back for `CDNA4_SCALE` (for example K128 entries without shuffled A).
