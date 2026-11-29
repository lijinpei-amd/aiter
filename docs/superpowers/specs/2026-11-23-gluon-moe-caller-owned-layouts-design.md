# Gluon MoE: caller-owned operand layouts, no hidden reorders

## Intent

The new gfx950 Gluon MoE framework (`aiter/ops/triton/moe/moe_op_gemm_gluon.py`,
`moe_op_gemm_gluon_config.py` and `aiter/ops/triton/_gluon_kernels/gfx950/moe/`) must
take the weights, the weight scales, the activations and the activation scales as the
caller gives them. The kernel never reorders, copies or caches an operand. The caller
chooses the layout and declares it; the kernel does its best with that layout.

Today the host does three hidden reorders:

| Hidden reorder | What it does |
|---|---|
| `_shuffled_b_scales` | cached CDNA4 copy of the weight scales |
| `_preshuffled_b` | cached 16x16 copy of the weights |
| `_sorted_shuffle_a_scales` | sorts and shuffles the activation scales on every call (`moe_sort_scales.cuh`) |

Why:

- Layout is the caller's decision. A caller shuffles once, at weight-load time, or has
  its producer write the layout (for example `moe_gemm1_a8w4_mxfp8_out`).
- One layout contract across the Triton kernels, the old Gluon kernels and the new
  framework (`CDNA4_SCALE` is the same byte order everywhere).
- No hidden memory, no version tracking, and no special cases: today the copies are
  skipped under CUDA-graph capture, for inference tensors and for padded tensors
  (`direct_b`), and the tuned tiles are then turned off without notice.
- The next project, bf16 x MXFP4 (a16w4) in the framework, builds on this contract.

## Goals

1. Each operand's layout is declared by an explicit argument, never inferred from a
   tensor attribute:

   | Operand | Layouts | Argument |
   |---|---|---|
   | weights (B payload) | raw `(E, K/pack, N)`, `stride(-2) == 1`; or the 16x16 preshuffle of `aiter/ops/shuffle.py::shuffle_weight(w, (16, 16))` | new flag, for example `w_preshuffled: bool` |
   | weight scales | raw `(E, K/32, N)`, K contiguous; or `CDNA4_SCALE` from `utils/shuffle.py::shuffle_scale_moe` | existing `swizzle_mx_scale` in `{None, "CDNA4_SCALE"}` |
   | activations (A payload) | row-major `(M, K/pack)`; gathered per launch (unchanged) | none |
   | activation scales | raw; or sorted-shuffled in routing order | existing `x_scales_sorted_shuffled: bool` |

2. The kernel reads each operand in the declared layout. Nothing is copied:
   `CDNA4_SCALE` goes to the kernel as `w_scales.transpose(-1, -2)` (the contiguous
   tile), a preshuffled weight as given.
3. The three hidden reorders are deleted, with their machinery: `_cached_copy`,
   `_Copy`, `_WEIGHT_COPIES`, `drop_weight_copies`, `_reads_b_directly` / `direct_b`,
   and the env overrides `AITER_TRITON_MOE_GLUON_SHUFFLED_W_SCALES`,
   `AITER_TRITON_MOE_GLUON_B_PRESHUFFLED` and `AITER_TRITON_MOE_GLUON_SORTED_SCALES`.
4. The tuned configs are layout-aware: an entry records the layouts it was tuned for
   (`B_PRESHUFFLED`, `B_SCALE_SHUFFLED`, `A_SCALE_SORTED_SHUFFLED`), and the host uses
   it only when the input's layouts match.
5. The arguments reach the framework from every entry: `gluon_supported`,
   `try_gluon_grouped_gemm`, `moe_gemm_gluon`, `moe_gemm1_a4w4_mxfp4_out`,
   `moe_gemm1_a8w4_mxfp8_out`, and the `moe_gemm_a8w4`, `moe_gemm_a8w8` and
   `moe_gemm_a4w4` wrappers.
6. The sort-shuffle of activation scales stays available as a public, caller-side
   helper (built on `moe_sort_scales.cuh`), so a caller that wants the sorted-shuffled
   layout and has no producer that writes it can make it itself, outside the kernel.

## Non-goals

- bf16 x MXFP4 (a16w4) support. That is the next project.
- gfx1250 and the Triton kernels. Their layout handling is unchanged.
- New layouts. Only the layouts above.

## Anti-goals

- A silent wrong answer when a flag and a tensor disagree. A declared layout whose
  tensor does not have the expected shape and strides is refused with a clear error.
- A silent kernel change in tests and benchmarks: an explicit `config=` whose layout
  keys disagree with the input raises `ValueError`.
- A regression for a caller that passes the layouts its configs were tuned for: its
  time must match today's raw-input time (which used the hidden reorders).

## Constraints

- Byte orders (see `agents/CONCEPTS.md`): `CDNA4_SCALE` equals the framework's
  `ScaleSwizzle.CDNA4_SCALE`; the 16x16 payload preshuffle equals `shuffle_weight(w,
  (16, 16))`, the same bytes FlyDSL uses; the sorted-shuffled A scale equals
  `e8m0_shuffle(a_scale[sorted_token_ids])` padded per expert to `BLOCK_M`.
- What a config can read: shuffled scales need `_scale_shuffle_supported` /
  `_b_scale_shuffle_fits`, `N % 32 == 0`, `K % 256 == 0`; sorted-shuffled A scales need
  `payload_a_sorted_shuffled_ok`, `BLOCK_M % 32 == 0`, `SLOT_M % 32 == 0`;
  `ALLOW_B_VIA_LDS: false` needs preshuffled weights.
- Accepted cost: raw callers get slower. In `configs/gfx950/gluon/moe/*/DEFAULT.json`,
  28 entries set `B_PRESHUFFLED: true`, 23 set `B_SCALE_SHUFFLED: true` and one sets
  `A_SCALE_SORTED_SHUFFLED: true` (Python overrides in `moe_op_gemm_gluon_config.py`
  set more). With raw input those entries no longer apply.
- Triton has no preshuffled-weight path, so preshuffled weights cannot fall back.
- Repository rules: `aiter/ops/triton/README.md` (one problem per PR, stacked PRs),
  `configs/AGENTS.md`, `op_tests/triton_tests/README.md`, and the folder rules in
  `_gluon_kernels/gfx950/moe/AGENTS.md` and `agents/*.md`.

## Approaches

Raw-scale policy, decided with the user:

1. Keep the hidden copies for raw input and add the shuffled inputs. No change for raw
   callers; two ways to get each layout.
2. Remove the hidden copies; raw is read as raw; shuffled reads only for shuffled
   input. Picked, then widened by the user to every operand: the kernel takes each
   operand as is and never reorders.
3. Require the shuffled layouts and refuse raw. Rejected: raw must stay supported.

## Design

### Layout comes from the input

For each operand, the declared layout sets the kernel's layout flag. A tuned config
entry applies only when its recorded layout keys match the input; otherwise the host
uses the generic ladder for that layout.

| Case | Result |
|---|---|
| layout declared, config can read it | the kernel reads it, no copy |
| layout declared, no config can read it, Triton can (raw anything, `CDNA4_SCALE` weight scales) | `gluon_supported` returns `False`: `try_gluon_grouped_gemm` falls back to Triton; a direct `moe_gemm_gluon` call raises `ValueError` |
| preshuffled weights or sorted-shuffled A scales, no config can read them | `ValueError` (Triton cannot read them) |
| explicit `config=` whose layout keys disagree with the input | `ValueError` |
| padded tensors (logical N or K below the stored extent) with a shuffled layout | as "no config can read it". No new stride arguments |

### Validation

Before launch the host checks each declared layout: dtype, number of dimensions,
strides (for `CDNA4_SCALE`: `w_scales.transpose(-1, -2).is_contiguous()`), extents
against N and K, and the divisibility rules above. Add the missing B shuffled-scale
check to `_validate.validate_layout` (CODE_REVIEW_FINDINGS.md M3).

### Activation scales with a gather

Today a caller-provided sorted-shuffled A scale requires `gather_indx=None`, and only
the hidden per-call sort handles a gathered stage 1. After the change, a gathered
stage 1 with `x_scales_sorted_shuffled=True` reads scales already in routing order
(the caller made them with the public helper) and gathers only the payload. Raw scales
with a gather are read raw, as today's fallback does.

### Callers

Audit every caller of the entries in goal 5, in `op_tests/`,
`_gluon_kernels/gfx950/moe/tests/` (harness, probes, asm hash) and
`_gluon_kernels/gfx950/moe/scripts/`. A caller that measures or checks a shuffled path
passes the shuffled layout; one that checks raw behavior keeps raw. Tuners and
benchmarks that sweep the layout keys give each candidate the matching input, so the
keys stay tunable. `test_moe_gemm_gluon_weight_copies.py` is removed or rewritten for
the new contract. The Triton `CDNA4_SCALE` tests route to Gluon when it is supported;
a case that exists to test the Triton kernel sets `AITER_TRITON_MOE_DISABLE_GLUON=1`.

### Docs

Update the memory contract in `moe_gemm.py`, `agents/CONCEPTS.md` (preshuffle, CDNA4
MX-scale order, the three flags), `agents/REGRESSION_TESTS.md`, `configs/AGENTS.md`
(Gluon MoE operand layouts) and the docstrings of the changed entries.

### Delivery

Three stacked PRs, each reviewable and passing on its own:

1. Weight scales: `swizzle_mx_scale`, delete `_shuffled_b_scales`.
2. Weights: the preshuffled-weight flag, delete `_preshuffled_b`, then the copy
   machinery and `direct_b`.
3. Activation scales: delete `_sorted_shuffle_a_scales` from the launch path, the
   public helper, gathered sorted-shuffled reads.

## Verification

1. Correctness: for a4w4, a8w4 and a8w8, stage 1 and stage 2, every supported layout
   combination matches the reference, and the raw and shuffled forms of the same data
   give the same output.
2. The T1 symbolic suite and the `test_moe_gemm_gluon_*.py` tests pass.
3. Performance, with the `agents/REGRESSION_TESTS.md` harness on one locked GPU: each
   pinned case, given the layouts its config was tuned for, matches its time before
   the change within noise. The same cases are also run under CUDA-graph capture,
   which today falls to the generic ladder. Raw-input times after the change are
   reported, not gated.
4. Report which tuned entries apply to which layout combination, and which
   combinations fall back to Triton or raise.

## Left to the builder

- Argument names (for example `w_preshuffled`) and where the layout decision and the
  validation sit in `moe_gemm_gluon`.
- How tuned entries are matched to layouts (filter the family entries, or key them).
- The public helper's name and module.
- Test names and the commit split within each PR, under the repository rules.
