# Gluon MoE: Bit-space `CopyUnit`, `ReadUnit`, and `MfmaUnit` Layout Unification

## Intent

Replace the narrow HBM-contiguous "HBM unit" (`hbm_unit_shape`, `component_hbm_unit_shape`)
and the "LDS view" concept (`component_slot_lds_view_layout`) in the gfx950 Gluon MoE
kernels (`aiter/ops/triton/_gluon_kernels/gfx950/moe/`) with a general three-unit model:
**`CopyUnit`**, **`ReadUnit`**, and **`MfmaUnit`**.

Why:

- Requiring HBM contiguity forced all raw components to `(1, 1)`, splitting layout logic
  into separate payload vs scale and preshuffled vs raw paths.
- Measuring storage in storage elements forced FP4 (`pack_divisor = 2`) and packed `int32`
  scales (`4` bytes per dword) to carry separate special-case arithmetic across `_layout.py`.
- "LDS view" is only a Gluon `slot_ptr.reinterpret(...)` lowering detail, not a domain
  concept. What the kernel actually needs is how each slot issues its instructions at each
  stage: Copy (HBM -> LDS or Reg), Read (LDS -> Reg `ds_read`), and MFMA (Reg -> Dot).
- Separating `CopyUnit`, `ReadUnit`, and `MfmaUnit` in bit space unifies all 8
  combinations `{preshuffled, raw} x {A, B} x {payload, scale}` across `BLOCK_M` 16..128,
  explicitly captures cases where LDS shape/dtype differs from HBM or register shape
  (preshuffled payloads and scales), and keeps warp-to-instruction tiling uniform.

## Goals

1. Define immutable, hashable `NamedTuple` unit types — `CopyUnit`, `ReadUnit`, and
   `MfmaUnit` — in `_layout.py`, stored per component on `KernelLayout` in `COMPONENTS`
   order (`component_copy_unit`, `component_read_unit`, `component_mfma_unit`).
2. Compute all unit storage shapes and within-unit offset bases in **bits**
   (`elem_bits = 4` for FP4, `8` for FP8 and E8M0 scales, `16` for BF16), conserving bits
   across all three stages (`logical_nonk * logical_k * elem_bits == total_bits`), and
   project bit extents and bit bases to Gluon tensor elements (`// storage_bits`) through
   one shared boundary helper.
3. Build each component's slot layouts (`component_lds_layout`,
   `component_hbm_offset_layout`, `component_slot_lds_read_layout`,
   `component_slot_fragment_layout`, `component_fragment_shape`,
   `component_fragment_layout`, `scale_packed_sel`) uniformly from `(CopyUnit, ReadUnit,
   MfmaUnit)` in `compute_kernel_layout`.
4. Remove `hbm_unit_shape` and `component_hbm_unit_shape`, and drop the "LDS view" concept
   (renaming `component_slot_lds_view_layout` to `component_slot_lds_read_layout` as the
   internal Gluon `ds_read` lowering descriptor when LDS storage differs from `ReadUnit`'s
   register shape/dtype).
5. Preserve all existing emitted layouts and keep all 20 `T2d` assembly hashes
   **byte-identical** to the unmodified HEAD baseline (any intentional layout/asm diff
   requires cold-bench proof of zero performance regression).

## Non-goals

- Changing HBM tensor preshuffle byte orders (`agents/SHUFFLE.md`), kernel schedules
  (`_schedule.py`, `T0`), or tuning configs (`configs/`).
- Re-implementing Gluon's `AMDMFMALayout`, `DotOperandLayout`, or `get_mfma_scale_layout`
  internals from scratch.
- Renaming `packed_scale_lds_view_layout` in `_packed_scale.py` (it stands in for a
  `gl.amd.cdna4` helper and is imported directly by `test_moe_gemm_gluon_safety.py`).
- Removing `scale_shuffle_unit_shape` (used by host/epilogue/validation callers before a
  `KernelLayout` exists; it can remain as a thin wrapper or shared helper).

## Anti-goals

- Putting LDS padding (`interval_padding_pairs`) onto `CopyUnit` or `ReadUnit`.
- Re-introducing "LDS view" or "HBM unit" in docs or new symbols.
- Breaking raw payload HBM K-pointer advance (`_pipeline.py::_payload_k_advance` must step
  by `hbm_stripe_rows * k_storage`, which is `1 * k_storage` for raw and `16 * k_storage`
  for preshuffled, never `32 * k_storage` for raw `32 x 128 B` `CopyUnit`).
- Breaking `test_moe_gemm_gluon_byte_unit_lds.py`'s `k_bytes = 32` (`256`-bit) preshuffled
  BF16 test (`shape = [16, 64]`).
- Regressing any assembly hash without verified cold-bench parity, or regressing any test
  in `op_tests/triton_tests/moe/test_moe_gemm_gluon*.py`.

## Constraints

- **Bit-identical codegen gate**: `T0` (schedule tables), all functional layout values
  across the 222 `T0b` configs (checked via `tests/layout_ref_diff.py` after accounting
  for the intentional field additions/renames), `T1` symbolic tests, `T2a` runtime
  `NUM_K` tests, `T2b`/`T2c` determinism SHAs, and all 20 `T2d` assembly hashes must pass.
  `T2d` must be 20/20 `SAME` against the HEAD baseline (`bench_out/gluon_moe_regression/asm_baseline.txt`).
- **Acyclic module boundaries** (`agents/ARCHITECTURE.md`): `_packed_scale.py` imports
  only `_lang.py`; `_config.py` imports nothing from `_layout.py`; `_layout.py` owns
  `CopyUnit`, `ReadUnit`, `MfmaUnit`, `KernelLayout`, and `compute_kernel_layout`.
- **Gluon aggregate & constexpr rules** (`agents/CODING_STYLE.md`):
  - Every field stored inside `CopyUnit`, `ReadUnit`, `MfmaUnit` must be immutable and
    hashable (`tuple`, `int`, `str`, `None`, or Gluon layout objects — never bare `list`s)
    so `KernelLayout` fields serialize deterministically in `tests/layout_fields.py` and
    mangle cleanly in Triton JIT keys.
  - Read wrapped `KernelLayout` fields with `.value` in `@gluon.constexpr_function` and
    host code. Use constexpr methods to extract the specific values the JIT caller
    needs from the nested unit tuples. Direct JIT indexing tries to lower the unit
    as a Triton tuple.
- **Repository rules**: ASD-STE100 comments/docs (`aiter/ops/triton/README.md`), no `torch`
  import in `_layout.py`, GPU checks run under `locking-gpus/scripts/gpu-lock.sh` with
  `PY=/home/jinpli/workspace/home/jinpli/venv/aiter_py312/bin/python`.

## Approaches

Three designs were considered:

1. **Explicit `CopyUnit` / `ReadUnit` / `MfmaUnit` in bit space, keeping Gluon for MFMA
   layouts (Picked)**: models the three instruction-issuance stages uniformly across all 8
   combinations and `BM = 16..128`, handles `LDS shape != HBM shape` for preshuffled
   payloads and scales, eliminates FP4 `pack_divisor` special cases inside unit math, drops
   `LDS view`, keeps padding strictly on LDS allocations, and preserves 20/20 byte-identical
   `T2d` assembly hashes.
2. **Build all three stages from scratch without `DotOperandLayout` / `get_mfma_scale_layout`**:
   rejected because it duplicates Gluon's MFMA lowering and fights valid configs where MFMA
   warps/lanes split inside a storage unit (`bm16_any` B-scale `tiles_per_warp=[1, 1]`,
   `32x32` MFMA).
3. **Two-concept model (`StorageUnit` + `Fragment`)**: rejected because it blurs the three
   distinct shapes/views preshuffled scales and payloads pass through (`Copy` vs `Read` vs
   `MFMA`) and hides `num_instrs` per stage.

## Design

### 1. Canonical bit-space representation

All unit shapes and within-unit bit bases use canonical `(non-K, K)` axis order:

- `elem_bits`: `4` (`MXFP4` payload), `8` (`MXFP8` / `FP8_E4M3` payload, all E8M0 scales),
  `16` (`BF16` payload).
- Bit conservation: for every unit, `logical_shape = (unit_nonk, unit_k)` is in component
  logical elements (payload elements for payloads, scale bytes for scales), and total bits
  are `unit_nonk * unit_k * elem_bits`.
- Storage shapes `(d0, d1_bits)` measure `d0` in rows/stripes and `d1_bits` in **bits**
  (`d0 * d1_bits == unit_nonk * unit_k * elem_bits`).
  - HBM stripe height is derived directly from `CopyUnit` with no extra flag:
    `hbm_stripe_rows = copy_unit.logical_shape[0] // copy_unit.hbm_storage_shape[0]`.
    This equals `1` for every raw component (`hbm_storage_shape[0] == logical_shape[0]`),
    `16` for preshuffled payloads, `32` for K256 preshuffled scales, and `16` for BM16 A
    K512 preshuffled scales.
- **Single Gluon boundary projection**:
  - `project_bit_shape(shape_bits, storage_bits, transpose=False)`: converts `(d0, d1_bits)`
    to `[d0, d1_bits // storage_bits]` (reversed to `[d1_bits // storage_bits, d0]` for B
    payloads when `transpose=True`).
  - `project_bit_bases(bit_bases, k_dim, storage_bits)`: drops intra-element bit bases
    with `0 < b[k_dim] < storage_bits` and divides remaining `b[k_dim]` by `storage_bits`.
    For B payload (`k_dim = 0`), canonical `(nk, k_bits)` bases transpose to `[k_bits //
    storage_bits, nk]`.
  - **Coordinate space invariant**: `CopyUnit.layout`'s `bit_offset_bases` ALWAYS use
    canonical logical `(non-K, K_bits)` coordinates across all 8 combinations (where
    `K_bits` spans `[0, logical_shape[1] * elem_bits)`). Unpacked preshuffled scale
    `component_slot_lds_read_layout` tiles and projects `CopyUnit.layout[1]` directly via
    `_tile_bit_bases` and `_project_bit_bases(..., k_dim=1, storage_bits=8)`. Packed `i32`
    `component_slot_lds_read_layout` is flat row-major `i32` over `CopyUnit.lds_storage_shape`
    (`packed_scale_lds_view_layout`). Scale `via_lds=True` `BlockedLayout` derives
    `lanes_k = copy_unit.lds_storage_shape[1] // copy_width_bits` uniformly for both
    preshuffled (`2048 // 32 = 64`) and raw (`k_bits // 32 = k_storage // 4`) scales.

### 2. The three unit types

Defined as immutable `NamedTuple`s in `_layout.py`:

```python
class CopyUnit(NamedTuple):
    logical_shape: tuple[int, int]         # (unit_nonk, unit_k) in logical elements
    hbm_storage_shape: tuple[int, int]     # (stripes_or_rows, k_bits) in bits
    lds_storage_shape: tuple[int, int] | None  # unpadded LDS shape in bits, or None if reg-only
    num_instrs: int                        # power-of-2 wave copy instrs per unit
    layout: tuple[int, tuple[tuple[int, int], ...]]  # (copy_width_bits, bit_offset_bases)

class ReadUnit(NamedTuple):
    logical_shape: tuple[int, int]         # (unit_nonk, unit_k) in logical elements
    reg_storage_shape: tuple[int, int]     # (d0, d1_bits) in bits
    num_instrs: int                        # wave ds_read instrs per unit
    layout: tuple[int, object]             # (reg_storage_bits, reg_layout_desc)

class MfmaUnit(NamedTuple):
    logical_shape: tuple[int, int]         # (unit_nonk, unit_k) in logical elements
    reg_storage_shape: tuple[int, int]     # (d0, d1_bits) in bits
    num_instrs: int                        # MFMA instrs served by 1 unit
    layout: tuple[int, object, tuple[tuple[int, ...] | None, ...]]  # (reg_storage_bits, mfma_layout, scale_sel)
```

Key invariants:

- **No padding on `CopyUnit` or `ReadUnit`**: LDS bank-conflict padding
  (`interval_padding_pairs`, computed in bits as `(8192, 256)` and projected by
  `// storage_bits`) attaches solely when constructing a padded `PaddedSharedLayout` for
  raw payload LDS allocations.
- **No `LDS view` concept**: `component_slot_lds_read_layout` is purely the internal Gluon
  `SharedLinearLayout` emitted when `CopyUnit.lds_storage_shape` or LDS dtype differs from
  `ReadUnit.reg_storage_shape` or register dtype (`None` otherwise).
- **Mapping `CopyUnit.num_instrs` to warps and per-warp instructions (`via_lds=True`)**:
  Inside `CopyUnit.layout`, `bit_offset_bases` (after projection to `storage_bits`)
  partitions into:
  1. `reg_vec`: `lg2(copy_width_bits // storage_bits)` bits (per-lane vector)
  2. `lane`: `6` bits (`64` lanes = 1 wave instruction)
  3. `instr`: `lg2(num_instrs)` bits (wave instructions within one `CopyUnit`)

  Tiling `CopyUnit` above its within-unit bases (`_tile_bit_bases`) appends K-unit
  bases then non-K stripe bases. The wave-instruction pool is `CopyUnit`'s `instr` bits
  followed by the above-unit tiling bits. `_bases_to_distributed` assigns the lowest
  `lg2(num_warps)` bits of that pool to `warp` and the remaining bits to per-warp
  instruction repetitions (`reg`).

### 3. Complete unit mapping across all 8 combinations (`BM = 16..128`)

Let `elem_bits` be `4` (FP4), `8` (FP8 / scale), `16` (BF16). Wave sizes in bits:
payload copy / `ds_read_b128` = `8192` bits (`64 x 128` bits); LDS/packed scale = `2048`
bits (`64 x 32` bits); unpacked `u8` scale = `512` bits (`64 x 8` bits).

#### `CopyUnit`

| Combination | `via_lds` | `logical_shape` | `hbm_storage_shape` (bits) | `lds_storage_shape` (bits) | `num_instrs` | `copy_width_bits` & within-unit bit bases |
|---|---|---|---|---|---|---|
| **Preshuffled A/B payload** | `True` | `(unit_nonk, unit_k_bits // elem_bits)` where `unit_k_bits = min(512, k_bits)`, `unit_nonk = 8192 // unit_k_bits` (`16 x 512b`, or `32 x 256b` at `k_bits=256`, `64 x 128b` at `k_bits=128`) | `(unit_nonk // 16, 8192 // (unit_nonk // 16))` (`(1, 8192)` at `k_bits>=512`, `(2, 4096)` at `k_bits=256`) | `(unit_nonk, unit_k_bits)` (exact 8192-bit conservation; keeps current logical `PaddedSharedLayout` for bit-identical asm) | `1` | `128`, `K_bits(1..64) + NK(1,2,4,8) + K_bits(128..unit_k_bits//2) + NK(16..unit_nonk//2)` |
| **Preshuffled A/B payload** | `False` | `(instr_nk, (8192 // instr_nk) // elem_bits)` (`16x64B` for `16x16`, `32x32B` for `32x32`) | `(instr_nk // 16, 8192 // (instr_nk // 16))` | `None` | `1` | `128`, `DotOperandLayout` inner bases in logical `(non-K, K_bits)` |
| **Raw A/B payload (eligible `BM>=32`, `k_bits>=1024`, `16x16`)** | `True` | `(32, 1024 // elem_bits)` | `(32, 1024)` | `(32, 1024)` | `4` | `128`, `K_bits(1..512) + NK(1, 4, 16, 2, 8)` (LDS allocation attaches pad `(8192, 256)` bits) |
| **Raw A/B payload (ineligible: `BM=16`, `BK=128` FP4, `32x32`, 8-bit `tiles<2`)** | `True` | `(slot_nonk, slot_k_logical)` (fallback) | `(slot_nonk, slot_k_bits)` | `(slot_nonk, slot_k_bits)` | `slot_bits // 8192` | `128`, lifted from `compute_efficient_padded_shared_layout` (or `with_identity_for`) |
| **Raw A payload** | `False` | `(instr_nk, (8192 // instr_nk) // elem_bits)` | `(instr_nk, 8192 // instr_nk)` | `None` | `1` | `128`, `DotOperandLayout` inner bases in logical `(non-K, K_bits)` |
| **Preshuffled A/B scale** | `True` | `(32, 8)` (B; A `BM>=32`) / `(16, 16)` (A `BM=16`) | `(1, 2048)` | `(1, 2048)` | `1` | `32`, logical `K_bits(1,2,4) + byte_bases + NK(1,2,4,8) + K_bits(8,16)` (`byte_bases = ((16,0),(0,32))` for `32x8`, `((0,32),(0,64))` for `16x16`) |
| **Preshuffled A/B scale** | `False` | `(32, 8)` (B; A `BM>=32`) / `(16, 16)` (A `BM=16`) — always the full 2048-bit shuffle unit | `(1, 2048)` (preserves `hbm_stripe_rows == 32` or `16`) | `None` | `2048 // (64 * copy_width_bits)` (`1` when packed/`contig=4`, `2` when `contig=2`, `4` when `contig=1` e.g. `tiles=1`, mapped across warps & per-warp loads) | `copy_width_bits = 32` (packed/`contig=4`), `16` (`contig=2`), or `8` (`contig=1`); same logical bit bases as `via_lds=True` |
| **Raw A/B scale** | `True` | `(2048 // k_bits, k_bits // 8)` (`64x4`, `32x8`, `16x16`) | `(2048 // k_bits, k_bits)` | `(2048 // k_bits, k_bits)` | `1` | `32`, `K_bits(1..k_bits//2) + NK(1..(2048//k_bits)//2)` |
| **Raw A/B scale** | `False` | `(instr_nk, instr_k // 32)` (`16x4` or `32x2`) | `(instr_nk, (instr_k // 32) * 8)` | `None` | `1` | `8`, `K_bits(1,2,4) + NK(1..instr_nk//2) + K_bits(8..(instr_k//32)*4)` |

#### `ReadUnit` (`via_lds = True` only; `None` when `via_lds = False`)

| Combination | `logical_shape` | `reg_storage_shape` (bits) | `reg_storage_bits` | `num_instrs` | Mapping |
|---|---|---|---|---|---|
| **Preshuffled / Raw A/B payload** | `(instr_nk, (8192 // instr_nk) // elem_bits)` | `(instr_nk, 8192 // instr_nk)` | `storage_bits` (`8` or `16`) | `1` (`ds_read_b128`) | `DotOperandLayout` (`component_slot_lds_read_layout = None`) |
| **Preshuffled A/B scale (packed `i32`)** | `(32, 8)` / `(16, 16)` | `(1, 2048)` | `32` (`int32`) | `1` (`ds_read_b32`) | `packed_scale_layout`; `component_slot_lds_read_layout` = row-major `i32` `SharedLinearLayout` |
| **Preshuffled A/B scale (unpacked `u8`)** | `(32, 8)` / `(16, 16)` (or `(16, 8)` when `tiles=1`) | `(nonk, k * 8)` | `8` (`uint8`) | `4` (or `2` for `(16, 8)`) `ds_read_u8` | `get_mfma_scale_layout`; `component_slot_lds_read_layout` = `SharedLinearLayout` from `CopyUnit` logical bit bases |
| **Raw A/B scale** | `(instr_nk, instr_k // 32)` | `(instr_nk, (instr_k // 32) * 8)` | `8` (`uint8`) | `1` (`ds_read_u8`) | `get_mfma_scale_layout` (`component_slot_lds_read_layout = None`) |

#### `MfmaUnit`

| Combination | `logical_shape` | `reg_storage_shape` (bits) | `reg_storage_bits` | `num_instrs` | Mapping |
|---|---|---|---|---|---|
| **Payload (`16x16x128` FP4/FP8, `32x32x64` FP4/FP8, `16x16x32`/`32x32x16` BF16)** | `(instr_nk, instr_k)` | `(instr_nk, instr_k * elem_bits)` | `storage_bits` (`8` or `16`) | `1` | `DotOperandLayout`, `scale_sel = ()` |
| **Scale — unpacked `u8`** | `(instr_nk, instr_k // 32)` | `(instr_nk, (instr_k // 32) * 8)` | `8` (`uint8`) | `1` | `get_mfma_scale_layout`, `scale_sel = ()` |
| **Scale — packed `i32` (`32x8`)** | `(32, 8)` | `(32, 64)` (`[32, 2]` `i32`) | `32` (`int32`) | `4` (across `1` or `2` K-phases) | `packed_scale_dot_layout` (zero-copy reshape of `(1, 2048)` bits), `scale_sel` per K-phase |
| **Scale — packed `i32` (`16x16`, BM16 A)** | `(16, 16)` | `(16, 128)` (`[16, 4]` `i32`) | `32` (`int32`) | `4` (across `1`, `2`, or `4` K-phases) | `packed_scale_dot_layout` (zero-copy reshape of `(1, 2048)` bits), `scale_sel` per K-phase |

### 4. Preserving identical layouts and 20/20 `T2d` assembly hashes

Two specific choices keep emitted Gluon layouts and assembly **byte-identical** to HEAD:

1. **Preshuffled payload LDS storage shape**: keep `lds_storage_shape = (unit_nonk, unit_k_bits)`
   (equal to `(16, 512)` for `k_bits >= 512`, `(32, 256)` for `k_bits == 256`, `(64, 128)`
   for `k_bits == 128`, conserving 8192 bits per wave) projected to logical
   `[SLOT_M, k_storage]` / `[k_storage, SLOT_N]` with sentinel `PaddedSharedLayout`,
   rather than changing to flat-stripe LDS + `reinterpret`. (`CopyUnit` still records
   `hbm_storage_shape = (unit_nonk // 16, 8192 // (unit_nonk // 16))` in bits so HBM
   stripe math and `hbm_stripe_rows = 16` come straight from `CopyUnit`.)
2. **Scale `via_lds=True` copy layout**: keep emitting the exact `BlockedLayout`
   (`size_per_thread=[1, 4]`, `threads_per_warp=[64 // lanes_k, lanes_k]`,
   `warps_per_cta=[num_warps, 1]`, `order=[1, 0]`) derived uniformly from `CopyUnit`
   (`copy_width = copy_width_bits // 8`, `lanes_k = copy_unit.lds_storage_shape[1] // copy_width_bits`).
   Switching preshuffled scale copy from `BlockedLayout` to `DistributedLinearLayout` is
   only taken if `T2d` stays identical or if cold-bench confirms no perf regression.

### 5. Caller migration

Every caller of `component_hbm_unit_shape` and `component_slot_lds_view_layout` migrates
cleanly:

- `_layout.py`:
  - Remove `hbm_unit_shape` and `KernelLayout.component_hbm_unit_shape`; replace with
    `CopyUnit`, `ReadUnit`, `MfmaUnit`, `KernelLayout.component_copy_unit`,
    `KernelLayout.component_read_unit`, `KernelLayout.component_mfma_unit`.
  - Rename `KernelLayout.component_slot_lds_view_layout` ->
    `KernelLayout.component_slot_lds_read_layout`.
  - Add tiny helper methods on `KernelLayout` (or read unit fields directly):
    - HBM stripe height: `hbm_stripe_rows = copy_unit.logical_shape[0] // copy_unit.hbm_storage_shape[0]`
      (replaces `component_hbm_unit_shape[comp][0]` in `_payload_slot_offsets_preshuffled`,
      `_scale_stripe_offsets`, `component_hbm_offsets`, `_pipeline.py::_payload_k_advance`,
      `_lds.py::buffer_load_component`, and `scale_reg_load_contiguity` — critically,
      `scale_reg_load_contiguity` and `_pipeline.py::_scale_k_phase` MUST check
      `hbm_stripe_rows == 16` rather than `logical_shape[0] == 16`, so raw scales whose
      `CopyUnit.logical_shape` is `(16, 4)` or `(16, 16)` with `hbm_stripe_rows == 1` are
      never misclassified as BM16 preshuffled `16x16` A-scales!).
    - Scale unit shape `(unit_nonk, unit_k)`: `copy_unit.logical_shape` (replaces
      `component_hbm_unit_shape[scale]` in `_lds.py::_scale_fragments`,
      `_pipeline.py::_scale_k_phase` when `hbm_stripe_rows == 16`, and
      `_layout.py::_scale_stripe_offsets`).
    - Payload preshuffle check in `_validate.py`: `hbm_stripe_rows == 16`,
      `hbm_tile_k_elems = 128 // storage_bits` (derived from `copy_unit`).
  - Keep `payload_unit_lds_layout` working (implemented via the bit-space `CopyUnit`
    builder + projection helper) so `test_moe_gemm_gluon_byte_unit_lds.py` keeps testing
    bank conflicts directly without churn.
- `_lds.py`, `_pipeline.py`, `_validate.py`: read `component_copy_unit` /
  `component_read_unit` / `component_mfma_unit` and `component_slot_lds_read_layout`.
- Unit tests: update `test_moe_gemm_gluon_scale_layout.py` (3 lines),
  `test_moe_gemm_gluon_wait_commit.py` (`_FakeLayout`), and add dedicated unit tests
  verifying `CopyUnit`, `ReadUnit`, `MfmaUnit` fields, bit conservation, bit-to-element
  projection, `hbm_stripe_rows`, and all 8 combinations across `BM = 16..128`!

## Verification

1. **New unit tests**: dedicated tests in `op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py`
   exercising all 8 combinations (`{preshuffled, raw} x {A, B} x {payload, scale}`) across
   `BM in (16, 32, 64, 128)`, all dtypes (`MXFP4`, `MXFP8`, `FP8_E4M3`, `BF16`), both
   `via_lds in (True, False)`, `16x16` and `32x32` MFMAs, packed & unpacked scales,
   bit conservation, and exact projection to Gluon layouts.
2. **Codegen & determinism gate** (`agents/REGRESSION_TESTS.md`, against HEAD baselines):
   - `T0` schedule tables: `SAME`.
   - `T0b` layout fields: run `tests/layout_ref_diff.py` comparing against HEAD
     `layout_fields_baseline.txt` dropping only the replaced/added fields
     (`component_hbm_unit_shape`, `component_copy_unit`, `component_read_unit`,
     `component_mfma_unit`, `component_slot_lds_view_layout`,
     `component_slot_lds_read_layout`) -> **0 remaining functional diffs** across all 222
     configs. Compare `component_slot_lds_read_layout` with the baseline
     `component_slot_lds_view_layout` for the 207 cases that emit a layout.
     Check that the 15 validation cases produce the same exceptions in both dumps.
   - `T1` symbolic + config + scale_slots tests: all pass.
   - `T2a` runtime `NUM_K` tests: all pass.
   - `T2b` / `T2c` determinism shas: pass.
   - `T2d` 20-cell assembly hashes (`tests/asm_hash/asm_hash.py`): **20/20 `SAME`** against
     HEAD `asm_baseline.txt` (if any cell differs, cold-bench before/after on GPU 0 must
     confirm no perf regression).
3. **Full targeted pytest suite**: run all layout/scale/LDS/pipeline/preshuffle/safety/config
   unit tests in `op_tests/triton_tests/moe/test_moe_gemm_gluon*.py` (and compare against
   baseline outcomes).

## Left to the builder

- Exact internal helper names and module-private decomposition inside `_layout.py`.
- Exact helper representation of `reg_layout_desc` inside `ReadUnit.layout` / `MfmaUnit.layout`
  (as long as every field is hashable, immutable, and prints cleanly in `layout_fields.py`).
- Exact commit split across tasks (following stacked, green commits).
