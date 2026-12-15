# Layout

Gluon internal layouts across registers and LDS: `_layout.py` (`KernelLayout`),
`_packed_scale.py` (packed `i32` scales), `_lds.py` (staging buffers, copies and DS
reads) and `_epilogue.py` (input staging, output quant staging and stores).

HBM shuffle byte orders, MFMA instruction layouts and `WeightGuHbmLayout` live in
`SHUFFLE.md`. Tile, slot, pane, component, scale slot, `Q`, `R`, `pack_divisor`,
bit-space storage, `CopyUnit`, `ReadUnit`, `MfmaUnit`, fragment and packed scale are
defined in `CONCEPTS.md`.

## Unit-based layout model

Layout derivation is organized around predefined catalogs of three per-component
instruction units in canonical `(non-K, K)` order, with storage shapes and
bit-level bases computed in **bits** (`elem_bits = 4` FP4, `8` FP8 / E8M0 scale,
`16` BF16) and projected once to Gluon tensor elements (`// storage_bits`) at
the Gluon boundary. `compute_kernel_layout` selects `(MfmaUnit, CopyUnit, ReadUnit)`
from the catalogs and derives every Gluon layout (`component_fragment_layout`,
`component_slot_fragment_layout`, `component_lds_layout`,
`component_hbm_offset_layout`, `component_slot_lds_read_layout`,
`scale_packed_sel`) from the chosen units and tile geometry:

- **`CopyUnit`** (`component_copy_unit`): `(logical_shape, hbm_storage_shape,
  lds_storage_shape, num_instrs, layout)` for HBM -> LDS or HBM -> register copies,
  where `layout = (copy_width_bits, bit_bases)`.
  HBM contiguity is not required (raw units have `hbm_stripe_rows =
  logical_nonk // hbm_storage_shape[0] == 1`; preshuffled units have `16` for payload,
  `32` for K256 scale, or `16` for BM16 A K512 scale). No padding lives on `CopyUnit`.
  For copies through LDS, `_bases_to_distributed` assigns the
  `lg2(num_instrs)` bits and the slot-tiling bits to warps and per-warp copy
  repetitions. LDS bank-conflict padding
  (`interval_padding_pairs`) attaches only when constructing a padded `PaddedSharedLayout`
  for raw payloads.
- **`ReadUnit`** (`component_read_unit`, `None` when `via_lds=False`):
  `(logical_shape, reg_storage_shape, num_instrs, layout)`, where
  `layout = (reg_storage_bits, bit_bases)` describes the wave DS read in bit space.
  Payload reads and raw scale reads load the slot directly. Preshuffled scale reads
  use `component_slot_lds_read_layout` (derived from `CopyUnit` and `ReadUnit`) to
  reinterpret flat stripe storage as logical byte coordinates or as packed dwords.
- **`MfmaUnit`** (`component_mfma_unit`): `(logical_shape, reg_storage_shape,
  num_instrs, layout)`, where `layout = (reg_storage_bits, bit_bases)` describes
  one wave MFMA operand (or 4-instruction packed scale dword) in bit space.
  `compute_kernel_layout` derives each pane's fragment layout (`DotOperandLayout`,
  `get_mfma_scale_layout`, or `packed_scale_dot_layout` and `scale_packed_sel`)
  directly from the selected `MfmaUnit`.

## Component fields

`KernelLayout` stores the following fields in `COMPONENTS` order. Use
`Component.index()` to look up a payload or scale entry.
`compute_kernel_layout` visits each operand's payload before its scale, so the
scale layout can use the payload's MFMA fragment layout in the same pass.
In JIT code, call constexpr methods such as `component_hbm_stripe_rows`,
`scale_copy_shape` and `read_storage_bits` to get values from the unit tuples.

- `component_block_k_storage` is the K extent consumed per step in storage elements.
- `component_copy_unit` holds each component's `CopyUnit` (`None` when absent).
- `component_read_unit` holds each component's `ReadUnit` (`None` when absent or `via_lds=False`).
- `component_mfma_unit` holds each component's `MfmaUnit` (`None` when absent).
- `component_storage_shape_slot` is the storage shape of one slot.
  Payloads retain the operand's axis order. Scale slots flatten each non-K stripe
  of preshuffled units into one storage row.
- `component_storage_shape_tile` is `[num_buffers * slots_per_tile, *slot_shape]`.
- `component_hbm_offset_layout` is the distributed layout for HBM offsets.
- `component_lds_layout` is the shared-memory allocation layout.
- `component_slot_extents` gives the non-K and K extents of a full slot, with K
  in storage elements.
- `component_slot_span` gives the number of payload slots and K steps it covers.
- `component_slot_lds_read_layout` is the Gluon `SharedLinearLayout` for preshuffled
  scale reads through LDS. Other components use `None`.
- `component_slot_fragment_layout` is the register layout for a full slot.
- `component_fragment_shape` and `component_fragment_layout` describe one pane's
  MFMA operand for one K-loop step.

`component_hbm_offsets` builds the HBM offsets for payload and scale slots. Raw
data uses its tensor strides and any A row gather. Preshuffled data uses the
position of each unit in its HBM stripe and the scheme's in-unit byte order.
`LDSManager.buffer_load_component` uses those offsets for an LDS copy or a direct
register load. The LDS allocation specifies the destination order independently of
the HBM layout, including padding for eligible raw payloads.

The explicit payload unit layouts and the unpacked preshuffled scale read layout use
`_tile_bit_bases` to extend the copy bases across a slot. It appends K bases
followed by non-K bases. `_project_bit_bases` drops bit bases within a storage
element and divides along K by the storage element width. It also transposes
B payload coordinates.

## Placement and LDS budgets

`compute_kernel_layout` resolves each component's final storage placement
(`component_via_lds`, indexed in `COMPONENTS` order) from the tuning policy
`allow_component_via_lds` and whether the slot admits a direct-to-LDS copy:

- **Payload via LDS**: `allow_component_via_lds(Component(idx, False))` and
  `slot_bits >= WARP_SIZE * LDS_LANE_BITS * num_warps` (at least one
  16 B copy per thread across all warps; e.g. `BM=16, BK=256` MXFP4 has a 2048 B A slot
  < 4096 B for 4 warps and resolves to registers).
- **Scale via LDS**: `allow_component_via_lds(Component(idx, True))` and either
  `scale_preshuffled[idx]` or (`slot_bytes >= WARP_SIZE * 4` and `scale_block_k_storage % 4 == 0`).

Two LDS footprints are checked in `_validate.py::validate_resources`:

- `layout.lds_bytes <= LDS_USABLE_BYTES` (`159744 B` = `163840` cap minus
  `4096 B` `LDS_EPILOGUE_RESERVE_BYTES`): unpadded operand buffers.
- `layout.lds_padded_bytes(tc) <= LDS_CAP_BYTES` (`163840 B`): operand buffers including
  `PaddedSharedLayout` padding plus epilogue input buffers staged concurrently with the
  K-loop drain (gamma + bias). MXFP4 quant staging buffers overlay the dead pipeline
  buffers after the drain and are not added on top.

## Accumulator and payload fragment layouts

- **Accumulator (`dot_result_fragment_layout`)**:
  `gl.amd.AMDMFMALayout(version=4, instr_shape=instr, transposed=True, warps_per_cta=warps, tiles_per_warp=tiles_per_warp)`,
  pane shape `[SLOT_M, SLOT_N]`. `acc_vgprs_per_lane = BM * BN // (num_warps * 64)`
  must be `<= 256` (`validate_resources`).
- **Payload entry in `component_fragment_layout`**:
  `gl.DotOperandLayout(operand_index=idx, parent=dot_result_fragment_layout, k_width=128 // storage_bits)`.
  `k_width` is the number of storage elements in a 128-bit lane copy
  (`16` for fp4/fp8, `8` for bf16).
- **Slot and tile shapes**:
  - `component_storage_shape_slot` for the payload: `[SLOT_M, BLOCK_K // pack]` (A), `[BLOCK_K // pack, SLOT_N]` (B).
  - `component_storage_shape_tile` for the payload: `[num_buffers * num_slots, *slot_shape]`. `LDSManager.alloc`
    flattens `(buffer_idx, slot)` into one leading axis (`buf * num_slots + slot`) so each
    slot keeps the padded layout picked for its own 2-D shape.

## Payload LDS and HBM-offset layouts

### LDS layout selection

For each payload placed in LDS, `compute_kernel_layout` selects a shared layout.

1. **`select_payload_copy_unit`** picks a predefined `CopyUnit` for a preshuffled or
   eligible raw slot. `_derive_lds_layout` (`_payload_padded_layout`) tiles that unit
   across the slot and applies the padding. The slot must contain whole units along
   both axes.
2. **`gl.amd.cdna4.compute_efficient_padded_shared_layout(frag, shape, storage_dtype, True)`**
   when the unit layout does not apply.
3. **`gl.PaddedSharedLayout.with_identity_for([[WARP_SIZE * vec, vec]], shape, order)`**
   (`order = [1, 0]` for A, `[0, 1]` for B) if Triton returns `None`.

For both fallbacks, `CopyUnit` covers the full slot. Its bit bases come from the
shared-memory layout. `payload_unit_lds_layout` exposes the explicit unit layouts
for the bank-conflict checks.

### Preshuffled vs raw payload LDS layouts

The formulas below give the sizes in bytes. Convert to storage elements with
`els(nbytes) = nbytes * 8 // storage_bits` (`V = els(16) = 128 // storage_bits`,
`U = els(128)`):

- **Preshuffled payload LDS layout**
  - **CopyUnit**: one 8192-bit wave copy. The LDS shape has
    `unit_k_bits = min(512, slot_k_bits)` and `unit_nonk = 8192 // unit_k_bits`.
    The HBM shape has one storage row per 16 logical rows. The sentinel
    `[[1 << (rows*k_storage).bit_length(), 16]]` keeps the LDS allocation contiguous.
  - **`offset_bases` (LSB -> MSB)**: `K([1..V/2])`, `NK([1,2,4,8])`, `K([V..k_storage/2])`,
    `NK([16..rows/2])` — identical to the 16x16 B HBM preshuffle (`SHUFFLE.md`).
  - **Banks**: each 256 B K tile spans 64 banks (`0 mod 64`), with row `r % 16` at banks
    `4 * (r % 16) .. +3`. Every 16-lane `ds_read_b128` phase reads 16 distinct `r % 16`
    values, covering all 64 banks once with zero padding for **16-wide and 32-wide** MFMAs.
  - **Eligibility** includes `tc.preshuffled(idx, False)`, whole wave copy units
    along non-K, and `k_storage % V == 0`.
- **Raw payload LDS layout**
  - **Unit**: `32 rows x 128 B`, padded `[[els(1024), els(32)]]` (32 B pad / 1024 B).
  - **`offset_bases` (LSB -> MSB)**: `K([1..U/2])`, `NK([1,4,16,2,8])`,
    `K([U..k_storage/2])`, `NK([32..rows/2])`.
  - **Banks**: `K([1..U/2])` plus `NK([1, 4, 16])` pack `8 rows x 128 B = 1024 B` into
    one wave's `buffer_load ... lds`, filling one padding interval before the 32 B
    (8-bank) shift. Across the four intervals of a 32-row unit (`NK([2, 8])`), rows 0..3
    and 12..15 at `k=0` occupy banks `{0, 32, 8, 40, 16, 48, 24, 56}` (4 banks each),
    while rows 4..11 read in the same 16-lane phase at `k=16 B` shift by `+4` banks into
    the remaining 32 banks — conflict-free for **16-wide** MFMAs (2-way conflict for
    32-wide, where rows 20..23 read at `k=0` alongside rows 0..3).
  - **Eligibility** includes raw payloads, MFMA shape `16x16`,
    `rows % 32 == 0`, `k_storage % U == 0`, and for 8-bit storage also
    `tiles_per_warp[idx] >= 2` (proxy keeping out a measured 0.6-0.9% regression on
    `a8w4` `BLOCK_K=512`, `tiles_per_warp=(1, 1)` from extra `ds_read` base-address
    AGPR spills and B copy request order).

### HBM-offset layouts (`_bases_to_distributed`)

- **Via LDS**: `_bases_to_distributed(layout.offset_bases, contiguity, num_warps, 64, shape)`
  slices `offset_bases` directly in bit order:
  - `reg[0 : lg2(contiguity)]`: one 16 B vector per lane.
  - `lane[0 : 6]`: 64 lanes = 1024 B per `buffer_load_dwordx4 ... lds` (for
    preshuffled payloads with `k_bytes >= 64`, `16 rows x 64 B` = 4
    consecutive 256 B tiles. For raw payloads, `8 rows x 128 B` = one padding
    interval).
  - `warp[0 : lg2(num_warps)]`: warps of the CTA (zero-padded if fewer bases remain).
  - `reg[lg2(contiguity):]`: remaining upper bits (multiple loads per wave).
- **Direct to registers**: Both `component_hbm_offset_layout` and
  `component_fragment_layout` use the same payload layout.

---

## Scale layouts

### Scale slots and shapes

The scale entry in `component_slot_extents` gives `(scale_slot_nonk, scale_slot_k)`.
The scale entry in `component_block_k_storage` gives
`scale_block_k_storage = BLOCK_K // 32`. The preshuffled scale `CopyUnit` logical
shape is `(16, 16)` (2048 bits) for BM16 preshuffled A scales and `(32, 8)` (2048
bits) for other preshuffled scales. Raw scales use `(256 // scale_block_k_storage,
scale_block_k_storage)` on the LDS path and `(instr_nonk, instr_k // 32)` on the
register path. The slot span is
`component_slot_span[component.index()] = (Q, R) = (scale_slot_nonk // slot_nonk, scale_slot_k // scale_block_k_storage)`:

| Representation | Shape | Dtype | Used by |
|---|---|---|---|
| **Logical** | `[scale_slot_nonk, scale_slot_k]` | `uint8` | Unpacked `component_slot_fragment_layout`, `component_slot_lds_read_layout` |
| **Storage** (`component_storage_shape_slot`) | `[scale_slot_nonk // U, U * scale_slot_k]` | `uint8` | LDS allocation (`component_storage_shape_tile`), direct-to-LDS copy |
| **Packed** (`packed_scale_shape`) | `[scale_slot_nonk // U, U * scale_slot_k // 4]` | `int32` | `packed_scale_layout`, `packed_scale_lds_view_layout` (when `scale_is_packed(operand)` holds) |
| **Dot fragment** (`component_fragment_shape`) | `[slot_nonk, scale_block_k_storage]` (u8) or `[slot_nonk, scale_block_k_storage // len(sel)]` (i32) | `uint8` or packed `int32` | `_mfma.py::_dot` |

`U` is `hbm_stripe_rows(copy_unit)`. It is 1 for raw scales.

### LDS allocation, copy, and DS reads

1. **Allocation** uses `uint8` and `BLOCK_M/N // scale_slot_nonk` slots per tile.
   Its entry in `component_lds_layout` is a row-major `SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])`.
   In LDS, consecutive preshuffled stripes are `U * scale_slot_k` bytes apart.
   The HBM stripe stride is `U * K // 32` bytes.
2. The scale entry in `component_hbm_offset_layout` for a **direct-to-LDS copy**
   uses `_bases_to_distributed` with 4-byte (`copy_width = 4`) contiguity over
   the slot's row-major storage bases: intra-wave K bits (`[1 .. wave_k)`),
   storage row bits (`[1 .. rows)`), then any remaining K-unit bits
   (`[wave_k .. cols)`), where `wave_k = copy_unit.lds_storage_shape[1] // 8`
   (256 for preshuffled scales, `scale_block_k_storage` for raw scales). Warps
   cover stripes first and then extra K units when stripes are fewer than
   `num_warps`.
3. **DS read (`_lds.py::ds_read_component`)**:
   The reader indexes the allocation with
   `buffer_idx * (num_slots // Q) + slot // Q`. Payload and raw scales use
   `Q = R = 1` and load directly into the layout consumed by MFMA.
   - **Raw scale** uses `get_mfma_scale_layout(payload_frag, [slot_nonk, scale_block_k_storage], 32)`.
   - **Preshuffled, unpacked `u8`**: `scale_ptr.reinterpret(uint8, [scale_slot_nonk, scale_slot_k], component_slot_lds_read_layout).load(component_slot_fragment_layout)`.
     `component_slot_lds_read_layout` is `gl.SharedLinearLayout` with `offset_bases`:
     ```python
     [[16, 0], [0, 4],
      [1, 0], [2, 0], [4, 0], [8, 0],
      [0, 1], [0, 2],
      *[[0, v] for v in ramp(8, scale_slot_k)],
      *[[v, 0] for v in ramp(32, scale_slot_nonk)]]
     ```
     matching the 32-row CDNA4 bit table in `SHUFFLE.md`. The BM16 A format
     starts with `[0, 4], [0, 8]` and tiles at K=16 and non-K=16.
   - **Preshuffled, packed `i32`**: `scale_ptr.reinterpret(int32, [scale_slot_nonk // U, U * scale_slot_k // 4], component_slot_lds_read_layout).load(packed_scale_layout)`.
     `packed_scale_lds_view_layout` is a plain row-major `i32` `SharedLinearLayout` over
     `packed_scale_shape` (power-of-two `[stripes, dwords]`), reading dwords with zero
     unpacking.

### Direct-to-register scale loads

For a scale placed in registers, `LDSManager.buffer_load_component` loads directly
using its entry in `component_hbm_offset_layout`.

- **Raw** uses the scale entry in `component_fragment_layout` (`uint8`).
- **Preshuffled, packed `i32`**: `packed_scale_layout` (`hbm_ptr.to(int32*)` at `offs // 4`,
  64 contiguous dwords = 256 B per wave load).
- **Preshuffled, unpacked `u8`**: `_layout.py` copies `component_slot_fragment_layout` and hoists
  the two intra-dword byte bases that are present in `reg_bases` to the front so
  intra-dword bytes coalesce into vector loads. Fragments keep the hoisted order
  (`scale_reg_fragment_layout`) through `_scale_fragments` and the register ring
  (`_pipeline.py::_init_ring`), and `gl.convert_layout` runs at the MFMA consumer
  (`_mfma.py::_dot`, guarded by `scale_reg_needs_convert`) so the producer does not drain
  `vmcnt` right after `buffer_load`:
  - `reg_bases[:2] == [[16, 0], [0, 4]]` -> `scale_reg_load_contiguity == 4` (`buffer_load_dword`).
  - `reg_bases[:1] == [[16, 0]]` -> `scale_reg_load_contiguity == 2`.
  - `[16, 0]` absent from `reg_bases` (e.g. `tiles_per_warp == 1` puts `[16, 0]` in
    `warp_bases`, splitting a dword's row halves across warps) -> bytes `0` and `2` are
    2 B apart -> `scale_reg_load_contiguity == 1` (single-byte loads).
  - When `BLOCK_K == 128` (`scale_block_k_storage == 4`), slicing `[nonk, 8]` to `[nonk, 4]` drops
    `[0, 4]`, so the register ring already uses the scale entry in `component_fragment_layout`.
    The consumer can use it directly.
  - BM16 preshuffled A uses four contiguous bytes when both `[0, 4]` and
    `[0, 8]` are first in `reg_bases`. Otherwise it loads one byte per lane.
  - The register `CopyUnit` keeps the full 2048-bit stripe shape. Its instruction
    count is `2048 // (64 * copy_width_bits)`.

### Packed `i32` scales and byte selectors (`_packed_scale.py`)

When `scale_is_packed(operand)` holds, preshuffled scales remain `i32` dwords from HBM/LDS
straight into `gl.amd.cdna4.mfma_scaled_packed`. At BM16, the two byte bases
for A are `[0, 4]` and `[0, 8]`. With `BLOCK_K=128`, the A dword supplies four
phases with selectors `[0]`, `[1]`, `[2]`, and `[3]`. With `BLOCK_K=256`, it
supplies `[0, 1]` and `[2, 3]`. With `BLOCK_K=512`, all four selectors apply
within one step. Each operand indexes its own selector table.

For the 32-row unit, packing requires the following conditions.

1. `HAS_MFMA_SCALED_PACKED` is present in Triton.
2. `scale_preshuffled[operand]` and `slot_nonk % 32 == 0`.
3. **`packed_scale_layout(dot_operand_layout, scale_slot_nonk, scale_slot_k)` succeeds**
   over reference `u8 = get_mfma_scale_layout(dot_operand_layout, [nonk, k], 32)`:
   - Every `lane_basis` has `row < 32`, `col < 8`, `_byte == 0` -> `[0, _dword(row, col)]`
     (bits 0..5 of the 64-dword unit).
   - `reg_bases` contain both intra-dword bases `[16, 0]` (`byte=1`) and `[0, 4]` (`byte=2`),
     which fold into the `i32` dword.
   - Every remaining `reg_basis` and non-zero `warp_basis` steps whole `32 x 8` units
     (`row % 32 == 0 and col % 8 == 0` -> `[row // 32, (col // 8) * 64]`).
   - Returns `None` when e.g. `tiles_per_warp == 1` puts `[16, 0]` in `warp_bases`.
4. **`packed_scale_sel(dot_operand_layout, slot_nonk, scale_block_k_storage, k_offset)` succeeds
   for both K phases** (`k_phase in (0, 1)`, `k_offset = k_phase * scale_block_k_storage % max(8, scale_block_k_storage)`):
   - `mfma_scaled_packed` lowering issues instruction `i` with byte `sel[i % len(sel)]`
     of packed register `i // len(sel)`, so instructions sharing one packed register must
     be **consecutive** and repeat the same selector cycle.

Concrete behavior for `16x16x128` (`SLOT_M=64, warps=(2,2), tiles_per_warp=(2,2)`):

| `BLOCK_K` | `scale_block_k_storage` | `u8` step `reg_bases` | Instruction `i -> (packed_reg, byte)` | `sel` (`K_PHASE=0 / 1`) | Packed? |
|---|---|---|---|---|---|
| 128 | 4 | `[[16, 0]]` | `0:(0,0), 1:(0,1)` (phase 0); `0:(0,2), 1:(0,3)` (phase 1) | `[0, 1]` / `[2, 3]` | Yes (`dot_shape = [nonk, 2]`) |
| 256 | 8 | `[[0, 4], [16, 0]]` | `0:(0,0), 1:(0,2), 2:(0,1), 3:(0,3)` | `[0, 2, 1, 3]` / same | Yes (`dot_shape = [nonk, 2]`) |
| 512 | 16 | `[[0, 4], [0, 8], [16, 0]]` | `0:(0,0), 1:(0,2), 2:(1,0), 3:(1,2), 4:(0,1), 5:(0,3), 6:(1,1), 7:(1,3)` | `None` | **No (stays `u8`)** |

At `BLOCK_K = 512`, `u8.reg_bases` steps K-unit `[0, 8]` *before* row-half `[16, 0]`, so
the four instructions reading packed register 0 are `{0, 1, 4, 5}` (`regs = [0, 0, 1, 1,
0, 0, 1, 1]`), violating `regs[i] == i // len(sel)`.

**Slicing and reshaping in registers (`_lds.py::_scale_fragments`)**:

- A `(Q, R)` packed scale slot of shape `[scale_slot_nonk // U, U * scale_slot_k // 4]` is
  sliced per `(n, k)` into `[slot_nonk // U, U * stage_k // 4]` at offset
  `[n * slot_nonk // U, (k * scale_block_k_storage // unit_k) * 64]`.
  Here `stage_k = max(unit_k, scale_block_k_storage)` and `unit_k` is 8 for
  the 32-row format or 16 for BM16 A.
  - For `BLOCK_K = 128`, two steps of the 32-row format share the same dwords.
    `_mfma.py::_dot` selects bytes `[0, 1]` and `[2, 3]` in successive phases.
    With BM16 A, four steps share the same dwords, one byte per phase.
  - Every slice boundary is a whole register/warp step, so no dword unpacks or moves
    across lanes.
- Each slice reshapes row-major to `packed_scale_dot_shape(slot_nonk, scale_block_k_storage, sel)
  = [slot_nonk, scale_block_k_storage // len(sel)]` with `packed_scale_dot_layout` (pure basis
  relabeling: zero register motion).

---

## Epilogue layouts

- **Epilogue input staging (`_epilogue.py::_stage_epilogue_inputs`)**:
  - Enabled (`epilogue_inputs_via_lds`) when `threads >= BM`, `BN % threads == 0`, and
    `BN // threads in (1, 2, 4)` (`threads = num_warps * 64`).
  - Both 1-D LDS buffers (`[threads]` for gammas, `[BN]` for bias, `fp32`) use
    `epilogue_input_lds_layout = SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])`.
  - `buffer_load_to_shared` moves 32 or 128 bits per thread: gammas use
    `BlockedLayout([1], [64], [num_warps], [0])`; bias uses `epilogue_bias_copies = 2`
    when `BN // threads == 2` (two 32-bit copies) else `1`, with
    `BlockedLayout([epilogue_bias_per_thread // copies], [64], [num_warps], [0])`.
  - Consumers read via `gl.SliceLayout(0, dot_result_fragment_layout)` (bias) and
    `gl.SliceLayout(1, res.type.layout)` (gammas, matching post-activation layout).
- **Fused MX output quantization (`_quant.py`, `_epilogue.py`)**:
  - `quant_amax_lane_elems`: elements of one 32-column MX group held per lane (`min(32,
    (instr[0]*instr[1]) // 64)` under `SPLIT`, else `min(32, max(1, (extent_m * output_n) // threads))`),
    driving `_mx_quant_pk`'s single-reshape split-amax + hardware `v_cvt_scalef32_pk_{fp4,fp8}_f32`
    lineage.
  - **MXFP4 staging**: stages packed `uint8` payload `[rows, output_n_slot // 2]` and
    scales `[rows, output_n_slot // 32]` in `quant_staging_layout = SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])`
    so stores coalesce across lanes. Under `SPLIT`, one buffer holds `quant_staging_rows = BM`
    rows (all `mi` slots, flushed per gate/up pair after a barrier, with a barrier before
    reusing the buffer when `num_n_slots > 2`); under `INTERLEAVED`,
    `quant_staging_rotates = True` allocates two `SLOT_M`-row banks that alternate per
    pane (one barrier per pane).
  - **MXFP8**: one byte per value needs no LDS staging; converts directly to
    `result_store_layout` in registers.
- **Result stores (`result_store_layout(extent_m, extent_n, storage_bits)`)**:
  `BlockedLayout(size_per_thread=[1, vec], threads_per_warp=[lanes_m, lanes_n], warps_per_cta=[warps_m, warps_n], order=[1, 0])`
  maximizing contiguous 16 B column stores (`vec = min(128 // storage_bits, extent_n, ept)`),
  spreading lanes along N first then M, and warps along M first then N.

---

## Invariants

Keep these when modifying `_layout.py`, `_packed_scale.py`, `_lds.py`, `_epilogue.py`
or `_validate.py`:

- Import `KernelLayout` and `compute_kernel_layout` from `_layout.py`. Keep
  `_packed_scale.py` behind the layout builder.
- Run `validate_kernel_config` before deriving layouts from a tuning config.
  The host launch check and JIT tile use it through `compute_layout_and_schedule`.
- **Match HBM byte orders (`SHUFFLE.md`)**. Keep the preshuffled payload LDS bases
  byte-identical to the payload offsets in `component_hbm_offsets`. Keep
  `component_slot_lds_read_layout` byte-identical to CDNA4 MX-scale order and keep
  `k_width == 128 // storage_bits`.
- **Keep `packed_scale_dot_layout` zero-copy**: `packed_scale_dot_layout` must remain a
  row-major relabeling of `packed_scale_layout` with no cross-lane or cross-register moves.
