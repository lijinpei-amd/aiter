# Concepts

Shared nomenclature across the gfx950 Gluon MoE kernels. Pipeline timing lives in
`PIPELINE.md`, Gluon internal register/LDS layouts live in `LAYOUT.md`, and HBM byte
shuffles, MFMA register layouts and `WeightGuHbmLayout` live in `SHUFFLE.md`.

* **tile**: without qualification, the CTA's `BLOCK_M * BLOCK_N * BLOCK_K` tile.
  * **half-height tile (`HALF_M_TILE`)**: a second `BLOCK_M / 2`-row tile (own config,
    layout and schedule) emitted when experts average `<= BLOCK_M / 2` rows. CTAs with
    `<= BLOCK_M / 2` routed rows run it at M block `2 * block_id` to skip empty work,
    sharing the launch's operand copies and K accumulation order. GEMM1 shares `BLOCK_N`
    and waves/EU with the full tile; GEMM2 may widen `BLOCK_N` by an integer factor so
    full-tile CTAs loop over `half_BLOCK_N / BLOCK_N` N passes.
* A **slot** is a slice of the CTA tile along an operand's non-K axis. It covers
  `SLOT_M` rows of A (indexed by `mi`) or `SLOT_N` columns of B (indexed by `ni`).
  The counts are `NUM_M_SLOTS = BLOCK_M / SLOT_M` and `NUM_N_SLOTS = BLOCK_N / SLOT_N`
  (`layout.num_slots[operand]`). The schedule tracks copies and DS reads by
  `CompSlot(component, index)`. A scale slot uses the index of the first slot it
  covers (`Schedule.buffer_load_pane`, `Schedule.ds_read_pane`, and their inverses
  `buffer_load_slots` / `ds_read_slot`).
* A **payload slot** holds the operand values for one slot at one K-loop step. Its
  logical shape is `[SLOT_M, BLOCK_K]` for A or `[BLOCK_K, SLOT_N]` for B. In storage,
  the K extent is `BLOCK_K / pack_divisor`.
* A **scale slot** holds the `scale_slot_nonk x scale_slot_k` slice of an operand's
  E8M0 scales fetched by one copy (`SCALE_SLOT_M/N`, `SCALE_SLOT_K`). Each byte scales
  32 payload elements along K at one non-K position. The scale entry in
  `component_block_k_storage` gives `scale_block_k_storage = BLOCK_K / 32` scale
  columns per step. A preshuffled scale slot can cover `Q = scale_slot_nonk / SLOT_{M,N}`
  payload slots along the non-K axis and `R = scale_slot_k / scale_block_k_storage`
  K-loop steps. `KernelLayout.component_slot_span` records `(Q, R)` per component.
  Payload slots and raw scale slots have span `(1, 1)`. One copy serves all `Q * R`
  fragments. The LDS path also shares one DS read across them.
  * **logical vs storage shape**: logical is `[scale_slot_nonk, scale_slot_k]` (`uint8`);
    the scale entry in `component_storage_shape_slot` is
    `[scale_slot_nonk / U, U * scale_slot_k]`
    (`U = 32` for preshuffled 32x8 K256 stripes, `U = 16` for BM16 A 16x16 K512 stripes,
    `U = 1` for raw row-major scales). See `LAYOUT.md` for scale shapes and `SHUFFLE.md`
    for the preshuffled byte orders.
* A **pane** is the `SLOT_M x SLOT_N` slice `Pane(m_index, n_index)` (`(mi, ni)`) whose
  accumulator combines A payload slot `mi` and B payload slot `ni` at each K-loop
  step. The CTA owns `NUM_M_SLOTS * NUM_N_SLOTS` panes visited in the pane loop.
  * **pane index (`pane_index`)**: `ni * NUM_M_SLOTS + mi` (`Pane.linear_index(num_m_slots)`),
    in `[0, NUM_M_SLOTS * NUM_N_SLOTS)` — the pane visit order, accumulator index and
    per-pane schedule key.
* **step**: one K-loop iteration advancing by `BLOCK_K`. Step `x` issues MFMAs for K
  tile `x` and DS-reads K tile `x + 1` (`PIPELINE.md`).
  * **emitted step**: one generated step body `Step(kind, index)` (`_schedule.py`),
    keyed by `StepKind` (prologue, peeled, loop, remainder, drain) and emission order.
* **component**: `Component(operand_index, is_scale)` — one of `A_PAYLOAD`, `A_SCALE`,
  `B_PAYLOAD`, `B_SCALE` (`_types.py`). Each component has its own placement (LDS or
  registers), ring buffer and copies.
  * **component index (`component_index`)**: position in
    `COMPONENTS = (A_PAYLOAD, A_SCALE, B_PAYLOAD, B_SCALE)`, in `[0, 4)`
    (`Component.index()`).
* **ring buffer (`ring`)**: a component's `D` rotating buffers (`num_buffers`,
  `Schedule.num_buffers`), each holding one step (payload) or `R` steps (scale,
  `Schedule.steps_per_buffer`). See `PIPELINE.md` for live span `L`, load-to-MFMA
  distance `F`, `buffer_period` and register-ring unrolling (`reg_buffer_period`,
  `_rotate_buffers`).
  * **LDS ring**: `D` LDS allocations indexed at runtime or compile time.
  * **register ring**: flat buffer-major tuple of `D` fragments (for scales,
    `num_slots * R` fragments per buffer) read directly by MFMA without DS reads.
* **storage / `pack_divisor` / bit-space storage**: unit storage shapes and bit-level
  offset bases are computed in bits (`elem_bits = 4` for FP4, `8` for FP8 and E8M0
  scales, `16` for BF16), so FP4 needs no `pack_divisor` special cases inside unit math.
  At the Gluon tensor boundary, bit extents and bit bases divide by the endpoint
  `storage_bits` (`8` for FP4-packed `uint8`, FP8 and unpacked `uint8` scales; `16` for
  BF16; `32` for packed `int32` scales). `pack_divisor = storage_bits / elem_bits` is `2`
  for FP4 (`uint8` packs two FP4 elements along K) and `1` otherwise.
* **instruction units (`CopyUnit`, `ReadUnit`, `MfmaUnit`)**: `(non-K, K)` tiles
  describing how a slot issues instructions at each stage of a component's dataflow,
  uniformly across `{preshuffled, raw} x {A, B} x {payload, scale}` and `BLOCK_M` 16..128.
  Units do not require HBM contiguity and carry no LDS padding. Each unit specifies
  `logical_shape` (component logical elements in `(non-K, K)` order), endpoint storage
  shape(s) in bits (`total_bits = logical_nonk * logical_k * elem_bits`), `num_instrs`
  (wave instructions per unit), and its within-unit `layout`. Tiling a unit above its
  within-unit layout covers the slot (`LAYOUT.md`):
  * **`CopyUnit`** (HBM -> LDS or HBM -> registers): carries
    `(logical_shape, hbm_storage_shape, lds_storage_shape | None, num_instrs, layout)`.
    On the LDS path, `CopyUnit`'s `num_instrs` bits and the above-unit slot-tiling bits
    form the wave-instruction pool mapped onto `warp` and per-warp copy instructions.
    LDS bank-conflict padding (`interval_padding_pairs`) attaches only when allocating
    padded LDS (`PaddedSharedLayout`), not to `CopyUnit`.
  * **`ReadUnit`** (LDS -> registers, `via_lds=True` only): carries
    `(logical_shape, reg_storage_shape, num_instrs, layout)` mapping `logical_shape` to
    `(num_instrs, reg_storage_shape)` for `ds_read`. Any Gluon `reinterpret` needed when
    `CopyUnit`'s LDS storage shape or dtype differs from `ReadUnit`'s `reg_storage_shape`
    is an internal lowering detail in `_lds.py`.
  * **`MfmaUnit`** (registers -> MFMA): carries
    `(logical_shape, reg_storage_shape, num_instrs, layout)` (plus per-phase `scale_sel`
    when packed) mapping `logical_shape` to `(num_instrs, reg_storage_shape)` for
    `mfma` / `mfma_scaled` / `mfma_scaled_packed`.
* **preshuffle**: an HBM byte order matching CDNA4 MFMA lane layouts without runtime
  permutation (full byte orders and preconditions in `SHUFFLE.md`):
  * **16x16 B payload preshuffle** (`B_PRESHUFFLED`, `A_PAYLOAD_SORTED_PRESHUFFLED`,
    `OUT_PAYLOAD_SORTED_PRESHUFFLED`): 256 B tiles of 16 non-K rows x 16 B of K,
    matching `shuffle_weight(w, (16, 16))` and kept as-is in LDS under
    the preshuffled unit of `payload_unit_lds_layout` (`SHUFFLE.md`, `LAYOUT.md`).
  * **CDNA4 MX-scale order** (`B_SCALE_PRESHUFFLED`, `A_SCALE_SORTED_PRESHUFFLED`,
    `OUT_SCALE_SORTED_PRESHUFFLED`): 256 B tiles of 32 non-K rows x 8 scale columns (K256),
    one 32-bit lane dword holding 2 row-halves x 2 K128 steps. BM16 A scales use
    16 rows x 16 scale columns (K512), with four K128 steps of one row in the dword
    (`SHUFFLE.md`, `LAYOUT.md`).
  * **Not a preshuffle**: `WeightGuHbmLayout` (`INTERLEAVED` vs `SPLIT`) packs GEMM1's
    gate/up columns along N rather than shuffling bytes (`SHUFFLE.md`).
* The **preshuffled payload LDS layout** tiles the unpadded 16-row x 16 B unit
  from `payload_unit_lds_layout`, mirroring the 16x16 B HBM preshuffle (`LAYOUT.md`).
* The **raw payload LDS layout** tiles the 32-row x 128 B unit from
  `payload_unit_lds_layout` with `[1, 4, 16, 2, 8]` row order and 32 B pad / 1024 B
  for eligible raw payloads. Other shapes use Triton's
  `compute_efficient_padded_shared_layout` (`LAYOUT.md`).
* A **fragment** is a distributed register tensor. An MFMA operand fragment holds
  the payload or scales for one slot at one K-loop step. Its shape and layout are
  `component_fragment_shape` and `component_fragment_layout`. A scale slot fragment
  holds the full scale slot in `component_slot_fragment_layout` before producing
  the `Q * R` MFMA scale fragments. An accumulator fragment holds the accumulated
  values for one pane (`LAYOUT.md`).
* **packed scale**: a preshuffled scale kept as `int32` dwords (`[nonk // U, U * k // 4]`,
  `_packed_scale.py`) from HBM/LDS straight into `gl.amd.cdna4.mfma_scaled_packed` using
  byte selectors `scale_packed_sel` when `KernelLayout.scale_is_packed(operand)` holds.
  Unpacked scales are read as `uint8` (`LAYOUT.md`).
