# Shuffle schemes

HBM tensor reordering schemes consumed and produced by the gfx950 Gluon MoE kernels.
Tile, slot, pane, component, scale slot, `Q`, `R`, `pack_divisor` and preshuffle are
defined in `CONCEPTS.md`.

## Overview

There are two byte-level HBM shuffle orders (six flags) plus one N-axis column packing
for gated activations (`WeightGuHbmLayout`):

| Scheme / flag | Direction / operand | Order & unit | Row space |
|---|---|---|---|
| `B_PRESHUFFLED` | Read B payload | 16x16 B payload (256 B) | Per expert `(E, N/16 * KB * 16)` |
| `OUT_PAYLOAD_SORTED_PRESHUFFLED` | Write GEMM1 output | 16x16 B payload (256 B) | Padded `pid_m * BLOCK_M` (`n_blocks * BLOCK_M` rows) |
| `A_PAYLOAD_SORTED_PRESHUFFLED` | Read A payload (GEMM2) | 16x16 B payload (256 B) | Padded `pid_m * BLOCK_M`, sorted (`has_gather=False`) |
| `B_SCALE_PRESHUFFLED` | Read B scale | CDNA4 MX-scale 32x8 (256 B) | Per expert `(E, N/32, K)` contiguous |
| `OUT_SCALE_SORTED_PRESHUFFLED` | Write GEMM1 MXFP8 scale | MX-scale 16x16 at BM16, 32x8 otherwise | Padded `pid_m * BLOCK_M`, MXFP8 only |
| `A_SCALE_SORTED_PRESHUFFLED` | Read A scale | MX-scale 16x16 at BM16, 32x8 otherwise | Padded `pid_m * BLOCK_M` (routing order) |
| `WeightGuHbmLayout` (`SPLIT`) | Read B / B scale / bias (GEMM1) | N-axis `[gate \| up]` halves | Per expert `[0, N/2)` + `[N/2, N)` |

---

## MFMA instruction layouts

The shuffle orders match CDNA4 wave64 MFMA operand and scale register layouts without
runtime permutation. Every MFMA instruction below has a **16 B contiguous K chunk per
lane** (`4` VGPRs = 128 bits: one 16 B chunk `v0..v3` for FP4 `16x16x128` and BF16
`16x16x32` / `32x32x16`; two separate 16 B chunks `v0..v3` and `v4..v7` for FP8
`16x16x128`). That uniform 16 B per-lane run is why the 16x16 B payload preshuffle uses
16 B as its inner K tile across all dtypes, matching one 128-bit load per lane. In every
table below, A and B share the same per-lane VGPR layout when indexed by `(non_k, k)`
(`M` for A, `N` for B).

### Scaled `16x16x128` (`v_mfma_scale_f32_16x16x128_f8f6f4`)

Lane `l` (`0..63`) maps to `non_k = l % 16` (`A [16, 128]`, `B [128, 16]`) and
`g = l // 16` (`0..3`):

**A / B payload — FP4 (`E2M1`, 4 VGPRs / lane = 16 B = 32 values, 8 per VGPR):**

| VGPRs | `lane 0..15` (`non_k = 0..15`) | `lane 16..31` (`non_k = 0..15`) | `lane 32..47` (`non_k = 0..15`) | `lane 48..63` (`non_k = 0..15`) |
|---|---|---|---|---|
| `v0..v3` (16 B) | `k = 0..31` (bytes `0..15`) | `k = 32..63` (bytes `16..31`) | `k = 64..95` (bytes `32..47`) | `k = 96..127` (bytes `48..63`) |

**A / B payload — FP8 (`E4M3` / `E5M2`, 8 VGPRs / lane = 32 B = 32 values, 4 per VGPR):**

| VGPRs | `lane 0..15` (`non_k = 0..15`) | `lane 16..31` (`non_k = 0..15`) | `lane 32..47` (`non_k = 0..15`) | `lane 48..63` (`non_k = 0..15`) |
|---|---|---|---|---|
| `v0..v3` (16 B) | `k = 0..15` | `k = 16..31` | `k = 32..47` | `k = 48..63` |
| `v4..v7` (16 B) | `k = 64..79` | `k = 80..95` | `k = 96..111` | `k = 112..127` |

**A / B scale (`E8M0`, 1 byte per MX-32 group, 1 of 4 bytes in a 32-bit `v_scale` VGPR):**

| Operand | `lane 0..15` (`non_k = 0..15`) | `lane 16..31` (`non_k = 0..15`) | `lane 32..47` (`non_k = 0..15`) | `lane 48..63` (`non_k = 0..15`) |
|---|---|---|---|---|
| `v_scale` byte `sel` | `c = 0` (`k = 0..31`) | `c = 1` (`k = 32..63`) | `c = 2` (`k = 64..95`) | `c = 3` (`k = 96..127`) |

- `{op_sel_hi[0], op_sel[0]}` (A) and `{op_sel_hi[1], op_sel[1]}` (B) pick which byte of
  each lane's 32-bit `v_scale` applies to the instruction: `00` = `[7:0]`, `01` = `[15:8]`,
  `10` = `[23:16]`, `11` = `[31:24]`.
- Across a `32 x K256` (2x2 MFMA) tile, lane `l` needs four E8M0 bytes
  `(non_k, g)`, `(non_k + 16, g)`, `(non_k, g + 4)`, `(non_k + 16, g + 4)` — the exact
  four bytes packed into dword `l` by the CDNA4 MX-scale shuffle.

### BF16 (`v_mfma_f32_16x16x32_bf16`, `v_mfma_f32_32x32x16_bf16`)

Unscaled (`4` VGPRs / lane = 16 B = 8 bf16, 2 per VGPR: `v0: +0..1`, `v1: +2..3`,
`v2: +4..5`, `v3: +6..7`):

**`16x16x32` (`A [16, 32]`, `B [32, 16]`):**

| VGPRs | `lane 0..15` (`non_k = 0..15`) | `lane 16..31` (`non_k = 0..15`) | `lane 32..47` (`non_k = 0..15`) | `lane 48..63` (`non_k = 0..15`) |
|---|---|---|---|---|
| `v0..v3` (16 B) | `k = 0..7` (bytes `0..15`) | `k = 8..15` (bytes `16..31`) | `k = 16..23` (bytes `32..47`) | `k = 24..31` (bytes `48..63`) |

**`32x32x16` (`A [32, 16]`, `B [16, 32]`):**

| VGPRs | `lane 0..15` (`non_k = 0..15`) | `lane 16..31` (`non_k = 16..31`) | `lane 32..47` (`non_k = 0..15`) | `lane 48..63` (`non_k = 16..31`) |
|---|---|---|---|---|
| `v0..v3` (16 B) | `k = 0..7` (bytes `0..15`) | `k = 0..7` (bytes `0..15`) | `k = 8..15` (bytes `16..31`) | `k = 8..15` (bytes `16..31`) |

- For every 16-wide instruction above (`16x16x128` FP4/FP8 and `16x16x32` BF16), each
  16 B slice across `lane 0..63` (`v0..v3`, and `v4..v7` for FP8) spans
  `16 rows x 64 B = 1024 B` — four consecutive 256 B tiles of the 16x16 B payload
  preshuffle. For `32x32x16` BF16, each lane's 16 B run is one row of a 256 B tile
  across two 16-row stripes (`non_k = 0..15` and `16..31`).

---

## 1. Payload preshuffle: 16x16 B order

### Byte and storage-element order

A preshuffled payload packs contiguous **256 B tiles** of 16 non-K rows (`M` for A,
`N` for B) by 16 bytes of K, walking K tiles inner and 16-row stripes outer:

```
row stripe (r // 16)         -- stride: KB * 16 bytes  (K_STORAGE * 16 storage elems)
  K tile (kb // 16)          -- stride: 256 bytes      (16 * RUN storage elems)
    row in tile (r % 16)     -- stride: 16 bytes       (RUN storage elems)
      byte in run (kb % 16)  -- stride: 1 byte         (1 storage elem for k % RUN)
```

With `KB = (K // pack_divisor) * itemsize` the K extent in bytes, logical row `r` and
K byte `kb` land at:

```
byte(r, kb) = (r // 16) * (KB * 16)
            + (kb // 16) * 256
            + (r % 16) * 16
            + (kb % 16)
```

In storage elements (`K_STORAGE = K // pack_divisor`, `RUN = 128 // storage_bits`
elements per 16 B run), storage coordinate `(r, k)` lands at:

```
elem(r, k)  = (r // 16) * (K_STORAGE * 16)
            + (k // RUN) * (16 * RUN)
            + (r % 16) * RUN
            + (k % RUN)
```

| `DtypeQuant` | Storage dtype (`operand_storage_ty`) | `pack_divisor` | `itemsize` | `RUN` (`k_width`) | Logical values per 16 B run |
|---|---|---|---|---|---|
| `MXFP4` | `uint8` (2 E2M1 / byte along K) | 2 | 1 B | 16 | 32 FP4 |
| `MXFP8`, `FP8_E4M3` | `float8e4nv` | 1 | 1 B | 16 | 16 FP8 |
| `BF16` | `bfloat16` | 1 | 2 B | 8 | 8 BF16 |

One 256 B tile and one 64-lane wave load (4 consecutive tiles = 1024 B):

```
tile (s, kt) = 256 B:                  4 tiles along K (kt .. kt+3) = 1024 B:
  row 0 : [ 16 B K run ]  <- lane  0     tile kt+0: lanes  0..15 (K bytes +0..15)
  row 1 : [ 16 B K run ]  <- lane  1     tile kt+1: lanes 16..31 (K bytes +16..31)
  ...                                    tile kt+2: lanes 32..47 (K bytes +32..47)
  row 15: [ 16 B K run ]  <- lane 15     tile kt+3: lanes 48..63 (K bytes +48..63)
```

### Why it matches 16-wide MFMA lanes (`k_width = RUN`)

With `k_width = 128 // storage_bits = RUN`, lane `l` (`row = l % 16`, `g = l // 16` in
`0..3`) loads 16 contiguous bytes of its row, so one 64-lane wave load covers one
contiguous 1024 B run (four 256 B tiles): one load for FP4 (`16x16x128`, `v0..v3`) or
BF16 (`16x16x32`, 8 bf16/lane), and two loads for FP8 (`16x16x128`, `v0..v3` at
`k = 0..63` and `v4..v7` at `k = 64..127`).

Reading an unshuffled `(E, K/pack, N)` weight straight through `DotOperandLayout` puts
consecutive lanes `stride(-2)` apart (2.8x L1 accesses, ~42% slower), which is why
`ALLOW_B_VIA_LDS=False` requires `B_PRESHUFFLED`.

### Payload preshuffle preconditions

- `B_PRESHUFFLED` / `A_PAYLOAD_SORTED_PRESHUFFLED` (`_validate.py`, `moe_op_gemm_gluon.py`):
  - `BLOCK_M/N % 16 == 0` and `SLOT_M/N % 16 == 0`.
  - `(BLOCK_K // pack_divisor) * itemsize % 16 == 0`.
  - `A_PAYLOAD_SORTED_PRESHUFFLED`: `has_gather=False`, contiguous 2-D `x`,
    `x.shape[0] >= n_blocks * block_m`, `x.shape[1] == K // pack`, 16 B-aligned row width.
  - `ALLOW_B_VIA_LDS=False` requires `B_PRESHUFFLED`.
- `OUT_PAYLOAD_SORTED_PRESHUFFLED` (`_validate.py`, `moe_op_gemm_gluon.py`):
  - `BLOCK_M % 16 == 0` and `SLOT_M % 16 == 0`.
  - Emitted `OUT_N = N // activation_reduction_n` and `output_n_slot` must each be
    divisible by `out_pack` with storage byte width a multiple of 16 B.
  - Contiguous `y` with `y.shape[1] >= n_blocks * block_m`.

---

## 2. Scale shuffle: CDNA4 MX-scale order (32x8 / K256)

### Byte order and unit anatomy

Every preshuffled E8M0 scale (MX group 32 along K, 1 byte per scale) packs contiguous
**256 B units** of **32 non-K rows by 8 scale columns (payload K256)**
(`_packed_scale.UNIT_NONK = 32`, `UNIT_K = 8`), ordered along K units and then along
32-row stripes.

With non-K row `r` (`M` for A, `N` for B), scale column `c` (`0 .. K/32 - 1`), and
stripe stride `K` bytes (`(K / 32) * 32 = K` bytes per 32-row stripe):

```
byte(r, c) = (r // 32) * K
           + (c // 8) * 256
           + (c % 4) * 64
           + (r % 16) * 4
           + ((c % 8) // 4) * 2
           + (r % 32) // 16
```

Within a 256 B unit (64 dwords), the 8 low address bits decompose directly into MFMA
lane (`dword` in `0..63`) and intra-dword byte (`byte` in `0..3`):

| Address bits | Stride (B) | Coordinate basis `[row, col]` | Field | Meaning |
|---|---|---|---|---|
| bit 0 | 1 | `[16, 0]` | `row_half = (r % 32) // 16` | 16-row half inside 32-row stripe (`im_a`) |
| bit 1 | 2 | `[0, 4]` | `k_half = (c % 8) // 4` | K128 half inside K256 unit (`ikxdl`) |
| bits 2..5 | 4..32 | `[1,0], [2,0], [4,0], [8,0]` | `n_lane = r % 16` | MFMA lane row (`0..15`) |
| bits 6..7 | 64..128 | `[0,1], [0,2]` | `k_lane = c % 4` | MFMA lane K-group (`0..3`) |
| bits 8.. | `256 * 2^i` | `[0, 8], [0, 16], ...` | `k_unit = c // 8` | K256 unit within a stripe |
| upper | `K * 2^i` (HBM) / `32*sk * 2^i` (LDS) | `[32, 0], [64, 0], ...` | `stripe = r // 32` | 32-row stripe |

In `_packed_scale.py` terms:

```
dword = (c % 4) * 16 + (r % 16)              # 0..63: 16x16x128 MFMA lane
byte  = 2 * ((c % 8) // 4) + (r % 32) // 16  # 0..3: byte inside that lane's dword
```

```
One 256 B K256 unit = 64 lane dwords:
  dword  0 .. 15:  k_lane=0 (cols 0, 4), rows {0..15} and {16..31}
  dword 16 .. 31:  k_lane=1 (cols 1, 5), rows {0..15} and {16..31}
  dword 32 .. 47:  k_lane=2 (cols 2, 6), rows {0..15} and {16..31}
  dword 48 .. 63:  k_lane=3 (cols 3, 7), rows {0..15} and {16..31}

One 32-bit dword owned by lane l = 16 * k_lane + n_lane:
  +--------+--------+--------+--------+
  | byte 0 | byte 1 | byte 2 | byte 3 |   (little-endian bits [7:0] .. [31:24])
  +--------+--------+--------+--------+
   (r0, c0) (r1, c0) (r0, c1) (r1, c1)
   where r0 = 32*s + n_lane,       r1 = r0 + 16
         c0 =  8*u + k_lane,       c1 = c0 + 4
```

One dword carries the four scales lane `l` feeds to **2 row-halves x 2 K128 steps** =
4 `16x16x128` MFMAs.

### BM16 A-scale order (16x16 / K512)

A BM16 launch uses 16 rows by 16 scale columns per 256 B unit. B weights use
the 32x8 order above. For the A unit, lane `l` still supplies row `l % 16`
and K group `l // 16`. Its four bytes serve successive K128 instructions for
that row. Bit 0 steps `[0, 4]`, and bit 1 steps `[0, 8]`.

```text
inside_unit = 4 * (16 * (c % 4) + r % 16) + (c % 16) // 4
byte(r, c) = (r // 16) * (K // 2) + (c // 16) * 256 + inside_unit
```

The sorted-scale preparation and fused GEMM1 MXFP8 output store use the same
order. BM16 uses the Torch preparation path when it needs to sort raw scales.
A producer or caller supplies complete K512 units in padded routing-block space.

### Scale shuffle preconditions

- For the 32-row format used by B and by A at BM32 and above (`_layout.py`, `_validate.py`):
  - `mfma_instr_shape == [16, 16, 128]` (host `_scale_shuffle_supported` checks `(16, 16, 128)`;
    `validate_layout` checks the instruction shape and A stripe widths, and checks `instr[2] == 128` for B).
  - `BLOCK_M/N >= SCALE_SLOT_M/N >= SLOT_M/N`, power of two, dividing `BLOCK_M/N` and
    divisible by `SLOT_M/N` and by 32 (whole 32-row stripes).
  - `SCALE_SLOT_K`: power of two, `>= max(8, BLOCK_K // 32)`, multiple of `BLOCK_K // 32`,
    and divides `K // 32` (`K % 256 == 0`).
  - At `BLOCK_K == 128`: `tiles_per_warp[operand] >= 2`, keeping both 16-row halves of a
    32-row stripe inside one wave.
  - `A_SCALE_SORTED_PRESHUFFLED`: `BLOCK_M % 32 == 0`, `SLOT_M % 32 == 0`.
  - `B_SCALE_PRESHUFFLED`: `N % 32 == 0`, `SLOT_N % 32 == 0`, `K % 256 == 0`,
    `(E, K, N // 32)` with `w_scales.transpose(-1, -2).is_contiguous()`.
  - `UNROLL_EPILOGUE=False` requires `R == 1` (`component_slot_span[2 * idx + 1][1] == 1`).
- At BM16, preshuffled A scales require a `16x16x128` MFMA, `SLOT_M = SCALE_SLOT_M = 16`, and a
  `SCALE_SLOT_K` of at least `max(16, BLOCK_K // 32)` that divides `K // 32`.
  The packed selection steps through four phases at `BLOCK_K=128` and two
  phases at `BLOCK_K=256`. A half-height tile can consume preshuffled A scales
  when it supports the launch's format. It inherits the launch's preshuffled
  output format through `OUT_SCALE_BLOCK_M`.
- `OUT_SCALE_SORTED_PRESHUFFLED` requires fused MXFP8 output. The output width must
  contain complete K512 units at BM16 and complete K256 units at larger M blocks.

---

## 3. Gate/up N-axis packing (`WeightGuHbmLayout`)

### MFMA C/D accumulator layouts

Hardware CDNA4 `v_mfma` natively places 4 contiguous **M** rows in each lane's
`acc0..acc3` (`n = l % 16` or `l % 32`). This kernel uses
`AMDMFMALayout(..., transposed=True)` (swapping A and B in `v_mfma`), which transposes
C/D so every lane holds **4 contiguous N columns** per register quad along its row `m`
(swap `m` and `n` below for the native non-transposed ISA layout):

**`16x16` (`16x16x128` FP4/FP8, `16x16x32` BF16 — 4 FP32 regs / lane, `m = l % 16`, `g = l // 16`):**

| Acc regs | `lane 0..15` (`m = 0..15`) | `lane 16..31` (`m = 0..15`) | `lane 32..47` (`m = 0..15`) | `lane 48..63` (`m = 0..15`) |
|---|---|---|---|---|
| `acc0..acc3` | `n = 0..3` | `n = 4..7` | `n = 8..11` | `n = 12..15` |

**`32x32` (`32x32x16` BF16, `32x32x64` FP4/FP8 — 16 FP32 regs / lane, `m = l % 32`, `g = l // 32`):**

| Acc regs | `lane 0..31` (`m = 0..31`) | `lane 32..63` (`m = 0..31`) |
|---|---|---|
| `acc0..acc3` | `n = 0..3` | `n = 4..7` |
| `acc4..acc7` | `n = 8..11` | `n = 12..15` |
| `acc8..acc11` | `n = 16..19` | `n = 20..23` |
| `acc12..acc15` | `n = 24..27` | `n = 28..31` |

- Under `INTERLEAVED`, each 4-register quad `acc0..acc3` holds `[g0, u0, g1, u1]`:
  splitting gate and up takes stride-2 registers (`{acc0, acc2}` vs `{acc1, acc3}`) and
  halves each lane's contiguous emitted N columns (4 -> 2).
- Under `SPLIT`, gate slot `ni`'s `acc0..acc3` holds `[g0, g1, g2, g3]` and matching up
  slot `ni + num_n_slots // 2`'s `acc0..acc3` holds `[u0, u1, u2, u3]` at the same
  `(lane, reg)`, preserving 4 contiguous emitted columns per lane quad.

### `INTERLEAVED` vs `SPLIT`

A caller-owned N-axis column order for GEMM1's fused gate+up weights, weight scales and
bias (folded to `INTERLEAVED` when `activation is None`):

| Mode | Raw N column layout (`N = 2 * I`) | Emitted channel `j` pair | Activation path |
|---|---|---|---|
| `INTERLEAVED` (0, default) | `[g0, u0, g1, u1, ...]` | columns `2j`, `2j + 1` | `_swiglu`: reshape + `tl.split` within each pane |
| `SPLIT` (1) | `[g0 .. g_{I-1}, u0 .. u_{I-1}]` | columns `j`, `I + j` | `_swiglu_pair` / fused `_last_mfma` (`_swiglu_gate` + `_swiglu_combine`) across paired N slots `(ni, ni + num_n_slots // 2)` |

Callers convert `INTERLEAVED` tensors (`w`, `w_scales`, `bias`) to `SPLIT` with
`aiter/ops/triton/_triton_kernels/moe/activations.py::gate_up_split_perm(N)` (`[0, 2, ..., 1, 3, ...]`).
Both modes emit bit-identical `I = N // 2` output channels in the same order.

### Why `SPLIT` exists

1. **Tile-level pairing**: with even `num_n_slots = 2 * P` (`P >= 1`), slots `0 .. P-1`
   hold `BLOCK_N / 2` gate columns and slots `P .. 2P-1` hold the matching up columns in
   the exact same accumulator layout, so activation is elementwise across each pair
   `(ni, ni + P)` and every gate slot `ni < P` can fuse into `_last_mfma(FUSE=True)`.
2. **Warp-local MX output quantization**: `SLOT_N` emitted columns are no longer halved
   by an interleaved split, so each warp holds `instr[1] * tiles_per_warp[1]` contiguous
   emitted columns — a multiple of 32 (`MX_GROUP`), keeping the amax reduction inside one
   wave.

### Addressing and composition with B shuffles

With `HALF_NN = num_n_slots // 2` and `HALF_BN = BLOCK_N // 2`:

- `KernelLayout.n_start(pid_n, n_slot_idx, N)`:
  - `INTERLEAVED`: `pid_n * BLOCK_N + n_slot_idx * SLOT_N`
  - `SPLIT`: `pid_n * HALF_BN + (n_slot_idx % HALF_NN) * SLOT_N + (n_slot_idx // HALF_NN) * (N // 2)`
- `KernelLayout.n_split_offs(pid_n, i, N)`: maps a 1-D `[0, BLOCK_N)` index (used when
  staging bias into LDS) to `pid_n * HALF_BN + (i // HALF_BN) * (N // 2) + i % HALF_BN`.
- **With `B_PRESHUFFLED`**: each N slot calls `n_start`; `SLOT_N % 16 == 0` and
  `N % BLOCK_N == 0` keep both halves on 16-row tile boundaries.
- **With `B_SCALE_PRESHUFFLED`**: `B_SCALE_PRESHUFFLED` already requires `SLOT_N % 32 == 0`
  (whole 32-row stripes per slot, so `HALF_BN % 32 == 0`). When `SCALE_SLOT_N <= HALF_BN`,
  each scale slot stays inside one half with no split remap; when `SCALE_SLOT_N > HALF_BN`
  (`SCALE_SLOT_N == BLOCK_N`), `scale_slot_offsets_preshuffled` sets
  `split_extent = HALF_BN` and `split_stride = N // 2`, remapping local row
  `r -> (r // HALF_BN) * (N // 2) + (r % HALF_BN)` so the first `HALF_BN // 32` stripes
  read from `[0, N/2)` and the rest from `[N/2, N)`.
- **With `OUT_PAYLOAD_SORTED_PRESHUFFLED` / `OUT_SCALE_SORTED_PRESHUFFLED`**: applied after
  gated activation over `OUT_N = N // 2`, so output bytes are identical to `INTERLEAVED`.

### `SPLIT` preconditions (`_validate.py`, `moe_op_gemm_gluon.py`)

- Even `num_n_slots >= 2` (`num_n_slots = BLOCK_N // SLOT_N`, automatically even when
  `>= 2` for power-of-two `BLOCK_N` / `SLOT_N`; together with `N % BLOCK_N == 0`, this
  implies `N % 2 == 0` and `(N // 2) % SLOT_N == 0`).
- With fused MX output quant (`MXFP4` / `MXFP8`): `(instr[1] * tiles_per_warp[1]) % 32 == 0`
  (which also implies `SLOT_N % 32 == 0` since `SLOT_N` is a multiple of
  `instr[1] * warps[1] * tiles_per_warp[1]`).
