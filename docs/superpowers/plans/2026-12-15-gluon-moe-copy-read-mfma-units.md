# Gluon MoE Bit-space `CopyUnit`, `ReadUnit`, and `MfmaUnit` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unify gfx950 Gluon MoE layout computation in `_layout.py` around bit-space `CopyUnit`, `ReadUnit`, and `MfmaUnit` across all 8 combinations `{preshuffled, raw} x {A, B} x {payload, scale}` and `BLOCK_M` 16..128, removing `hbm_unit_shape`, `component_hbm_unit_shape`, and the `LDS view` concept while keeping emitted layouts and all 20 `T2d` assembly hashes byte-identical.

**Architecture:** `CopyUnit`, `ReadUnit`, and `MfmaUnit` are immutable `NamedTuple`s in `_layout.py` whose storage shapes and within-unit offset bases live in canonical `(non-K, K_bits)` bit space (conserving `logical_nonk * logical_k * elem_bits` bits). One boundary helper projects bit shapes and bases to Gluon tensor elements (`// storage_bits`), and `compute_kernel_layout` builds all component LDS, HBM-copy, `ds_read`, and MFMA layouts from the three units while keeping LDS padding strictly on padded `PaddedSharedLayout` allocations.

**Tech Stack:** Python 3.12, Triton/Gluon 3.9.0 (gfx950 / CDNA4), PyTorch, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-gluon-moe-copy-read-mfma-units-design.md`

## Global Constraints

- Repository: `/home/jinpli/workspace/home/jinpli/development/aiter_moe`, branch `2026-12-08-wip-moe-cg-xcd-nmajor`.
- Python & GPU locking: use `PY=/home/jinpli/workspace/home/jinpli/venv/aiter_py312/bin/python`, `PYTHONPATH=/home/jinpli/workspace/home/jinpli/development/aiter_moe`, and wrap every GPU/Triton command with `bash /home/jinpli/workspace/home/jinpli/.gemini/config/skills/locking-gpus/scripts/gpu-lock.sh` (`GPU=0 ASM_GPU=0`, single gfx950 GPU on this machine). Import `triton` before `torch` when invoking pytest directly (`"$PY" -c "import triton, sys, pytest; sys.exit(pytest.main(sys.argv[1:]))" ...`).
- Baselines already recorded on unmodified HEAD `fc6867ae` in `/home/jinpli/workspace/home/jinpli/development/aiter_moe/bench_out/gluon_moe_regression/`: `sched_baseline.txt` (`T0`), `layout_fields_baseline.txt` (`T0b`), and `asm_baseline.txt` (`T2d`, 20 cells). Do NOT overwrite these baseline files.
- Existing layouts and all 20 `T2d` assembly hashes must stay **byte-identical** to `asm_baseline.txt` (unless a diff is cold-benched with zero perf regression).
- Never put LDS padding (`interval_padding_pairs`) onto `CopyUnit` or `ReadUnit`; never re-introduce `HBM unit` or `LDS view` in docs or new symbols.
- Keep `packed_scale_lds_view_layout` in `_packed_scale.py` and `scale_shuffle_unit_shape` in `_layout.py` exported untouched for existing callers/tests.
- Follow `aiter/ops/triton/_gluon_kernels/gfx950/moe/agents/{ARCHITECTURE,CODING_STYLE,CONCEPTS,LAYOUT,REGRESSION_TESTS}.md` and `aiter/ops/triton/README.md` (no `torch` import in `_layout.py`, ASD-STE100 comments, no `Co-authored-by` AI trailer in commits).
- Every field inside `CopyUnit`, `ReadUnit`, and `MfmaUnit` must be immutable and hashable (use `tuple`, never bare `list`).

## Review Focus

1. **Raw `via_lds=False` scale `scale_reg_load_contiguity`**: `test_moe_gemm_gluon_scale_layout.py` (`tc_two`, `B_SCALE_PRESHUFFLED=False`, `BLOCK_K=128`, `ALLOW_B_SCALE_VIA_LDS=False`) expects `scale_reg_load_contiguity(1) == 2`. Raw scale's `CopyUnit.logical_shape` is `(16, 4)`, so checking `logical_shape[0] == 16` instead of `hbm_stripe_rows == 16` misclassifies it as BM16 preshuffled `16x16` and returns `1`. Pinned in Task 2.
2. **Preshuffled K256 scale `via_lds=False` unpacked with `tiles_per_warp == 1` (`contig == 1`)**: must keep `logical_shape = (32, 8)`, `hbm_storage_shape = (1, 2048)` (`hbm_stripe_rows == 32`), `copy_width_bits = 8`, `num_instrs = 4`, so `_scale_stripe_offsets`, `component_storage_shape_slot`, and `scale_reg_load_contiguity` all stay exact. Pinned in Task 1 and Task 2.
3. **Raw payload `_payload_k_advance` vs preshuffled payload**: raw `32 x 128 B` `CopyUnit` has `logical_shape[0] == 32` and `hbm_storage_shape[0] == 32` → `hbm_stripe_rows == 1`, so `_payload_k_advance` advances by `1 * k_storage`, whereas preshuffled payload has `hbm_stripe_rows == 16` → `16 * k_storage`. Pinned in Task 2.
4. **Raw `BLOCK_K=512` `via_lds=True` A-scale in `_pipeline.py::_scale_k_phase`**: its `CopyUnit.logical_shape` is `(16, 16)` with `hbm_stripe_rows == 1`; `_scale_k_phase` must check `hbm_stripe_rows == 16 and unit_k == 16` so only BM16 preshuffled A-scales take the 4-phase K512 branch. Pinned in Task 2.
5. **Sub-64-byte preshuffled payload (`k_bytes = 32`, `k_bits = 256`) & absent scales (`BF16`/`FP8_E4M3`)**: `payload_unit_lds_layout([16, 64], 1, 16, preshuffled=True)` must conserve `8192` bits (`logical_shape = (32, 16)`, `hbm_storage_shape = (2, 4096)`, `lds_storage_shape = (32, 256)`) with no duplicate `NK(16)` basis; unscaled dtypes (`BF16`, `FP8_E4M3`) must store `None` in `component_copy_unit`, `component_read_unit`, and `component_mfma_unit` for scale components. Pinned in Task 1 and Task 2.

---

### Task 1: Define `CopyUnit`, `ReadUnit`, `MfmaUnit` and bit-space helpers in `_layout.py`

**Files:**
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/_layout.py` (imports, `__all__`, constants, lines 1–175)
- Create: `op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py`

**Interfaces:**
- Produces (exported in `_layout.py.__all__` or module-level):
  - `CopyUnit(NamedTuple)`: `(logical_shape, hbm_storage_shape, lds_storage_shape, num_instrs, layout)` where `layout = (copy_width_bits, bit_offset_bases)` and `bit_offset_bases: tuple[tuple[int, int], ...]` is in canonical logical `(non-K, K_bits)` coordinates.
  - `ReadUnit(NamedTuple)`: `(logical_shape, reg_storage_shape, num_instrs, layout)` where `layout = (reg_storage_bits, reg_layout)`.
  - `MfmaUnit(NamedTuple)`: `(logical_shape, reg_storage_shape, num_instrs, layout)` where `layout = (reg_storage_bits, reg_layout, scale_sel)` and `scale_sel: tuple[tuple[int, ...] | None, ...]`.
  - `hbm_stripe_rows(copy_unit: CopyUnit) -> int`: returns `copy_unit.logical_shape[0] // copy_unit.hbm_storage_shape[0]`.
  - `_component_elem_bits(func_cfg, component) -> int`: returns `8` for scales, `4` for `MXFP4` payload, `8` for `MXFP8`/`FP8_E4M3` payload, `16` for `BF16` payload.
  - `_project_bit_shape(shape_bits: tuple[int, int], storage_bits: int, transpose: bool = False) -> list[int]`
  - `_project_bit_bases(bit_bases, k_dim: int, storage_bits: int) -> list[list[int]]`
  - `_tile_bit_bases(slot_shape_bits: tuple[int, int], unit_shape_bits: tuple[int, int], unit_bit_bases) -> list[tuple[int, int]]`
  - `_build_payload_copy_unit(slot_nonk, slot_k_bits, elem_bits, preshuffled, via_lds, instr, raw_unit_eligible, fallback_lds=None) -> CopyUnit`
  - `_build_scale_copy_unit(block_m, operand, slot_k_bits, preshuffled, via_lds, instr, copy_width_bits) -> CopyUnit`
  - `_build_read_unit(is_scale, preshuffled, copy_unit, instr, elem_bits, storage_bits, slot_frag_layout, is_packed, tiles_per_warp_nk) -> ReadUnit`
  - `_build_mfma_unit(is_scale, instr, elem_bits, storage_bits, mfma_layout, copy_unit, scale_sel) -> MfmaUnit`
  - `payload_unit_lds_layout(shape, nk_dim, storage_bits, preshuffled)` re-implemented via the bit-space `CopyUnit` builder + `_tile_bit_bases` + `_project_bit_bases` + raw LDS padding `(8192, 256)` bits.

- [x] **Step 1: Write failing unit tests in `op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py`**

```python
import pytest
from aiter.ops.triton._gluon_kernels.gfx950.moe._layout import (
    CopyUnit,
    MfmaUnit,
    ReadUnit,
    _build_payload_copy_unit,
    _build_scale_copy_unit,
    _project_bit_bases,
    _project_bit_shape,
    _tile_bit_bases,
    hbm_stripe_rows,
    payload_unit_lds_layout,
)


def _assert_conserves_bits(unit, elem_bits):
    total = unit.logical_shape[0] * unit.logical_shape[1] * elem_bits
    if isinstance(unit, CopyUnit):
        assert unit.hbm_storage_shape[0] * unit.hbm_storage_shape[1] == total
        if unit.lds_storage_shape is not None:
            assert unit.lds_storage_shape[0] * unit.lds_storage_shape[1] == total
        copy_width_bits, bit_bases = unit.layout
        assert 64 * copy_width_bits * unit.num_instrs == total
        assert (1 << len(bit_bases)) == total
        assert hash(unit) is not None
    else:
        assert unit.reg_storage_shape[0] * unit.reg_storage_shape[1] == total
        assert hash(unit) is not None


@pytest.mark.parametrize("elem_bits,storage_bits", [(4, 8), (8, 8), (16, 16)])
def test_preshuffled_payload_copy_unit_bit_conservation_and_projection(
    elem_bits, storage_bits
):
    u = _build_payload_copy_unit(
        slot_nonk=64, slot_k_bits=1024, elem_bits=elem_bits,
        preshuffled=True, via_lds=True, instr=(16, 16, 128), raw_unit_eligible=False,
    )
    _assert_conserves_bits(u, elem_bits)
    assert u.logical_shape == (16, 512 // elem_bits)
    assert u.hbm_storage_shape == (1, 8192)
    assert u.lds_storage_shape == (16, 512)
    assert u.num_instrs == 1
    assert hbm_stripe_rows(u) == 16
    assert _project_bit_shape(u.lds_storage_shape, storage_bits, transpose=False) == [
        16, 512 // storage_bits
    ]
    assert _project_bit_shape(u.lds_storage_shape, storage_bits, transpose=True) == [
        512 // storage_bits, 16
    ]


def test_preshuffled_payload_copy_unit_below_64_bytes_k32():
    # BF16 k_bytes = 32 -> k_bits = 256, rows = 64 -> 1 wave = (32, 256) bits
    u = _build_payload_copy_unit(
        slot_nonk=64, slot_k_bits=256, elem_bits=16,
        preshuffled=True, via_lds=True, instr=(32, 32, 16), raw_unit_eligible=False,
    )
    _assert_conserves_bits(u, 16)
    assert u.logical_shape == (32, 16)
    assert u.hbm_storage_shape == (2, 4096)
    assert u.lds_storage_shape == (32, 256)
    assert hbm_stripe_rows(u) == 16
    lds = payload_unit_lds_layout([16, 64], 1, 16, preshuffled=True)
    assert lds is not None
    # Verify no duplicate bases in projected offset_bases
    bases = [tuple(b) for b in lds.offset_bases]
    assert len(bases) == len(set(bases)) == 10


@pytest.mark.parametrize("elem_bits,storage_bits", [(4, 8), (8, 8), (16, 16)])
def test_raw_payload_copy_unit_32x1024_bits(elem_bits, storage_bits):
    u = _build_payload_copy_unit(
        slot_nonk=64, slot_k_bits=1024, elem_bits=elem_bits,
        preshuffled=False, via_lds=True, instr=(16, 16, 128), raw_unit_eligible=True,
    )
    _assert_conserves_bits(u, elem_bits)
    assert u.logical_shape == (32, 1024 // elem_bits)
    assert u.hbm_storage_shape == (32, 1024)
    assert u.lds_storage_shape == (32, 1024)
    assert u.num_instrs == 4
    assert hbm_stripe_rows(u) == 1


@pytest.mark.parametrize(
    "block_m,operand,expected_shape,expected_stripe",
    [(16, 0, (16, 16), 16), (16, 1, (32, 8), 32), (32, 0, (32, 8), 32), (128, 1, (32, 8), 32)],
)
@pytest.mark.parametrize("via_lds,cw_bits,expected_instrs", [(True, 32, 1), (False, 32, 1), (False, 16, 2), (False, 8, 4)])
def test_preshuffled_scale_copy_unit_all_bm_and_contiguities(
    block_m, operand, expected_shape, expected_stripe, via_lds, cw_bits, expected_instrs
):
    u = _build_scale_copy_unit(
        block_m=block_m, operand=operand, slot_k_bits=128,
        preshuffled=True, via_lds=via_lds, instr=(16, 16, 128), copy_width_bits=cw_bits,
    )
    _assert_conserves_bits(u, 8)
    assert u.logical_shape == expected_shape
    assert u.hbm_storage_shape == (1, 2048)
    assert u.lds_storage_shape == ((1, 2048) if via_lds else None)
    assert u.num_instrs == expected_instrs
    assert hbm_stripe_rows(u) == expected_stripe
    # Logical bit bases project cleanly to uint8 CDNA4 byte order
    u8_bases = _project_bit_bases(u.layout[1], k_dim=1, storage_bits=8)
    expected_byte_bases = [[0, 4], [0, 8]] if expected_stripe == 16 else [[16, 0], [0, 4]]
    assert u8_bases[:2] == expected_byte_bases
    assert u8_bases[2:] == [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]]


@pytest.mark.parametrize("k_bits,expected_shape", [(32, (64, 4)), (64, (32, 8)), (128, (16, 16))])
def test_raw_scale_copy_unit_via_lds_and_reg(k_bits, expected_shape):
    u_lds = _build_scale_copy_unit(
        block_m=64, operand=0, slot_k_bits=k_bits,
        preshuffled=False, via_lds=True, instr=(16, 16, 128), copy_width_bits=32,
    )
    _assert_conserves_bits(u_lds, 8)
    assert u_lds.logical_shape == expected_shape
    assert u_lds.hbm_storage_shape == (expected_shape[0], k_bits)
    assert u_lds.lds_storage_shape == (expected_shape[0], k_bits)
    assert u_lds.num_instrs == 1
    assert hbm_stripe_rows(u_lds) == 1

    u_reg = _build_scale_copy_unit(
        block_m=16, operand=0, slot_k_bits=k_bits,
        preshuffled=False, via_lds=False, instr=(16, 16, 128), copy_width_bits=8,
    )
    _assert_conserves_bits(u_reg, 8)
    assert u_reg.logical_shape == (16, 4)
    assert u_reg.hbm_storage_shape == (16, 32)
    assert u_reg.lds_storage_shape is None
    assert u_reg.num_instrs == 1
    assert hbm_stripe_rows(u_reg) == 1
```

- [x] **Step 2: Run the new test to verify it fails**

Run:
```bash
PYTHONPATH=/home/jinpli/workspace/home/jinpli/development/aiter_moe \
  bash /home/jinpli/workspace/home/jinpli/.gemini/config/skills/locking-gpus/scripts/gpu-lock.sh \
  /home/jinpli/workspace/home/jinpli/venv/aiter_py312/bin/python -c \
  "import triton, sys, pytest; sys.exit(pytest.main(sys.argv[1:]))" \
  op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py -v
```
Expected: FAIL (`ImportError: cannot import name 'CopyUnit'`).

- [x] **Step 3: Implement `CopyUnit`, `ReadUnit`, `MfmaUnit`, bit-space helpers, and bit-space `payload_unit_lds_layout` in `_layout.py`**

In `aiter/ops/triton/_gluon_kernels/gfx950/moe/_layout.py`:
- Add bit-space constants: `LDS_LANE_BITS = 128`, `LDS_WAVE_PAYLOAD_BITS = 8192`, `LDS_WAVE_SCALE_BITS = 2048`, `LDS_UNIT_K_BITS = 1024`, `LDS_PAD_INTERVAL_BITS = 8192`, `LDS_PAD_BITS = 256`, `PAYLOAD_HBM_TILE_NONK = 16`, `PAYLOAD_HBM_TILE_K_BITS = 128`.
- Define `CopyUnit`, `ReadUnit`, `MfmaUnit` as `typing.NamedTuple`s (matching the spec's exact field names and hashable tuple contents) and export them in `__all__` along with `hbm_stripe_rows`.
- Implement `@gluon.constexpr_function` helpers: `hbm_stripe_rows`, `_component_elem_bits`, `_project_bit_shape`, `_project_bit_bases`, `_tile_bit_bases`, `_build_payload_copy_unit`, `_build_scale_copy_unit`, `_build_read_unit`, `_build_mfma_unit`.
- Note for `_build_payload_copy_unit`:
  - Preshuffled `via_lds=True`: requires `slot_k_bits % 128 == 0` and `slot_nonk % 16 == 0` and `slot_nonk * slot_k_bits >= 8192`. Set `unit_k_bits = min(512, slot_k_bits)`, `unit_nonk = 8192 // unit_k_bits`; return `None` if `slot_nonk % unit_nonk != 0`. `hbm_storage_shape = (unit_nonk // 16, 8192 // (unit_nonk // 16))`, `lds_storage_shape = (unit_nonk, unit_k_bits)`, `num_instrs = 1`, `bit_offset_bases = K_bits(1..64) + NK(1,2,4,8) + K_bits(128..unit_k_bits//2) + NK(16..unit_nonk//2)`.
  - Raw `via_lds=True` eligible: requires `slot_nonk % 32 == 0` and `slot_k_bits % 1024 == 0`; `logical_shape = (32, 1024 // elem_bits)`, `hbm_storage_shape = (32, 1024)`, `lds_storage_shape = (32, 1024)`, `num_instrs = 4`, `bit_offset_bases = K_bits(1..512) + NK(1, 4, 16, 2, 8)`.
  - Raw `via_lds=True` fallback (`fallback_lds is not None`): lifts `fallback_lds.offset_bases` into canonical `(non-K, K_bits)` bit bases (prepending `K_bits(1..storage_bits//2)` and multiplying K-axis basis components by `storage_bits`), `logical_shape = (slot_nonk, slot_k_bits // elem_bits)`, `hbm_storage_shape = lds_storage_shape = (slot_nonk, slot_k_bits)`, `num_instrs = (slot_nonk * slot_k_bits) // 8192`.
  - `via_lds=False`: `unit_nonk = instr[0]` (or `instr[1]` for B, both equal for `16x16`/`32x32`), `unit_k_bits = 8192 // unit_nonk`, `lds_storage_shape = None`, `num_instrs = 1`, `hbm_storage_shape = (unit_nonk // 16, 8192 // (unit_nonk // 16))` if preshuffled else `(unit_nonk, unit_k_bits)`.
- Re-implement `payload_unit_lds_layout(shape, nk_dim, storage_bits, preshuffled)` by calling `_build_payload_copy_unit` (with `elem_bits = storage_bits`, `raw_unit_eligible = not preshuffled`), tiling via `_tile_bit_bases`, projecting via `_project_bit_bases`, and attaching sentinel padding when preshuffled or `[LDS_PAD_INTERVAL_BITS // storage_bits, LDS_PAD_BITS // storage_bits]` when raw.

- [x] **Step 4: Run unit tests to verify they pass**

Run:
```bash
PYTHONPATH=/home/jinpli/workspace/home/jinpli/development/aiter_moe \
  bash /home/jinpli/workspace/home/jinpli/.gemini/config/skills/locking-gpus/scripts/gpu-lock.sh \
  /home/jinpli/workspace/home/jinpli/venv/aiter_py312/bin/python -c \
  "import triton, sys, pytest; sys.exit(pytest.main(sys.argv[1:]))" \
  op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py \
  op_tests/triton_tests/moe/test_moe_gemm_gluon_byte_unit_lds.py -v
```
Expected: PASS (all tests in both files pass).

- [x] **Step 5: Commit Task 1**

```bash
git add aiter/ops/triton/_gluon_kernels/gfx950/moe/_layout.py op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py
git commit -m "[Gluon][MoE] Add bit-space CopyUnit, ReadUnit, and MfmaUnit builders"
```

---

### Task 2: Unify `compute_kernel_layout` and `KernelLayout` around `CopyUnit` / `ReadUnit` / `MfmaUnit` and migrate all callers

**Files:**
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/_layout.py` (`compute_kernel_layout`, `KernelLayout` fields and methods, remove `hbm_unit_shape` and `component_hbm_unit_shape`, rename `component_slot_lds_view_layout` -> `component_slot_lds_read_layout`)
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/_lds.py` (`_scale_fragments` lines 113–122, `buffer_load_component` lines 292–306, `ds_read_component` lines 316–325)
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/_pipeline.py` (`_payload_k_advance` lines 267–272, `_scale_k_phase` lines 275–281)
- Modify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/_validate.py` (`validate_layout` lines 429–448)
- Modify: `op_tests/triton_tests/moe/test_moe_gemm_gluon_scale_layout.py` (lines 171, 236, 331–332)
- Modify: `op_tests/triton_tests/moe/test_moe_gemm_gluon_wait_commit.py` (`_FakeLayout` lines 100–103)
- Modify: `op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py`

**Interfaces:**
- Consumes: `CopyUnit`, `ReadUnit`, `MfmaUnit`, `hbm_stripe_rows`, and bit-space builders from Task 1.
- Produces on `KernelLayout`:
  - `component_copy_unit: gl.constexpr` — 4-tuple of `CopyUnit | None` (`None` when component absent)
  - `component_read_unit: gl.constexpr` — 4-tuple of `ReadUnit | None` (`None` when absent or `not via_lds`)
  - `component_mfma_unit: gl.constexpr` — 4-tuple of `MfmaUnit | None` (`None` when absent)
  - `component_slot_lds_read_layout: gl.constexpr` — 4-tuple of `gl.SharedLinearLayout | None` (renamed from `component_slot_lds_view_layout`)
  - `hbm_stripe_rows(self, comp) -> int` helper method (or use module-level `hbm_stripe_rows(self.component_copy_unit[comp])`)
  - Removed: `hbm_unit_shape`, `KernelLayout.component_hbm_unit_shape`, `KernelLayout.component_slot_lds_view_layout`.

- [x] **Step 1: Add failing `KernelLayout` integration & Review Focus tests to `test_moe_gemm_gluon_layout_units.py`**

Add tests pinning every Review Focus item and all 8 combinations across `BM in (16, 32, 64, 128)`:
```python
def test_kernel_layout_exposes_units_and_drops_hbm_unit_and_lds_view():
    # Assert KernelLayout has component_copy_unit, component_read_unit,
    # component_mfma_unit, component_slot_lds_read_layout, and does NOT have
    # component_hbm_unit_shape or component_slot_lds_view_layout.

@pytest.mark.parametrize("block_m", [16, 32, 64, 128])
@pytest.mark.parametrize("preshuffled", [False, True])
@pytest.mark.parametrize("dq_a,dq_b", [
    (DtypeQuant.MXFP4, DtypeQuant.MXFP4),
    (DtypeQuant.MXFP8, DtypeQuant.MXFP4),
    (DtypeQuant.MXFP8, DtypeQuant.MXFP8),
    (DtypeQuant.BF16, DtypeQuant.BF16),
])
def test_all_combinations_bm16_to_128_build_valid_units(block_m, preshuffled, dq_a, dq_b):
    # Build valid KernelTuningConfig for each (block_m, preshuffled, dq_a, dq_b).
    # For absent scales (BF16), assert copy/read/mfma units are None.
    # For present components, assert CopyUnit & MfmaUnit conserve bits,
    # ReadUnit is None iff not component_via_lds[comp] and conserves bits when present.

def test_review_focus_raw_reg_scale_contiguity_is_2():
    # Raw B scale (BLOCK_K=128, ALLOW_B_SCALE_VIA_LDS=False, B_SCALE_PRESHUFFLED=False):
    # hbm_stripe_rows == 1, CopyUnit.logical_shape == (16, 4), scale_reg_load_contiguity(1) == 2.

def test_review_focus_unpacked_tiles_per_warp_1_k256_scale_keeps_32x8_unit():
    # Preshuffled B scale via reg with tiles_per_warp=(1, 1) (bm16_any shape):
    # CopyUnit.logical_shape == (32, 8), hbm_storage_shape == (1, 2048),
    # hbm_stripe_rows == 32, num_instrs == 4, copy_width_bits == 8,
    # component_storage_shape_slot[3] == [slot_n // 32, 32 * scale_slot_k].

def test_review_focus_payload_k_advance_raw_vs_preshuffled():
    # Raw 32x128 B payload has CopyUnit.logical_shape[0] == 32, hbm_stripe_rows == 1,
    # _payload_k_advance == k_storage (NOT 32 * k_storage).
    # Preshuffled payload has hbm_stripe_rows == 16, _payload_k_advance == 16 * k_storage.

def test_review_focus_scale_k_phase_raw_bk512_vs_bm16_preshuffled():
    # Raw BLOCK_K=512 via-LDS A scale has logical_shape == (16, 16) with hbm_stripe_rows == 1.
    # BM16 preshuffled A scale has logical_shape == (16, 16) with hbm_stripe_rows == 16,
    # stepping 4 phases (0, 1, 2, 3) at BLOCK_K=128 and 2 phases (0, 1) at BLOCK_K=256.
```

- [x] **Step 2: Run the new tests to verify they fail**

Run: same pytest command on `op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py -v`.
Expected: FAIL (`KernelLayout` still has `component_hbm_unit_shape` and lacks `component_copy_unit`).

- [x] **Step 3: Refactor `compute_kernel_layout`, `KernelLayout`, `_lds.py`, `_pipeline.py`, `_validate.py`, and existing unit tests**

1. In `_layout.py`:
   - Remove `hbm_unit_shape` (and from `__all__`); `scale_slot_extents` calls `scale_shuffle_unit_shape(tc.BLOCK_M.value, operand)` when `preshuffled` else `(1, 1)`.
   - In `compute_kernel_layout`:
     - Build `component_copy_unit`, `component_read_unit`, `component_mfma_unit` in `COMPONENTS` order (`None` for absent scales).
     - Derive payload `component_lds_layout` and `copy_layout` from `CopyUnit` + `_tile_bit_bases` + `_project_bit_bases` (attaching `(8192 // bits, 256 // bits)` padding for eligible raw payload LDS, sentinel for preshuffled payload, or `compute_efficient_padded_shared_layout` / `with_identity_for` fallback wrapped as a slot-sized `CopyUnit`).
     - Derive scale `component_storage_shape_slot` using `stripe_nonk = hbm_stripe_rows(copy_unit)`.
     - Derive scale `via_lds=True` `copy_layout` uniformly from `CopyUnit`: `copy_width = copy_unit.layout[0] // 8`, `lanes_k = copy_unit.lds_storage_shape[1] // copy_unit.layout[0]`, `BlockedLayout([1, copy_width], [WARP_SIZE // lanes_k, lanes_k], [num_warps, 1], [1, 0])`.
     - Derive unpacked preshuffled scale `component_slot_lds_read_layout` directly from `CopyUnit.layout[1]` via `_tile_bit_bases` + `_project_bit_bases(..., k_dim=1, storage_bits=8)` → `gl.SharedLinearLayout`.
     - After packed-scale resolution (`packed_scale_layout` / `packed_scale_sel` / `packed_scale_dot_layout` using `copy_unit.logical_shape`), finalize `ReadUnit` (`None` if `not via_lds`), `MfmaUnit`, `component_slot_lds_read_layout` (`packed_scale_lds_view_layout` when packed and `via_lds`), and register-path `CopyUnit` (`copy_width_bits` = `32` if packed else `8 * contiguity`, `num_instrs = 2048 // (64 * copy_width_bits)` for preshuffled reg scales).
   - Update `KernelLayout` fields: replace `component_hbm_unit_shape` with `component_copy_unit`, `component_read_unit`, `component_mfma_unit`; rename `component_slot_lds_view_layout` -> `component_slot_lds_read_layout`.
   - Update `KernelLayout` methods:
     - `scale_reg_load_contiguity(self, idx)`: check `hbm_stripe_rows(self.component_copy_unit.value[2 * idx + 1]) == 16` (NOT `logical_shape[0] == 16`!).
     - `_payload_slot_offsets_preshuffled`: `UNIT_NONK = hbm_stripe_rows(copy_unit)` (`16`), `UNIT_K = PAYLOAD_HBM_TILE_K_BITS // storage_bits` (`128 // storage_bits`, i.e. `copy_unit.layout[0] // storage_bits`).
     - `_scale_stripe_offsets`: `UNIT_NONK, UNIT_K = self.component_copy_unit[comp].logical_shape`.
     - `component_hbm_offsets`: `preshuffled = hbm_stripe_rows(self.component_copy_unit[comp]) > 1`.
2. In `_lds.py`:
   - `_scale_fragments`: `unit_nonk, unit_k = layout.component_copy_unit[2 * operand + 1].logical_shape`.
   - `buffer_load_component`: `is_scale and hbm_stripe_rows(layout.component_copy_unit[comp]) > 1` (import `hbm_stripe_rows` from `_layout.py`).
   - `ds_read_component`: read `layout.component_slot_lds_read_layout[comp]`.
3. In `_pipeline.py`:
   - `_payload_k_advance`: `unit_nonk = hbm_stripe_rows(maybe_unwrap(layout.component_copy_unit)[2 * operand])`.
   - `_scale_k_phase`: `a_scale_unit = maybe_unwrap(layout.component_copy_unit)[_A_SCALE_INDEX.value]`; check `a_scale_unit is not None and hbm_stripe_rows(a_scale_unit) == 16 and a_scale_unit.logical_shape[1] == 16`.
4. In `_validate.py`:
   - `validate_layout` preshuffled payload loop (line 435): `copy_unit = layout.component_copy_unit.value[2 * idx]`, `unit_nonk = hbm_stripe_rows(copy_unit)`, `unit_k = copy_unit.layout[0] // fc.operand_storage_ty(idx).primitive_bitwidth` (16 rows, 16 B).
5. In unit tests:
   - `test_moe_gemm_gluon_scale_layout.py`: lines 171 & 236 `component_slot_lds_view_layout` -> `component_slot_lds_read_layout`; lines 331–332 assert `layout.component_copy_unit.value[1].logical_shape == (16, 16)` and `layout.component_copy_unit.value[3].logical_shape == (32, 8)` (plus `hbm_stripe_rows` == 16 and 32).
   - `test_moe_gemm_gluon_wait_commit.py`: replace `_FakeLayout.component_hbm_unit_shape` with `component_copy_unit` returning 4 minimal raw `CopyUnit`s (so `hbm_stripe_rows == 1`).

- [x] **Step 4: Run fast gate (`T0`, `T0b` diff check) and unit tests**

Run:
```bash
PY=/home/jinpli/workspace/home/jinpli/venv/aiter_py312/bin/python \
GPU=0 ASM_GPU=0 \
bash /home/jinpli/workspace/home/jinpli/.gemini/config/skills/locking-gpus/scripts/gpu-lock.sh \
bash -c '
  cd /home/jinpli/workspace/home/jinpli/development/aiter_moe/aiter/ops/triton/_gluon_kernels/gfx950/moe
  tests/gate.sh after_units --fast || true
  "$PY" tests/layout_ref_diff.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/bench_out/gluon_moe_regression/layout_fields_baseline.txt \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/bench_out/gluon_moe_regression/layout_fields_after_units.txt \
    --drop-field component_hbm_unit_shape \
    --drop-field component_copy_unit \
    --drop-field component_read_unit \
    --drop-field component_mfma_unit \
    --drop-field component_slot_lds_view_layout \
    --drop-field component_slot_lds_read_layout
'
```
Expected: `T0 schedule SAME`, and `layout_ref_diff.py` prints `222 cases, 0 with other differences` (exit 0). Compare `component_slot_lds_read_layout` in `after_units` with `component_slot_lds_view_layout` in `baseline` for the 207 cases that emit a layout. Check the other 15 cases for identical validation errors. Run pytest on `test_moe_gemm_gluon_layout_units.py`, `test_moe_gemm_gluon_byte_unit_lds.py`, `test_moe_gemm_gluon_scale_layout.py`, `test_moe_gemm_gluon_scale_slots.py`, `test_moe_gemm_gluon_config.py`, `test_moe_gemm_gluon_safety.py`, `test_moe_gemm_gluon_wait_commit.py`, `test_moe_gemm_gluon_buffered_schedule.py`.

- [x] **Step 5: Commit Task 2**

```bash
git add aiter/ops/triton/_gluon_kernels/gfx950/moe/{_layout.py,_lds.py,_pipeline.py,_validate.py} \
  op_tests/triton_tests/moe/{test_moe_gemm_gluon_layout_units.py,test_moe_gemm_gluon_scale_layout.py,test_moe_gemm_gluon_wait_commit.py}
git commit -m "[Gluon][MoE] Build component layouts from CopyUnit, ReadUnit, and MfmaUnit"
```

---

### Task 3: Full regression verification (`T0`–`T2d`, GPU correctness tests, and doc sync)

**Files:**
- Verify: `aiter/ops/triton/_gluon_kernels/gfx950/moe/agents/{CONCEPTS.md,LAYOUT.md}`, `aiter/ops/triton/_gluon_kernels/gfx950/moe/AGENTS.md`

**Interfaces:**
- Consumes: Task 1 and Task 2 commits.
- Produces: verified zero-diff `T0`, `T0b` (via `layout_ref_diff.py`), `T1`, `T2a`, `T2b`/`T2c`, 20/20 `T2d` assembly hashes, passing GPU unit tests, and clean docs commit.

- [x] **Step 1: Verify zero stale references**

Run:
```bash
grep -rn "hbm_unit_shape\|component_slot_lds_view_layout" \
  /home/jinpli/workspace/home/jinpli/development/aiter_moe/aiter/ops/triton/ \
  /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/
```
Expected: no matches (exit 1).

- [x] **Step 2: Run full codegen & determinism gate (`T1`, `T2a`, `T2b`/`T2c`, and 20-cell `T2d` asm hash)**

Run under `gpu-lock.sh`:
```bash
PY=/home/jinpli/workspace/home/jinpli/venv/aiter_py312/bin/python \
GPU=0 ASM_GPU=0 ASM_HASH_JOBS=8 \
bash /home/jinpli/workspace/home/jinpli/.gemini/config/skills/locking-gpus/scripts/gpu-lock.sh \
bash -c '
  cd /home/jinpli/workspace/home/jinpli/development/aiter_moe/aiter/ops/triton/_gluon_kernels/gfx950/moe
  "$PY" -c "import triton, sys, pytest; sys.exit(pytest.main(sys.argv[1:]))" -q -p no:cacheprovider \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_buffered_schedule.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_wait_commit.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_config.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_scale_slots.py \
    -k "not all_reachable_remainders and not independent_buffer"
  "$PY" -c "import triton, sys, pytest; sys.exit(pytest.main(sys.argv[1:]))" -q -p no:cacheprovider \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_runtime_num_k.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_layout_units.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_byte_unit_lds.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_scale_layout.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_lds.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_preshuffle.py \
    /home/jinpli/workspace/home/jinpli/development/aiter_moe/op_tests/triton_tests/moe/test_moe_gemm_gluon_safety.py
  "$PY" tests/gemm1_check.py --correctness --quick --gpu 0 --job /home/jinpli/workspace/home/jinpli/development/aiter_moe/bench_out/gluon_moe_regression/tmp_after_units
  "$PY" tests/asm_hash/asm_hash.py > /home/jinpli/workspace/home/jinpli/development/aiter_moe/bench_out/gluon_moe_regression/asm_after_units.txt
  diff -u /home/jinpli/workspace/home/jinpli/development/aiter_moe/bench_out/gluon_moe_regression/asm_baseline.txt \
          /home/jinpli/workspace/home/jinpli/development/aiter_moe/bench_out/gluon_moe_regression/asm_after_units.txt
'
```
Expected: every pytest run passes, `gemm1_check.py` reports `determinism bf16 PASS` and `determinism mxfp4-out PASS`, and `diff -u asm_baseline.txt asm_after_units.txt` exits 0 with empty output (20/20 byte-identical assembly hashes).

- [x] **Step 3: Sync and commit docs + spec + plan**

Ensure `agents/CONCEPTS.md`, `agents/LAYOUT.md`, and `AGENTS.md` match the final implemented symbol names verbatim, then commit any remaining doc/spec/plan updates cleanly (no `Co-authored-by` AI trailer).

### Verification results

- T0 schedule tables matched. T0b printed `222 cases, 0 with other differences`.
  The 207 emitted LDS read layouts matched, and the 15 validation diagnostics matched.
- Task 2 passed 2,520 tests. T1 passed 1,756 tests with 492 deselected by the plan filter.
  T2a passed all 8 runtime `NUM_K` tests. The remaining Task 3 suites passed 301 tests.
- T2b matched two tuned builds measured on `fc6867ae49` with the same toolchain.
  T2c matched the BF16 SHA `59d442f663991659` and MXFP4-out SHA `0cfa77fb04450594`
  on five runs each.
- T2d matched all 20 assembly hashes. The unified diff was empty. All three
  input baseline checksums matched their values at the start of the work.
