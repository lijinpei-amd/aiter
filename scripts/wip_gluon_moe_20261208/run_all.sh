#!/usr/bin/env bash
# Portable runner for the end-to-end combined stack ablation + PMC + ATT suite.
# Wrap in gpu-lock.sh on shared machines, e.g.:
#   PY=/path/to/venv/bin/python REBUILT_LLVM=/path/to/libtriton_amd_codegen.so \
#     bash gpu-lock.sh bash scripts/wip_gluon_moe_20261208/run_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
PY="${PY:-$(which python)}"
ROCPROF="${ROCPROF:-$(dirname "$PY")/rocprofv3}"
ATT_LIB="${ATT_LIB:-$("$PY" -c 'import _rocm_sdk_devel, os; print(os.path.join(os.path.dirname(_rocm_sdk_devel.__file__), "lib"))' 2>/dev/null || echo /opt/rocm/lib)}"
REBUILT_LLVM="${REBUILT_LLVM:-$HOME/.local/share/plumbcompiler/l1-hazard-coexec/amd-codegen-build/libtriton_amd_codegen.so}"
OUT="${OUT:-$REPO/bench_out/wip_combined_stack_20261208}"

mkdir -p "$OUT/cache" "$OUT/results" "$OUT/pmc" "$OUT/att"

CASES=(G1_a4w4 G2_a4w4 G2_a8w4)
STEPS=(S0_stock_base S1_cg_fix S2_cg_xcd S3_llvm_coexec S4_add_ds15 S5_full_opta1 S5b_opta1_ds0)
REV_STEPS=(S5b_opta1_ds0 S5_full_opta1 S4_add_ds15 S3_llvm_coexec S2_cg_xcd S1_cg_fix S0_stock_base)
PROF_STEPS=(S0_stock_base S2_cg_xcd S3_llvm_coexec S4_add_ds15 S5_full_opta1 S5b_opta1_ds0)

echo "REPO=$REPO"
echo "PY=$PY"
echo "REBUILT_LLVM=$REBUILT_LLVM"
echo "ATT_LIB=$ATT_LIB"
echo "OUT=$OUT"

echo "=== PHASE 1: BENCHMARKS + BIT-EXACT VERIFICATION (2 alternating rounds) ==="
for c in "${CASES[@]}"; do
  ref="$OUT/${c}_ref.pt"
  for s in "${STEPS[@]}"; do
    cdir="$OUT/cache/${c}_${s}"
    jout="$OUT/results/${c}_${s}_r1.json"
    if [[ "$s" == "S0_stock_base" ]]; then
      "$PY" "$SCRIPT_DIR/run_combined.py" --case "$c" --step "$s" --mode bench \
        --rebuilt-llvm "$REBUILT_LLVM" --cache-dir "$cdir" --y-path "$ref" --json-out "$jout"
    else
      "$PY" "$SCRIPT_DIR/run_combined.py" --case "$c" --step "$s" --mode bench \
        --rebuilt-llvm "$REBUILT_LLVM" --cache-dir "$cdir" --ref-y-path "$ref" --json-out "$jout"
    fi
  done
  for s in "${REV_STEPS[@]}"; do
    cdir="$OUT/cache/${c}_${s}"
    jout="$OUT/results/${c}_${s}_r2.json"
    "$PY" "$SCRIPT_DIR/run_combined.py" --case "$c" --step "$s" --mode bench \
      --rebuilt-llvm "$REBUILT_LLVM" --cache-dir "$cdir" --ref-y-path "$ref" --json-out "$jout"
  done
done

echo "=== PHASE 2: PMC + ATT PROFILING ==="
PMC_LIST="GRBM_GUI_ACTIVE,SQ_WAVES,SQ_INSTS_VMEM_RD,TCP_TOTAL_READ_sum,TCP_PENDING_STALL_CYCLES_sum,TCP_TCC_READ_REQ_sum,TCC_HIT_sum,TCC_MISS_sum"
for c in "${CASES[@]}"; do
  for s in "${PROF_STEPS[@]}"; do
    key="${c}_${s}"
    cdir="$OUT/cache/${key}"
    rm -rf "$OUT/pmc/${key}" "$OUT/att/${key}"
    "$ROCPROF" --pmc "$PMC_LIST" -d "$OUT/pmc/${key}" -o pmc --output-format csv -- \
      "$PY" "$SCRIPT_DIR/run_combined.py" --case "$c" --step "$s" --mode pmc \
      --rebuilt-llvm "$REBUILT_LLVM" --cache-dir "$cdir" >/dev/null
    "$ROCPROF" --att --att-target-cu 0 --att-shader-engine-mask 0x1 --att-simd-select 0xF \
      --att-buffer-size 0x6000000 --att-library-path "$ATT_LIB" \
      --kernel-include-regex "moe_gluon" --kernel-iteration-range 2 \
      -d "$OUT/att/${key}" -o att -- \
      "$PY" "$SCRIPT_DIR/run_combined.py" --case "$c" --step "$s" --mode att \
      --rebuilt-llvm "$REBUILT_LLVM" --cache-dir "$cdir" >/dev/null
    echo "  profiled ${key}"
  done
done

echo "=== PHASE 3: PARSE SUMMARY ==="
"$PY" "$SCRIPT_DIR/parse_combined.py" "$OUT"
