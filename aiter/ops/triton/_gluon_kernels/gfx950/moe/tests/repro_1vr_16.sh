#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
aiter_repo="$(git -C "$script_dir" rev-parse --show-toplevel)"
py="${PY:-python3}"
so="${SO:-$HOME/.local/share/plumbcompiler/l1-hazard-coexec-ds-read-gap4/amd-codegen-build/libtriton_amd_codegen.so}"
lock="${LOCK:-$HOME/.agents/skills/locking-gpus/scripts/gpu-lock.sh}"
out_dir="${OUT_DIR:-$aiter_repo/bench_out/gluon_moe_regression}"

command -v "$py" >/dev/null || { echo "Set PY to the ROCm Python environment" >&2; exit 1; }
[[ -f "$so" ]] || { echo "Set SO to the patched libtriton_amd_codegen.so" >&2; exit 1; }
[[ -f "$lock" ]] || { echo "Set LOCK to gpu-lock.sh" >&2; exit 1; }

if [[ -z "${ROCM_PATH:-}" ]]; then
    sdk="$("$py" -c 'from importlib.util import find_spec; spec = find_spec("_rocm_sdk_devel"); print(next(iter(spec.submodule_search_locations)) if spec else "")')"
    if [[ -n "$sdk" ]]; then
        export ROCM_PATH="$sdk"
        export PATH="$sdk/bin:$PATH"
    fi
fi
if [[ -z "${GPU_LOCK_HELD:-}" ]]; then
    unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
fi
export MOE_ROUTING_USE_HERD=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

mkdir -p "$out_dir"
run_dir="$(mktemp -d "$(cd "$out_dir" && pwd)/1vr_16_XXXXXXXX")"
echo "Results and compiler artifacts in $run_dir"
{
    git -C "$aiter_repo" log -1 --format='AITER %H'
    sha256sum "$so"
    bash "$lock" bash -s -- "$py" "$script_dir/harness/repro_1vr_16.py" "$so" "$run_dir" <<'BENCH'
        set -euo pipefail
        py=$1
        driver=$2
        so=$3
        run_dir=$4
        ref="$run_dir/stock_ref.pt"
        trap 'rm -f "$ref"' EXIT
        common=(--ref "$ref")

        "$py" "$driver" "${common[@]}" --out "$run_dir/stock_r1" --save-ref
        "$py" "$driver" "${common[@]}" --out "$run_dir/1vr_16_r1" --codegen "$so"
        "$py" "$driver" "${common[@]}" --out "$run_dir/1vr_16_r2" --codegen "$so"
        "$py" "$driver" "${common[@]}" --out "$run_dir/stock_r2"
BENCH
} 2>&1 | tee "$run_dir/benchmark.log"
