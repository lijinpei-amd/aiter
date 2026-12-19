#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "${BASH_SOURCE[0]}")/repro_gemm1_coexec.sh" 1vr_16 "$@"
