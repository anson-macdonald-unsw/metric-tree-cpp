#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PRESET="default"
if [[ -x "/opt/homebrew/opt/llvm/bin/clang++" ]]; then
  PRESET="macos-llvm"
fi

N_VALUES="${N_VALUES:-100,300,1000}"
THETA_VALUES="${THETA_VALUES:-0.8,1.0,1.3}"
D_VALUE="${D_VALUE:-8}"
REPEATS="${REPEATS:-5}"
APPROXIMATE="${APPROXIMATE:-1}"

OUT_ROOT="${ROOT_DIR}/out/runs"
mkdir -p "${OUT_ROOT}"

RUN_TS="$(date -u +"%Y%m%d_%H%M%S")"
PARAM_SIG="kind=benchmark;profile=smoke;preset=${PRESET};n=${N_VALUES};theta=${THETA_VALUES};d=${D_VALUE};repeats=${REPEATS};approximate=${APPROXIMATE}"
RUN_HASH="$(printf "%s" "${PARAM_SIG}" | shasum | awk '{print substr($1,1,8)}')"
RUN_ID="${RUN_TS}_smoke_${RUN_HASH}"
RUN_DIR="${OUT_ROOT}/${RUN_ID}"
mkdir -p "${RUN_DIR}"

cmake --preset "${PRESET}"
cmake --build --preset "${PRESET}"
ctest --preset "${PRESET}"

STARTED_AT_UTC="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
set +e
"${ROOT_DIR}/build/${PRESET}/tree_bench" \
  --n-values "${N_VALUES}" \
  --theta-values "${THETA_VALUES}" \
  --d "${D_VALUE}" \
  --repeats "${REPEATS}" \
  --approximate "${APPROXIMATE}" \
  --out "${RUN_DIR}" | tee "${RUN_DIR}/stdout.log"
RUN_RC=${PIPESTATUS[0]}
set -e
FINISHED_AT_UTC="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"

cat > "${RUN_DIR}/command.json" <<EOF
{
  "run_id": "${RUN_ID}",
  "kind": "benchmark",
  "profile": "smoke",
  "preset": "${PRESET}",
  "command": "${ROOT_DIR}/build/${PRESET}/tree_bench --n-values ${N_VALUES} --theta-values ${THETA_VALUES} --d ${D_VALUE} --repeats ${REPEATS} --approximate ${APPROXIMATE} --out ${RUN_DIR}",
  "return_code": ${RUN_RC},
  "started_at_utc": "${STARTED_AT_UTC}",
  "finished_at_utc": "${FINISHED_AT_UTC}",
  "run_dir": "${RUN_DIR}"
}
EOF

python3 - <<PY
import json
from pathlib import Path

manifest_path = Path("${OUT_ROOT}") / "manifest.jsonl"
record = {
    "run_id": "${RUN_ID}",
    "kind": "benchmark",
    "status": "success" if ${RUN_RC} == 0 else "failed",
    "preset": "${PRESET}",
    "params": {
        "n_values": "${N_VALUES}",
        "theta_values": "${THETA_VALUES}",
        "d": int("${D_VALUE}"),
        "repeats": int("${REPEATS}"),
        "approximate": int("${APPROXIMATE}"),
        "profile": "smoke",
    },
    "run_dir": "${RUN_DIR}",
    "stdout_log": "${RUN_DIR}/stdout.log",
    "stderr_log": "",
    "command_file": "${RUN_DIR}/command.json",
    "metadata_file": "${RUN_DIR}/run_metadata.json",
    "started_at_utc": "${STARTED_AT_UTC}",
    "finished_at_utc": "${FINISHED_AT_UTC}",
}
with manifest_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(record, sort_keys=True) + "\n")
PY

echo "Smoke benchmark finished. Run dir: ${RUN_DIR}"
echo "Results CSV: ${RUN_DIR}/benchmark_results.csv"
exit ${RUN_RC}
