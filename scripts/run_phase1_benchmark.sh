#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_CONFIG="${BIN_CONFIG:-${APP_ROOT}/configs/bin_config.yml}"
STAY_ALIVE="${STAY_ALIVE:-0}"

hold_alive_if_enabled() {
  local exit_code="$1"
  if [[ "${STAY_ALIVE}" == "1" ]]; then
    echo "[deepstream-box] Exited with code ${exit_code}. Staying alive (STAY_ALIVE=1)."
    echo "[deepstream-box] Run 'docker restart deepstream-box' to re-run, or 'docker exec -it deepstream-box bash' to inspect."
    trap 'exit 0' TERM INT
    sleep infinity &
    wait $! || true
    exit 0
  fi
  exit "${exit_code}"
}

if [[ ! -f "${BIN_CONFIG}" ]]; then
  echo "[ERROR] bin_config not found at: ${BIN_CONFIG}" >&2
  hold_alive_if_enabled 1
fi

MODEL_NAME_FROM_BIN=$(awk '
  /^primary-gie:/ { in_pgie=1; next }
  /^[^[:space:]]/ { in_pgie=0 }
  in_pgie && /^[[:space:]]*model-name:/ {
    sub(/^[[:space:]]*model-name:[[:space:]]*/, "");
    gsub(/["'\''[:space:]]/, "");
    print;
    exit;
  }' "${BIN_CONFIG}")

GIE_CONFIG_FROM_BIN=$(awk '
  /^primary-gie:/ { in_pgie=1; next }
  /^[^[:space:]]/ { in_pgie=0 }
  in_pgie && /^[[:space:]]*config-file(-path)?:/ {
    sub(/^[[:space:]]*config-file(-path)?:[[:space:]]*/, "");
    gsub(/["'\''[:space:]]/, "");
    print;
    exit;
  }' "${BIN_CONFIG}")
if [[ -n "${GIE_CONFIG_FROM_BIN}" && "${GIE_CONFIG_FROM_BIN}" != /* ]]; then
  GIE_CONFIG_FROM_BIN="$(realpath -m "$(dirname "${BIN_CONFIG}")/${GIE_CONFIG_FROM_BIN}")"
fi
if [[ -z "${GIE_CONFIG_FROM_BIN}" && -n "${MODEL_NAME_FROM_BIN}" ]]; then
  GIE_CONFIG_FROM_BIN="${APP_ROOT}/models/${MODEL_NAME_FROM_BIN}/config_infer.yml"
fi
GIE_CONFIG_ENV="${GIE_CONFIG:-}"
GIE_CONFIG_FOR_CHECK="${GIE_CONFIG_ENV:-${GIE_CONFIG_FROM_BIN:-${APP_ROOT}/models/yolov8n/config_infer.yml}}"

ONNX_PATH=$(awk '
  /^primary-gie:/ { in_pgie=1; next }
  /^[^[:space:]]/ { in_pgie=0 }
  in_pgie && /^[[:space:]]*onnx-file:/ {
    sub(/^[[:space:]]*onnx-file:[[:space:]]*/, "");
    gsub(/["'\''[:space:]]/, "");
    print;
    exit;
  }' "${BIN_CONFIG}")
if [[ -n "${ONNX_PATH}" && "${ONNX_PATH}" != /* ]]; then
  ONNX_PATH="$(realpath -m "$(dirname "${BIN_CONFIG}")/${ONNX_PATH}")"
fi

if [[ -z "${ONNX_PATH}" && -f "${GIE_CONFIG_FOR_CHECK}" ]]; then
  ONNX_PATH=$(awk '
    /^[[:space:]]*onnx-file:/ {
      sub(/^[[:space:]]*onnx-file:[[:space:]]*/, "");
      gsub(/["'\''[:space:]]/, "");
      print;
      exit;
    }' "${GIE_CONFIG_FOR_CHECK}")
  if [[ -n "${ONNX_PATH}" && "${ONNX_PATH}" != /* ]]; then
    ONNX_PATH="$(realpath -m "$(dirname "${GIE_CONFIG_FOR_CHECK}")/${ONNX_PATH}")"
  fi
fi

if [[ -n "${ONNX_PATH}" && ! -f "${ONNX_PATH}" ]]; then
  echo "[ERROR] Model ONNX not found at: ${ONNX_PATH}" >&2
  echo "Export ONNX on a dev machine and place it at ${ONNX_PATH}:" >&2
  echo "  python3 scripts/export_yolov8_onnx.py --weights yolov8n.pt --name ${MODEL_NAME_FROM_BIN:-yolov8n} --opset 14" >&2
  hold_alive_if_enabled 1
fi

ARGS=(--bin-config "${BIN_CONFIG}")

if [[ -n "${SOURCE_URI:-}" ]]; then
  ARGS+=(--uri "${SOURCE_URI}")
fi
if [[ -n "${GIE_CONFIG_ENV}" ]]; then
  ARGS+=(--config "${GIE_CONFIG_ENV}")
fi
if [[ -n "${WARMUP_FRAMES:-}" ]]; then
  ARGS+=(--warmup "${WARMUP_FRAMES}")
fi
if [[ -n "${BENCHMARK_FRAMES:-}" ]]; then
  ARGS+=(--max-frames "${BENCHMARK_FRAMES}")
fi

if [[ "$#" -gt 0 ]]; then
  ARGS=("$@")
fi

echo "[Phase 1] Running deepstream_box with args: ${ARGS[*]}"
if [[ "${STAY_ALIVE}" == "1" ]]; then
  set +e
  "${APP_ROOT}/build/deepstream_box" "${ARGS[@]}"
  rc=$?
  set -e
  hold_alive_if_enabled "${rc}"
else
  exec "${APP_ROOT}/build/deepstream_box" "${ARGS[@]}"
fi
