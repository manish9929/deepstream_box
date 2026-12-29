#!/usr/bin/env bash
set -euo pipefail

BIN_CONFIG="${BIN_CONFIG:-/workspace/configs/bin_config.yaml}"

if [[ ! -f "${BIN_CONFIG}" ]]; then
  echo "[ERROR] bin_config not found at: ${BIN_CONFIG}" >&2
  exit 1
fi

GIE_CONFIG_FROM_BIN=$(awk '
  /^primary-gie:/ { in_pgie=1; next }
  /^[^[:space:]]/ { in_pgie=0 }
  in_pgie && /^[[:space:]]*config-file:/ {
    sub(/^[[:space:]]*config-file:[[:space:]]*/, "");
    gsub(/["'\''[:space:]]/, "");
    print;
    exit;
  }' "${BIN_CONFIG}")
GIE_CONFIG="${GIE_CONFIG:-${GIE_CONFIG_FROM_BIN:-/workspace/configs/config_infer_primary_yolov8n.yaml}}"

ONNX_PATH=$(awk '
  /^primary-gie:/ { in_pgie=1; next }
  /^[^[:space:]]/ { in_pgie=0 }
  in_pgie && /^[[:space:]]*onnx-file:/ {
    sub(/^[[:space:]]*onnx-file:[[:space:]]*/, "");
    gsub(/["'\''[:space:]]/, "");
    print;
    exit;
  }' "${BIN_CONFIG}")

if [[ -z "${ONNX_PATH}" && -f "${GIE_CONFIG}" ]]; then
  ONNX_PATH=$(awk '
    /^[[:space:]]*onnx-file:/ {
      sub(/^[[:space:]]*onnx-file:[[:space:]]*/, "");
      gsub(/["'\''[:space:]]/, "");
      print;
      exit;
    }' "${GIE_CONFIG}")
fi

if [[ -n "${ONNX_PATH}" && ! -f "${ONNX_PATH}" ]]; then
  echo "[ERROR] Model ONNX not found at: ${ONNX_PATH}" >&2
  echo "Export yolov8n.onnx on a host or Jetson and place it in .vision/models/:" >&2
  echo "  python3 scripts/export_yolov8_onnx.py --weights yolov8n.pt --out-dir .vision/models" >&2
  exit 1
fi

ARGS=(--bin-config "${BIN_CONFIG}")

if [[ -n "${SOURCE_URI:-}" ]]; then
  ARGS+=(--uri "${SOURCE_URI}")
fi
if [[ -n "${GIE_CONFIG_OVERRIDE:-}" ]]; then
  ARGS+=(--config "${GIE_CONFIG_OVERRIDE}")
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
exec /workspace/build/deepstream_box "${ARGS[@]}"
