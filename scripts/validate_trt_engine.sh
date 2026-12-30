#!/usr/bin/env bash
set -euo pipefail

# Validate ONNX -> TensorRT 8.5 FP16 engine build inside the Jetson DeepStream container.
# Usage: /workspace/scripts/validate_trt_engine.sh /workspace/models/yolo26m/yolo26m.onnx

ONNX_PATH="${1:-/workspace/models/yolov8n/yolov8n.onnx}"
ENGINE_PATH="${2:-${ONNX_PATH}_b1_gpu0_fp16.engine}"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"

if [[ ! -x "${TRTEXEC}" ]]; then
  echo "[ERROR] trtexec not found at ${TRTEXEC}" >&2
  exit 1
fi

if [[ ! -f "${ONNX_PATH}" ]]; then
  echo "[ERROR] ONNX file not found: ${ONNX_PATH}" >&2
  exit 1
fi

echo "[trtexec] Version check:"
"${TRTEXEC}" --version || true

echo "[trtexec] Building FP16 engine: ${ONNX_PATH} -> ${ENGINE_PATH}"
exec "${TRTEXEC}" \
  --onnx="${ONNX_PATH}" \
  --saveEngine="${ENGINE_PATH}" \
  --fp16
