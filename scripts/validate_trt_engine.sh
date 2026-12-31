#!/usr/bin/env bash
set -euo pipefail

# Safely build a TensorRT 8.5 FP16 engine inside the Jetson DeepStream container
# with bounded workspace memory and atomic temp-file write.
# Usage: ./scripts/validate_trt_engine.sh <path_to_onnx> [output_engine]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ONNX_PATH="${1:-${APP_ROOT}/models/yolov8n/yolov8n.onnx}"
ENGINE_PATH="${2:-${ONNX_PATH}_b1_gpu0_fp16.engine}"
TRT_WORKSPACE_MB="${TRT_WORKSPACE_MB:-512}"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"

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

TMP_ENGINE="${ENGINE_PATH}.tmp"
rm -f "${TMP_ENGINE}"

echo "[trtexec] Building FP16 engine (workspace=${TRT_WORKSPACE_MB}MB): ${ONNX_PATH} -> ${ENGINE_PATH}"
"${TRTEXEC}" \
  --onnx="${ONNX_PATH}" \
  --saveEngine="${TMP_ENGINE}" \
  --fp16 \
  --memPoolSize="workspace:${TRT_WORKSPACE_MB}" \
  --buildOnly

if [[ ! -s "${TMP_ENGINE}" ]]; then
  rm -f "${TMP_ENGINE}"
  echo "[ERROR] Engine file was not created or is empty: ${TMP_ENGINE}" >&2
  exit 1
fi

mv -f "${TMP_ENGINE}" "${ENGINE_PATH}"
sync
echo "[trtexec] Engine saved safely: ${ENGINE_PATH}"
