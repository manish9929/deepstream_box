#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-ghcr.io/manish9929/deepstream_box:ds6.3-xavier}"
MOSQUITTO_IMAGE="${MOSQUITTO_IMAGE:-eclipse-mosquitto:2}"
VISION_DIR="${VISION_DIR:-.vision}"

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] docker is not installed." >&2
  exit 1
fi

echo "[1/4] Creating runtime directories under ${VISION_DIR}/ ..."
mkdir -p "${VISION_DIR}/models" "${VISION_DIR}/images" "${VISION_DIR}/results" "configs"

echo "[2/4] Pulling Docker images (${IMAGE} and ${MOSQUITTO_IMAGE})..."
docker pull "${IMAGE}"
docker pull "${MOSQUITTO_IMAGE}"

echo "[3/4] Extracting default configs and docker-compose.yml (preserving existing files)..."
TMP_CID=$(docker create "${IMAGE}")
cleanup() {
  docker rm -f "${TMP_CID}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

TMP_EXTRACT=$(mktemp -d)
trap 'rm -rf "${TMP_EXTRACT}"; cleanup' EXIT

docker cp "${TMP_CID}:/workspace/configs/." "${TMP_EXTRACT}/configs/"
cp -rn "${TMP_EXTRACT}/configs/." "./configs/"

if [[ ! -f "./docker-compose.yml" ]]; then
  docker cp "${TMP_CID}:/workspace/docker-compose.yml" "./docker-compose.yml"
  echo "  Created ./docker-compose.yml"
else
  echo "  Kept existing ./docker-compose.yml"
fi

echo "[4/4] Done. Folder structure:"
echo "  ./${VISION_DIR}/models   -> /workspace/models"
echo "  ./${VISION_DIR}/images   -> /workspace/images"
echo "  ./${VISION_DIR}/results  -> /workspace/results"
echo "  ./configs                -> /workspace/configs"
echo "  ./docker-compose.yml"

if [[ ! -f "${VISION_DIR}/models/yolov8n.onnx" ]]; then
  echo ""
  echo "[NEXT] Place your ONNX model at ${VISION_DIR}/models/yolov8n.onnx, then run:"
  echo "  docker compose up --no-build"
else
  echo ""
  echo "[NEXT] Model found. Run:"
  echo "  docker compose up --no-build"
fi
