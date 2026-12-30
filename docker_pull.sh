#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-ghcr.io/manish9929/deepstream_box:ds6.3-xavier}"
MOSQUITTO_IMAGE="${MOSQUITTO_IMAGE:-eclipse-mosquitto:2}"
VISION_ROOT="${VISION_ROOT:-/opt/.av/vision}"

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] docker is not installed." >&2
  exit 1
fi

echo "[1/4] Creating hidden runtime tree under ${VISION_ROOT} ..."
PARENT_DIR="$(dirname "${VISION_ROOT}")"
BASE_PARENT="$(dirname "${PARENT_DIR}")"
if [[ -w "${BASE_PARENT}" ]] || [[ -w "${VISION_ROOT}" ]]; then
  mkdir -p \
    "${VISION_ROOT}/configs" \
    "${VISION_ROOT}/models/yolov8n" \
    "${VISION_ROOT}/models/secondary_example" \
    "${VISION_ROOT}/camera_files/fps" \
    "${VISION_ROOT}/camera_files/pfs" \
    "${VISION_ROOT}/camera_files/images"
else
  sudo mkdir -p \
    "${VISION_ROOT}/configs" \
    "${VISION_ROOT}/models/yolov8n" \
    "${VISION_ROOT}/models/secondary_example" \
    "${VISION_ROOT}/camera_files/fps" \
    "${VISION_ROOT}/camera_files/pfs" \
    "${VISION_ROOT}/camera_files/images"
  sudo chown -R "$(id -u):$(id -g)" "${PARENT_DIR}"
fi

echo "[2/4] Pulling Docker images (${IMAGE} and ${MOSQUITTO_IMAGE})..."
docker pull "${IMAGE}"
docker pull "${MOSQUITTO_IMAGE}"

echo "[3/4] Extracting default configs, model templates, and docker-compose.yml into ${VISION_ROOT} (preserving existing files)..."
TMP_CID=$(docker create "${IMAGE}")
TMP_EXTRACT=$(mktemp -d)
cleanup() {
  rm -rf "${TMP_EXTRACT}" >/dev/null 2>&1 || true
  docker rm -f "${TMP_CID}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker cp "${TMP_CID}:/workspace/configs/." "${TMP_EXTRACT}/configs/"
cp -rn "${TMP_EXTRACT}/configs/." "${VISION_ROOT}/configs/"

docker cp "${TMP_CID}:/workspace/models/." "${TMP_EXTRACT}/models/"
cp -rn "${TMP_EXTRACT}/models/." "${VISION_ROOT}/models/"

if [[ ! -f "${VISION_ROOT}/docker-compose.yml" ]]; then
  docker cp "${TMP_CID}:/workspace/docker-compose.yml" "${VISION_ROOT}/docker-compose.yml"
  echo "  Created ${VISION_ROOT}/docker-compose.yml"
else
  echo "  Kept existing ${VISION_ROOT}/docker-compose.yml"
fi

echo "[4/4] Done. Hidden Jetson layout at ${VISION_ROOT}:"
echo "  ${VISION_ROOT}/configs/              (bin_config.yml, nv_config.yml, mosquitto.conf, msgconv_config.yml)"
echo "  ${VISION_ROOT}/models/<model_name>/  (e.g. yolov8n/: config_infer.yml, labels.txt, .onnx, generated .engine)"
echo "  ${VISION_ROOT}/camera_files/fps/     (benchmark FPS/latency JSONs)"
echo "  ${VISION_ROOT}/camera_files/pfs/     (per-frame / profile files)"
echo "  ${VISION_ROOT}/camera_files/images/  (saved images)"
echo "  ${VISION_ROOT}/docker-compose.yml"

MODEL_ONNX="${VISION_ROOT}/models/yolov8n/yolov8n.onnx"
if [[ ! -f "${MODEL_ONNX}" ]]; then
  echo ""
  echo "[NEXT] Place your ONNX model at ${MODEL_ONNX} (or update primary-gie.config-file in configs/bin_config.yml), then run:"
  echo "  cd ${VISION_ROOT} && docker compose up -d --no-build"
else
  echo ""
  echo "[NEXT] Model found. Run:"
  echo "  cd ${VISION_ROOT} && docker compose up -d --no-build"
fi
