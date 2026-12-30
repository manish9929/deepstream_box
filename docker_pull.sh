#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-ghcr.io/manish9929/deepstream_box:ds6.3-xavier}"
MOSQUITTO_IMAGE="${MOSQUITTO_IMAGE:-eclipse-mosquitto:2}"
VISION_ROOT="${VISION_ROOT:-/opt/.av/vision}"

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] docker is not installed." >&2
  exit 1
fi

if docker compose version >/dev/null 2>&1; then
  COMPOSE_CMD="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE_CMD="docker-compose"
else
  COMPOSE_CMD=""
fi

echo "[1/4] Creating hidden runtime tree under ${VISION_ROOT} ..."
PARENT_DIR="$(dirname "${VISION_ROOT}")"
BASE_PARENT="$(dirname "${PARENT_DIR}")"
if [[ -w "${BASE_PARENT}" ]] || [[ -w "${VISION_ROOT}" ]]; then
  mkdir -p \
    "${VISION_ROOT}/configs" \
    "${VISION_ROOT}/models/yolov8n" \
    "${VISION_ROOT}/models/yolo26m" \
    "${VISION_ROOT}/models/secondary_example" \
    "${VISION_ROOT}/camera_files/fps" \
    "${VISION_ROOT}/camera_files/pfs" \
    "${VISION_ROOT}/camera_files/images"
else
  sudo mkdir -p \
    "${VISION_ROOT}/configs" \
    "${VISION_ROOT}/models/yolov8n" \
    "${VISION_ROOT}/models/yolo26m" \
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

if [[ ! -f "${VISION_ROOT}/.env" ]]; then
  printf 'VISION_ROOT=%s\n' "${VISION_ROOT}" > "${VISION_ROOT}/.env"
  echo "  Created ${VISION_ROOT}/.env (VISION_ROOT=${VISION_ROOT})"
fi

echo "[4/4] Done. Hidden Jetson layout at ${VISION_ROOT}:"
echo "  ${VISION_ROOT}/configs/              (bin_config.yml, nv_config.yml, mosquitto.conf, msgconv_config.yml)"
echo "  ${VISION_ROOT}/models/yolov8n/       (YOLOv8n fallback: config_infer.yml, labels.txt)"
echo "  ${VISION_ROOT}/models/yolo26m/       (YOLO26m end2end: config_infer.yml, labels.txt)"
echo "  ${VISION_ROOT}/camera_files/fps/     (benchmark FPS/latency JSONs)"
echo "  ${VISION_ROOT}/camera_files/pfs/     (Basler .pfs / profile files)"
echo "  ${VISION_ROOT}/camera_files/images/  (saved images)"
echo "  ${VISION_ROOT}/docker-compose.yml"

if [[ -n "${COMPOSE_CMD}" ]]; then
  echo ""
  echo "[NEXT] Place your opset<=17 ONNX model under ${VISION_ROOT}/models/<model>/, then run:"
  echo "  cd ${VISION_ROOT} && ${COMPOSE_CMD} up -d --no-build"
else
  echo ""
  echo "[WARN] Neither 'docker compose' nor 'docker-compose' was found. Install docker-compose-plugin or run containers manually with 'docker run'."
fi
