#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_CONFIG="${BIN_CONFIG:-${APP_ROOT}/configs/bin_config.yml}"
STAY_ALIVE="${STAY_ALIVE:-0}"
AUTO_BUILD_ENGINE="${AUTO_BUILD_ENGINE:-1}"
TRT_WORKSPACE_MB="${TRT_WORKSPACE_MB:-512}"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"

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

extract_yaml_key() {
  local file="$1"
  local section="$2"
  local key="$3"
  awk -v sec="${section}" -v k="${key}" '
    $0 ~ ("^" sec ":") { in_sec=1; next }
    /^[^[:space:]#]/ { in_sec=0 }
    in_sec && $0 ~ ("^[[:space:]]*" k ":") {
      sub("^[[:space:]]*" k ":[[:space:]]*", "");
      sub(/[[:space:]]*#.*/, "");
      gsub(/["'\''[:space:]]/, "");
      print;
      exit;
    }' "${file}"
}

resolve_rel_path() {
  local base_file="$1"
  local val="$2"
  if [[ -z "${val}" || "${val}" == /* ]]; then
    echo "${val}"
  else
    realpath -m "$(dirname "${base_file}")/${val}"
  fi
}

if [[ ! -f "${BIN_CONFIG}" ]]; then
  echo "[ERROR] bin_config not found at: ${BIN_CONFIG}" >&2
  hold_alive_if_enabled 1
fi

MODEL_NAME_FROM_BIN="$(extract_yaml_key "${BIN_CONFIG}" "primary-gie" "model-name")"
GIE_CONFIG_FROM_BIN="$(extract_yaml_key "${BIN_CONFIG}" "primary-gie" "config-file-path")"
if [[ -z "${GIE_CONFIG_FROM_BIN}" ]]; then
  GIE_CONFIG_FROM_BIN="$(extract_yaml_key "${BIN_CONFIG}" "primary-gie" "config-file")"
fi
GIE_CONFIG_FROM_BIN="$(resolve_rel_path "${BIN_CONFIG}" "${GIE_CONFIG_FROM_BIN}")"
if [[ -z "${GIE_CONFIG_FROM_BIN}" && -n "${MODEL_NAME_FROM_BIN}" ]]; then
  GIE_CONFIG_FROM_BIN="${APP_ROOT}/models/${MODEL_NAME_FROM_BIN}/config_infer.yml"
fi

GIE_CONFIG_ENV="${GIE_CONFIG:-}"
GIE_CONFIG_FOR_CHECK="${GIE_CONFIG_ENV:-${GIE_CONFIG_FROM_BIN:-${APP_ROOT}/models/yolov8n/config_infer.yml}}"

ONNX_PATH="$(resolve_rel_path "${BIN_CONFIG}" "$(extract_yaml_key "${BIN_CONFIG}" "primary-gie" "onnx-file")")"
if [[ -z "${ONNX_PATH}" && -f "${GIE_CONFIG_FOR_CHECK}" ]]; then
  ONNX_PATH="$(resolve_rel_path "${GIE_CONFIG_FOR_CHECK}" "$(extract_yaml_key "${GIE_CONFIG_FOR_CHECK}" "property" "onnx-file")")"
fi

if [[ -n "${ONNX_PATH}" && ! -f "${ONNX_PATH}" ]]; then
  echo "[ERROR] Model ONNX not found at: ${ONNX_PATH}" >&2
  echo "Export ONNX on a dev machine and place it at ${ONNX_PATH}:" >&2
  echo "  python3 scripts/export_yolov8_onnx.py --weights yolov8n.pt --name ${MODEL_NAME_FROM_BIN:-yolov8n} --opset 14" >&2
  hold_alive_if_enabled 1
fi

ENGINE_PATH="$(resolve_rel_path "${BIN_CONFIG}" "$(extract_yaml_key "${BIN_CONFIG}" "primary-gie" "model-engine-file")")"
if [[ -z "${ENGINE_PATH}" && -f "${GIE_CONFIG_FOR_CHECK}" ]]; then
  ENGINE_PATH="$(resolve_rel_path "${GIE_CONFIG_FOR_CHECK}" "$(extract_yaml_key "${GIE_CONFIG_FOR_CHECK}" "property" "model-engine-file")")"
fi

NETWORK_MODE="$(extract_yaml_key "${BIN_CONFIG}" "primary-gie" "network-mode")"
if [[ -z "${NETWORK_MODE}" && -f "${GIE_CONFIG_FOR_CHECK}" ]]; then
  NETWORK_MODE="$(extract_yaml_key "${GIE_CONFIG_FOR_CHECK}" "property" "network-mode")"
fi
NETWORK_MODE="${NETWORK_MODE:-2}"

# Guard against corrupted zero-byte engine files and brownout/crash loops during engine compilation.
if [[ -n "${ENGINE_PATH}" ]]; then
  if [[ -e "${ENGINE_PATH}" && ! -s "${ENGINE_PATH}" ]]; then
    echo "[WARN] Removing empty/corrupted engine file: ${ENGINE_PATH}"
    rm -f "${ENGINE_PATH}"
  fi

  ENGINE_DIR="$(dirname "${ENGINE_PATH}")"
  LOCK_FILE="${ENGINE_DIR}/.engine_build.lock"

  if [[ -f "${LOCK_FILE}" ]]; then
    echo "[ERROR] Previous TensorRT engine build did not finish cleanly (lock exists: ${LOCK_FILE})." >&2
    echo "Refusing to auto-build to prevent a Jetson power-off / brownout loop." >&2
    echo "Fix steps on Jetson:" >&2
    echo "  1. Verify a proper 19V power supply and lower nvpmodel (e.g. sudo nvpmodel -m 2)." >&2
    echo "  2. Remove stale lock: rm -f ${LOCK_FILE} ${ENGINE_PATH}.tmp" >&2
    echo "  3. Build engine safely: ${SCRIPT_DIR}/validate_trt_engine.sh ${ONNX_PATH} ${ENGINE_PATH}" >&2
    hold_alive_if_enabled 1
  fi

  if [[ ! -s "${ENGINE_PATH}" && "${AUTO_BUILD_ENGINE}" == "1" && -n "${ONNX_PATH}" && -x "${TRTEXEC}" ]]; then
    MEM_AVAIL_MB=$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 0)
    if [[ "${MEM_AVAIL_MB}" -gt 0 && "${MEM_AVAIL_MB}" -lt 1500 ]]; then
      echo "[WARN] Low MemAvailable (${MEM_AVAIL_MB} MB) before TensorRT build; consider enabling swap or closing background apps." >&2
    fi

    echo "[Engine] Missing ${ENGINE_PATH}. Pre-building safely with trtexec (workspace=${TRT_WORKSPACE_MB}MB)..."
    mkdir -p "${ENGINE_DIR}"
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "${LOCK_FILE}"
    sync

    TRT_FLAGS=(
      "--onnx=${ONNX_PATH}"
      "--saveEngine=${ENGINE_PATH}.tmp"
      "--memPoolSize=workspace:${TRT_WORKSPACE_MB}"
      "--buildOnly"
    )
    if [[ "${NETWORK_MODE}" == "2" ]]; then
      TRT_FLAGS+=("--fp16")
    fi

    rm -f "${ENGINE_PATH}.tmp"
    set +e
    "${TRTEXEC}" "${TRT_FLAGS[@]}"
    trt_rc=$?
    set -e

    if [[ "${trt_rc}" -ne 0 || ! -s "${ENGINE_PATH}.tmp" ]]; then
      rm -f "${ENGINE_PATH}.tmp"
      echo "[ERROR] trtexec failed (exit=${trt_rc}) while building ${ENGINE_PATH}." >&2
      echo "[ERROR] Check ONNX opset (<=17 for TensorRT 8.5) and Jetson power mode, then remove ${LOCK_FILE}." >&2
      hold_alive_if_enabled 1
    fi

    mv -f "${ENGINE_PATH}.tmp" "${ENGINE_PATH}"
    rm -f "${LOCK_FILE}"
    sync
    echo "[Engine] Built and verified: ${ENGINE_PATH}"
  fi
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
  # Run the app as a child so the container can stay alive afterwards, but
  # forward SIGTERM/SIGINT to it: bash defers traps while a *foreground* child
  # runs, so the app is backgrounded and we wait on it explicitly. Without this,
  # `docker stop` never reaches the app and it is SIGKILLed after the grace period.
  APP_PID=""
  STOP_SIGNALLED=0
  forward_signal() {
    STOP_SIGNALLED=1
    if [[ -n "${APP_PID}" ]]; then
      kill -s "$1" "${APP_PID}" 2>/dev/null || true
    fi
  }
  trap 'forward_signal TERM' TERM
  trap 'forward_signal INT' INT

  set +e
  "${APP_ROOT}/build/deepstream_box" "${ARGS[@]}" &
  APP_PID=$!
  wait "${APP_PID}"
  rc=$?
  # `wait` returns early (rc > 128) when a trapped signal arrives; keep waiting
  # until the app has actually exited so we report its real exit code.
  while kill -0 "${APP_PID}" 2>/dev/null; do
    wait "${APP_PID}"
    rc=$?
  done
  set -e
  trap - TERM INT

  if [[ "${STOP_SIGNALLED}" == "1" ]]; then
    echo "[deepstream-box] Stopped by signal (app exit code ${rc})."
    exit "${rc}"
  fi
  hold_alive_if_enabled "${rc}"
else
  exec "${APP_ROOT}/build/deepstream_box" "${ARGS[@]}"
fi
