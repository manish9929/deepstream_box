# deepstream_box (Phase 1)

Single-camera DeepStream 6.3 FPS and latency benchmark harness for **Jetson Xavier** (JetPack 5.1.2 / L4T R35.4.1, TensorRT 8.5, CUDA 11.4). Built in C++17 + CMake and packaged with Docker Compose using the NVIDIA runtime.

The default run is a headless YOLOv8n FP16 primary-detector benchmark. Tracker, secondary GIEs, tiler, and OSD stay off until you enable them in YAML.

## Target & Compliance

- **SDK**: DeepStream 6.3 (`/opt/nvidia/deepstream/deepstream-6.3`)
- **Container tag**: `nvcr.io/nvidia/deepstream-l4t:6.3-samples` (Jetson L4T 6.3). Unified multiarch `nvcr.io/nvidia/deepstream:6.3-triton-multiarch` is also available when Triton is needed.
- **APIs**: DeepStream 6.3 and GStreamer 1.16 only (`gst_element_get_request_pad`, `nvds_measure_buffer_latency`, native YAML `nvinfer` / `nvtracker` configs).
- **Model**: YOLOv8n, `network-mode: 2` (FP16 on TensorRT 8.5). Custom parser `NvDsInferParseYoloV8` in `libnvdsinfer_custom_impl_yolov8.so`.

### Pipeline

```
type: uri
  uridecodebin -> nvvideoconvert -> capsfilter (NVMM NV12)
    -> nvstreammux -> nvinfer (PGIE)
    -> [nvtracker] -> [nvinfer SGIE...]
    -> [nvmultistreamtiler] -> [nvvideoconvert -> nvdsosd]
    -> fakesink

type: v4l2, MJPG
  v4l2src -> capsfilter -> jpegparse -> nvv4l2decoder (mjpeg=true)
    -> nvvideoconvert -> capsfilter (NVMM NV12) -> (same mux/infer/sink chain)

type: v4l2, YUY2
  v4l2src -> capsfilter -> videoconvert
    -> nvvideoconvert -> capsfilter (NVMM NV12) -> (same mux/infer/sink chain)
```

`type: basler` is reserved. DeepStream 6.3 ships GStreamer 1.16, while Basler `gst-plugin-pylon` needs GStreamer >= 1.20, so that source currently exits with an error.

## Configuration

Configs are bind-mounted at `/workspace/configs`. YAML edits apply on the next `docker compose up`.

### `configs/bin_config.yaml` (master)

| Section | Keys |
| --- | --- |
| `application` | `warmup-frames`, `max-frames`, `duration-sec`, `report-interval-sec`, `loop-eos`, `json-out` |
| `nv-config` | Path to DeepStream element YAML (default `/workspace/configs/nv_config.yaml`) |
| `source0` | `type` (`uri` \| `v4l2` \| `basler`), `uri`, `rtsp-latency-ms`, `v4l2-device`, `v4l2-format` (`MJPG` \| `YUY2`), `camera-width`, `camera-height`, `camera-fps-n`, `camera-fps-d`, `basler-serial` |
| `primary-gie` | `config-file` plus optional overrides: `onnx-file`, `model-engine-file`, `labelfile-path`, `custom-lib-path`, `batch-size`, `network-mode`, `num-detected-classes`, `interval`, `gie-unique-id` |
| `secondary-gie` | List of secondary detectors/classifiers. Each entry has `name`, `enable`, `config-file`, and the same style of nvinfer overrides (`process-mode: 2`, `operate-on-gie-id`, `operate-on-class-ids`, …). Disabled entries are skipped. |

When a `primary-gie` or enabled `secondary-gie` override is set, the loader writes a resolved nvinfer YAML under `/tmp` and points `nvinfer` at that file. Blank override values inherit from the base `config-file`.

`streammux`, `tracker`, `tiler`, `osd`, and `sink0` may also be placed in `bin_config.yaml`; those keys override the matching sections in `nv_config.yaml`.

### `configs/nv_config.yaml` (DeepStream elements)

| Section | Role |
| --- | --- |
| `streammux` | `gpu-id`, `width`, `height`, `batch-size`, `batched-push-timeout`, `enable-padding`, `live-source` (`auto` \| `0` \| `1`). `auto` sets live for `v4l2`, `basler`, and `rtsp://`, and non-live for `file://`. |
| `tracker` | Optional `nvtracker`. Default `enable: false` for the Phase 1 PGIE-only FPS baseline. Enable for multi-frame tracking or SGIEs. |
| `tiler` | Optional `nvmultistreamtiler`. Default off for the headless benchmark. |
| `osd` | Optional `nvdsosd`. Default off. `process-mode: 1` uses the GPU path. |
| `sink0` | `sync: 0` for max-throughput measurement, `sync: 1` for real-time clock sync. |
| `mqtt` | Optional `tee -> leaky queue -> nvmsgconv -> nvmsgbroker` publishing to `mosquitto` (`127.0.0.1;1883`, topic `deepstream/detections`, `frame-interval: 30`). |

Defaults: sample `sample_1080p_h264.mp4`, YOLOv8n FP16, tracker/tiler/OSD off, 30 warmup frames, 1000 measured frames, JSON at `results/phase1_benchmark.json`.

## Quick Start on Jetson Xavier

1. **Set Xavier power mode and clocks** (recommended before benchmarking):

   ```bash
   sudo nvpmodel -m 0   # MAXN (adjust if using 15W/20W thermal budget)
   sudo jetson_clocks
   ```

2. **Export `yolov8n.onnx`** (static `[1, 3, 640, 640]`, opset 12). Run this on a host or on the Jetson, then copy the file into `.vision/models/`:

   ```bash
   pip install ultralytics onnx onnxsim
   python3 scripts/export_yolov8_onnx.py --weights yolov8n.pt --imgsz 640 --opset 12 --out-dir .vision/models
   ```

   Place the result at `.vision/models/yolov8n.onnx`. The container entrypoint exits if that file is missing.

3. **Bootstrap folders and pull the image via `docker_pull.sh`** (no `git clone` required if you download `docker_pull.sh` alone):

   ```bash
   docker login ghcr.io -u manish9929
   chmod +x docker_pull.sh && ./docker_pull.sh
   ```

   This pulls `ghcr.io/manish9929/deepstream_box:ds6.3-xavier`, extracts default `configs/` and `docker-compose.yml` (without overwriting existing files), and creates `.vision/models`, `.vision/images`, and `.vision/results`.

4. **Edit configs** (optional):

   - **File / RTSP**: keep `source0.type: uri`. For a camera, set `uri: rtsp://user:pass@192.168.1.50:554/stream1`.
   - **USB webcam**: set `source0.type: v4l2`, `v4l2-device: /dev/video0`, `v4l2-format: MJPG`, and uncomment the `devices` / `group_add` block in `docker-compose.yml`.
   - **Tracker**: set `tracker.enable: true` in `configs/nv_config.yaml`.
   - **Secondary model**: set `enable: true` on a `secondary-gie` entry after recording the PGIE-only baseline. Enable `tracker` as well when the SGIE needs stable object IDs across frames.

5. **Run**:

   ```bash
   docker compose up --no-build
   ```

   The first run builds `/workspace/models/yolov8n.onnx_b1_gpu0_fp16.engine` with TensorRT 8.5. The engine is persisted in `./.vision/models/`. The JSON summary is written to `.vision/results/phase1_benchmark.json`.

Stop with Ctrl+C. `SIGINT` / `SIGTERM` request a clean pipeline stop and still print the summary.

### One-off overrides

```bash
SOURCE_URI=rtsp://192.168.1.50:554/stream1 BENCHMARK_FRAMES=500 docker compose up
```

| Variable | Effect |
| --- | --- |
| `BIN_CONFIG` | Master YAML path inside the container |
| `SOURCE_URI` | Overrides `source0.uri` and forces `type: uri` |
| `WARMUP_FRAMES` | Overrides `application.warmup-frames` |
| `BENCHMARK_FRAMES` | Overrides `application.max-frames` |

CLI flags on `deepstream_box` override YAML after load. Useful flags: `--bin-config`, `--source-type`, `--uri`, `--v4l2-device`, `--v4l2-format`, `--cam-width`, `--cam-height`, `--cam-fps`, `--config`, `--width`, `--height`, `--warmup`, `--max-frames`, `--duration`, `--report-interval`, `--rtsp-latency`, `--live`, `--sync`, `--loop`, `--json-out`. Run `deepstream_box --help` inside the container for the full list.

### Native build (optional)

On a Jetson with DeepStream 6.3, CMake, GStreamer development packages, and `yaml-cpp`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDEEPSTREAM_DIR=/opt/nvidia/deepstream/deepstream-6.3
cmake --build build -j"$(nproc)"
./build/deepstream_box --bin-config configs/bin_config.yaml
```

Host paths in the YAML files assume the container layout (`/workspace/...`). Point `onnx-file`, `config-file`, `custom-lib-path`, and `json-out` at the host tree before a native run.

## Benchmark output

Warmup frames are counted but excluded from FPS and latency. Steady-state FPS is `measured_frames / elapsed_sec` after warmup.

Two latency series are recorded:

- **Infer stage latency**: wall time from the `nvstreammux` src pad to the `fakesink` sink pad (includes tracker / SGIE / tiler / OSD when those stages are enabled). Reported as min, avg, p50, p95, max.
- **DeepStream buffer latency**: `nvds_measure_buffer_latency`, enabled by `NVDS_ENABLE_LATENCY_MEASUREMENT=1` in Compose. Reported as sample count, avg, p95, max.

Console output includes a windowed FPS line every `report-interval-sec` seconds, then a final summary. JSON fields:

```json
{
  "uri": "...",
  "gie_config": "...",
  "warmup_frames": 30,
  "total_frames": 1000,
  "measured_frames": 970,
  "total_detections": 0,
  "elapsed_sec": 0.0,
  "steady_fps": 0.0,
  "infer_stage_latency_ms": { "min": 0, "avg": 0, "p50": 0, "p95": 0, "max": 0 },
  "ds_buffer_latency_ms": { "samples": 0, "avg": 0, "p95": 0, "max": 0 }
}
```

For file sources, `loop-eos: true` seeks back to the start on EOS so `max-frames` can exceed the clip length.

## Repository Layout

```
configs/bin_config.yaml                      Master YAML (application, source, PGIE, SGIE)
configs/nv_config.yaml                       streammux, tracker, tiler, osd, sink0, mqtt
configs/mosquitto.conf                       Eclipse Mosquitto broker config (port 1883)
configs/msgconv_config.yaml                  nvmsgconv sensor/place/analytics metadata YAML
configs/config_infer_primary_yolov8n.yaml    nvinfer YAML for YOLOv8n FP16
configs/config_infer_secondary_example.yaml  Template nvinfer YAML for a secondary model
configs/labels_coco.txt                      COCO labels for the primary detector
configs/labels_secondary_example.txt         Placeholder labels for the SGIE template
src/main.cpp                                 CLI, YAML load, summary print
src/bin_config.hpp / src/bin_config.cpp      YAML loader and nvinfer override resolver
src/pipeline.hpp / src/pipeline.cpp          DeepStream 6.3 pipeline and pad probes
src/benchmark.hpp / src/benchmark.cpp        Steady-state FPS, latency percentiles, JSON writer
src/yolo_parser/nvdsinfer_custom_impl_yolov8.cpp
                                             NvDsInferParseYoloV8 custom bbox parser
CMakeLists.txt                               Builds deepstream_box and the YOLO parser .so
Dockerfile, docker-compose.yml               Jetson DeepStream 6.3 image and NVIDIA runtime
docker_pull.sh                               Pulls image, extracts configs/compose, creates .vision/
scripts/export_yolov8_onnx.py                Static ONNX export helper
scripts/run_phase1_benchmark.sh              Container entrypoint
.vision/models/                              ONNX / TensorRT engines (gitignored)
.vision/images/                              Saved images directory (gitignored)
.vision/results/                             Benchmark JSON (gitignored)
```

## Notes

- `.vision/models/*`, `.vision/images/*`, and `.vision/results/*` (except `.gitkeep`) are gitignored. Export the ONNX before the first Compose run.
- Compose uses `network_mode: host` so RTSP cameras on the LAN are reachable from the container.
- `primary-gie.batch-size` also sets `nvstreammux` batch size after the nv-config load.
- The YOLO parser accepts Ultralytics channels-first `[4+nc, anchors]`, transposed `[anchors, 4+nc]`, and compact `[anchors, 6]` outputs.
