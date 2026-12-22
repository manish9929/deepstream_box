# deepstream_box (Phase 1)

Single-camera DeepStream 6.3 FPS & latency benchmark harness for **Jetson Xavier** (JetPack 5.1.2 / L4T R35.4.1, TensorRT 8.5, CUDA 11.4), built in C++17 + CMake and packaged with Docker Compose using the NVIDIA runtime.

## Target & Compliance

- **SDK**: DeepStream 6.3 (`/opt/nvidia/deepstream/deepstream-6.3`)
- **Container Tag**: `nvcr.io/nvidia/deepstream-l4t:6.3-samples` (verified Jetson L4T 6.3 tag; unified multiarch `nvcr.io/nvidia/deepstream:6.3-triton-multiarch` is also available when Triton is needed)
- **Pipeline Elements**:
  - `type: uri`: `uridecodebin -> nvvideoconvert -> capsfilter (NVMM NV12) -> nvstreammux -> primary-gie -> [nvtracker] -> [secondary-gie...] -> fakesink`
  - `type: v4l2`: `v4l2src -> capsfilter -> (jpegparse + nvv4l2decoder mjpeg=true | videoconvert) -> nvvideoconvert -> capsfilter (NVMM NV12) -> nvstreammux -> primary-gie -> [nvtracker] -> [secondary-gie...] -> fakesink`
  - Uses DeepStream 6.3 & GStreamer 1.16 APIs only (`gst_element_get_request_pad`, `nvds_measure_buffer_latency`, and DeepStream 6.3 native YAML `nvinfer`/`nvtracker` configs).
- **Model**: Lightweight YOLOv8n (`network-mode: 2` FP16 on TensorRT 8.5)

## Master YAML Configuration (`configs/bin_config.yaml`)

All changeable settings and file paths live in `configs/bin_config.yaml` (mounted at `/workspace/configs/bin_config.yaml`, so edits take effect without rebuilding the container):

- `application`: `warmup-frames`, `max-frames`, `duration-sec`, `report-interval-sec`, `loop-eos`, `json-out`
- `source0`: `type` (`uri` | `v4l2` | `basler`), `uri`, `rtsp-latency-ms`, `v4l2-device`, `v4l2-format` (`MJPG` | `YUY2`), `camera-width`, `camera-height`, `camera-fps-n`, `camera-fps-d`, `basler-serial`
- `streammux`: `width`, `height`, `batch-size`, `batched-push-timeout`, `live-source` (`auto` | `true` | `false`)
- `primary-gie`: `config-file`, `onnx-file`, `model-engine-file`, `labelfile-path`, `custom-lib-path`, `batch-size`, `network-mode`, `num-detected-classes`, `interval`, `gie-unique-id`
- `tracker`: optional `nvtracker` (`enable: false` in Phase 1; enable when running secondary models or `interval > 0`)
- `secondary-gie`: list of secondary detectors/classifiers (`process-mode: 2`, `operate-on-gie-id`, `operate-on-class-ids`), each disabled by default for Phase 1 FPS benchmarking
- `sink0`: `sync`

## Quick Start on Jetson Xavier

1. **Set Xavier power mode & clocks** (recommended before benchmarking):
   ```bash
   sudo nvpmodel -m 0   # MAXN (adjust if using 15W/20W thermal budget)
   sudo jetson_clocks
   ```

2. **Export `yolov8n.onnx` (static `[1, 3, 640, 640]`, opset 12)**:
   ```bash
   pip install ultralytics onnx onnxsim
   python3 scripts/export_yolov8_onnx.py --weights yolov8n.pt --imgsz 640 --opset 12 --out-dir models
   ```

3. **Edit `configs/bin_config.yaml`** (optional — defaults to DeepStream's bundled `sample_1080p_h264.mp4` + `yolov8n.onnx` FP16):
   - **RTSP camera**: set `type: uri` and `uri: rtsp://user:pass@192.168.1.50:554/stream1`
   - **USB webcam**: set `type: v4l2`, `v4l2-device: /dev/video0`, `v4l2-format: MJPG`, and uncomment `devices: ["/dev/video0:/dev/video0"]` in `docker-compose.yml`
   - **Secondary model (SGIE)**: set `enable: true` under `secondary-gie` (and optionally enable `tracker`) after recording the Phase 1 PGIE-only FPS baseline.

4. **Build and run the Phase 1 benchmark via Docker Compose**:
   ```bash
   docker compose up --build
   ```
   The first run builds `/workspace/models/yolov8n.onnx_b1_gpu0_fp16.engine` via TensorRT 8.5 (persisted in `./models/`) and writes the JSON summary to `results/phase1_benchmark.json`.

## Repository Layout

- `configs/bin_config.yaml`: Master YAML configuration for `application`, `source0`, `primary-gie`, `secondary-gie`, and path to `nv-config`
- `configs/nv_config.yaml`: DeepStream 6.3 element settings (`streammux`, `tracker`, `tiler`, `osd`, `sink0`)
- `configs/config_infer_primary_yolov8n.yaml`: Base `nvinfer` YAML config for YOLOv8n (FP16)
- `configs/config_infer_secondary_example.yaml`: Template `nvinfer` YAML config for a secondary classifier/detector
- `configs/labels_coco.txt`, `configs/labels_secondary_example.txt`: Label files
- `CMakeLists.txt`: C++17 build for `deepstream_box` and `libnvdsinfer_custom_impl_yolov8.so`
- `src/main.cpp`, `src/bin_config.hpp`, `src/bin_config.cpp`: CLI + YAML `bin_config.yaml` loader (`yaml-cpp`)
- `src/pipeline.hpp`, `src/pipeline.cpp`: DeepStream 6.3 GStreamer pipeline (`uri`, `v4l2`, `nvtracker`, `secondary-gie`) and pad probes
- `src/benchmark.hpp`, `src/benchmark.cpp`: Steady-state FPS and latency percentile tracker + JSON writer
- `src/yolo_parser/nvdsinfer_custom_impl_yolov8.cpp`: `NvDsInferParseYoloV8` custom bbox parser
- `Dockerfile`, `docker-compose.yml`: Jetson DeepStream 6.3 container + NVIDIA runtime config
- `scripts/export_yolov8_onnx.py`: Static ONNX export helper
- `scripts/run_phase1_benchmark.sh`: Container benchmark entrypoint
