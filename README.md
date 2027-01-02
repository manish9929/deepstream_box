# deepstream_box (Phase 1)

Single-camera DeepStream 6.3 detection, MQTT, and FPS/latency benchmark harness for **Jetson Xavier** (JetPack 5.1.2 / L4T R35.4.1, TensorRT 8.5, CUDA 11.4), built in C++17 + CMake and packaged with Docker Compose using the NVIDIA runtime.

## Hidden Jetson Runtime Structure (`/opt/.av/vision/`)

All runtime configs, models, TensorRT engines, and camera/benchmark files live under `/opt/.av/vision` (override with `VISION_ROOT=...`):

```text
/opt/.av/vision/
├── docker-compose.yml
├── configs/
│   ├── bin_config.yml            # Master YAML (application, source0, primary-gie, secondary-gie)
│   ├── nv_config.yml             # DeepStream elements (streammux, tracker, tiler, osd, sink0, mqtt)
│   ├── mosquitto.conf            # Eclipse Mosquitto broker config (port 1883)
│   └── msgconv_config.yml        # nvmsgconv sensor/place/analytics metadata
├── models/
│   ├── yolov8n/                  # YOLOv8n fallback (NvDsInferParseYoloV8, cluster-mode: 2)
│   │   ├── config_infer.yml
│   │   ├── labels.txt
│   │   ├── yolov8n.onnx
│   │   └── yolov8n.onnx_b1_gpu0_fp16.engine
│   ├── yolo26m/                  # YOLO26m end2end [1,300,6] (NvDsInferParseYolo26, cluster-mode: 4)
│   │   ├── config_infer.yml
│   │   ├── labels.txt
│   │   ├── yolo26m.onnx          # Must be exported with opset <= 17 (recommended: 14..16) for TRT 8.5
│   │   └── yolo26m.onnx_b1_gpu0_fp16.engine
│   └── secondary_example/
│       ├── config_infer.yml
│       └── labels.txt
└── camera_files/
    ├── fps/                      # phase1_benchmark.json (FPS & latency summary)
    ├── pfs/                      # Per-frame / camera profile files
    └── images/                   # Saved image captures
```

## Target & Compliance

- **SDK**: DeepStream 6.3 (`/opt/nvidia/deepstream/deepstream-6.3`)
- **Container Tag**: `nvcr.io/nvidia/deepstream-l4t:6.3-samples`
- **Pipeline Elements**:
  - `type: uri`: `uridecodebin -> nvvideoconvert -> capsfilter (NVMM NV12) -> nvstreammux -> primary-gie -> [nvtracker] -> [secondary-gie...] -> [nvmultistreamtiler] -> [nvdsosd] -> tee -> (fakesink | leaky queue -> nvmsgconv -> nvmsgbroker | leaky queue -> nvvideoconvert -> nvv4l2h264enc -> h264parse -> rtph264pay -> udpsink 127.0.0.1:5400 -> GstRTSPServer :8554/ds-test)`
  - `type: v4l2`: `v4l2src -> capsfilter -> (jpegparse + nvv4l2decoder mjpeg=true | videoconvert) -> nvvideoconvert -> capsfilter (NVMM NV12) -> ...`
  - Uses DeepStream 6.3 & GStreamer 1.16 APIs only (`gst_element_get_request_pad`, `nvds_measure_buffer_latency`, `gst-rtsp-server`, and DeepStream 6.3 `.yml` configs).

## Quick Start on Jetson Xavier

1. **Set safe Jetson power mode** (use a 19V PSU; avoid `MAXN` during initial `.engine` build to prevent power brownouts):
   ```bash
   sudo nvpmodel -q --verbose
   sudo nvpmodel -m 2   # e.g. 15W/30W mode; run jetson_clocks only after .engine is built
   ```

2. **Bootstrap `/opt/.av/vision/` and pull images**:
   ```bash
   curl -fsSLO https://raw.githubusercontent.com/manish9929/deepstream_box/main/docker_pull.sh
   chmod +x docker_pull.sh
   ./docker_pull.sh
   ```

3. **Export & validate ONNX on your dev machine** (keep `onnx` / `ultralytics` out of the production Jetson container; TensorRT 8.5.2.2 supports up to **opset 17**, default **opset 14**):
   ```bash
   pip install -r requirements-dev.txt

   # Option A — YOLOv8n (baseline fallback):
   python3 scripts/export_yolov8_onnx.py --weights yolov8n.pt --name yolov8n --opset 14 --out-dir /opt/.av/vision/models/yolov8n
   python3 scripts/validate_onnx.py /opt/.av/vision/models/yolov8n/yolov8n.onnx

   # Option B — YOLO26m (end2end [1, 300, 6]):
   python3 scripts/export_yolov8_onnx.py --weights yolo26m.pt --name yolo26m --opset 14 --out-dir /opt/.av/vision/models/yolo26m
   python3 scripts/validate_onnx.py /opt/.av/vision/models/yolo26m/yolo26m.onnx
   ```
   *(To switch to `yolo26m`, point `primary-gie.config-file-path` to `../models/yolo26m/config_infer.yml` in `/opt/.av/vision/configs/bin_config.yml`. You can also pre-verify TensorRT 8.5 engine conversion inside the Jetson container via `docker exec -it deepstream-box /workspace/scripts/validate_trt_engine.sh /workspace/models/yolo26m/yolo26m.onnx`.)*

4. **Start DeepStream + Mosquitto**:
   ```bash
   cd /opt/.av/vision
   docker compose up -d --no-build
   docker ps
   docker logs -f deepstream-box
   ```
   The first run builds `/opt/.av/vision/models/<model_name>/<model_name>.onnx_b1_gpu0_fp16.engine` via TensorRT 8.5 and writes FPS/latency metrics to `/opt/.av/vision/camera_files/fps/phase1_benchmark.json`.

5. **Watch live MQTT detections & RTSP output**:
   ```bash
   docker exec -it mosquitto mosquitto_sub -h localhost -p 1883 -t "deepstream/#" -v
   ```
   Open the annotated RTSP stream in VLC / `ffplay` (`rtsp://<JETSON_IP>:8554/ds-test` when `rtsp.enable: true` in `configs/bin_config.yml`; verify listening port inside the container with `docker exec deepstream-box ss -lntp | grep 8554`).

6. **After editing configs in `/opt/.av/vision/configs/` or `/opt/.av/vision/models/`**:
   ```bash
   docker restart deepstream-box
   ```
