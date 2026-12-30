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
└── models/
    ├── <model_name>/             # Any model folder (default example: yolov8n/)
    │   ├── config_infer.yml      # nvinfer YAML for this model (FP16)
    │   ├── labels.txt            # Class labels
    │   ├── <model_name>.onnx     # Exported ONNX model
    │   └── <model_name>.onnx_b1_gpu0_fp16.engine  # Generated here on first Jetson run
    └── secondary_example/
        ├── config_infer.yml
        └── labels.txt
└── camera_files/
    ├── fps/                      # phase1_benchmark.json (FPS & latency summary)
    ├── pfs/                      # Per-frame / camera profile files
    └── images/                   # Saved image captures
```

## Target & Compliance

- **SDK**: DeepStream 6.3 (`/opt/nvidia/deepstream/deepstream-6.3`)
- **Container Tag**: `nvcr.io/nvidia/deepstream-l4t:6.3-samples`
- **Pipeline Elements**:
  - `type: uri`: `uridecodebin -> nvvideoconvert -> capsfilter (NVMM NV12) -> nvstreammux -> primary-gie -> [nvtracker] -> [secondary-gie...] -> [nvmultistreamtiler] -> [nvdsosd] -> tee -> (fakesink | leaky queue -> nvmsgconv -> nvmsgbroker)`
  - `type: v4l2`: `v4l2src -> capsfilter -> (jpegparse + nvv4l2decoder mjpeg=true | videoconvert) -> nvvideoconvert -> capsfilter (NVMM NV12) -> ...`
  - Uses DeepStream 6.3 & GStreamer 1.16 APIs only (`gst_element_get_request_pad`, `nvds_measure_buffer_latency`, and DeepStream 6.3 `.yml` configs).

## Quick Start on Jetson Xavier

1. **Set Xavier power mode & clocks**:
   ```bash
   sudo nvpmodel -m 0 && sudo jetson_clocks
   ```

2. **Bootstrap `/opt/.av/vision/` and pull images**:
   ```bash
   curl -fsSLO https://raw.githubusercontent.com/manish9929/deepstream_box/main/docker_pull.sh
   chmod +x docker_pull.sh
   ./docker_pull.sh
   ```

3. **Export ONNX into `/opt/.av/vision/models/<model_name>/`** (default example `yolov8n`):
   ```bash
   pip install ultralytics onnx onnxsim
   python3 scripts/export_yolov8_onnx.py --weights yolov8n.pt --name yolov8n --imgsz 640 --opset 12 --out-dir /opt/.av/vision/models/yolov8n
   ```
   *(To switch models later, drop a new `<model_name>/` folder with `config_infer.yml`, `<model_name>.onnx`, and `labels.txt` under `/opt/.av/vision/models/`, point `primary-gie.config-file` to `/workspace/models/<model_name>/config_infer.yml` in `/opt/.av/vision/configs/bin_config.yml`, and run `docker restart deepstream-box`.)*

4. **Start DeepStream + Mosquitto**:
   ```bash
   cd /opt/.av/vision
   docker compose up -d --no-build
   docker ps
   docker logs -f deepstream-box
   ```
   The first run builds `/opt/.av/vision/models/<model_name>/<model_name>.onnx_b1_gpu0_fp16.engine` via TensorRT 8.5 and writes FPS/latency metrics to `/opt/.av/vision/camera_files/fps/phase1_benchmark.json`.

5. **Watch live MQTT detections**:
   ```bash
   docker exec -it mosquitto mosquitto_sub -h localhost -p 1883 -t "deepstream/#" -v
   ```

6. **After editing configs in `/opt/.av/vision/configs/` or `/opt/.av/vision/models/`**:
   ```bash
   docker restart deepstream-box
   ```
