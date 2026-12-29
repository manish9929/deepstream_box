#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <glib.h>
#include <gst/gst.h>

#include "benchmark.hpp"

namespace dsbox {

enum class SourceType {
  Uri,
  V4l2,
  Basler,
};

struct TrackerConfig {
  bool enable = false;
  int tracker_width = 640;
  int tracker_height = 384;
  int gpu_id = 0;
  std::string ll_lib_file =
      "/opt/nvidia/deepstream/deepstream-6.3/lib/libnvds_nvmultiobjecttracker.so";
  std::string ll_config_file =
      "/opt/nvidia/deepstream/deepstream-6.3/samples/configs/deepstream-app/config_tracker_NvSORT.yml";
};

struct TilerConfig {
  bool enable = false;
  int gpu_id = 0;
  int rows = 1;
  int columns = 1;
  int width = 1280;
  int height = 720;
  int nvbuf_memory_type = 0;
};

struct OsdConfig {
  bool enable = false;
  int gpu_id = 0;
  int process_mode = 1;
  bool display_text = true;
};

struct MqttConfig {
  bool enable = false;
  std::string conn_str = "127.0.0.1;1883";
  std::string topic = "deepstream/detections";
  std::string proto_lib =
      "/opt/nvidia/deepstream/deepstream-6.3/lib/libnvds_mqtt_proto.so";
  std::string msgconv_config = "/workspace/configs/msgconv_config.yaml";
  std::string broker_config;
  int payload_type = 1;
  bool msg2p_newapi = true;
  int frame_interval = 30;
  bool sync = false;
};

struct SecondaryGieConfig {
  std::string name;
  bool enable = false;
  std::string config_file_path;
  int batch_size = 16;
};

struct PipelineConfig {
  SourceType source_type = SourceType::Uri;
  std::string uri;
  std::string v4l2_device = "/dev/video0";
  std::string v4l2_format = "MJPG";
  int camera_width = 1280;
  int camera_height = 720;
  int camera_fps_n = 30;
  int camera_fps_d = 1;
  std::string basler_serial;

  std::string gie_config_path =
      "/workspace/configs/config_infer_primary_yolov8n.yaml";
  std::string nv_config_path = "/workspace/configs/nv_config.yaml";
  TrackerConfig tracker;
  TilerConfig tiler;
  OsdConfig osd;
  MqttConfig mqtt;
  std::vector<SecondaryGieConfig> secondary_gies;

  int mux_gpu_id = 0;
  int mux_width = 1280;
  int mux_height = 720;
  int batch_size = 1;
  int batched_push_timeout_us = 40000;
  bool mux_enable_padding = false;
  int rtsp_latency_ms = 100;
  bool live_source = false;
  bool sync_sink = false;
  bool loop_eos = false;
  std::uint64_t max_frames = 0;
  double duration_sec = 0.0;
  BenchmarkConfig benchmark;
};

class DeepStreamPipeline {
 public:
  explicit DeepStreamPipeline(PipelineConfig config);
  ~DeepStreamPipeline();

  DeepStreamPipeline(const DeepStreamPipeline&) = delete;
  DeepStreamPipeline& operator=(const DeepStreamPipeline&) = delete;

  bool init();
  bool run();
  void request_stop();

  const BenchmarkTracker& tracker() const { return tracker_; }

 private:
  bool build_uri_source_branch();
  bool build_v4l2_source_branch();

  static void on_source_setup(GstElement* decodebin,
                              GstElement* source,
                              gpointer user_data);
  static void on_pad_added(GstElement* decodebin,
                           GstPad* new_pad,
                           gpointer user_data);
  static gboolean on_bus_message(GstBus* bus,
                                 GstMessage* msg,
                                 gpointer user_data);
  static GstPadProbeReturn on_mux_src_probe(GstPad* pad,
                                            GstPadProbeInfo* info,
                                            gpointer user_data);
  static GstPadProbeReturn on_infer_src_probe(GstPad* pad,
                                              GstPadProbeInfo* info,
                                              gpointer user_data);
  static gboolean on_duration_timeout(gpointer user_data);

  static std::uint64_t make_frame_key(std::uint32_t source_id,
                                      std::uint32_t frame_num);
  void cleanup();

  PipelineConfig config_;
  BenchmarkTracker tracker_;

  GMainLoop* loop_ = nullptr;
  GstElement* pipeline_ = nullptr;
  GstElement* source_bin_ = nullptr;
  GstElement* v4l2_capsfilter_ = nullptr;
  GstElement* jpegparse_ = nullptr;
  GstElement* mjpeg_decoder_ = nullptr;
  GstElement* videoconvert_ = nullptr;
  GstElement* nvvidconv_ = nullptr;
  GstElement* capsfilter_ = nullptr;
  GstElement* streammux_ = nullptr;
  GstElement* nvinfer_ = nullptr;
  GstElement* tracker_elem_ = nullptr;
  std::vector<GstElement*> sgie_elems_;
  GstElement* tiler_elem_ = nullptr;
  GstElement* osd_conv_ = nullptr;
  GstElement* osd_elem_ = nullptr;
  GstElement* tee_elem_ = nullptr;
  GstElement* main_queue_ = nullptr;
  GstElement* mqtt_queue_ = nullptr;
  GstElement* msgconv_elem_ = nullptr;
  GstElement* msgbroker_elem_ = nullptr;
  GstElement* sink_ = nullptr;
  GstPad* mux_sink_pad_ = nullptr;
  GstPad* tee_main_pad_ = nullptr;
  GstPad* tee_mqtt_pad_ = nullptr;

  guint bus_watch_id_ = 0;
  guint timeout_id_ = 0;
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> had_error_{false};
  std::atomic<std::uint64_t> frames_seen_{0};

  std::mutex ts_mutex_;
  std::unordered_map<std::uint64_t, std::chrono::steady_clock::time_point>
      mux_timestamps_;
};

}  // namespace dsbox
