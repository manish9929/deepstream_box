#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace dsbox {

struct BenchmarkConfig {
  std::uint64_t warmup_frames = 30;
  double report_interval_sec = 2.0;
  std::string json_out_path;
};

struct BenchmarkSummary {
  std::uint64_t total_frames = 0;
  std::uint64_t measured_frames = 0;
  std::uint64_t total_detections = 0;
  double elapsed_sec = 0.0;
  double steady_fps = 0.0;

  // Stage latency measured from nvstreammux src pad to nvinfer src pad (ms).
  double infer_lat_min_ms = 0.0;
  double infer_lat_avg_ms = 0.0;
  double infer_lat_p50_ms = 0.0;
  double infer_lat_p95_ms = 0.0;
  double infer_lat_max_ms = 0.0;

  // End-to-end DeepStream buffer latency from nvds_measure_buffer_latency (ms),
  // populated when NVDS_ENABLE_LATENCY_MEASUREMENT=1.
  std::uint64_t ds_latency_samples = 0;
  double ds_lat_avg_ms = 0.0;
  double ds_lat_p95_ms = 0.0;
  double ds_lat_max_ms = 0.0;
};

class BenchmarkTracker {
 public:
  explicit BenchmarkTracker(BenchmarkConfig config);

  void start();
  void record_frame(std::uint64_t detections_count,
                    double stage_latency_ms,
                    double ds_latency_ms);

  BenchmarkSummary finalize() const;
  bool write_json(const std::string& path,
                  const BenchmarkSummary& summary,
                  const std::string& uri,
                  const std::string& gie_config) const;

 private:
  static double percentile(std::vector<double> values, double pct);
  void maybe_log_window_locked(std::chrono::steady_clock::time_point now);

  BenchmarkConfig config_;
  mutable std::mutex mutex_;

  bool started_ = false;
  std::chrono::steady_clock::time_point start_time_{};
  std::chrono::steady_clock::time_point steady_start_time_{};
  std::chrono::steady_clock::time_point window_start_time_{};

  std::uint64_t total_frames_ = 0;
  std::uint64_t measured_frames_ = 0;
  std::uint64_t window_frames_ = 0;
  std::uint64_t total_detections_ = 0;
  std::uint64_t window_detections_ = 0;

  std::vector<double> stage_latencies_ms_;
  std::vector<double> window_stage_latencies_ms_;
  std::vector<double> ds_latencies_ms_;
};

}  // namespace dsbox
