#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <random>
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

// Constant-memory latency statistics for long-running (24/7) pipelines.
// min/max/avg are exact over all samples; percentiles come from a fixed-size
// uniform reservoir (Algorithm R), which is exact until `capacity` samples.
class LatencyStats {
 public:
  explicit LatencyStats(std::size_t capacity = 100000);

  void add(double value_ms);
  void clear();

  std::uint64_t count() const { return count_; }
  bool empty() const { return count_ == 0; }
  double min() const { return count_ ? min_ : 0.0; }
  double max() const { return count_ ? max_ : 0.0; }
  double avg() const {
    return count_ ? sum_ / static_cast<double>(count_) : 0.0;
  }
  double percentile(double pct) const;

 private:
  std::size_t capacity_;
  std::uint64_t count_ = 0;
  double sum_ = 0.0;
  double min_ = 0.0;
  double max_ = 0.0;
  std::vector<double> reservoir_;
  std::mt19937_64 rng_{0x5eed5eedULL};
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

  LatencyStats stage_latencies_ms_;
  LatencyStats ds_latencies_ms_;
  // Only the window average is reported, so a running sum is enough.
  double window_stage_latency_sum_ms_ = 0.0;
  std::uint64_t window_stage_latency_count_ = 0;
};

}  // namespace dsbox
