#include "benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace dsbox {

namespace {

std::string json_escape(const std::string& input) {
  std::ostringstream oss;
  for (char ch : input) {
    switch (ch) {
      case '\"':
        oss << "\\\"";
        break;
      case '\\':
        oss << "\\\\";
        break;
      case '\n':
        oss << "\\n";
        break;
      case '\r':
        oss << "\\r";
        break;
      case '\t':
        oss << "\\t";
        break;
      default:
        oss << ch;
        break;
    }
  }
  return oss.str();
}

}  // namespace

LatencyStats::LatencyStats(std::size_t capacity)
    : capacity_(capacity > 0 ? capacity : 1) {
  reservoir_.reserve(std::min<std::size_t>(capacity_, 4096));
}

void LatencyStats::add(double value_ms) {
  if (count_ == 0) {
    min_ = value_ms;
    max_ = value_ms;
  } else {
    min_ = std::min(min_, value_ms);
    max_ = std::max(max_, value_ms);
  }
  ++count_;
  sum_ += value_ms;

  if (reservoir_.size() < capacity_) {
    reservoir_.push_back(value_ms);
    return;
  }
  std::uniform_int_distribution<std::uint64_t> dist(0, count_ - 1);
  const std::uint64_t slot = dist(rng_);
  if (slot < capacity_) {
    reservoir_[static_cast<std::size_t>(slot)] = value_ms;
  }
}

void LatencyStats::clear() {
  count_ = 0;
  sum_ = 0.0;
  min_ = 0.0;
  max_ = 0.0;
  reservoir_.clear();
}

double LatencyStats::percentile(double pct) const {
  if (reservoir_.empty()) {
    return 0.0;
  }
  std::vector<double> values = reservoir_;
  std::sort(values.begin(), values.end());
  const double rank = (pct / 100.0) * static_cast<double>(values.size() - 1);
  const auto low = static_cast<std::size_t>(std::floor(rank));
  const auto high = static_cast<std::size_t>(std::ceil(rank));
  if (low == high) {
    return values[low];
  }
  const double frac = rank - static_cast<double>(low);
  return values[low] + frac * (values[high] - values[low]);
}

BenchmarkTracker::BenchmarkTracker(BenchmarkConfig config)
    : config_(std::move(config)) {}

void BenchmarkTracker::start() {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto now = std::chrono::steady_clock::now();
  started_ = true;
  start_time_ = now;
  steady_start_time_ = now;
  window_start_time_ = now;
}

void BenchmarkTracker::record_frame(std::uint64_t detections_count,
                                    double stage_latency_ms,
                                    double ds_latency_ms) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto now = std::chrono::steady_clock::now();
  if (!started_) {
    started_ = true;
    start_time_ = now;
    steady_start_time_ = now;
    window_start_time_ = now;
  }

  ++total_frames_;
  total_detections_ += detections_count;

  if (total_frames_ <= config_.warmup_frames) {
    if (total_frames_ == config_.warmup_frames) {
      steady_start_time_ = now;
      window_start_time_ = now;
      window_frames_ = 0;
      window_detections_ = 0;
      window_stage_latency_sum_ms_ = 0.0;
      window_stage_latency_count_ = 0;
      std::cout << "[Benchmark] Warmup complete (" << config_.warmup_frames
                << " frames). Starting steady-state measurement.\n";
    }
    return;
  }

  ++measured_frames_;
  ++window_frames_;
  window_detections_ += detections_count;

  if (stage_latency_ms >= 0.0) {
    stage_latencies_ms_.add(stage_latency_ms);
    window_stage_latency_sum_ms_ += stage_latency_ms;
    ++window_stage_latency_count_;
  }
  if (ds_latency_ms >= 0.0) {
    ds_latencies_ms_.add(ds_latency_ms);
  }

  maybe_log_window_locked(now);
}

void BenchmarkTracker::maybe_log_window_locked(
    std::chrono::steady_clock::time_point now) {
  if (config_.report_interval_sec <= 0.0) {
    return;
  }
  const double win_sec =
      std::chrono::duration<double>(now - window_start_time_).count();
  if (win_sec < config_.report_interval_sec || window_frames_ == 0) {
    return;
  }

  const double win_fps = static_cast<double>(window_frames_) / win_sec;
  const double avg_det =
      static_cast<double>(window_detections_) / static_cast<double>(window_frames_);
  double avg_lat = 0.0;
  if (window_stage_latency_count_ > 0) {
    avg_lat = window_stage_latency_sum_ms_ /
              static_cast<double>(window_stage_latency_count_);
  }

  std::cout << std::fixed << std::setprecision(2)
            << "[FPS] window_fps=" << win_fps
            << " frames=" << total_frames_
            << " (measured=" << measured_frames_ << ")"
            << " infer_stage_avg_ms=" << avg_lat
            << " avg_dets=" << avg_det << "\n";

  window_start_time_ = now;
  window_frames_ = 0;
  window_detections_ = 0;
  window_stage_latency_sum_ms_ = 0.0;
  window_stage_latency_count_ = 0;
}

BenchmarkSummary BenchmarkTracker::finalize() const {
  std::lock_guard<std::mutex> lock(mutex_);
  BenchmarkSummary summary;
  summary.total_frames = total_frames_;
  summary.measured_frames = measured_frames_;
  summary.total_detections = total_detections_;

  if (!started_) {
    return summary;
  }

  const auto now = std::chrono::steady_clock::now();
  const auto ref_start =
      (measured_frames_ > 0 && config_.warmup_frames > 0) ? steady_start_time_ : start_time_;
  summary.elapsed_sec = std::chrono::duration<double>(now - ref_start).count();
  if (summary.elapsed_sec > 0.0 && measured_frames_ > 0) {
    summary.steady_fps =
        static_cast<double>(measured_frames_) / summary.elapsed_sec;
  }

  if (!stage_latencies_ms_.empty()) {
    summary.infer_lat_min_ms = stage_latencies_ms_.min();
    summary.infer_lat_max_ms = stage_latencies_ms_.max();
    summary.infer_lat_avg_ms = stage_latencies_ms_.avg();
    summary.infer_lat_p50_ms = stage_latencies_ms_.percentile(50.0);
    summary.infer_lat_p95_ms = stage_latencies_ms_.percentile(95.0);
  }

  if (!ds_latencies_ms_.empty()) {
    summary.ds_latency_samples = ds_latencies_ms_.count();
    summary.ds_lat_max_ms = ds_latencies_ms_.max();
    summary.ds_lat_avg_ms = ds_latencies_ms_.avg();
    summary.ds_lat_p95_ms = ds_latencies_ms_.percentile(95.0);
  }

  return summary;
}

bool BenchmarkTracker::write_json(const std::string& path,
                                  const BenchmarkSummary& summary,
                                  const std::string& uri,
                                  const std::string& gie_config) const {
  if (path.empty()) {
    return true;
  }
  const std::filesystem::path fs_path(path);
  if (fs_path.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(fs_path.parent_path(), ec);
  }

  std::ofstream out(path);
  if (!out.is_open()) {
    return false;
  }

  out << std::fixed << std::setprecision(3)
      << "{\n"
      << "  \"uri\": \"" << json_escape(uri) << "\",\n"
      << "  \"gie_config\": \"" << json_escape(gie_config) << "\",\n"
      << "  \"warmup_frames\": " << config_.warmup_frames << ",\n"
      << "  \"total_frames\": " << summary.total_frames << ",\n"
      << "  \"measured_frames\": " << summary.measured_frames << ",\n"
      << "  \"total_detections\": " << summary.total_detections << ",\n"
      << "  \"elapsed_sec\": " << summary.elapsed_sec << ",\n"
      << "  \"steady_fps\": " << summary.steady_fps << ",\n"
      << "  \"infer_stage_latency_ms\": {\n"
      << "    \"min\": " << summary.infer_lat_min_ms << ",\n"
      << "    \"avg\": " << summary.infer_lat_avg_ms << ",\n"
      << "    \"p50\": " << summary.infer_lat_p50_ms << ",\n"
      << "    \"p95\": " << summary.infer_lat_p95_ms << ",\n"
      << "    \"max\": " << summary.infer_lat_max_ms << "\n"
      << "  },\n"
      << "  \"ds_buffer_latency_ms\": {\n"
      << "    \"samples\": " << summary.ds_latency_samples << ",\n"
      << "    \"avg\": " << summary.ds_lat_avg_ms << ",\n"
      << "    \"p95\": " << summary.ds_lat_p95_ms << ",\n"
      << "    \"max\": " << summary.ds_lat_max_ms << "\n"
      << "  }\n"
      << "}\n";

  return out.good();
}

}  // namespace dsbox
