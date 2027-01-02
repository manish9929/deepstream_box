#include "bin_config.hpp"
#include "pipeline.hpp"

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

#include <glib-unix.h>
#include <gst/gst.h>

namespace {

// Dispatched by GLib on the main loop (not inside a POSIX signal handler),
// so it is safe to call into GLib/GStreamer here. The first SIGINT/SIGTERM
// drains the pipeline with EOS; a second one forces an immediate quit.
gboolean on_unix_signal(gpointer user_data) {
  auto* pipeline = static_cast<dsbox::DeepStreamPipeline*>(user_data);
  if (pipeline->stop_requested()) {
    pipeline->force_quit();
  } else {
    std::cout << "[Main] Shutdown signal received.\n";
    pipeline->request_stop();
  }
  return G_SOURCE_CONTINUE;
}

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " [options]\n"
      << "Options:\n"
      << "  --bin-config <PATH>       Master YAML bin_config file\n"
      << "                            [default: BIN_CONFIG env, ./configs/bin_config.yml, or <exe>/../configs/bin_config.yml]\n"
      << "  --source-type <TYPE>      uri | v4l2 | basler\n"
      << "  --uri <URI>               Input URI (file:///... or rtsp://...)\n"
      << "  --v4l2-device <DEV>       USB camera device (e.g. /dev/video0)\n"
      << "  --v4l2-format <FMT>       MJPG or YUY2\n"
      << "  --cam-width <PX>          USB camera capture width\n"
      << "  --cam-height <PX>         USB camera capture height\n"
      << "  --cam-fps <N>             USB camera capture FPS numerator\n"
      << "  --config <PATH>           nvinfer config file path\n"
      << "  --width <PX>              nvstreammux width\n"
      << "  --height <PX>             nvstreammux height\n"
      << "  --warmup <N>              Warmup frames excluded from FPS/latency\n"
      << "  --max-frames <N>          Stop after N total frames (0 = unlimited)\n"
      << "  --duration <SEC>          Stop after SEC seconds (0 = unlimited)\n"
      << "  --report-interval <SEC>   Windowed FPS print interval\n"
      << "  --rtsp-latency <MS>       RTSP jitterbuffer latency in ms\n"
      << "  --live                    Force nvstreammux live-source=1\n"
      << "  --sync                    Enable fakesink sync=true\n"
      << "  --loop                    Seek back to 0 on EOS for file:// benchmarks\n"
      << "  --json-out <PATH>         Write final benchmark summary JSON\n"
      << "  -h, --help                Show this help\n";
}

bool starts_with(const std::string& s, const std::string& prefix) {
  return s.rfind(prefix, 0) == 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  std::string bin_config_path;
  bool bin_config_explicit = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--bin-config") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --bin-config\n";
        return 2;
      }
      bin_config_path = argv[++i];
      bin_config_explicit = true;
    }
  }

  dsbox::PipelineConfig cfg;
  bool live_explicit = false;

  auto find_default_bin_config = []() -> std::string {
    if (const char* env_cfg = std::getenv("BIN_CONFIG")) {
      if (*env_cfg != '\0' && std::filesystem::exists(env_cfg)) {
        return env_cfg;
      }
    }
    const std::filesystem::path cwd_cfg = "configs/bin_config.yml";
    if (std::filesystem::exists(cwd_cfg)) {
      return std::filesystem::weakly_canonical(cwd_cfg).string();
    }
    std::error_code ec;
    const auto exe_path = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && exe_path.has_parent_path()) {
      const auto rel_cfg =
          (exe_path.parent_path() / ".." / "configs" / "bin_config.yml")
              .lexically_normal();
      if (std::filesystem::exists(rel_cfg)) {
        return rel_cfg.string();
      }
    }
    return {};
  };

  if (!bin_config_explicit) {
    bin_config_path = find_default_bin_config();
  }
  if (!bin_config_path.empty()) {
    std::string err;
    if (!dsbox::load_bin_config(bin_config_path, cfg, live_explicit, err)) {
      std::cerr << "Error: " << err << "\n";
      return 2;
    }
    std::cout << "[Config] Loaded bin_config: " << bin_config_path << "\n";
  }

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };

    if (arg == "--bin-config") {
      ++i;  // already parsed
    } else if (arg == "--source-type") {
      const std::string t = need_value("--source-type");
      if (t == "uri") {
        cfg.source_type = dsbox::SourceType::Uri;
      } else if (t == "v4l2" || t == "usb") {
        cfg.source_type = dsbox::SourceType::V4l2;
      } else if (t == "basler") {
        cfg.source_type = dsbox::SourceType::Basler;
      } else {
        std::cerr << "Invalid --source-type: " << t << "\n";
        return 2;
      }
    } else if (arg == "--uri") {
      cfg.uri = need_value("--uri");
      cfg.source_type = dsbox::SourceType::Uri;
    } else if (arg == "--v4l2-device") {
      cfg.v4l2_device = need_value("--v4l2-device");
    } else if (arg == "--v4l2-format") {
      cfg.v4l2_format = need_value("--v4l2-format");
    } else if (arg == "--cam-width") {
      cfg.camera_width = std::stoi(need_value("--cam-width"));
    } else if (arg == "--cam-height") {
      cfg.camera_height = std::stoi(need_value("--cam-height"));
    } else if (arg == "--cam-fps") {
      cfg.camera_fps_n = std::stoi(need_value("--cam-fps"));
    } else if (arg == "--config") {
      cfg.gie_config_path = need_value("--config");
    } else if (arg == "--width") {
      cfg.mux_width = std::stoi(need_value("--width"));
    } else if (arg == "--height") {
      cfg.mux_height = std::stoi(need_value("--height"));
    } else if (arg == "--warmup") {
      cfg.benchmark.warmup_frames = std::stoull(need_value("--warmup"));
    } else if (arg == "--max-frames") {
      cfg.max_frames = std::stoull(need_value("--max-frames"));
    } else if (arg == "--duration") {
      cfg.duration_sec = std::stod(need_value("--duration"));
    } else if (arg == "--report-interval") {
      cfg.benchmark.report_interval_sec =
          std::stod(need_value("--report-interval"));
    } else if (arg == "--rtsp-latency") {
      cfg.rtsp_latency_ms = std::stoi(need_value("--rtsp-latency"));
    } else if (arg == "--live") {
      cfg.live_source = true;
      live_explicit = true;
    } else if (arg == "--sync") {
      cfg.sync_sink = true;
    } else if (arg == "--loop") {
      cfg.loop_eos = true;
    } else if (arg == "--json-out") {
      cfg.benchmark.json_out_path = need_value("--json-out");
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

  if (cfg.source_type == dsbox::SourceType::Uri && cfg.uri.empty()) {
    std::cerr << "Error: [source0] uri (or --uri) is required for type=uri.\n";
    print_usage(argv[0]);
    return 2;
  }

  if (!live_explicit) {
    if (cfg.source_type != dsbox::SourceType::Uri ||
        starts_with(cfg.uri, "rtsp://")) {
      cfg.live_source = true;
    }
  }

  gst_init(&argc, &argv);

  dsbox::DeepStreamPipeline pipeline(cfg);
  if (!pipeline.init()) {
    return 1;
  }

  const guint sigint_id = g_unix_signal_add(SIGINT, on_unix_signal, &pipeline);
  const guint sigterm_id =
      g_unix_signal_add(SIGTERM, on_unix_signal, &pipeline);

  const bool ok = pipeline.run();
  g_source_remove(sigint_id);
  g_source_remove(sigterm_id);

  const auto summary = pipeline.tracker().finalize();
  std::cout << std::fixed << std::setprecision(2)
            << "\n=== Phase 1 Benchmark Summary ===\n"
            << "Total frames:       " << summary.total_frames << "\n"
            << "Measured frames:    " << summary.measured_frames
            << " (warmup=" << cfg.benchmark.warmup_frames << ")\n"
            << "Total detections:   " << summary.total_detections << "\n"
            << "Steady elapsed (s): " << summary.elapsed_sec << "\n"
            << "Steady-state FPS:   " << summary.steady_fps << "\n"
            << "Infer stage lat ms: min=" << summary.infer_lat_min_ms
            << " avg=" << summary.infer_lat_avg_ms
            << " p50=" << summary.infer_lat_p50_ms
            << " p95=" << summary.infer_lat_p95_ms
            << " max=" << summary.infer_lat_max_ms << "\n";
  if (summary.ds_latency_samples > 0) {
    std::cout << "DS buffer lat ms:   samples=" << summary.ds_latency_samples
              << " avg=" << summary.ds_lat_avg_ms
              << " p95=" << summary.ds_lat_p95_ms
              << " max=" << summary.ds_lat_max_ms << "\n";
  }

  const std::string source_desc =
      (cfg.source_type == dsbox::SourceType::V4l2)
          ? ("v4l2://" + cfg.v4l2_device)
          : cfg.uri;

  if (!cfg.benchmark.json_out_path.empty()) {
    if (pipeline.tracker().write_json(cfg.benchmark.json_out_path, summary,
                                      source_desc, cfg.gie_config_path)) {
      std::cout << "JSON report saved:  " << cfg.benchmark.json_out_path
                << "\n";
    } else {
      std::cerr << "Warning: failed to write JSON report to "
                << cfg.benchmark.json_out_path << "\n";
    }
  }

  return ok ? 0 : 1;
}
