#include "bin_config.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include <yaml-cpp/yaml.h>

namespace dsbox {

namespace {

std::string trim_copy(const std::string& s) {
  std::size_t start = 0;
  while (start < s.size() &&
         std::isspace(static_cast<unsigned char>(s[start]))) {
    ++start;
  }
  std::size_t end = s.size();
  while (end > start &&
         std::isspace(static_cast<unsigned char>(s[end - 1]))) {
    --end;
  }
  return s.substr(start, end - start);
}

std::string to_lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::filesystem::path executable_dir() {
  char buf[4096];
  const ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (len > 0) {
    buf[len] = '\0';
    return std::filesystem::path(buf).parent_path();
  }
  return std::filesystem::current_path();
}

std::string resolve_path_relative_to(const std::filesystem::path& base_dir,
                                     const std::string& raw_path) {
  if (raw_path.empty()) {
    return raw_path;
  }
  std::filesystem::path p(raw_path);
  if (p.is_absolute()) {
    return p.lexically_normal().string();
  }
  return (base_dir / p).lexically_normal().string();
}

bool get_string_opt(const YAML::Node& node,
                    const char* key,
                    std::string& out) {
  if (!node || !node.IsMap() || !node[key] || node[key].IsNull()) {
    return false;
  }
  const std::string val = trim_copy(node[key].as<std::string>());
  if (val.empty()) {
    return false;
  }
  out = val;
  return true;
}

bool get_int_opt(const YAML::Node& node, const char* key, int& out) {
  if (!node || !node.IsMap() || !node[key] || node[key].IsNull()) {
    return false;
  }
  out = node[key].as<int>();
  return true;
}

bool get_u64_opt(const YAML::Node& node,
                 const char* key,
                 std::uint64_t& out) {
  if (!node || !node.IsMap() || !node[key] || node[key].IsNull()) {
    return false;
  }
  const auto val = node[key].as<std::int64_t>();
  if (val >= 0) {
    out = static_cast<std::uint64_t>(val);
    return true;
  }
  return false;
}

bool get_double_opt(const YAML::Node& node, const char* key, double& out) {
  if (!node || !node.IsMap() || !node[key] || node[key].IsNull()) {
    return false;
  }
  out = node[key].as<double>();
  return true;
}

bool get_bool_opt(const YAML::Node& node, const char* key, bool& out) {
  if (!node || !node.IsMap() || !node[key] || node[key].IsNull()) {
    return false;
  }
  const std::string raw = to_lower_copy(trim_copy(node[key].as<std::string>()));
  if (raw == "1" || raw == "true" || raw == "yes") {
    out = true;
    return true;
  }
  if (raw == "0" || raw == "false" || raw == "no") {
    out = false;
    return true;
  }
  return false;
}

void parse_nv_sections(const YAML::Node& node,
                       const std::filesystem::path& base_dir,
                       PipelineConfig& config,
                       bool& live_explicit) {
  if (const auto mux = node["streammux"]) {
    get_int_opt(mux, "gpu-id", config.mux_gpu_id);
    get_int_opt(mux, "width", config.mux_width);
    get_int_opt(mux, "height", config.mux_height);
    get_int_opt(mux, "batch-size", config.batch_size);
    get_int_opt(mux, "batched-push-timeout", config.batched_push_timeout_us);
    get_bool_opt(mux, "enable-padding", config.mux_enable_padding);

    std::string live_val;
    if (get_string_opt(mux, "live-source", live_val)) {
      live_val = to_lower_copy(live_val);
      if (live_val == "1" || live_val == "true" || live_val == "yes") {
        config.live_source = true;
        live_explicit = true;
      } else if (live_val == "0" || live_val == "false" || live_val == "no") {
        config.live_source = false;
        live_explicit = true;
      }
    }
  }

  if (const auto trk = node["tracker"]) {
    get_bool_opt(trk, "enable", config.tracker.enable);
    get_int_opt(trk, "tracker-width", config.tracker.tracker_width);
    get_int_opt(trk, "tracker-height", config.tracker.tracker_height);
    get_int_opt(trk, "gpu-id", config.tracker.gpu_id);
    if (get_string_opt(trk, "ll-lib-file", config.tracker.ll_lib_file)) {
      config.tracker.ll_lib_file =
          resolve_path_relative_to(base_dir, config.tracker.ll_lib_file);
    }
    if (get_string_opt(trk, "ll-config-file", config.tracker.ll_config_file)) {
      config.tracker.ll_config_file =
          resolve_path_relative_to(base_dir, config.tracker.ll_config_file);
    }
  }

  if (const auto tiler = node["tiler"]) {
    get_bool_opt(tiler, "enable", config.tiler.enable);
    get_int_opt(tiler, "gpu-id", config.tiler.gpu_id);
    get_int_opt(tiler, "rows", config.tiler.rows);
    get_int_opt(tiler, "columns", config.tiler.columns);
    get_int_opt(tiler, "width", config.tiler.width);
    get_int_opt(tiler, "height", config.tiler.height);
    get_int_opt(tiler, "nvbuf-memory-type", config.tiler.nvbuf_memory_type);
  }

  if (const auto osd = node["osd"]) {
    get_bool_opt(osd, "enable", config.osd.enable);
    get_int_opt(osd, "gpu-id", config.osd.gpu_id);
    get_int_opt(osd, "process-mode", config.osd.process_mode);
    get_bool_opt(osd, "display-text", config.osd.display_text);
  }

  if (const auto sink0 = node["sink0"]) {
    get_bool_opt(sink0, "sync", config.sync_sink);
  } else if (const auto sink1 = node["sink1"]) {
    get_bool_opt(sink1, "sync", config.sync_sink);
  }

  if (const auto mqtt = node["mqtt"]) {
    get_bool_opt(mqtt, "enable", config.mqtt.enable);
    get_string_opt(mqtt, "conn-str", config.mqtt.conn_str);
    get_string_opt(mqtt, "topic", config.mqtt.topic);
    if (get_string_opt(mqtt, "proto-lib", config.mqtt.proto_lib)) {
      config.mqtt.proto_lib =
          resolve_path_relative_to(base_dir, config.mqtt.proto_lib);
    }
    if (get_string_opt(mqtt, "msgconv-config", config.mqtt.msgconv_config)) {
      config.mqtt.msgconv_config =
          resolve_path_relative_to(base_dir, config.mqtt.msgconv_config);
    }
    if (get_string_opt(mqtt, "broker-config", config.mqtt.broker_config)) {
      config.mqtt.broker_config =
          resolve_path_relative_to(base_dir, config.mqtt.broker_config);
    }
    get_int_opt(mqtt, "payload-type", config.mqtt.payload_type);
    get_bool_opt(mqtt, "msg2p-newapi", config.mqtt.msg2p_newapi);
    get_int_opt(mqtt, "frame-interval", config.mqtt.frame_interval);
    get_bool_opt(mqtt, "sync", config.mqtt.sync);
  }

  if (const auto rtsp = node["rtsp"]) {
    get_bool_opt(rtsp, "enable", config.rtsp.enable);
    get_bool_opt(rtsp, "with-osd", config.rtsp.with_osd);
    get_int_opt(rtsp, "port", config.rtsp.port);
    get_int_opt(rtsp, "bitrate", config.rtsp.bitrate);
    get_int_opt(rtsp, "iframe-interval", config.rtsp.iframe_interval);
    get_int_opt(rtsp, "gpu-id", config.rtsp.gpu_id);
    get_int_opt(rtsp, "codec", config.rtsp.codec);
    get_bool_opt(rtsp, "sync", config.rtsp.sync);
    get_int_opt(rtsp, "udp-port", config.rtsp.udp_port);
    if (get_string_opt(rtsp, "mount", config.rtsp.mount) &&
        config.rtsp.mount.front() != '/') {
      config.rtsp.mount.insert(0, "/");
    }
  }
}

bool resolve_nvinfer_yaml(const YAML::Node& overrides_node,
                          const std::filesystem::path& bin_dir,
                          const std::string& base_gie_path,
                          const std::vector<const char*>& override_keys,
                          const std::string& resolved_out_path,
                          std::string& final_path,
                          std::string& error_out) {
  YAML::Node base_doc;
  try {
    base_doc = YAML::LoadFile(base_gie_path);
  } catch (const YAML::Exception& ex) {
    error_out = "Failed to load base nvinfer YAML '" + base_gie_path +
                "': " + ex.what();
    return false;
  }

  if (!base_doc["property"] || !base_doc["property"].IsMap()) {
    base_doc["property"] = YAML::Node(YAML::NodeType::Map);
  }
  YAML::Node prop = base_doc["property"];

  const std::filesystem::path gie_dir =
      std::filesystem::path(base_gie_path).has_parent_path()
          ? std::filesystem::path(base_gie_path).parent_path()
          : std::filesystem::current_path();

  static const std::vector<const char*> kPathKeys = {
      "onnx-file",
      "model-engine-file",
      "labelfile-path",
      "custom-lib-path",
  };

  bool modified = false;

  // Apply explicit overrides from bin_config.yml (relative to bin_dir).
  for (const char* key : override_keys) {
    if (!overrides_node[key] || overrides_node[key].IsNull()) {
      continue;
    }
    const std::string str_val =
        trim_copy(overrides_node[key].as<std::string>());
    if (str_val.empty()) {
      continue;
    }
    const bool is_path =
        std::find_if(kPathKeys.begin(), kPathKeys.end(), [&](const char* pk) {
          return std::string(pk) == key;
        }) != kPathKeys.end();
    if (is_path) {
      prop[key] = resolve_path_relative_to(bin_dir, str_val);
    } else {
      prop[key] = YAML::Clone(overrides_node[key]);
    }
    modified = true;
  }

  // Resolve any relative paths inside config_infer.yml relative to gie_dir.
  for (const char* key : kPathKeys) {
    if (!prop[key] || prop[key].IsNull()) {
      continue;
    }
    const std::string val = trim_copy(prop[key].as<std::string>());
    if (val.empty()) {
      continue;
    }
    std::filesystem::path p(val);
    std::string resolved = val;
    if (!p.is_absolute()) {
      resolved = resolve_path_relative_to(gie_dir, val);
    }
    if (std::string(key) == "custom-lib-path" &&
        !std::filesystem::exists(resolved)) {
      const auto fallback =
          (executable_dir() / std::filesystem::path(resolved).filename())
              .lexically_normal();
      if (std::filesystem::exists(fallback)) {
        resolved = fallback.string();
      }
    }
    if (resolved != val) {
      prop[key] = resolved;
      modified = true;
    }
  }

  if (!modified) {
    final_path = base_gie_path;
    return true;
  }

  YAML::Emitter emitter;
  emitter << base_doc;
  if (!emitter.good()) {
    error_out = "Failed to emit resolved nvinfer YAML for " + base_gie_path;
    return false;
  }

  std::ofstream out(resolved_out_path, std::ios::trunc);
  if (!out.is_open()) {
    error_out = "Unable to write resolved nvinfer YAML to " + resolved_out_path;
    return false;
  }
  out << emitter.c_str() << "\n";
  if (!out.good()) {
    error_out = "Failed writing resolved nvinfer YAML to " + resolved_out_path;
    return false;
  }

  final_path = resolved_out_path;
  return true;
}

bool parse_gie_entry(const YAML::Node& node,
                     const std::filesystem::path& bin_dir,
                     const std::string& default_name,
                     const std::string& resolved_out_path,
                     const std::vector<const char*>& override_keys,
                     std::string& config_path_out,
                     int& batch_size_out,
                     std::string& error_out) {
  std::string model_name;
  std::string model_dir;
  get_string_opt(node, "model-name", model_name);
  if (!get_string_opt(node, "model-dir", model_dir) && !model_name.empty()) {
    model_dir = (bin_dir / ".." / "models" / model_name).lexically_normal().string();
  }

  std::string explicit_cfg;
  if (get_string_opt(node, "config-file-path", explicit_cfg) ||
      get_string_opt(node, "config-file", explicit_cfg)) {
    config_path_out = resolve_path_relative_to(bin_dir, explicit_cfg);
  } else if (!model_dir.empty()) {
    config_path_out =
        resolve_path_relative_to(bin_dir, model_dir) + "/config_infer.yml";
  }

  get_int_opt(node, "batch-size", batch_size_out);

  if (config_path_out.empty()) {
    error_out = "Missing config-file-path for '" + default_name + "'";
    return false;
  }

  return resolve_nvinfer_yaml(node, bin_dir, config_path_out, override_keys,
                              resolved_out_path, config_path_out, error_out);
}

}  // namespace

bool load_bin_config(const std::string& path,
                     PipelineConfig& config,
                     bool& live_explicit,
                     std::string& error_out) {
  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception& ex) {
    error_out =
        "Failed to parse bin_config YAML '" + path + "': " + ex.what();
    return false;
  }

  const std::filesystem::path bin_dir =
      std::filesystem::path(path).has_parent_path()
          ? std::filesystem::path(path).parent_path()
          : std::filesystem::current_path();

  config.nv_config_path =
      resolve_path_relative_to(bin_dir, config.nv_config_path);
  config.mqtt.msgconv_config =
      resolve_path_relative_to(bin_dir, config.mqtt.msgconv_config);
  config.image_save.save_path =
      resolve_path_relative_to(bin_dir, config.image_save.save_path);
  config.gie_config_path =
      resolve_path_relative_to(bin_dir, config.gie_config_path);

  try {
    bool nv_explicit = false;
    if (root["nv-config"] && !root["nv-config"].IsNull()) {
      const std::string nv_path = trim_copy(root["nv-config"].as<std::string>());
      if (!nv_path.empty()) {
        config.nv_config_path = resolve_path_relative_to(bin_dir, nv_path);
        nv_explicit = true;
      }
    }

    if (nv_explicit || std::filesystem::exists(config.nv_config_path)) {
      YAML::Node nv_root;
      try {
        nv_root = YAML::LoadFile(config.nv_config_path);
      } catch (const YAML::Exception& ex) {
        error_out = "Failed to parse nv_config YAML '" +
                    config.nv_config_path + "': " + ex.what();
        return false;
      }
      const std::filesystem::path nv_dir =
          std::filesystem::path(config.nv_config_path).has_parent_path()
              ? std::filesystem::path(config.nv_config_path).parent_path()
              : bin_dir;
      parse_nv_sections(nv_root, nv_dir, config, live_explicit);
    }

    parse_nv_sections(root, bin_dir, config, live_explicit);

    if (const auto app = root["application"]) {
      get_u64_opt(app, "warmup-frames", config.benchmark.warmup_frames);
      get_u64_opt(app, "max-frames", config.max_frames);
      get_double_opt(app, "duration-sec", config.duration_sec);
      get_double_opt(app, "report-interval-sec",
                     config.benchmark.report_interval_sec);
      get_bool_opt(app, "loop-eos", config.loop_eos);
      if (get_string_opt(app, "json-out", config.benchmark.json_out_path)) {
        config.benchmark.json_out_path =
            resolve_path_relative_to(bin_dir, config.benchmark.json_out_path);
      }
    }

    const YAML::Node src = root["source"] ? root["source"] : root["source0"];
    if (src) {
      std::string src_type;
      if (get_string_opt(src, "type", src_type)) {
        src_type = to_lower_copy(src_type);
        if (src_type == "uri" || src_type == "rtsp" || src_type == "file") {
          config.source_type = SourceType::Uri;
        } else if (src_type == "v4l2" || src_type == "usb" || src_type == "2") {
          config.source_type = SourceType::V4l2;
        } else if (src_type == "basler" || src_type == "gige" ||
                   src_type == "1") {
          config.source_type = SourceType::Basler;
        } else if (src_type == "zed2i" || src_type == "3") {
          config.source_type = SourceType::Zed2i;
        } else {
          error_out = "Unsupported source.type='" + src_type +
                      "' (expected uri, v4l2/2, basler/1, or zed2i/3)";
          return false;
        }
      }
      get_string_opt(src, "uri", config.uri);
      get_int_opt(src, "rtsp-latency-ms", config.rtsp_latency_ms);
      get_string_opt(src, "v4l2-device", config.v4l2_device);
      get_string_opt(src, "v4l2-format", config.v4l2_format);
      get_int_opt(src, "camera-width", config.camera_width);
      get_int_opt(src, "camera-height", config.camera_height);
      get_int_opt(src, "camera-fps-n", config.camera_fps_n);
      get_int_opt(src, "camera-fps-d", config.camera_fps_d);
      if (get_string_opt(src, "pfs-location", config.pfs_location)) {
        config.pfs_location =
            resolve_path_relative_to(bin_dir, config.pfs_location);
      }
      get_int_opt(src, "gpu-id", config.source_gpu_id);
      get_int_opt(src, "cudadec-memtype", config.cudadec_memtype);
      get_string_opt(src, "basler-serial", config.basler_serial);
    }

    if (const auto imgsave = root["image-save"]) {
      get_bool_opt(imgsave, "enable", config.image_save.enable);
      get_int_opt(imgsave, "save-fps-n", config.image_save.save_fps_n);
      get_int_opt(imgsave, "save-fps-d", config.image_save.save_fps_d);
      if (get_string_opt(imgsave, "save-path", config.image_save.save_path)) {
        config.image_save.save_path =
            resolve_path_relative_to(bin_dir, config.image_save.save_path);
      }
      get_int_opt(imgsave, "file-type", config.image_save.file_type);
      get_string_opt(imgsave, "file-name-format",
                     config.image_save.file_name_format);
    }

    if (const auto disp = root["display"]) {
      get_bool_opt(disp, "enable", config.display_enable);
    }

    const YAML::Node misc = root["miscellaneous"] ? root["miscellaneous"]
                                                  : root["misscellaneous"];
    if (misc) {
      get_bool_opt(misc, "inference-debug-enable",
                   config.inference_debug_enable);
    }

    if (const auto pgie = root["primary-gie"]) {
      static const std::vector<const char*> kPgieKeys = {
          "onnx-file",
          "model-engine-file",
          "labelfile-path",
          "custom-lib-path",
          "batch-size",
          "network-mode",
          "num-detected-classes",
          "interval",
          "gie-unique-id",
      };
      if (!parse_gie_entry(pgie, bin_dir, "primary-gie",
                           "/tmp/deepstream_box_pgie_resolved.yml", kPgieKeys,
                           config.gie_config_path, config.batch_size,
                           error_out)) {
        return false;
      }
    }

    config.secondary_gies.clear();
    static const std::vector<const char*> kSgieKeys = {
        "onnx-file",
        "model-engine-file",
        "labelfile-path",
        "custom-lib-path",
        "batch-size",
        "network-mode",
        "process-mode",
        "network-type",
        "gie-unique-id",
        "operate-on-gie-id",
        "operate-on-class-ids",
        "classifier-async-mode",
        "classifier-threshold",
        "input-object-min-width",
        "input-object-min-height",
    };

    if (const auto sgies = root["secondary-gie"]) {
      if (sgies.IsSequence()) {
        for (std::size_t idx = 0; idx < sgies.size(); ++idx) {
          const YAML::Node& sgie_node = sgies[idx];
          SecondaryGieConfig sgie_cfg;
          sgie_cfg.name = "sgie-" + std::to_string(idx);
          get_string_opt(sgie_node, "name", sgie_cfg.name);
          get_bool_opt(sgie_node, "enable", sgie_cfg.enable);
          if (!sgie_cfg.enable) {
            continue;
          }
          const std::string resolved_sgie_path =
              "/tmp/deepstream_box_sgie_" + std::to_string(idx) +
              "_resolved.yml";
          if (!parse_gie_entry(sgie_node, bin_dir, sgie_cfg.name,
                               resolved_sgie_path, kSgieKeys,
                               sgie_cfg.config_file_path, sgie_cfg.batch_size,
                               error_out)) {
            return false;
          }
          config.secondary_gies.push_back(std::move(sgie_cfg));
        }
      } else if (sgies.IsMap()) {
        int no_of_sgies = 0;
        get_int_opt(sgies, "no-of-sgies", no_of_sgies);
        for (int idx = 0; idx < no_of_sgies; ++idx) {
          const std::string key = "secondary-gie" + std::to_string(idx);
          const YAML::Node sgie_node = root[key];
          if (!sgie_node || !sgie_node.IsMap()) {
            error_out = "secondary-gie.no-of-sgies=" +
                        std::to_string(no_of_sgies) + " but missing '" + key +
                        "'";
            return false;
          }
          SecondaryGieConfig sgie_cfg;
          sgie_cfg.name = key;
          sgie_cfg.enable = true;
          const std::string resolved_sgie_path =
              "/tmp/deepstream_box_sgie_" + std::to_string(idx) +
              "_resolved.yml";
          if (!parse_gie_entry(sgie_node, bin_dir, key, resolved_sgie_path,
                               kSgieKeys, sgie_cfg.config_file_path,
                               sgie_cfg.batch_size, error_out)) {
            return false;
          }
          config.secondary_gies.push_back(std::move(sgie_cfg));
        }
      } else {
        error_out = "secondary-gie must be a map (no-of-sgies) or YAML list";
        return false;
      }
    }
  } catch (const YAML::Exception& ex) {
    error_out = "Invalid YAML value in '" + path + "': " + ex.what();
    return false;
  }

  return true;
}

}  // namespace dsbox
