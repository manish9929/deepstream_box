#include "pipeline.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include "gstnvdsmeta.h"
#include "nvbufsurface.h"
#include "nvds_latency_meta.h"

namespace dsbox {

namespace {

// Upper bound for the EOS drain on shutdown; keep well below Docker's
// stop_grace_period so the summary JSON is always written.
constexpr guint kEosDrainTimeoutMs = 3000;

std::string to_upper_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::toupper(c));
  });
  return s;
}

std::string format_image_filename(const std::string& pattern,
                                  std::uint64_t index) {
  const std::size_t pct = pattern.find('%');
  if (pct == std::string::npos) {
    return pattern + "_" + std::to_string(index) + ".jpeg";
  }
  const std::size_t d_pos = pattern.find('d', pct + 1);
  if (d_pos == std::string::npos) {
    return "image_" + std::to_string(index) + ".jpeg";
  }
  int width = 0;
  try {
    const std::string spec = pattern.substr(pct + 1, d_pos - pct - 1);
    if (!spec.empty()) {
      width = std::stoi(spec);
    }
  } catch (...) {
    width = 0;
  }
  std::ostringstream oss;
  oss << pattern.substr(0, pct);
  if (width > 0) {
    oss << std::setw(width) << std::setfill('0') << index;
  } else {
    oss << index;
  }
  oss << pattern.substr(d_pos + 1);
  return oss.str();
}

}  // namespace

DeepStreamPipeline::DeepStreamPipeline(PipelineConfig config)
    : config_(std::move(config)), tracker_(config_.benchmark) {}

DeepStreamPipeline::~DeepStreamPipeline() {
  cleanup();
}

std::uint64_t DeepStreamPipeline::make_frame_key(std::uint32_t source_id,
                                                 std::uint32_t frame_num) {
  return (static_cast<std::uint64_t>(source_id) << 32) |
         static_cast<std::uint64_t>(frame_num);
}

bool DeepStreamPipeline::build_uri_source_branch() {
  source_bin_ = gst_element_factory_make("uridecodebin", "uri-source");
  if (!source_bin_) {
    std::cerr << "[Pipeline] Failed to create uridecodebin.\n";
    return false;
  }

  g_object_set(G_OBJECT(source_bin_), "uri", config_.uri.c_str(), nullptr);
  g_signal_connect(source_bin_, "source-setup", G_CALLBACK(on_source_setup),
                   this);
  g_signal_connect(source_bin_, "pad-added", G_CALLBACK(on_pad_added), this);

  gst_bin_add(GST_BIN(pipeline_), source_bin_);

  // Loop only local files; seeking a live (RTSP) source makes no sense.
  if (config_.loop_eos && g_str_has_prefix(config_.uri.c_str(), "file://")) {
    GstPad* pad = gst_element_get_static_pad(nvvidconv_, "sink");
    if (!pad) {
      std::cerr << "[Pipeline] Failed to get nvvideoconvert sink pad for "
                   "file looping.\n";
      return false;
    }
    gst_pad_add_probe(
        pad,
        static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER |
                                     GST_PAD_PROBE_TYPE_EVENT_BOTH |
                                     GST_PAD_PROBE_TYPE_EVENT_FLUSH),
        on_source_loop_probe, this, nullptr);
    gst_object_unref(pad);
  }
  return true;
}

GstPadProbeReturn DeepStreamPipeline::on_source_loop_probe(
    GstPad* /*pad*/, GstPadProbeInfo* info, gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);

  if ((info->type & GST_PAD_PROBE_TYPE_BUFFER) != 0) {
    GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
    if (self->loop_offset_ > 0) {
      buf = gst_buffer_make_writable(buf);
      if (GST_BUFFER_PTS_IS_VALID(buf)) {
        GST_BUFFER_PTS(buf) += self->loop_offset_;
      }
      if (GST_BUFFER_DTS_IS_VALID(buf)) {
        GST_BUFFER_DTS(buf) += self->loop_offset_;
      }
      GST_PAD_PROBE_INFO_DATA(info) = buf;
    }
    if (GST_BUFFER_PTS_IS_VALID(buf)) {
      const GstClockTime dur = GST_BUFFER_DURATION_IS_VALID(buf)
                                   ? GST_BUFFER_DURATION(buf)
                                   : GST_MSECOND;
      const GstClockTime end = GST_BUFFER_PTS(buf) + dur;
      if (end > self->loop_max_end_) {
        self->loop_max_end_ = end;
      }
    }
    return GST_PAD_PROBE_OK;
  }

  GstEvent* event = GST_PAD_PROBE_INFO_EVENT(info);
  if (event == nullptr) {
    return GST_PAD_PROBE_OK;
  }

  switch (GST_EVENT_TYPE(event)) {
    case GST_EVENT_EOS:
      if (self->stop_requested_.load()) {
        return GST_PAD_PROBE_OK;  // Shutdown drain: let EOS through.
      }
      if (!self->loop_seek_pending_.exchange(true)) {
        // Next pass continues right after the last frame of this one.
        self->loop_offset_ = self->loop_max_end_;
        g_idle_add(on_loop_seek_idle, self);
      }
      return GST_PAD_PROBE_DROP;

    case GST_EVENT_SEGMENT: {
      if (self->loop_segment_sent_) {
        return GST_PAD_PROBE_DROP;  // Keep the original open-ended segment.
      }
      // Forward the first segment with an open end so offset buffers of
      // later passes are never clipped.
      const GstSegment* seg = nullptr;
      gst_event_parse_segment(event, &seg);
      GstSegment open_seg;
      gst_segment_copy_into(seg, &open_seg);
      open_seg.stop = GST_CLOCK_TIME_NONE;
      open_seg.duration = GST_CLOCK_TIME_NONE;
      GstEvent* new_event = gst_event_new_segment(&open_seg);
      gst_event_set_seqnum(new_event, gst_event_get_seqnum(event));
      gst_event_unref(event);
      GST_PAD_PROBE_INFO_DATA(info) = new_event;
      self->loop_segment_sent_ = true;
      return GST_PAD_PROBE_OK;
    }

    // Flushes from our loop seek must not reset nvstreammux and the rest of
    // the pipeline; QoS from sinks would make the decoder drop frames after
    // timestamps wrap.
    case GST_EVENT_FLUSH_START:
    case GST_EVENT_FLUSH_STOP:
    case GST_EVENT_QOS:
      return GST_PAD_PROBE_DROP;

    default:
      return GST_PAD_PROBE_OK;
  }
}

// With the tracker on, label each box "<class> #<track id>" so tracking is
// visible on the OSD/RTSP output.
GstPadProbeReturn DeepStreamPipeline::on_osd_sink_probe(
    GstPad* /*pad*/, GstPadProbeInfo* info, gpointer /*user_data*/) {
  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  NvDsBatchMeta* batch_meta = buf ? gst_buffer_get_nvds_batch_meta(buf) : nullptr;
  if (batch_meta == nullptr) {
    return GST_PAD_PROBE_OK;
  }
  for (NvDsMetaList* lf = batch_meta->frame_meta_list; lf; lf = lf->next) {
    auto* frame_meta = static_cast<NvDsFrameMeta*>(lf->data);
    for (NvDsMetaList* lo = frame_meta->obj_meta_list; lo; lo = lo->next) {
      auto* obj = static_cast<NvDsObjectMeta*>(lo->data);
      if (obj->object_id == UNTRACKED_OBJECT_ID) {
        continue;
      }
      const gchar* label = obj->obj_label[0] != '\0' ? obj->obj_label : "obj";
      g_free(obj->text_params.display_text);
      obj->text_params.display_text = g_strdup_printf(
          "%s #%" G_GUINT64_FORMAT, label,
          static_cast<guint64>(obj->object_id));
    }
  }
  return GST_PAD_PROBE_OK;
}

gboolean DeepStreamPipeline::on_loop_seek_idle(gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);
  if (self->stop_requested_.load() || self->nvvidconv_ == nullptr) {
    self->loop_seek_pending_.store(false);
    return G_SOURCE_REMOVE;
  }

  // Push the seek upstream from nvvideoconvert's sink pad so it reaches only
  // the file source chain (demuxer/decoder), not the rest of the pipeline.
  GstPad* pad = gst_element_get_static_pad(self->nvvidconv_, "sink");
  gboolean ok = FALSE;
  if (pad != nullptr) {
    ok = gst_pad_push_event(
        pad, gst_event_new_seek(1.0, GST_FORMAT_TIME,
                                static_cast<GstSeekFlags>(
                                    GST_SEEK_FLAG_FLUSH |
                                    GST_SEEK_FLAG_KEY_UNIT),
                                GST_SEEK_TYPE_SET, 0, GST_SEEK_TYPE_NONE,
                                GST_CLOCK_TIME_NONE));
    gst_object_unref(pad);
  }
  self->loop_seek_pending_.store(false);

  if (ok) {
    ++self->loop_count_;
    std::cout << "[Pipeline] End of file; looping (pass "
              << self->loop_count_ + 1 << ").\n";
  } else {
    std::cerr << "[Pipeline] Loop seek failed; stopping.\n";
    self->request_stop();
  }
  return G_SOURCE_REMOVE;
}

bool DeepStreamPipeline::build_v4l2_source_branch() {
  source_bin_ = gst_element_factory_make("v4l2src", "usb-source");
  v4l2_capsfilter_ = gst_element_factory_make("capsfilter", "usb-caps");
  if (!source_bin_ || !v4l2_capsfilter_) {
    std::cerr << "[Pipeline] Failed to create v4l2src or capsfilter.\n";
    return false;
  }

  g_object_set(G_OBJECT(source_bin_), "device", config_.v4l2_device.c_str(),
               nullptr);

  const std::string fmt = to_upper_copy(config_.v4l2_format);
  const bool is_mjpeg = (fmt == "MJPG" || fmt == "MJPEG");

  std::string caps_str;
  if (is_mjpeg) {
    caps_str = "image/jpeg, width=" + std::to_string(config_.camera_width) +
               ", height=" + std::to_string(config_.camera_height) +
               ", framerate=" + std::to_string(config_.camera_fps_n) + "/" +
               std::to_string(config_.camera_fps_d);
  } else {
    caps_str = "video/x-raw, format=" + fmt +
               ", width=" + std::to_string(config_.camera_width) +
               ", height=" + std::to_string(config_.camera_height) +
               ", framerate=" + std::to_string(config_.camera_fps_n) + "/" +
               std::to_string(config_.camera_fps_d);
  }

  GstCaps* usb_caps = gst_caps_from_string(caps_str.c_str());
  g_object_set(G_OBJECT(v4l2_capsfilter_), "caps", usb_caps, nullptr);
  gst_caps_unref(usb_caps);

  if (is_mjpeg) {
    jpegparse_ = gst_element_factory_make("jpegparse", "usb-jpegparse");
    mjpeg_decoder_ =
        gst_element_factory_make("nvv4l2decoder", "usb-mjpeg-decoder");
    if (!jpegparse_ || !mjpeg_decoder_) {
      std::cerr
          << "[Pipeline] Failed to create jpegparse or nvv4l2decoder.\n";
      return false;
    }
    g_object_set(G_OBJECT(mjpeg_decoder_), "mjpeg", TRUE, nullptr);
    gst_bin_add_many(GST_BIN(pipeline_), source_bin_, v4l2_capsfilter_,
                     jpegparse_, mjpeg_decoder_, nullptr);
    if (!gst_element_link_many(source_bin_, v4l2_capsfilter_, jpegparse_,
                               mjpeg_decoder_, nvvidconv_, nullptr)) {
      std::cerr << "[Pipeline] Failed to link MJPEG v4l2src branch.\n";
      return false;
    }
  } else {
    videoconvert_ = gst_element_factory_make("videoconvert", "usb-videoconvert");
    if (!videoconvert_) {
      std::cerr << "[Pipeline] Failed to create videoconvert.\n";
      return false;
    }
    gst_bin_add_many(GST_BIN(pipeline_), source_bin_, v4l2_capsfilter_,
                     videoconvert_, nullptr);
    if (!gst_element_link_many(source_bin_, v4l2_capsfilter_, videoconvert_,
                               nvvidconv_, nullptr)) {
      std::cerr << "[Pipeline] Failed to link raw v4l2src branch.\n";
      return false;
    }
  }

  return true;
}

bool DeepStreamPipeline::init() {
  if (config_.source_type == SourceType::Basler) {
    std::cerr << "[Pipeline] source.type=basler/1 requires the Basler pylon "
                 "ARM64 C++ SDK + appsrc integration (gst-plugin-pylon "
                 "requires GStreamer >= 1.20, whereas DeepStream 6.3 uses "
                 "GStreamer 1.16).\n";
    return false;
  }
  if (config_.source_type == SourceType::Zed2i) {
    std::cerr << "[Pipeline] source.type=zed2i/3 requires the Stereolabs ZED "
                 "SDK + zedsrc GStreamer plugin.\n";
    return false;
  }

  if (config_.image_save.enable) {
    std::error_code ec;
    std::filesystem::create_directories(config_.image_save.save_path, ec);
    obj_enc_lib_ = dlopen("libnvds_batch_jpegenc.so", RTLD_LAZY);
    if (!obj_enc_lib_) {
      std::cerr << "[Pipeline] Failed to load libnvds_batch_jpegenc.so: "
                << dlerror() << "\n";
      return false;
    }
    fn_enc_create_ = reinterpret_cast<FnEncCreate>(
        dlsym(obj_enc_lib_, "nvds_obj_enc_create_context"));
    fn_enc_process_ = reinterpret_cast<FnEncProcess>(
        dlsym(obj_enc_lib_, "nvds_obj_enc_process"));
    fn_enc_finish_ = reinterpret_cast<FnEncFinish>(
        dlsym(obj_enc_lib_, "nvds_obj_enc_finish"));
    fn_enc_destroy_ = reinterpret_cast<FnEncDestroy>(
        dlsym(obj_enc_lib_, "nvds_obj_enc_destroy_context"));
    if (!fn_enc_create_ || !fn_enc_process_ || !fn_enc_finish_ ||
        !fn_enc_destroy_) {
      std::cerr << "[Pipeline] Missing nvds_obj_enc symbols in "
                   "libnvds_batch_jpegenc.so.\n";
      return false;
    }
    obj_enc_ctx_ = fn_enc_create_(config_.source_gpu_id);
    if (!obj_enc_ctx_) {
      std::cerr << "[Pipeline] Failed to create nvds_obj_enc context.\n";
      return false;
    }
  }

  loop_ = g_main_loop_new(nullptr, FALSE);
  pipeline_ = gst_pipeline_new("deepstream-box-phase1");
  nvvidconv_ = gst_element_factory_make("nvvideoconvert", "pre-mux-conv");
  capsfilter_ = gst_element_factory_make("capsfilter", "pre-mux-caps");
  streammux_ = gst_element_factory_make("nvstreammux", "stream-muxer");
  nvinfer_ = gst_element_factory_make("nvinfer", "primary-nvinfer");
  sink_ = gst_element_factory_make("fakesink", "benchmark-fakesink");

  if (!loop_ || !pipeline_ || !nvvidconv_ || !capsfilter_ || !streammux_ ||
      !nvinfer_ || !sink_) {
    std::cerr << "[Pipeline] Failed to create one or more DeepStream 6.3 / "
                 "GStreamer elements.\n";
    return false;
  }

  GstCaps* caps = gst_caps_from_string("video/x-raw(memory:NVMM), format=NV12");
  g_object_set(G_OBJECT(capsfilter_), "caps", caps, nullptr);
  gst_caps_unref(caps);

  g_object_set(G_OBJECT(streammux_),
               "gpu-id", config_.mux_gpu_id,
               "batch-size", config_.batch_size,
               "width", config_.mux_width,
               "height", config_.mux_height,
               "batched-push-timeout", config_.batched_push_timeout_us,
               "enable-padding", config_.mux_enable_padding ? TRUE : FALSE,
               "live-source", config_.live_source ? 1 : 0,
               nullptr);

  g_object_set(G_OBJECT(nvinfer_),
               "config-file-path", config_.gie_config_path.c_str(),
               nullptr);

  g_object_set(G_OBJECT(sink_),
               "sync", config_.sync_sink ? TRUE : FALSE,
               "async", FALSE,
               nullptr);

  gst_bin_add_many(GST_BIN(pipeline_), nvvidconv_, capsfilter_, streammux_,
                   nvinfer_, sink_, nullptr);

  const bool src_ok = (config_.source_type == SourceType::V4l2)
                          ? build_v4l2_source_branch()
                          : build_uri_source_branch();
  if (!src_ok) {
    return false;
  }

  if (!gst_element_link(nvvidconv_, capsfilter_)) {
    std::cerr << "[Pipeline] Failed to link nvvideoconvert -> capsfilter.\n";
    return false;
  }

  mux_sink_pad_ = gst_element_get_request_pad(streammux_, "sink_0");
  GstPad* caps_src_pad = gst_element_get_static_pad(capsfilter_, "src");
  if (!mux_sink_pad_ || !caps_src_pad) {
    if (caps_src_pad) {
      gst_object_unref(caps_src_pad);
    }
    std::cerr << "[Pipeline] Failed to obtain streammux sink_0 or capsfilter src pad.\n";
    return false;
  }
  const GstPadLinkReturn link_res = gst_pad_link(caps_src_pad, mux_sink_pad_);
  gst_object_unref(caps_src_pad);
  if (link_res != GST_PAD_LINK_OK) {
    std::cerr << "[Pipeline] Failed to link capsfilter -> nvstreammux sink_0.\n";
    return false;
  }

  std::vector<GstElement*> chain = {streammux_, nvinfer_};

  if (config_.tracker.enable) {
    tracker_elem_ = gst_element_factory_make("nvtracker", "object-tracker");
    if (!tracker_elem_) {
      std::cerr << "[Pipeline] Failed to create nvtracker.\n";
      return false;
    }
    g_object_set(G_OBJECT(tracker_elem_),
                 "tracker-width", config_.tracker.tracker_width,
                 "tracker-height", config_.tracker.tracker_height,
                 "gpu-id", config_.tracker.gpu_id,
                 "ll-lib-file", config_.tracker.ll_lib_file.c_str(),
                 "ll-config-file", config_.tracker.ll_config_file.c_str(),
                 nullptr);
    gst_bin_add(GST_BIN(pipeline_), tracker_elem_);
    chain.push_back(tracker_elem_);
  }

  for (const auto& sgie : config_.secondary_gies) {
    if (!sgie.enable) {
      continue;
    }
    GstElement* sgie_elem =
        gst_element_factory_make("nvinfer", sgie.name.c_str());
    if (!sgie_elem) {
      std::cerr << "[Pipeline] Failed to create secondary nvinfer '"
                << sgie.name << "'.\n";
      return false;
    }
    g_object_set(G_OBJECT(sgie_elem),
                 "config-file-path", sgie.config_file_path.c_str(),
                 nullptr);
    if (sgie.batch_size > 0) {
      g_object_set(G_OBJECT(sgie_elem), "batch-size", sgie.batch_size,
                   nullptr);
    }
    gst_bin_add(GST_BIN(pipeline_), sgie_elem);
    sgie_elems_.push_back(sgie_elem);
    chain.push_back(sgie_elem);
  }

  if (config_.tiler.enable) {
    tiler_elem_ = gst_element_factory_make("nvmultistreamtiler", "stream-tiler");
    if (!tiler_elem_) {
      std::cerr << "[Pipeline] Failed to create nvmultistreamtiler.\n";
      return false;
    }
    g_object_set(G_OBJECT(tiler_elem_),
                 "gpu-id", config_.tiler.gpu_id,
                 "rows", config_.tiler.rows,
                 "columns", config_.tiler.columns,
                 "width", config_.tiler.width,
                 "height", config_.tiler.height,
                 "nvbuf-memory-type", config_.tiler.nvbuf_memory_type,
                 nullptr);
    gst_bin_add(GST_BIN(pipeline_), tiler_elem_);
    chain.push_back(tiler_elem_);
  }

  const bool enable_osd =
      config_.osd.enable || (config_.rtsp.enable && config_.rtsp.with_osd);
  if (enable_osd) {
    osd_conv_ = gst_element_factory_make("nvvideoconvert", "pre-osd-conv");
    osd_elem_ = gst_element_factory_make("nvdsosd", "onscreendisplay");
    if (!osd_conv_ || !osd_elem_) {
      std::cerr << "[Pipeline] Failed to create nvvideoconvert or nvdsosd.\n";
      return false;
    }
    g_object_set(G_OBJECT(osd_elem_),
                 "gpu-id", config_.osd.gpu_id,
                 "process-mode", config_.osd.process_mode,
                 "display-text", config_.osd.display_text ? TRUE : FALSE,
                 nullptr);
    gst_bin_add_many(GST_BIN(pipeline_), osd_conv_, osd_elem_, nullptr);
    chain.push_back(osd_conv_);
    chain.push_back(osd_elem_);

    if (config_.tracker.enable) {
      GstPad* osd_sink = gst_element_get_static_pad(osd_elem_, "sink");
      if (osd_sink) {
        gst_pad_add_probe(osd_sink, GST_PAD_PROBE_TYPE_BUFFER,
                          on_osd_sink_probe, nullptr, nullptr);
        gst_object_unref(osd_sink);
      }
    }
  }

  auto link_linear = [](const std::vector<GstElement*>& elems) -> bool {
    for (std::size_t i = 0; i + 1 < elems.size(); ++i) {
      if (!gst_element_link(elems[i], elems[i + 1])) {
        std::cerr << "[Pipeline] Failed to link element "
                  << GST_ELEMENT_NAME(elems[i]) << " -> "
                  << GST_ELEMENT_NAME(elems[i + 1]) << ".\n";
        return false;
      }
    }
    return true;
  };

  if (config_.mqtt.enable || config_.rtsp.enable) {
    tee_elem_ = gst_element_factory_make("tee", "output-tee");
    main_queue_ = gst_element_factory_make("queue", "main-sink-queue");
    if (!tee_elem_ || !main_queue_) {
      std::cerr << "[Pipeline] Failed to create tee or main-sink-queue.\n";
      return false;
    }
    gst_bin_add_many(GST_BIN(pipeline_), tee_elem_, main_queue_, nullptr);
    chain.push_back(tee_elem_);
    if (!link_linear(chain)) {
      return false;
    }

    auto attach_tee_branch = [&](GstElement* queue_elem,
                                 GstPad** tee_pad_out) -> bool {
      *tee_pad_out = gst_element_get_request_pad(tee_elem_, "src_%u");
      GstPad* q_sink = gst_element_get_static_pad(queue_elem, "sink");
      if (!*tee_pad_out || !q_sink) {
        if (q_sink) gst_object_unref(q_sink);
        return false;
      }
      const GstPadLinkReturn rc = gst_pad_link(*tee_pad_out, q_sink);
      gst_object_unref(q_sink);
      return rc == GST_PAD_LINK_OK;
    };

    if (!attach_tee_branch(main_queue_, &tee_main_pad_) ||
        !gst_element_link(main_queue_, sink_)) {
      std::cerr << "[Pipeline] Failed to link main benchmark branch.\n";
      return false;
    }

    if (config_.mqtt.enable) {
      mqtt_queue_ = gst_element_factory_make("queue", "mqtt-queue");
      msgconv_elem_ = gst_element_factory_make("nvmsgconv", "msg-converter");
      msgbroker_elem_ = gst_element_factory_make("nvmsgbroker", "msg-broker");
      if (!mqtt_queue_ || !msgconv_elem_ || !msgbroker_elem_) {
        std::cerr << "[Pipeline] Failed to create MQTT elements "
                     "(queue / nvmsgconv / nvmsgbroker).\n";
        return false;
      }

      g_object_set(G_OBJECT(mqtt_queue_),
                   "leaky", 2,  // downstream leaky so MQTT never stalls inference
                   "max-size-buffers", 8,
                   nullptr);
      g_object_set(G_OBJECT(msgconv_elem_),
                   "config", config_.mqtt.msgconv_config.c_str(),
                   "payload-type", config_.mqtt.payload_type,
                   "msg2p-newapi", config_.mqtt.msg2p_newapi ? TRUE : FALSE,
                   "frame-interval",
                   static_cast<guint>(config_.mqtt.frame_interval > 0
                                          ? config_.mqtt.frame_interval
                                          : 1),
                   nullptr);
      g_object_set(G_OBJECT(msgbroker_elem_),
                   "proto-lib", config_.mqtt.proto_lib.c_str(),
                   "conn-str", config_.mqtt.conn_str.c_str(),
                   "topic", config_.mqtt.topic.c_str(),
                   "sync", config_.mqtt.sync ? TRUE : FALSE,
                   "async", FALSE,
                   nullptr);
      if (!config_.mqtt.broker_config.empty()) {
        g_object_set(G_OBJECT(msgbroker_elem_), "config",
                     config_.mqtt.broker_config.c_str(), nullptr);
      }

      gst_bin_add_many(GST_BIN(pipeline_), mqtt_queue_, msgconv_elem_,
                       msgbroker_elem_, nullptr);
      if (!attach_tee_branch(mqtt_queue_, &tee_mqtt_pad_) ||
          !gst_element_link_many(mqtt_queue_, msgconv_elem_, msgbroker_elem_,
                                 nullptr)) {
        std::cerr << "[Pipeline] Failed to link MQTT output branch.\n";
        return false;
      }
    }

    if (config_.rtsp.enable) {
      if (!build_rtsp_output_branch() ||
          !attach_tee_branch(rtsp_queue_, &tee_rtsp_pad_)) {
        std::cerr << "[Pipeline] Failed to build/link RTSP output branch.\n";
        return false;
      }
    }
  } else {
    chain.push_back(sink_);
    if (!link_linear(chain)) {
      return false;
    }
  }

  GstPad* mux_src_pad = gst_element_get_static_pad(streammux_, "src");
  GstPad* sink_pad = gst_element_get_static_pad(sink_, "sink");
  if (!mux_src_pad || !sink_pad) {
    if (mux_src_pad) gst_object_unref(mux_src_pad);
    if (sink_pad) gst_object_unref(sink_pad);
    std::cerr << "[Pipeline] Failed to acquire pad probe targets.\n";
    return false;
  }

  gst_pad_add_probe(mux_src_pad, GST_PAD_PROBE_TYPE_BUFFER, on_mux_src_probe,
                    this, nullptr);
  gst_pad_add_probe(sink_pad, GST_PAD_PROBE_TYPE_BUFFER, on_infer_src_probe,
                    this, nullptr);
  gst_object_unref(mux_src_pad);
  gst_object_unref(sink_pad);

  GstBus* bus = gst_pipeline_get_bus(GST_PIPELINE(pipeline_));
  bus_watch_id_ = gst_bus_add_watch(bus, on_bus_message, this);
  gst_object_unref(bus);

  if (config_.rtsp.enable && !start_rtsp_server()) {
    return false;
  }

  return true;
}

// tee -> queue(leaky) -> nvvideoconvert -> NV12 caps -> nvv4l2h26xenc
//     -> h26xparse -> rtph26xpay -> udpsink(127.0.0.1:udp_port)
// The RTSP server (start_rtsp_server) re-serves that loopback RTP stream.
// Replaces nvrtspoutsinkbin, whose internal UDP hop is not configurable and
// delivered no packets to its own RTSP server on Jetson (DESCRIBE hung).
bool DeepStreamPipeline::build_rtsp_output_branch() {
  const bool h265 = (config_.rtsp.codec == 2);
  rtsp_queue_ = gst_element_factory_make("queue", "rtsp-queue");
  rtsp_conv_ = gst_element_factory_make("nvvideoconvert", "rtsp-conv");
  rtsp_caps_ = gst_element_factory_make("capsfilter", "rtsp-caps");
  rtsp_encoder_ = gst_element_factory_make(
      h265 ? "nvv4l2h265enc" : "nvv4l2h264enc", "rtsp-encoder");
  rtsp_parser_ =
      gst_element_factory_make(h265 ? "h265parse" : "h264parse", "rtsp-parser");
  rtsp_payloader_ = gst_element_factory_make(
      h265 ? "rtph265pay" : "rtph264pay", "rtsp-payloader");
  rtsp_udpsink_ = gst_element_factory_make("udpsink", "rtsp-udpsink");
  if (!rtsp_queue_ || !rtsp_conv_ || !rtsp_caps_ || !rtsp_encoder_ ||
      !rtsp_parser_ || !rtsp_payloader_ || !rtsp_udpsink_) {
    std::cerr << "[Pipeline] Failed to create RTSP elements (queue / "
                 "nvvideoconvert / capsfilter / nvv4l2 encoder / parser / "
                 "rtp payloader / udpsink).\n";
    return false;
  }

  g_object_set(G_OBJECT(rtsp_queue_),
               "leaky", 2,  // downstream leaky so slow RTSP never stalls FPS
               "max-size-buffers", 4,
               nullptr);

  GstCaps* nvmm_caps =
      gst_caps_from_string("video/x-raw(memory:NVMM), format=NV12");
  g_object_set(G_OBJECT(rtsp_caps_), "caps", nvmm_caps, nullptr);
  gst_caps_unref(nvmm_caps);

  // Encoder property sets differ between Jetson and dGPU builds; only set
  // what this build exposes.
  GObjectClass* enc_klass = G_OBJECT_GET_CLASS(rtsp_encoder_);
  auto enc_has = [&](const char* prop) {
    return g_object_class_find_property(enc_klass, prop) != nullptr;
  };
  if (enc_has("bitrate")) {
    g_object_set(G_OBJECT(rtsp_encoder_), "bitrate",
                 static_cast<guint>(config_.rtsp.bitrate), nullptr);
  }
  if (enc_has("iframeinterval")) {
    g_object_set(G_OBJECT(rtsp_encoder_), "iframeinterval",
                 static_cast<guint>(config_.rtsp.iframe_interval), nullptr);
  }
  if (enc_has("idrinterval")) {
    g_object_set(G_OBJECT(rtsp_encoder_), "idrinterval",
                 static_cast<guint>(config_.rtsp.iframe_interval), nullptr);
  }
  if (enc_has("insert-sps-pps")) {
    // Lets clients that join mid-stream start decoding at the next IDR.
    g_object_set(G_OBJECT(rtsp_encoder_), "insert-sps-pps", TRUE, nullptr);
  }
  if (enc_has("gpu-id")) {
    g_object_set(G_OBJECT(rtsp_encoder_), "gpu-id", config_.rtsp.gpu_id,
                 nullptr);
  }

  g_object_set(G_OBJECT(rtsp_payloader_),
               "config-interval", 1,
               "pt", 96,
               nullptr);

  g_object_set(G_OBJECT(rtsp_udpsink_),
               "host", "127.0.0.1",
               "port", config_.rtsp.udp_port,
               "async", FALSE,
               "sync", config_.rtsp.sync ? TRUE : FALSE,
               nullptr);

  gst_bin_add_many(GST_BIN(pipeline_), rtsp_queue_, rtsp_conv_, rtsp_caps_,
                   rtsp_encoder_, rtsp_parser_, rtsp_payloader_, rtsp_udpsink_,
                   nullptr);
  if (!gst_element_link_many(rtsp_queue_, rtsp_conv_, rtsp_caps_,
                             rtsp_encoder_, rtsp_parser_, rtsp_payloader_,
                             rtsp_udpsink_, nullptr)) {
    std::cerr << "[Pipeline] Failed to link RTSP encode chain.\n";
    return false;
  }
  return true;
}

bool DeepStreamPipeline::start_rtsp_server() {
  const bool h265 = (config_.rtsp.codec == 2);
  rtsp_server_ = gst_rtsp_server_new();
  if (!rtsp_server_) {
    std::cerr << "[Pipeline] Failed to create RTSP server.\n";
    return false;
  }
  const std::string service = std::to_string(config_.rtsp.port);
  g_object_set(G_OBJECT(rtsp_server_), "service", service.c_str(), nullptr);

  // udpsrc binds to loopback only, so the internal RTP port is never exposed
  // on the LAN (we run with network_mode: host).
  const std::string launch =
      "( udpsrc name=pay0 address=127.0.0.1 port=" +
      std::to_string(config_.rtsp.udp_port) +
      " buffer-size=524288 caps=\"application/x-rtp, media=video, "
      "clock-rate=90000, encoding-name=" +
      std::string(h265 ? "H265" : "H264") + ", payload=96\" )";

  GstRTSPMediaFactory* factory = gst_rtsp_media_factory_new();
  gst_rtsp_media_factory_set_launch(factory, launch.c_str());
  // One shared udpsrc for all clients; without this a second viewer would
  // fail to bind the same UDP port.
  gst_rtsp_media_factory_set_shared(factory, TRUE);

  GstRTSPMountPoints* mounts = gst_rtsp_server_get_mount_points(rtsp_server_);
  gst_rtsp_mount_points_add_factory(mounts, config_.rtsp.mount.c_str(),
                                    factory);  // takes ownership of factory
  g_object_unref(mounts);

  rtsp_server_source_id_ = gst_rtsp_server_attach(rtsp_server_, nullptr);
  if (rtsp_server_source_id_ == 0) {
    std::cerr << "[Pipeline] Failed to start RTSP server on port "
              << config_.rtsp.port << " (port already in use?).\n";
    return false;
  }
  std::cout << "[Pipeline] RTSP server listening: rtsp://<JETSON_IP>:"
            << config_.rtsp.port << config_.rtsp.mount << " (internal RTP "
            << "127.0.0.1:" << config_.rtsp.udp_port << ")\n";
  return true;
}

bool DeepStreamPipeline::run() {
  if (!pipeline_ || !loop_) {
    return false;
  }

  std::cout << "[Pipeline] Starting DeepStream 6.3 benchmark...\n";
  if (config_.source_type == SourceType::V4l2) {
    std::cout << "  Source:     v4l2://" << config_.v4l2_device << " ("
              << config_.v4l2_format << " " << config_.camera_width << "x"
              << config_.camera_height << "@" << config_.camera_fps_n << "/"
              << config_.camera_fps_d << ")\n";
  } else {
    std::cout << "  URI:        " << config_.uri << "\n";
  }
  std::cout << "  NV config:  " << config_.nv_config_path << "\n"
            << "  PGIE cfg:   " << config_.gie_config_path << "\n"
            << "  Tracker:    "
            << (config_.tracker.enable ? config_.tracker.ll_config_file
                                       : "disabled")
            << "\n"
            << "  SGIE count: " << sgie_elems_.size() << "\n"
            << "  Tiler/OSD:  "
            << (config_.tiler.enable ? "tiler=on" : "tiler=off") << ", "
            << ((config_.osd.enable ||
                 (config_.rtsp.enable && config_.rtsp.with_osd))
                    ? "osd=on"
                    : "osd=off")
            << "\n"
            << "  MQTT:       "
            << (config_.mqtt.enable
                    ? (config_.mqtt.conn_str + " topic=" + config_.mqtt.topic)
                    : "disabled")
            << "\n"
            << "  RTSP:       "
            << (config_.rtsp.enable
                    ? ("port=" + std::to_string(config_.rtsp.port) +
                       " codec=" + (config_.rtsp.codec == 2 ? "H265" : "H264") +
                       " (rtsp://<JETSON_IP>:" +
                       std::to_string(config_.rtsp.port) + config_.rtsp.mount +
                       ")")
                    : "disabled")
            << "\n"
            << "  Mux size:   " << config_.mux_width << "x" << config_.mux_height
            << " (live=" << (config_.live_source ? "true" : "false")
            << ", sync=" << (config_.sync_sink ? "true" : "false") << ")\n";

  const GstStateChangeReturn ret =
      gst_element_set_state(pipeline_, GST_STATE_PLAYING);
  if (ret == GST_STATE_CHANGE_FAILURE) {
    std::cerr << "[Pipeline] Unable to set pipeline to PLAYING state.\n";
    return false;
  }

  tracker_.start();
  if (config_.duration_sec > 0.0) {
    const auto ms = static_cast<guint>(config_.duration_sec * 1000.0);
    timeout_id_ = g_timeout_add(ms, on_duration_timeout, this);
  }

  g_main_loop_run(loop_);
  gst_element_set_state(pipeline_, GST_STATE_NULL);
  return !had_error_.load();
}

void DeepStreamPipeline::request_stop() {
  // May be called from GStreamer streaming threads (pad probes); defer the
  // EOS to the main loop so we never send events from inside a probe.
  if (!stop_requested_.exchange(true) && loop_ != nullptr) {
    g_idle_add(on_stop_idle, this);
  }
}

void DeepStreamPipeline::force_quit() {
  stop_requested_.store(true);
  if (loop_ != nullptr && g_main_loop_is_running(loop_)) {
    std::cerr << "[Pipeline] Forced stop; skipping EOS drain.\n";
    g_main_loop_quit(loop_);
  }
}

gboolean DeepStreamPipeline::on_stop_idle(gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);
  if (self->pipeline_ == nullptr || self->loop_ == nullptr ||
      !g_main_loop_is_running(self->loop_)) {
    return G_SOURCE_REMOVE;
  }
  std::cout << "[Pipeline] Stop requested; sending EOS to drain pipeline...\n";
  if (!gst_element_send_event(self->pipeline_, gst_event_new_eos())) {
    std::cerr << "[Pipeline] Failed to send EOS; quitting immediately.\n";
    g_main_loop_quit(self->loop_);
    return G_SOURCE_REMOVE;
  }
  self->eos_timeout_id_ =
      g_timeout_add(kEosDrainTimeoutMs, on_eos_drain_timeout, self);
  return G_SOURCE_REMOVE;
}

gboolean DeepStreamPipeline::on_eos_drain_timeout(gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);
  self->eos_timeout_id_ = 0;
  std::cerr << "[Pipeline] EOS drain timed out after " << kEosDrainTimeoutMs
            << " ms; quitting.\n";
  if (self->loop_ != nullptr) {
    g_main_loop_quit(self->loop_);
  }
  return G_SOURCE_REMOVE;
}

void DeepStreamPipeline::cleanup() {
  if (timeout_id_ != 0) {
    g_source_remove(timeout_id_);
    timeout_id_ = 0;
  }
  if (eos_timeout_id_ != 0) {
    g_source_remove(eos_timeout_id_);
    eos_timeout_id_ = 0;
  }
  // A stop requested right before teardown may leave an idle source pending.
  while (g_idle_remove_by_data(this)) {
  }
  if (bus_watch_id_ != 0) {
    g_source_remove(bus_watch_id_);
    bus_watch_id_ = 0;
  }
  if (pipeline_ != nullptr) {
    gst_element_set_state(pipeline_, GST_STATE_NULL);
  }
  if (mux_sink_pad_ != nullptr && streammux_ != nullptr) {
    gst_element_release_request_pad(streammux_, mux_sink_pad_);
    gst_object_unref(mux_sink_pad_);
    mux_sink_pad_ = nullptr;
  }
  if (tee_main_pad_ != nullptr && tee_elem_ != nullptr) {
    gst_element_release_request_pad(tee_elem_, tee_main_pad_);
    gst_object_unref(tee_main_pad_);
    tee_main_pad_ = nullptr;
  }
  if (tee_mqtt_pad_ != nullptr && tee_elem_ != nullptr) {
    gst_element_release_request_pad(tee_elem_, tee_mqtt_pad_);
    gst_object_unref(tee_mqtt_pad_);
    tee_mqtt_pad_ = nullptr;
  }
  if (tee_rtsp_pad_ != nullptr && tee_elem_ != nullptr) {
    gst_element_release_request_pad(tee_elem_, tee_rtsp_pad_);
    gst_object_unref(tee_rtsp_pad_);
    tee_rtsp_pad_ = nullptr;
  }
  if (rtsp_server_source_id_ != 0) {
    g_source_remove(rtsp_server_source_id_);
    rtsp_server_source_id_ = 0;
  }
  if (rtsp_server_ != nullptr) {
    g_object_unref(rtsp_server_);
    rtsp_server_ = nullptr;
  }
  if (pipeline_ != nullptr) {
    gst_object_unref(GST_OBJECT(pipeline_));
    pipeline_ = nullptr;
  }
  if (loop_ != nullptr) {
    g_main_loop_unref(loop_);
    loop_ = nullptr;
  }
  if (obj_enc_ctx_ != nullptr && fn_enc_destroy_ != nullptr) {
    fn_enc_destroy_(obj_enc_ctx_);
    obj_enc_ctx_ = nullptr;
  }
  if (obj_enc_lib_ != nullptr) {
    dlclose(obj_enc_lib_);
    obj_enc_lib_ = nullptr;
  }
}

void DeepStreamPipeline::on_source_setup(GstElement* /*decodebin*/,
                                         GstElement* source,
                                         gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);
  GObjectClass* klass = G_OBJECT_GET_CLASS(source);
  if (g_object_class_find_property(klass, "latency") != nullptr) {
    g_object_set(G_OBJECT(source), "latency", self->config_.rtsp_latency_ms,
                 nullptr);
  }
  if (g_object_class_find_property(klass, "drop-on-latency") != nullptr) {
    g_object_set(G_OBJECT(source), "drop-on-latency", TRUE, nullptr);
  }
}

void DeepStreamPipeline::on_pad_added(GstElement* /*decodebin*/,
                                      GstPad* new_pad,
                                      gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);
  GstCaps* caps = gst_pad_get_current_caps(new_pad);
  if (!caps) {
    caps = gst_pad_query_caps(new_pad, nullptr);
  }
  if (!caps) {
    return;
  }

  const GstStructure* str = gst_caps_get_structure(caps, 0);
  const gchar* name = gst_structure_get_name(str);
  if (name == nullptr || !g_str_has_prefix(name, "video/")) {
    gst_caps_unref(caps);
    return;
  }
  gst_caps_unref(caps);

  GstPad* sink_pad = gst_element_get_static_pad(self->nvvidconv_, "sink");
  if (!sink_pad) {
    return;
  }
  if (gst_pad_is_linked(sink_pad)) {
    gst_object_unref(sink_pad);
    return;
  }

  if (gst_pad_link(new_pad, sink_pad) != GST_PAD_LINK_OK) {
    std::cerr << "[Pipeline] Failed to link uridecodebin video pad -> "
                 "nvvideoconvert.\n";
  }
  gst_object_unref(sink_pad);
}

gboolean DeepStreamPipeline::on_bus_message(GstBus* /*bus*/,
                                            GstMessage* msg,
                                            gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);

  switch (GST_MESSAGE_TYPE(msg)) {
    case GST_MESSAGE_EOS: {
      // File looping is handled at the source (on_source_loop_probe), so an
      // EOS here means a real end: shutdown drain, or a non-looping source.
      if (self->eos_timeout_id_ != 0) {
        g_source_remove(self->eos_timeout_id_);
        self->eos_timeout_id_ = 0;
      }
      std::cout << (self->stop_requested_.load()
                        ? "[Pipeline] Pipeline drained (EOS).\n"
                        : "[Pipeline] End of stream reached.\n");
      g_main_loop_quit(self->loop_);
      break;
    }
    case GST_MESSAGE_ERROR: {
      gchar* debug = nullptr;
      GError* error = nullptr;
      gst_message_parse_error(msg, &error, &debug);
      std::cerr << "[Pipeline ERROR] "
                << (error ? error->message : "unknown error") << "\n";
      if (debug) {
        std::cerr << "  Debug: " << debug << "\n";
        g_free(debug);
      }
      if (error) {
        g_error_free(error);
      }
      self->had_error_.store(true);
      g_main_loop_quit(self->loop_);
      break;
    }
    case GST_MESSAGE_WARNING: {
      gchar* debug = nullptr;
      GError* warn = nullptr;
      gst_message_parse_warning(msg, &warn, &debug);
      std::cerr << "[Pipeline WARN] " << (warn ? warn->message : "") << "\n";
      if (debug) g_free(debug);
      if (warn) g_error_free(warn);
      break;
    }
    default:
      break;
  }

  return TRUE;
}

GstPadProbeReturn DeepStreamPipeline::on_mux_src_probe(
    GstPad* /*pad*/,
    GstPadProbeInfo* info,
    gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);
  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf) {
    return GST_PAD_PROBE_OK;
  }

  NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buf);
  if (!batch_meta) {
    return GST_PAD_PROBE_OK;
  }

  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(self->ts_mutex_);
  if (self->mux_timestamps_.size() > 4096) {
    self->mux_timestamps_.clear();
  }
  for (NvDsMetaList* l_frame = batch_meta->frame_meta_list; l_frame != nullptr;
       l_frame = l_frame->next) {
    auto* frame_meta = static_cast<NvDsFrameMeta*>(l_frame->data);
    if (!frame_meta) continue;
    const auto key =
        make_frame_key(frame_meta->source_id, frame_meta->frame_num);
    self->mux_timestamps_[key] = now;
  }

  return GST_PAD_PROBE_OK;
}

void DeepStreamPipeline::maybe_save_frame(
    GstBuffer* buf,
    NvDsBatchMeta* batch_meta,
    std::chrono::steady_clock::time_point now) {
  if (!config_.image_save.enable || obj_enc_ctx_ == nullptr ||
      batch_meta == nullptr) {
    return;
  }

  const double interval_sec =
      static_cast<double>(std::max(1, config_.image_save.save_fps_d)) /
      static_cast<double>(std::max(1, config_.image_save.save_fps_n));
  if (has_saved_once_) {
    const double since_last =
        std::chrono::duration<double>(now - last_save_time_).count();
    if (since_last < interval_sec) {
      return;
    }
  }

  GstMapInfo in_map_info{};
  if (!gst_buffer_map(buf, &in_map_info, GST_MAP_READ)) {
    return;
  }
  auto* surface = reinterpret_cast<NvBufSurface*>(in_map_info.data);
  if (surface == nullptr) {
    gst_buffer_unmap(buf, &in_map_info);
    return;
  }

  bool any_enqueued = false;
  for (NvDsMetaList* l_frame = batch_meta->frame_meta_list; l_frame != nullptr;
       l_frame = l_frame->next) {
    auto* frame_meta = static_cast<NvDsFrameMeta*>(l_frame->data);
    if (!frame_meta) continue;

    ++saved_image_count_;
    const std::string fname = format_image_filename(
        config_.image_save.file_name_format, saved_image_count_);
    const std::string full_path =
        (std::filesystem::path(config_.image_save.save_path) / fname).string();

    NvDsObjEncUsrArgs frame_args{};
    frame_args.isFrame = true;
    frame_args.saveImg = TRUE;
    frame_args.attachUsrMeta = FALSE;
    frame_args.scaleImg = FALSE;
    frame_args.quality = 85;
    std::snprintf(frame_args.fileNameImg, FILE_NAME_SIZE, "%s",
                  full_path.c_str());

    if (fn_enc_process_(obj_enc_ctx_, &frame_args, surface, nullptr,
                        frame_meta)) {
      any_enqueued = true;
    }
  }

  if (any_enqueued) {
    fn_enc_finish_(obj_enc_ctx_);
    last_save_time_ = now;
    has_saved_once_ = true;
  }
  gst_buffer_unmap(buf, &in_map_info);
}

GstPadProbeReturn DeepStreamPipeline::on_infer_src_probe(
    GstPad* /*pad*/,
    GstPadProbeInfo* info,
    gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);
  GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buf) {
    return GST_PAD_PROBE_OK;
  }

  NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buf);
  if (!batch_meta) {
    return GST_PAD_PROBE_OK;
  }

  const auto now = std::chrono::steady_clock::now();

  std::vector<NvDsFrameLatencyInfo> latency_info(
      batch_meta->num_frames_in_batch > 0 ? batch_meta->num_frames_in_batch
                                          : 1);
  const guint num_lat = nvds_measure_buffer_latency(buf, latency_info.data());

  for (NvDsMetaList* l_frame = batch_meta->frame_meta_list; l_frame != nullptr;
       l_frame = l_frame->next) {
    auto* frame_meta = static_cast<NvDsFrameMeta*>(l_frame->data);
    if (!frame_meta) continue;

    double stage_lat_ms = -1.0;
    {
      std::lock_guard<std::mutex> lock(self->ts_mutex_);
      const auto key =
          make_frame_key(frame_meta->source_id, frame_meta->frame_num);
      const auto it = self->mux_timestamps_.find(key);
      if (it != self->mux_timestamps_.end()) {
        stage_lat_ms =
            std::chrono::duration<double, std::milli>(now - it->second).count();
        self->mux_timestamps_.erase(it);
      }
    }

    double ds_lat_ms = -1.0;
    for (guint i = 0; i < num_lat; ++i) {
      if (latency_info[i].source_id == frame_meta->source_id &&
          latency_info[i].frame_num ==
              static_cast<guint>(frame_meta->frame_num)) {
        ds_lat_ms = latency_info[i].latency;
        break;
      }
    }

    self->tracker_.record_frame(frame_meta->num_obj_meta, stage_lat_ms,
                                ds_lat_ms);

    if (self->config_.inference_debug_enable) {
      std::cout << "[Debug] src=" << frame_meta->source_id
                << " frame=" << frame_meta->frame_num
                << " objs=" << frame_meta->num_obj_meta << "\n";
    }

    const auto seen = self->frames_seen_.fetch_add(1) + 1;
    if (self->config_.max_frames > 0 && seen >= self->config_.max_frames) {
      self->request_stop();
    }
  }

  self->maybe_save_frame(buf, batch_meta, now);

  return GST_PAD_PROBE_OK;
}

gboolean DeepStreamPipeline::on_duration_timeout(gpointer user_data) {
  auto* self = static_cast<DeepStreamPipeline*>(user_data);
  std::cout << "[Pipeline] Duration limit reached (" << self->config_.duration_sec
            << "s).\n";
  self->timeout_id_ = 0;
  self->request_stop();
  return G_SOURCE_REMOVE;
}

}  // namespace dsbox
