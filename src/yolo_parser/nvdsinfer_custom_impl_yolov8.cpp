#if __has_include("NvCaffeParser.h") && __has_include("NvUffParser.h")
#include "nvdsinfer_custom_impl.h"
#else
#include <vector>
#include "nvdsinfer.h"

extern "C" {
typedef struct {
  unsigned int numClassesConfigured;
  std::vector<float> perClassPreclusterThreshold;
  std::vector<float> perClassPostclusterThreshold;
  std::vector<float>& perClassThreshold = perClassPreclusterThreshold;
} NvDsInferParseDetectionParams;
}
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {

inline float clamp_f(float val, float lo, float hi) {
  return std::max(lo, std::min(val, hi));
}

void append_clamped_box(std::vector<NvDsInferParseObjectInfo>& object_list,
                        float x1,
                        float y1,
                        float x2,
                        float y2,
                        unsigned int class_id,
                        float confidence,
                        float net_width,
                        float net_height) {
  if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) ||
      !std::isfinite(y2) || !std::isfinite(confidence)) {
    return;
  }

  const float cx1 = clamp_f(x1, 0.0f, net_width);
  const float cy1 = clamp_f(y1, 0.0f, net_height);
  const float cx2 = clamp_f(x2, 0.0f, net_width);
  const float cy2 = clamp_f(y2, 0.0f, net_height);

  const float w = cx2 - cx1;
  const float h = cy2 - cy1;
  if (w <= 0.0f || h <= 0.0f) {
    return;
  }

  NvDsInferParseObjectInfo obj{};
  obj.classId = class_id;
  obj.left = cx1;
  obj.top = cy1;
  obj.width = w;
  obj.height = h;
  obj.detectionConfidence = confidence;
  object_list.push_back(obj);
}

inline float class_threshold(const NvDsInferParseDetectionParams& params,
                             unsigned int class_id) {
  if (class_id < params.perClassPreclusterThreshold.size()) {
    return params.perClassPreclusterThreshold[class_id];
  }
  return 0.25f;
}

bool parse_channels_first(const float* data,
                          unsigned int channels,
                          unsigned int num_anchors,
                          unsigned int num_classes,
                          const NvDsInferNetworkInfo& network_info,
                          const NvDsInferParseDetectionParams& detection_params,
                          std::vector<NvDsInferParseObjectInfo>& object_list) {
  if (channels != 4 + num_classes) {
    return false;
  }

  const float net_w = static_cast<float>(network_info.width);
  const float net_h = static_cast<float>(network_info.height);

  for (unsigned int a = 0; a < num_anchors; ++a) {
    float best_score = -1.0f;
    unsigned int best_class = 0;
    for (unsigned int c = 0; c < num_classes; ++c) {
      const float score = data[(4 + c) * num_anchors + a];
      if (score > best_score) {
        best_score = score;
        best_class = c;
      }
    }

    if (!(best_score >= class_threshold(detection_params, best_class))) {
      continue;
    }

    const float cx = data[0 * num_anchors + a];
    const float cy = data[1 * num_anchors + a];
    const float w = data[2 * num_anchors + a];
    const float h = data[3 * num_anchors + a];

    append_clamped_box(object_list, cx - 0.5f * w, cy - 0.5f * h,
                       cx + 0.5f * w, cy + 0.5f * h, best_class, best_score,
                       net_w, net_h);
  }
  return true;
}

bool parse_anchors_first(const float* data,
                         unsigned int num_anchors,
                         unsigned int stride,
                         unsigned int num_classes,
                         const NvDsInferNetworkInfo& network_info,
                         const NvDsInferParseDetectionParams& detection_params,
                         std::vector<NvDsInferParseObjectInfo>& object_list) {
  if (stride != 4 + num_classes) {
    return false;
  }

  const float net_w = static_cast<float>(network_info.width);
  const float net_h = static_cast<float>(network_info.height);

  for (unsigned int a = 0; a < num_anchors; ++a) {
    const float* row = data + a * stride;
    float best_score = -1.0f;
    unsigned int best_class = 0;
    for (unsigned int c = 0; c < num_classes; ++c) {
      const float score = row[4 + c];
      if (score > best_score) {
        best_score = score;
        best_class = c;
      }
    }

    if (!(best_score >= class_threshold(detection_params, best_class))) {
      continue;
    }

    const float cx = row[0];
    const float cy = row[1];
    const float w = row[2];
    const float h = row[3];

    append_clamped_box(object_list, cx - 0.5f * w, cy - 0.5f * h,
                       cx + 0.5f * w, cy + 0.5f * h, best_class, best_score,
                       net_w, net_h);
  }
  return true;
}

// Parses [N, 6] end-to-end detections: (x1, y1, x2, y2, confidence, class_id).
bool parse_compact_six(const float* data,
                       unsigned int num_anchors,
                       unsigned int num_classes,
                       const NvDsInferNetworkInfo& network_info,
                       const NvDsInferParseDetectionParams& detection_params,
                       std::vector<NvDsInferParseObjectInfo>& object_list) {
  const float net_w = static_cast<float>(network_info.width);
  const float net_h = static_cast<float>(network_info.height);

  for (unsigned int a = 0; a < num_anchors; ++a) {
    const float* row = data + a * 6;
    const float score = row[4];
    if (!std::isfinite(score) || !std::isfinite(row[5])) {
      continue;
    }
    const int raw_cls = static_cast<int>(std::lround(row[5]));
    if (raw_cls < 0 || static_cast<unsigned int>(raw_cls) >= num_classes) {
      continue;
    }
    const auto class_id = static_cast<unsigned int>(raw_cls);
    if (!(score >= class_threshold(detection_params, class_id))) {
      continue;
    }

    append_clamped_box(object_list, row[0], row[1], row[2], row[3], class_id,
                       score, net_w, net_h);
  }
  return true;
}

bool parse_yolo_common(
    const char* parser_name,
    std::vector<NvDsInferLayerInfo> const& output_layers,
    NvDsInferNetworkInfo const& network_info,
    NvDsInferParseDetectionParams const& detection_params,
    std::vector<NvDsInferParseObjectInfo>& object_list) {
  if (output_layers.empty() || output_layers[0].buffer == nullptr) {
    std::cerr << "[" << parser_name << "] Missing output layer buffer.\n";
    return false;
  }

  const NvDsInferLayerInfo& layer = output_layers[0];
  const NvDsInferDims& dims = layer.inferDims;
  const unsigned int num_classes = detection_params.numClassesConfigured;
  const auto* data = static_cast<const float*>(layer.buffer);

  unsigned int d0 = 0;
  unsigned int d1 = 0;
  if (dims.numDims == 2) {
    d0 = dims.d[0];
    d1 = dims.d[1];
  } else if (dims.numDims == 3 && dims.d[0] == 1) {
    d0 = dims.d[1];
    d1 = dims.d[2];
  } else {
    std::cerr << "[" << parser_name << "] Unsupported output tensor rank: "
              << dims.numDims << "\n";
    return false;
  }

  // Standard Ultralytics YOLOv8 ONNX export: [4 + num_classes, num_anchors]
  if (d0 == 4 + num_classes) {
    return parse_channels_first(data, d0, d1, num_classes, network_info,
                                detection_params, object_list);
  }

  // Transposed YOLOv8 ONNX export: [num_anchors, 4 + num_classes]
  if (d1 == 4 + num_classes) {
    return parse_anchors_first(data, d0, d1, num_classes, network_info,
                               detection_params, object_list);
  }

  // End-to-end YOLO26 / DeepStream-Yolo export: [N, 6] -> (x1, y1, x2, y2, conf, cls)
  if (d1 == 6) {
    return parse_compact_six(data, d0, num_classes, network_info,
                             detection_params, object_list);
  }

  std::cerr << "[" << parser_name << "] Unexpected output dimensions [" << d0
            << ", " << d1 << "] for num_classes=" << num_classes << "\n";
  return false;
}

}  // namespace

extern "C" bool NvDsInferParseYoloV8(
    std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
    NvDsInferNetworkInfo const& networkInfo,
    NvDsInferParseDetectionParams const& detectionParams,
    std::vector<NvDsInferParseObjectInfo>& objectList) {
  return parse_yolo_common("NvDsInferParseYoloV8", outputLayersInfo, networkInfo,
                           detectionParams, objectList);
}

extern "C" bool NvDsInferParseYolo26(
    std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
    NvDsInferNetworkInfo const& networkInfo,
    NvDsInferParseDetectionParams const& detectionParams,
    std::vector<NvDsInferParseObjectInfo>& objectList) {
  return parse_yolo_common("NvDsInferParseYolo26", outputLayersInfo, networkInfo,
                           detectionParams, objectList);
}

#if __has_include("NvCaffeParser.h") && __has_include("NvUffParser.h")
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYoloV8);
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYolo26);
#endif
