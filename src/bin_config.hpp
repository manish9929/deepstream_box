#pragma once

#include <string>

#include "pipeline.hpp"

namespace dsbox {

// Loads bin_config.yaml into PipelineConfig and writes resolved DeepStream 6.3
// YAML nvinfer configs when [primary-gie] or [secondary-gie] overrides are set.
bool load_bin_config(const std::string& path,
                     PipelineConfig& config,
                     bool& live_explicit,
                     std::string& error_out);

}  // namespace dsbox
