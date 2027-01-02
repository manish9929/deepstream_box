cmake_minimum_required(VERSION 3.16)
project(deepstream_box LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(DEEPSTREAM_DIR "/opt/nvidia/deepstream/deepstream-6.3" CACHE PATH "Path to DeepStream 6.3 SDK")

if(NOT EXISTS "${DEEPSTREAM_DIR}/sources/includes/gstnvdsmeta.h")
  message(FATAL_ERROR "DeepStream 6.3 headers not found under DEEPSTREAM_DIR=${DEEPSTREAM_DIR}")
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED IMPORTED_TARGET
  gstreamer-1.0
  gstreamer-app-1.0
  gstreamer-rtsp-server-1.0
  glib-2.0
)
pkg_check_modules(YAML_CPP REQUIRED IMPORTED_TARGET yaml-cpp)

set(CMAKE_INSTALL_RPATH "${DEEPSTREAM_DIR}/lib;$ORIGIN")
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)

add_library(nvdsinfer_custom_impl_yolov8 SHARED
  src/yolo_parser/nvdsinfer_custom_impl_yolov8.cpp
)

target_include_directories(nvdsinfer_custom_impl_yolov8 PRIVATE
  "${DEEPSTREAM_DIR}/sources/includes"
)

target_compile_options(nvdsinfer_custom_impl_yolov8 PRIVATE
  -Wall -Wextra -Wpedantic -O3
)

add_executable(deepstream_box
  src/main.cpp
  src/bin_config.cpp
  src/pipeline.cpp
  src/benchmark.cpp
)

target_include_directories(deepstream_box PRIVATE
  src
  "${DEEPSTREAM_DIR}/sources/includes"
)

target_link_directories(deepstream_box PRIVATE
  "${DEEPSTREAM_DIR}/lib"
)

target_link_libraries(deepstream_box PRIVATE
  PkgConfig::GST
  PkgConfig::YAML_CPP
  nvdsgst_meta
  nvds_meta
  ${CMAKE_DL_LIBS}
)

target_compile_options(deepstream_box PRIVATE
  -Wall -Wextra -Wpedantic -O3
)

install(TARGETS deepstream_box nvdsinfer_custom_impl_yolov8
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
)
