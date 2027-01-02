# Verified Jetson DeepStream 6.3 container tag from NVIDIA NGC / DS 6.3 docs
ARG BASE_IMAGE=nvcr.io/nvidia/deepstream-l4t:6.3-samples
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    pkg-config \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libglib2.0-dev \
    libyaml-cpp-dev \
    libgstrtspserver-1.0-0 \
    libgstrtspserver-1.0-dev \
    gstreamer1.0-rtsp \
    iproute2 \
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY CMakeLists.txt /workspace/CMakeLists.txt
COPY src /workspace/src

RUN cmake -S /workspace -B /workspace/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DDEEPSTREAM_DIR=/opt/nvidia/deepstream/deepstream-6.3 && \
    cmake --build /workspace/build -j"$(nproc)"

COPY configs /workspace/configs
COPY models /workspace/models
COPY camera_files /workspace/camera_files
COPY scripts /workspace/scripts
COPY docker-compose.yml /workspace/docker-compose.yml

RUN chmod +x /workspace/scripts/run_phase1_benchmark.sh \
      /workspace/scripts/validate_trt_engine.sh && \
    mkdir -p /workspace/camera_files/fps /workspace/camera_files/pfs /workspace/camera_files/images

ENV LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream-6.3/lib:/workspace/build
ENV PATH=/workspace/build:${PATH}

ENTRYPOINT ["/workspace/scripts/run_phase1_benchmark.sh"]
