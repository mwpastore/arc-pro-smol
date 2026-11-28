# Prism llama.cpp fork built for Intel Arc (SYCL), plus the Bonsai demo runtime.
# Build context: the fork source (./prism-llama.cpp), e.g.
#   docker build -f Dockerfile prism-llama.cpp

ARG OMIX_VERSION=0.5.0

# Web UI, embedded into llama-server at build time.
FROM docker.io/node:26-bookworm-slim AS ui
WORKDIR /src/tools/ui
COPY tools/ui/package.json tools/ui/package-lock.json ./
RUN npm ci
COPY tools/ui/ ./
RUN npm run build

FROM docker.io/intel/omix:${OMIX_VERSION}-devel-ubuntu24.04 AS build
# Arc Pro B50 / B580 = Battlemage G21. Compiles GPU kernels ahead of time for
# this device and enables the PTQ1_0/PQ2_0 XMX kernels.
ARG SYCL_DEVICE_ARCH=bmg-g21
ARG DNNL_PACKAGE=intel-oneapi-dnnl-devel-2026.1
SHELL ["/bin/bash", "-c"]
RUN apt-get update \
    && apt-get install -y --no-install-recommends ninja-build ${DNNL_PACKAGE} \
    && rm -rf /var/lib/apt/lists/*
COPY . /src
COPY --from=ui /src/tools/ui/dist /src/tools/ui/dist
RUN . /opt/intel/oneapi/setvars.sh --force \
    && cmake -S /src -B /app -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=icx \
        -DCMAKE_CXX_COMPILER=icpx \
        -DGGML_SYCL=ON \
        -DGGML_SYCL_F16=ON \
        -DGGML_SYCL_DEVICE_ARCH=${SYCL_DEVICE_ARCH} \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
    && cmake --build /app \
    && cp -P /opt/intel/oneapi/dnnl/latest/lib/libdnnl.so* /app/bin/

FROM docker.io/intel/omix:${OMIX_VERSION}-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# Same path as in the build stage, so the binaries' RUNPATH still resolves.
COPY --from=build /app/bin /app/bin
ENV BONSAI_LLAMA_BIN=/app/bin
ENTRYPOINT ["/bin/sh", "-c", ". /opt/intel/oneapi/setvars.sh && /workspace/scripts/start_llama_server.sh"]
