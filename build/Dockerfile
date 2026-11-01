# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04@sha256:c3fde347d52d578c84fd644bc177bc7ec333feaf11550d990da4084d7612e4c7

ARG DEBIAN_FRONTEND=noninteractive
ARG UV_WHEEL=uv-0.13.5-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
ARG VLLM_WHEEL=vllm-0.29.1rc1.dev402+ga5a30471f-cp38-abi3-manylinux_2_28_x86_64.whl

RUN apt-get update \
    && apt-get install -y --no-install-recommends --allow-change-held-packages \
        ca-certificates \
        curl \
        gcc \
        libcublas-13-0=13.1.1.3-1 \
        libcublas-dev-13-0=13.1.1.3-1 \
        libcurand-dev-13-0=10.4.0.35-1 \
        libnuma-dev \
        numactl \
        patch \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        cuda-cuobjdump-13-0=13.0.85-1 \
        cuda-cudart-13-0=13.0.88-1 \
        cuda-cudart-dev-13-0=13.0.88-1 \
        cuda-nvcc-13-0=13.0.88-1 \
        cuda-nvrtc-13-0=13.0.88-1 \
    && rm -rf /var/lib/apt/lists/*

COPY artifacts/${UV_WHEEL} /tmp/uv.whl
RUN python3.12 -c 'import zipfile; zipfile.ZipFile("/tmp/uv.whl").extractall("/tmp/uv-wheel")' \
    && install -m 0755 /tmp/uv-wheel/uv-0.13.5.data/scripts/uv /usr/local/bin/uv \
    && install -m 0755 /tmp/uv-wheel/uv-0.13.5.data/scripts/uvx /usr/local/bin/uvx \
    && rm -rf /tmp/uv.whl /tmp/uv-wheel

COPY artifacts/vllm-a5a30471.tar.gz /tmp/vllm-source.tar.gz
RUN mkdir -p /build/vllm \
    && tar -xzf /tmp/vllm-source.tar.gz -C /build/vllm --strip-components=1 \
    && rm /tmp/vllm-source.tar.gz

COPY patches/ /tmp/patches/
RUN cd /build/vllm \
    && patch -p1 < /tmp/patches/001-qwen38-ple-ssd.patch \
    && patch -p1 < /tmp/patches/002-pp2-overlay.patch \
    && patch -p1 -b < /tmp/patches/003-w4a16-mtp-draft-head.patch

COPY pylock.toml /build/pylock.toml
COPY artifacts/${VLLM_WHEEL} /tmp/${VLLM_WHEEL}
RUN uv venv --python 3.12 /opt/v \
    && uv pip install --python /opt/v/bin/python --no-deps --require-hashes -r /build/pylock.toml \
    && uv pip install --python /opt/v/bin/python --no-deps /tmp/${VLLM_WHEEL} \
    && cd /build/vllm \
    && VLLM_USE_PRECOMPILED=1 \
        VLLM_VERSION_OVERRIDE=0.29.1rc1.dev402+ga5a30471f.ple1 \
        SETUPTOOLS_SCM_PRETEND_VERSION=0.29.1rc1.dev402+ga5a30471f.ple1 \
        VLLM_PRECOMPILED_WHEEL_LOCATION=/tmp/${VLLM_WHEEL} \
        uv pip install --python /opt/v/bin/python --reinstall \
        --config-settings editable_mode=compat --no-deps --no-build-isolation -e . \
    && /opt/v/bin/python -c "import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); import os; [z.extract(n, '/build/vllm') for n in z.namelist() if n.startswith(('vllm/third_party/', 'vllm/vllm_flash_attn/')) and not os.path.exists('/build/vllm/' + n)]" /tmp/${VLLM_WHEEL} \
    && cc -O3 -shared -fPIC -Wall -Wextra -Werror \
        vllm/models/qwen4_exp/nvidia/ple_ssd_io.c -o /opt/ple_ssd_io.so \
    && rm -f /build/vllm/vllm/vllm-rs \
    && rm -rf /tmp/${VLLM_WHEEL} /tmp/patches /tmp/uvcache

ENV PATH=/opt/v/bin:/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    UV_HTTP_TIMEOUT=500 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_CACHE_DIR=/tmp/uvcache \
    UV_OVERRIDE= \
    VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
    TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0 10.0 12.0" \
    VLLM_USAGE_SOURCE=production-docker-image \
    VLLM_BUILD_COMMIT=unknown \
    VLLM_BUILD_PIPELINE=local \
    VLLM_BUILD_URL= \
    VLLM_IMAGE_TAG=local/vllm-openai:dev \
    Q38_PLE_SERIALIZE_LARGE_INPUTS= \
    PYTHONPATH= \
    VLLM_REVISION=a5a30471ff2bb7f0824f2da10e358af98d304472 \
    CUDA_HOME=/usr/local/cuda \
    VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
    HF_HUB_OFFLINE=1 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false

LABEL org.opencontainers.image.source="https://github.com/vllm-project/vllm" \
      org.opencontainers.image.revision="unknown" \
      org.opencontainers.image.version="local/vllm-openai:dev" \
      org.opencontainers.image.url="" \
      ai.vllm.build.commit="unknown" \
      ai.vllm.build.pipeline="local" \
      ai.vllm.build.url="" \
      ai.vllm.image.tag="local/vllm-openai:dev"

WORKDIR /opt/qwen-flash-sm80
ENTRYPOINT []
CMD ["python3", "-m", "vllm.entrypoints.openai.api_server", "--help"]
