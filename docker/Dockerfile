# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025-2026 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

#optional: proxy settings
# ARG HTTP_PROXY
# ARG http_proxy
# ARG HTTPS_PROXY
# ARG https_proxy
# ARG NO_PROXY
# ARG no_proxy

ENV DEBIAN_FRONTEND=noninteractive

#optional: proxy settings
# ENV HTTP_PROXY=$HTTP_PROXY
# ENV http_proxy=$http_proxy
# ENV HTTPS_PROXY=$HTTPS_PROXY
# ENV https_proxy=$https_proxy
# ENV NO_PROXY=$NO_PROXY
# ENV no_proxy=$no_proxy

ARG PYTHON_VERSION=3.13.12

RUN apt-get update && \
    apt-get install -y \
    build-essential \
    libbz2-dev \
    libffi-dev \
    libgdbm-dev \
    liblzma-dev \
    libncurses-dev \
    libreadline-dev \
    libsqlite3-dev \
    libssl-dev \
    uuid-dev \
    zlib1g-dev \
    libgl1 \
    git \
    git-lfs \
    nano \
    wget \
    unzip \
    curl \
    libglib2.0-0 \
    ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Build the exact CPython version from the official source archive
RUN cd /tmp && \
    wget -q https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz && \
    tar -xzf Python-${PYTHON_VERSION}.tgz && \
    cd Python-${PYTHON_VERSION} && \
    ./configure --enable-optimizations --with-ensurepip=install && \
    make -j"$(nproc)" && \
    make altinstall && \
    cd / && rm -rf /tmp/Python-${PYTHON_VERSION}* && \
    ln -sf /usr/local/bin/python3.13 /usr/local/bin/python && \
    ln -sf /usr/local/bin/python3.13 /usr/local/bin/python3 && \
    ln -sf /usr/local/bin/pip3.13 /usr/local/bin/pip && \
    ln -sf /usr/local/bin/pip3.13 /usr/local/bin/pip3

RUN mkdir -p /opt/datasets

WORKDIR /workspace

ENV PYTHONPATH=/workspace/stm32ai-modelzoo-services:/workspace
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

RUN mkdir -p /workspace/stm32ai-modelzoo-services
COPY . /workspace/stm32ai-modelzoo-services

RUN python -m venv /workspace/stm32ai-modelzoo-services/.venv && \
    /bin/bash -c "source /workspace/stm32ai-modelzoo-services/.venv/bin/activate && pip install --upgrade pip && pip install --no-cache-dir -r /workspace/stm32ai-modelzoo-services/requirements.txt"

RUN echo "source /workspace/stm32ai-modelzoo-services/.venv/bin/activate" >> ~/.bashrc

RUN git lfs install

CMD ["/bin/bash"]