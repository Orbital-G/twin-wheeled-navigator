# 学内 GPGPU (Slurm + rootless Docker) で学習するためのイメージ。リポジトリのルートで:
#   docker build -t twin-train:1.0 -f learning/server/Dockerfile .
# torch はベースのイメージに入っているものを使う (A4500 / H100 なら CUDA 12 のビルドでよい)
FROM nvcr.io/nvidia/pytorch:25.06-py3
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 libglib2.0-0 tmux \
    && rm -rf /var/lib/apt/lists/*
COPY learning/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
ENV PYOPENGL_PLATFORM=egl
