# 学内 GPGPU (Slurm + rootless Docker) で学習するためのイメージ。リポジトリのルートで:
#   docker build -t twin-train:1.0 -f learning/server/Dockerfile .
# NGC の PyTorch イメージは torch が古く (25.06 は 2.8), tensordict 0.15.6 (torch>=2.11) と合わないので,
# 素の Python に PyTorch 公式の CUDA 12.8 ビルドを入れる。2.11 に固定 (新しい torch は torch.jit.script が無く, rsl_rl の書き出しが落ちる)。 (CUDA のライブラリは wheel に入っている。要るのはドライバだけ)
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libglib2.0-0 libgomp1 git tmux \
        libx11-6 libxext6 libxi6 libxinerama1 libxxf86vm1 libxrender1 libxrandr2 libxcursor1 libxfixes3 \
        libglu1-mesa libgbm1 libxkbcommon0 libfontconfig1 libfreetype6 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
COPY learning/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
# GPU のドライバ (EGL を含む) をコンテナに入れてもらう。X11 のライブラリは画面が無くても pyglet (Genesis の描画) の import に要る
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=all PYOPENGL_PLATFORM=egl
