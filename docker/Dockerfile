# radio-worker as a container: the capability worker for Docker hosts (docker-host: align_lyrics, render_art, embed).
# The image carries everything a container worker can provide without host tools: SDXL-Turbo through
# stable-diffusion.cpp (Vulkan, q8_0 GGUF, 768px/4-step; the default) or diffusers,
# faster-whisper + the Needleman-Wunsch LRC aligner, and bge-small embeddings. ACE Music and the llama.cpp LLM stay
# native on GPU-host (compose / render_audio), so this image never loads them.
# Python 3.14 (newest line every ML dependency ships wheels for: onnxruntime, needed by faster-whisper, has no 3.15
# wheel yet; bump to 3.15 when it does). torch comes from PyPI with its CUDA 13
# libraries (docker-host's driver 610 supports CUDA 13; fp16 on Turing, no bf16/FP8 needed). pytorch/pytorch:latest is
# not used: that tag is stale (torch 2.2, Python 3.10) and current diffusers/transformers refuse it.
FROM python:3.14.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive TZ=America/New_York \
    HF_HOME=/models/hf RADIO_LRC_MODEL_DIR=/models/whisper RADIO_WORKER_OUT=/work \
    RADIO_WORKER_CAPABILITIES=align_lyrics,render_art,embed \
    RADIO_ART_ENGINE=sdcpp RADIO_ART_SIZE=768 RADIO_ART_STEPS=4 RADIO_ART_OFFLOAD=model \
    RADIO_SD_CLI=/usr/local/bin/sd-cli RADIO_ART_MODEL=/models/sdxl-turbo/sdxl_turbo_q8_0.gguf \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics VK_DRIVER_FILES=/opt/sdcpp/nvidia_egl_icd.json \
    RADIO_LRC_INPROCESS=1 RADIO_LRC_DEVICE=cpu RADIO_WORKER_PORT=8765

# ffprobe: the aligner reads the song length with it. libvulkan1 + libgomp1: stable-diffusion.cpp's Vulkan build.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg tzdata libvulkan1 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# stable-diffusion.cpp: latest leejet release, Linux Vulkan build, into /opt/sdcpp. The NVIDIA container runtime
# ("graphics" capability) mounts the driver's Vulkan ICD as libGLX_nvidia, which cannot create an instance without
# an X server; the EGL entry point works headless, so the loader is pointed at an EGL ICD manifest instead.
RUN python - <<'EOF'
import io, json, os, urllib.request, zipfile
rel = json.load(urllib.request.urlopen("https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"))
url = next(a["browser_download_url"] for a in rel["assets"] if a["name"].endswith("-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"))
zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read())).extractall("/opt/sdcpp")
for f in os.listdir("/opt/sdcpp"):
    os.chmod(os.path.join("/opt/sdcpp", f), 0o755)
json.dump({"file_format_version": "1.0.1", "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.4.341"}},
          open("/opt/sdcpp/nvidia_egl_icd.json", "w"))
open("/opt/sdcpp/RELEASE", "w").write(rel["tag_name"] + "\n")
open("/usr/local/bin/sd-cli", "w").write('#!/bin/sh\nLD_LIBRARY_PATH=/opt/sdcpp exec /opt/sdcpp/sd-cli "$@"\n')
os.chmod("/usr/local/bin/sd-cli", 0o755)
EOF

WORKDIR /opt/radio-worker
COPY requirements-ml.txt .
RUN pip install -r requirements-ml.txt
COPY radio_worker.py radio_lora.py radio_lrc.py radio_ml.py ./

# uid 1000 owns the model cache and scratch space (the host bind mount must be writable by 1000)
RUN (getent passwd 1000 >/dev/null || useradd --uid 1000 --create-home radio) \
 && mkdir -p /models /work && chown 1000:1000 /models /work
USER 1000
VOLUME /models
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('RADIO_WORKER_PORT', '8765'), timeout=4)"

CMD ["python", "/opt/radio-worker/radio_worker.py"]
