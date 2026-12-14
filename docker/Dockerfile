# radio-worker as a container: the capability worker for Docker hosts (docker-host: align_lyrics, render_art, embed).
# The image carries everything a container worker can provide without host tools: SDXL-Turbo through diffusers,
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
    RADIO_ART_ENGINE=diffusers RADIO_ART_SIZE=512 RADIO_ART_STEPS=1 RADIO_ART_OFFLOAD=model \
    RADIO_LRC_INPROCESS=1 RADIO_LRC_DEVICE=cpu RADIO_WORKER_PORT=8765

# ffprobe: the aligner reads the song length with it
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/radio-worker
COPY requirements-ml.txt .
RUN pip install -r requirements-ml.txt
COPY radio_worker.py radio_lrc.py radio_ml.py ./

# uid 1000 owns the model cache and scratch space (the host bind mount must be writable by 1000)
RUN (getent passwd 1000 >/dev/null || useradd --uid 1000 --create-home radio) \
 && mkdir -p /models /work && chown 1000:1000 /models /work
USER 1000
VOLUME /models
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('RADIO_WORKER_PORT', '8765'), timeout=4)"

CMD ["python", "/opt/radio-worker/radio_worker.py"]
