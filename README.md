# radio-worker

Capability worker for [radio.helv.io](https://radio.helv.io). Every generation stage of a song is a **capability**; a
worker provides any subset of them, set by `RADIO_WORKER_CAPABILITIES`. The orchestrator discovers what each
configured worker provides and routes each job to a healthy worker that advertises the capability. Moving a stage to
another host is an env change on the workers; no code changes.

| Capability | Endpoint | Engine |
| --- | --- | --- |
| `compose` | `POST /compose` | Maestro's LLM: llama.cpp in the dockerized `radio-llm` stack, which the worker starts/stops |
| `render_audio` | `POST /generate` | ACE Music (`acemusic`, port 23765) |
| `render_art` | `POST /art` | SDXL-Turbo: stable-diffusion.cpp `sd-cli` (`RADIO_ART_ENGINE=sdcpp`) or diffusers fp16 with CPU offload (`diffusers`) |
| `align_lyrics` | `POST /align` | faster-whisper `small` (multilingual) word timestamps + Needleman-Wunsch alignment to the known lyrics (`radio_lrc.py`) |
| `embed` | `POST /embed` | bge-small (`BAAI/bge-small-en-v1.5`) sentence embeddings, L2-normalised |

A worker loads only the models of the capabilities it provides: the docker-host container never touches ACE or the LLM, and
GPU-host no longer loads SDXL or whisper.

## Placement

| Host | How it runs | Capabilities |
| --- | --- | --- |
| **GPU-host** (RTX 5070 Ti, 16 GB) | systemd **user** unit `radio-worker.service`, native | `compose,render_audio` |
| **docker-host** (RTX 2080, 8 GB) | Docker container `ghcr.io/helv-io/radio-worker`, Komodo stack `radio-worker` (`deploy/docker/compose.yaml`) | `align_lyrics,render_art,embed` |

Without `RADIO_WORKER_CAPABILITIES` a worker keeps its v1.6 behaviour (`render_audio,render_art,align_lyrics`, plus
`compose` in shared GPU mode), so an old env file still works.

## Protocol (v1)

```
GET  /capabilities   {protocol, node, host, version, capabilities[], ready{cap: bool}, engines{cap: name}, gpu{name, used, total}}
GET  /health         node state + the same capabilities/host/protocol; GPU memory; LLM/ACE state on a GPU-swap node
POST /compose        (compose)       OpenAI-style chat request -> chat completion
POST /generate       (render_audio)  {caption, lyrics, seed, async, meta, align?, art?} -> async: 202 {job}
GET  /jobs, /jobs/<id>               async render jobs (finished ones kept 6 h on disk, adopted after a redeploy)
POST /art            (render_art)    {prompt, seed} -> {file, seconds, backend, seed, prompt, size, engine}
POST /align          (align_lyrics)  {lyrics, audio_b64, format?, title?, artist?, language?} -> {text (LRC), aligner, coverage, seconds, node}
POST /embed          (embed)         {texts[1..256]} -> {model, dim, vectors}
GET|DELETE /files/<name>.{flac,png,lrc}
POST /release        unload ACE now (render_audio nodes)
```

`/health` and `/capabilities` are open (no secrets in them); everything else requires
`Authorization: Bearer <RADIO_WORKER_TOKEN>` when a token is set. A capability the worker does not provide answers
**404** `{"error": "capability ... is not provided by this worker"}`; a GPU held by someone else answers **409**.

`/generate` still bundles a cover (`art`) and the LRC (unless `align: false`) when the worker provides those
capabilities, for orchestrators older than the capability scheduler. The capability orchestrator sends `align: false`
and no `art`, and dispatches `/art` (in parallel with the render) and `/align` (after it) to whichever workers
advertise them.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `RADIO_WORKER_CAPABILITIES` | *(v1.6 set, above)* | Comma list of `compose,render_audio,render_art,align_lyrics,embed`. Unknown names are ignored. |
| `RADIO_WORKER_TOKEN` | | Bearer token (letters, numbers, dashes). Secret: env file / Komodo environment only. |
| `RADIO_NODE` | `node` | Name reported to the orchestrator, which the station UI shows. Set it on the host (env file or stack env). |
| `RADIO_WORKER_PORT` | `8765` | |
| `RADIO_WARM` | `0` | `1` loads this worker's torch/whisper models at start. |
| `RADIO_GPU_MODE` | `dedicated` | `shared` = LLM and ACE take turns on one GPU (GPU-host). |
| `RADIO_LLM_CONTAINER`, `RADIO_LLM_URL`, `RADIO_LLM_MODEL`, `RADIO_LLM_UNIT`, `RADIO_LLM_BACKEND_PORT` | | compose: the LLM container/unit the worker starts/stops and talks to. |
| `RADIO_ACE_PRECISION`, `RADIO_LM_SHARE_MAX`, `RADIO_FOREIGN_GPU_MIB`, `RADIO_IDLE_UNLOAD` | | render_audio: ACE settings, foreign-VRAM busy limit, idle unload. |
| `RADIO_ART_ENGINE` | `sdcpp` | render_art engine: `sdcpp` (`RADIO_SD_CLI`, `RADIO_ART_MODEL`, `RADIO_ART_GPU_MIB`, `RADIO_ART_CPU_THREADS`) or `diffusers`. |
| `RADIO_ART_SIZE`, `RADIO_ART_STEPS` | sdcpp 768/4, diffusers 512/1 | |
| `RADIO_ART_OFFLOAD` | `model` | diffusers: `model` (~5.5 GB peak), `sequential` (~2-3 GB, slower), `none` (~7.5 GB). A CUDA OOM retries once sequentially. |
| `RADIO_ART_HF_MODEL`, `RADIO_ART_HF_VAE`, `RADIO_ART_IDLE_UNLOAD` | `stabilityai/sdxl-turbo`, `madebyollin/sdxl-vae-fp16-fix`, `0` | diffusers model, fp16-safe VAE, idle unload seconds (0 = keep). |
| `RADIO_LRC_INPROCESS` | `0` | `1` = run the aligner inside the worker (container); `0` = spawn `RADIO_LRC_PYTHON` (the aligner venv, GPU-host layout). |
| `RADIO_LRC_DEVICE`, `RADIO_LRC_COMPUTE`, `RADIO_LRC_THREADS`, `RADIO_LRC_MODEL`, `RADIO_LRC_MODEL_DIR`, `RADIO_LRC_TIMEOUT` | `cpu`, int8, 12, `small` | align_lyrics. Default Whisper model is multilingual `small` (same CPU footprint as `small.en`). `/align` and `radio_lrc.py align --language` take an optional ISO-639-1 code (`en`, `pt`, `es`, `it`, `zh`, …), a name, or a regional tag (`pt-BR`, `zh-CN`); omitted/`null`/`""` lets Whisper auto-detect. `cuda` needs CTranslate2's CUDA 12 cuBLAS/cuDNN 9 libs and falls back to the CPU when they are missing. Hosts with `HF_HUB_OFFLINE=1` must already have the `small` weights in `RADIO_LRC_MODEL_DIR`. |
| `RADIO_EMBED_MODEL`, `RADIO_EMBED_DEVICE` | `BAAI/bge-small-en-v1.5`, `auto` | embed. |

## docker-host: container worker (Komodo stack `radio-worker`)

`deploy/docker/compose.yaml` is the stack; `deploy/docker/.env.example` lists its environment (`RADIO_WORKER_TOKEN` is
a `CHANGE_ME` placeholder). The image is built from `docker/Dockerfile` (`python:3.14.11-slim` + torch, diffusers,
sentence-transformers, faster-whisper) and published as `ghcr.io/helv-io/radio-worker:latest` by the Release
workflow on a `v*` tag. It joins the `web` network, so the orchestrator reaches it at `http://radio-worker:8765`;
models are cached in `/docker/radio-worker` (writable by uid 1000).

## GPU-host: native worker

| What | Path on GPU-host |
| --- | --- |
| Worker script | `~/.local/opt/radio-worker/radio_worker.py` |
| Lyrics aligner | `~/.local/opt/radio-worker/radio_lrc.py` (only used when `align_lyrics` is on this host) |
| Aligner venv | `~/.local/opt/radio-worker/aligner-venv/` (Python 3.11) |
| Aligner models | `~/.local/opt/radio-worker/models/` (faster-whisper small) |
| systemd user unit | `~/.config/systemd/user/radio-worker.service` |
| Environment / secrets | `~/.config/radio-worker.env` (mode 600, **not** in this repo) |
| Output cache | `~/.cache/radio-worker/` |

```sh
install -Dm644 radio_worker.py ~/.local/opt/radio-worker/radio_worker.py
install -Dm644 radio_lrc.py    ~/.local/opt/radio-worker/radio_lrc.py
install -Dm644 systemd/radio-worker.service ~/.config/systemd/user/radio-worker.service
# secrets file (create once, keep mode 600):
install -m600 radio-worker.env.example ~/.config/radio-worker.env   # then replace CHANGE_ME
systemctl --user daemon-reload
systemctl --user enable --now radio-worker
```

### stable-diffusion.cpp art engine (RADIO_ART_ENGINE=sdcpp)

The container image (docker/Dockerfile) ships the latest Vulkan build as /usr/local/bin/sd-cli and uses it by
default; it only needs the GGUF in its model volume, i.e. /docker/radio-worker/sdxl-turbo/sdxl_turbo_q8_0.gguf on
docker-host (made with the convert step below, or copied from GPU-host). A native worker needs this setup (as helvio):

```
mkdir -p ~/.local/opt/sdcpp ~/models/sdxl-turbo
# latest leejet/stable-diffusion.cpp release, ...-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip, unzipped into ~/.local/opt/sdcpp
cd ~/models/sdxl-turbo
curl -LO https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors
curl -L -o sdxl_vae_fp16_fix.safetensors https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl.vae.safetensors
~/.local/opt/sdcpp/sd-cli -M convert -m sd_xl_turbo_1.0_fp16.safetensors --vae sdxl_vae_fp16_fix.safetensors \
  -o sdxl_turbo_q8_0.gguf --type q8_0
```

Worker settings: `RADIO_SD_CLI`, `RADIO_ART_MODEL`, `RADIO_ART_SIZE` (768), `RADIO_ART_STEPS` (4),
`RADIO_ART_GPU_MIB` (4000), `RADIO_ART_CPU_THREADS` (12).

## Layout

- `radio_worker.py`: the worker (v2.1.0, capability protocol v1). Stdlib only.
- `radio_lrc.py`: synced-lyrics aligner and tagger (v1.2.0)
- `radio_ml.py`: torch-backed capabilities (diffusers SDXL-Turbo, bge-small); imported only when configured
- `docker/Dockerfile`, `requirements-ml.txt`: the container worker image
- `deploy/docker/`: Komodo stack + env template for docker-host
- `systemd/radio-worker.service`: the GPU-host user unit
- `radio-worker.env.example`: env file template with the token redacted
- `requirements-aligner.txt`: Python deps of the GPU-host aligner venv
- `tests/`: protocol tests and lyrics-aligner unit tests (stdlib, models faked)
