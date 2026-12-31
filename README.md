# radio-worker

Capability worker for [radio.helv.io](https://radio.helv.io). Every generation stage of a song is a **capability**; a
worker provides any subset of them, set by `RADIO_WORKER_CAPABILITIES`. The orchestrator discovers what each
configured worker provides and routes each job to a healthy worker that advertises the capability. Moving a stage to
another host is an env change on the workers; no code changes.

| Capability | Endpoint | Engine |
| --- | --- | --- |
| `compose` | `POST /compose` | Maestro's LLM: OpenAI-compatible llama.cpp (`RADIO_LLM_URL`, `RADIO_LLM_MODEL`) |
| `render_audio` | `POST /generate` | [ACE Music](https://acemusic.ai) v1 Flash (`acemusic`, port 23765) |
| `render_art` | `POST /art` | Cover art: stable-diffusion.cpp `sd-cli` (`RADIO_ART_ENGINE=sdcpp`) or diffusers fp16 with CPU offload (`diffusers`) |
| `align_lyrics` | `POST /align` | faster-whisper word timestamps + Needleman-Wunsch alignment to the known lyrics (`radio_lrc.py`) |
| `embed` | `POST /embed` | Sentence embeddings, L2-normalised (`RADIO_EMBED_MODEL`) |
| `train_lora` | `POST /lora/upload/init` | House LoRA from a listener's uploaded tracks. Advertised only when `$RADIO_LORA_DIR/train_house_lora.sh` exists. |

A worker loads only the models of the capabilities it provides.

**Powered by [ACE Music](https://acemusic.ai).** **Powered by Stability AI.**

## Support the Project

There are never enough GPUs. If this worker saved you a cloud bill, [buy a coffee](https://buymeacoffee.com/helvio) and help fund the next card.

## Hardware

| | Minimum | Recommended |
| --- | --- | --- |
| GPU worker (`compose`, `render_audio`, optional art) | 8 GB NVIDIA GPU | 16 GB NVIDIA GPU |
| Split art / embed container | 8 GB NVIDIA GPU | 8 GB+ NVIDIA GPU |
| Lyric aligner | CPU (`RADIO_LRC_DEVICE=cpu`, default) | CPU, or CUDA if the GPU is otherwise idle |

ACE Music v1 Flash runs from 8 GB of GPU memory. On a single 16 GB card, run the LLM and ACE in **shared** GPU mode
(`RADIO_GPU_MODE=shared`) so they take turns. The lyric aligner does not need a GPU: keep `RADIO_LRC_DEVICE=cpu`
unless the card has spare VRAM.

## Deployment profiles

Two layouts cover a first launch. Both pull `ghcr.io/helv-io/radio-worker:latest`.

### Single all-in-one GPU worker

One host with a 16 GB GPU (8 GB works with `RADIO_ACE_PRECISION=int4` and the lighter LLM) runs every capability.

1. Install [ACE Music](https://acemusic.ai) so `acemusic` is on `PATH`.
2. Start the LLM with [`deploy/docker/compose.llm.yaml`](deploy/docker/compose.llm.yaml).
3. Run the worker natively (`systemd/radio-worker.service`) or from the published image, with
   `RADIO_WORKER_CAPABILITIES=compose,render_audio,render_art,align_lyrics,embed`,
   `RADIO_GPU_MODE=shared`, `RADIO_LLM_URL`, `RADIO_LLM_MODEL`, and `RADIO_ACE_PRECISION`.

The published container image includes art, alignment and embeddings. ACE Music and llama.cpp stay on the host
(or in `compose.llm.yaml`); the worker starts and stops the LLM container named by `RADIO_LLM_CONTAINER`.

### Split GPU worker + CPU-only aligner

Keep ACE and the LLM on the GPU host. Put art, embeddings and lyric alignment on a second worker.

| Host | How it runs | Capabilities |
| --- | --- | --- |
| GPU host | systemd **user** unit `radio-worker.service`, native | `compose,render_audio` |
| Container host | `ghcr.io/helv-io/radio-worker:latest`, [`deploy/docker/compose.yaml`](deploy/docker/compose.yaml) | `align_lyrics,render_art,embed` |

On the container worker, leave `RADIO_LRC_DEVICE=cpu` so alignment never takes the art GPU. A CPU-only box can run
the same image with `RADIO_WORKER_CAPABILITIES=align_lyrics` and without the NVIDIA runtime.

Without `RADIO_WORKER_CAPABILITIES` a worker keeps its v1.6 behaviour (`render_audio,render_art,align_lyrics`, plus
`compose` in shared GPU mode), so an old env file still works.

## Run the published image

```sh
docker pull ghcr.io/helv-io/radio-worker:latest
cp deploy/docker/.env.example deploy/docker/.env   # then replace CHANGE_ME
# models cache on the host, writable by uid 1000:
sudo mkdir -p /docker/radio-worker && sudo chown 1000:1000 /docker/radio-worker
docker compose --env-file deploy/docker/.env -f deploy/docker/compose.yaml up -d
```

`deploy/docker/compose.yaml` always uses `ghcr.io/helv-io/radio-worker:latest`. The Release workflow publishes that
tag from `docker/Dockerfile` on a `v*` tag. The image joins the `web` network so the orchestrator reaches it at
`http://radio-worker:8765`. Models are cached in `/docker/radio-worker`.

Prefetch weights before setting `HF_HUB_OFFLINE=1`, or set `HF_HUB_OFFLINE=0` for the first start.

### LLM server (`compose.llm.yaml`)

```sh
cp deploy/docker/.env.llm.example deploy/docker/.env.llm
# put the GGUF at the path in RADIO_LLM_GGUF (host dir RADIO_LLM_MODELS, mounted at /models)
docker compose --env-file deploy/docker/.env.llm -f deploy/docker/compose.llm.yaml up -d
```

`RADIO_LLM_GGUF` is the model file; `RADIO_LLM_ALIAS` is the name the OpenAI API serves. Set the worker's
`RADIO_LLM_MODEL` to that alias and `RADIO_LLM_URL=http://127.0.0.1:8090`.

| Role | Model | Alias | Notes |
| --- | --- | --- | --- |
| Default | Qwen3.5-9B Q4_K_M | `qwen3.5-9b` | Fits a 16 GB GPU when the LLM and ACE take turns |
| Lighter | Qwen3.5-4B Q4_K_M | `qwen3.5-4b` | 8 GB cards, or when VRAM is tight |
| Heavier | Qwen4-35B-A3B Q4_K_M | `qwen4-35b-a3b` | Needs more VRAM or CPU offload |

## Model options

Every model and runtime choice is an environment variable. Defaults match the published image and the compose files.

| Variable | Default | Alternatives | License |
| --- | --- | --- | --- |
| `RADIO_LRC_MODEL` | `small` | `medium`, `large-v3`, `large-v3-turbo` | MIT (OpenAI Whisper) |
| `RADIO_LRC_DEVICE` | `cpu` | `cuda` (falls back to CPU) | |
| `RADIO_LRC_COMPUTE` | `int8` on CPU, `float16` on CUDA | `int8_float16`, `float32` | |
| `RADIO_LRC_THREADS` | `12` native, `8` in compose | any positive integer | |
| `RADIO_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | `BAAI/bge-m3` (multilingual) | MIT |
| `RADIO_EMBED_DEVICE` | `auto` | `cpu`, `cuda` | |
| `RADIO_ART_ENGINE` | `sdcpp` | `diffusers` | |
| `RADIO_ART_MODEL` | SDXL-Turbo q8_0 GGUF | any sd-cli `-m` checkpoint | SDXL-Turbo: Stability AI Community License |
| `RADIO_ART_SIZE` | `768` (`sdcpp`) / `512` (`diffusers`) | 256–1024, multiple of 64 | |
| `RADIO_ART_STEPS` | `4` (`sdcpp`) / `1` (`diffusers`) | 1–12 | |
| `RADIO_ART_HF_MODEL` | `stabilityai/sdxl-turbo` | another diffusers text-to-image id | Stability AI Community License |
| `RADIO_ART_HF_VAE` | `madebyollin/sdxl-vae-fp16-fix` | empty = the model's own VAE | MIT |
| `RADIO_ART_OFFLOAD` | `model` | `sequential`, `none` | |
| `RADIO_ART_DIFFUSION_MODEL`, `RADIO_ART_VAE`, `RADIO_ART_LLM` | empty (single-file SDXL-Turbo) | Z-Image-Turbo or FLUX.2-klein-4B split files | Apache-2.0 |
| `RADIO_ACE_PRECISION` | `int8` | `int4`, `bf16`, `fp8`, `mxfp8` | ACE Music v1 Flash Community License |
| `RADIO_LLM_URL` | `http://127.0.0.1:8080` | any OpenAI-compatible base URL | |
| `RADIO_LLM_MODEL` | `qwen3.5-9b` in the deploy examples | `qwen3.5-4b`, `qwen4-35b-a3b` | Apache-2.0 (Qwen) |

ACE Music v1 Flash precision: `int8` is the default for 10–20 GB GPUs; `int4` for 8 GB; `bf16` for 24 GB and up;
`fp8` / `mxfp8` on GPUs that support those formats.

## Protocol (v1)

```
GET  /capabilities   {protocol, node, host, version, capabilities[], ready{cap: bool}, engines{cap: name}, gpu{name, used, total}}
GET  /health         node state + the same capabilities/host/protocol; GPU memory; LLM/ACE state on a GPU-swap node;
                     also active_lora (id or null) and phase idle|composing|rendering|training
POST /compose        (compose)       OpenAI-style chat request -> chat completion
POST /generate       (render_audio)  {caption, lyrics, seed, async, meta, align?, art?, lora?} -> async: 202 {job}
                     lora: {id, user, lm_scale?, dit_scale?, use_dit?} or omitted/null for the base model
GET  /jobs, /jobs/<id>               async render jobs (finished ones kept 6 h on disk, adopted after a redeploy)
POST /art            (render_art)    {prompt, seed} -> {file, seconds, backend, seed, prompt, size, engine}
POST /align          (align_lyrics)  {lyrics, audio_b64, format?, title?, artist?, language?} -> {text (LRC), aligner, coverage, seconds, node}
POST /embed          (embed)         {texts[1..256]} -> {model, dim, vectors}
GET|DELETE /files/<name>.{flac,png,lrc}
POST /release        unload ACE now (render_audio nodes)
POST /lora/upload/init                         {user, name, target, style_hint, trigger?, lm_scale, dit_scale, filename, expected_size} -> {upload_id}
PUT  /lora/upload/<upload_id>/chunk/<index>    raw archive bytes (streamed to disk; keep chunks under 100 MB)
POST /lora/upload/<upload_id>/commit           -> {job_id, lora_id}
GET  /lora/jobs/<job_id>                       {status: queued|running|done|error, message?, lora_id, has_lm, has_dit}
DELETE /lora/<user>/<lora_id>                  remove that LoRA's files
```

`/health` and `/capabilities` are open (no secrets in them); everything else requires
`Authorization: Bearer <RADIO_WORKER_TOKEN>` when a token is set. A capability the worker does not provide answers
**404** `{"error": "capability ... is not provided by this worker"}`; a GPU held by someone else answers **409**.

`/generate` still bundles a cover (`art`) and the LRC (unless `align: false`) when the worker provides those
capabilities, for orchestrators older than the capability scheduler. The capability orchestrator sends `align: false`
and no `art`, and dispatches `/art` (in parallel with the render) and `/align` (after it) to whichever workers
advertise them.

### LoRA training and per-LoRA renders

A signed-in listener uploads a zip/tar/tgz of songs; the GPU worker trains a house LoRA and later loads it for that
listener's stations. The web app never sees worker paths: it names a LoRA by `(user, lora_id)`. Weights stay on the
worker at `$RADIO_LORA_DIR/output/<user>/<lora_id>/` as `<lora_id>-lm.safetensors` and/or
`<lora_id>-dit-acemusic.safetensors`.

Cloudflare caps a single request body at 100 MB, and a CD rip is often larger, so the archive is uploaded in chunks.
The worker streams each chunk to disk (the JSON `MAX_BODY` limit does not apply to chunk PUTs), then on commit
enqueues one training job. Jobs run one at a time, on the same `gpu_lock` as compose and render: ACE and the LLM
are stopped, `/health` reports `busy` and `phase: training`, and the app's scheduler waits.

`/generate` takes an optional `lora` object. The worker resolves the files from `(user, id)`. If ACE is already
running with that same LoRA tuple, the service is reused. A change unloads ACE without bouncing the LLM and
starts `acemusic service` with `--lora` / `--lora-scale` and, when `use_dit` is true, `--dit-lora` /
`--dit-lora-scale`. The LLM stays stopped across that ACE restart. Loading a LoRA is an ACE restart (about two
minutes cold); unchanged LoRAs cost nothing.

Training needs the host pipeline in `RADIO_LORA_DIR` (`train_house_lora.sh`, and `fix_dit_lora.py` if the trainer
uses it). The worker extracts the archive safely (no zip-slip, absolute paths, symlinks, or nested archives), keeps
`.wav` / `.mp3` / `.flac` / `.ogg` tracks (5–60 files, at most 1 GB uncompressed, each 20 s–10 min), and writes a
same-stem `.json` caption from `style_hint` plus tags (title, genre, date, BPM). After success or failure it deletes
the staging tree and `$RADIO_LORA_DIR/runs/<id>-*`, and keeps the `.safetensors` files plus a short `train.log`.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `RADIO_WORKER_CAPABILITIES` | *(v1.6 set, above)* | Comma list of `compose,render_audio,render_art,align_lyrics,embed`. `train_lora` is advertised automatically when the trainer script is present. Unknown names are ignored. |
| `RADIO_WORKER_TOKEN` | | Bearer token (letters, numbers, dashes). Secret: env file / stack environment only. |
| `RADIO_NODE` | `node` | Name reported to the orchestrator, which the station UI shows. Set it on the host (env file or stack env). |
| `RADIO_WORKER_PORT` | `8765` | |
| `RADIO_WARM` | `0` | `1` loads this worker's torch/whisper models at start. |
| `RADIO_GPU_MODE` | `dedicated` | `shared` = LLM and ACE take turns on one GPU. |
| `RADIO_LLM_CONTAINER`, `RADIO_LLM_URL`, `RADIO_LLM_MODEL`, `RADIO_LLM_UNIT`, `RADIO_LLM_BACKEND_PORT` | | compose: the LLM container/unit the worker starts/stops and talks to. |
| `RADIO_ACE_PRECISION`, `RADIO_LM_SHARE_MAX`, `RADIO_FOREIGN_GPU_MIB`, `RADIO_IDLE_UNLOAD` | | render_audio: ACE settings, foreign-VRAM busy limit, idle unload. |
| `RADIO_LORA_DIR` | `~/radio-lora` | train_lora: dataset staging, `train_house_lora.sh`, and trained weights. Host-specific; keep it in the env file. |
| `RADIO_LORA_MIN_DURATION` | `20` | train_lora: reject tracks shorter than this many seconds during dataset validation (before training). Matches `train_house_lora.sh`. |
| `RADIO_LORA_MAX_DURATION` | `600` | train_lora: reject tracks longer than this many seconds. |
| `RADIO_LORA_MIN_TRACKS`, `RADIO_LORA_MAX_TRACKS` | `5`, `60` | train_lora: accepted track count after extraction. |
| `RADIO_ART_ENGINE` | `sdcpp` | render_art engine: `sdcpp` (`RADIO_SD_CLI`, `RADIO_ART_MODEL`, `RADIO_ART_GPU_MIB`, `RADIO_ART_CPU_THREADS`) or `diffusers`. |
| `RADIO_ART_SIZE`, `RADIO_ART_STEPS` | sdcpp 768/4, diffusers 512/1 | |
| `RADIO_ART_OFFLOAD` | `model` | diffusers: `model` (~5.5 GB peak), `sequential` (~2-3 GB, slower), `none` (~7.5 GB). A CUDA OOM retries once sequentially. |
| `RADIO_ART_HF_MODEL`, `RADIO_ART_HF_VAE`, `RADIO_ART_IDLE_UNLOAD` | `stabilityai/sdxl-turbo`, `madebyollin/sdxl-vae-fp16-fix`, `0` | diffusers model, fp16-safe VAE, idle unload seconds (0 = keep). |
| `RADIO_ART_DIFFUSION_MODEL`, `RADIO_ART_VAE`, `RADIO_ART_LLM` | empty | When the diffusion model is set, sd-cli loads a split checkpoint (`--diffusion-model`, optional `--vae` and `--llm`) instead of `-m`. |
| `RADIO_LRC_INPROCESS` | `0` | `1` = run the aligner inside the worker (container); `0` = spawn `RADIO_LRC_PYTHON` (the aligner venv, native GPU-host layout). |
| `RADIO_LRC_DEVICE`, `RADIO_LRC_COMPUTE`, `RADIO_LRC_THREADS`, `RADIO_LRC_MODEL`, `RADIO_LRC_MODEL_DIR`, `RADIO_LRC_TIMEOUT` | `cpu`, int8, 12, `small` | align_lyrics. Default Whisper model is multilingual `small`. `/align` and `radio_lrc.py align --language` take an optional ISO-639-1 code (`en`, `pt`, `es`, `it`, `zh`, …), a name, or a regional tag (`pt-BR`, `zh-CN`); omitted/`null`/`""` lets Whisper auto-detect. `cuda` needs CTranslate2's CUDA 12 cuBLAS/cuDNN 9 libs and falls back to the CPU when they are missing. Hosts with `HF_HUB_OFFLINE=1` must already have the chosen weights in `RADIO_LRC_MODEL_DIR`. |
| `RADIO_EMBED_MODEL`, `RADIO_EMBED_DEVICE` | `BAAI/bge-small-en-v1.5`, `auto` | embed. |

## Native GPU worker

| What | Path |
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

`RADIO_LLM_MODEL` lives in that env file (default `qwen3.5-9b`) so it can change without editing the unit.

### stable-diffusion.cpp art engine (RADIO_ART_ENGINE=sdcpp)

The container image (`docker/Dockerfile`) ships the latest Vulkan build as `/usr/local/bin/sd-cli` and uses it by
default; it only needs the GGUF in its model volume, i.e. `/docker/radio-worker/sdxl-turbo/sdxl_turbo_q8_0.gguf`
(made with the convert step below). A native worker needs this setup:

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

For Z-Image-Turbo or FLUX.2-klein-4B, set `RADIO_ART_DIFFUSION_MODEL`, `RADIO_ART_VAE` and `RADIO_ART_LLM` to the
split files from the stable-diffusion.cpp model docs, and raise `RADIO_ART_STEPS` to the value that model expects
(8 for Z-Image-Turbo, 4 for FLUX.2-klein-4B).

## Attributions

- **[ACE Music](https://acemusic.ai)** — song generation uses ACE Music v1 Flash. ACE Music v1 Flash is licensed
  under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights Reserved.
- **Powered by Stability AI.** Default cover art uses SDXL-Turbo. This Stability AI Model is licensed under the
  Stability AI Community License, Copyright © Stability AI Ltd. All Rights Reserved.

## License

`helv-io/radio-worker` is licensed under the **GNU Affero General Public License v3.0** ([AGPL-3.0](LICENSE)): free for personal use, self-hosting, and open-source hacking.

**Commercial Licensing.** Companies looking to embed this in a proprietary product, offer a closed-source hosted service, or discuss commercial licensing or acquisition can reach out via GitHub or [https://helv.io](https://helv.io).

Third-party model weights keep their own licenses, listed in the model options table and the attributions above.

## Layout

- `radio_worker.py`: the worker (v2.4.0, capability protocol v1). Stdlib only.
- `radio_lora.py`: LoRA paths, chunked uploads, safe extract, captions (stdlib; mutagen optional).
- `radio_lrc.py`: synced-lyrics aligner and tagger (v1.2.0)
- `radio_ml.py`: torch-backed capabilities (diffusers SDXL-Turbo, bge-small); imported only when configured
- `docker/Dockerfile`, `requirements-ml.txt`: the container worker image
- `deploy/docker/`: compose stack, LLM example, and env templates
- `systemd/radio-worker.service`: the GPU-host user unit
- `radio-worker.env.example`: env file template with the token redacted
- `requirements-aligner.txt`: Python deps of the native aligner venv
- `LICENSE`: GNU Affero General Public License v3.0
- `tests/`: protocol tests and lyrics-aligner unit tests (stdlib, models faked)

## GroovaMusic backend

`render_audio` supports [GroovaMusic](https://github.com/inclusionAI/GroovaMusic) alongside ACE Music V1 Flash.

- Set `RADIO_MUSIC_ENGINE=groova` to default to GroovaMusic.
- Stations with a custom ACE LoRA always render on ACE automatically (GroovaMusic does not support ACE LoRAs).
- Per-station or per-user overrides can be configured with `RADIO_MUSIC_ENGINE_OVERRIDES=station_id=ace,user:station_id=groova`, or per-request via `{"engine": "ace" | "groova"}`.
- If GroovaMusic fails or hits OOM, `RADIO_GROOVA_FALLBACK_ACE=1` (default) unloads Groova and retries the track on ACE automatically.
- GroovaMusic runs as a resident Docker container (`ghcr.io/helv-io/radio-worker-groova:latest`, built from `docker/Dockerfile.groova` on every release) bound to `127.0.0.1:23766` with the model weights mounted read-only from `RADIO_GROOVA_MODEL_DIR`. On shared-GPU hosts, `radio-worker` hands the GPU between the LLM container, GroovaMusic, and ACE automatically and stops the Groova container when idle or before starting the LLM.
