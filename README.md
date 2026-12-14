# radio-worker

GPU worker for [radio.helv.io](https://radio.helv.io). It exposes one GPU node to the radio orchestrator over HTTP and runs the heavy lifting for each song:

- **Compose** (`POST /compose`): asks the LLM for the song specs (title, style, lyrics). On Supremacy the LLM is Qwen3.6-35B-A3B served by **llama.cpp in the dockerized `radio-llm` Komodo stack**, reached at `http://127.0.0.1:8090`.
- **Render** (`POST /generate`): renders the audio with **ACE Music** (`acemusic`, port 23765).
- **LLM ↔ ACE GPU swap:** in `shared` GPU mode the worker owns the single GPU and hands it back and forth. It starts/stops the `radio-llm` container with `docker start` / `docker stop` (the stack uses restart policy `no`) so the LLM and ACE never fight for VRAM, and gives the card back to the LLM when idle. If something else (a game, Plex, Sunshine) holds more VRAM than `RADIO_FOREIGN_GPU_MIB`, the node reports itself busy (HTTP 409).
- **Album art** (`POST /art`): SDXL-Turbo through stable-diffusion.cpp (`sd-cli`), on the GPU when there is room, otherwise on the CPU.
- **Synced lyrics:** after a render, `radio_lrc.py` aligns the lyrics to the audio on the CPU (faster-whisper word timestamps, aeneas fallback) and produces an LRC plus metadata tags.

Other endpoints: `GET /health`, `GET /jobs`, `GET /jobs/<id>`, `GET|DELETE /files/<job>.{flac,png,lrc}`, `POST /release`. Everything except `/health` requires `Authorization: Bearer <RADIO_WORKER_TOKEN>` when a token is set.

The worker itself is Python stdlib only. The lyrics aligner runs in its own venv (see `requirements-aligner.txt`).

## Where it runs

**Supremacy** (RTX 5070 Ti), as the systemd **user** unit `radio-worker.service` for user `helvio`. Captured version: **1.6.0**.

| What | Path on Supremacy |
| --- | --- |
| Worker script | `~/.local/opt/radio-worker/radio_worker.py` |
| Lyrics aligner | `~/.local/opt/radio-worker/radio_lrc.py` |
| Aligner venv | `~/.local/opt/radio-worker/aligner-venv/` (Python 3.11) |
| Aligner models | `~/.local/opt/radio-worker/models/` (faster-whisper small.en) |
| systemd user unit | `~/.config/systemd/user/radio-worker.service` |
| Environment / secrets | `~/.config/radio-worker.env` (mode 600, **not** in this repo) |
| Output cache | `~/.cache/radio-worker/` |

## Configuration

Set in the unit and in `~/.config/radio-worker.env`:

| Variable | Supremacy value | Meaning |
| --- | --- | --- |
| `RADIO_LLM_CONTAINER` | `radio-llm` | Docker container the worker starts/stops for the LLM. When unset, the worker falls back to the systemd user unit named by `RADIO_LLM_UNIT`. |
| `RADIO_LLM_URL` | `http://127.0.0.1:8090` | Base URL of the llama.cpp server. |
| `RADIO_LLM_MODEL` | `qwen3.6-35b-a3b-uncensored` | Model name reported/used for compose. |
| `RADIO_NODE` | `supremacy` | Node name reported to the orchestrator. |
| `RADIO_GPU_MODE` | `shared` | `shared` = LLM and ACE take turns on one GPU; `dedicated` = ACE only. |
| `RADIO_ACE_PRECISION` | `int8` | ACE Music precision. |
| `RADIO_WORKER_TOKEN` | *(secret, placeholder `CHANGE_ME`)* | Bearer token clients must send. Lives only in `~/.config/radio-worker.env`. |
| `RADIO_FOREIGN_GPU_MIB` | `1800` | VRAM used by other processes above which the GPU counts as busy. |
| `RADIO_LM_SHARE_MAX` | `0.42` | Caps ACE's LM GPU memory share. |

Other optional variables (defaults in `radio_worker.py`): `RADIO_WORKER_PORT` (8765), `RADIO_WORKER_OUT`, `RADIO_IDLE_UNLOAD`, `RADIO_LLM_BACKEND_PORT` (8090), `RADIO_LLM_UNIT`, `RADIO_SD_CLI`, `RADIO_ART_*`, `RADIO_LRC_PYTHON`, `RADIO_LRC_TIMEOUT`.

## Install / update on Supremacy

```sh
install -Dm644 radio_worker.py ~/.local/opt/radio-worker/radio_worker.py
install -Dm644 radio_lrc.py    ~/.local/opt/radio-worker/radio_lrc.py
install -Dm644 systemd/radio-worker.service ~/.config/systemd/user/radio-worker.service
# secrets file (create once, keep mode 600):
install -m600 radio-worker.env.example ~/.config/radio-worker.env   # then replace CHANGE_ME
systemctl --user daemon-reload
systemctl --user enable --now radio-worker
```

`radio-worker.env.example` mirrors the keys in the live env file; `RADIO_WORKER_TOKEN` is a placeholder.

## Layout

- `radio_worker.py`: the worker (v1.6.0)
- `radio_lrc.py`: synced-lyrics aligner and tagger (v1.0.1), called by the worker
- `systemd/radio-worker.service`: the systemd user unit
- `radio-worker.env.example`: env file template with the token redacted
- `requirements-aligner.txt`: Python deps of the aligner venv
