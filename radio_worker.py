#!/usr/bin/env python3
"""radio-worker: a capability worker for the radio.helv.io orchestrator.

A worker provides some of a fixed set of capabilities, chosen by RADIO_WORKER_CAPABILITIES:
  compose       Maestro's LLM (llama.cpp container the worker starts/stops)       POST /compose
  render_audio  ACE Music                                                      POST /generate
  render_art    SDXL-Turbo cover art (stable-diffusion.cpp or diffusers)       POST /art
  align_lyrics  faster-whisper small + Needleman-Wunsch LRC alignment         POST /align
  embed         bge-small text embeddings for taste similarity                 POST /embed
  train_lora    house LoRA from a listener's uploaded tracks                   POST /lora/upload/init
               (advertised only when $RADIO_LORA_DIR/train_house_lora.sh exists)
GET /capabilities (and /health) advertise the set, the host and the GPU. A worker loads only the models for
the capabilities it provides, so any stage can move to any host by changing env only.

A node in "shared" GPU mode (GPU-host) hands its single GPU back and forth between the LLM and ACE, so the
two never fight for VRAM.

The core is stdlib only. render_art with RADIO_ART_ENGINE=diffusers and embed need radio_ml.py and its
torch stack (see requirements-ml.txt and docker/Dockerfile). Configure with environment variables (see README).
"""
from __future__ import annotations

import base64
import glob
import json
import os
import pathlib
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

import radio_lora
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = pathlib.Path.home()
NODE = os.environ.get("RADIO_NODE", "").strip() or "node"   # display name; set RADIO_NODE on the host
SHARED = os.environ.get("RADIO_GPU_MODE", "dedicated") == "shared"
TOKEN = os.environ.get("RADIO_WORKER_TOKEN", "")
PORT = int(os.environ.get("RADIO_WORKER_PORT", "8765"))
IDLE_UNLOAD = int(os.environ.get("RADIO_IDLE_UNLOAD", "150" if SHARED else "900"))
LLM_URL = os.environ.get("RADIO_LLM_URL", "http://127.0.0.1:8080").rstrip("/")
LLM_MODEL = os.environ.get("RADIO_LLM_MODEL", "")
PRECISION = os.environ.get("RADIO_ACE_PRECISION", "int8")
OUT = pathlib.Path(os.environ.get("RADIO_WORKER_OUT", str(HOME / ".cache/radio-worker")))
ACE = shutil.which("acemusic") or str(HOME / ".local/bin/acemusic")
UNIT = os.environ.get("RADIO_LLM_UNIT", "inkling-llama-server.service")
# v1.6.0: when set, the LLM is a Docker container (Komodo stack radio-llm, restart "no") that this worker
# starts/stops instead of a systemd --user unit.
CONTAINER = os.environ.get("RADIO_LLM_CONTAINER", "").strip()
LLM_PORT = int(os.environ.get("RADIO_LLM_BACKEND_PORT", "8090"))
ACE_PORT = 23765
# Music backend: "groova" (GroovaMusic resident container) or "ace" (ACE Music V1 Flash).
# Stations with a custom ACE LoRA always render on ACE regardless of RADIO_MUSIC_ENGINE.
MUSIC_ENGINE = (os.environ.get("RADIO_MUSIC_ENGINE", "ace").strip().lower() or "ace")
if MUSIC_ENGINE not in ("ace", "groova"):
    MUSIC_ENGINE = "ace"
MUSIC_ENGINE_OVERRIDES_RAW = os.environ.get("RADIO_MUSIC_ENGINE_OVERRIDES", "").strip()
GROOVA_IMAGE = os.environ.get("RADIO_GROOVA_IMAGE", "ghcr.io/helv-io/radio-worker-groova:latest").strip()
GROOVA_CONTAINER = os.environ.get("RADIO_GROOVA_CONTAINER", "radio-groova").strip() or "radio-groova"
GROOVA_PORT = int(os.environ.get("RADIO_GROOVA_PORT", "23766"))
GROOVA_MODEL_DIR = os.environ.get("RADIO_GROOVA_MODEL_DIR", str(HOME / "groovamusic/checkpoint")).strip()
GROOVA_PATCHES_PER_SEC = 6.25  # 25 Hz MSVAE latents / patch_size 4
GROOVA_MIN_SECONDS = int(os.environ.get("RADIO_GROOVA_MIN_SECONDS", "90"))
GROOVA_MAX_SECONDS = int(os.environ.get("RADIO_GROOVA_MAX_SECONDS", "240"))
GROOVA_DEFAULT_SECONDS = int(os.environ.get("RADIO_GROOVA_DEFAULT_SECONDS", "210"))
GROOVA_COT = os.environ.get("RADIO_GROOVA_COT", "0").strip().lower() not in ("", "0", "no", "false", "off")
GROOVA_FALLBACK_ACE = os.environ.get("RADIO_GROOVA_FALLBACK_ACE", "1").strip().lower() not in ("", "0", "no", "false", "off")
# Someone else (a game, a Plex transcode, Sunshine streaming a game...) using more than this much VRAM
# means the GPU is not free: the node reports itself busy and gives the card back.
FOREIGN_LIMIT = int(os.environ.get("RADIO_FOREIGN_GPU_MIB", "1000"))
OURS = ("acemusic", "llama-server", "VLLM", "EngineCore", "sd-cli")
VERSION = "2.5.0"
PROTOCOL = 1                  # capability-worker protocol version reported by /capabilities
HOST = socket.gethostname()
KNOWN_CAPS = ("compose", "render_audio", "render_art", "align_lyrics", "embed", "train_lora")


def parse_caps(raw: str | None, shared: bool) -> set[str]:
    """RADIO_WORKER_CAPABILITIES -> capability set. Unset keeps the v1.6 behaviour of this node
    (render + art + lyrics, plus compose on a shared-GPU node), so an old env file still works."""
    if raw is None or not raw.strip():
        return {"render_audio", "render_art", "align_lyrics"} | ({"compose"} if shared else set())
    caps = set()
    for c in raw.replace(";", ",").split(","):
        c = c.strip().lower()
        if not c:
            continue
        if c not in KNOWN_CAPS:
            print(f"radio-worker: ignoring unknown capability {c!r} (known: {', '.join(KNOWN_CAPS)})", flush=True)
            continue
        caps.add(c)
    return caps


CAPS = parse_caps(os.environ.get("RADIO_WORKER_CAPABILITIES"), SHARED)
# Only a node that runs the LLM or ACE juggles its GPU and cares about foreign VRAM users.
GPU_SWAP = bool(CAPS & {"compose", "render_audio"})
MAX_BODY = int(os.environ.get("RADIO_MAX_BODY_MIB", "200")) * 1024 * 1024

# Album art: SDXL-Turbo through stable-diffusion.cpp's sd-cli, one process per image (it loads, renders and
# exits, so it never keeps VRAM). It runs inside gpu_lock like ACE and the LLM, on the GPU when enough is
# free (next to ACE, or after stopping Inkling exactly like ACE does), else on the CPU (~40 s).
SD_CLI = os.environ.get("RADIO_SD_CLI", str(HOME / ".local/opt/sdcpp/sd-cli"))
ART_MODEL = os.environ.get("RADIO_ART_MODEL", str(HOME / "models/sdxl-turbo/sdxl_turbo_q8_0.gguf"))
# Split-component models (Z-Image-Turbo, FLUX.2/3, etc.): when RADIO_ART_DIFFUSION_MODEL is set, sd-cli uses
# --diffusion-model (plus optional --vae and --llm) instead of a single -m checkpoint.
ART_DIFFUSION_MODEL = os.environ.get("RADIO_ART_DIFFUSION_MODEL", "").strip()
ART_VAE = os.environ.get("RADIO_ART_VAE", "").strip()
ART_LLM = os.environ.get("RADIO_ART_LLM", "").strip()
ART_SAMPLER = os.environ.get("RADIO_ART_SAMPLER", "euler_a").strip() or "euler_a"
ART_CFG = os.environ.get("RADIO_ART_CFG", "1").strip() or "1"
ART_ATTN = os.environ.get("RADIO_ART_ATTN", "").strip()
ART_LABEL = os.environ.get("RADIO_ART_LABEL", "").strip()
ART_PREEMPT_ACE = os.environ.get("RADIO_ART_PREEMPT_ACE", "0").strip().lower() not in ("", "0", "no", "false")
ART_SIZE = int(os.environ.get("RADIO_ART_SIZE", "768"))
ART_STEPS = int(os.environ.get("RADIO_ART_STEPS", "4"))
ART_GPU_MIB = int(os.environ.get("RADIO_ART_GPU_MIB", "4000"))      # free VRAM to render on the GPU (peak ~3.1 GB)
ART_CPU_THREADS = int(os.environ.get("RADIO_ART_CPU_THREADS", "12"))
# sdcpp = stable-diffusion.cpp's sd-cli (above); diffusers = SDXL-Turbo fp16 through torch/diffusers (radio_ml.py),
# with CPU offload so it fits an 8 GB Turing card. The diffusers engine never touches ACE or the LLM.
ART_ENGINE = os.environ.get("RADIO_ART_ENGINE", "sdcpp").strip().lower()

# Synced lyrics: after a render (and outside gpu_lock) radio_lrc.py aligns the lyrics against the audio on the
# CPU (faster-whisper word timestamps + lyrics alignment, aeneas fallback) and the result carries an LRC:
# result["lrc"] = {"file": "/files/<job>.lrc", "text": <LRC>, "aligner", "coverage", "seconds"}. Never fails a song.
LRC_DIR = pathlib.Path(__file__).resolve().parent
LRC_PY = pathlib.Path(os.environ.get("RADIO_LRC_PYTHON", str(LRC_DIR / "aligner-venv/bin/python")))
LRC_SCRIPT = LRC_DIR / "radio_lrc.py"
LRC_TIMEOUT = int(os.environ.get("RADIO_LRC_TIMEOUT", "600"))
# In-process alignment (container): import radio_lrc here and keep whisper loaded between songs instead of
# spawning the aligner venv per song.
LRC_INPROCESS = os.environ.get("RADIO_LRC_INPROCESS", "0").strip().lower() not in ("", "0", "no", "false")
align_lock = threading.Lock()

OUT.mkdir(parents=True, exist_ok=True)
gpu_lock = threading.Lock()
sync_waiters = 0           # synchronous callers (/art, /compose) waiting for or holding gpu_lock
JOBS: dict[str, dict] = {}     # async jobs: id -> {status, meta, result, error, created}
jobs_lock = threading.Lock()
state = {
    "phase": "idle",          # idle | loading | generating | composing | unloading | rendering | training
    "last_use": 0.0,
    "jobs_done": 0,
    "last_error": "",
    "last_rtf": None,
    "started": time.time(),
    "active_lora": None,      # normalized LoRA tuple currently loaded in ACE, or None for the base model
    "ace_lora_known": False,  # False after a worker restart until we (re)start ACE ourselves
}
LORA_JOBS: dict[str, dict] = {}
lora_jobs_lock = threading.Lock()
train_q: queue.Queue = queue.Queue()
train_busy = threading.Event()     # a training job is queued or running
_train_thread_started = False


class Busy(Exception):
    """The GPU is held by someone else (Inkling serving a client). Try another node."""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(argv, timeout=60, **kw):
    return subprocess.run(argv, text=True, capture_output=True, timeout=timeout,
                          stdin=subprocess.DEVNULL, cwd=str(HOME), **kw)


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def gpu_mem():
    try:
        r = run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                 "--format=csv,noheader,nounits"], timeout=15)
        name, used, total = [p.strip() for p in r.stdout.splitlines()[0].split(",")]
        return {"name": name, "used": int(used), "total": int(total)}
    except Exception:
        return None


def groova_container_pids() -> set[str]:
    """Host PIDs belonging to our resident Groova container, so foreign_gpu_mib ignores them."""
    if not GROOVA_CONTAINER or not groova_loaded():
        return set()
    try:
        r = run(["docker", "top", GROOVA_CONTAINER, "-eo", "pid"], timeout=5)
        if r.returncode != 0:
            return set()
        return {ln.strip() for ln in r.stdout.splitlines()[1:] if ln.strip().isdigit()}
    except Exception:
        return set()


def foreign_gpu_mib() -> int:
    """VRAM held by processes that are neither ACE, Groova, nor the LLM."""
    try:
        r = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                 "--format=csv,noheader,nounits"], timeout=15)
        own_pids = groova_container_pids()
        total = 0
        for line in r.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            pid, name, mib = parts[0], ",".join(parts[1:-1]), parts[-1]
            if pid in own_pids or any(o in name for o in OURS) or not mib.isdigit():
                continue
            total += int(mib)
        return total
    except Exception:
        return 0


def contended() -> bool:
    if not GPU_SWAP:   # an art/lyrics/embed worker shares its card politely and never evicts anyone
        return False
    return foreign_gpu_mib() > FOREIGN_LIMIT


# ---------- shared GPU (GPU-host): Inkling <-> ACE hand-off ----------

def unit_state() -> str:
    """systemd-style state of the LLM: active | activating | inactive | failed | missing."""
    if CONTAINER:
        r = run(["docker", "inspect", "-f", "{{.State.Status}}", CONTAINER], timeout=15)
        st = (r.stdout or "").strip()
        if r.returncode != 0 or not st:
            return "missing"
        return {"running": "active", "restarting": "activating", "dead": "failed"}.get(st, "inactive")
    r = run(["systemctl", "--user", "is-active", UNIT], timeout=15)
    return (r.stdout or r.stderr).strip() or "unknown"


def llm_clients() -> bool:
    r = run(["ss", "-Htn", "state", "established", f"( sport = :{LLM_PORT} )"], timeout=10)
    return bool(r.stdout.strip())


def wait_vram_below(mib: int, timeout: float):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        g = gpu_mem()
        if g is None or g["used"] < mib:
            return
        time.sleep(1)


def stop_inkling():
    st = unit_state()
    if st in ("inactive", "failed", "missing"):
        return
    # Inkling may be mid-request for someone else; give it a short grace period.
    for _ in range(10):
        if not llm_clients():
            break
        time.sleep(1)
    else:
        raise Busy("Inkling is serving a client")
    log("stopping Inkling to free the GPU")
    if CONTAINER:
        run(["docker", "stop", "-t", "30", CONTAINER], timeout=90)
    else:
        run(["systemctl", "--user", "stop", UNIT], timeout=90)
    wait_vram_below(6000, 45)


def start_inkling():
    if unit_state() in ("active", "activating"):
        return
    log("starting Inkling")
    if CONTAINER:
        r = run(["docker", "start", CONTAINER], timeout=90)
        if r.returncode != 0:
            raise RuntimeError("could not start LLM container: " + (r.stderr or r.stdout)[-300:])
    else:
        run(["systemctl", "--user", "start", UNIT], timeout=90)


# ---------- ACE ----------

LM_GLOB = str(HOME / ".local/share/acemusic/runtime/*/venv/lib/python3*/site-packages/acemusic/backend/pytorch/lm.py")
FP16_EXPR = ('dtype=__import__("os").environ.get("ACEMUSIC_LM_DTYPE") or ("float16" if '
             '__import__("torch").cuda.get_device_capability(0)[0] < 8 else "bfloat16"),')


def patch_fp16():
    """Turing (sm_7x) has no bf16; acemusic update/setup wipes this patch, so re-apply every load."""
    for path in glob.glob(LM_GLOB):
        p = pathlib.Path(path)
        src = p.read_text()
        if 'dtype="bfloat16",' in src:
            if not p.with_suffix(".py.orig").exists():
                p.with_suffix(".py.orig").write_text(src)
            p.write_text(src.replace('dtype="bfloat16",', FP16_EXPR, 1))
            log("re-applied fp16 LM patch", path)


LM_SHARE_LINE = '        options["gpu_memory_utilization"] = gpu_memory_utilization\n'
LM_SHARE_MAX = os.environ.get("RADIO_LM_SHARE_MAX", "").strip()


def patch_lm_share():
    """vLLM refuses to start unless share x card is free. With a game or desktop holding ~1.3 GB next to
    the DiT, GPU-host's 0.5 share (7.77 GiB) is just out of reach although the LM needs far less
    (its KV cache is sized explicitly). The share comes from acemusic's Rust planner as a CLI flag, so
    RADIO_LM_SHARE_MAX caps it inside the LM worker. Re-applied every load (acemusic update wipes it)."""
    if not LM_SHARE_MAX:
        return
    cap = float(LM_SHARE_MAX)
    want = f'        options["gpu_memory_utilization"] = min(gpu_memory_utilization, {cap})  # radio-worker cap\n'
    for path in glob.glob(LM_GLOB):
        p = pathlib.Path(path)
        lines = p.read_text().splitlines(keepends=True)
        out, changed = [], False
        for ln in lines:
            if ln == LM_SHARE_LINE or ln.endswith("# radio-worker cap\n"):
                changed |= ln != want
                ln = want
            out.append(ln)
        if changed:
            p.write_text("".join(out))
            log("applied LM share cap", cap, path)


def ace_loaded() -> bool:
    return port_open(ACE_PORT)


def groova_loaded() -> bool:
    return port_open(GROOVA_PORT)


def audio_loaded() -> bool:
    return ace_loaded() or groova_loaded()


def parse_engine_overrides(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in (raw or "").replace(";", ",").split(","):
        item = item.strip()
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip().lower()
        if k and v in ("ace", "groova"):
            out[k] = v
    return out


def choose_music_engine(body: dict) -> tuple[str, str]:
    """Return (engine, reason): 'groova' or 'ace'.
    LoRA stations always use ACE because GroovaMusic cannot load ACE LoRAs."""
    if body.get("lora"):
        return ("ace", "lora")
    req_eng = (body.get("engine") or "").strip().lower()
    if req_eng in ("ace", "groova"):
        return (req_eng, "request")
    overrides = parse_engine_overrides(MUSIC_ENGINE_OVERRIDES_RAW)
    if overrides:
        meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}
        spec = meta.get("spec") if isinstance(meta.get("spec"), dict) else {}
        station_id = str(spec.get("station_id") or meta.get("station_id") or "").strip()
        user = str(meta.get("user") or "").strip()
        if user and station_id and f"{user}:{station_id}" in overrides:
            return (overrides[f"{user}:{station_id}"], "override:user:station")
        if station_id and station_id in overrides:
            return (overrides[station_id], "override:station")
        if user and user in overrides:
            return (overrides[user], "override:user")
    return (MUSIC_ENGINE, "default")


def groova_max_len(duration) -> int:
    """Map requested duration in seconds (or default) to GroovaMusic max_len patches."""
    lo = max(10, GROOVA_MIN_SECONDS)
    hi = max(lo, GROOVA_MAX_SECONDS)
    if duration is not None and int(duration) > 0:
        secs = max(lo, min(hi, int(duration)))
    else:
        secs = max(lo, min(hi, GROOVA_DEFAULT_SECONDS))
    return max(64, min(2500, int(round(secs * GROOVA_PATCHES_PER_SEC))))


def groova_style_prompt(caption: str, lyrics: str) -> str:
    prompt = (caption or "").strip()[:3000]
    if not (lyrics or "").strip() and "instrumental" not in prompt.lower():
        prompt = ("Instrumental, no vocals. " + prompt).strip()
    return prompt


def advertised_caps() -> list[str]:
    caps = set(CAPS)
    if radio_lora.train_ready():
        caps.add("train_lora")
    else:
        caps.discard("train_lora")
    return sorted(caps)


def health_phase() -> str:
    p = state["phase"]
    if p == "training" or train_busy.is_set():
        return "training"
    if p == "composing":
        return "composing"
    if p in ("rendering", "generating", "loading"):
        return "rendering"
    return "idle"


def ensure_ace(lora=None):
    """Load ACE, with the requested LoRA. Reuse the running service when the LoRA tuple is unchanged.
    A LoRA change restarts ACE only: the LLM stays down (unload_ace(restart_llm=False))."""
    spec = radio_lora.parse_lora_request(lora)
    wanted = radio_lora.lora_tuple(spec)
    if groova_loaded():
        unload_groova(restart_llm=False)
    if ace_loaded() and state.get("ace_lora_known") and state.get("active_lora") == wanted:
        return
    if ace_loaded():
        # Different LoRA, unknown leftover service, or a previous crash: drop ACE, keep the LLM down.
        unload_ace(restart_llm=False)
    if contended():
        raise Busy(f"GPU in use by something else ({foreign_gpu_mib()} MiB)")
    state["phase"] = "loading"
    if SHARED:
        stop_inkling()
    patch_fp16()
    patch_lm_share()
    argv = [ACE, "service", "start", "--precision", PRECISION] + radio_lora.ace_lora_argv(spec)
    log("starting ACE service", PRECISION, "lora", (spec or {}).get("id") or "-")
    t = time.time()
    r = run(argv, timeout=1500)
    if not ace_loaded():
        if SHARED:
            start_inkling()
        raise RuntimeError("ACE service did not start: " + (r.stderr or r.stdout)[-800:])
    state["active_lora"] = wanted
    state["ace_lora_known"] = True
    log(f"ACE ready in {time.time() - t:.0f}s")


def unload_ace(restart_llm: bool = True):
    if ace_loaded():
        state["phase"] = "unloading"
        log("stopping ACE service")
        run([ACE, "service", "stop"], timeout=180)
    state["active_lora"] = None
    state["ace_lora_known"] = True
    if SHARED and restart_llm:
        start_inkling()
    state["phase"] = "idle"


def _groova_health() -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{GROOVA_PORT}/health", timeout=3) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def ensure_groova():
    """Start the resident GroovaMusic container bound to 127.0.0.1, reusing it across tracks."""
    h = _groova_health()
    if h and h.get("ready"):
        return
    if ace_loaded():
        unload_ace(restart_llm=False)
    if contended():
        raise Busy(f"GPU in use by something else ({foreign_gpu_mib()} MiB)")
    model_dir = pathlib.Path(GROOVA_MODEL_DIR).expanduser()
    if not model_dir.is_dir():
        raise RuntimeError(f"GroovaMusic checkpoint directory not found: {model_dir}")
    OUT.mkdir(parents=True, exist_ok=True)
    state["phase"] = "loading"
    if SHARED:
        stop_inkling()
    # Clear any leftover container with the same name
    run(["docker", "rm", "-f", GROOVA_CONTAINER], timeout=30)
    argv = [
        "docker", "run", "-d", "--rm",
        "--name", GROOVA_CONTAINER,
        "--device", "nvidia.com/gpu=all",
        "-p", f"127.0.0.1:{GROOVA_PORT}:{GROOVA_PORT}",
        "-v", f"{model_dir}:/models:ro",
        "-v", f"{OUT}:/out",
        "-e", "GROOVA_MODEL_DIR=/models",
        "-e", "GROOVA_OUT_DIR=/out",
        "-e", f"GROOVA_PORT={GROOVA_PORT}",
        "-e", "HF_HUB_OFFLINE=1",
        GROOVA_IMAGE,
    ]
    log("starting GroovaMusic container", GROOVA_IMAGE)
    t = time.time()
    r = run(argv, timeout=120)
    if r.returncode != 0:
        if SHARED:
            start_inkling()
        raise RuntimeError("GroovaMusic container failed to start: " + (r.stderr or r.stdout)[-800:])
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        h = _groova_health()
        if h and h.get("ready"):
            log(f"GroovaMusic ready in {time.time() - t:.0f}s (dtype={h.get('dtype')}, compiled={h.get('compiled')})")
            return
        if h and h.get("error"):
            break
        chk = run(["docker", "inspect", "-f", "{{.State.Status}}", GROOVA_CONTAINER], timeout=10)
        if chk.returncode != 0 or (chk.stdout or "").strip() not in ("running", "created"):
            break
        time.sleep(2)
    logs = run(["docker", "logs", "--tail", "40", GROOVA_CONTAINER], timeout=15)
    unload_groova(restart_llm=True)
    raise RuntimeError("GroovaMusic service did not become ready: " + (logs.stderr or logs.stdout)[-800:])


def unload_groova(restart_llm: bool = True):
    if groova_loaded() or run(["docker", "inspect", GROOVA_CONTAINER], timeout=10).returncode == 0:
        state["phase"] = "unloading"
        log("stopping GroovaMusic container")
        run(["docker", "stop", "-t", "15", GROOVA_CONTAINER], timeout=60)
        run(["docker", "rm", "-f", GROOVA_CONTAINER], timeout=15)
        wait_vram_below(4000, 30)
    if SHARED and restart_llm:
        start_inkling()
    state["phase"] = "idle"


def unload_audio(restart_llm: bool = True):
    """Release whichever audio engine (ACE or GroovaMusic) is loaded, then optionally restart the LLM."""
    if groova_loaded():
        unload_groova(restart_llm=False)
    if ace_loaded():
        unload_ace(restart_llm=False)
    if SHARED and restart_llm:
        start_inkling()
    state["phase"] = "idle"


def others_waiting(job: str | None = None) -> int:
    """Work queued behind the current holder of gpu_lock (every async job that is queued or running other
    than `job`, plus synchronous /art and /compose callers)."""
    with jobs_lock:
        n = sum(1 for k, r in JOBS.items() if k != job and r.get("status") in ("queued", "running"))
        return n + (sync_waiters - (0 if job else 1))


def ml():
    """radio_ml (torch) is imported only by workers that provide a torch-backed capability."""
    import radio_ml
    return radio_ml


def art_engine_label() -> str:
    if ART_LABEL:
        return ART_LABEL
    if ART_ENGINE == "diffusers":
        return "SDXL-Turbo fp16 (diffusers)"
    if ART_DIFFUSION_MODEL:
        return f"{pathlib.Path(ART_DIFFUSION_MODEL).stem} (stable-diffusion.cpp)"
    return "SDXL-Turbo q8_0 (stable-diffusion.cpp)"


def _valid_png(path: pathlib.Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size <= 1000:
            return False
        with path.open("rb") as f:
            head = f.read(8)
            f.seek(max(0, path.stat().st_size - 32))
            tail = f.read(32)
        return head == b"\x89PNG\r\n\x1a\n" and b"IEND" in tail
    except OSError:
        return False


def sdcpp_argv(prompt: str, seed: int, out: pathlib.Path, size: int, steps: int, attempt: str) -> list[str]:
    argv = [SD_CLI]
    if ART_DIFFUSION_MODEL:
        argv += ["--diffusion-model", ART_DIFFUSION_MODEL]
        if ART_VAE:
            argv += ["--vae", ART_VAE]
        if ART_LLM:
            argv += ["--llm", ART_LLM]
    else:
        argv += ["-m", ART_MODEL]
    argv += ["-p", prompt, "--cfg-scale", ART_CFG, "--steps", str(steps),
             "--sampling-method", ART_SAMPLER, "-W", str(size), "-H", str(size),
             "-s", str(int(seed) & 0x7FFFFFFF), "-o", str(out)]
    if attempt == "gpu":
        if ART_ATTN:
            argv += ["--attn-type", ART_ATTN]
        argv += ["--vae-tiling"]
    else:
        argv += ["--backend", "cpu", "-t", str(ART_CPU_THREADS)]
    return argv


def art_ready() -> bool:
    if "render_art" not in CAPS:
        return False
    if ART_ENGINE == "diffusers":
        try:
            return ml().art_available()
        except Exception:
            return False
    if not os.path.exists(SD_CLI):
        return False
    if ART_DIFFUSION_MODEL:
        return (os.path.exists(ART_DIFFUSION_MODEL)
                and (not ART_VAE or os.path.exists(ART_VAE))
                and (not ART_LLM or os.path.exists(ART_LLM)))
    return os.path.exists(ART_MODEL)


def gpu_free_mib() -> int:
    g = gpu_mem()
    return g["total"] - g["used"] if g else 0


def art_dim(size, default: int) -> int:
    """A requested painting size, kept to a multiple of 64 between 256 and 1024; anything unusable means the default."""
    try:
        n = int(size or default)
    except (TypeError, ValueError):
        n = default
    return max(256, min(1024, round(n / 64) * 64))


def render_art(prompt: str, seed: int, out: pathlib.Path, job: str | None = None, size: int | None = None,
               steps: int | None = None) -> dict:
    """Render one cover. Caller holds gpu_lock. Picks GPU or CPU; a GPU failure retries on the CPU.

    ACE stays resident between songs, which leaves too little VRAM for SDXL-Turbo (the cover would fall back to
    the CPU, ~33 s instead of ~2.5 s). When nothing else is queued behind this job, ACE is stopped first;
    the next song reloads it. If more work is queued, ACE stays loaded and the cover takes the CPU path."""
    if not art_ready():
        raise RuntimeError("album art model not installed")
    prompt = " ".join(str(prompt).split())[:1500]
    if not prompt or prompt.startswith("-"):
        raise ValueError("art prompt required")
    asked_size = art_dim(size, ART_SIZE) if size else None     # None: the engine uses its own default
    asked_steps = max(1, min(12, int(steps))) if steps else None
    size, steps = asked_size or ART_SIZE, asked_steps or ART_STEPS
    if ART_ENGINE == "diffusers":
        state["phase"] = "painting"
        res = ml().paint(prompt, int(seed), out, asked_size, asked_steps)
        log(f"art {out.name} on {res.get('backend')} in {res.get('seconds')}s")
        return {"file": f"/files/{out.name}", **res}
    backend = "cpu"
    if not contended():
        if audio_loaded() and gpu_free_mib() < ART_GPU_MIB and (ART_PREEMPT_ACE or not others_waiting(job)):
            log("freeing audio engine before the cover paint")
            unload_audio(restart_llm=False)   # Inkling stays down for the paint; the idle loop brings it back
        if gpu_free_mib() < ART_GPU_MIB and SHARED and not audio_loaded():
            try:
                stop_inkling()   # same hand-off as ACE; the idle loop gives the GPU back to Inkling later
            except Busy:
                pass
        if gpu_free_mib() >= ART_GPU_MIB:
            backend = "gpu"
    for attempt in ([backend] if backend == "cpu" else ["gpu", "cpu"]):
        argv = sdcpp_argv(prompt, seed, out, size, steps, attempt)
        out.unlink(missing_ok=True)
        state["phase"] = "painting"
        t = time.time()
        r = run(argv, timeout=600)
        took = round(time.time() - t, 1)
        # Vulkan driver teardown on NVIDIA can SIGSEGV (-11/139) after writing the complete PNG; accept a valid PNG.
        if (r.returncode == 0 or r.returncode in (-11, 139)) and _valid_png(out):
            if r.returncode != 0:
                log(f"art {out.name} on {attempt} saved valid PNG before exit {r.returncode} in {took}s")
            else:
                log(f"art {out.name} on {attempt} in {took}s")
            return {"file": f"/files/{out.name}", "seconds": took, "backend": attempt, "seed": int(seed),
                    "prompt": prompt, "size": size, "steps": steps, "engine": art_engine_label()}
        log(f"art on {attempt} failed ({r.returncode}):", (r.stderr or r.stdout)[-400:])
    raise RuntimeError("album art render failed")


def art(body: dict) -> dict:
    """POST /art: one cover on its own (backfill). Synchronous."""
    global sync_waiters
    out = OUT / f"art-{uuid.uuid4().hex}.png"
    with jobs_lock:
        sync_waiters += 1
    if "render_art" not in CAPS:
        raise LookupError("capability render_art is not provided by this worker")
    try:
        lock = gpu_lock if ART_ENGINE != "diffusers" else ml().art_lock
        with lock:
            state["last_use"] = time.time()
            try:
                return render_art(body.get("prompt") or "", int(body.get("seed") or 0), out,
                                  size=body.get("size"), steps=body.get("steps"))
            finally:
                state["last_use"] = time.time()
                state["phase"] = "idle"
    finally:
        with jobs_lock:
            sync_waiters -= 1


def check_body(body: dict):
    caption = (body.get("caption") or "").strip()
    if not caption or caption.startswith("-"):
        raise ValueError("caption required (cannot start with '-')")
    if body.get("lora") not in (None, "", {}):
        radio_lora.parse_lora_request(body.get("lora"))


def submit(body: dict) -> dict:
    """Queue a render and return at once. The result (and the caller's meta) is kept on disk, so a
    finished song survives an orchestrator redeploy and can be adopted later via GET /jobs."""
    check_body(body)
    if contended() and not gpu_lock.locked():
        raise Busy(f"GPU in use by something else ({foreign_gpu_mib()} MiB)")
    job = uuid.uuid4().hex
    rec = {"job": job, "status": "queued", "meta": body.get("meta"), "created": time.time(), "node": NODE}
    with jobs_lock:
        JOBS[job] = rec

    def work():
        try:
            rec["status"] = "running"
            rec["result"] = generate(body, job)
            rec["status"] = "done"
        except Exception as e:
            msg = str(e)
            # Not enough VRAM next to a game/desktop is "busy", not a failure: the orchestrator reroutes.
            vram = any(k in msg for k in ("Free memory on device", "out of memory", "CUDA error: out of memory"))
            rec["status"], rec["error"] = ("busy" if vram else "error"), msg[:1500]
            state["last_error"] = f"{time.strftime('%H:%M:%S')} {e}"[:600]
            log("job", job, "failed:", e)
        rec["finished"] = time.time()
        try:
            (OUT / f"{job}.json").write_text(json.dumps(rec))
        except Exception as e:
            log("could not persist job", job, e)

    threading.Thread(target=work, daemon=True).start()
    return {"job": job, "status": "queued"}


def job_info(job: str) -> dict | None:
    with jobs_lock:
        rec = JOBS.get(job)
    if rec:
        return rec
    p = OUT / f"{job}.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def list_jobs() -> list[dict]:
    seen = {}
    for p in OUT.glob("*.json"):
        try:
            rec = json.loads(p.read_text())
            seen[rec["job"]] = rec
        except Exception:
            pass
    with jobs_lock:
        for k, v in JOBS.items():
            seen[k] = v
    return sorted(seen.values(), key=lambda r: r.get("created", 0))


def generate(body: dict, job: str | None = None) -> dict:
    job = job or uuid.uuid4().hex
    res = _generate(body, job)
    # The capability orchestrator sends align=false and routes align_lyrics on its own (maybe to another host).
    # An older orchestrator leaves it out and gets the LRC in the render result, as before.
    if "align_lyrics" in CAPS and body.get("align", True):
        try:
            lrc = sync_lyrics(body, job, OUT / f"{job}.flac")
            if lrc:
                res["lrc"] = lrc
        except Exception as e:
            log("lyrics sync for", job, "skipped:", e)
    return res


def aligner_ready() -> bool:
    if LRC_INPROCESS:
        return LRC_SCRIPT.exists()
    return LRC_PY.exists() and LRC_SCRIPT.exists()


def sync_lyrics(body: dict, job: str, audio: pathlib.Path) -> dict | None:
    """Line-level LRC for a finished render (runs after the GPU is released)."""
    lyrics = (body.get("lyrics") or "").strip()
    spec = ((body.get("meta") or {}).get("spec") or {})
    if not lyrics or spec.get("instrumental") or not audio.exists():
        return None
    language = body.get("language") or spec.get("language")
    return align_audio(audio, lyrics, str(spec.get("title") or ""), str((body.get("meta") or {}).get("user") or ""),
                       job, language)


def align_audio(audio: pathlib.Path, lyrics: str, title: str, artist: str, job: str,
                language: str | None = None) -> dict | None:
    """faster-whisper + Needleman-Wunsch LRC for one audio file. None when there is nothing to time.
    language is optional (ISO-639-1 or a name/regional tag); omitted/empty lets Whisper auto-detect."""
    if not aligner_ready():
        return None
    out = OUT / f"{job}.lrc"
    if LRC_INPROCESS:
        import radio_lrc
        with align_lock:   # one whisper model, one song at a time
            state["phase"] = "aligning"
            try:
                a = radio_lrc.align(str(audio), lyrics, language=language)
            finally:
                state["phase"] = "idle"
        lrc = radio_lrc.lrc_text(a["lines"], title, artist, "", a.get("duration")) if a["lines"] else ""
        if lrc:
            out.write_text(lrc, encoding="utf-8")
        info = {**{k: v for k, v in a.items() if k != "lines"}, "lrc": lrc}
    else:
        lyr = OUT / f"{job}.lyr.txt"
        lyr.write_text(lyrics, encoding="utf-8")
        cmd = ["nice", "-n", "10", str(LRC_PY), str(LRC_SCRIPT), "align", "--audio", str(audio),
               "--lyrics-file", str(lyr), "--title", title, "--artist", artist, "--out", str(out)]
        if language:
            cmd += ["--language", str(language)]
        try:
            r = run(cmd, timeout=LRC_TIMEOUT)
        finally:
            lyr.unlink(missing_ok=True)
        if r.returncode != 0:
            raise RuntimeError(f"radio_lrc exited {r.returncode}: {(r.stderr or '')[-400:]}")
        info = json.loads(r.stdout.strip().splitlines()[-1])
    if not info.get("lrc"):
        return None
    log(f"lyrics synced {job}: {info.get('aligner')} coverage {info.get('coverage')} in {info.get('seconds')}s")
    return {"file": f"/files/{job}.lrc", "text": info["lrc"], "aligner": info.get("aligner"),
            "coverage": info.get("coverage"), "seconds": info.get("seconds")}


ALIGN_FORMATS = ("flac", "mp3", "wav", "ogg")


def align(body: dict) -> dict:
    """POST /align {lyrics, audio_b64, format?, title?, artist?, language?} -> {text, aligner, coverage, seconds, node}.
    language is optional (ISO-639-1 such as en/pt/es/it/zh, a name, or a regional tag); omitted/null/"" auto-detects.
    The LRC comes back inline; nothing is kept on the worker."""
    if "align_lyrics" not in CAPS:
        raise LookupError("capability align_lyrics is not provided by this worker")
    lyrics = (body.get("lyrics") or "").strip()
    if not lyrics:
        raise ValueError("lyrics required")
    fmt = str(body.get("format") or "flac").lower()
    if fmt not in ALIGN_FORMATS:
        raise ValueError(f"format must be one of {', '.join(ALIGN_FORMATS)}")
    try:
        raw = base64.b64decode(body.get("audio_b64") or "", validate=True)
    except Exception:
        raise ValueError("audio_b64 must be base64")
    if len(raw) < 1000:
        raise ValueError("audio_b64 required")
    job = "align-" + uuid.uuid4().hex
    audio = OUT / f"{job}.{fmt}"
    audio.write_bytes(raw)
    t = time.time()
    try:
        state["last_use"] = time.time()
        res = align_audio(audio, lyrics, str(body.get("title") or ""), str(body.get("artist") or ""), job,
                          body.get("language"))
    finally:
        audio.unlink(missing_ok=True)
        (OUT / f"{job}.lrc").unlink(missing_ok=True)
        state["last_use"] = time.time()
    if res is None and not aligner_ready():
        raise RuntimeError("the lyrics aligner is not installed on this worker")
    res = res or {"text": "", "aligner": None, "coverage": 0.0, "seconds": round(time.time() - t, 1)}
    res.pop("file", None)
    return {**res, "node": NODE}


def embed(body: dict) -> dict:
    """POST /embed {texts: [...]} -> {model, dim, vectors} (L2-normalised, so a dot product is the cosine)."""
    if "embed" not in CAPS:
        raise LookupError("capability embed is not provided by this worker")
    texts = body.get("texts")
    if not isinstance(texts, list) or not texts or len(texts) > 256:
        raise ValueError("texts must be a list of 1-256 strings")
    texts = [" ".join(str(x).split())[:512] for x in texts]
    if not all(texts):
        raise ValueError("texts must not be empty")
    state["last_use"] = time.time()
    return {**ml().embed(texts), "node": NODE}


def engines() -> dict:
    out = {}
    if "compose" in CAPS:
        out["compose"] = LLM_MODEL or "llama.cpp"
    if "render_audio" in CAPS:
        if MUSIC_ENGINE == "groova":
            out["render_audio"] = f"GroovaMusic (fallback: ACE {PRECISION})" if GROOVA_FALLBACK_ACE else "GroovaMusic"
        else:
            out["render_audio"] = f"ACE Music ({PRECISION})"
    if "render_art" in CAPS:
        out["render_art"] = art_engine_label()
    if "align_lyrics" in CAPS:
        out["align_lyrics"] = "faster-whisper " + os.environ.get("RADIO_LRC_MODEL", "small") + " + Needleman-Wunsch"
    if "embed" in CAPS:
        out["embed"] = os.environ.get("RADIO_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    if "train_lora" in advertised_caps():
        out["train_lora"] = "train_house_lora.sh"
    return out


def capabilities() -> dict:
    """GET /capabilities: what this worker does, where, and on which GPU. No secrets; no auth needed."""
    caps = advertised_caps()
    ready = {c: True for c in caps}
    if "render_art" in caps:
        ready["render_art"] = art_ready()
    if "align_lyrics" in caps:
        ready["align_lyrics"] = aligner_ready()
    if "train_lora" in caps:
        ready["train_lora"] = radio_lora.train_ready()
    return {"protocol": PROTOCOL, "node": NODE, "host": HOST, "version": VERSION,
            "capabilities": caps, "ready": ready, "engines": engines(), "gpu": gpu_mem()}


def _generate_ace(body: dict, job: str, caption: str, lyrics: str, out: pathlib.Path) -> dict:
    ensure_ace(body.get("lora"))
    state["phase"] = "rendering"
    cmd = [ACE, "run", caption[:3000], "--json", "--quiet", "-o", str(out)]
    lyr_file = None
    if lyrics:
        lyr_file = OUT / f"{job}.txt"
        lyr_file.write_text(lyrics[: max(0, 4000 - len(caption))])
        cmd += ["--lyrics-file", str(lyr_file)]
    if body.get("duration"):
        cmd += ["--duration", str(int(body["duration"]))]
    if body.get("seed") is not None:
        cmd += ["--seed", str(int(body["seed"]))]
    t = time.time()
    log("generate [ace]", job, caption[:80])
    try:
        r = run(cmd, timeout=1800)
    finally:
        if lyr_file:
            lyr_file.unlink(missing_ok=True)
        state["last_use"] = time.time()
        state["phase"] = "idle"
    took = time.time() - t
    if r.returncode != 0 or not out.exists():
        # leave the card clean (and Inkling back) instead of a half-loaded ACE
        try:
            unload_ace()
        except Exception:
            pass
        raise RuntimeError(f"acemusic exited {r.returncode}: {(r.stderr or r.stdout)[-1200:]}")
    info = parse_json(r.stdout)
    secs = float(info.get("seconds") or 0)
    state["jobs_done"] += 1
    state["last_rtf"] = round(took / secs, 3) if secs else None
    log(f"done [ace] {job} {secs:.0f}s audio in {took:.0f}s")
    return {"job": job, "node": NODE, "file": f"/files/{job}.flac", "gen_seconds": round(took, 1),
            "title": info.get("title"), "seconds": secs, "plan": info.get("plan"),
            "seed": info.get("seed"), "ace_id": info.get("id"), "engine": "ACE Music V1 Flash"}


def _generate_groova(body: dict, job: str, caption: str, lyrics: str, out: pathlib.Path) -> dict:
    ensure_groova()
    state["phase"] = "rendering"
    style_prompt = groova_style_prompt(caption, lyrics)
    max_len = groova_max_len(body.get("duration"))
    seed = int(body["seed"]) if body.get("seed") is not None else 42
    payload = {
        "style_prompt": style_prompt,
        "lyrics": lyrics,
        "seed": seed,
        "max_len": max_len,
        "cot": GROOVA_COT,
        "out_name": job,
    }
    t = time.time()
    log("generate [groova]", job, f"max_len={max_len}", style_prompt[:80])
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{GROOVA_PORT}/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=1800) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"groova HTTP {exc.code}: {err_body}") from exc
    finally:
        state["last_use"] = time.time()
        state["phase"] = "idle"
    took = time.time() - t
    if not out.exists():
        raise RuntimeError(f"groova returned ok but output file missing: {out}")
    secs = float(info.get("seconds") or 0)
    state["jobs_done"] += 1
    state["last_rtf"] = round(took / secs, 3) if secs else None
    log(f"done [groova] {job} {secs:.0f}s audio in {took:.0f}s")
    return {"job": job, "node": NODE, "file": f"/files/{job}.flac", "gen_seconds": round(took, 1),
            "title": None, "seconds": secs, "plan": None,
            "seed": info.get("seed", seed), "ace_id": None, "engine": "GroovaMusic"}


def _generate(body: dict, job: str | None = None) -> dict:
    check_body(body)
    caption = (body.get("caption") or "").strip()
    lyrics = (body.get("lyrics") or "").strip()
    job = job or uuid.uuid4().hex
    out = OUT / f"{job}.flac"
    if not job_is_async(job) and contended() and not gpu_lock.locked():
        raise Busy(f"GPU in use by something else ({foreign_gpu_mib()} MiB)")
    engine, reason = choose_music_engine(body)
    with gpu_lock:
        state["last_use"] = time.time()
        if engine == "groova":
            try:
                res = _generate_groova(body, job, caption, lyrics, out)
            except Busy:
                raise
            except Exception as exc:
                log(f"groova failed ({reason}): {exc}")
                try:
                    unload_groova(restart_llm=not GROOVA_FALLBACK_ACE)
                except Exception:
                    pass
                if not GROOVA_FALLBACK_ACE:
                    raise
                log("falling back to ACE Music for", job)
                out.unlink(missing_ok=True)
                res = _generate_ace(body, job, caption, lyrics, out)
        else:
            res = _generate_ace(body, job, caption, lyrics, out)
        a = body.get("art") or {}
        # Legacy bundling (orchestrators before the capability scheduler): paint in the same job when asked.
        if a.get("prompt") and ART_ENGINE != "diffusers" and art_ready():   # best effort: the song never waits on, or fails for, its cover
            try:
                res["cover"] = render_art(a["prompt"], int(a.get("seed") or 0), OUT / f"{job}.png", job)
            except Exception as e:
                log("art for", job, "skipped:", e)
            finally:
                state["last_use"] = time.time()
                state["phase"] = "idle"
        return res


def job_is_async(job: str) -> bool:
    with jobs_lock:
        return job in JOBS


def parse_json(text: str) -> dict:
    text = text.strip()
    for cand in (text, text[text.find("{"):] if "{" in text else ""):
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    for line in reversed(text.splitlines()):
        try:
            return json.loads(line)
        except Exception:
            continue
    log("could not parse acemusic json:", text[-300:])
    return {}


def compose(body: dict) -> dict:
    global sync_waiters
    if "compose" not in CAPS:
        raise LookupError("capability compose is not provided by this worker")
    with jobs_lock:
        sync_waiters += 1
    try:
        return _compose(body)
    finally:
        with jobs_lock:
            sync_waiters -= 1


def _compose(body: dict) -> dict:
    with gpu_lock:
        state["last_use"] = time.time()
        if audio_loaded():
            unload_audio()
        start_inkling()
        state["phase"] = "composing"
        try:
            end = time.monotonic() + 120
            while True:
                try:
                    urllib.request.urlopen(LLM_URL + "/v1/models", timeout=5).read()
                    break
                except Exception:
                    if time.monotonic() > end:
                        raise RuntimeError("LLM did not come up")
                    time.sleep(2)
            payload = {k: v for k, v in body.items() if k in
                       ("messages", "temperature", "max_tokens", "top_p", "response_format")}
            payload.setdefault("temperature", 0.9)
            payload.setdefault("max_tokens", 2500)
            payload["stream"] = False
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            if LLM_MODEL:
                payload["model"] = LLM_MODEL
            req = urllib.request.Request(LLM_URL + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            t = time.time()
            res = json.loads(urllib.request.urlopen(req, timeout=600).read())
            res["compose_seconds"] = round(time.time() - t, 1)
            return res
        finally:
            state["last_use"] = time.time()
            state["phase"] = "idle"


TRAIN_TIMEOUT = int(os.environ.get("RADIO_LORA_TRAIN_TIMEOUT", "14400"))
train_pending = 0


def require_train():
    if "train_lora" not in advertised_caps():
        raise LookupError("capability train_lora is not provided by this worker")


def ensure_train_worker():
    global _train_thread_started
    if _train_thread_started:
        return
    _train_thread_started = True
    threading.Thread(target=_train_loop, daemon=True, name="lora-train").start()


def _lora_job_set(job_id: str, **kw):
    with lora_jobs_lock:
        rec = LORA_JOBS.get(job_id) or radio_lora.load_job(job_id) or {"job_id": job_id}
        rec.update(kw)
        LORA_JOBS[job_id] = rec
    radio_lora.persist_job(rec)
    return rec


def lora_job_info(job_id: str) -> dict | None:
    with lora_jobs_lock:
        rec = LORA_JOBS.get(job_id)
    if not rec:
        rec = radio_lora.load_job(job_id)
        if rec:
            with lora_jobs_lock:
                LORA_JOBS[job_id] = rec
    return rec


def lora_upload_init(body: dict) -> dict:
    require_train()
    return radio_lora.init_upload(body)


def lora_upload_commit(upload_id: str) -> dict:
    global train_pending
    require_train()
    meta, archive = radio_lora.assemble_upload(upload_id)
    job_id, lora_id = radio_lora.new_ids()
    rec = {
        "job_id": job_id, "lora_id": lora_id, "user": meta["user"], "status": "queued",
        "upload_id": upload_id, "archive": str(archive), "meta": meta, "created": time.time(),
        "message": "",
    }
    _lora_job_set(job_id, **{k: v for k, v in rec.items() if k != "job_id"})
    with lora_jobs_lock:
        train_pending += 1
        train_busy.set()
    ensure_train_worker()
    train_q.put(job_id)
    return {"job_id": job_id, "lora_id": lora_id}


def _train_loop():
    global train_pending
    while True:
        job_id = train_q.get()
        try:
            _run_lora_job(job_id)
        except Exception as e:
            log("lora train loop", job_id, e)
            try:
                _lora_job_set(job_id, status="error", message=str(e)[:1500])
            except Exception:
                pass
        finally:
            train_q.task_done()
            with lora_jobs_lock:
                train_pending = max(0, train_pending - 1)
                if train_pending == 0:
                    train_busy.clear()


def _run_lora_job(job_id: str):
    rec = lora_job_info(job_id)
    if not rec:
        return
    user, lora_id = rec["user"], rec["lora_id"]
    meta = rec.get("meta") or {}
    upload_id = rec.get("upload_id")
    archive = pathlib.Path(rec.get("archive") or "")
    staging = radio_lora.staging_dir(job_id)
    log_text = ""
    _lora_job_set(job_id, status="running", message="extracting dataset")
    try:
        tracks = radio_lora.extract_archive(archive, staging, meta.get("filename") or "")
        radio_lora.validate_and_caption(staging, tracks, meta)
        _lora_job_set(job_id, message="waiting for GPU")
        with gpu_lock:
            state["last_use"] = time.time()
            state["phase"] = "training"
            try:
                if audio_loaded():
                    unload_audio(restart_llm=False)
                if SHARED:
                    stop_inkling()
                state["phase"] = "training"
                _lora_job_set(job_id, message="training")
                argv = radio_lora.train_argv(staging, lora_id, meta)
                env = os.environ.copy()
                env["RADIO_LORA_DIR"] = str(radio_lora.lora_root())
                log("lora train", lora_id, meta.get("target"))
                r = subprocess.run(argv, text=True, capture_output=True, timeout=TRAIN_TIMEOUT,
                                   stdin=subprocess.DEVNULL, cwd=str(radio_lora.lora_root()), env=env)
                log_text = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
                if r.returncode != 0:
                    raise RuntimeError(f"train_house_lora.sh exited {r.returncode}: {log_text[-1200:]}")
                found = radio_lora.collect_outputs(user, lora_id, meta.get("target") or "lm")
                radio_lora.keep_log(user, lora_id, log_text)
                _lora_job_set(job_id, status="done", message="trained",
                              has_lm=found["has_lm"], has_dit=found["has_dit"])
                log("lora trained", lora_id, found)
            finally:
                state["last_use"] = time.time()
                state["phase"] = "idle"
    except Exception as e:
        msg = str(e)[:1500]
        if log_text:
            radio_lora.keep_log(user, lora_id, log_text)
        _lora_job_set(job_id, status="error", message=msg)
        state["last_error"] = f"{time.strftime('%H:%M:%S')} {e}"[:600]
        log("lora job", job_id, "failed:", e)
        try:
            radio_lora.delete_lora(user, lora_id)
            if log_text:
                radio_lora.keep_log(user, lora_id, log_text)
        except Exception:
            pass
    finally:
        radio_lora.cleanup_job_dirs(job_id, lora_id, upload_id)


def lora_delete(user: str, lora_id: str) -> dict:
    user, lora_id = radio_lora.safe_id(user, "user"), radio_lora.safe_id(lora_id, "lora_id")
    active = state.get("active_lora")
    if isinstance(active, tuple) and active[0] == lora_id and active[1] == user:
        with gpu_lock:
            unload_ace(restart_llm=False)
    radio_lora.delete_lora(user, lora_id)
    return {"ok": True}


def health() -> dict:
    active = state.get("active_lora")
    h = {"node": NODE, "host": HOST, "version": VERSION, "protocol": PROTOCOL, "capabilities": advertised_caps(),
         "shared_gpu": SHARED, "phase": health_phase(),
         "busy": gpu_lock.locked() or train_busy.is_set(),
         "ace_loaded": "render_audio" in CAPS and ace_loaded(),
         "groova_loaded": "render_audio" in CAPS and groova_loaded(),
         "music_engine": MUSIC_ENGINE if "render_audio" in CAPS else None,
         "gpu": gpu_mem(),
         "foreign_mib": foreign_gpu_mib() if GPU_SWAP else 0, "contended": contended(),
         "jobs_done": state["jobs_done"], "last_rtf": state["last_rtf"], "last_error": state["last_error"],
         "art": art_ready(),
         "active_lora": (active[0] if isinstance(active, tuple) else None),
         "idle_seconds": round(time.time() - state["last_use"]) if state["last_use"] else None}
    if SHARED and "compose" in CAPS:
        st = unit_state()
        h["llm"] = {"unit": st, "external_client": st == "active" and not gpu_lock.locked() and llm_clients()}
    return h


def idle_loop():
    while True:
        time.sleep(10)
        try:
            for f in OUT.glob("*"):
                if time.time() - f.stat().st_mtime > 6 * 3600:
                    f.unlink(missing_ok=True)
            with jobs_lock:
                for k in [k for k, v in JOBS.items() if v.get("finished") and time.time() - v["finished"] > 6 * 3600]:
                    JOBS.pop(k, None)
            if "radio_ml" in sys.modules:
                sys.modules["radio_ml"].idle_tick()
            if not GPU_SWAP or gpu_lock.locked():
                continue
            if audio_loaded() and contended():
                with gpu_lock:
                    log("someone else needs the GPU: releasing")
                    unload_audio()
                continue
            if not state["last_use"]:
                continue
            if time.time() - state["last_use"] > IDLE_UNLOAD and (audio_loaded() or (SHARED and unit_state() == "inactive")):
                with gpu_lock:
                    log("idle: releasing GPU")
                    unload_audio()
        except Exception as e:  # never let the janitor die
            log("idle loop error", e)


class Handler(BaseHTTPRequestHandler):
    server_version = "radio-worker/" + VERSION

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj=None, body=None, ctype="application/json"):
        data = body if body is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            log("client went away before the reply")

    def _authed(self):
        if TOKEN and self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self._send(401, {"error": "unauthorized"})
            return False
        return True

    def _file(self):
        name = self.path.rsplit("/", 1)[-1]
        if not name.endswith((".flac", ".png", ".lrc")) or "/" in name or ".." in name:
            return None
        p = OUT / name
        return p if p.exists() else None

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, health())
        if self.path == "/capabilities":
            return self._send(200, capabilities())
        if not self._authed():
            return
        if self.path == "/jobs":
            return self._send(200, {"jobs": list_jobs()})
        if self.path.startswith("/jobs/"):
            rec = job_info(self.path.rsplit("/", 1)[-1])
            return self._send(200, rec) if rec else self._send(404, {"error": "no such job"})
        if self.path.startswith("/lora/jobs/"):
            try:
                require_train()
            except LookupError as e:
                return self._send(404, {"error": str(e)})
            rec = lora_job_info(self.path.rsplit("/", 1)[-1])
            return self._send(200, radio_lora.job_public(rec)) if rec else self._send(404, {"error": "no such job"})
        if self.path.startswith("/files/"):
            p = self._file()
            if not p:
                return self._send(404, {"error": "no such file"})
            return self._send(200, body=p.read_bytes(), ctype={".png": "image/png", ".lrc": "text/plain; charset=utf-8"}.get(p.suffix, "audio/flac"))
        self._send(404, {"error": "not found"})

    def do_PUT(self):
        if not self._authed():
            return
        try:
            require_train()
            parts = self.path.split("?", 1)[0].strip("/").split("/")
            # PUT /lora/upload/{upload_id}/chunk/{index}  — raw bytes, streamed to disk
            if len(parts) == 5 and parts[0] == "lora" and parts[1] == "upload" and parts[3] == "chunk":
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0:
                    raise ValueError("Content-Length required")
                if n > radio_lora.MAX_CHUNK:
                    raise ValueError("chunk too large")
                try:
                    index = int(parts[4])
                except ValueError:
                    raise ValueError("invalid chunk index")
                return self._send(200, radio_lora.write_chunk(parts[2], index, self.rfile, n))
            self._send(404, {"error": "not found"})
        except FileNotFoundError as e:
            self._send(404, {"error": str(e)})
        except LookupError as e:
            self._send(404, {"error": str(e)})
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:
            state["last_error"] = f"{time.strftime('%H:%M:%S')} {e}"[:600]
            log("error", e)
            self._send(500, {"error": str(e)[:1500]})

    def do_DELETE(self):
        if not self._authed():
            return
        parts = self.path.split("?", 1)[0].strip("/").split("/")
        if len(parts) == 3 and parts[0] == "lora":
            try:
                return self._send(200, lora_delete(parts[1], parts[2]))
            except LookupError as e:
                return self._send(404, {"error": str(e)})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:
                state["last_error"] = f"{time.strftime('%H:%M:%S')} {e}"[:600]
                log("error", e)
                return self._send(500, {"error": str(e)[:1500]})
        p = self._file()
        if p:
            p.unlink(missing_ok=True)
            if p.suffix == ".flac":   # the song is collected: forget the job (a cover alone keeps it)
                (OUT / (p.stem + ".json")).unlink(missing_ok=True)
                (OUT / (p.stem + ".lrc")).unlink(missing_ok=True)   # its text also rode along in the job result
                with jobs_lock:
                    JOBS.pop(p.stem, None)
        self._send(200, {"ok": True})

    def do_POST(self):
        if not self._authed():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("request body too large")
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/generate":
                if "render_audio" not in CAPS:
                    raise LookupError("capability render_audio is not provided by this worker")
                if SHARED and gpu_lock.locked() and body.get("nowait"):
                    raise Busy("node busy")
                if body.get("async"):
                    return self._send(202, submit(body))
                return self._send(200, generate(body))
            if self.path == "/compose":
                return self._send(200, compose(body))
            if self.path == "/art":
                return self._send(200, art(body))
            if self.path == "/align":
                return self._send(200, align(body))
            if self.path == "/embed":
                return self._send(200, embed(body))
            if self.path == "/release":
                if "render_audio" not in CAPS:
                    return self._send(200, {"ok": True})
                with gpu_lock:
                    unload_ace()
                return self._send(200, {"ok": True})
            if self.path == "/lora/upload/init":
                return self._send(200, lora_upload_init(body))
            parts = self.path.split("?", 1)[0].strip("/").split("/")
            if len(parts) == 4 and parts[0] == "lora" and parts[1] == "upload" and parts[3] == "commit":
                return self._send(200, lora_upload_commit(parts[2]))
            self._send(404, {"error": "not found"})
        except FileNotFoundError as e:
            self._send(404, {"error": str(e)})
        except Busy as e:
            self._send(409, {"error": str(e)})
        except LookupError as e:
            self._send(404, {"error": str(e)})
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:
            state["last_error"] = f"{time.strftime('%H:%M:%S')} {e}"[:600]
            log("error", e)
            self._send(500, {"error": str(e)[:1500]})


def warm():
    """RADIO_WARM=1: load this worker's torch models at start, so the first song does not pay for it."""
    try:
        if "embed" in CAPS or ("render_art" in CAPS and ART_ENGINE == "diffusers"):
            ml().warm(embed="embed" in CAPS, art="render_art" in CAPS and ART_ENGINE == "diffusers")
        if "align_lyrics" in CAPS and LRC_INPROCESS:
            import radio_lrc
            radio_lrc.load_model()
        log("models warm")
    except Exception as e:
        log("warm-up failed (models load on first use):", e)


def main():
    log(f"radio-worker {VERSION} node={NODE} host={HOST} port={PORT} capabilities={','.join(sorted(CAPS)) or '-'}"
        f" shared={SHARED} art_engine={ART_ENGINE}")
    if os.environ.get("RADIO_WARM", "0").strip().lower() not in ("", "0", "no", "false"):
        threading.Thread(target=warm, daemon=True).start()
    if SHARED and "compose" in CAPS and not ace_loaded() and unit_state() == "inactive":
        state["last_use"] = time.time()   # we may have stopped Inkling before a restart: let the idle loop give it back
    threading.Thread(target=idle_loop, daemon=True).start()
    if radio_lora.train_ready():
        ensure_train_worker()
        log("train_lora ready at", radio_lora.lora_root())
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
