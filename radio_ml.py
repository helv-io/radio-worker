"""Torch-backed capabilities for radio-worker: SDXL-Turbo cover art through diffusers, and bge-small embeddings.

Imported only by a worker that provides render_art with RADIO_ART_ENGINE=diffusers, or embed. Built for an 8 GB
Turing card (docker-host's RTX 2080): fp16 everywhere (Turing has no bf16/FP8), the fp16-safe SDXL VAE, and CPU offload
so SDXL-Turbo fits next to anything else on the card. Without CUDA it runs on the CPU in fp32.
"""
from __future__ import annotations

import gc
import os
import pathlib
import threading
import time

ART_MODEL = os.environ.get("RADIO_ART_HF_MODEL", "stabilityai/sdxl-turbo")
# SDXL's own VAE overflows to NaN (black images) in fp16; this one is the drop-in fp16 fix. Empty = model's VAE.
ART_VAE = os.environ.get("RADIO_ART_HF_VAE", "madebyollin/sdxl-vae-fp16-fix")
ART_SIZE = int(os.environ.get("RADIO_ART_SIZE", "512"))
ART_STEPS = int(os.environ.get("RADIO_ART_STEPS", "1"))
# model = whole sub-models move to the GPU only while they run (peak ~5.5 GB at 512 px);
# sequential = layer by layer (~2-3 GB, slower); none = keep everything on the GPU (~7.5 GB).
ART_OFFLOAD = os.environ.get("RADIO_ART_OFFLOAD", "model").strip().lower()
ART_IDLE_UNLOAD = int(os.environ.get("RADIO_ART_IDLE_UNLOAD", "0"))   # seconds; 0 = keep the pipeline loaded
EMBED_MODEL = os.environ.get("RADIO_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DEVICE = os.environ.get("RADIO_EMBED_DEVICE", "auto").strip().lower()

art_lock = threading.Lock()      # one cover at a time on this worker
embed_lock = threading.Lock()
_art = {"pipe": None, "offload": None, "last": 0.0}
_embedder = None


def _torch():
    import torch
    return torch


def art_available() -> bool:
    try:
        import diffusers  # noqa: F401
        _torch()
        return True
    except Exception:
        return False


def _load_art(offload: str):
    torch = _torch()
    from diffusers import AutoPipelineForText2Image, AutoencoderKL
    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    kw = {"torch_dtype": dtype}
    if cuda:
        kw["variant"] = "fp16"
        if ART_VAE:
            kw["vae"] = AutoencoderKL.from_pretrained(ART_VAE, torch_dtype=dtype)
    pipe = AutoPipelineForText2Image.from_pretrained(ART_MODEL, **kw)
    if cuda:
        if offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        elif offload == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    _art.update(pipe=pipe, offload=offload if cuda else "cpu")
    return pipe


def _drop_art():
    _art.update(pipe=None, offload=None)
    gc.collect()
    try:
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def paint(prompt: str, seed: int, out: pathlib.Path, size: int | None = None, steps: int | None = None) -> dict:
    """One SDXL-Turbo image (guidance 0, single step by default). Caller holds art_lock.
    A CUDA out-of-memory retries once with sequential offload (smallest VRAM footprint)."""
    torch = _torch()
    size, steps = int(size or ART_SIZE), int(steps or ART_STEPS)
    t = time.time()
    for attempt in (0, 1):
        pipe = _art["pipe"] or _load_art(ART_OFFLOAD if attempt == 0 else "sequential")
        try:
            g = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
            img = pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0,
                       width=size, height=size, generator=g).images[0]
            break
        except torch.cuda.OutOfMemoryError:
            if attempt or _art["offload"] == "sequential":
                raise
            _drop_art()
    out.unlink(missing_ok=True)
    img.save(out)
    _art["last"] = time.time()
    backend = "cpu" if _art["offload"] == "cpu" else ("gpu" if _art["offload"] == "none" else f"gpu+{_art['offload']}-offload")
    return {"seconds": round(time.time() - t, 1), "backend": backend, "seed": int(seed), "prompt": prompt,
            "size": size, "steps": steps, "engine": "SDXL-Turbo fp16 (diffusers)"}


def _embed_model():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        dev = EMBED_DEVICE
        if dev == "auto":
            dev = "cuda" if _torch().cuda.is_available() else "cpu"
        _embedder = SentenceTransformer(EMBED_MODEL, device=dev)
    return _embedder


def embed(texts: list[str]) -> dict:
    with embed_lock:
        m = _embed_model()
        vecs = m.encode(texts, normalize_embeddings=True, batch_size=64, convert_to_numpy=True)
    return {"model": EMBED_MODEL, "dim": int(vecs.shape[1]), "vectors": [[round(float(x), 6) for x in v] for v in vecs]}


def warm(embed: bool, art: bool):
    if embed:
        with embed_lock:
            _embed_model()
    if art:
        with art_lock:
            if _art["pipe"] is None:
                _load_art(ART_OFFLOAD)
            _art["last"] = time.time()


def idle_tick():
    """Called by the worker's janitor every 10 s: drop the art pipeline after RADIO_ART_IDLE_UNLOAD idle seconds."""
    if ART_IDLE_UNLOAD > 0 and _art["pipe"] is not None and time.time() - _art["last"] > ART_IDLE_UNLOAD:
        if art_lock.acquire(blocking=False):
            try:
                _drop_art()
            finally:
                art_lock.release()
