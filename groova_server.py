#!/usr/bin/env python3
"""Resident HTTP server for GroovaMusic inside its container.

Loads the GroovaMusic model once onto CUDA and serves:
  GET  /health    -> 200 {"ready": true, ...} once loaded (503 while loading)
  POST /generate  -> streams MSVAE chunks to WAV, normalizes and encodes 48 kHz stereo FLAC

Bind to 127.0.0.1 on the host via Docker port publishing (-p 127.0.0.1:23766:23766).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import threading
import time
import wave
from contextlib import closing
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from groova import GroovaMusic, Msvae

MODEL_DIR = pathlib.Path(os.environ.get("GROOVA_MODEL_DIR", "/models"))
OUT_DIR = pathlib.Path(os.environ.get("GROOVA_OUT_DIR", "/out"))
PORT = int(os.environ.get("GROOVA_PORT", "23766"))
LOUDNORM = os.environ.get("GROOVA_LOUDNORM", "1").strip().lower() not in ("0", "false", "no", "off")
LOUDNORM_FILTER = os.environ.get("GROOVA_LOUDNORM_FILTER", "loudnorm=I=-16:TP=-1.0:LRA=11")

_lock = threading.Lock()
_ready = threading.Event()
_state: dict = {"model": None, "error": None, "dtype": None, "compiled": False, "loaded_at": None}


def _log(*args):
    print(time.strftime("%H:%M:%S"), "groova-server:", *args, flush=True)


def _load_model():
    t0 = time.monotonic()
    _log(f"loading GroovaMusic from {MODEL_DIR} ...")
    try:
        gm = GroovaMusic(MODEL_DIR, backend="native")
        _state["compiled"] = True
    except Exception as exc:
        _log(f"standard load failed ({exc}); retrying without torch.compile")
        import groova.model.groova as gm_mod

        orig_compile = torch.compile
        torch.compile = lambda fn, *a, **kw: fn
        try:
            gm = GroovaMusic(MODEL_DIR, backend="native")
        finally:
            torch.compile = orig_compile
        _state["compiled"] = False
    _state["model"] = gm
    _state["dtype"] = str(gm.model._dtype())
    _state["loaded_at"] = time.time()
    _ready.set()
    _log(f"ready in {time.monotonic() - t0:.1f}s (dtype={_state['dtype']}, compiled={_state['compiled']})")


def _clamp_max_len(gm: GroovaMusic, style_prompt: str, lyrics: str, requested_max_len: int) -> int:
    m = gm.model
    style_len = len(m._tokenize_style_prompt(style_prompt))
    lyrics_len = len(m.text_tokenizer.encode(lyrics).ids) + 3
    budget = m.config.max_length - style_len - lyrics_len - 32
    if budget < 64:
        raise ValueError(f"Prompt and lyrics exceed model context budget ({m.config.max_length})")
    return max(64, min(int(requested_max_len), budget))


def _render(body: dict) -> dict:
    if not _ready.is_set() or _state["model"] is None:
        raise RuntimeError(_state.get("error") or "model not loaded yet")
    gm: GroovaMusic = _state["model"]
    style_prompt = str(body.get("style_prompt") or "").strip()
    lyrics = str(body.get("lyrics") or "")
    seed = int(body.get("seed") if body.get("seed") is not None else 42)
    cot = bool(body.get("cot", False))
    requested_max_len = int(body.get("max_len") or 1312)
    out_name = pathlib.Path(str(body.get("out_name") or f"groova-{int(time.time())}")).name
    if not out_name or "/" in out_name or "\\" in out_name:
        raise ValueError("invalid out_name")
    if out_name.endswith(".flac"):
        out_name = out_name[:-5]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = OUT_DIR / f"{out_name}.wav"
    flac_path = OUT_DIR / f"{out_name}.flac"

    with _lock:
        max_len = _clamp_max_len(gm, style_prompt, lyrics, requested_max_len)
        min_len = min(10, max(1, max_len - 1))
        t0 = time.monotonic()
        _log(f"generate {out_name} seed={seed} max_len={max_len} cot={cot} lyrics_chars={len(lyrics)}")
        total_pcm_bytes = 0
        try:
            stream = gm.model.generate_streaming(
                target_lyrics=lyrics,
                natural_prompt=style_prompt,
                seed=seed,
                min_len=min_len,
                max_len=max_len,
                cot=cot,
            )
            with closing(stream), wave.open(str(wav_path), "wb") as wav:
                wav.setparams((Msvae.channels, 2, Msvae.sample_rate, 0, "NONE", "not compressed"))
                for index, (waveform, final) in enumerate(stream):
                    chunk = Msvae(Msvae.encode(waveform, normalize=False), index, final)
                    wav.writeframes(chunk.pcm)
                    total_pcm_bytes += len(chunk.pcm)
            if total_pcm_bytes == 0:
                raise RuntimeError("GroovaMusic produced empty audio")
            seconds = total_pcm_bytes / (2 * Msvae.channels * Msvae.sample_rate)
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(wav_path)]
            if LOUDNORM:
                cmd += ["-af", LOUDNORM_FILTER]
            cmd += ["-ar", "48000", "-ac", "2", "-c:a", "flac", "-compression_level", "5", str(flac_path)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not flac_path.is_file():
                raise RuntimeError(f"ffmpeg flac encode failed: {(r.stderr or r.stdout)[-400:]}")
            took = time.monotonic() - t0
            _log(f"done {out_name} {seconds:.1f}s audio in {took:.1f}s")
            return {
                "file": flac_path.name,
                "seconds": round(seconds, 2),
                "gen_seconds": round(took, 2),
                "seed": seed,
                "max_len": max_len,
                "engine": "GroovaMusic",
            }
        finally:
            wav_path.unlink(missing_ok=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            if _ready.is_set() and _state["model"] is not None:
                self._send(HTTPStatus.OK, {
                    "ready": True,
                    "engine": "GroovaMusic",
                    "dtype": _state["dtype"],
                    "compiled": _state["compiled"],
                    "busy": _lock.locked(),
                })
            elif _state.get("error"):
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"ready": False, "error": _state["error"]})
            else:
                self._send(HTTPStatus.SERVICE_UNAVAILABLE, {"ready": False})
            return
        self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        if self.path != "/generate":
            self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            result = _render(body)
            self._send(HTTPStatus.OK, result)
        except torch.cuda.OutOfMemoryError as exc:
            _log("CUDA OOM:", exc)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc), "oom": True})
        except ValueError as exc:
            self._send(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            _log("render error:", exc)
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc), "oom": "out of memory" in str(exc).lower()})


def main():
    def _bg():
        try:
            _load_model()
        except Exception as exc:
            _state["error"] = str(exc)
            _log("FATAL load error:", exc)

    threading.Thread(target=_bg, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    _log(f"listening on 0.0.0.0:{PORT}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
