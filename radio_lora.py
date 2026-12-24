"""LoRA storage, chunked uploads, safe dataset extraction, and captioning for radio-worker.

The GPU worker owns the filesystem under RADIO_LORA_DIR (default ~/radio-lora). The web app never
sees worker paths: it names a LoRA by (user, lora_id). Trained weights live at
  $RADIO_LORA_DIR/output/<user>/<lora_id>/<lora_id>-lm.safetensors
  $RADIO_LORA_DIR/output/<user>/<lora_id>/<lora_id>-dit-acemusic.safetensors
Stdlib only. mutagen is used for tags when it is installed; otherwise ffprobe.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import tarfile
import time
import uuid
import zipfile

HOME = pathlib.Path.home()
SAFE_ID = re.compile(r"^[A-Za-z0-9._@+-]{1,128}$")
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg"}
ARCHIVE_EXT = {".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".rar"}
TARGETS = ("lm", "dit", "both")

MIN_TRACKS = int(os.environ.get("RADIO_LORA_MIN_TRACKS", "5"))
MAX_TRACKS = int(os.environ.get("RADIO_LORA_MAX_TRACKS", "60"))
MAX_UNCOMPRESSED = int(os.environ.get("RADIO_LORA_MAX_UNCOMPRESSED_MIB", "1024")) * 1024 * 1024
MIN_DURATION = float(os.environ.get("RADIO_LORA_MIN_DURATION", "20"))
MAX_DURATION = float(os.environ.get("RADIO_LORA_MAX_DURATION", "600"))
MAX_UPLOAD = int(os.environ.get("RADIO_LORA_MAX_UPLOAD_MIB", "1024")) * 1024 * 1024
MAX_CHUNK = int(os.environ.get("RADIO_LORA_MAX_CHUNK_MIB", "96")) * 1024 * 1024
LOG_KEEP = 32 * 1024


def lora_root() -> pathlib.Path:
    raw = os.environ.get("RADIO_LORA_DIR", "").strip()
    return pathlib.Path(raw).expanduser() if raw else (HOME / "radio-lora")


def train_script() -> pathlib.Path:
    return lora_root() / "train_house_lora.sh"


def train_ready() -> bool:
    return train_script().is_file()


def safe_id(value: str, what: str) -> str:
    s = str(value or "").strip()
    if not SAFE_ID.match(s) or s in (".", "..") or "/" in s or "\\" in s:
        raise ValueError(f"invalid {what}")
    return s


def clamp_scale(value, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        n = float(value)
    except (TypeError, ValueError):
        raise ValueError("LoRA scale must be a number")
    if not (0.0 < n <= 2.0):
        raise ValueError("LoRA scale must be above 0 and at most 2")
    return n


def output_dir(user: str, lora_id: str) -> pathlib.Path:
    return lora_root() / "output" / safe_id(user, "user") / safe_id(lora_id, "lora_id")


def lm_path(user: str, lora_id: str) -> pathlib.Path:
    return output_dir(user, lora_id) / f"{lora_id}-lm.safetensors"


def dit_path(user: str, lora_id: str) -> pathlib.Path:
    return output_dir(user, lora_id) / f"{lora_id}-dit-acemusic.safetensors"


def has_lm(user: str, lora_id: str) -> bool:
    p = lm_path(user, lora_id)
    return p.is_file() and p.stat().st_size > 0


def has_dit(user: str, lora_id: str) -> bool:
    p = dit_path(user, lora_id)
    return p.is_file() and p.stat().st_size > 0


def uploads_dir() -> pathlib.Path:
    p = lora_root() / "uploads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def jobs_dir() -> pathlib.Path:
    p = lora_root() / "jobs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def staging_dir(job_id: str) -> pathlib.Path:
    return lora_root() / "staging" / job_id


def upload_dir(upload_id: str) -> pathlib.Path:
    return uploads_dir() / safe_id(upload_id, "upload_id")


def parse_lora_request(raw) -> dict | None:
    """Normalize the optional /generate 'lora' object. None = base model."""
    if raw is None or raw is False or raw == {}:
        return None
    if not isinstance(raw, dict):
        raise ValueError("lora must be an object or null")
    lora_id = safe_id(raw.get("id") or raw.get("lora_id") or "", "lora id")
    user = safe_id(raw.get("user") or "", "user")
    use_dit = bool(raw.get("use_dit"))
    spec = {
        "id": lora_id,
        "user": user,
        "lm_scale": clamp_scale(raw.get("lm_scale"), 0.9),
        "dit_scale": clamp_scale(raw.get("dit_scale"), 1.0),
        "use_dit": use_dit,
    }
    lm, dit = has_lm(user, lora_id), has_dit(user, lora_id)
    # use_dit false: LM adapter (the usual station LoRA). use_dit true: DiT, plus LM when that file exists.
    if use_dit:
        if not dit:
            raise ValueError("requested DiT LoRA is not on this worker")
        spec["load_lm"] = lm
        spec["load_dit"] = True
    else:
        if not lm:
            raise ValueError("requested LM LoRA is not on this worker")
        spec["load_lm"] = True
        spec["load_dit"] = False
    return spec


def lora_tuple(spec: dict | None):
    """Comparable identity of the ACE service LoRA state. None = base model."""
    if not spec:
        return None
    return (spec["id"], spec["user"], spec["lm_scale"] if spec.get("load_lm") else None,
            spec["dit_scale"] if spec.get("load_dit") else None,
            bool(spec.get("load_lm")), bool(spec.get("load_dit")))


def ace_lora_argv(spec: dict | None) -> list[str]:
    if not spec:
        return []
    argv = []
    if spec.get("load_lm"):
        argv += ["--lora", str(lm_path(spec["user"], spec["id"])),
                 "--lora-scale", str(spec["lm_scale"])]
    if spec.get("load_dit"):
        argv += ["--dit-lora", str(dit_path(spec["user"], spec["id"])),
                 "--dit-lora-scale", str(spec["dit_scale"])]
    return argv


def init_upload(body: dict) -> dict:
    user = safe_id(body.get("user") or "", "user")
    name = " ".join(str(body.get("name") or "").split())[:120]
    if not name:
        raise ValueError("name required")
    target = str(body.get("target") or "lm").strip().lower()
    if target not in TARGETS:
        raise ValueError("target must be lm, dit, or both")
    style_hint = " ".join(str(body.get("style_hint") or "").split())[:1500]
    if not style_hint:
        raise ValueError("style_hint required")
    trigger = " ".join(str(body.get("trigger") or "").split())[:80]
    filename = pathlib.Path(str(body.get("filename") or "dataset.zip")).name
    if not filename or filename in (".", ".."):
        raise ValueError("filename required")
    try:
        expected = int(body.get("expected_size"))
    except (TypeError, ValueError):
        raise ValueError("expected_size required")
    if expected <= 0 or expected > MAX_UPLOAD:
        raise ValueError("expected_size out of range")
    upload_id = uuid.uuid4().hex
    d = upload_dir(upload_id)
    (d / "chunks").mkdir(parents=True, exist_ok=True)
    meta = {
        "upload_id": upload_id, "user": user, "name": name, "target": target,
        "style_hint": style_hint, "trigger": trigger, "filename": filename,
        "expected_size": expected,
        "lm_scale": clamp_scale(body.get("lm_scale"), 0.9),
        "dit_scale": clamp_scale(body.get("dit_scale"), 1.0),
        "created": time.time(), "chunks": {},
    }
    _write_json(d / "meta.json", meta)
    return {"upload_id": upload_id}


def write_chunk(upload_id: str, index: int, rfile, length: int) -> dict:
    if index < 0 or index > 100000:
        raise ValueError("invalid chunk index")
    if length <= 0:
        raise ValueError("empty chunk")
    if length > MAX_CHUNK:
        raise ValueError("chunk too large")
    d = upload_dir(upload_id)
    meta_path = d / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError("no such upload")
    dest = d / "chunks" / f"{index:08d}"
    tmp = dest.with_suffix(".part")
    written = 0
    with tmp.open("wb") as out:
        remaining = length
        while remaining:
            buf = rfile.read(min(1024 * 1024, remaining))
            if not buf:
                break
            out.write(buf)
            remaining -= len(buf)
            written += len(buf)
    if written != length:
        tmp.unlink(missing_ok=True)
        raise ValueError("chunk truncated")
    tmp.replace(dest)
    meta = json.loads(meta_path.read_text())
    meta.setdefault("chunks", {})[str(index)] = written
    _write_json(meta_path, meta)
    return {"ok": True, "index": index, "bytes": written}


def assemble_upload(upload_id: str) -> tuple[dict, pathlib.Path]:
    d = upload_dir(upload_id)
    meta_path = d / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError("no such upload")
    meta = json.loads(meta_path.read_text())
    chunks = meta.get("chunks") or {}
    if not chunks:
        raise ValueError("no chunks uploaded")
    indexes = sorted(int(k) for k in chunks)
    if indexes not in (list(range(len(indexes))), list(range(1, len(indexes) + 1))):
        raise ValueError("missing chunk")
    archive = d / "archive.bin"
    total = 0
    with archive.open("wb") as out:
        for i in indexes:
            part = d / "chunks" / f"{i:08d}"
            if not part.exists():
                raise ValueError("missing chunk")
            data_len = part.stat().st_size
            total += data_len
            if total > MAX_UPLOAD:
                raise ValueError("archive too large")
            with part.open("rb") as src:
                shutil.copyfileobj(src, out, 1024 * 1024)
    expected = int(meta.get("expected_size") or 0)
    if expected and total != expected:
        archive.unlink(missing_ok=True)
        raise ValueError(f"assembled size {total} does not match expected_size {expected}")
    _peek_archive(archive, meta.get("filename") or "")
    return meta, archive


def _peek_archive(path: pathlib.Path, filename: str):
    head = path.read_bytes()[:8] if path.stat().st_size >= 2 else b""
    name = filename.lower()
    if head.startswith(b"PK") or name.endswith(".zip"):
        if not zipfile.is_zipfile(path):
            raise ValueError("not a valid zip archive")
        return
    if head.startswith(b"\x1f\x8b") or name.endswith((".tgz", ".tar.gz", ".gz")):
        return
    if tarfile.is_tarfile(path) or name.endswith(".tar"):
        return
    raise ValueError("archive must be zip, tar, or tgz")


def _write_json(path: pathlib.Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def persist_job(rec: dict):
    _write_json(jobs_dir() / f"{rec['job_id']}.json", rec)


def load_job(job_id: str) -> dict | None:
    p = jobs_dir() / f"{safe_id(job_id, 'job_id')}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def job_public(rec: dict) -> dict:
    user, lora_id = rec.get("user") or "", rec.get("lora_id") or ""
    out = {
        "status": rec.get("status") or "queued",
        "lora_id": lora_id,
        "has_lm": bool(user and lora_id and has_lm(user, lora_id)),
        "has_dit": bool(user and lora_id and has_dit(user, lora_id)),
    }
    if rec.get("message"):
        out["message"] = rec["message"]
    return out


def _is_within(base: pathlib.Path, dest: pathlib.Path) -> bool:
    try:
        dest.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _reject_member_name(name: str):
    raw = name.replace("\\", "/")
    if not raw or raw.endswith("/"):
        return
    if raw.startswith("/") or raw.startswith("../") or "/../" in f"/{raw}/" or raw == "..":
        raise ValueError("archive path traversal rejected")
    if pathlib.PurePosixPath(raw).is_absolute() or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError("absolute archive path rejected")
    parts = pathlib.PurePosixPath(raw).parts
    if any(p in ("..", "") for p in parts):
        raise ValueError("archive path traversal rejected")
    lower = raw.lower()
    if lower.endswith((".zip", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz", ".7z", ".rar")):
        raise ValueError("nested archives are not allowed")


def extract_archive(archive: pathlib.Path, dest: pathlib.Path, filename: str = "") -> list[pathlib.Path]:
    """Extract audio files into dest. Reject zip-slip, absolute paths, symlinks, nested archives."""
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[pathlib.Path] = []
    total = 0
    name = (filename or archive.name).lower()
    head = archive.read_bytes()[:4]
    if zipfile.is_zipfile(archive) or head.startswith(b"PK") or name.endswith(".zip"):
        total = _extract_zip(archive, dest, extracted)
    else:
        total = _extract_tar(archive, dest, extracted)
    if total > MAX_UNCOMPRESSED:
        raise ValueError("uncompressed dataset exceeds the size limit")
    return extracted


def _extract_zip(archive: pathlib.Path, dest: pathlib.Path, extracted: list) -> int:
    total = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            _reject_member_name(info.filename)
            if info.is_dir():
                continue
            # Unix symlink: high 16 bits of external_attr are the mode.
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ValueError("symlinks are not allowed")
            if info.flag_bits & 0x1:
                raise ValueError("encrypted archives are not allowed")
            suffix = pathlib.Path(info.filename).suffix.lower()
            if suffix in ARCHIVE_EXT and suffix not in AUDIO_EXT:
                raise ValueError("nested archives are not allowed")
            if suffix not in AUDIO_EXT:
                continue
            total += info.file_size
            if total > MAX_UNCOMPRESSED:
                raise ValueError("uncompressed dataset exceeds the size limit")
            target = dest / pathlib.Path(info.filename).name
            target = _unique(target)
            if not _is_within(dest, target):
                raise ValueError("archive path traversal rejected")
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            extracted.append(target)
    return total


def _extract_tar(archive: pathlib.Path, dest: pathlib.Path, extracted: list) -> int:
    total = 0
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            _reject_member_name(member.name)
            if member.isdir():
                continue
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError("symlinks and special files are not allowed")
            if not member.isfile():
                raise ValueError("unsupported archive member")
            suffix = pathlib.Path(member.name).suffix.lower()
            if suffix in ARCHIVE_EXT and suffix not in AUDIO_EXT:
                raise ValueError("nested archives are not allowed")
            if suffix not in AUDIO_EXT:
                continue
            total += member.size
            if total > MAX_UNCOMPRESSED:
                raise ValueError("uncompressed dataset exceeds the size limit")
            src = tf.extractfile(member)
            if src is None:
                raise ValueError("could not read archive member")
            target = _unique(dest / pathlib.Path(member.name).name)
            if not _is_within(dest, target):
                raise ValueError("archive path traversal rejected")
            with src, target.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            extracted.append(target)
    return total


def _unique(path: pathlib.Path) -> pathlib.Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for i in range(2, 1000):
        cand = path.with_name(f"{stem}-{i}{suffix}")
        if not cand.exists():
            return cand
    raise ValueError("too many duplicate track names")


def ffprobe_info(path: pathlib.Path) -> dict:
    if not shutil.which("ffprobe"):
        if path.suffix.lower() == ".wav":
            return _wav_info(path)
        raise ValueError("ffprobe is required to validate audio tracks")
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:format_tags=title,genre,date,TBPM,bpm:stream_tags=title,genre,date,TBPM,bpm",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise ValueError(f"ffprobe failed for {path.name}")
    try:
        info = json.loads(r.stdout or "{}")
    except json.JSONDecodeError:
        raise ValueError(f"ffprobe failed for {path.name}")
    fmt = info.get("format") or {}
    tags = {str(k).lower(): v for k, v in (fmt.get("tags") or {}).items()}
    for stream in info.get("streams") or []:
        for k, v in (stream.get("tags") or {}).items():
            tags.setdefault(str(k).lower(), v)
    try:
        duration = float(fmt.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    mutagen_tags = _mutagen_tags(path)
    tags.update({k: v for k, v in mutagen_tags.items() if v})
    bpm = tags.get("tbpm") or tags.get("bpm") or tags.get("tmpo")
    try:
        bpm = int(float(str(bpm).split("/")[0])) if bpm not in (None, "") else None
    except (TypeError, ValueError):
        bpm = None
    return {
        "duration": duration,
        "title": str(tags.get("title") or "").strip(),
        "genre": str(tags.get("genre") or "").strip(),
        "date": str(tags.get("date") or tags.get("year") or "").strip(),
        "bpm": bpm,
    }


def _wav_info(path: pathlib.Path) -> dict:
    import wave
    try:
        with wave.open(str(path), "rb") as wf:
            frames, rate = wf.getnframes(), wf.getframerate() or 1
            duration = frames / float(rate)
    except Exception:
        raise ValueError(f"could not read {path.name}")
    tags = _mutagen_tags(path)
    bpm = tags.get("tbpm") or tags.get("bpm")
    try:
        bpm = int(float(str(bpm).split("/")[0])) if bpm not in (None, "") else None
    except (TypeError, ValueError):
        bpm = None
    return {"duration": duration, "title": str(tags.get("title") or "").strip(),
            "genre": str(tags.get("genre") or "").strip(),
            "date": str(tags.get("date") or "").strip(), "bpm": bpm}


def _mutagen_tags(path: pathlib.Path) -> dict:
    try:
        import mutagen
    except ImportError:
        return {}
    try:
        audio = mutagen.File(path, easy=True)
    except Exception:
        return {}
    if audio is None:
        return {}
    def first(key):
        v = audio.get(key) if hasattr(audio, "get") else None
        if isinstance(v, list) and v:
            return str(v[0])
        return str(v) if v else ""
    return {"title": first("title"), "genre": first("genre"), "date": first("date"),
            "bpm": first("bpm"), "tbpm": first("bpm")}


def validate_and_caption(dataset: pathlib.Path, tracks: list[pathlib.Path], meta: dict) -> int:
    if len(tracks) < MIN_TRACKS or len(tracks) > MAX_TRACKS:
        raise ValueError(f"dataset must contain {MIN_TRACKS}-{MAX_TRACKS} audio tracks")
    total = sum(p.stat().st_size for p in tracks)
    if total > MAX_UNCOMPRESSED:
        raise ValueError("uncompressed dataset exceeds the size limit")
    style = meta.get("style_hint") or ""
    trigger = (meta.get("trigger") or "").strip()
    name = meta.get("name") or ""
    for path in tracks:
        info = ffprobe_info(path)
        dur = info["duration"]
        if dur < MIN_DURATION:
            raise ValueError(
                f"{path.name}: Too short, tracks must be at least {MIN_DURATION:.0f} seconds "
                f"(got {dur:.1f}s)"
            )
        if dur > MAX_DURATION:
            raise ValueError(
                f"{path.name}: Too long, tracks must be at most {MAX_DURATION:.0f} seconds "
                f"(got {dur:.1f}s)"
            )
        caption = _caption(style, name, trigger, info, path.stem)
        payload = {"caption": caption}
        if info.get("bpm"):
            payload["bpm"] = info["bpm"]
        if info.get("title"):
            payload["title"] = info["title"]
        if info.get("genre"):
            payload["genre"] = info["genre"]
        if info.get("date"):
            payload["date"] = info["date"]
        path.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return len(tracks)


def _caption(style: str, name: str, trigger: str, info: dict, stem: str) -> str:
    bits = []
    if trigger:
        bits.append(trigger)
    if style:
        bits.append(style)
    elif name:
        bits.append(name)
    title = info.get("title") or stem.replace("_", " ").replace("-", " ")
    if title:
        bits.append(title)
    if info.get("genre"):
        bits.append(info["genre"])
    if info.get("date"):
        bits.append(str(info["date"]))
    if info.get("bpm"):
        bits.append(f"{info['bpm']} BPM")
    caption = ", ".join(b for b in bits if b)
    return caption[:1500] or "music"


def train_argv(dataset: pathlib.Path, lora_id: str, meta: dict) -> list[str]:
    argv = ["bash", str(train_script()),
            "--dataset", str(dataset),
            "--name", lora_id,
            "--target", meta.get("target") or "lm"]
    if meta.get("trigger"):
        argv += ["--trigger", str(meta["trigger"])]
    if meta.get("lm_scale") is not None:
        argv += ["--scale", str(meta["lm_scale"])]
    return argv


def collect_outputs(user: str, lora_id: str, target: str) -> dict:
    """Move whatever the trainer wrote into the contract directory and names."""
    dest = output_dir(user, lora_id)
    dest.mkdir(parents=True, exist_ok=True)
    found_lm = _find_weight(lora_id, ("-lm.safetensors", "_lm.safetensors", "-lm-acemusic.safetensors"))
    found_dit = _find_weight(lora_id, ("-dit-acemusic.safetensors", "-dit.safetensors",
                                       "_dit.safetensors", "-dit-acemusic.safetensors"))
    if not found_lm and target in ("lm", "both"):
        found_lm = _find_weight(lora_id, (".safetensors",))
        if found_lm and "dit" in found_lm.name:
            found_lm = None
    if found_lm and found_lm.resolve() != lm_path(user, lora_id).resolve():
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found_lm, lm_path(user, lora_id))
    if found_dit and found_dit.resolve() != dit_path(user, lora_id).resolve():
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found_dit, dit_path(user, lora_id))
    ok_lm = has_lm(user, lora_id)
    ok_dit = has_dit(user, lora_id)
    if target == "lm" and not ok_lm:
        raise RuntimeError("training finished without an LM LoRA file")
    if target == "dit" and not ok_dit:
        raise RuntimeError("training finished without a DiT LoRA file")
    if target == "both" and not (ok_lm and ok_dit):
        raise RuntimeError("training finished without both LoRA files")
    return {"has_lm": ok_lm, "has_dit": ok_dit}


def _find_weight(lora_id: str, suffixes: tuple[str, ...]) -> pathlib.Path | None:
    root = lora_root()
    ranked = []
    search_roots = [root / "output" / lora_id, root / "output", root / "runs", root]
    seen = set()
    for base in search_roots:
        if not base.exists():
            continue
        for p in base.rglob("*.safetensors"):
            if p in seen or not p.is_file() or p.stat().st_size <= 0:
                continue
            seen.add(p)
            if "staging" in p.parts or "uploads" in p.parts or "jobs" in p.parts:
                continue
            if lora_id not in p.name and lora_id not in p.parent.name:
                continue
            if any(p.name.endswith(s) for s in suffixes):
                ranked.append(p)
    ranked.sort(key=lambda p: (0 if p.name.startswith(lora_id) else 1, -p.stat().st_mtime))
    return ranked[0] if ranked else None


def keep_log(user: str, lora_id: str, text: str):
    dest = output_dir(user, lora_id)
    dest.mkdir(parents=True, exist_ok=True)
    blob = (text or "")[-LOG_KEEP:]
    (dest / "train.log").write_text(blob)


def cleanup_job_dirs(job_id: str, lora_id: str, upload_id: str | None = None):
    shutil.rmtree(staging_dir(job_id), ignore_errors=True)
    leftover = lora_root() / "output" / lora_id
    if lora_id and leftover.exists() and leftover.is_dir():
        shutil.rmtree(leftover, ignore_errors=True)
    runs = lora_root() / "runs"
    if runs.exists() and lora_id:
        for p in runs.glob(f"{lora_id}-*"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
        for p in runs.glob(f"*{lora_id}*"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
    if upload_id:
        shutil.rmtree(upload_dir(upload_id), ignore_errors=True)


def delete_lora(user: str, lora_id: str):
    d = output_dir(user, lora_id)
    if d.exists():
        shutil.rmtree(d)
    # Drop an empty user directory.
    parent = d.parent
    if parent.exists() and parent != lora_root() / "output" and not any(parent.iterdir()):
        parent.rmdir()


def new_ids() -> tuple[str, str]:
    return uuid.uuid4().hex, uuid.uuid4().hex[:16]
