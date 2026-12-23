#!/usr/bin/env python3
"""radio_lrc: line-level synced lyrics (LRC) + full metadata tags for radio.helv.io tracks.

Alignment: faster-whisper word timestamps (lyrics as the decoding prompt), then a Needleman-Wunsch
word alignment of the known lyrics against the transcript, so every lyric line gets the start time of
its first sung word. Lines the recogniser missed are interpolated between their neighbours; a blank
timestamped line is inserted over instrumental breaks so nothing stays highlighted on silence/solos.
If too few lyric words match (coverage < MIN_COVERAGE), aeneas (eSpeak + DTW) is the fallback.

Tags (see docs/METADATA.md): standard frames where they exist, RADIO_* custom namespace otherwise.
MP3: ID3v2.4 SYLT (type 1 lyrics, format 2 absolute ms) + USLT + TXXX:RADIO_*.
FLAC: Vorbis LYRICS = full LRC payload, UNSYNCEDLYRICS = plain lyrics, RADIO_* comments.
"""
from __future__ import annotations

import argparse, datetime, difflib, json, os, re, shutil, subprocess, sys, tempfile, time, unicodedata

VERSION = "1.2.0"
WHISPER_MODEL = os.environ.get("RADIO_LRC_MODEL", "small")
MODEL_DIR = os.environ.get("RADIO_LRC_MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
THREADS = int(os.environ.get("RADIO_LRC_THREADS", "12"))
# cpu (default, int8) or cuda (float16). cuda needs CTranslate2's CUDA 12 cuBLAS/cuDNN 9 libraries; when it cannot
# start, the aligner falls back to the CPU instead of failing the song.
DEVICE = os.environ.get("RADIO_LRC_DEVICE", "cpu").strip().lower() or "cpu"
COMPUTE = os.environ.get("RADIO_LRC_COMPUTE", "").strip()
USE_PROMPT = os.environ.get("RADIO_LRC_PROMPT", "0") not in ("0", "no", "false")
MIN_COVERAGE = 0.35
RETRY_BELOW = 0.8
GAP_BLANK = 6.0          # seconds of no singing after a line -> blank LRC line clears the highlight
SECTION = re.compile(r"^\s*[\[(].*[\])]\s*$")
# CJK Unified Ideographs (+ Ext A), compatibility ideographs, kana, hangul: no whitespace word boundaries.
_CJK_RANGES = (
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
    (0x3040, 0x30FF), (0xAC00, 0xD7AF),
)
_APOSTROPHE = dict.fromkeys(map(ord, "'’ʼ`´"), None)
# ISO 639-1 (and a few aliases) -> Whisper language, aeneas ISO 639-3, ID3 ISO 639-2.
_LANG_ALIAS = {
    "en": "en", "eng": "en", "english": "en",
    "pt": "pt", "por": "pt", "portuguese": "pt", "portugues": "pt", "português": "pt",
    "es": "es", "spa": "es", "spanish": "es", "espanol": "es", "español": "es", "castilian": "es",
    "it": "it", "ita": "it", "italian": "it", "italiano": "it",
    "zh": "zh", "zho": "zh", "chi": "zh", "cmn": "zh", "chinese": "zh", "mandarin": "zh",
    "yue": "zh", "cantonese": "zh",
    "fr": "fr", "fra": "fr", "fre": "fr", "french": "fr", "francais": "fr", "français": "fr",
    "de": "de", "deu": "de", "ger": "de", "german": "de", "deutsch": "de",
    "ja": "ja", "jpn": "ja", "japanese": "ja",
    "ko": "ko", "kor": "ko", "korean": "ko",
}
_AENEAS_LANG = {"en": "eng", "pt": "por", "es": "spa", "it": "ita", "zh": "cmn",
                "fr": "fra", "de": "deu", "ja": "jpn", "ko": "kor"}
_ID3_LANG = {"en": "eng", "pt": "por", "es": "spa", "it": "ita", "zh": "zho",
             "fr": "fra", "de": "deu", "ja": "jpn", "ko": "kor"}
_AUTO_LANG = {"", "auto", "detect", "none", "null", "und", "unknown"}


# ---------------------------------------------------------------- language
def normalize_language(lang) -> str | None:
    """ISO-639-1 code, or None for auto-detect. Accepts names, ISO-639-3, and regional tags (pt-BR, zh-CN)."""
    if lang is None:
        return None
    s = str(lang).strip().lower().replace("_", "-")
    if s in _AUTO_LANG:
        return None
    if s in _LANG_ALIAS:
        return _LANG_ALIAS[s]
    primary = s.split("-", 1)[0]
    if primary in _LANG_ALIAS:
        return _LANG_ALIAS[primary]
    if len(primary) == 2 and primary.isalpha():
        return primary
    return None


def aeneas_language(lang, lyrics: str = "") -> str:
    """aeneas/eSpeak-ng task_language (ISO 639-3). Unknown codes fall back to eng."""
    code = normalize_language(lang) or language_from_lyrics(lyrics)
    return _AENEAS_LANG.get(code or "", "eng")


def id3_language(lang) -> str:
    code = normalize_language(lang)
    return _ID3_LANG.get(code or "", "eng")


def language_from_lyrics(lyrics: str) -> str | None:
    """Cheap script hint when the caller left language unset: CJK-heavy lyrics -> zh."""
    cjk = letters = 0
    for ch in lyrics or "":
        if _is_cjk(ch):
            cjk += 1
        elif ch.isalpha():
            letters += 1
    if cjk >= 4 and cjk >= max(1, letters) * 0.3:
        return "zh"
    return None


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return any(a <= o <= b for a, b in _CJK_RANGES)


def _is_cjk_token(s: str) -> bool:
    return bool(s) and all(_is_cjk(c) for c in s)


# ---------------------------------------------------------------- lyrics
def lyric_lines(lyrics: str) -> list[str]:
    """Sung lines only: drop blank lines and [Verse]/[Chorus]/(Instrumental) section markers."""
    out = []
    for ln in (lyrics or "").splitlines():
        s = ln.strip()
        if not s or SECTION.match(s):
            continue
        out.append(s)
    return out


def _fold(s: str) -> str:
    """Lowercase, drop apostrophes, strip combining marks so coração matches coracao."""
    s = unicodedata.normalize("NFKC", s or "").lower().translate(_APOSTROPHE)
    return "".join(c for c in unicodedata.normalize("NFKD", s) if unicodedata.category(c) != "Mn")


def norm_words(s: str) -> list[str]:
    """Lyric/transcript tokens: Latin words keep letters (accents folded); CJK characters are tokens of their own."""
    s = _fold(s)
    out, buf = [], []

    def flush():
        if buf:
            out.append("".join(buf))
            buf.clear()

    for ch in s:
        if _is_cjk(ch):
            flush()
            out.append(ch)
        elif ch.isalnum():
            buf.append(ch)
        else:
            flush()
    flush()
    return out


def token_seconds(tokens: list[str]) -> float:
    """Seconds per unmatched token when interpolating: CJK characters are shorter than Latin words."""
    if tokens and sum(_is_cjk_token(t) for t in tokens) >= max(1, len(tokens) // 2):
        return 0.22
    return 0.35


# ---------------------------------------------------------------- alignment
_model = None


def load_model():
    """The whisper model, loaded once per process (cuda when asked and available, else cpu int8)."""
    global _model
    if _model is not None:
        return _model
    from faster_whisper import WhisperModel
    if DEVICE == "cuda":
        try:
            _model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type=COMPUTE or "float16",
                                  download_root=MODEL_DIR)
            return _model
        except Exception as e:
            print("whisper on cuda unavailable (%s); using the cpu" % e, file=sys.stderr)
    _model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type=COMPUTE if DEVICE == "cpu" and COMPUTE else "int8",
                          cpu_threads=THREADS, download_root=MODEL_DIR)
    return _model


def _load_audio(path: str):
    """16 kHz mono float32 PCM through ffmpeg. faster-whisper's own decoder (PyAV) breaks on PyAV releases that
    dropped av.open(metadata_errors=...), so the file is never handed to it."""
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
                          "-ar", "16000", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(pcm, np.float32).copy()


def _decode(audio: str, prompt: str, cond: bool, language: str | None = None):
    if isinstance(audio, (str, os.PathLike)):
        audio = _load_audio(audio)
    lang = normalize_language(language)
    if WHISPER_MODEL.endswith(".en") and lang not in (None, "en"):
        print("RADIO_LRC_MODEL=%s is English-only; language %s will be treated as en" % (WHISPER_MODEL, lang),
              file=sys.stderr)
    segs, info = _model.transcribe(audio, language=lang, word_timestamps=True, vad_filter=False,
                                   initial_prompt=prompt[-800:] if (prompt and USE_PROMPT) else None,
                                   condition_on_previous_text=cond)
    detected = normalize_language(getattr(info, "language", None)) or lang
    return list(segs), detected   # segments are lazy: decode now so a CUDA library failure surfaces here


def transcribe(audio: str, prompt: str, cond: bool = False,
               language: str | None = None) -> tuple[list[tuple[str, float, float]], str | None]:
    global _model, DEVICE
    load_model()
    try:
        segs, detected = _decode(audio, prompt, cond, language)
    except RuntimeError as e:
        if DEVICE != "cuda":
            raise
        print("whisper on cuda failed (%s); switching to the cpu" % e, file=sys.stderr)
        DEVICE, _model = "cpu", None
        load_model()
        segs, detected = _decode(audio, prompt, cond, language)
    words = []
    for s in segs:
        for w in (s.words or []):
            for t in norm_words(w.word):
                words.append((t, float(w.start), float(w.end)))
    return words, detected


def _sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    # Single CJK characters match only when identical; longer CJK strings may fuzzy-match.
    if _is_cjk_token(a) or _is_cjk_token(b):
        if len(a) < 2 or len(b) < 2:
            return 0.0
        return difflib.SequenceMatcher(None, a, b).ratio()
    if len(a) < 3 or len(b) < 3:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def nw(lw: list[str], tw: list[str]) -> list[int | None]:
    """Global alignment of lyric words to transcript words; returns transcript index per lyric word."""
    n, m = len(lw), len(tw)
    GAP_L, GAP_T = -1.0, -0.4      # skipping a lyric word costs more than skipping a heard word
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = i * GAP_L; back[i][0] = 1
    for j in range(1, m + 1):
        score[0][j] = 0.0; back[0][j] = 2     # free leading transcript words (intro noise)
    for i in range(1, n + 1):
        a = lw[i - 1]; si = score[i]; sp = score[i - 1]; bi = back[i]
        for j in range(1, m + 1):
            s = _sim(a, tw[j - 1])
            d = sp[j - 1] + (2.0 if s >= 0.999 else (1.2 if s >= 0.75 else -0.8))
            u = sp[j] + GAP_L
            l = si[j - 1] + (0.0 if i == n else GAP_T)   # free trailing transcript words
            if d >= u and d >= l:
                si[j] = d; bi[j] = 0
            elif u >= l:
                si[j] = u; bi[j] = 1
            else:
                si[j] = l; bi[j] = 2
    res: list[int | None] = [None] * n
    i, j = n, m
    while i > 0 and j >= 0:
        if j == 0:
            i -= 1; continue
        b = back[i][j]
        if b == 0:
            if _sim(lw[i - 1], tw[j - 1]) >= 0.75:
                res[i - 1] = j - 1
            i -= 1; j -= 1
        elif b == 1:
            i -= 1
        else:
            j -= 1
    return res


def align_whisper(audio: str, lines: list[str], duration: float, cond: bool = False,
                  language: str | None = None) -> tuple[list[tuple[float, str]], float, str | None]:
    words, detected = transcribe(audio, "\n".join(lines), cond, language)
    lw, owner = [], []
    for k, ln in enumerate(lines):
        for w in norm_words(ln):
            lw.append(w); owner.append(k)
    if not lw or not words:
        return [], 0.0, detected
    idx = nw(lw, [w[0] for w in words])
    cov = sum(x is not None for x in idx) / len(lw)
    starts: list[float | None] = [None] * len(lines)
    ends: list[float | None] = [None] * len(lines)
    step = token_seconds(lw)
    back = 0.18 if step < 0.3 else 0.30
    for k in range(len(lines)):
        pos = [p for p, o in enumerate(owner) if o == k]
        hit = [(p, idx[p]) for p in pos if idx[p] is not None]
        if not hit or len(hit) < max(1, round(len(pos) * 0.25)):
            continue
        p0, j0 = hit[0]
        starts[k] = max(0.0, words[j0][1] - back * (p0 - pos[0]))   # back off for unmatched leading words
        pl, jl = hit[-1]
        ends[k] = words[jl][2] + back * (pos[-1] - pl)
    # enforce monotonic starts: drop outliers that go backwards
    last = -1.0
    for k in range(len(lines)):
        if starts[k] is not None:
            if starts[k] <= last:
                starts[k] = ends[k] = None
            else:
                last = starts[k]
    # interpolate missing lines between known neighbours, proportional to word counts
    known = [k for k in range(len(lines)) if starts[k] is not None]
    if not known:
        return [], cov, detected
    wc = [max(1, len(norm_words(l))) for l in lines]
    for k in range(len(lines)):
        if starts[k] is not None:
            continue
        prev = max([q for q in known if q < k], default=None)
        nxt = min([q for q in known if q > k], default=None)
        if prev is not None and nxt is not None:
            a = ends[prev] if ends[prev] and ends[prev] < starts[nxt] else starts[prev]
            tot = sum(wc[prev + 1:nxt]); before = sum(wc[prev + 1:k])
            starts[k] = a + (starts[nxt] - a) * before / max(1, tot)
        elif prev is not None:      # after the last heard line
            starts[k] = (ends[prev] or starts[prev]) + step * sum(wc[prev + 1:k]) + 0.3
        else:                       # before the first heard line
            starts[k] = max(0.0, starts[nxt] - step * sum(wc[k:nxt]) - 0.3)
        ends[k] = None
    out: list[tuple[float, str]] = []
    for k in range(len(lines)):
        t = min(starts[k], max(0.0, duration - 0.5))
        if out and t <= out[-1][0]:
            t = out[-1][0] + 0.05
        out.append((t, lines[k]))
        nxt_t = starts[k + 1] if k + 1 < len(lines) else duration
        if ends[k] is not None and nxt_t - ends[k] > GAP_BLANK:
            out.append((ends[k] + 0.4, ""))
    return out, cov, detected


def align_aeneas(audio: str, lines: list[str], language: str | None = None) -> list[tuple[float, str]]:
    from aeneas.executetask import ExecuteTask
    from aeneas.runtimeconfiguration import RuntimeConfiguration
    from aeneas.task import Task
    d = tempfile.mkdtemp(prefix="lrc")
    try:
        wav, txt = os.path.join(d, "v.wav"), os.path.join(d, "t.txt")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", audio, "-af",
                        "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=200,lowpass=f=4000", "-ar", "16000", wav], check=True)
        with open(txt, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        task_lang = aeneas_language(language, "\n".join(lines))
        t = Task(config_string="task_language=%s|is_text_type=plain|os_task_file_format=json" % task_lang)
        t.audio_file_path_absolute, t.text_file_path_absolute = wav, txt
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        rc = RuntimeConfiguration("tts=espeak-ng|tts_path=" + espeak if espeak.endswith("-ng") else "tts=espeak")
        ExecuteTask(t, rconf=rc).execute()
        return [(float(f.begin), f.text) for f in t.sync_map_leaves() if f.text]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def probe_duration(audio: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", audio],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def ts(t: float) -> str:
    cs = int(round(t * 100))
    return "%02d:%02d.%02d" % (cs // 6000, (cs // 100) % 60, cs % 100)


def align(audio: str, lyrics: str, duration: float | None = None, language: str | None = None) -> dict:
    """-> {lines: [(sec, text)], aligner, coverage, seconds, language} ; lines == [] when there is nothing to sing.
    language is an ISO-639-1 code, a name/regional tag, or None/"" for Whisper auto-detect."""
    lang = normalize_language(language)
    lines = lyric_lines(lyrics)
    if not lines:
        return {"lines": [], "aligner": None, "coverage": 0.0, "seconds": 0.0, "language": lang}
    duration = duration or probe_duration(audio)
    t0 = time.time()
    out, cov, detected, aligner = [], 0.0, lang, "faster-whisper " + WHISPER_MODEL + " + lyrics NW"
    try:
        out, cov, detected = align_whisper(audio, lines, duration, language=lang)
        if cov < RETRY_BELOW:   # whisper skipped whole sections: decode again conditioned on previous text
            out2, cov2, det2 = align_whisper(audio, lines, duration, cond=True, language=lang)
            if cov2 > cov:
                out, cov, detected = out2, cov2, det2 or detected
    except Exception as e:
        print("whisper alignment failed: %s" % e, file=sys.stderr)
    used = lang or detected or language_from_lyrics(lyrics)
    if not out or cov < MIN_COVERAGE:
        try:
            out, aligner = align_aeneas(audio, lines, used), "aeneas (eSpeak+DTW) fallback"
        except ImportError:   # no aeneas here (the container): keep whatever whisper managed
            if not out:
                return {"lines": [], "aligner": None, "coverage": round(cov, 3),
                        "seconds": round(time.time() - t0, 1), "duration": duration, "language": used}
    return {"lines": out, "aligner": aligner, "coverage": round(cov, 3), "seconds": round(time.time() - t0, 1),
            "duration": duration, "language": used}


def lrc_text(lines: list[tuple[float, str]], title="", artist="", album="", duration=None) -> str:
    head = []
    if title: head.append("[ti:%s]" % title)
    if artist: head.append("[ar:%s]" % artist)
    if album: head.append("[al:%s]" % album)
    if duration: head.append("[length:%02d:%02d]" % (int(duration) // 60, int(duration) % 60))
    head.append("[by:radio.helv.io radio_lrc %s]" % VERSION)
    return "\n".join(head + ["[%s] %s" % (ts(t), x) if x else "[%s]" % ts(t) for t, x in lines]) + "\n"


# ---------------------------------------------------------------- metadata
def short_key(keyscale: str | None) -> str | None:
    """'D major' -> 'D', 'F# minor' -> 'F#m' (ID3 TKEY: max 3 chars, A-G, b/#, m)."""
    if not keyscale:
        return None
    m = re.match(r"^\s*([A-Ga-g])\s*([#b♯♭]?)\s*(maj(or)?|min(or)?|m)?\s*$", keyscale.strip())
    if not m:
        return None
    acc = {"♯": "#", "♭": "b"}.get(m.group(2), m.group(2))
    minor = (m.group(3) or "").lower().startswith("m") and not (m.group(3) or "").lower().startswith("maj")
    return m.group(1).upper() + acc + ("m" if minor else "")


def radio_fields(t: dict) -> dict[str, str | list[str]]:
    """RADIO_* custom namespace from a tracks row (+ its stored prompt JSON). Missing data is left out."""
    try:
        p = json.loads(t.get("prompt") or "{}")
    except Exception:
        p = {}
    ace = p.get("ace") or {}
    plan = ace.get("plan") or {}
    imp = p.get("import") or {}
    f: dict[str, str | list[str]] = {}
    def put(k, v):
        if v is None or v == "" or v == []:
            return
        f[k] = v if isinstance(v, list) else str(v)
    put("RADIO_TRACK_ID", t["id"])
    put("RADIO_USER", t["user"])
    put("RADIO_CREATED", datetime.datetime.fromtimestamp(t["created"], datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    put("RADIO_PROMPT", t.get("prompt"))
    put("RADIO_MOOD", t.get("mood"))
    put("RADIO_STYLE", t.get("caption"))
    put("RADIO_GENRE", t.get("genre"))
    m = re.search(r"Genres picked:\s*([^\n]+?)\.\s", p.get("listener_brief") or "")
    if m:
        gs = [g.strip() for g in m.group(1).split(",") if g.strip()]
        if len(gs) > 1:
            put("RADIO_GENRES", gs)
    put("RADIO_HUE", t.get("hue"))
    put("RADIO_NODE", t.get("node"))
    put("RADIO_GENERATOR", ace.get("engine"))
    put("RADIO_COMPOSER", t.get("composer"))
    put("RADIO_SEED", t.get("seed") if t.get("seed") is not None else ace.get("seed"))
    put("RADIO_GEN_SECONDS", round(t["gen_seconds"], 2) if t.get("gen_seconds") else None)
    put("RADIO_KEYSCALE", t.get("keyscale"))
    put("RADIO_INSTRUMENTAL", int(bool(t.get("instrumental"))))
    est = "estimat" in (imp.get("bpm_key") or "").lower()
    if t.get("bpm"):
        put("RADIO_BPM_SOURCE", "estimated" if est else ("declared" if plan.get("bpm") or not imp else None))
    if t.get("keyscale"):
        put("RADIO_KEY_SOURCE", "estimated" if est else ("declared" if plan.get("keyscale") or not imp else None))
    return f


LEGACY_TXXX = ("radio_track_id", "radio_node", "radio_composer")


def _atomic(path: str, fn) -> None:
    """Tag a copy and rename it over the original, so a client streaming the file never sees a half write."""
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tag-", suffix=os.path.splitext(path)[1])
    os.close(fd)
    try:
        shutil.copy2(path, tmp)
        fn(tmp)
        st = os.stat(path)
        os.chown(tmp, st.st_uid, st.st_gid)
        os.chmod(tmp, st.st_mode & 0o7777)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def embed(t: dict, flac: str | None, mp3: str | None, lines: list[tuple[float, str]], lrc: str | None,
          extra: dict[str, str] | None = None) -> None:
    from mutagen.flac import FLAC
    from mutagen.id3 import ID3, SYLT, TBPM, TCON, TIT2, TKEY, TLEN, TPE1, TPE2, TXXX, USLT
    plain = "" if t.get("instrumental") else (t.get("lyrics") or "")
    rf = radio_fields(t)
    rf.update(extra or {})
    key = short_key(t.get("keyscale"))
    secs = t.get("seconds")
    id3_lang = id3_language(t.get("language") or (extra or {}).get("RADIO_LRC_LANGUAGE"))

    if flac and os.path.exists(flac):
        def wf(path):
            f = FLAC(path)
            secs_f = f.info.length
            f["TITLE"] = t["title"]; f["ARTIST"] = t["user"]; f["ALBUMARTIST"] = t["user"]
            if t.get("genre"): f["GENRE"] = t["genre"]
            f["LENGTH"] = str(int(round(secs_f * 1000)))
            if t.get("bpm"): f["BPM"] = str(int(t["bpm"]))
            if key: f["KEY"] = key
            if plain:
                f["UNSYNCEDLYRICS"] = plain
                f["LYRICS"] = lrc if lrc else plain
            for k, v in rf.items():
                f[k] = v if isinstance(v, list) else [v]
            f.save()
        _atomic(flac, wf)

    if mp3 and os.path.exists(mp3):
        def wm(path):
            from mutagen.mp3 import MP3
            secs_m = MP3(path).info.length
            id3 = ID3(path)
            id3.setall("TIT2", [TIT2(encoding=3, text=t["title"])])
            id3.setall("TPE1", [TPE1(encoding=3, text=t["user"])])
            id3.setall("TPE2", [TPE2(encoding=3, text=t["user"])])
            if t.get("genre"): id3.setall("TCON", [TCON(encoding=3, text=t["genre"])])
            id3.setall("TLEN", [TLEN(encoding=3, text=str(int(round(secs_m * 1000))))])
            if t.get("bpm"): id3.setall("TBPM", [TBPM(encoding=3, text=str(int(t["bpm"])))])
            if key: id3.setall("TKEY", [TKEY(encoding=3, text=key)])
            if plain:
                id3.setall("USLT", [USLT(encoding=3, lang=id3_lang, desc="", text=plain)])
            if lines:
                id3.setall("SYLT", [SYLT(encoding=3, lang=id3_lang, format=2, type=1, desc="",
                                         text=[(x, int(round(s * 1000))) for s, x in lines])])
            for k in LEGACY_TXXX:
                id3.delall("TXXX:" + k)
            for k, v in rf.items():
                id3.setall("TXXX:" + k, [TXXX(encoding=3, desc=k, text=v if isinstance(v, list) else [v])])
            id3.save(path, v2_version=4)
        _atomic(mp3, wm)


def process(t: dict, base: str, force: bool = False, language: str | None = None) -> dict:
    """Align + write <base>.lrc + embed tags for one tracks row. base = /data/tracks/<user>/<id>."""
    flac, mp3, lrcp = base + ".flac", base + ".mp3", base + ".lrc"
    audio = flac if os.path.exists(flac) else mp3
    res = {"id": t["id"], "status": "skip-instrumental"}
    lines, lrc, extra = [], None, {}
    lang = language if language is not None else t.get("language")
    if not t.get("instrumental") and lyric_lines(t.get("lyrics") or ""):
        if os.path.exists(lrcp) and not force:
            with open(lrcp, encoding="utf-8") as fh:
                lrc = fh.read()
            lines = parse_lrc(lrc)
            res.update(status="reused-lrc")
        else:
            a = align(audio, t["lyrics"], probe_duration(audio), language=lang)
            lines = a["lines"]
            if lines:
                album = ""
                try:
                    from mutagen.flac import FLAC
                    album = (FLAC(flac).get("ALBUM") or [""])[0] if os.path.exists(flac) else ""
                except Exception:
                    album = ""
                lrc = lrc_text(lines, t["title"], t["user"], album, a["duration"])
                tmp = lrcp + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(lrc)
                st = os.stat(audio); os.chown(tmp, st.st_uid, st.st_gid); os.chmod(tmp, 0o644)
                os.replace(tmp, lrcp)
                res.update(status="lrc", aligner=a["aligner"], coverage=a["coverage"], secs=a["seconds"],
                           duration=round(a["duration"], 1), first=round(lines[0][0], 2), last=round(lines[-1][0], 2),
                           nlines=len([x for x in lines if x[1]]), language=a.get("language"))
                extra = {"RADIO_LRC_ALIGNER": a["aligner"], "RADIO_LRC_COVERAGE": "%.3f" % a["coverage"]}
                if a.get("language"):
                    extra["RADIO_LRC_LANGUAGE"] = a["language"]
            else:
                res.update(status="align-failed")
    elif not t.get("instrumental"):
        res["status"] = "skip-no-lyrics"
    if res["status"] == "reused-lrc":
        extra = {}
    embed(t, flac, mp3, lines, lrc, extra)
    return res


def _has_tags(base: str) -> bool:
    try:
        from mutagen.flac import FLAC
        return bool(FLAC(base + ".flac").get("RADIO_TRACK_ID"))
    except Exception:
        return False


def parse_lrc(lrc: str) -> list[tuple[float, str]]:
    out = []
    for ln in lrc.splitlines():
        m = re.match(r"^\[(\d+):(\d+(?:\.\d+)?)\]\s?(.*)$", ln)
        if m:
            out.append((int(m.group(1)) * 60 + float(m.group(2)), m.group(3)))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("align", help="align one audio file; prints JSON {lines, lrc, ...}")
    a1.add_argument("--audio", required=True); a1.add_argument("--lyrics-file", required=True)
    a1.add_argument("--title", default=""); a1.add_argument("--artist", default="")
    a1.add_argument("--language", default="", help="ISO-639-1 (en, pt, es, it, zh, ...) or omit for auto-detect")
    a1.add_argument("--out", help="also write the LRC here")
    a2 = sub.add_parser("backfill", help="process tracks from radio.db")
    a2.add_argument("--db", required=True); a2.add_argument("--tracks", required=True)
    a2.add_argument("--id", action="append"); a2.add_argument("--force", action="store_true")
    a2.add_argument("--missing", action="store_true", help="only tracks without a .lrc / RADIO_TRACK_ID tag")
    a2.add_argument("--shard", default="0/1", help="i/n: process every n-th track starting at i")
    a2.add_argument("--language", default="", help="override language for every track (else tracks.language, else auto)")
    args = ap.parse_args()
    if args.cmd == "align":
        with open(args.lyrics_file, encoding="utf-8") as fh:
            lyrics = fh.read()
        a = align(args.audio, lyrics, language=args.language)
        lrc = lrc_text(a["lines"], args.title, args.artist, "", a.get("duration")) if a["lines"] else ""
        if args.out and lrc:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(lrc)
        print(json.dumps({**a, "lrc": lrc}, ensure_ascii=False))
        return
    import sqlite3
    c = sqlite3.connect("file:%s?mode=ro" % args.db, uri=True)
    c.row_factory = sqlite3.Row
    rows = [dict(r) for r in c.execute("SELECT * FROM tracks ORDER BY created")]
    if args.id:
        rows = [r for r in rows if r["id"] in args.id]
    si, sn = (int(x) for x in args.shard.split("/"))
    rows = rows[si::sn]
    for r in rows:
        base = os.path.join(args.tracks, r["user"], r["id"])
        if args.missing and (os.path.exists(base + ".lrc") or r.get("instrumental")) and _has_tags(base):
            continue
        if not (os.path.exists(base + ".flac") or os.path.exists(base + ".mp3")):
            print(json.dumps({"id": r["id"], "status": "no-audio"})); continue
        try:
            print(json.dumps(process(r, base, args.force, language=args.language or None),
                             ensure_ascii=False), flush=True)
        except Exception as e:
            print(json.dumps({"id": r["id"], "status": "error", "error": repr(e)[:300]}), flush=True)


if __name__ == "__main__":
    main()

