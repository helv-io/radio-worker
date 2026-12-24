"""LoRA upload, training, health, and generate pass-through. Stdlib + ffmpeg; trainer is a stub."""
import io
import json
import os
import pathlib
import shutil
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from unittest import mock

import tests.test_worker  # noqa: F401  — load the worker with the protocol-test env first
import radio_lora
import radio_worker as w

TOKEN = "test-token-123"


def _wav(path: pathlib.Path, seconds: float = 2.0, title: str = "Track"):
    import math
    import struct
    import wave
    rate = 8000
    n = int(rate * seconds)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
                                for i in range(n)))
    # Sidecar tags are not required: captions fall back to the file stem.


def _zip_bytes(files: dict[str, pathlib.Path]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, src in files.items():
            zf.write(src, name)
    return buf.getvalue()


class LoraWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from http.server import ThreadingHTTPServer
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), w.Handler)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.lora = self.tmp / "radio-lora"
        self.lora.mkdir()
        script = self.lora / "train_house_lora.sh"
        script.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "DATASET=''; NAME=''; TARGET=lm\n"
            "while [[ $# -gt 0 ]]; do\n"
            "  case \"$1\" in\n"
            "    --dataset) DATASET=\"$2\"; shift 2 ;;\n"
            "    --name) NAME=\"$2\"; shift 2 ;;\n"
            "    --target) TARGET=\"$2\"; shift 2 ;;\n"
            "    --trigger|--scale) shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            "ROOT=\"${RADIO_LORA_DIR:?}\"\n"
            "mkdir -p \"$ROOT/output/$NAME\" \"$ROOT/runs/${NAME}-run\"\n"
            "echo scratch > \"$ROOT/runs/${NAME}-run/tmp\"\n"
            "n=$(find \"$DATASET\" -name '*.json' | wc -l)\n"
            "echo \"captions $n\"\n"
            "if [[ \"$TARGET\" == lm || \"$TARGET\" == both ]]; then\n"
            "  echo lm-weights > \"$ROOT/output/$NAME/${NAME}-lm.safetensors\"\n"
            "fi\n"
            "if [[ \"$TARGET\" == dit || \"$TARGET\" == both ]]; then\n"
            "  echo dit-weights > \"$ROOT/output/$NAME/${NAME}-dit-acemusic.safetensors\"\n"
            "fi\n"
            "echo \"load: acemusic service start --lora $ROOT/output/$NAME/${NAME}-lm.safetensors\"\n"
        )
        script.chmod(0o755)
        self._old_dir = os.environ.get("RADIO_LORA_DIR")
        os.environ["RADIO_LORA_DIR"] = str(self.lora)
        self._limits = (radio_lora.MIN_TRACKS, radio_lora.MAX_TRACKS, radio_lora.MIN_DURATION,
                        radio_lora.MAX_DURATION)
        radio_lora.MIN_TRACKS = 2
        radio_lora.MAX_TRACKS = 60
        radio_lora.MIN_DURATION = 1.0
        radio_lora.MAX_DURATION = 600.0
        self.audio = self.tmp / "audio"
        self.audio.mkdir()
        _wav(self.audio / "one.wav", title="One")
        _wav(self.audio / "two.wav", title="Two")

    def tearDown(self):
        radio_lora.MIN_TRACKS, radio_lora.MAX_TRACKS, radio_lora.MIN_DURATION, radio_lora.MAX_DURATION = self._limits
        if self._old_dir is None:
            os.environ.pop("RADIO_LORA_DIR", None)
        else:
            os.environ["RADIO_LORA_DIR"] = self._old_dir
        shutil.rmtree(self.tmp, ignore_errors=True)
        w.state["active_lora"] = None
        w.state["ace_lora_known"] = False
        w.state["phase"] = "idle"
        w.train_busy.clear()

    def call(self, method, path, body=None, token=TOKEN, raw=None, content_type="application/json"):
        if raw is not None:
            data = raw
        elif body is not None:
            data = json.dumps(body).encode()
        else:
            data = None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        if data is not None:
            req.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                payload = r.read()
                return r.status, (json.loads(payload) if r.headers.get("Content-Type") == "application/json" else payload)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def _upload(self, blob: bytes, filename="set.zip", target="lm"):
        code, init = self.call("POST", "/lora/upload/init", {
            "user": "ada", "name": "Night jazz", "target": target, "style_hint": "late night jazz trio",
            "trigger": "adajazz", "lm_scale": 0.9, "dit_scale": 1.0, "filename": filename,
            "expected_size": len(blob),
        })
        self.assertEqual(code, 200, init)
        uid = init["upload_id"]
        mid = max(1, len(blob) // 2)
        for i, chunk in enumerate((blob[:mid], blob[mid:])):
            if not chunk:
                continue
            code, r = self.call("PUT", f"/lora/upload/{uid}/chunk/{i}", raw=chunk,
                                content_type="application/octet-stream")
            self.assertEqual(code, 200, r)
        return uid

    def _wait(self, job_id, timeout=20):
        end = time.time() + timeout
        last = None
        while time.time() < end:
            code, last = self.call("GET", f"/lora/jobs/{job_id}")
            self.assertEqual(code, 200, last)
            if last["status"] in ("done", "error"):
                return last
            time.sleep(0.1)
        self.fail(f"job {job_id} still {last}")

    def test_health_lora_fields_and_capability(self):
        code, h = self.call("GET", "/health", token=None)
        self.assertEqual(code, 200)
        self.assertIn("active_lora", h)
        self.assertIsNone(h["active_lora"])
        self.assertIn(h["phase"], ("idle", "composing", "rendering", "training"))
        self.assertIn("train_lora", h["capabilities"])
        code, caps = self.call("GET", "/capabilities", token=None)
        self.assertIn("train_lora", caps["capabilities"])

    def test_health_hides_train_lora_without_script(self):
        (self.lora / "train_house_lora.sh").unlink()
        code, h = self.call("GET", "/health", token=None)
        self.assertEqual(code, 200)
        self.assertNotIn("train_lora", h["capabilities"])
        self.assertEqual(self.call("POST", "/lora/upload/init", {
            "user": "ada", "name": "x", "target": "lm", "style_hint": "y",
            "filename": "a.zip", "expected_size": 10,
        })[0], 404)

    def test_train_zip_and_delete(self):
        blob = _zip_bytes({"one.wav": self.audio / "one.wav", "two.wav": self.audio / "two.wav"})
        uid = self._upload(blob)
        code, committed = self.call("POST", f"/lora/upload/{uid}/commit", {})
        self.assertEqual(code, 200, committed)
        self.assertIn("job_id", committed)
        self.assertIn("lora_id", committed)
        rec = self._wait(committed["job_id"])
        self.assertEqual(rec["status"], "done", rec)
        self.assertEqual(rec["lora_id"], committed["lora_id"])
        self.assertTrue(rec["has_lm"])
        self.assertFalse(rec["has_dit"])
        out = self.lora / "output" / "ada" / committed["lora_id"]
        self.assertTrue((out / f"{committed['lora_id']}-lm.safetensors").is_file())
        self.assertTrue((out / "train.log").is_file())
        self.assertFalse((self.lora / "staging" / committed["job_id"]).exists())
        self.assertFalse(any((self.lora / "runs").glob(f"{committed['lora_id']}-*")))
        # captions were written into the staging dir the trainer saw; trainer counted them
        self.assertIn("captions 2", (out / "train.log").read_text())
        code, gone = self.call("DELETE", f"/lora/ada/{committed['lora_id']}")
        self.assertEqual(code, 200, gone)
        self.assertFalse(out.exists())

    def test_train_tar_gz(self):
        tar_path = self.tmp / "set.tgz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(self.audio / "one.wav", arcname="one.wav")
            tf.add(self.audio / "two.wav", arcname="album/two.wav")
        uid = self._upload(tar_path.read_bytes(), filename="set.tgz", target="both")
        code, committed = self.call("POST", f"/lora/upload/{uid}/commit", {})
        self.assertEqual(code, 200, committed)
        rec = self._wait(committed["job_id"])
        self.assertEqual(rec["status"], "done", rec)
        self.assertTrue(rec["has_lm"] and rec["has_dit"])

    def test_zip_slip_rejected(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../evil.wav", b"RIFF" + b"\0" * 100)
            zf.write(self.audio / "one.wav", "one.wav")
        uid = self._upload(buf.getvalue())
        code, committed = self.call("POST", f"/lora/upload/{uid}/commit", {})
        self.assertEqual(code, 200, committed)
        rec = self._wait(committed["job_id"])
        self.assertEqual(rec["status"], "error")
        self.assertIn("traversal", rec.get("message", "").lower())

    def test_symlink_and_nested_archive_rejected(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            info = zipfile.ZipInfo("link.wav")
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            zf.writestr(info, "one.wav")
        uid = self._upload(buf.getvalue())
        _, committed = self.call("POST", f"/lora/upload/{uid}/commit", {})
        rec = self._wait(committed["job_id"])
        self.assertEqual(rec["status"], "error")
        self.assertIn("symlink", rec.get("message", "").lower())

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.write(self.audio / "one.wav", "one.wav")
            zf.writestr("nested.zip", b"PK\x03\x04" + b"\0" * 20)
        uid = self._upload(buf.getvalue())
        _, committed = self.call("POST", f"/lora/upload/{uid}/commit", {})
        rec = self._wait(committed["job_id"])
        self.assertEqual(rec["status"], "error")
        self.assertIn("nested", rec.get("message", "").lower())

    def test_chunk_auth_and_missing_upload(self):
        self.assertEqual(self.call("PUT", "/lora/upload/abc/chunk/0", raw=b"xx", token=None,
                                   content_type="application/octet-stream")[0], 401)
        self.assertEqual(self.call("PUT", "/lora/upload/deadbeef/chunk/0", raw=b"xx",
                                   content_type="application/octet-stream")[0], 404)

    def test_ensure_ace_reuses_and_restarts_on_lora_change(self):
        user, lora_id = "ada", "abcd1234abcd1234"
        dest = self.lora / "output" / user / lora_id
        dest.mkdir(parents=True)
        (dest / f"{lora_id}-lm.safetensors").write_bytes(b"lm")
        starts = []

        def fake_run(argv, timeout=60, **kw):
            starts.append(list(argv))
            class R:
                returncode = 0
                stdout = ""
                stderr = ""
            return R()

        loaded = {"v": False}

        def fake_loaded():
            return loaded["v"]

        def fake_unload(restart_llm=True):
            loaded["v"] = False
            w.state["active_lora"] = None
            w.state["ace_lora_known"] = True
            w.state["phase"] = "idle"
            starts.append(["unload", restart_llm])

        with mock.patch.object(w, "ace_loaded", fake_loaded), \
             mock.patch.object(w, "contended", lambda: False), \
             mock.patch.object(w, "run", fake_run), \
             mock.patch.object(w, "unload_ace", fake_unload), \
             mock.patch.object(w, "patch_fp16", lambda: None), \
             mock.patch.object(w, "patch_lm_share", lambda: None), \
             mock.patch.object(w, "stop_inkling", lambda: None):
            def start_and_mark(argv, timeout=60, **kw):
                loaded["v"] = True
                return fake_run(argv, timeout, **kw)
            with mock.patch.object(w, "run", start_and_mark):
                w.state["ace_lora_known"] = False
                w.ensure_ace(None)
                self.assertEqual(len([s for s in starts if s and s[0] != "unload"]), 1)
                n = len(starts)
                w.ensure_ace(None)   # unchanged: reuse
                self.assertEqual(len(starts), n)
                w.ensure_ace({"id": lora_id, "user": user, "lm_scale": 0.9, "dit_scale": 1.0, "use_dit": False})
                self.assertTrue(any(s == ["unload", False] for s in starts))
                start_lora = [s for s in starts if s and s[0] != "unload"][-1]
                self.assertIn("--lora", start_lora)
                self.assertIn("--lora-scale", start_lora)
                self.assertNotIn("--dit-lora", start_lora)
                n = len(starts)
                w.ensure_ace({"id": lora_id, "user": user, "lm_scale": 0.9, "use_dit": False})
                self.assertEqual(len(starts), n)  # same tuple: no restart
                self.assertEqual(w.health()["active_lora"], lora_id)

    def test_parse_lora_missing_files(self):
        with self.assertRaises(ValueError):
            radio_lora.parse_lora_request({"id": "missing", "user": "ada"})
        self.assertIsNone(radio_lora.parse_lora_request(None))

    def test_min_duration_default_matches_trainer(self):
        self.assertEqual(self._limits[2], 20.0)
        self.assertEqual(self._limits[3], 600.0)
        self.assertEqual(self._limits[0], 5)
        self.assertEqual(self._limits[1], 60)

    def test_short_track_rejected_before_training(self):
        radio_lora.MIN_DURATION = 20.0
        short = self.audio / "short.wav"
        ok = self.audio / "ok.wav"
        _wav(short, seconds=15.0, title="Short")
        _wav(ok, seconds=21.0, title="Ok")
        blob = _zip_bytes({"short.wav": short, "ok.wav": ok})
        uid = self._upload(blob)
        code, committed = self.call("POST", f"/lora/upload/{uid}/commit", {})
        self.assertEqual(code, 200, committed)
        rec = self._wait(committed["job_id"])
        self.assertEqual(rec["status"], "error", rec)
        msg = rec.get("message", "")
        self.assertIn("Too short", msg)
        self.assertIn("at least 20 seconds", msg)
        self.assertIn("short.wav", msg)
        self.assertFalse((self.lora / "output" / "ada" / committed["lora_id"]).exists())


if __name__ == "__main__":
    unittest.main()
