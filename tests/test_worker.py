"""Capability-worker protocol tests. Stdlib only: the torch models are replaced by fakes."""
import base64
import json
import os
import pathlib
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.update({
    "RADIO_WORKER_CAPABILITIES": "align_lyrics, render_art, embed, teleport",
    "RADIO_WORKER_TOKEN": "test-token-123",
    "RADIO_WORKER_OUT": tempfile.mkdtemp(),
    "RADIO_ART_ENGINE": "diffusers",
    "RADIO_LRC_INPROCESS": "1",
    "RADIO_NODE": "testnode",
})

# Fake torch layer: radio_ml is imported lazily by the worker, so a module in sys.modules stands in for it.
fake_ml = types.ModuleType("radio_ml")
fake_ml.art_lock = threading.Lock()
fake_ml.art_available = lambda: True
fake_ml.idle_tick = lambda: None


def _paint(prompt, seed, out, size=None, steps=None):
    out.write_bytes(b"\x89PNG" + b"0" * 2000)
    return {"seconds": 0.1, "backend": "gpu+model-offload", "seed": seed, "prompt": prompt, "size": size or 512,
            "steps": steps or 1, "engine": "SDXL-Turbo fp16 (diffusers)"}


fake_ml.paint = _paint
fake_ml.embed = lambda texts: {"model": "fake-bge", "dim": 3, "vectors": [[1.0, 0.0, 0.0] for _ in texts]}
sys.modules["radio_ml"] = fake_ml

import radio_lrc  # noqa: E402
import radio_worker as w  # noqa: E402

_align_calls = []
_real_align = radio_lrc.align


def _fake_align(audio, lyrics, duration=None, language=None):
    _align_calls.append({"language": language, "lyrics": lyrics})
    if any("\u4e00" <= ch <= "\u9fff" for ch in lyrics):
        lines = [(1.0, "月亮代表我的心"), (3.5, "你问我爱你有多深")]
    elif "coração" in lyrics or "coracao" in lyrics:
        lines = [(1.0, "meu coração dispara"), (3.5, "não há mais nada")]
    else:
        lines = [(1.0, "hello there"), (3.5, "goodbye")]
    return {"lines": lines, "aligner": "fake", "coverage": 1.0, "seconds": 0.0, "duration": 10.0,
            "language": radio_lrc.normalize_language(language)}


class WorkerProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from http.server import ThreadingHTTPServer
        radio_lrc.align = _fake_align
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), w.Handler)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        radio_lrc.align = _real_align

    def call(self, method, path, body=None, token="test-token-123"):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if r.headers.get("Content-Type") == "application/json" else raw)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_parse_caps(self):
        self.assertEqual(w.CAPS, {"align_lyrics", "render_art", "embed"})   # "teleport" ignored
        self.assertEqual(w.parse_caps(None, True), {"compose", "render_audio", "render_art", "align_lyrics"})
        self.assertEqual(w.parse_caps("", False), {"render_audio", "render_art", "align_lyrics"})
        self.assertEqual(w.parse_caps("compose;render_audio", True), {"compose", "render_audio"})
        self.assertFalse(w.GPU_SWAP)

    def test_capabilities_is_public(self):
        code, caps = self.call("GET", "/capabilities", token=None)
        self.assertEqual(code, 200)
        self.assertEqual(caps["capabilities"], ["align_lyrics", "embed", "render_art"])
        self.assertEqual(caps["protocol"], 1)
        self.assertEqual(caps["node"], "testnode")
        self.assertIn("host", caps)
        self.assertIn("render_art", caps["engines"])
        self.assertTrue(caps["ready"]["render_art"])

    def test_health_advertises(self):
        code, h = self.call("GET", "/health", token=None)
        self.assertEqual(code, 200)
        self.assertEqual(h["capabilities"], ["align_lyrics", "embed", "render_art"])
        self.assertFalse(h["contended"])
        self.assertNotIn("llm", h)
        self.assertFalse(h["ace_loaded"])

    def test_auth(self):
        self.assertEqual(self.call("POST", "/embed", {"texts": ["x"]}, token=None)[0], 401)
        self.assertEqual(self.call("POST", "/embed", {"texts": ["x"]}, token="wrong")[0], 401)

    def test_missing_capabilities_are_404(self):
        for path in ("/compose", "/generate"):
            code, body = self.call("POST", path, {"messages": [], "caption": "x"})
            self.assertEqual(code, 404, path)
            self.assertIn("capability", body["error"])

    def test_embed(self):
        code, r = self.call("POST", "/embed", {"texts": ["Jazz music", "Cozy mood"]})
        self.assertEqual(code, 200)
        self.assertEqual(r["dim"], 3)
        self.assertEqual(len(r["vectors"]), 2)
        self.assertEqual(self.call("POST", "/embed", {"texts": []})[0], 400)

    def test_art(self):
        code, r = self.call("POST", "/art", {"prompt": "a lighthouse at dusk", "seed": 7})
        self.assertEqual(code, 200, r)
        self.assertTrue(r["file"].startswith("/files/") and r["file"].endswith(".png"))
        self.assertEqual(r["engine"], "SDXL-Turbo fp16 (diffusers)")
        code, png = self.call("GET", r["file"])
        self.assertEqual(code, 200)
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertEqual(self.call("DELETE", r["file"])[0], 200)
        self.assertEqual(self.call("POST", "/art", {"prompt": ""})[0], 400)
        # the orchestrator's dials: size (a multiple of 64, 256-1024) and steps (1-12) per request; nothing asked = the engine's own
        self.assertEqual((r["size"], r["steps"]), (512, 1))
        code, r = self.call("POST", "/art", {"prompt": "a lighthouse", "seed": 1, "size": 500, "steps": 99})
        self.assertEqual((code, r["size"], r["steps"]), (200, 512, 12))
        code, r = self.call("POST", "/art", {"prompt": "a lighthouse", "seed": 1, "size": 5000, "steps": "x"})
        self.assertEqual(code, 400)
        self.assertEqual(w.art_dim(None, 768), 768)
        self.assertEqual((w.art_dim(100, 768), w.art_dim(5000, 768), w.art_dim("junk", 768)), (256, 1024, 768))

    def test_align(self):
        audio = base64.b64encode(b"fLaC" + b"\0" * 4000).decode()
        code, r = self.call("POST", "/align", {"lyrics": "[Verse 1]\nhello there\n\n[Outro]\ngoodbye",
                                               "audio_b64": audio, "title": "T", "artist": "ada"})
        self.assertEqual(code, 200, r)
        self.assertIn("[00:01.00] hello there", r["text"])
        self.assertIn("[ti:T]", r["text"])
        self.assertEqual(r["node"], "testnode")
        self.assertNotIn("file", r)
        self.assertEqual(list(pathlib.Path(os.environ["RADIO_WORKER_OUT"]).glob("align-*")), [])
        self.assertEqual(self.call("POST", "/align", {"lyrics": "x", "audio_b64": "!!"})[0], 400)
        self.assertEqual(self.call("POST", "/align", {"lyrics": "", "audio_b64": audio})[0], 400)
        # omitted language stays backward compatible (auto-detect: the fake sees None)
        self.assertIsNone(_align_calls[-1]["language"])

    def test_align_optional_language(self):
        audio = base64.b64encode(b"fLaC" + b"\0" * 4000).decode()
        _align_calls.clear()
        code, r = self.call("POST", "/align", {"lyrics": "meu coração dispara\nnão há mais nada",
                                               "audio_b64": audio, "language": "pt-BR", "title": "BR"})
        self.assertEqual(code, 200, r)
        self.assertEqual(_align_calls[-1]["language"], "pt-BR")
        self.assertIn("meu coração dispara", r["text"])
        self.assertIn("[ti:BR]", r["text"])
        code, r = self.call("POST", "/align", {"lyrics": "月亮代表我的心\n你问我爱你有多深",
                                               "audio_b64": audio, "language": "zh-CN"})
        self.assertEqual(code, 200, r)
        self.assertEqual(_align_calls[-1]["language"], "zh-CN")
        self.assertIn("月亮代表我的心", r["text"])
        for lang in (None, "", "Spanish", "it"):
            body = {"lyrics": "hola\nmundo", "audio_b64": audio}
            if lang is not None:
                body["language"] = lang
            code, r = self.call("POST", "/align", body)
            self.assertEqual(code, 200, r)
            self.assertEqual(_align_calls[-1]["language"], lang)


    def test_sdcpp_split_model_and_png_check(self):
        orig = (w.ART_DIFFUSION_MODEL, w.ART_VAE, w.ART_LLM, w.ART_SAMPLER, w.ART_CFG, w.ART_ATTN, w.ART_LABEL)
        try:
            w.ART_DIFFUSION_MODEL = "/m/dit.gguf"
            w.ART_VAE = "/m/ae.safetensors"
            w.ART_LLM = "/m/qwen.gguf"
            w.ART_SAMPLER = "euler"
            w.ART_CFG = "1.0"
            w.ART_ATTN = "off,diffusion=flash"
            w.ART_LABEL = "Z-Image-Turbo Q8_0 (stable-diffusion.cpp)"
            gpu_argv = w.sdcpp_argv("sunset", 42, pathlib.Path("/tmp/x.png"), 1024, 8, "gpu")
            self.assertIn("--diffusion-model", gpu_argv)
            self.assertIn("--vae", gpu_argv)
            self.assertIn("--llm", gpu_argv)
            self.assertIn("--attn-type", gpu_argv)
            self.assertNotIn("-m", gpu_argv)
            cpu_argv = w.sdcpp_argv("sunset", 42, pathlib.Path("/tmp/x.png"), 1024, 8, "cpu")
            self.assertIn("--backend", cpu_argv)
            self.assertNotIn("--attn-type", cpu_argv)
            self.assertEqual(w.art_engine_label(), "Z-Image-Turbo Q8_0 (stable-diffusion.cpp)")
            good = pathlib.Path(os.environ["RADIO_WORKER_OUT"]) / "good.png"
            good.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 1200 + b"IEND\xaeB`\x82")
            self.assertTrue(w._valid_png(good))
            bad = pathlib.Path(os.environ["RADIO_WORKER_OUT"]) / "bad.png"
            bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 1200)
            self.assertFalse(w._valid_png(bad))
        finally:
            (w.ART_DIFFUSION_MODEL, w.ART_VAE, w.ART_LLM, w.ART_SAMPLER, w.ART_CFG, w.ART_ATTN, w.ART_LABEL) = orig


if __name__ == "__main__":
    unittest.main()
