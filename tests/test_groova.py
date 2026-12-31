"""Unit tests for the GroovaMusic render_audio backend, selection rules, and ACE fallback."""
from __future__ import annotations

import importlib.util
import pathlib
import tempfile
import unittest
from unittest import mock

_RW_PATH = pathlib.Path(__file__).resolve().parent.parent / "radio_worker.py"
_SPEC = importlib.util.spec_from_file_location("radio_worker_groova_under_test", _RW_PATH)
rw = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(rw)


class GroovaSelectionAndMapping(unittest.TestCase):
    def test_lora_always_forces_ace(self):
        with mock.patch.object(rw, "MUSIC_ENGINE", "groova"):
            eng, reason = rw.choose_music_engine({"caption": "rock", "lora": {"id": "abc"}})
            self.assertEqual((eng, reason), ("ace", "lora"))

    def test_default_engine_and_request_override(self):
        with mock.patch.object(rw, "MUSIC_ENGINE", "groova"), mock.patch.object(rw, "MUSIC_ENGINE_OVERRIDES_RAW", ""):
            self.assertEqual(rw.choose_music_engine({"caption": "pop"}), ("groova", "default"))
            self.assertEqual(rw.choose_music_engine({"caption": "pop", "engine": "ace"}), ("ace", "request"))

    def test_station_and_user_overrides(self):
        overrides = "st1=ace,alice=ace,alice:st2=groova"
        with mock.patch.object(rw, "MUSIC_ENGINE", "groova"), mock.patch.object(rw, "MUSIC_ENGINE_OVERRIDES_RAW", overrides):
            self.assertEqual(
                rw.choose_music_engine({"caption": "x", "meta": {"user": "bob", "spec": {"station_id": "st1"}}}),
                ("ace", "override:station"),
            )
            self.assertEqual(
                rw.choose_music_engine({"caption": "x", "meta": {"user": "alice", "spec": {"station_id": "st9"}}}),
                ("ace", "override:user"),
            )
            self.assertEqual(
                rw.choose_music_engine({"caption": "x", "meta": {"user": "alice", "spec": {"station_id": "st2"}}}),
                ("groova", "override:user:station"),
            )

    def test_max_len_mapping(self):
        with mock.patch.object(rw, "GROOVA_MIN_SECONDS", 90), \
             mock.patch.object(rw, "GROOVA_MAX_SECONDS", 240), \
             mock.patch.object(rw, "GROOVA_DEFAULT_SECONDS", 210):
            self.assertEqual(rw.groova_max_len(None), 1312)
            self.assertEqual(rw.groova_max_len(0), 1312)
            self.assertEqual(rw.groova_max_len(60), 562)
            self.assertEqual(rw.groova_max_len(120), 750)
            self.assertEqual(rw.groova_max_len(600), 1500)

    def test_instrumental_prompt_annotation(self):
        self.assertTrue(rw.groova_style_prompt("cinematic strings", "").startswith("Instrumental, no vocals."))
        self.assertEqual(rw.groova_style_prompt("instrumental jazz piano", ""), "instrumental jazz piano")
        self.assertEqual(rw.groova_style_prompt("upbeat pop", "[Verse 1]\nHello"), "upbeat pop")


class GroovaFallback(unittest.TestCase):
    def test_falls_back_to_ace_on_groova_failure(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td)
            fake_ace_res = {
                "job": "j1", "node": "n", "file": "/files/j1.flac", "gen_seconds": 10.0,
                "title": "Fallback", "seconds": 90.0, "plan": None, "seed": 1, "ace_id": "a1",
                "engine": "ACE Music V1 Flash",
            }
            with mock.patch.object(rw, "OUT", out_dir), \
                 mock.patch.object(rw, "MUSIC_ENGINE", "groova"), \
                 mock.patch.object(rw, "GROOVA_FALLBACK_ACE", True), \
                 mock.patch.object(rw, "contended", return_value=False), \
                 mock.patch.object(rw, "_generate_groova", side_effect=RuntimeError("CUDA out of memory")) as m_groova, \
                 mock.patch.object(rw, "unload_groova") as m_unload, \
                 mock.patch.object(rw, "_generate_ace", return_value=fake_ace_res) as m_ace:
                res = rw._generate({"caption": "upbeat pop", "lyrics": "[Verse 1]\nHi"}, job="j1")
                self.assertEqual(res["engine"], "ACE Music V1 Flash")
                m_groova.assert_called_once()
                m_unload.assert_called_once_with(restart_llm=False)
                m_ace.assert_called_once()

    def test_lora_bypasses_groova_and_uses_ace(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = pathlib.Path(td)
            fake_ace_res = {
                "job": "j2", "node": "n", "file": "/files/j2.flac", "gen_seconds": 10.0,
                "title": "LoRA", "seconds": 90.0, "plan": None, "seed": 1, "ace_id": "a2",
                "engine": "ACE Music V1 Flash",
            }
            with mock.patch.object(rw, "OUT", out_dir), \
                 mock.patch.object(rw, "MUSIC_ENGINE", "groova"), \
                 mock.patch.object(rw, "contended", return_value=False), \
                 mock.patch.object(rw.radio_lora, "parse_lora_request", return_value={"id": "cff90eb1bc484c80"}), \
                 mock.patch.object(rw, "_generate_groova") as m_groova, \
                 mock.patch.object(rw, "_generate_ace", return_value=fake_ace_res) as m_ace:
                res = rw._generate({"caption": "comedy rock", "lora": {"id": "cff90eb1bc484c80"}}, job="j2")
                self.assertEqual(res["engine"], "ACE Music V1 Flash")
                m_groova.assert_not_called()
                m_ace.assert_called_once()


if __name__ == "__main__":
    unittest.main()
