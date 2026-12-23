"""Lyrics-aligner unit tests: Unicode/CJK normalisation, similarity, language mapping. Stdlib only."""
import os
import pathlib
import sys
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import radio_lrc as lrc  # noqa: E402

_REAL_ALIGN = lrc.align


class NormWords(unittest.TestCase):
    def test_english_ascii_unchanged(self):
        self.assertEqual(lrc.norm_words("Hello, there's a light!"), ["hello", "theres", "a", "light"])

    def test_portuguese_accents_folded(self):
        self.assertEqual(lrc.norm_words("Coração, não há água"), ["coracao", "nao", "ha", "agua"])

    def test_spanish_accents_and_inverted_punct(self):
        self.assertEqual(lrc.norm_words("¿Dónde está la canción?"), ["donde", "esta", "la", "cancion"])

    def test_italian_accents_and_apostrophe(self):
        self.assertEqual(lrc.norm_words("Perché l'amore è così"), ["perche", "lamore", "e", "cosi"])

    def test_chinese_characters_are_tokens(self):
        self.assertEqual(lrc.norm_words("你好，世界！"), ["你", "好", "世", "界"])

    def test_mixed_latin_and_cjk(self):
        self.assertEqual(lrc.norm_words("Hello 你好 world"), ["hello", "你", "好", "world"])

    def test_traditional_chinese_kept(self):
        self.assertEqual(lrc.norm_words("我們的愛"), ["我", "們", "的", "愛"])

    def test_whisper_model_default_is_multilingual(self):
        self.assertEqual(os.environ.get("RADIO_LRC_MODEL", "small"), lrc.WHISPER_MODEL)
        if "RADIO_LRC_MODEL" not in os.environ:
            self.assertEqual(lrc.WHISPER_MODEL, "small")
            self.assertFalse(lrc.WHISPER_MODEL.endswith(".en"))


class Similarity(unittest.TestCase):
    def test_exact_match(self):
        self.assertEqual(lrc._sim("hello", "hello"), 1.0)
        self.assertEqual(lrc._sim("你", "你"), 1.0)

    def test_short_latin_tokens_need_exact_match(self):
        self.assertEqual(lrc._sim("a", "an"), 0.0)
        self.assertEqual(lrc._sim("de", "da"), 0.0)
        self.assertEqual(lrc._sim("eu", "eu"), 1.0)

    def test_cjk_single_char_mismatch_is_zero(self):
        self.assertEqual(lrc._sim("你", "好"), 0.0)
        self.assertEqual(lrc._sim("你", "hello"), 0.0)

    def test_folded_romance_words_fuzzy_match(self):
        a, b = lrc.norm_words("coração")[0], lrc.norm_words("coracao")[0]
        self.assertEqual(a, b)
        self.assertEqual(lrc._sim(a, b), 1.0)
        self.assertGreaterEqual(lrc._sim("cancion", "cansion"), 0.75)

    def test_longer_cjk_strings_can_fuzzy_match(self):
        self.assertGreaterEqual(lrc._sim("你好世界", "你好世"), 0.75)


class NeedlemanWunsch(unittest.TestCase):
    def test_english_alignment(self):
        self.assertEqual(lrc.nw(["hello", "there"], ["hello", "there"]), [0, 1])

    def test_cjk_single_character_exact_matches(self):
        lyric = lrc.norm_words("月亮代表我的心")
        heard = lrc.norm_words("月亮代表我的心")
        self.assertEqual(lyric, ["月", "亮", "代", "表", "我", "的", "心"])
        self.assertEqual(lrc.nw(lyric, heard), list(range(len(lyric))))

    def test_cjk_skips_unmatched_heard_chars(self):
        idx = lrc.nw(["你", "好"], ["啊", "你", "好", "呀"])
        self.assertEqual(idx, [1, 2])

    def test_portuguese_folded_lyrics_match_transcript(self):
        lyric = lrc.norm_words("meu coração dispara")
        heard = lrc.norm_words("meu coracao dispara")
        self.assertEqual(lrc.nw(lyric, heard), [0, 1, 2])

    def test_spanish_and_italian_lines(self):
        self.assertEqual(lrc.nw(lrc.norm_words("dónde está"), lrc.norm_words("donde esta")), [0, 1])
        self.assertEqual(lrc.nw(lrc.norm_words("perché no"), lrc.norm_words("perche no")), [0, 1])


class Language(unittest.TestCase):
    def test_normalize_codes_names_and_regions(self):
        self.assertEqual(lrc.normalize_language("EN"), "en")
        self.assertEqual(lrc.normalize_language("pt-BR"), "pt")
        self.assertEqual(lrc.normalize_language("zh_CN"), "zh")
        self.assertEqual(lrc.normalize_language("Portuguese"), "pt")
        self.assertEqual(lrc.normalize_language("español"), "es")
        self.assertEqual(lrc.normalize_language("italiano"), "it")
        self.assertEqual(lrc.normalize_language("Chinese"), "zh")
        self.assertEqual(lrc.normalize_language("cmn"), "zh")
        self.assertEqual(lrc.normalize_language("por"), "pt")

    def test_unset_means_auto_detect(self):
        for v in (None, "", "  ", "auto", "null"):
            self.assertIsNone(lrc.normalize_language(v), v)

    def test_unknown_two_letter_passthrough(self):
        self.assertEqual(lrc.normalize_language("nl"), "nl")

    def test_aeneas_mapping(self):
        self.assertEqual(lrc.aeneas_language("en"), "eng")
        self.assertEqual(lrc.aeneas_language("pt-BR"), "por")
        self.assertEqual(lrc.aeneas_language("es"), "spa")
        self.assertEqual(lrc.aeneas_language("it"), "ita")
        self.assertEqual(lrc.aeneas_language("zh-CN"), "cmn")
        self.assertEqual(lrc.aeneas_language("xx"), "eng")
        self.assertEqual(lrc.aeneas_language(None), "eng")
        self.assertEqual(lrc.aeneas_language(None, "月亮代表我的心"), "cmn")

    def test_id3_mapping(self):
        self.assertEqual(lrc.id3_language("pt"), "por")
        self.assertEqual(lrc.id3_language("zh"), "zho")
        self.assertEqual(lrc.id3_language(None), "eng")

    def test_cjk_token_timing_is_shorter(self):
        self.assertEqual(lrc.token_seconds(["hello", "world"]), 0.35)
        self.assertEqual(lrc.token_seconds(["你", "好", "世", "界"]), 0.22)


class AlignWhisperMocked(unittest.TestCase):
    def test_cjk_line_alignment_uses_character_tokens(self):
        lines = ["月亮代表我的心", "你问我爱你有多深"]
        heard = []
        t = 1.0
        for ch in lrc.norm_words("".join(lines)):
            heard.append((ch, t, t + 0.2))
            t += 0.25

        def fake_transcribe(audio, prompt, cond=False, language=None):
            self.assertEqual(language, "zh")
            return heard, "zh"

        with mock.patch.object(lrc, "transcribe", fake_transcribe):
            out, cov, detected = lrc.align_whisper("x", lines, duration=20.0, language="zh")
        self.assertEqual(detected, "zh")
        self.assertEqual(cov, 1.0)
        sung = [text for _, text in out if text]
        self.assertEqual(sung, lines)
        self.assertLess(out[0][0], out[1][0])

    def test_romance_alignment_matches_folded_accents(self):
        lines = ["meu coração dispara", "não há mais nada"]
        words = []
        t = 0.5
        for w in lrc.norm_words("meu coracao dispara nao ha mais nada"):
            words.append((w, t, t + 0.3))
            t += 0.35

        def fake_transcribe(audio, prompt, cond=False, language=None):
            self.assertEqual(language, "pt")
            return words, "pt"

        with mock.patch.object(lrc, "transcribe", fake_transcribe):
            out, cov, detected = lrc.align_whisper("x", lines, duration=12.0, language="pt")
        self.assertEqual(detected, "pt")
        self.assertGreaterEqual(cov, 0.99)
        self.assertEqual([text for _, text in out if text], lines)

    def test_align_passes_none_language_for_autodetect(self):
        seen = {}

        def fake_whisper(audio, lines, duration, cond=False, language=None):
            seen["language"] = language
            return [(0.5, lines[0])], 1.0, "es"

        with mock.patch.object(lrc, "align_whisper", fake_whisper), \
             mock.patch.object(lrc, "probe_duration", lambda audio: 8.0):
            res = _REAL_ALIGN("x", "hola mundo", language="")
        self.assertIsNone(seen["language"])
        self.assertEqual(res["language"], "es")
        self.assertEqual(res["lines"][0][1], "hola mundo")


if __name__ == "__main__":
    unittest.main()
