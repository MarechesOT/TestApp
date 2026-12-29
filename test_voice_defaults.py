import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys

from ai_client import transcribe_audio_with_groq
from db import DEFAULT_CONFIG


class VoiceDefaultsTests(unittest.TestCase):
    def test_voice_defaults_prioritize_hebrew_and_large_v3(self):
        self.assertEqual(DEFAULT_CONFIG["voice_engine"], "groq")
        self.assertEqual(DEFAULT_CONFIG["groq_voice_model"], "whisper-large-v3")
        self.assertEqual(DEFAULT_CONFIG["voice_language"], "Hebrew/Aramaic (Ashkenazi)")
        self.assertTrue(DEFAULT_CONFIG["auto_replace_voice_text"])
        self.assertFalse(DEFAULT_CONFIG["voice_two_pass_cleanup"])

    def test_groq_request_uses_hebrew_language_and_faithful_transcription_prompt(self):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {"text": "נכרי"}

        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = Path(temp_dir) / "sample.wav"
            audio_path.write_bytes(b"test audio")

            post = Mock(return_value=response)
            requests_mock = SimpleNamespace(post=post)
            with patch.dict(sys.modules, {"requests": requests_mock}):
                transcript = transcribe_audio_with_groq(
                    audio_path,
                    language_hint="Hebrew/Aramaic (Ashkenazi)",
                    cfg={"groq_api_key": "test-key"},
                )

        self.assertEqual(transcript, "נכרי")
        request = post.call_args.kwargs
        self.assertEqual(request["data"]["model"], "whisper-large-v3")
        self.assertEqual(request["data"]["language"], "he")
        self.assertIn("Do not translate", request["data"]["prompt"])
        self.assertEqual(request["headers"]["User-Agent"], "MaarechesVoice/1.0")


if __name__ == "__main__":
    unittest.main()
