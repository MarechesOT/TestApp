import unittest
from pathlib import Path
from unittest.mock import patch

from ai_client import AIClientError, build_text_fallback_order, generate_text
from voice_engine import TranscribeWorker, build_voice_fallback_order


class AIFallbackTests(unittest.TestCase):
    def test_gemini_backs_up_groq_chat_and_review(self):
        order = build_text_fallback_order(
            {
                "text_provider": "groq",
                "groq_api_key": "groq-test-key",
                "gemini_api_key": "gemini-test-key",
            }
        )
        self.assertEqual(order[:2], ["groq", "gemini"])

    def test_gemini_backs_up_groq_voice(self):
        order = build_voice_fallback_order(
            "groq",
            {"groq_api_key": "groq-test-key", "gemini_api_key": "gemini-test-key"},
        )
        self.assertEqual(order[:2], ["groq", "gemini"])

    def test_unconfigured_gemini_is_not_used_as_backup(self):
        text_order = build_text_fallback_order(
            {"text_provider": "groq", "groq_api_key": "groq-test-key"}
        )
        voice_order = build_voice_fallback_order(
            "groq", {"groq_api_key": "groq-test-key"}
        )
        self.assertNotIn("gemini", text_order)
        self.assertNotIn("gemini", voice_order)

    def test_chat_and_review_generation_retries_with_gemini(self):
        config = {
            "text_provider": "groq",
            "groq_api_key": "groq-test-key",
            "gemini_api_key": "gemini-test-key",
            "groq_chat_model": "test-groq-model",
            "gemini_model": "test-gemini-model",
        }
        with (
            patch("ai_client.load_config", return_value=config),
            patch("ai_client._groq_chat", side_effect=AIClientError("service unavailable")),
            patch("ai_client._gemini_generate", return_value="Gemini backup result") as gemini,
        ):
            result = generate_text(prompt="review", json_mode=True)

        self.assertEqual(result, "Gemini backup result")
        self.assertEqual(gemini.call_args.kwargs["model"], "test-gemini-model")

    def test_voice_transcription_retries_with_gemini(self):
        config = {
            "groq_api_key": "groq-test-key",
            "gemini_api_key": "gemini-test-key",
            "auto_replace_voice_text": False,
            "voice_punctuation_commands": False,
            "voice_two_pass_cleanup": False,
        }
        worker = TranscribeWorker(
            audio_path=Path("unused.wav"),
            engine="groq",
            language_hint="Hebrew/Aramaic (Ashkenazi)",
            whisper_model_size="base",
            cached_whisper_holder={},
        )
        results = []
        worker.finished_ok.connect(lambda raw, corrected, count: results.append((raw, corrected, count)))
        with (
            patch("voice_engine.load_config", return_value=config),
            patch("voice_engine.build_voice_prompt_hints", return_value=""),
            patch("voice_engine.transcribe_audio_with_groq", side_effect=RuntimeError("Groq down")),
            patch("voice_engine.transcribe_audio_with_gemini", return_value="נכרי"),
        ):
            worker.run()

        self.assertEqual(results, [("נכרי", "נכרי", 0)])
        self.assertEqual(worker.engine_used, "gemini")
        self.assertIn("backup", worker.fallback_note)


if __name__ == "__main__":
    unittest.main()
