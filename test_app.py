import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app


class SpellingPreferenceTests(unittest.TestCase):
    def test_exact_hebrew_word_is_replaced_but_longer_word_is_not(self):
        fixed, applied = app.apply_preferences(
            "נחרי וגם נכרי",
            [{"heard": "נחרי", "preferred": "נכרי"}],
        )
        self.assertEqual(fixed, "נכרי וגם נכרי")
        self.assertEqual(applied[0]["count"], "1")

    def test_unlearned_words_are_never_rewritten(self):
        text = "טקסט עם מילה לא מוכרת"
        fixed, applied = app.apply_preferences(text, [])
        self.assertEqual(fixed, text)
        self.assertEqual(applied, [])

    def test_preference_persists_in_local_database(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "preferences.sqlite3"
            with patch.object(app, "DB_PATH", db_path):
                app.save_preference("נחרי", "נכרי")
                self.assertEqual(
                    app.get_preferences(),
                    [{"heard": "נחרי", "preferred": "נכרי"}],
                )
                app.forget_preference("נחרי")
                self.assertEqual(app.get_preferences(), [])

    def test_transcription_uses_hebrew_language_and_hebrew_script_prompt(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{"text":"\xd7\xa0\xd7\x9b\xd7\xa8\xd7\x99"}'

        with patch.object(app, "get_preferences", return_value=[]):
            with patch.object(app.urllib.request, "urlopen", return_value=FakeResponse()) as urlopen:
                text = app.transcribe_with_groq(b"audio", "clip.webm", "test-key", language="he")

        request = urlopen.call_args.args[0]
        body = request.data.decode("utf-8")
        self.assertEqual(text, "נכרי")
        self.assertIn("whisper-large-v3", body)
        self.assertIn('name="language"\r\n\r\nhe', body)
        self.assertIn("Hebrew letters, not transliteration", body)

    def test_local_http_preferences_endpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "preferences.sqlite3"
            with patch.object(app, "DB_PATH", db_path):
                server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}/api/preferences"
                    request = urllib.request.Request(
                        url,
                        data=json.dumps(
                            {"heard": "נחרי", "preferred": "נכרי"}
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(request) as response:
                        result = json.loads(response.read().decode("utf-8"))
                    self.assertEqual(
                        result["preferences"],
                        [{"heard": "נחרי", "preferred": "נכרי"}],
                    )
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
