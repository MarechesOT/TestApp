from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import urllib.error
import urllib.request
import webbrowser
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "preferences.sqlite3"
HOST = "127.0.0.1"
PORT = int(os.environ.get("TESTAPP_PORT", "8765"))
MAX_AUDIO_BYTES = 24 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_AUDIO_BYTES * 2 + 100_000


def connect_db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS spelling_preferences (
            heard TEXT PRIMARY KEY,
            preferred TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    return conn


@contextmanager
def db_connection() -> Iterator[sqlite3.Connection]:
    conn = connect_db()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def get_preferences() -> list[dict[str, str]]:
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT heard, preferred FROM spelling_preferences ORDER BY heard COLLATE NOCASE"
        ).fetchall()
    return [dict(row) for row in rows]


def save_preference(heard: str, preferred: str) -> None:
    heard = " ".join(heard.split()).strip()
    preferred = " ".join(preferred.split()).strip()
    if not heard or not preferred:
        raise ValueError("Enter both the spelling heard and the preferred spelling.")
    if len(heard) > 100 or len(preferred) > 100:
        raise ValueError("Each spelling must be 100 characters or fewer.")
    if heard == preferred:
        raise ValueError("The two spellings are identical.")
    with db_connection() as conn:
        conn.execute(
            """
            INSERT INTO spelling_preferences (heard, preferred, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(heard) DO UPDATE SET
                preferred = excluded.preferred,
                updated_at = CURRENT_TIMESTAMP
            """,
            (heard, preferred),
        )


def forget_preference(heard: str) -> None:
    with db_connection() as conn:
        conn.execute("DELETE FROM spelling_preferences WHERE heard = ?", (heard,))


def apply_preferences(text: str, preferences: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
    updated = text
    applied: list[dict[str, str]] = []
    for item in sorted(preferences, key=lambda x: len(x["heard"]), reverse=True):
        heard = item["heard"]
        pattern = re.compile(
            r"(?<![\w\u0590-\u05FF])" + re.escape(heard) + r"(?![\w\u0590-\u05FF])",
            re.IGNORECASE,
        )
        updated, count = pattern.subn(lambda _match: item["preferred"], updated)
        if count:
            applied.append({"heard": heard, "preferred": item["preferred"], "count": str(count)})
    return updated, applied


def transcribe_with_groq(
    audio: bytes,
    filename: str,
    api_key: str,
    language: str = "he",
) -> str:
    if not api_key.strip():
        raise ValueError("Paste a Groq API key to use transcription. The key is not saved.")
    if not audio:
        raise ValueError("The audio recording is empty.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise ValueError("Audio is over 24 MB. Please record a shorter clip or upload a smaller file.")
    if language not in {"he", "yi", "en", "auto"}:
        raise ValueError("Choose Hebrew/Aramaic, Yiddish, English, or automatic language detection.")

    preferences = get_preferences()
    terms = [f'{item["preferred"]} (preferred spelling)' for item in preferences]
    prompt = (
        "Transcribe the speech faithfully. Write Hebrew and Aramaic words in Hebrew letters, "
        "not transliteration. Do not translate, paraphrase, or add words. Keep spoken English "
        "in Latin letters."
    )
    if terms:
        prompt += " User-confirmed preferred spellings: " + ", ".join(terms[:20])
    prompt = prompt[:850]

    boundary = "----TestAppBoundary7MA4YWxkTrZu0gW"
    safe_filename = Path(filename).name.replace('"', "")
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-large-v3\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n{prompt}\r\n".encode(
            "utf-8"
        ),
    ]
    if language != "auto":
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{language}\r\n".encode()
        )
    parts.extend(
        [
            (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                f"filename=\"{safe_filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            ).encode("utf-8"),
            audio,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=b"".join(parts),
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "TestAppVoiceDraft/0.1",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload: Any = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Transcription provider returned HTTP {exc.code}: {body[:700]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach the transcription provider: {exc.reason}") from exc

    text = str(payload.get("text", "")).strip() if isinstance(payload, dict) else ""
    if not text:
        raise RuntimeError("The transcription provider returned an empty transcript.")
    return text


class Handler(BaseHTTPRequestHandler):
    server_version = "TestAppPrototype/0.1"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_REQUEST_BYTES:
            raise ValueError("Request is too large.")
        raw = self.rfile.read(length)
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object.")
        return value

    def do_GET(self) -> None:
        if self.path == "/api/preferences":
            self.send_json(200, {"preferences": get_preferences()})
            return
        if self.path in ("/", "/index.html"):
            page = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        self.send_json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        try:
            data = self.read_json()
            if self.path == "/api/preferences":
                save_preference(str(data.get("heard", "")), str(data.get("preferred", "")))
                self.send_json(200, {"preferences": get_preferences()})
                return
            if self.path == "/api/preferences/delete":
                forget_preference(str(data.get("heard", "")))
                self.send_json(200, {"preferences": get_preferences()})
                return
            if self.path == "/api/transcribe":
                audio = bytes.fromhex(str(data.get("audio_hex", "")))
                raw = transcribe_with_groq(
                    audio,
                    str(data.get("filename", "recording.webm")),
                    str(data.get("api_key", "")),
                    str(data.get("language", "he")),
                )
                corrected, applied = apply_preferences(raw, get_preferences())
                self.send_json(200, {"raw": raw, "text": corrected, "applied": applied})
                return
            self.send_json(404, {"error": "Not found."})
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": str(exc)})
        except Exception as exc:
            self.send_json(502, {"error": str(exc)})


def main() -> None:
    connect_db().close()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"TestApp prototype running at {url}")
    print("Press Ctrl+C to stop.")
    threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping TestApp.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
