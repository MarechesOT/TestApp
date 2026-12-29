"""Lightweight AI client supporting Google Gemini API free tier and offline Ollama.

Zero local RAM/VRAM overhead in online AI modes (ideal for 8 GB RAM / Intel Iris Xe
with 128 MB dedicated VRAM, 3.8 GB shared memory).
Includes:
- Text generation & style-matched chat
- Gemini audio transcription (Ashkenazi Hebrew/Aramaic/Yiddish/English)
- Gemini Vision OCR for high-accuracy Hebrew sefer PDF-to-EPUB conversion
- Natural-language Torah question -> ranked Sefaria/Chabad source references
"""

from __future__ import annotations

import json
import random
import time
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from db import load_config


class AIClientError(RuntimeError):
    """User-friendly error raised when an AI backend is unconfigured or unreachable."""


def _import_gemini():
    try:
        from google import genai
        from google.genai import types
        return genai, types
    except ImportError as exc:
        raise AIClientError(
            "The 'google-genai' package is not installed yet.\n"
            "Run: pip install google-genai"
        ) from exc



FALLBACK_GEMINI_MODEL = "gemini-3.5-flash-lite"
BACKUP_GEMINI_MODELS = (
    "gemini-3.5-flash",
    "gemini-3.0-flash",
    "gemini-3.5-flash-lite",
)
MAX_RETRIES_PER_MODEL = 3
BACKOFF_BASE_SECONDS = 2.0


def _is_retired_model_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return ("404" in msg or "not_found" in msg) and (
        "no longer available" in msg or "not found" in msg or "deprecated" in msg
    )


def _is_transient_overload_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503",
            "unavailable",
            "high demand",
            "overloaded",
            "temporarily unavailable",
            "429",
            "resource_exhausted",
            "rate limit",
            "too many requests",
        )
    )


AUDIO_MIME_TYPES: Dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def detect_audio_mime_type(audio_path: Path) -> str:
    return AUDIO_MIME_TYPES.get(audio_path.suffix.lower(), "audio/wav")


def is_fallback_worthy_error(exc: Exception) -> bool:
    """Return True for transient, rate-limit, server, timeout, or retired-model errors."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "500",
            "502",
            "503",
            "504",
            "timeout",
            "timed out",
            "unavailable",
            "high demand",
            "overloaded",
            "temporarily",
            "resource_exhausted",
            "rate limit",
            "too many requests",
            "could not reach",
            "connection",
            "not_found",
            "no longer available",
            "deprecated",
            "404",
        )
    )


def build_text_fallback_order(cfg: Dict[str, Any]) -> List[str]:
    """Return ordered provider cascade: primary -> backup online -> ollama."""
    primary = str(cfg.get("text_provider") or cfg.get("ai_backend") or "gemini").lower().strip()
    groq_key = str(cfg.get("groq_api_key", "")).strip()
    gemini_key = str(cfg.get("gemini_api_key", "")).strip()

    order: List[str] = []
    if primary == "groq":
        candidates = ["groq", "gemini", "ollama"]
    elif primary == "ollama":
        candidates = ["ollama", "groq", "gemini"]
    else:
        candidates = ["gemini", "groq", "ollama"]

    for cand in candidates:
        if cand == "groq" and not groq_key:
            continue
        if cand == "gemini" and not gemini_key:
            continue
        if cand not in order:
            order.append(cand)
    if not order:
        order.append(primary if primary in ("groq", "gemini", "ollama") else "gemini")
    return order


def _build_model_chain(selected_model: str) -> List[str]:
    """Deduplicated fallback chain starting with the user's selected model."""
    chain: List[str] = []
    for m in ((selected_model or FALLBACK_GEMINI_MODEL).strip(), *BACKUP_GEMINI_MODELS):
        if m and m not in chain:
            chain.append(m)
    return chain


def _generate_content_with_fallback(
    client,
    model: str,
    contents,
    config=None,
    task_label: str = "request",
):
    """Call Gemini with exponential backoff on 503/429 and automatic backup model fallback."""
    chain = _build_model_chain(model)
    last_exc: Optional[Exception] = None
    saw_overload = False
    first_was_retired = False

    for idx, candidate in enumerate(chain):
        kwargs = {"model": candidate, "contents": contents}
        if config is not None:
            kwargs["config"] = config

        for attempt in range(MAX_RETRIES_PER_MODEL):
            try:
                response = client.models.generate_content(**kwargs)
                if idx > 0 and first_was_retired:
                    try:
                        from db import save_config
                        cfg_now = load_config()
                        cfg_now["gemini_model"] = candidate
                        save_config(cfg_now)
                    except Exception:
                        pass
                return response
            except Exception as exc:
                last_exc = exc
                if _is_retired_model_error(exc):
                    if idx == 0:
                        first_was_retired = True
                    # Retired model: skip immediately to next backup model.
                    break
                if _is_transient_overload_error(exc):
                    saw_overload = True
                    if attempt < MAX_RETRIES_PER_MODEL - 1:
                        delay = (BACKOFF_BASE_SECONDS * (2 ** attempt)) + random.uniform(0.0, 0.6)
                        time.sleep(delay)
                        continue
                    # Exhausted retries for this model; try next backup model.
                    break
                # Non-transient error (e.g., invalid API key): fail immediately with clean error.
                raise AIClientError(f"Gemini {task_label} failed: {exc}") from exc

    if saw_overload:
        tried = ", ".join(chain)
        raise AIClientError(
            f"All online Gemini models ({tried}) are temporarily overloaded or rate-limited.\n\n"
            "Please wait a few seconds and try again, or switch Voice mode in Settings "
            "to offline CPU 'faster-whisper' (no internet or GPU required)."
        ) from last_exc

    raise AIClientError(
        f"Gemini {task_label} could not find an available model ({', '.join(chain)}). "
        "Please check your Gemini model name in Settings -> AI & API Keys."
    ) from last_exc


def _parse_json_loose(raw: str) -> Any:
    """Parse JSON even if wrapped in markdown code fences."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def generate_text(
    prompt: str,
    system_instruction: str = "",
    messages: Optional[List[Dict[str, str]]] = None,
    json_mode: bool = False,
    cfg: Optional[Dict] = None,
) -> str:
    """Generate a text reply with automatic cross-provider fallback (groq <-> gemini -> ollama)."""
    config = cfg if cfg is not None else load_config()
    groq_key = str(config.get("groq_api_key", "")).strip()
    gemini_key = str(config.get("gemini_api_key", "")).strip()
    order = build_text_fallback_order(config)

    errors: List[str] = []
    for idx, provider in enumerate(order):
        try:
            if provider == "ollama":
                return _ollama_chat(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    messages=messages,
                    json_mode=json_mode,
                    base_url=config.get("ollama_url", "http://localhost:11434"),
                    model=config.get("ollama_model", "qwen2.5:1.5b"),
                )
            if provider == "groq":
                return _groq_chat(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    messages=messages,
                    json_mode=json_mode,
                    api_key=groq_key,
                    model=str(config.get("groq_chat_model", "llama-3.3-70b-versatile")).strip(),
                )
            return _gemini_generate(
                prompt=prompt,
                system_instruction=system_instruction,
                messages=messages,
                json_mode=json_mode,
                api_key=gemini_key,
                model=str(config.get("gemini_model", "gemini-3.5-flash-lite")).strip(),
            )
        except AIClientError as exc:
            errors.append(f"{provider.title()}: {exc}")
            # If there is another provider to try and this looks fallback-worthy (or missing key), cascade!
            has_next = idx < len(order) - 1
            if has_next and (is_fallback_worthy_error(exc) or "no " in str(exc).lower() and "api key" in str(exc).lower()):
                continue
            if has_next and provider in ("groq", "gemini"):
                continue
            if len(errors) > 1:
                raise AIClientError("All configured AI providers failed:\n" + "\n".join(errors)) from exc
            raise
        except Exception as exc:
            errors.append(f"{provider.title()}: {exc}")
            if idx < len(order) - 1:
                continue
            raise AIClientError(f"All AI providers failed:\n" + "\n".join(errors)) from exc

    raise AIClientError(
        "All configured AI providers failed:\n" + "\n".join(errors)
    )

def _gemini_generate(
    prompt: str,
    system_instruction: str,
    messages: Optional[List[Dict[str, str]]],
    json_mode: bool,
    api_key: str,
    model: str,
) -> str:
    if not api_key:
        raise AIClientError(
            "No Gemini API key is configured.\n"
            "Open Settings -> AI & API Keys and paste your free key from Google AI Studio "
            "(https://aistudio.google.com/), or switch to Ollama Offline mode."
        )
    genai, types = _import_gemini()
    client = genai.Client(api_key=api_key)

    contents = []
    if messages:
        for m in messages:
            role = "model" if m.get("role") == "assistant" else "user"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=str(m.get("content", "")))],
                )
            )
    if prompt:
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
        )

    cfg_kwargs = {}
    if system_instruction:
        cfg_kwargs["system_instruction"] = system_instruction
    if json_mode:
        cfg_kwargs["response_mime_type"] = "application/json"

    try:
        response = _generate_content_with_fallback(
            client,
            model or FALLBACK_GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(**cfg_kwargs),
            task_label="request",
        )
    except AIClientError:
        raise
    except Exception as exc:
        raise AIClientError(f"Gemini API request failed: {exc}") from exc

    text = getattr(response, "text", None)
    if not text:
        raise AIClientError("Gemini returned an empty response.")
    return text.strip()


def _ollama_chat(
    prompt: str,
    system_instruction: str,
    messages: Optional[List[Dict[str, str]]],
    json_mode: bool,
    base_url: str,
    model: str,
) -> str:
    url = base_url.rstrip("/") + "/api/chat"
    chat_msgs: List[Dict[str, str]] = []
    if system_instruction:
        chat_msgs.append({"role": "system", "content": system_instruction})
    if messages:
        for m in messages:
            chat_msgs.append(
                {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
            )
    if prompt:
        chat_msgs.append({"role": "user", "content": prompt})

    payload: Dict = {
        "model": model or "qwen2.5:1.5b",
        "messages": chat_msgs,
        "stream": False,
        "options": {"num_ctx": 4096},
    }
    if json_mode:
        payload["format"] = "json"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise AIClientError(
            f"Could not connect to Ollama at {base_url}.\n"
            "Make sure Ollama is installed and running (e.g., `ollama run qwen2.5:1.5b`), "
            "or switch back to Gemini Online mode in Settings."
        ) from exc
    except Exception as exc:
        raise AIClientError(f"Ollama request failed: {exc}") from exc

    message = body.get("message", {})
    content = message.get("content", "")
    if not content:
        raise AIClientError("Ollama returned an empty response.")
    return str(content).strip()


def transcribe_audio_with_gemini(
    audio_path: Path,
    language_hint: str = "mixed",
    prompt_hints: str = "",
    cfg: Optional[Dict] = None,
) -> str:
    """Transcribe WAV audio using Gemini free-tier multimodal audio input."""
    config = cfg if cfg is not None else load_config()
    api_key = config.get("gemini_api_key", "").strip()
    model = config.get("gemini_model", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    if not api_key:
        raise AIClientError(
            "Gemini API key is required for online voice transcription.\n"
            "Add your free key in Settings -> AI & API Keys, or switch to offline faster-whisper."
        )

    genai, types = _import_gemini()
    audio_bytes = audio_path.read_bytes()

    instruction = (
        "You are an expert transcriber of Ashkenazi Hebrew, Talmudic Aramaic, Yiddish, and "
        "English Torah speech (Yeshiva / Chabad Chassidus terminology). "
        "Transcribe the spoken audio accurately into Hebrew script for Hebrew/Aramaic/Yiddish "
        "words and Latin script for English words. "
        f"Language hint: {language_hint}. "
        "Return ONLY the clean transcript text—no timestamps, no commentary, no quotation marks."
    )
    if prompt_hints.strip():
        instruction += "\n\nUse these learned words & corrections carefully:\n" + prompt_hints.strip()

    client = genai.Client(api_key=api_key)
    try:
        response = _generate_content_with_fallback(
            client,
            model,
            contents=[
                types.Part.from_text(text=instruction),
                types.Part.from_bytes(data=audio_bytes, mime_type=detect_audio_mime_type(audio_path)),
            ],
            task_label="audio transcription",
        )
    except AIClientError:
        raise
    except Exception as exc:
        raise AIClientError(f"Gemini audio transcription failed: {exc}") from exc

    text = getattr(response, "text", None)
    if not text:
        raise AIClientError("Gemini returned an empty transcript.")
    return text.strip()


def ocr_page_with_gemini_vision(
    png_bytes: bytes,
    page_num: int,
    learned_hints: str = "",
    cfg: Optional[Dict] = None,
) -> Dict[str, Any]:
    """High-accuracy Gemini Vision OCR for a single rendered Hebrew sefer PDF page.

    Preserves bold headings/words (<strong>), separates bottom-of-page ha'aros/footnotes
    into <aside class="footnote" epub:type="footnote">, proofreads Hebrew/Aramaic words
    so they make real sense in context, and returns uncertain_words for user review.
    """
    config = cfg if cfg is not None else load_config()
    api_key = config.get("gemini_api_key", "").strip()
    model = config.get("gemini_model", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    if not api_key:
        raise AIClientError(
            "Gemini API key is required for AI Vision OCR.\n"
            "Add your free key in Settings -> AI & API Keys, or switch to Fast Digital Text mode."
        )

    genai, types = _import_gemini()
    prompt = (
        f"You are an expert OCR proofreader specializing in Hebrew, Aramaic, Yiddish, and "
        f"Chabad Chassidus seforim (page {page_num}). "
        "Carefully transcribe EVERY word on this scanned/digital page image so the Hebrew/Aramaic "
        "actually reads accurately and makes sense in context.\n\n"
        "Rules:\n"
        "1. Preserve **bold** headings, dibur hamatchil, and bold words using <strong>...</strong> HTML tags.\n"
        "2. Separate bottom-of-page footnotes/ha'aros into `footnotes_html` as "
        '<aside class="footnote" epub:type="footnote"><p>...</p></aside> items.\n'
        "3. Keep proper RTL reading order (ignore page chrome/decorative borders).\n"
        "4. Fix obvious letter confusions (e.g., ד/ר, ה/ח/ת, ו/ז/ן, כ/ב, ס/ם) using Hebrew/Torah context.\n"
        "5. If ANY word is blurry, smudged, cut off, or genuinely uncertain, STILL give your best reading "
        "in the text AND list it inside `uncertain_words` with its short surrounding context and 2-3 suggestions.\n"
        "6. Return ONLY valid JSON with these exact keys:\n"
        '{\n'
        '  "body_html": "<p>...</p>",\n'
        '  "footnotes_html": "",\n'
        '  "plain_body": "...",\n'
        '  "plain_footnotes": "...",\n'
        '  "uncertain_words": [{"word": "...", "context": "...", "suggestions": ["...", "..."]}]\n'
        '}'
    )
    if learned_hints.strip():
        prompt += "\n\nUser-learned corrections & Torah vocabulary:\n" + learned_hints.strip()

    client = genai.Client(api_key=api_key)
    try:
        response = _generate_content_with_fallback(
            client,
            model,
            contents=[
                types.Part.from_text(text=prompt),
                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
            task_label=f"Vision OCR (page {page_num})",
        )
    except AIClientError:
        raise
    except Exception as exc:
        raise AIClientError(f"Gemini Vision OCR failed on page {page_num}: {exc}") from exc

    raw = getattr(response, "text", None) or ""
    if not raw.strip():
        raise AIClientError(f"Gemini Vision returned an empty OCR result for page {page_num}.")

    try:
        parsed = _parse_json_loose(raw)
    except Exception:
        # Safe fallback: wrap raw text cleanly
        plain = raw.strip()
        return {
            "body_html": f"<p>{plain}</p>",
            "footnotes_html": "",
            "plain_body": plain,
            "plain_footnotes": "",
            "uncertain_words": [],
        }

    uncertain = parsed.get("uncertain_words") or []
    clean_uncertain = []
    if isinstance(uncertain, list):
        for item in uncertain:
            if isinstance(item, dict) and str(item.get("word", "")).strip():
                clean_uncertain.append({
                    "word": str(item.get("word", "")).strip(),
                    "context": str(item.get("context", "")).strip(),
                    "suggestions": [str(s).strip() for s in (item.get("suggestions") or []) if str(s).strip()][:4],
                    "page_num": page_num,
                })

    return {
        "body_html": str(parsed.get("body_html", "")).strip(),
        "footnotes_html": str(parsed.get("footnotes_html", "")).strip(),
        "plain_body": str(parsed.get("plain_body", "")).strip(),
        "plain_footnotes": str(parsed.get("plain_footnotes", "")).strip(),
        "uncertain_words": clean_uncertain,
    }


def resolve_torah_question_to_refs(
    question: str,
    max_refs: int = 5,
    cfg: Optional[Dict] = None,
) -> Dict[str, List[str]]:
    """Resolve a natural-language Torah question into ranked Sefaria refs + local search terms."""
    system = (
        "You are a Torah librarian (Tanach, Bavli, Yerushalmi, Rambam, Shulchan Aruch, "
        "Tanya, Likutei Sichos, Torah Ohr, Likutei Torah, Chabad Chassidus). "
        "Given a user's question or vague description, return ONLY valid JSON with:\n"
        '  "sefaria_refs": up to ' + str(max_refs) + ' exact Sefaria-style English references '
        '(e.g., "Tanya, Part I; Likkutei Amarim 32", "Shabbat 21b", "Genesis 1:1"),\n'
        '  "local_keywords": up to 4 short Hebrew or English search terms for a local Chabad Chassidus EPUB bank.\n'
        "When a citation names an author/sefer before parentheses (e.g. 'הראש (פסחים פרק ד סעיף ג)' or 'רמב\"ם (חמץ ומצה פרק א הלכה א)'), ALWAYS keep the author together with the perek/siman/seif inside parentheses — NEVER drop the author to return the bare Gemara/Chumash. On Rosh or Tur, treat 'סעיף' as 'סימן' (e.g. 'Rosh on Pesachim 4:3'). "
        "Never invent fake sources. Prefer well-known canonical refs."
    )
    raw = generate_text(
        prompt=f"Find Torah sources for: {question.strip()}",
        system_instruction=system,
        json_mode=True,
        cfg=cfg,
    )
    parsed = _parse_json_loose(raw)
    refs = [str(r).strip() for r in (parsed.get("sefaria_refs") or []) if str(r).strip()][:max_refs]
    kws = [str(k).strip() for k in (parsed.get("local_keywords") or []) if str(k).strip()][:4]
    return {"sefaria_refs": refs, "local_keywords": kws}


# ---------------------------------------------------------------------------
# Groq Free-Tier OpenAI-Compatible REST Client (via standard `requests`)
# ---------------------------------------------------------------------------

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_AUDIO_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_CHAT_FALLBACKS = ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")
GROQ_VOICE_FALLBACKS = ("whisper-large-v3", "whisper-large-v3-turbo")


def _build_groq_chain(selected_model: str, fallbacks: tuple) -> List[str]:
    chain: List[str] = []
    for m in ((selected_model or fallbacks[0]).strip(), *fallbacks):
        if m and m not in chain:
            chain.append(m)
    return chain


def _groq_friendly_error(status_code: int, body_text: str) -> str:
    msg = body_text
    try:
        data = json.loads(body_text)
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            msg = str(data["error"].get("message") or msg)
    except Exception:
        pass
    msg = msg.strip()[:260]
    if status_code == 401:
        return "Groq API key was rejected (401). Please double-check your key from console.groq.com/keys in Settings."
    if status_code == 429:
        return "Groq rate limit reached temporarily (429). Wait a few seconds and try again."
    if status_code in (500, 502, 503, 504):
        return f"Groq is temporarily busy ({status_code}). Wait a moment and try again."
    return f"Groq error ({status_code}): {msg}"


def _groq_chat(
    prompt: str,
    system_instruction: str,
    messages: Optional[List[Dict[str, str]]],
    json_mode: bool,
    api_key: str,
    model: str = "llama-3.3-70b-versatile",
) -> str:
    if not api_key:
        raise AIClientError(
            "No Groq API key is configured. Get a free key at https://console.groq.com/keys "
            "and paste it in Settings -> AI & API Keys."
        )
    try:
        import requests
    except ImportError as exc:
        raise AIClientError("Missing 'requests'. Run: pip install requests") from exc

    chat_msgs: List[Dict[str, str]] = []
    if system_instruction:
        chat_msgs.append({"role": "system", "content": system_instruction})
    if messages:
        for m in messages:
            chat_msgs.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
    if prompt:
        chat_msgs.append({"role": "user", "content": prompt})

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    chain = _build_groq_chain(model, GROQ_CHAT_FALLBACKS)
    last_err = ""

    for candidate in chain:
        payload: Dict[str, Any] = {
            "model": candidate,
            "messages": chat_msgs,
            "temperature": 0.3,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        for attempt in range(MAX_RETRIES_PER_MODEL):
            try:
                resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=60)
            except Exception as exc:
                last_err = f"Could not reach Groq: {exc}"
                if attempt < MAX_RETRIES_PER_MODEL - 1:
                    time.sleep((BACKOFF_BASE_SECONDS * (2 ** attempt)) + random.uniform(0.0, 0.5))
                    continue
                break

            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    content = (choices[0].get("message") or {}).get("content", "")
                    if content:
                        return str(content).strip()
                raise AIClientError("Groq returned an empty chat response.")

            last_err = _groq_friendly_error(resp.status_code, resp.text)
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt < MAX_RETRIES_PER_MODEL - 1:
                    time.sleep((BACKOFF_BASE_SECONDS * (2 ** attempt)) + random.uniform(0.0, 0.5))
                    continue
                break
            if resp.status_code == 404:
                break
            raise AIClientError(last_err)

    raise AIClientError(
        f"{last_err}\n\nPlease try again in a moment, or switch AI Backend in Settings to Gemini or Ollama."
    )


def transcribe_audio_with_groq(
    audio_path: Path,
    language_hint: str = "Hebrew/Aramaic (Ashkenazi)",
    prompt_hints: str = "",
    cfg: Optional[Dict] = None,
) -> str:
    """Transcribe WAV audio using Groq's fast free Whisper REST API (no heavy SDK needed)."""
    config = cfg if cfg is not None else load_config()
    api_key = config.get("groq_api_key", "").strip()
    gemini_key = config.get("gemini_api_key", "").strip()

    if not api_key:
        if gemini_key:
            return transcribe_audio_with_gemini(
                audio_path=audio_path,
                language_hint=language_hint,
                prompt_hints=prompt_hints,
                cfg=config,
            )
        raise AIClientError(
            "No Groq API key is configured.\n"
            "Get a free key at https://console.groq.com/keys and paste it in "
            "Settings -> AI & API Keys (or switch Voice mode to Gemini / offline faster-whisper)."
        )

    try:
        import requests
    except ImportError as exc:
        raise AIClientError("Missing 'requests'. Run: pip install requests") from exc

    lang_map = {
        "Hebrew/Aramaic (Ashkenazi)": "he",
        "Yiddish": "yi",
        "English": "en",
    }
    language_code = lang_map.get(language_hint)
    model_selected = config.get("groq_voice_model", "whisper-large-v3").strip()
    chain = _build_groq_chain(model_selected, GROQ_VOICE_FALLBACKS)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "MaarechesVoice/1.0",
        "Accept": "application/json",
    }
    last_err = ""

    transcription_guidance = (
        "Faithfully transcribe the spoken words. Primary language is Hebrew and "
        "Aramaic with Ashkenazi pronunciation. Write Hebrew, Aramaic, and Yiddish "
        "in Hebrew script; keep spoken English in Latin letters. Do not translate, "
        "paraphrase, explain, or add words."
    )
    extra_hints = (prompt_hints or "").strip()
    clean_prompt = f"{transcription_guidance} {extra_hints}".strip()[:850]

    for candidate in chain:
        data_fields: Dict[str, str] = {"model": candidate, "response_format": "json"}
        if language_code:
            data_fields["language"] = language_code
        if clean_prompt:
            data_fields["prompt"] = clean_prompt

        for attempt in range(MAX_RETRIES_PER_MODEL):
            try:
                with audio_path.open("rb") as fh:
                    files = {"file": (audio_path.name, fh, detect_audio_mime_type(audio_path))}
                    resp = requests.post(
                        GROQ_AUDIO_URL,
                        headers=headers,
                        data=data_fields,
                        files=files,
                        timeout=60,
                    )
            except Exception as exc:
                last_err = f"Could not reach Groq audio API: {exc}"
                if attempt < MAX_RETRIES_PER_MODEL - 1:
                    time.sleep((BACKOFF_BASE_SECONDS * (2 ** attempt)) + random.uniform(0.0, 0.5))
                    continue
                break

            if resp.status_code == 200:
                payload = resp.json()
                text = str(payload.get("text", "")).strip()
                if not text:
                    raise AIClientError("Groq returned an empty transcript.")
                return text

            last_err = _groq_friendly_error(resp.status_code, resp.text)
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt < MAX_RETRIES_PER_MODEL - 1:
                    time.sleep((BACKOFF_BASE_SECONDS * (2 ** attempt)) + random.uniform(0.0, 0.5))
                    continue
                break
            if resp.status_code == 404:
                break
            raise AIClientError(last_err)

    raise AIClientError(
        f"{last_err}\n\nPlease try again in a moment, or switch Voice mode in Settings "
        "to Gemini or offline CPU 'faster-whisper'."
    )


def proofread_voice_transcription(
    raw_text: str,
    context_text: str = "",
    learned_rules: Optional[List[Dict[str, Any]]] = None,
    roshei_teivos: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """2-pass Torah Proofreader: fix phonetic Ashkenazi mishearings in context.

    Preserves the user's exact wording, sentence structure, and preferred
    Roshei Teivos (e.g., לקו"ש, סה"מ, פ"ד, ס"ד). Gracefully returns raw_text
    if no online/offline LLM is available.
    """
    clean_raw = (raw_text or "").strip()
    if not clean_raw:
        return clean_raw

    hint_lines: List[str] = []
    if learned_rules:
        pairs = [
            f"{r.get('wrong_text', '')} -> {r.get('right_text', '')}"
            for r in learned_rules[:25]
            if r.get("wrong_text") and r.get("right_text")
        ]
        if pairs:
            hint_lines.append("Common mishearings to watch for:\n" + "; ".join(pairs))

    if roshei_teivos:
        rt_items = [
            f"{r.get('abbr', '')} ({r.get('expansion_he', '') or r.get('expansion_en', '')})"
            for r in roshei_teivos[:25]
            if r.get("abbr")
        ]
        if rt_items:
            hint_lines.append("Preferred Roshei Teivos (keep these abbreviations):\n" + ", ".join(rt_items))

    ctx_block = f"Recent editor context:\n{context_text.strip()[-450:]}\n\n" if (context_text or "").strip() else ""
    hints_block = ("\n".join(hint_lines) + "\n\n") if hint_lines else ""

    prompt = (
        "You are a precise Torah/Chabad Ashkenazi voice-dictation proofreader.\n"
        "Fix ONLY clear phonetic transcription errors (Hebrew/Aramaic/Yiddish/Torah names & terms) "
        "and prefer the user's Roshei Teivos when those works are referenced.\n"
        "Do NOT rephrase, expand, summarize, or add commentary. Output ONLY the cleaned transcript.\n\n"
        f"{ctx_block}{hints_block}"
        f"Transcript:\n{clean_raw}"
    )
    try:
        cleaned = generate_text(
            prompt=prompt,
            system_instruction="Return only the minimally corrected transcript preserving exact wording and style.",
        )
        out = (cleaned or "").strip()
        if out and len(out) <= max(200, int(len(clean_raw) * 1.8)):
            return out
    except Exception:
        pass
    return clean_raw
