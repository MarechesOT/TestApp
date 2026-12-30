"""Local configuration and SQLite databases for Ma'areches Kovetz Ha'aros.

Manages:
1. data/config.json      - Lightweight user settings (API keys, backend choice, OCR mode, style notes).
2. data/learning.db      - Learned Words & Corrections (Voice + OCR), and audio training clip log.
3. data/source_bank.db   - Local FTS5 index of converted EPUB/Chabad Chassidus seforim,
                           watched PDF folders, OCR page cache, and Sefaria quote cache.
4. data/history.db       - Saved Ha'aros metadata index + document version snapshots with notes.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def app_base_dir() -> Path:
    """Return the writable base directory both in source mode and PyInstaller builds."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


BASE_DIR = app_base_dir()
DATA_DIR = BASE_DIR / "data"
HAAROS_DIR = DATA_DIR / "haaros"
LIBRARY_DIR = BASE_DIR / "library"
EPUBS_DIR = LIBRARY_DIR / "epubs"
TRAINING_DIR = DATA_DIR / "training_dataset"
CLIPS_DIR = TRAINING_DIR / "clips"
AUDIO_DIR = TRAINING_DIR / "audio"
PENDING_AUDIO_DIR = DATA_DIR / "pending_audio"
EXPORTS_DIR = DATA_DIR / "exports"
CONFIG_PATH = DATA_DIR / "config.json"
LEARNING_DB_PATH = DATA_DIR / "learning.db"
SOURCE_BANK_DB_PATH = DATA_DIR / "source_bank.db"
HISTORY_DB_PATH = DATA_DIR / "history.db"


class _ClosingSQLiteConnection(sqlite3.Connection):
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def ensure_directories() -> None:
    """Create required writable runtime folders if they do not yet exist."""
    for folder in (
        DATA_DIR,
        HAAROS_DIR,
        LIBRARY_DIR,
        EPUBS_DIR,
        TRAINING_DIR,
        CLIPS_DIR,
        AUDIO_DIR,
        PENDING_AUDIO_DIR,
        EXPORTS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG: Dict[str, Any] = {
    "ai_backend": "gemini",  # "gemini" (online free tier, 0 VRAM) or "ollama" (offline local)
    "gemini_api_key": "",
    "gemini_model": "gemini-3.5-flash-lite",
    "text_provider": "gemini",  # "groq", "gemini", or "ollama"
    "groq_api_key": "",
    "groq_chat_model": "llama-3.3-70b-versatile",
    "groq_voice_model": "whisper-large-v3",
    "ollama_url": "http://localhost:11434",
    "ollama_model": "qwen2.5:1.5b",
    "voice_engine": "groq",  # "gemini", "groq", "whisper", or "custom_whisper"
    "whisper_model": "base",  # "base" (~145 MB) or "small" (~460 MB)
    "voice_chunk_seconds": 0,  # -1=Pause (Google Docs style), 0=After Stop, 2/4/6=Live chunked
    "voice_pause_seconds": 1.5,  # Silence duration before flushing utterance in Pause mode
    "voice_language": "Hebrew/Aramaic (Ashkenazi)",
    "auto_replace_voice_text": True,  # Apply exact user-approved spelling corrections
    "voice_punctuation_commands": True,  # Convert spoken period/comma/brackets/new line commands
    "pdf_ocr_mode": "gemini_vision",  # "gemini_vision", "windows_ocr", "digital_tesseract"
    "pdf_ocr_dpi": 250,
    "tesseract_path": "",
    "editor_font": "Frank Ruhl Libre",
    "editor_font_size": 15,
    "live_ref_detection": True,
    "strip_quote_niqqud_and_punct": True,  # Quote Torah sources without niqqud or punctuation
    "cloud_db_url": "",  # Optional Google Sheets Apps Script Web App URL for online sync
    "default_author_name": "",  # Default writer name for new Ha'aros records
    "custom_whisper_model_path": "",  # Optional fine-tuned CTranslate2 faster-whisper folder
    "voice_two_pass_cleanup": False,  # 2-pass Torah Proofreader LLM cleanup after transcription
    "meforshim_priority": (
        "Rashi, Tosafot, Maharsha, Ramban, Ibn Ezra, Sforno, Radak, Rashba, "
        "Ritva, Ran, Meiri, Kesef Mishneh, Maggid Mishneh, Raavad, Shach, Taz"
    ),
    "style_instructions": (
        "Write in crisp, idiomatic Kovetz Ha'aros / Yeshivish / Chabad Chassidus "
        "rabbinic style (Loshon Hakodesh with natural Aramaic/Torah terminology). "
        "Be precise with citations and avoid fluff."
    ),
}


def load_config() -> Dict[str, Any]:
    ensure_directories()
    if not CONFIG_PATH.exists():
        save_config(DEFAULT_CONFIG)
        return dict(DEFAULT_CONFIG)
    retired_models = {
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "models/gemini-2.5-flash",
        "models/gemini-2.0-flash",
        "models/gemini-1.5-flash",
    }
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        merged = dict(DEFAULT_CONFIG)
        if isinstance(data, dict):
            merged.update(data)
        cur_model = str(merged.get("gemini_model", "")).strip()
        if not cur_model or cur_model.lower() in retired_models:
            merged["gemini_model"] = "gemini-3.5-flash-lite"
            save_config(merged)
        return merged
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_config(cfg: Dict[str, Any]) -> None:
    ensure_directories()
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    CONFIG_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_fast_file_hash(path: Path, sample_bytes: int = 131072) -> str:
    """Compute a fast fingerprint using file size + SHA-256 of first & last sample_bytes."""
    stat = path.stat()
    h = hashlib.sha256()
    h.update(str(stat.st_size).encode("utf-8"))
    with path.open("rb") as fh:
        h.update(fh.read(sample_bytes))
        if stat.st_size > sample_bytes:
            fh.seek(max(0, stat.st_size - sample_bytes))
            h.update(fh.read(sample_bytes))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Learning Database (Learned Words for Voice & OCR + training clips)
# ---------------------------------------------------------------------------

def _connect_learning() -> sqlite3.Connection:
    ensure_directories()
    conn = sqlite3.connect(str(LEARNING_DB_PATH), factory=_ClosingSQLiteConnection)
    conn.row_factory = sqlite3.Row
    return conn


def init_learning_db() -> None:
    with _connect_learning() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                wrong_form TEXT NOT NULL UNIQUE,
                right_form TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                hit_count INTEGER NOT NULL DEFAULT 1,
                source TEXT NOT NULL DEFAULT 'auto',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS glossary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                term TEXT NOT NULL UNIQUE,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS training_clips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                audio_path TEXT NOT NULL,
                raw_transcript TEXT NOT NULL,
                corrected_transcript TEXT NOT NULL,
                language_hint TEXT NOT NULL DEFAULT 'mixed',
                engine_used TEXT NOT NULL DEFAULT 'gemini',
                exported INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            """
        )
        cur = conn.execute("SELECT COUNT(*) FROM glossary")
        if cur.fetchone()[0] == 0:
            now = _utc_now()
            starter_terms = [
                ("הערות", "Ha'aros / footnotes"),
                ("קובץ הערות", "Kovetz Ha'aros"),
                ("לקוטי שיחות", "Likutei Sichos"),
                ("תורה אור", "Torah Ohr"),
                ("לקוטי תורה", "Likutei Torah"),
                ("דרך מצותיך", "Derech Mitzvosecha"),
                ('אדמו"ר הזקן', "Alter Rebbe"),
                ('רמב"ם', "Rambam / Mishneh Torah"),
                ("שולחן ערוך", "Shulchan Aruch"),
                ("אגרות קודש", "Igros Kodesh"),
                ("סעיף קטן", "Se'if Katan"),
                ("מראה מקומות", "Ma'arei Mekomos"),
                ("קשיא", "Kushya / difficulty"),
                ("תירוץ", "Teirutz / resolution"),
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO glossary (term, notes, created_at) VALUES (?, ?, ?)",
                [(t, n, now) for t, n in starter_terms],
            )


def upsert_correction(
    wrong_form: str,
    right_form: str,
    category: str = "general",
    source: str = "voice",
) -> None:
    wrong_clean = wrong_form.strip()
    right_clean = right_form.strip()
    if not wrong_clean or not right_clean or wrong_clean == right_clean:
        return
    now = _utc_now()
    with _connect_learning() as conn:
        existing = conn.execute(
            "SELECT id, hit_count FROM corrections WHERE wrong_form = ?",
            (wrong_clean,),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE corrections
                SET right_form = ?, category = ?, hit_count = ?, source = ?, updated_at = ?
                WHERE id = ?
                """,
                (right_clean, category, existing["hit_count"] + 1, source, now, existing["id"]),
            )
        else:
            conn.execute(
                """
                INSERT INTO corrections (wrong_form, right_form, category, hit_count, source, created_at, updated_at)
                VALUES (?, ?, ?, 1, ?, ?, ?)
                """,
                (wrong_clean, right_clean, category, source, now, now),
            )


def list_corrections(limit: int = 500, search: str = "", source: Optional[str] = None) -> List[Dict[str, Any]]:
    with _connect_learning() as conn:
        clauses = []
        params: List[Any] = []
        if search.strip():
            like = f"%{search.strip()}%"
            clauses.append("(wrong_form LIKE ? OR right_form LIKE ? OR category LIKE ?)")
            params.extend([like, like, like])
        if source:
            clauses.append("source = ?")
            params.append(source)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = conn.execute(
            f"""
            SELECT * FROM corrections
            {where_sql}
            ORDER BY hit_count DESC, updated_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]


def delete_correction(correction_id: int) -> None:
    with _connect_learning() as conn:
        conn.execute("DELETE FROM corrections WHERE id = ?", (correction_id,))


def add_glossary_term(term: str, notes: str = "") -> None:
    clean = term.strip()
    if not clean:
        return
    with _connect_learning() as conn:
        conn.execute(
            """
            INSERT INTO glossary (term, notes, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(term) DO UPDATE SET notes = excluded.notes
            """,
            (clean, notes.strip(), _utc_now()),
        )


def list_glossary(limit: int = 300, search: str = "") -> List[Dict[str, Any]]:
    with _connect_learning() as conn:
        if search.strip():
            like = f"%{search.strip()}%"
            rows = conn.execute(
                """
                SELECT * FROM glossary
                WHERE term LIKE ? OR notes LIKE ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (like, like, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM glossary ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def delete_glossary_term(term_id: int) -> None:
    with _connect_learning() as conn:
        conn.execute("DELETE FROM glossary WHERE id = ?", (term_id,))


def build_voice_prompt_hints(max_rules: int = 40, max_terms: int = 40) -> str:
    """Build a compact learned-word hint block for voice transcription prompts."""
    rules = list_corrections(limit=max_rules)
    terms = list_glossary(limit=max_terms)
    lines: List[str] = []
    if terms:
        term_list = ", ".join(t["term"] for t in terms)
        lines.append(f"Learned Torah/Chabad words: {term_list}")
    if rules:
        pairs = "; ".join(f"'{r['wrong_form']}' -> '{r['right_form']}'" for r in rules)
        lines.append(f"Known Ashkenazi phonetic & script corrections: {pairs}")
    return "\n".join(lines)


def build_ocr_prompt_hints(max_rules: int = 50, max_terms: int = 40) -> str:
    """Build learned script/OCR correction hints for Gemini Vision OCR."""
    ocr_rules = list_corrections(limit=max_rules, source="ocr")
    other_rules = [r for r in list_corrections(limit=30) if r["source"] != "ocr"]
    combined = (ocr_rules + other_rules)[:max_rules]
    terms = list_glossary(limit=max_terms)
    lines: List[str] = []
    if combined:
        pairs = "; ".join(f"'{r['wrong_form']}' -> '{r['right_form']}'" for r in combined)
        lines.append(f"Previously corrected OCR/script mistakes (watch out for these!): {pairs}")
    if terms:
        lines.append("Common expected Torah/Chabad terms: " + ", ".join(t["term"] for t in terms))
    return "\n".join(lines)


def apply_deterministic_corrections(text: str) -> Tuple[str, int]:
    """Apply saved wrong_form -> right_form replacements longest-first."""
    rules = list_corrections(limit=1000)
    rules.sort(key=lambda r: len(r["wrong_form"]), reverse=True)
    updated = text
    applied = 0
    for rule in rules:
        wrong = rule["wrong_form"]
        right = rule["right_form"]
        if not wrong:
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(wrong) + r"(?!\w)", flags=re.IGNORECASE)
        new_text, count = pattern.subn(right, updated)
        if count:
            updated = new_text
            applied += count
    return updated, applied


def extract_corrections_from_diff(
    raw_text: str,
    edited_text: str,
    max_phrase_tokens: int = 4,
) -> List[Tuple[str, str]]:
    """Compute concise (wrong_form, right_form) phrase pairs from a user edit."""
    raw_tokens = raw_text.strip().split()
    edit_tokens = edited_text.strip().split()
    if not raw_tokens or not edit_tokens or raw_tokens == edit_tokens:
        return []

    matcher = difflib.SequenceMatcher(a=raw_tokens, b=edit_tokens, autojunk=False)
    pairs: List[Tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace":
            continue
        src_len = i2 - i1
        dst_len = j2 - j1
        if 1 <= src_len <= max_phrase_tokens and 1 <= dst_len <= max_phrase_tokens:
            wrong = " ".join(raw_tokens[i1:i2]).strip(".,;:!?\"'()[]")
            right = " ".join(edit_tokens[j1:j2]).strip(".,;:!?\"'()[]")
            if wrong and right and wrong != right:
                pairs.append((wrong, right))
    return pairs


def save_training_clip(
    audio_src_path: Path,
    raw_transcript: str,
    corrected_transcript: str,
    language_hint: str = "mixed",
    engine_used: str = "gemini",
) -> Path:
    """Copy an audio clip into the local training dataset and log its metadata."""
    ensure_directories()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = audio_src_path.suffix.lower() or ".wav"
    dest_name = f"clip_{timestamp}{suffix}"
    dest_path = CLIPS_DIR / dest_name
    shutil.copy2(str(audio_src_path), str(dest_path))

    with _connect_learning() as conn:
        conn.execute(
            """
            INSERT INTO training_clips
            (audio_path, raw_transcript, corrected_transcript, language_hint, engine_used, exported, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (
                str(dest_path.relative_to(BASE_DIR)),
                raw_transcript.strip(),
                corrected_transcript.strip(),
                language_hint,
                engine_used,
                _utc_now(),
            ),
        )
    return dest_path


def list_training_clips() -> List[Dict[str, Any]]:
    with _connect_learning() as conn:
        rows = conn.execute("SELECT * FROM training_clips ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def get_custom_whisper_model_path(cfg: Optional[Dict] = None) -> str:
    """Return the configured custom fine-tuned Whisper folder path (supports both legacy keys)."""
    data = cfg if cfg is not None else load_config()
    return str(
        data.get("custom_whisper_model_path")
        or data.get("whisper_custom_model_path")
        or ""
    ).strip()


def validate_whisper_model_dir(folder_path: str) -> Tuple[bool, str]:
    """
    Validate a local fine-tuned CTranslate2 / faster-whisper model folder.
    Returns (is_valid, human_readable_message).
    """
    raw = str(folder_path or "").strip()
    if not raw:
        return False, "Using default built-in Whisper model size."
    p = Path(raw)
    if not p.exists():
        return False, f"Folder not found: {raw}"
    if not p.is_dir():
        return False, "Path is not a folder. Please select the unzipped model directory."

    has_model_bin = (p / "model.bin").exists()
    has_config = (p / "config.json").exists()
    has_hf_weights = (p / "pytorch_model.bin").exists() or (p / "model.safetensors").exists()

    if has_model_bin and has_config:
        return True, "Valid faster-whisper (CTranslate2) model folder ✓"
    if has_model_bin:
        return True, "model.bin found (note: config.json is recommended alongside it)."
    if has_hf_weights:
        return (
            False,
            "This looks like a PyTorch Hugging Face model, not CTranslate2. "
            "Export it with ct2-transformers-converter in colab_whisper_finetune (correct version).ipynb.",
        )
    if has_config:
        return False, "config.json found, but model.bin is missing. Make sure you unzipped the full exported model folder."
    return False, "Missing model.bin and config.json. Select the folder created by Colab's CTranslate2 export."


def _normalize_zip_member(name: str) -> str:
    return name.replace("\\", "/").lstrip("./").strip()


def import_training_dataset_zip(zip_path: Path) -> Dict[str, int]:
    """
    Import a training dataset ZIP (containing metadata.jsonl and audio clips)
    into data/training_dataset/audio/ and log every clip in data/learning.db.

    Handles:
      - metadata.jsonl at root or nested inside a top-level wrapper folder
      - audio keys: "audio" / "file_name" / "path"
      - text keys: "text" / "sentence" / "transcript" / "corrected_transcript"
      - duplicate skipping (same basename + same normalized text in learning.db)
      - collision-safe renaming (imp_<hash>_<name> if filename collides with different clip)
    """
    ensure_directories()
    zpath = Path(zip_path)
    if not zpath.exists():
        raise FileNotFoundError(f"ZIP file not found: {zpath}")

    existing_rows = list_training_clips()
    existing_pairs = set()
    existing_basenames = set()
    for r in existing_rows:
        bn = Path(str(r.get("audio_path", "")).replace("\\", "/")).name.lower()
        txt = " ".join(str(r.get("corrected_transcript", "")).split())
        if bn:
            existing_basenames.add(bn)
            existing_pairs.add((bn, txt))

    imported = 0
    skipped = 0
    missing = 0
    invalid = 0
    total_lines = 0

    with zipfile.ZipFile(str(zpath), "r") as zf:
        all_members = {
            _normalize_zip_member(info.filename): info
            for info in zf.infolist()
            if not info.is_dir()
        }
        # Basename lookup map for fallback matching
        basename_map: Dict[str, str] = {}
        for norm_name in all_members:
            bn = Path(norm_name).name.lower()
            basename_map.setdefault(bn, norm_name)

        # Find metadata.jsonl (prefer shallowest path)
        meta_candidates = [
            k for k in all_members
            if Path(k).name.lower() == "metadata.jsonl"
        ]
        if not meta_candidates:
            raise ValueError("No metadata.jsonl found inside the selected ZIP archive.")
        meta_key = sorted(meta_candidates, key=lambda s: (s.count("/"), len(s)))[0]
        meta_prefix = str(Path(meta_key).parent).replace("\\", "/")
        if meta_prefix in ("", "."):
            meta_prefix = ""

        meta_raw = zf.read(all_members[meta_key]).decode("utf-8-sig", errors="replace")
        now_str = _utc_now()
        to_insert: List[Tuple[str, str, str, str, str, int, str]] = []

        for raw_line in meta_raw.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            total_lines += 1
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    invalid += 1
                    continue
            except json.JSONDecodeError:
                invalid += 1
                continue

            audio_ref = (
                obj.get("audio")
                or obj.get("file_name")
                or obj.get("path")
                or ""
            )
            text_val = (
                obj.get("text")
                or obj.get("sentence")
                or obj.get("transcript")
                or obj.get("corrected_transcript")
                or ""
            )
            audio_ref = _normalize_zip_member(str(audio_ref))
            text_clean = str(text_val).strip()
            text_norm = " ".join(text_clean.split())
            if not audio_ref or not text_clean:
                invalid += 1
                continue

            # Resolve clip inside the ZIP
            candidates = [audio_ref]
            if meta_prefix:
                candidates.append(f"{meta_prefix}/{audio_ref}")
            resolved_key = None
            for cand in candidates:
                if cand in all_members:
                    resolved_key = cand
                    break
            if resolved_key is None:
                bn_lower = Path(audio_ref).name.lower()
                if bn_lower in basename_map:
                    resolved_key = basename_map[bn_lower]

            if resolved_key is None:
                missing += 1
                continue

            orig_name = Path(resolved_key).name
            orig_bn_lower = orig_name.lower()
            if (orig_bn_lower, text_norm) in existing_pairs:
                skipped += 1
                continue

            raw_audio = zf.read(all_members[resolved_key])
            dest_name = orig_name
            dest_path = AUDIO_DIR / dest_name
            if dest_path.exists() or orig_bn_lower in existing_basenames:
                digest = hashlib.sha1(raw_audio + text_clean.encode("utf-8")).hexdigest()[:8]
                dest_name = f"imp_{digest}_{orig_name}"
                dest_path = AUDIO_DIR / dest_name
                if dest_path.exists() and (dest_name.lower(), text_norm) in existing_pairs:
                    skipped += 1
                    continue

            dest_path.write_bytes(raw_audio)
            rel_path = str(dest_path.relative_to(BASE_DIR)).replace("\\", "/")
            source = str(obj.get("source") or obj.get("engine_used") or "imported_zip").strip() or "imported_zip"
            lang_hint = str(obj.get("language_hint") or "mixed").strip() or "mixed"
            raw_transcript = str(obj.get("raw_transcript") or text_clean).strip()

            to_insert.append((rel_path, raw_transcript, text_clean, lang_hint, source, 0, now_str))
            existing_basenames.add(dest_name.lower())
            existing_pairs.add((orig_bn_lower, text_norm))
            existing_pairs.add((dest_name.lower(), text_norm))
            imported += 1

        if to_insert:
            with _connect_learning() as conn:
                conn.executemany(
                    """
                    INSERT INTO training_clips
                    (audio_path, raw_transcript, corrected_transcript, language_hint, engine_used, exported, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    to_insert,
                )

    return {
        "imported": imported,
        "skipped": skipped,
        "missing": missing,
        "invalid": invalid,
        "total_lines": total_lines,
    }


def export_training_dataset_zip(out_path: Optional[Path] = None) -> Tuple[Path, int]:
    """Export all saved audio clips (from clips/ and audio/) + metadata.jsonl into a ZIP for Google Colab T4 LoRA."""
    ensure_directories()
    clips = list_training_clips()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = Path(out_path) if out_path else (EXPORTS_DIR / f"ashkenazi_whisper_dataset_{ts}.zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_lines: List[str] = []
    used_arcnames = set()

    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        count = 0
        for row in clips:
            rel_audio = Path(str(row["audio_path"]).replace("\\", "/"))
            abs_audio = BASE_DIR / rel_audio
            if not abs_audio.exists():
                continue
            parent_folder = "audio" if abs_audio.parent.name.lower() == "audio" else "clips"
            arc_audio = f"{parent_folder}/{abs_audio.name}"
            if arc_audio in used_arcnames:
                arc_audio = f"{parent_folder}/{row.get('id', count)}_{abs_audio.name}"
            used_arcnames.add(arc_audio)
            zf.write(str(abs_audio), arcname=arc_audio)
            record = {
                "audio": arc_audio,
                "text": row["corrected_transcript"],
                "raw_transcript": row["raw_transcript"],
                "language_hint": row["language_hint"],
                "source": row["engine_used"],
                "engine_used": row["engine_used"],
                "created_at": row["created_at"],
            }
            metadata_lines.append(json.dumps(record, ensure_ascii=False))
            count += 1
        zf.writestr("metadata.jsonl", "\n".join(metadata_lines))

    with _connect_learning() as conn:
        conn.execute("UPDATE training_clips SET exported = 1")

    return zip_path, count


# ---------------------------------------------------------------------------
# Local Source Bank Database (SQLite FTS5, Watched Folders, OCR & Sefaria Cache)
# ---------------------------------------------------------------------------

def _connect_source_bank() -> sqlite3.Connection:
    ensure_directories()
    conn = sqlite3.connect(str(SOURCE_BANK_DB_PATH), factory=_ClosingSQLiteConnection)
    conn.row_factory = sqlite3.Row
    return conn


def init_source_bank_db() -> None:
    with _connect_source_bank() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS books (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                author TEXT NOT NULL DEFAULT '',
                source_pdf_path TEXT NOT NULL DEFAULT '',
                epub_path TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                file_mtime REAL NOT NULL DEFAULT 0,
                file_hash TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id INTEGER NOT NULL,
                page_num INTEGER NOT NULL,
                section_title TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                is_footnote INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                content,
                section_title,
                book_title,
                chunk_id UNINDEXED,
                book_id UNINDEXED,
                page_num UNINDEXED,
                is_footnote UNINDEXED,
                tokenize='unicode61'
            );

            CREATE TABLE IF NOT EXISTS watched_folders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                folder_path TEXT NOT NULL UNIQUE,
                recursive INTEGER NOT NULL DEFAULT 1,
                last_scanned_at TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ocr_page_cache (
                file_hash TEXT NOT NULL,
                page_num INTEGER NOT NULL,
                engine TEXT NOT NULL,
                body_html TEXT NOT NULL,
                footnotes_html TEXT NOT NULL,
                plain_body TEXT NOT NULL,
                plain_footnotes TEXT NOT NULL,
                uncertain_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                PRIMARY KEY (file_hash, page_num, engine)
            );

            CREATE TABLE IF NOT EXISTS sefaria_cache (
                ref_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                fetched_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ocr_failed_pages (
                file_hash TEXT NOT NULL,
                pdf_path TEXT NOT NULL,
                page_num INTEGER NOT NULL,
                engine TEXT NOT NULL,
                error_msg TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (file_hash, page_num, engine)
            );
            """
        )
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(books)").fetchall()}
        if "file_mtime" not in cols:
            conn.execute("ALTER TABLE books ADD COLUMN file_mtime REAL NOT NULL DEFAULT 0")
        if "file_hash" not in cols:
            conn.execute("ALTER TABLE books ADD COLUMN file_hash TEXT NOT NULL DEFAULT ''")


# --- OCR Page Cache ---

def get_cached_ocr_page(file_hash: str, page_num: int, engine: str) -> Optional[Dict[str, Any]]:
    with _connect_source_bank() as conn:
        row = conn.execute(
            """
            SELECT * FROM ocr_page_cache
            WHERE file_hash = ? AND page_num = ? AND engine = ?
            """,
            (file_hash, page_num, engine),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["uncertain_words"] = json.loads(d.get("uncertain_json") or "[]")
        except Exception:
            d["uncertain_words"] = []
        return d


def save_cached_ocr_page(
    file_hash: str,
    page_num: int,
    engine: str,
    body_html: str,
    footnotes_html: str,
    plain_body: str,
    plain_footnotes: str,
    uncertain_words: List[Dict[str, Any]],
) -> None:
    with _connect_source_bank() as conn:
        conn.execute(
            """
            INSERT INTO ocr_page_cache
            (file_hash, page_num, engine, body_html, footnotes_html, plain_body, plain_footnotes, uncertain_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_hash, page_num, engine) DO UPDATE SET
                body_html = excluded.body_html,
                footnotes_html = excluded.footnotes_html,
                plain_body = excluded.plain_body,
                plain_footnotes = excluded.plain_footnotes,
                uncertain_json = excluded.uncertain_json,
                created_at = excluded.created_at
            """,
            (
                file_hash,
                page_num,
                engine,
                body_html,
                footnotes_html,
                plain_body,
                plain_footnotes,
                json.dumps(uncertain_words, ensure_ascii=False),
                _utc_now(),
            ),
        )


def clear_cached_ocr_for_file(file_hash: str) -> None:
    with _connect_source_bank() as conn:
        conn.execute("DELETE FROM ocr_page_cache WHERE file_hash = ?", (file_hash,))


def record_failed_ocr_page(
    file_hash: str,
    pdf_path: str,
    page_num: int,
    engine: str,
    error_msg: str = "",
) -> None:
    init_source_bank_db()
    with _connect_source_bank() as conn:
        conn.execute(
            """
            INSERT INTO ocr_failed_pages (file_hash, pdf_path, page_num, engine, error_msg, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_hash, page_num, engine) DO UPDATE SET
                pdf_path = excluded.pdf_path,
                error_msg = excluded.error_msg,
                updated_at = excluded.updated_at
            """,
            (file_hash, str(pdf_path), int(page_num), engine, str(error_msg)[:500], _utc_now()),
        )


def clear_failed_ocr_page(file_hash: str, page_num: int, engine: str) -> None:
    init_source_bank_db()
    with _connect_source_bank() as conn:
        conn.execute(
            "DELETE FROM ocr_failed_pages WHERE file_hash = ? AND page_num = ? AND engine = ?",
            (file_hash, int(page_num), engine),
        )


def list_failed_ocr_pages(
    file_hash: Optional[str] = None,
    engine: Optional[str] = None,
) -> List[Dict[str, Any]]:
    init_source_bank_db()
    clauses: List[str] = []
    params: List[Any] = []
    if file_hash:
        clauses.append("file_hash = ?")
        params.append(file_hash)
    if engine:
        clauses.append("engine = ?")
        params.append(engine)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect_source_bank() as conn:
        rows = conn.execute(
            f"SELECT * FROM ocr_failed_pages {where_sql} ORDER BY pdf_path, page_num ASC",
            params,
        ).fetchall()
        return [dict(r) for r in rows]


# --- Sefaria Cache ---

def get_cached_sefaria(ref_key: str) -> Optional[Dict[str, Any]]:
    with _connect_source_bank() as conn:
        row = conn.execute(
            "SELECT payload_json FROM sefaria_cache WHERE ref_key = ?",
            (ref_key.strip().lower(),),
        ).fetchone()
        if not row:
            return None
        try:
            return json.loads(row["payload_json"])
        except Exception:
            return None


def save_cached_sefaria(ref_key: str, payload: Dict[str, Any]) -> None:
    with _connect_source_bank() as conn:
        conn.execute(
            """
            INSERT INTO sefaria_cache (ref_key, payload_json, fetched_at)
            VALUES (?, ?, ?)
            ON CONFLICT(ref_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                fetched_at = excluded.fetched_at
            """,
            (ref_key.strip().lower(), json.dumps(payload, ensure_ascii=False), _utc_now()),
        )


# --- Watched PDF Folders CRUD ---

def add_watched_folder(folder_path: str, recursive: bool = True) -> bool:
    norm = str(Path(folder_path).resolve())
    with _connect_source_bank() as conn:
        existing = conn.execute(
            "SELECT id FROM watched_folders WHERE folder_path = ?",
            (norm,),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE watched_folders SET recursive = ? WHERE id = ?",
                (1 if recursive else 0, existing["id"]),
            )
            return False
        conn.execute(
            """
            INSERT INTO watched_folders (folder_path, recursive, last_scanned_at, created_at)
            VALUES (?, ?, '', ?)
            """,
            (norm, 1 if recursive else 0, _utc_now()),
        )
        return True


def list_watched_folders() -> List[Dict[str, Any]]:
    with _connect_source_bank() as conn:
        rows = conn.execute("SELECT * FROM watched_folders ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def set_watched_folder_recursive(folder_id: int, recursive: bool) -> None:
    with _connect_source_bank() as conn:
        conn.execute(
            "UPDATE watched_folders SET recursive = ? WHERE id = ?",
            (1 if recursive else 0, folder_id),
        )


def remove_watched_folder(folder_id: int) -> None:
    with _connect_source_bank() as conn:
        conn.execute("DELETE FROM watched_folders WHERE id = ?", (folder_id,))


def mark_watched_folder_scanned(folder_id: int) -> None:
    with _connect_source_bank() as conn:
        conn.execute(
            "UPDATE watched_folders SET last_scanned_at = ? WHERE id = ?",
            (_utc_now(), folder_id),
        )


# --- Books & Chunks CRUD ---

def get_book_by_source_pdf(source_pdf_path: str) -> Optional[Dict[str, Any]]:
    norm = str(Path(source_pdf_path).resolve())
    with _connect_source_bank() as conn:
        row = conn.execute(
            "SELECT * FROM books WHERE source_pdf_path = ? ORDER BY id DESC LIMIT 1",
            (norm,),
        ).fetchone()
        return dict(row) if row else None


def get_next_chunk_for_book(book_id: int, after_page: int, is_footnote: int = 0) -> Optional[Dict[str, Any]]:
    """Return the next page chunk for a local book (powers 'Show More / Next Text')."""
    with _connect_source_bank() as conn:
        row = conn.execute(
            """
            SELECT c.book_id, b.title AS book_title, c.page_num, c.section_title, c.content, c.is_footnote
            FROM chunks c
            JOIN books b ON b.id = c.book_id
            WHERE c.book_id = ? AND c.page_num > ? AND c.is_footnote = ?
            ORDER BY c.page_num ASC
            LIMIT 1
            """,
            (book_id, after_page, is_footnote),
        ).fetchone()
        return dict(row) if row else None


def replace_word_in_book_chunks(book_id: int, wrong: str, right: str) -> int:
    """Update indexed chunks & FTS5 rows after a user corrects a problematic OCR word."""
    if not wrong or not right or wrong == right:
        return 0
    replaced_count = 0
    with _connect_source_bank() as conn:
        book_row = conn.execute("SELECT title FROM books WHERE id = ?", (book_id,)).fetchone()
        book_title = book_row["title"] if book_row else ""
        rows = conn.execute(
            "SELECT id, page_num, section_title, content, is_footnote FROM chunks WHERE book_id = ?",
            (book_id,),
        ).fetchall()
        for r in rows:
            if wrong in r["content"]:
                new_content = r["content"].replace(wrong, right)
                replaced_count += r["content"].count(wrong)
                conn.execute("UPDATE chunks SET content = ? WHERE id = ?", (new_content, r["id"]))
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (r["id"],))
                conn.execute(
                    """
                    INSERT INTO chunks_fts
                    (content, section_title, book_title, chunk_id, book_id, page_num, is_footnote)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (new_content, r["section_title"], book_title, r["id"], book_id, r["page_num"], r["is_footnote"]),
                )
    return replaced_count


def register_book_with_chunks(
    title: str,
    author: str,
    source_pdf_path: str,
    epub_path: str,
    page_count: int,
    chunks: List[Tuple[int, str, str, int]],
    file_mtime: float = 0.0,
    file_hash: str = "",
) -> int:
    """Insert or replace a converted book by source_pdf_path and index all its chunks."""
    norm_pdf = str(Path(source_pdf_path).resolve()) if source_pdf_path else ""
    with _connect_source_bank() as conn:
        if norm_pdf:
            old_rows = conn.execute(
                "SELECT id FROM books WHERE source_pdf_path = ?",
                (norm_pdf,),
            ).fetchall()
            for old in old_rows:
                conn.execute("DELETE FROM chunks_fts WHERE book_id = ?", (old["id"],))
                conn.execute("DELETE FROM chunks WHERE book_id = ?", (old["id"],))
                conn.execute("DELETE FROM books WHERE id = ?", (old["id"],))

        cur = conn.execute(
            """
            INSERT INTO books
            (title, author, source_pdf_path, epub_path, page_count, file_mtime, file_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (title, author, norm_pdf, epub_path, page_count, file_mtime, file_hash, _utc_now()),
        )
        book_id = int(cur.lastrowid)

        for page_num, section_title, content, is_footnote in chunks:
            clean = content.strip()
            if not clean:
                continue
            ccur = conn.execute(
                """
                INSERT INTO chunks (book_id, page_num, section_title, content, is_footnote)
                VALUES (?, ?, ?, ?, ?)
                """,
                (book_id, page_num, section_title, clean, int(is_footnote)),
            )
            chunk_id = int(ccur.lastrowid)
            conn.execute(
                """
                INSERT INTO chunks_fts
                (content, section_title, book_title, chunk_id, book_id, page_num, is_footnote)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (clean, section_title, title, chunk_id, book_id, page_num, int(is_footnote)),
            )
        return book_id


def list_books() -> List[Dict[str, Any]]:
    with _connect_source_bank() as conn:
        rows = conn.execute(
            """
            SELECT b.*, (SELECT COUNT(*) FROM chunks c WHERE c.book_id = b.id) AS chunk_count
            FROM books b
            ORDER BY b.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def delete_book(book_id: int) -> None:
    with _connect_source_bank() as conn:
        conn.execute("DELETE FROM chunks_fts WHERE book_id = ?", (book_id,))
        conn.execute("DELETE FROM chunks WHERE book_id = ?", (book_id,))
        conn.execute("DELETE FROM books WHERE id = ?", (book_id,))


def search_source_bank(query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Fast FTS5 search with safe LIKE fallback for Hebrew/Aramaic queries."""
    clean = query.strip()
    if not clean:
        return []
    tokens = [t.replace('"', "") for t in re.split(r"\s+", clean) if t.strip()]
    fts_expr = " ".join(f'"{t}"*' for t in tokens[:6])

    with _connect_source_bank() as conn:
        try:
            rows = conn.execute(
                """
                SELECT book_id, book_title, section_title, page_num, is_footnote,
                       snippet(chunks_fts, 0, '«', '»', ' … ', 32) AS snippet_text,
                       content
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_expr, limit),
            ).fetchall()
            if rows:
                return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            pass

        like = f"%{clean}%"
        rows = conn.execute(
            """
            SELECT b.id AS book_id, b.title AS book_title, c.section_title, c.page_num, c.is_footnote,
                   substr(c.content, 1, 500) AS snippet_text, c.content
            FROM chunks c
            JOIN books b ON b.id = c.book_id
            WHERE c.content LIKE ? OR c.section_title LIKE ? OR b.title LIKE ?
            LIMIT ?
            """,
            (like, like, like, limit),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# History & Saved Ha'aros Database (data/history.db)
# ---------------------------------------------------------------------------

def _connect_history() -> sqlite3.Connection:
    ensure_directories()
    conn = sqlite3.connect(str(HISTORY_DB_PATH), factory=_ClosingSQLiteConnection)
    conn.row_factory = sqlite3.Row
    return conn


def init_history_db() -> None:
    with _connect_history() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS document_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_key TEXT NOT NULL,
                doc_title TEXT NOT NULL,
                content_html TEXT NOT NULL,
                content_text TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_snapshots_doc_key ON document_snapshots(doc_key);

            CREATE TABLE IF NOT EXISTS saved_haaros (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                preview TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS haaros_records (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                body TEXT NOT NULL DEFAULT '',
                body_html TEXT NOT NULL DEFAULT '',
                haaros_json TEXT NOT NULL DEFAULT '[]',
                tags TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                synced_at TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_haaros_records_updated ON haaros_records(updated_at DESC);
            """
        )
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(haaros_records)")
        }
        if "body_html" not in columns:
            conn.execute(
                "ALTER TABLE haaros_records ADD COLUMN body_html TEXT NOT NULL DEFAULT ''"
            )


def upsert_saved_haara(title: str, file_path: str, preview: str = "") -> int:
    init_history_db()
    norm_path = str(Path(file_path).resolve())
    now = _utc_now()
    clean_title = title.strip() or Path(file_path).stem
    clean_preview = " ".join(preview.split())[:180]
    with _connect_history() as conn:
        existing = conn.execute(
            "SELECT id FROM saved_haaros WHERE file_path = ?",
            (norm_path,),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE saved_haaros
                SET title = ?, preview = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_title, clean_preview, now, existing["id"]),
            )
            return int(existing["id"])
        cur = conn.execute(
            """
            INSERT INTO saved_haaros (title, file_path, preview, updated_at, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_title, norm_path, clean_preview, now, now),
        )
        return int(cur.lastrowid)


def list_saved_haaros(limit: int = 100) -> List[Dict[str, Any]]:
    init_history_db()
    with _connect_history() as conn:
        rows = conn.execute(
            "SELECT * FROM saved_haaros ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_saved_haara(haara_id: int) -> None:
    init_history_db()
    with _connect_history() as conn:
        conn.execute("DELETE FROM saved_haaros WHERE id = ?", (haara_id,))


def save_document_snapshot(
    doc_key: str,
    doc_title: str,
    content_html: str,
    content_text: str,
    note: str = "",
) -> int:
    init_history_db()
    with _connect_history() as conn:
        cur = conn.execute(
            """
            INSERT INTO document_snapshots
            (doc_key, doc_title, content_html, content_text, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (doc_key, doc_title, content_html, content_text, note.strip(), _utc_now()),
        )
        return int(cur.lastrowid)


def list_document_snapshots(
    doc_key: Optional[str] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    init_history_db()
    with _connect_history() as conn:
        if doc_key:
            rows = conn.execute(
                """
                SELECT id, doc_key, doc_title, note, created_at,
                       substr(content_text, 1, 140) AS preview
                FROM document_snapshots
                WHERE doc_key = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (doc_key, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, doc_key, doc_title, note, created_at,
                       substr(content_text, 1, 140) AS preview
                FROM document_snapshots
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def get_document_snapshot(snapshot_id: int) -> Optional[Dict[str, Any]]:
    init_history_db()
    with _connect_history() as conn:
        row = conn.execute(
            "SELECT * FROM document_snapshots WHERE id = ?",
            (snapshot_id,),
        ).fetchone()
        return dict(row) if row else None


def update_snapshot_note(snapshot_id: int, note: str) -> None:
    init_history_db()
    with _connect_history() as conn:
        conn.execute(
            "UPDATE document_snapshots SET note = ? WHERE id = ?",
            (note.strip(), snapshot_id),
        )


def delete_document_snapshot(snapshot_id: int) -> None:
    init_history_db()
    with _connect_history() as conn:
        conn.execute("DELETE FROM document_snapshots WHERE id = ?", (snapshot_id,))


# ---------------------------------------------------------------------------
# Structured Ha'aros Records Database (Local SQLite + Online Sync Ready)
# ---------------------------------------------------------------------------

def upsert_haara_record(
    name: str,
    title: str,
    body: str,
    haaros_list: Optional[List[Dict[str, Any]]] = None,
    tags: str = "",
    record_id: Optional[str] = None,
    updated_at: Optional[str] = None,
    synced_at: str = "",
    body_html: Optional[str] = None,
) -> Dict[str, Any]:
    """Insert or update a structured Ha'ara record in haaros_records."""
    init_history_db()
    rid = (record_id or "").strip() or str(uuid.uuid4())
    now = (updated_at or "").strip() or _utc_now()
    clean_name = (name or "").strip()
    clean_title = (title or "").strip() or "Untitled Ha'ara"
    clean_body = body or ""
    clean_body_html = body_html or ""
    clean_tags = ", ".join(
        t.strip() for t in re.split(r"[,;]+", tags or "") if t.strip()
    )
    haaros_json = json.dumps(haaros_list or [], ensure_ascii=False)
    stored_body_html = clean_body_html

    with _connect_history() as conn:
        existing = conn.execute(
            "SELECT id, synced_at, body_html FROM haaros_records WHERE id = ?",
            (rid,),
        ).fetchone()
        if existing:
            keep_synced = synced_at if synced_at else ""
            stored_body_html = (
                clean_body_html if body_html is not None else str(existing["body_html"] or "")
            )
            conn.execute(
                """
                UPDATE haaros_records
                SET name = ?, title = ?, body = ?, body_html = ?, haaros_json = ?, tags = ?,
                    updated_at = ?, synced_at = ?
                WHERE id = ?
                """,
                (
                    clean_name,
                    clean_title,
                    clean_body,
                    stored_body_html,
                    haaros_json,
                    clean_tags,
                    now,
                    keep_synced,
                    rid,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO haaros_records
                    (id, name, title, body, body_html, haaros_json, tags, updated_at, synced_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    clean_name,
                    clean_title,
                    clean_body,
                    clean_body_html,
                    haaros_json,
                    clean_tags,
                    now,
                    synced_at or "",
                ),
            )
    return {
        "id": rid,
        "name": clean_name,
        "title": clean_title,
        "body": clean_body,
        "body_html": stored_body_html,
        "haaros_json": haaros_json,
        "tags": clean_tags,
        "updated_at": now,
        "synced_at": synced_at or "",
    }


def get_haara_record(record_id: str) -> Optional[Dict[str, Any]]:
    init_history_db()
    with _connect_history() as conn:
        row = conn.execute(
            "SELECT * FROM haaros_records WHERE id = ?",
            (record_id,),
        ).fetchone()
        return dict(row) if row else None


def list_haara_records(query: str = "", limit: int = 200) -> List[Dict[str, Any]]:
    init_history_db()
    clean_q = (query or "").strip()
    with _connect_history() as conn:
        if clean_q:
            like = f"%{clean_q}%"
            rows = conn.execute(
                """
                SELECT * FROM haaros_records
                WHERE name LIKE ? OR title LIKE ? OR body LIKE ? OR tags LIKE ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (like, like, like, like, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM haaros_records ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def delete_haara_record(record_id: str) -> None:
    init_history_db()
    with _connect_history() as conn:
        conn.execute("DELETE FROM haaros_records WHERE id = ?", (record_id,))


def mark_haara_record_synced(record_id: str, synced_at: Optional[str] = None) -> None:
    init_history_db()
    ts = synced_at or _utc_now()
    with _connect_history() as conn:
        conn.execute(
            "UPDATE haaros_records SET synced_at = ? WHERE id = ?",
            (ts, record_id),
        )


# ---------------------------------------------------------------------------
# Editable Roshei Teivos (Abbreviations) Dictionary (data/learning.db)
# ---------------------------------------------------------------------------

DEFAULT_ROSHEI_TEIVOS: List[Tuple[str, str, str, str]] = [
    ('לקו"ש', "ליקוטי שיחות", "Likkutei Sichos", "chabad"),
    ('סה"מ', "ספר המאמרים", "Sefer HaMaamarim", "chabad"),
    ('תו"א', "תורה אור", "Torah Or", "chabad"),
    ('לקו"ת', "לקוטי תורה", "Likkutei Torah", "chabad"),
    ('שע"ת', "שערי תשובה", "Shaarei Teshuvah", "chabad"),
    ('אדה"ז', 'אדמו"ר הזקן', "Alter Rebbe", "chabad"),
    ('אוה"ת', "אור התורה", "Or HaTorah", "chabad"),
    ('שו"ע', "שולחן ערוך", "Shulchan Aruch", "halacha"),
    ('רמב"ם', "משנה תורה", "Mishneh Torah", "halacha"),
    ('משנ"ב', "משנה ברורה", "Mishnah Berurah", "halacha"),
    ('או"ח', "אורח חיים", "Orach Chaim", "halacha"),
    ('יו"ד', "יורה דעה", "Yoreh Deah", "halacha"),
    ('אה"ע', "אבן העזר", "Even HaEzer", "halacha"),
    ('חו"מ', "חושן משפט", "Choshen Mishpat", "halacha"),
    ('הרא"ש', 'רבינו אשר', "Rosh", "meforshim"),
    ('רא"ש', 'רבינו אשר', "Rosh", "meforshim"),
    ('רי"ף', 'רבינו יצחק אלפסי', "Rif", "meforshim"),
    ('רשב"א', 'רבי שלמה בן אדרת', "Rashba", "meforshim"),
    ('ריטב"א', 'רבי יום טוב אלשבילי', "Ritva", "meforshim"),
    ('רמב"ן', 'רבי משה בן נחמן', "Ramban", "meforshim"),
    ('רש"י', 'רבי שלמה יצחקי', "Rashi", "meforshim"),
    ("תוס'", "תוספות", "Tosafot", "meforshim"),
    ('מהרש"א', 'מורינו הרב שמואל איידלס', "Maharsha", "meforshim"),
    ('ע"א', "עמוד א", "Amud a", "location"),
    ('ע"ב', "עמוד ב", "Amud b", "location"),
]


def init_roshei_teivos_db() -> None:
    with _connect_learning() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS roshei_teivos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                abbr TEXT NOT NULL UNIQUE,
                expansion_he TEXT NOT NULL DEFAULT '',
                expansion_en TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'general',
                prefer_in_voice INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );
            """
        )
        cnt = conn.execute("SELECT COUNT(*) FROM roshei_teivos").fetchone()[0]
        if cnt == 0:
            now = _utc_now()
            for abbr, exp_he, exp_en, cat in DEFAULT_ROSHEI_TEIVOS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO roshei_teivos
                        (abbr, expansion_he, expansion_en, category, prefer_in_voice, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?)
                    """,
                    (abbr, exp_he, exp_en, cat, now),
                )


def list_roshei_teivos(query: str = "") -> List[Dict[str, Any]]:
    init_roshei_teivos_db()
    q = (query or "").strip()
    with _connect_learning() as conn:
        if q:
            like = f"%{q}%"
            rows = conn.execute(
                """
                SELECT * FROM roshei_teivos
                WHERE abbr LIKE ? OR expansion_he LIKE ? OR expansion_en LIKE ? OR category LIKE ?
                ORDER BY category, abbr
                """,
                (like, like, like, like),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM roshei_teivos ORDER BY category, abbr"
            ).fetchall()
        return [dict(r) for r in rows]


def upsert_roshei_teivos(
    abbr: str,
    expansion_he: str,
    expansion_en: str = "",
    category: str = "general",
    prefer_in_voice: bool = True,
) -> None:
    init_roshei_teivos_db()
    clean_abbr = (abbr or "").strip().replace("״", '"').replace("׳", "'")
    if not clean_abbr:
        return
    now = _utc_now()
    with _connect_learning() as conn:
        conn.execute(
            """
            INSERT INTO roshei_teivos (abbr, expansion_he, expansion_en, category, prefer_in_voice, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(abbr) DO UPDATE SET
                expansion_he = excluded.expansion_he,
                expansion_en = excluded.expansion_en,
                category = excluded.category,
                prefer_in_voice = excluded.prefer_in_voice,
                updated_at = excluded.updated_at
            """,
            (
                clean_abbr,
                (expansion_he or "").strip(),
                (expansion_en or "").strip(),
                (category or "general").strip(),
                1 if prefer_in_voice else 0,
                now,
            ),
        )


def delete_roshei_teivos(rt_id: int) -> None:
    init_roshei_teivos_db()
    with _connect_learning() as conn:
        conn.execute("DELETE FROM roshei_teivos WHERE id = ?", (int(rt_id),))




# ---------------------------------------------------------------------------
# Editable Source Aliases / Shorthand Mappings (data/learning.db)
# ---------------------------------------------------------------------------

DEFAULT_SOURCE_ALIASES: List[Tuple[str, str, str, str]] = [
    ("תניא", "לקוטי אמרים תניא", "Tanya", "Chabad / Tanya"),
    ('לקו"א', "לקוטי אמרים תניא", "Tanya", "Chabad / Tanya"),
    ("לקוא", "לקוטי אמרים תניא", "Tanya", "Chabad / Tanya"),
    ('אגה"ק', "אגרת הקודש", "Iggeret HaKodesh", "Tanya"),
    ('אגה"ת', "אגרת התשובה", "Iggeret HaTeshuvah", "Tanya"),
    ('קו"א', "קונטרס אחרון", "Kuntres Acharon", "Tanya"),
    ('סה"מ', "ספר המאמרים", "Sefer HaMaamarim", "Chabad"),
    ('לקו"ש', "לקוטי שיחות", "Likutei Sichos", "Chabad"),
    ("לקוטי שיחות", "לקוטי שיחות", "Likutei Sichos", "Chabad"),
    ('תו"א', "תורה אור", "Torah Ohr", "Chabad"),
    ('לקו"ת', "לקוטי תורה", "Likutei Torah", "Chabad"),
    ('דמ"צ', "דרך מצותיך", "Derech Mitzvosecha", "Chabad"),
    ('שו"ע', "שולחן ערוך", "Shulchan Arukh", "Halacha"),
    ('אדה"ז', "שולחן ערוך הרב", "Shulchan Arukh HaRav", "Halacha"),
    ('משנ"ת', "משנה תורה", "Mishneh Torah", "Rambam"),
]

_HE_NIQQUD_RE = re.compile(r"[\u0591-\u05BD\u05BF-\u05C7]")
_ALIAS_STRIP_RE = re.compile(r'[.,;:?!()\[\]{}—–\-…"״\'׳“”„‘’«»]+')


def normalize_source_alias_key(raw: str) -> str:
    """Normalize an alias or source query for forgiving matching (strip nikud/punct/quotes)."""
    if not raw:
        return ""
    s = raw.replace("\u05BE", " ")
    s = _HE_NIQQUD_RE.sub("", s)
    s = _ALIAS_STRIP_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def init_source_aliases_db() -> None:
    with _connect_learning() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS source_aliases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alias TEXT NOT NULL UNIQUE,
                alias_norm TEXT NOT NULL,
                full_title TEXT NOT NULL,
                sefaria_ref TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_source_aliases_norm ON source_aliases(alias_norm);
            """
        )
        cnt = conn.execute("SELECT COUNT(*) FROM source_aliases").fetchone()[0]
        if cnt == 0:
            now = _utc_now()
            for alias, full_title, sefaria_ref, notes in DEFAULT_SOURCE_ALIASES:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO source_aliases
                        (alias, alias_norm, full_title, sefaria_ref, notes, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alias,
                        normalize_source_alias_key(alias),
                        full_title,
                        sefaria_ref,
                        notes,
                        now,
                    ),
                )


def list_source_aliases(query: str = "") -> List[Dict[str, Any]]:
    init_source_aliases_db()
    q = (query or "").strip()
    with _connect_learning() as conn:
        if q:
            like = f"%{q}%"
            q_norm = f"%{normalize_source_alias_key(q)}%"
            rows = conn.execute(
                """
                SELECT * FROM source_aliases
                WHERE alias LIKE ? OR alias_norm LIKE ? OR full_title LIKE ?
                   OR sefaria_ref LIKE ? OR notes LIKE ?
                ORDER BY alias
                """,
                (like, q_norm, like, like, like),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM source_aliases ORDER BY alias").fetchall()
        return [dict(r) for r in rows]


def upsert_source_alias(
    alias: str,
    full_title: str,
    sefaria_ref: str = "",
    notes: str = "",
    alias_id: Optional[int] = None,
) -> int:
    init_source_aliases_db()
    clean_alias = (alias or "").strip()
    clean_full = (full_title or "").strip()
    if not clean_alias or not clean_full:
        raise ValueError("Both Alias and Full Source Title are required.")
    alias_norm = normalize_source_alias_key(clean_alias)
    now = _utc_now()
    with _connect_learning() as conn:
        if alias_id is not None:
            conn.execute(
                """
                UPDATE source_aliases
                SET alias = ?, alias_norm = ?, full_title = ?, sefaria_ref = ?, notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    clean_alias,
                    alias_norm,
                    clean_full,
                    (sefaria_ref or "").strip(),
                    (notes or "").strip(),
                    now,
                    int(alias_id),
                ),
            )
            return int(alias_id)
        cur = conn.execute(
            """
            INSERT INTO source_aliases (alias, alias_norm, full_title, sefaria_ref, notes, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(alias) DO UPDATE SET
                alias_norm = excluded.alias_norm,
                full_title = excluded.full_title,
                sefaria_ref = excluded.sefaria_ref,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            """,
            (
                clean_alias,
                alias_norm,
                clean_full,
                (sefaria_ref or "").strip(),
                (notes or "").strip(),
                now,
            ),
        )
        return int(cur.lastrowid or 0)


def delete_source_alias(alias_id: int) -> None:
    init_source_aliases_db()
    with _connect_learning() as conn:
        conn.execute("DELETE FROM source_aliases WHERE id = ?", (int(alias_id),))


def resolve_source_alias(query: str) -> Optional[Dict[str, Any]]:
    """
    Resolve a shorthand query (including nikud/punctuation or leading Hebrew prefix
    like בתניא, התניא, תניא,) against user-editable source_aliases.
    """
    init_source_aliases_db()
    norm = normalize_source_alias_key(query)
    if not norm:
        return None
    candidates = [norm]
    if len(norm) >= 3 and norm[0] in ("ב", "ה", "ו", "ל", "מ", "ש", "כ"):
        candidates.append(norm[1:])
    if len(norm) >= 4 and norm[:2] in ("וב", "וה", "ול", "ומ", "וש", "וכ", "שב", "שה", "של", "שמ", "מה"):
        candidates.append(norm[2:])

    with _connect_learning() as conn:
        for cand in candidates:
            row = conn.execute(
                "SELECT * FROM source_aliases WHERE alias_norm = ? ORDER BY id LIMIT 1",
                (cand,),
            ).fetchone()
            if row:
                return dict(row)
    return None


def clear_sefaria_cache_for_key(ref_key: str) -> None:
    """Remove any cached Sefaria entry matching ref_key (case-insensitive)."""
    key = (ref_key or "").strip().lower()
    if not key:
        return
    with _connect_source_bank() as conn:
        conn.execute("DELETE FROM sefaria_cache WHERE lower(ref_key) = ?", (key,))


def list_source_bank_titles() -> List[str]:
    """Return distinct book titles stored in the local source bank."""
    try:
        with _connect_source_bank() as conn:
            rows = conn.execute(
                "SELECT DISTINCT title FROM books WHERE title IS NOT NULL AND trim(title) != '' ORDER BY title"
            ).fetchall()
            return [str(r[0]) for r in rows]
    except Exception:
        return []


def list_cached_sefaria_titles() -> List[Tuple[str, str]]:
    """Return (ref_key, title) pairs from cached Sefaria entries."""
    try:
        with _connect_source_bank() as conn:
            rows = conn.execute("SELECT ref_key, payload_json FROM sefaria_cache").fetchall()
            out: List[Tuple[str, str]] = []
            for r in rows:
                try:
                    payload = json.loads(r[1])
                    title = str(payload.get("title") or payload.get("ref") or "").strip()
                    if title:
                        out.append((str(r[0]), title))
                except Exception:
                    continue
            return out
    except Exception:
        return []


def init_all_dbs() -> None:
    ensure_directories()
    init_learning_db()
    init_roshei_teivos_db()
    init_source_aliases_db()
    init_source_bank_db()
    init_history_db()
