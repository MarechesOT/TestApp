"""Ashkenazi Voice Recognition & Learned Words (Voice & OCR) Panel.

Optimized for 8 GB RAM / Intel Iris Xe (128 MB dedicated VRAM, 3.8 GB shared memory):
- Default mode: Google Gemini online free-tier audio input (0 GPU/VRAM overhead)
- Optional offline fallback: faster-whisper strictly CPU-only (device="cpu",
  compute_type="int8", base ~145 MB or small ~460 MB) with NO CUDA dependency.
- Renames "Glossary" to "Learned Words (Voice & OCR)" with a plain 1-line helper description.
"""

from __future__ import annotations

import gc
import re
import sqlite3
import shutil
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ai_client import AIClientError, transcribe_audio_with_gemini, transcribe_audio_with_groq
from db import (
    PENDING_AUDIO_DIR,
    add_glossary_term,
    ensure_directories,
    apply_deterministic_corrections,
    build_voice_prompt_hints,
    delete_correction,
    delete_glossary_term,
    export_training_dataset_zip,
    extract_corrections_from_diff,
    list_corrections,
    list_glossary,
    list_training_clips,
    get_custom_whisper_model_path,
    validate_whisper_model_dir,
    load_config,
    save_config,
    save_training_clip,
    upsert_correction,
)

SAMPLE_RATE = 16000

SUPPORTED_AUDIO_FILTER = (
    "Audio Files (*.wav *.mp3 *.m4a *.ogg *.flac *.webm *.mp4);;"
    "WAV (*.wav);;MP3 (*.mp3);;M4A (*.m4a);;OGG (*.ogg);;"
    "FLAC (*.flac);;WebM/MP4 (*.webm *.mp4);;All Files (*.*)"
)


def persist_pending_audio(src_path: Path) -> Path:
    """Copy a recorded WAV clip into data/pending_audio/ so audio is never lost on errors."""
    ensure_directories()
    try:
        resolved = src_path.resolve()
        if resolved.parent == PENDING_AUDIO_DIR.resolve():
            return resolved
    except (OSError, sqlite3.Error) as exc:
        QMessageBox.warning(
            self,
            "Learning Sample Not Saved",
            f"The transcript will still be inserted, but the local audio/text sample could not be saved:\n{exc}",
        )
    ext = src_path.suffix.lower() or ".wav"
    dest = PENDING_AUDIO_DIR / f"pending_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}{ext}"
    shutil.copy2(str(src_path), str(dest))
    return dest



def estimate_whisper_tokens(text: str) -> int:
    """Conservative token estimate for Whisper's 224-token initial_prompt budget."""
    if not text:
        return 0
    heb_chars = sum(1 for ch in text if "\u0590" <= ch <= "\u05FF")
    other_chars = len(text) - heb_chars
    return int(round(heb_chars / 2.2 + other_chars / 3.5)) + 1


def pack_whisper_prompt(
    terms: List[str],
    roshei_teivos: Optional[List[str]] = None,
    max_tokens: int = 224,
) -> str:
    """Pack high-priority Chabad/Ashkenazi terms + Roshei Teivos inside Whisper's ~224-token cap.

    Preserves order (put most-recent/most-frequent terms first) and guarantees
    never silently truncating mid-word at the end.
    """
    packed: List[str] = []
    seen = set()
    used_tokens = 0

    candidates = list(terms or []) + list(roshei_teivos or [])
    for raw in candidates:
        term = " ".join(str(raw or "").split()).strip(" ,;")
        if not term:
            continue
        key = term.lower()
        if key in seen:
            continue
        sep_cost = 1 if packed else 0
        cost = estimate_whisper_tokens(term) + sep_cost
        if used_tokens + cost > max_tokens:
            continue
        packed.append(term)
        seen.add(key)
        used_tokens += cost
    return ", ".join(packed)


def build_voice_fallback_order(primary_engine: str, cfg: dict) -> List[str]:
    """Build ordered voice engine cascade: selected -> backup online (if key set) -> whisper."""
    primary = (primary_engine or "gemini").lower().strip()
    groq_key = str(cfg.get("groq_api_key", "")).strip()
    gemini_key = str(cfg.get("gemini_api_key", "")).strip()

    if primary == "custom_whisper":
        # Never silently fall back to another engine when the user explicitly selected their custom model.
        return ["custom_whisper"]

    order: List[str] = []
    if primary == "groq":
        candidates = ["groq", "gemini", "whisper"]
    elif primary == "whisper":
        candidates = ["whisper", "groq", "gemini"]
    else:
        candidates = ["gemini", "groq", "whisper"]

    for cand in candidates:
        if cand == "groq" and not groq_key:
            continue
        if cand == "gemini" and not gemini_key:
            continue
        if cand not in order:
            order.append(cand)
    if not order:
        order.append(primary if primary in ("groq", "gemini", "whisper", "custom_whisper") else "whisper")
    return order


def test_custom_whisper_model(folder_path: str) -> Tuple[bool, str]:
    """Validate and dry-load a fine-tuned CTranslate2 Whisper folder on CPU (int8)."""
    raw = str(folder_path or "").strip()
    if not raw:
        return False, "No custom model folder selected yet. Pick a folder in Settings → Voice & Whisper."
    ok, msg = validate_whisper_model_dir(raw)
    if not ok:
        return False, f"Custom model folder is invalid: {msg}"
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return (
            False,
            "Folder looks valid, but 'faster-whisper' is not installed yet.\n"
            "Run: pip install faster-whisper",
        )
    try:
        _model = WhisperModel(raw, device="cpu", compute_type="int8")
        del _model
    except Exception as exc:
        return False, f"Could not load custom model from folder:\n{exc}"
    return True, "Custom fine-tuned Whisper model loaded cleanly on CPU (int8) ✓"


def compute_pcm_rms(audio_int16) -> float:
    """Compute RMS loudness energy for int16 PCM numpy array."""
    import numpy as np
    if audio_int16.size == 0:
        return 0.0
    samples = audio_int16.astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples)))



PUNCTUATION_COMMANDS = [
    # Multi-word commands FIRST so longer phrases always win
    ("open square bracket", "["),
    ("close square bracket", "]"),
    ("פתח סוגריים מרובעים", "["),
    ("סגור סוגריים מרובעים", "]"),
    ("open parenthesis", "("),
    ("close parenthesis", ")"),
    ("open bracket", "("),
    ("close bracket", ")"),
    ("פתח סוגריים", "("),
    ("סוגריים פותח", "("),
    ("סגור סוגריים", ")"),
    ("סוגריים סוגר", ")"),
    ("exclamation point", "!"),
    ("exclamation mark", "!"),
    ("סימן קריאה", "!"),
    ("question mark", "?"),
    ("siman she'ela", "?"),
    ("siman sheela", "?"),
    ("סימן שאלה", "?"),
    ("נקודה פסיק", ";"),
    ("semi-colon", ";"),
    ("semicolon", ";"),
    ("open quotes", '"'),
    ("open quote", '"'),
    ("close quotes", '"'),
    ("close quote", '"'),
    ("new paragraph", "\n\n"),
    ("פסקה חדשה", "\n\n"),
    ("new line", "\n"),
    ("שורה חדשה", "\n"),
    ("full stop", "."),
    ("נקודתיים", ":"),
    ("nekudatayim", ":"),
    ("nekudayim", ":"),
    ("colon", ":"),
    ("period", "."),
    ("nekudo", "."),
    ("nekuda", "."),
    ("נקודה", "."),
    ("comma", ","),
    ("פסיק", ","),
    ("psik", ","),
    ("koma", ","),
    ("גרשיים", '"'),
    ("מירכאות", '"'),
    ("dash", "—"),
    ("hyphen", "-"),
    ("מקף", "-"),
]

_COMPILED_PUNCT_RULES = [
    (re.compile(r"(?<![A-Za-z0-9\u0590-\u05FF])" + re.escape(phrase) + r"(?![A-Za-z0-9\u0590-\u05FF])", re.IGNORECASE), repl)
    for phrase, repl in sorted(PUNCTUATION_COMMANDS, key=lambda kv: len(kv[0]), reverse=True)
]

PUNCTUATION_CHEATSHEET = (
    "<b>Spoken Punctuation Commands</b> (toggle in Settings → Voice &amp; Whisper)<br><br>"
    "<b>.</b> &nbsp; period / full stop / נקודה / nekuda / nekudo<br>"
    "<b>,</b> &nbsp; comma / פסיק / psik / koma<br>"
    "<b>?</b> &nbsp; question mark / סימן שאלה / siman she'ela<br>"
    "<b>!</b> &nbsp; exclamation mark / exclamation point / סימן קריאה<br>"
    "<b>:</b> &nbsp; colon / נקודתיים / nekudayim / nekudatayim<br>"
    "<b>;</b> &nbsp; semicolon / semi-colon / נקודה פסיק<br>"
    "<b>&quot;</b> &nbsp; open/close quote(s) / גרשיים / מירכאות<br>"
    "<b>( )</b> &nbsp; open/close bracket / parenthesis / פתח/סגור סוגריים<br>"
    "<b>[ ]</b> &nbsp; open/close square bracket / פתח/סגור סוגריים מרובעים<br>"
    "<b>— / -</b> &nbsp; dash / hyphen / מקף<br>"
    "<b>↵</b> &nbsp; new line / שורה חדשה &nbsp;|&nbsp; new paragraph / פסקה חדשה"
)


def apply_voice_punctuation_commands(text: str) -> str:
    """Convert spoken English/Hebrew/Ashkenazi punctuation commands & clean stray spaces."""
    if not text:
        return text
    out = text
    for pattern, repl in _COMPILED_PUNCT_RULES:
        out = pattern.sub(repl, out)
    # Remove spaces before closing punctuation
    out = re.sub(r"[ \t]+([.,?!:;\)\]])", r"\1", out)
    # Remove spaces right after opening brackets
    out = re.sub(r"([\(\[])[ \t]+", r"\1", out)
    # Normalize spaces around newlines while preserving paragraph breaks
    out = re.sub(r"[ \t]*\n[ \t]*", "\n", out)
    # Collapse repeated horizontal spaces
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()

class PauseDetector:
    """Google Docs-style utterance splitter based on RMS speech energy and trailing silence.

    Waits until speech begins (rms >= speech_threshold), then flushes the complete utterance
    once silence persists for `pause_seconds` (or safety cap `max_utterance_seconds`).
    """

    def __init__(
        self,
        speech_threshold: float = 320.0,
        pause_seconds: float = 1.5,
        max_utterance_seconds: float = 25.0,
        min_speech_seconds: float = 0.35,
    ):
        self.speech_threshold = float(speech_threshold)
        self.pause_seconds = float(pause_seconds)
        self.max_utterance_seconds = float(max_utterance_seconds)
        self.min_speech_seconds = float(min_speech_seconds)
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.speech_elapsed = 0.0
        self.silence_elapsed = 0.0
        self.utterance_elapsed = 0.0

    def update(self, rms: float, dt: float) -> str:
        """Feed one audio energy slice of duration `dt` seconds.

        Returns:
          - "idle": waiting for speech
          - "speaking": speech active or brief pause (keep buffering)
          - "flush": pause threshold or safety cap reached -> emit utterance
        """
        dt = max(0.0, float(dt))
        if rms >= self.speech_threshold:
            if not self.in_speech:
                self.in_speech = True
                self.speech_elapsed = 0.0
                self.utterance_elapsed = 0.0
            self.speech_elapsed += dt
            self.utterance_elapsed += dt
            self.silence_elapsed = 0.0
            if self.utterance_elapsed >= self.max_utterance_seconds:
                self.reset()
                return "flush"
            return "speaking"

        if not self.in_speech:
            return "idle"

        self.utterance_elapsed += dt
        self.silence_elapsed += dt
        if self.utterance_elapsed >= self.max_utterance_seconds:
            should_flush = self.speech_elapsed >= self.min_speech_seconds
            self.reset()
            return "flush" if should_flush else "idle"

        if self.silence_elapsed >= self.pause_seconds:
            should_flush = self.speech_elapsed >= self.min_speech_seconds
            self.reset()
            return "flush" if should_flush else "idle"

        return "speaking"


class AudioRecorder:
    """Lightweight thread-safe mic recorder supporting full-clip & live chunked dictation."""

    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._frames: List = []
        self._chunk_frames: List = []
        self._poll_frames: List = []
        self._utterance_frames: List = []
        self._stream = None
        self.is_recording = False

    def start(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "The 'sounddevice' package is not installed.\n"
                "Run: pip install sounddevice soundfile"
            ) from exc

        with self._lock:
            self._frames = []
            self._chunk_frames = []
            self._poll_frames = []
            self._utterance_frames = []

        def callback(indata, frames, time_info, status):
            copied = indata.copy()
            with self._lock:
                self._frames.append(copied)
                self._chunk_frames.append(copied)
                self._poll_frames.append(copied)

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                callback=callback,
            )
            self._stream.start()
            self.is_recording = True
        except Exception as exc:
            self._stream = None
            self.is_recording = False
            raise RuntimeError(f"Could not start microphone recording:\n{exc}") from exc

    def drain_chunk_to_wav(self, min_rms: float = 180.0, min_seconds: float = 0.4):
        """Pop accumulated live audio frames, skip silence via RMS gate, write temp WAV.

        Returns: (wav_path_or_None, was_skipped_silent_bool)
        """
        import numpy as np
        import soundfile as sf

        with self._lock:
            if not self._chunk_frames:
                return None, True
            chunk_list = self._chunk_frames
            self._chunk_frames = []

        audio = np.concatenate(chunk_list, axis=0)
        duration_sec = audio.shape[0] / float(self.sample_rate)
        if duration_sec < min_seconds:
            return None, True
        if compute_pcm_rms(audio) < min_rms:
            return None, True

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        out_path = Path(tmp.name)
        tmp.close()
        sf.write(str(out_path), audio, self.sample_rate, subtype="PCM_16")
        return out_path, False

    def poll_pause_to_wav(self, detector: PauseDetector, force_flush: bool = False):
        """Monitor recent mic audio for speech + trailing pause; return (wav_path_or_None, state)."""
        import numpy as np
        import soundfile as sf

        with self._lock:
            new_frames = self._poll_frames
            self._poll_frames = []

        if new_frames:
            slice_audio = np.concatenate(new_frames, axis=0)
            dt = slice_audio.shape[0] / float(self.sample_rate)
            rms = compute_pcm_rms(slice_audio)
            state = detector.update(rms, dt)
            if state in ("speaking", "flush"):
                self._utterance_frames.append(slice_audio)
        else:
            state = "speaking" if detector.in_speech else "idle"

        if force_flush and self._utterance_frames:
            state = "flush"
            detector.reset()

        if state != "flush" or not self._utterance_frames:
            if state == "idle" and not detector.in_speech:
                # Discard pure silence so buffer stays tiny
                self._utterance_frames = []
            return None, state

        full_utt = np.concatenate(self._utterance_frames, axis=0)
        self._utterance_frames = []
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        out_path = Path(tmp.name)
        tmp.close()
        sf.write(str(out_path), full_utt, self.sample_rate, subtype="PCM_16")
        return out_path, "flush"

    def stop_to_wav(self, out_path: Optional[Path] = None, save_full: bool = True) -> Optional[Path]:
        if not self.is_recording or self._stream is None:
            raise RuntimeError("No active recording to stop.")
        self._stream.stop()
        self._stream.close()
        self._stream = None
        self.is_recording = False

        if not save_full:
            return None

        import numpy as np
        import soundfile as sf

        with self._lock:
            frames = list(self._frames)
        if not frames:
            raise RuntimeError("No audio frames were captured. Check your microphone.")

        audio = np.concatenate(frames, axis=0)
        if out_path is None:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            out_path = Path(tmp.name)
            tmp.close()

        sf.write(str(out_path), audio, self.sample_rate, subtype="PCM_16")
        return out_path


class TranscribeWorker(QThread):
    finished_ok = Signal(str, str, int)
    failed = Signal(str)

    def __init__(
        self,
        audio_path: Path,
        engine: str,
        language_hint: str,
        whisper_model_size: str,
        cached_whisper_holder: dict,
        parent=None,
    ):
        super().__init__(parent)
        self.audio_path = audio_path
        self.engine = engine
        self.language_hint = language_hint
        self.whisper_model_size = whisper_model_size
        self.cached_whisper_holder = cached_whisper_holder
        self.engine_used: str = engine
        self.fallback_note: str = ""

    def run(self) -> None:
        cfg_now = load_config()
        prompt_hints = build_voice_prompt_hints(max_rules=40, max_terms=40)
        use_punct = bool(cfg_now.get("voice_punctuation_commands", True))
        if use_punct:
            punct_hint = (
                "If the speaker dictates punctuation commands (e.g. period/נקודה, comma/פסיק, "
                "question mark/סימן שאלה, open/close bracket/פתח/סגור סוגריים, new line/שורה חדשה), "
                "keep the symbol or exact spoken command phrase cleanly."
            )
            prompt_hints = (prompt_hints + "\n" + punct_hint).strip()
        chain = build_voice_fallback_order(self.engine, cfg_now)
        errors: List[str] = []

        for idx, eng in enumerate(chain):
            try:
                if eng == "custom_whisper":
                    raw = self._transcribe_whisper_cpu(prompt_hints, require_custom=True)
                elif eng == "whisper":
                    raw = self._transcribe_whisper_cpu(prompt_hints, require_custom=False)
                elif eng == "groq":
                    raw = transcribe_audio_with_groq(
                        audio_path=self.audio_path,
                        language_hint=self.language_hint,
                        prompt_hints=prompt_hints,
                        cfg=cfg_now,
                    )
                else:
                    raw = transcribe_audio_with_gemini(
                        audio_path=self.audio_path,
                        language_hint=self.language_hint,
                        prompt_hints=prompt_hints,
                        cfg=cfg_now,
                    )
                self.engine_used = eng
                self.fallback_note = f" (via backup: {eng})" if idx > 0 else ""
                if cfg_now.get("auto_replace_voice_text", False):
                    corrected, applied_count = apply_deterministic_corrections(raw)
                else:
                    corrected, applied_count = raw, 0
                if use_punct:
                    corrected = apply_voice_punctuation_commands(corrected)
                if cfg_now.get("voice_two_pass_cleanup", False):
                    from ai_client import proofread_voice_transcription
                    from db import list_corrections, list_roshei_teivos

                    rules_top = list_corrections()[:25]
                    rt_top = [r for r in list_roshei_teivos() if r.get("prefer_in_voice", 1)][:25]
                    corrected = proofread_voice_transcription(
                        corrected,
                        learned_rules=rules_top,
                        roshei_teivos=rt_top,
                    )
                self.finished_ok.emit(raw, corrected, applied_count)
                return
            except Exception as exc:
                errors.append(f"{eng}: {exc}")

        self.failed.emit(
            "All voice transcription engines failed (your audio is safely preserved — click Retry Last Audio):\n\n"
            + "\n".join(errors)
        )

    def _transcribe_whisper_cpu(self, prompt_hints: str, require_custom: bool = False) -> str:
        cfg_now = load_config()
        custom_dir = get_custom_whisper_model_path(cfg_now)

        if require_custom:
            if not custom_dir:
                raise RuntimeError(
                    "No custom fine-tuned Whisper model folder is set yet.\n"
                    "Please select your unzipped CTranslate2 model folder in Settings → Voice & Whisper."
                )
            ok, msg = validate_whisper_model_dir(custom_dir)
            if not ok:
                raise RuntimeError(
                    f"Custom fine-tuned Whisper model folder is invalid:\n{custom_dir}\n{msg}\n"
                    "Please update it in Settings → Voice & Whisper."
                )
            model_name = custom_dir
        elif custom_dir:
            ok, msg = validate_whisper_model_dir(custom_dir)
            if ok:
                model_name = custom_dir
            else:
                print(
                    f"[WARNING] Invalid custom fine-tuned Whisper folder ({custom_dir}): {msg} "
                    f"Falling back to default '{self.whisper_model_size or 'base'}'."
                )
                model_name = self.whisper_model_size or "base"
        else:
            model_name = self.whisper_model_size or "base"

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Offline mode requires 'faster-whisper' (CPU-only, no CUDA needed).\n"
                "Run: pip install faster-whisper"
            ) from exc
        model = self.cached_whisper_holder.get("model")
        if model is None or self.cached_whisper_holder.get("name") != model_name:
            model = WhisperModel(model_name, device="cpu", compute_type="int8")
            self.cached_whisper_holder["model"] = model
            self.cached_whisper_holder["name"] = model_name

        lang_map = {
            "Hebrew/Aramaic (Ashkenazi)": "he",
            "Yiddish": "yi",
            "English": "en",
        }
        segments, _info = model.transcribe(
            str(self.audio_path),
            language=lang_map.get(self.language_hint),
            initial_prompt=pack_whisper_prompt([t.strip() for t in (prompt_hints or '').split(',') if t.strip()]) if prompt_hints else None,
            beam_size=5,
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        if not text:
            raise RuntimeError("No speech detected in the recording.")
        return text


class VoicePanel(QWidget):
    """Side panel for Learned Words (Voice & OCR), standalone dictation, and dataset export."""

    insert_text_requested = Signal(str)
    stats_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.recorder = AudioRecorder()
        self._last_audio_path: Optional[Path] = None
        self._last_raw_text: str = ""
        self._last_engine_used: str = "groq"
        self._whisper_cache: dict = {"model": None, "name": None}
        self._elapsed_sec = 0
        self._worker: Optional[TranscribeWorker] = None

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick_timer)

        self._build_ui()
        self._load_defaults()
        self.refresh_dictionary()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        tabs = QTabWidget()
        layout.addWidget(tabs)

        # --- Tab 1: Learned Words (Voice & OCR) — shown first for clarity ---
        dict_tab = QWidget()
        dict_layout = QVBoxLayout(dict_tab)

        helper = QLabel(
            "<b>Learned Words (Voice &amp; OCR):</b> "
            "Your saved corrections stay on this PC and guide future recognition. When you accept "
            "an edited transcript below, the app also saves its audio and approved text locally for "
            "your training dataset. Exact spelling corrections can be applied automatically."
        )
        helper.setWordWrap(True)
        helper.setStyleSheet(
            "background: #EBF2FA; border: 1px solid #C6D8EC; border-radius: 7px; padding: 7px; color: #1E3A5F; font-size: 12px;"
        )
        dict_layout.addWidget(helper)

        self.auto_replace_cb = QCheckBox(
            "Automatically apply your exact saved spelling corrections after transcription"
        )
        self.auto_replace_cb.setChecked(bool(load_config().get("auto_replace_voice_text", True)))
        self.auto_replace_cb.toggled.connect(self._on_auto_replace_toggled)
        dict_layout.addWidget(self.auto_replace_cb)

        add_row = QHBoxLayout()
        self.wrong_input = QLineEdit()
        self.wrong_input.setPlaceholderText("Wrong / misread word")
        self.right_input = QLineEdit()
        self.right_input.setPlaceholderText("Correct Hebrew/Yiddish word")
        add_rule_btn = QPushButton("Add Fix")
        add_rule_btn.setProperty("primary", True)
        add_rule_btn.clicked.connect(self._add_manual_rule)
        add_row.addWidget(self.wrong_input)
        add_row.addWidget(self.right_input)
        add_row.addWidget(add_rule_btn)
        dict_layout.addLayout(add_row)

        self.rules_table = QTableWidget(0, 4)
        self.rules_table.setHorizontalHeaderLabels(["Wrong Form", "Correct Form", "Hits", "Type"])
        self.rules_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        dict_layout.addWidget(self.rules_table, 1)

        del_rule_btn = QPushButton("Delete Selected Fix")
        del_rule_btn.clicked.connect(self._delete_selected_rule)
        dict_layout.addWidget(del_rule_btn)

        word_row = QHBoxLayout()
        self.gloss_term_input = QLineEdit()
        self.gloss_term_input.setPlaceholderText("Add a Torah/Chabad word to help recognition")
        self.gloss_note_input = QLineEdit()
        self.gloss_note_input.setPlaceholderText("Optional note")
        add_gloss_btn = QPushButton("Add Word")
        add_gloss_btn.clicked.connect(self._add_learned_word)
        word_row.addWidget(self.gloss_term_input)
        word_row.addWidget(self.gloss_note_input)
        word_row.addWidget(add_gloss_btn)
        dict_layout.addLayout(word_row)

        self.gloss_table = QTableWidget(0, 2)
        self.gloss_table.setHorizontalHeaderLabels(["Learned Word", "Note"])
        self.gloss_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        dict_layout.addWidget(self.gloss_table, 1)

        del_gloss_btn = QPushButton("Delete Selected Word")
        del_gloss_btn.clicked.connect(self._delete_selected_word)
        dict_layout.addWidget(del_gloss_btn)

        tabs.addTab(dict_tab, "Learned Words (Voice & OCR)")

        # --- Tab 2: Voice Lab & Dataset Export ---
        rec_tab = QWidget()
        rec_layout = QVBoxLayout(rec_tab)

        tip = QLabel(
            "Tip: You can dictate directly inside the main Ha'ara editor using the "
            "<b>Record Voice</b> button at the top. Use this tab for audio files or Colab T4 export."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #5F6770; font-size: 11px;")
        rec_layout.addWidget(tip)

        form = QFormLayout()
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("Groq (Whisper Large v3 — accuracy)", "groq")
        self.engine_combo.addItem("Gemini Online Audio (0 VRAM)", "gemini")
        self.engine_combo.addItem("My Fine-Tuned Model (Offline)", "custom_whisper")
        self.engine_combo.addItem("faster-whisper Offline (CPU int8, no CUDA)", "whisper")
        form.addRow("Engine:", self.engine_combo)

        self.lang_combo = QComboBox()
        self.lang_combo.addItems([
            "Hebrew/Aramaic (Ashkenazi)",
            "Mixed Hebrew/Aramaic/Yiddish/English",
            "Yiddish",
            "English",
        ])
        self.lang_combo.currentTextChanged.connect(self._on_language_changed)
        form.addRow("Language:", self.lang_combo)
        rec_layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.record_btn = QPushButton("🎙 Record")
        self.record_btn.setProperty("success", True)
        self.record_btn.clicked.connect(self._toggle_recording)

        self.import_wav_btn = QPushButton("Upload Audio…")
        self.import_wav_btn.clicked.connect(self._transcribe_existing_file)

        self.unload_btn = QPushButton("Free RAM")
        self.unload_btn.clicked.connect(self._unload_whisper)

        self.retry_btn = QPushButton("↻ Retry Last Audio")
        self.retry_btn.setVisible(False)
        self.retry_btn.setProperty("danger", True)
        self.retry_btn.clicked.connect(self._retry_last_audio)

        btn_row.addWidget(self.record_btn, 1)
        btn_row.addWidget(self.import_wav_btn)
        btn_row.addWidget(self.unload_btn)
        rec_layout.addLayout(btn_row)
        rec_layout.addWidget(self.retry_btn)

        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #5F6770; font-size: 11px;")
        rec_layout.addWidget(self.status_label)

        rec_layout.addWidget(QLabel("Raw Transcript:"))
        self.raw_edit = QTextEdit()
        self.raw_edit.setReadOnly(True)
        self.raw_edit.setLayoutDirection(Qt.RightToLeft)
        self.raw_edit.setMaximumHeight(85)
        rec_layout.addWidget(self.raw_edit)

        rec_layout.addWidget(QLabel("Editable Transcript:"))
        self.corrected_edit = QTextEdit()
        self.corrected_edit.setLayoutDirection(Qt.RightToLeft)
        self.corrected_edit.setMinimumHeight(95)
        rec_layout.addWidget(self.corrected_edit, 1)

        self.save_insert_btn = QPushButton("Use Edited Transcript & Save Learning Sample")
        self.save_insert_btn.setProperty("primary", True)
        self.save_insert_btn.clicked.connect(self._learn_save_and_insert)
        rec_layout.addWidget(self.save_insert_btn)

        self.export_btn = QPushButton("Export Training Dataset (JSONL/ZIP)")
        self.export_btn.clicked.connect(self._export_dataset)
        rec_layout.addWidget(self.export_btn)

        self.dataset_label = QLabel("")
        self.dataset_label.setStyleSheet("color: #5F6770; font-size: 11px;")
        rec_layout.addWidget(self.dataset_label)

        tabs.addTab(rec_tab, "Voice Lab & Export")

    def _on_auto_replace_toggled(self, checked: bool) -> None:
        cfg = load_config()
        cfg["auto_replace_voice_text"] = bool(checked)
        save_config(cfg)

    def _on_language_changed(self, language: str) -> None:
        cfg = load_config()
        cfg["voice_language"] = language
        save_config(cfg)

    def _load_defaults(self) -> None:
        cfg = load_config()
        self.auto_replace_cb.setChecked(bool(cfg.get('auto_replace_voice_text', True)))
        idx = self.engine_combo.findData(cfg.get("voice_engine", "groq"))
        if idx >= 0:
            self.engine_combo.setCurrentIndex(idx)
        language_idx = self.lang_combo.findText(
            cfg.get("voice_language", "Hebrew/Aramaic (Ashkenazi)")
        )
        if language_idx >= 0:
            self.lang_combo.setCurrentIndex(language_idx)
        self._update_dataset_count()

    def _update_dataset_count(self) -> None:
        clips = list_training_clips()
        rules = list_corrections()
        self.dataset_label.setText(
            f"Saved clips for Colab T4 fine-tuning: {len(clips)} · Learned fixes: {len(rules)}"
        )

    def _tick_timer(self) -> None:
        self._elapsed_sec += 1
        mins, secs = divmod(self._elapsed_sec, 60)
        self.record_btn.setText(f"Stop ({mins:02d}:{secs:02d})")

    def _toggle_recording(self) -> None:
        if not self.recorder.is_recording:
            try:
                self.recorder.start()
                self._elapsed_sec = 0
                self.record_btn.setText("Stop (00:00)")
                self.status_label.setText("Recording… click Stop when done.")
                self._timer.start()
            except Exception as exc:
                QMessageBox.warning(self, "Microphone Unavailable", str(exc))
        else:
            self._timer.stop()
            self.record_btn.setText("🎙 Record")
            try:
                wav = persist_pending_audio(self.recorder.stop_to_wav())
                self._start_transcription(wav)
            except Exception as exc:
                QMessageBox.warning(self, "Recording Error", str(exc))

    def _transcribe_existing_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Audio File", "", SUPPORTED_AUDIO_FILTER)
        if path:
            self._start_transcription(Path(path))

    def _start_transcription(self, audio_path: Path) -> None:
        cfg = load_config()
        engine = self.engine_combo.currentData()
        self._last_audio_path = audio_path
        self._last_engine_used = engine
        self.record_btn.setEnabled(False)
        self.import_wav_btn.setEnabled(False)
        self.status_label.setText("Transcribing…")
        self._worker = TranscribeWorker(
            audio_path=audio_path,
            engine=engine,
            language_hint=self.lang_combo.currentText(),
            whisper_model_size=cfg.get("whisper_model", "base"),
            cached_whisper_holder=self._whisper_cache,
            parent=self,
        )
        self._worker.finished_ok.connect(self._on_transcribed)
        self._worker.failed.connect(self._on_transcribe_failed)
        self._worker.start()

    def _retry_last_audio(self) -> None:
        if self._last_audio_path and self._last_audio_path.exists():
            self._start_transcription(self._last_audio_path)

    def _on_transcribed(self, raw_text: str, corrected_text: str, rules_applied: int) -> None:
        self.record_btn.setEnabled(True)
        self.import_wav_btn.setEnabled(True)
        self.retry_btn.setVisible(False)
        self._last_raw_text = raw_text
        note = getattr(self._worker, "fallback_note", "") if self._worker else ""
        if self._worker:
            self._last_engine_used = getattr(self._worker, "engine_used", self._last_engine_used)
        self.raw_edit.setPlainText(raw_text)
        self.corrected_edit.setPlainText(corrected_text)
        self.status_label.setText(f"Done{note}! Applied {rules_applied} learned fix(es).")

    def _on_transcribe_failed(self, err: str) -> None:
        self.record_btn.setEnabled(True)
        self.import_wav_btn.setEnabled(True)
        if self._last_audio_path and self._last_audio_path.exists():
            self.retry_btn.setVisible(True)
        self.status_label.setText("Failed — audio saved. Click 'Retry Last Audio' to try again.")
        QMessageBox.warning(self, "Transcription Error", err)

    def _learn_save_and_insert(self) -> None:
        edited = self.corrected_edit.toPlainText().strip()
        if not edited:
            return
        new_rules = 0
        if self._last_raw_text:
            for wrong, right in extract_corrections_from_diff(self._last_raw_text, edited):
                upsert_correction(wrong, right, category="voice_diff", source="voice")
                new_rules += 1
        if self._last_audio_path and self._last_audio_path.exists():
            try:
                save_training_clip(
                    self._last_audio_path,
                    self._last_raw_text or edited,
                    edited,
                    language_hint=self.lang_combo.currentText(),
                    engine_used=self._last_engine_used,
                )
            except (OSError, sqlite3.Error) as exc:
                QMessageBox.warning(
                    self,
                    "Learning Sample Not Saved",
                    f"The transcript will still be inserted, but the local audio/text sample could not be saved:\n{exc}",
                )
        self.insert_text_requested.emit(edited + " ")
        self.refresh_dictionary()
        self._update_dataset_count()
        self.stats_changed.emit()
        self.status_label.setText(f"Inserted & learned {new_rules} new fix(es).")

    def _export_dataset(self) -> None:
        if not list_training_clips():
            QMessageBox.information(self, "No Clips Yet", "Record at least one clip first.")
            return
        zip_path, count = export_training_dataset_zip()
        QMessageBox.information(
            self,
            "Dataset Exported",
            f"Exported {count} clip(s) to:\n{zip_path}\n\n"
            "Upload this ZIP to Google Colab (free T4 GPU) for Ashkenazi Whisper LoRA fine-tuning.",
        )

    def _unload_whisper(self) -> None:
        if self._whisper_cache.get("model") is not None:
            self._whisper_cache["model"] = None
            self._whisper_cache["name"] = None
            gc.collect()
            self.status_label.setText("Offline faster-whisper unloaded from RAM.")
        else:
            self.status_label.setText("No offline Whisper model loaded.")

    def refresh_dictionary(self) -> None:
        rules = list_corrections()
        self.rules_table.setRowCount(len(rules))
        for r_idx, row in enumerate(rules):
            item_w = QTableWidgetItem(row["wrong_form"])
            item_w.setData(Qt.UserRole, row["id"])
            self.rules_table.setItem(r_idx, 0, item_w)
            self.rules_table.setItem(r_idx, 1, QTableWidgetItem(row["right_form"]))
            self.rules_table.setItem(r_idx, 2, QTableWidgetItem(str(row["hit_count"])))
            badge = "OCR" if row["source"] == "ocr" else ("Manual" if row["source"] == "manual" else "Voice")
            self.rules_table.setItem(r_idx, 3, QTableWidgetItem(badge))

        terms = list_glossary()
        self.gloss_table.setRowCount(len(terms))
        for r_idx, row in enumerate(terms):
            item_t = QTableWidgetItem(row["term"])
            item_t.setData(Qt.UserRole, row["id"])
            self.gloss_table.setItem(r_idx, 0, item_t)
            self.gloss_table.setItem(r_idx, 1, QTableWidgetItem(row["notes"]))
        self._update_dataset_count()

    def _add_manual_rule(self) -> None:
        w, r = self.wrong_input.text().strip(), self.right_input.text().strip()
        if w and r:
            upsert_correction(w, r, category="manual", source="manual")
            self.wrong_input.clear()
            self.right_input.clear()
            self.refresh_dictionary()
            self.stats_changed.emit()

    def _delete_selected_rule(self) -> None:
        row = self.rules_table.currentRow()
        if row >= 0 and self.rules_table.item(row, 0):
            delete_correction(int(self.rules_table.item(row, 0).data(Qt.UserRole)))
            self.refresh_dictionary()
            self.stats_changed.emit()

    def _add_learned_word(self) -> None:
        term = self.gloss_term_input.text().strip()
        if term:
            add_glossary_term(term, self.gloss_note_input.text().strip())
            self.gloss_term_input.clear()
            self.gloss_note_input.clear()
            self.refresh_dictionary()

    def _delete_selected_word(self) -> None:
        row = self.gloss_table.currentRow()
        if row >= 0 and self.gloss_table.item(row, 0):
            delete_glossary_term(int(self.gloss_table.item(row, 0).data(Qt.UserRole)))
            self.refresh_dictionary()
