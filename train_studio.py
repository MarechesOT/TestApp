"""Read-to-Train Voice Studio & Import Full Recording for Ma'areches Kovetz Ha'aros.

Supports two workflows producing exact (audio.wav, exact_text) pairs in
`data/training_dataset/` for `colab_whisper_finetune.ipynb`:
1. Read Cards — paste text or load a Saved Ha'ara, record short RTL cards at your PC.
2. Import Full Recording (Phone / Audio File) — import .wav/.mp3/.m4a/.ogg/.flac/.webm/.mp4,
   auto-split on natural pauses into ~3-15s clips, align pasted text or auto-draft
   transcripts via Groq/Gemini, review/play/edit each clip, and save all to dataset.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from db import (
    AUDIO_DIR,
    CLIPS_DIR,
    EXPORTS_DIR,
    TRAINING_DIR,
    ensure_directories,
    export_training_dataset_zip,
    import_training_dataset_zip,
    list_haara_records,
    list_training_clips,
    load_config,
    save_training_clip,
)
from voice_engine import AudioRecorder

TARGET_MINUTES = 20.0
SUPPORTED_AUDIO_FILTER = (
    "Audio Files (*.wav *.mp3 *.m4a *.ogg *.flac *.webm *.mp4);;All Files (*)"
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?׃;:])\s+|\n+")


def split_into_reading_cards(
    text: str,
    min_words: int = 8,
    max_words: int = 25,
) -> List[str]:
    """Split text into comfortable short RTL reading cards (~15-25 words each)."""
    raw = (text or "").strip()
    if not raw:
        return []
    raw = re.sub(
        r"\[\[\s*(?:הערה|מ\"מ|מ״מ|מראה מקום|haara|note)\s*:\s*([^\]|]+)(?:\|\s*([^\]]+))?\]\]",
        r"\1 \2",
        raw,
    )
    segments = [s.strip() for s in _SENT_SPLIT_RE.split(raw) if s.strip()]
    cards: List[str] = []
    buf: List[str] = []

    def _word_count(items: List[str]) -> int:
        return sum(len(x.split()) for x in items)

    for seg in segments:
        words = seg.split()
        if len(words) > max_words:
            if buf:
                cards.append(" ".join(buf))
                buf = []
            chunk_size = 20
            for i in range(0, len(words), chunk_size):
                piece = " ".join(words[i:i + chunk_size]).strip()
                if piece:
                    cards.append(piece)
            continue

        if buf and (_word_count(buf) + len(words) > max_words):
            cards.append(" ".join(buf))
            buf = [seg]
        else:
            buf.append(seg)
            if _word_count(buf) >= max(min_words, 16):
                cards.append(" ".join(buf))
                buf = []

    if buf:
        cards.append(" ".join(buf))

    return cards


def split_audio_on_pauses(
    samples,
    sample_rate: int = 16000,
    min_silence_sec: float = 0.55,
    min_clip_sec: float = 2.0,
    max_clip_sec: float = 15.0,
    rms_threshold: float = 0.015,
) -> List[Tuple[float, float]]:
    """Split mono float audio samples into (start_sec, end_sec) phrase clips on natural pauses.

    Skips empty silence and caps overly long uninterrupted stretches by cutting at the
    quietest local frame near `max_clip_sec`.
    """
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return []

    frame_sec = 0.1
    frame_len = max(1, int(round(sample_rate * frame_sec)))
    num_frames = (arr.size + frame_len - 1) // frame_len

    rms = np.zeros(num_frames, dtype=np.float32)
    for i in range(num_frames):
        seg = arr[i * frame_len:(i + 1) * frame_len]
        rms[i] = float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0

    # Adaptive floor so quiet phone recordings still split cleanly
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak < 1e-5:
        return []
    eff_thresh = min(rms_threshold, max(0.004, peak * 0.12))

    is_speech = rms >= eff_thresh
    if not np.any(is_speech):
        return []

    min_sil_frames = max(1, int(round(min_silence_sec / frame_sec)))
    raw_spans: List[Tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    sil_run = 0

    for i, sp in enumerate(is_speech):
        if sp:
            if not in_seg:
                in_seg = True
                seg_start = i
            sil_run = 0
        else:
            if in_seg:
                sil_run += 1
                if sil_run >= min_sil_frames:
                    seg_end = i - sil_run + 1
                    if seg_end > seg_start:
                        raw_spans.append((seg_start, seg_end))
                    in_seg = False
                    sil_run = 0

    if in_seg:
        seg_end = num_frames - sil_run
        if seg_end > seg_start:
            raw_spans.append((seg_start, seg_end))

    # Split spans longer than max_clip_sec at the quietest local frame
    max_frames = max(10, int(round(max_clip_sec / frame_sec)))
    min_frames = max(1, int(round(min_clip_sec / frame_sec)))
    refined: List[Tuple[int, int]] = []

    for s_f, e_f in raw_spans:
        cur = s_f
        while (e_f - cur) > max_frames:
            search_lo = cur + max(min_frames, max_frames // 2)
            search_hi = min(e_f - min_frames, cur + max_frames)
            if search_hi <= search_lo:
                cut = cur + max_frames
            else:
                local_rms = rms[search_lo:search_hi]
                cut = search_lo + int(np.argmin(local_rms))
            refined.append((cur, cut))
            cur = cut
        if e_f > cur:
            refined.append((cur, e_f))

    # Merge tiny trailing/adjacent fragments if short
    total_dur = arr.size / float(sample_rate)
    merged: List[Tuple[int, int]] = []
    for s_f, e_f in refined:
        dur_f = e_f - s_f
        if merged and dur_f < min_frames and (e_f - merged[-1][0]) <= max_frames:
            merged[-1] = (merged[-1][0], e_f)
        elif dur_f >= max(1, min_frames // 2):
            merged.append((s_f, e_f))

    # Add small 0.1s padding without overflowing file bounds
    clips: List[Tuple[float, float]] = []
    for s_f, e_f in merged:
        t0 = max(0.0, s_f * frame_sec - 0.08)
        t1 = min(total_dur, e_f * frame_sec + 0.08)
        if (t1 - t0) >= max(0.8, min_clip_sec * 0.5):
            clips.append((round(t0, 2), round(t1, 2)))
    return clips


def align_text_to_clips(full_text: str, clip_count: int) -> List[str]:
    """Distribute split sentences/lines of `full_text` evenly across `clip_count` clips."""
    if clip_count <= 0:
        return []
    raw = (full_text or "").strip()
    if not raw:
        return [""] * clip_count

    # Prefer explicit non-empty lines if the user provided line-per-clip text
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) == clip_count:
        return lines

    # Otherwise split into sentences/short phrases
    units = split_into_reading_cards(raw, min_words=4, max_words=22)
    if not units:
        return [""] * clip_count

    if len(units) == clip_count:
        return units

    if len(units) < clip_count:
        # Place each unit in order; leave trailing clips blank for quick review
        return units + [""] * (clip_count - len(units))

    # More units than clips: group contiguous units proportionally
    out: List[str] = []
    n = len(units)
    for i in range(clip_count):
        lo = int(round(i * n / clip_count))
        hi = int(round((i + 1) * n / clip_count))
        hi = max(hi, lo + 1)
        out.append(" ".join(units[lo:hi]).strip())
    return out


def load_audio_16k_mono(audio_path: Path):
    """Load any supported audio file as (float32_mono_16k_array, 16000)."""
    import numpy as np

    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            cmd = [
                ffmpeg_bin, "-y", "-i", str(src),
                "-ac", "1", "-ar", "16000", "-f", "wav", str(tmp_wav),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            import soundfile as sf

            data, sr = sf.read(str(tmp_wav), dtype="float32")
            return np.asarray(data, dtype=np.float32).reshape(-1), int(sr)
        finally:
            try:
                tmp_wav.unlink(missing_ok=True)
            except Exception:
                pass

    # Fallback: soundfile directly (works natively for .wav, .flac, .ogg)
    try:
        import soundfile as sf

        data, sr = sf.read(str(src), dtype="float32")
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if sr != 16000 and arr.size > 1:
            new_len = max(1, int(round(arr.size * 16000.0 / float(sr))))
            old_x = np.linspace(0.0, 1.0, num=arr.size)
            new_x = np.linspace(0.0, 1.0, num=new_len)
            arr = np.interp(new_x, old_x, arr).astype(np.float32)
            sr = 16000
        return arr, int(sr)
    except Exception as exc:
        raise RuntimeError(
            "Could not decode this audio format without ffmpeg.\n"
            "Install ffmpeg on Windows (or convert the recording to .wav / .flac / .ogg).\n"
            f"Details: {exc}"
        ) from exc


def get_training_stats() -> Dict[str, float]:
    """Return total recorded/imported clip count and estimated total minutes."""
    ensure_directories()
    clip_count = 0
    total_sec = 0.0
    db_clips = list_training_clips()
    if db_clips:
        for row in db_clips:
            clip_count += 1
            txt = str(row.get("corrected_transcript") or row.get("raw_transcript") or "")
            total_sec += max(2.0, len(txt.split()) * 0.42)
    else:
        meta_path = TRAINING_DIR / "metadata.jsonl"
        if meta_path.exists():
            for line in meta_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    clip_count += 1
                    if "duration_sec" in obj:
                        total_sec += float(obj["duration_sec"] or 0.0)
                    else:
                        txt = str(obj.get("text") or obj.get("corrected_text") or "")
                        total_sec += max(2.0, len(txt.split()) * 0.42)
                except Exception:
                    continue
    return {
        "clips": float(clip_count),
        "minutes": round(total_sec / 60.0, 2),
        "seconds": round(total_sec, 1),
    }


def export_training_zip(out_path: Optional[Path] = None) -> Path:
    """Bundle all DB-tracked clips (clips/ & audio/) + metadata.jsonl into a Colab-ready ZIP."""
    dest = out_path or (EXPORTS_DIR / "ashkenazi_voice_training_dataset.zip")
    zip_path, _count = export_training_dataset_zip(out_path=dest)
    return zip_path


class _AutoDraftClipsWorker(QThread):
    """Background worker transcribing sliced phone clips via Groq or Gemini."""

    clip_done = Signal(int, str)
    finished_all = Signal(int, int)

    def __init__(self, clip_paths: List[Path], parent=None):
        super().__init__(parent)
        self.clip_paths = clip_paths

    def run(self) -> None:
        cfg = load_config()
        groq_key = str(cfg.get("groq_api_key", "") or "").strip()
        gem_key = str(cfg.get("gemini_api_key", "") or "").strip()
        ok_count = 0
        fail_count = 0

        for idx, cp in enumerate(self.clip_paths):
            text = ""
            try:
                if groq_key:
                    from ai_client import transcribe_audio_with_groq

                    text = transcribe_audio_with_groq(
                        cp,
                        api_key=groq_key,
                        model=cfg.get("groq_voice_model", "whisper-large-v3"),
                    )
                elif gem_key:
                    from ai_client import transcribe_audio_with_gemini

                    text = transcribe_audio_with_gemini(
                        cp,
                        api_key=gem_key,
                        model=cfg.get("gemini_model", "gemini-3.5-flash-lite"),
                    )
                else:
                    raise RuntimeError("No Groq or Gemini API key configured in Settings.")
                ok_count += 1
            except Exception:
                fail_count += 1
            self.clip_done.emit(idx, (text or "").strip())
        self.finished_all.emit(ok_count, fail_count)


class TrainVoiceStudioDialog(QDialog):
    """Read-to-Train dialog supporting both live cards & full phone recording imports."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Train My Voice — Read-to-Train Studio")
        self.resize(740, 600)
        self.setMinimumSize(520, 440)

        self._cards: List[str] = []
        self._card_idx = 0
        self._recorder = AudioRecorder()
        self._current_wav: Optional[Path] = None
        self._elapsed = 0

        # Import Full Recording state
        self._import_audio_path: Optional[Path] = None
        self._sliced_temp_dir: Optional[Path] = None
        self._sliced_clips: List[Dict] = []  # [{"path": Path, "start": float, "end": float, "text": str}]
        self._draft_worker: Optional[_AutoDraftClipsWorker] = None

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

        self._build_ui()
        self._refresh_stats()
        self._load_saved_haaros_choices()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Stats & 20-minute progress bar
        stats_row = QHBoxLayout()
        self.stats_label = QLabel("Recorded: 0 clips (~0.0 / 20 min)")
        self.stats_label.setStyleSheet("font-weight: 600;")
        stats_row.addWidget(self.stats_label)
        stats_row.addStretch(1)
        self.export_zip_btn = QPushButton("Export Training Dataset ZIP")
        self.load_zip_btn = QPushButton("Load Training Set (ZIP)")
        self.load_zip_btn.clicked.connect(self._import_zip)
        stats_row.addWidget(self.load_zip_btn)

        self.export_zip_btn.clicked.connect(self._export_zip)
        stats_row.addWidget(self.export_zip_btn)
        layout.addLayout(stats_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.howto_btn = QPushButton("▸ How Fine-Tuning Works (Step-by-Step)")
        self.howto_btn.setCheckable(True)
        self.howto_btn.setStyleSheet(
            "text-align: left; font-weight: 600; color: #1E3A5F; "
            "background: #F4F6FA; border: 1px solid #D4DCE8; border-radius: 6px; padding: 4px 10px;"
        )
        self.howto_panel = QLabel(
            "<b>How Fine-Tuning Works (Step-by-Step):</b><br>"
            "1. Record in the app, import phone recordings (<b>Import Full Recording</b>), "
            "or import Phrase Trainer / merged ZIPs (<b>Load Training Set (ZIP)</b>).<br>"
            "2. Click <b>Export Training Dataset ZIP</b>, name it "
            "<code>ashkenazi_voice_training_dataset.zip</code>, and upload it to the "
            "<b>root of My Drive</b>.<br>"
            "3. Open <code>colab_whisper_finetune (correct version).ipynb</code> in Google Colab, "
            "set <b>Runtime → Change runtime type → T4 GPU</b>, and run all cells.<br>"
            "4. Download and unzip the exported model folder into "
            "<code>data/whisper_finetuned/</code>, then click <b>Browse…</b> next to "
            "<b>Custom Fine-Tuned Model Folder</b> in <b>Settings → Voice &amp; Whisper</b>.<br>"
            "5. Keep your <code>data/</code> folder when upgrading app versions so recordings "
            "and learned words stay intact."
        )
        self.howto_panel.setWordWrap(True)
        self.howto_panel.setVisible(False)
        self.howto_panel.setStyleSheet(
            "background: #FAFBFD; border: 1px solid #DCE3EE; border-radius: 6px; "
            "padding: 8px 10px; font-size: 11px; color: #2B3442;"
        )
        def _toggle_howto(checked: bool) -> None:
            self.howto_panel.setVisible(checked)
            self.howto_btn.setText(
                ("▾ " if checked else "▸ ") + "How Fine-Tuning Works (Step-by-Step)"
            )
        self.howto_btn.toggled.connect(_toggle_howto)
        layout.addWidget(self.howto_btn)
        layout.addWidget(self.howto_panel)

        tabs = QTabWidget()
        layout.addWidget(tabs, 1)

        # --- Tab 1: Read Cards ---
        cards_tab = QWidget()
        c_layout = QVBoxLayout(cards_tab)
        c_layout.setContentsMargins(8, 8, 8, 8)
        c_layout.setSpacing(6)

        src_row = QHBoxLayout()
        src_row.addWidget(QLabel("Load Saved Ha'ara:"))
        self.haara_combo = QComboBox()
        self.haara_combo.setMinimumWidth(160)
        src_row.addWidget(self.haara_combo, 1)
        load_haara_btn = QPushButton("Load")
        load_haara_btn.clicked.connect(self._load_selected_haara)
        src_row.addWidget(load_haara_btn)
        c_layout.addLayout(src_row)

        self.source_edit = QTextEdit()
        self.source_edit.setLayoutDirection(Qt.RightToLeft)
        self.source_edit.setMaximumHeight(90)
        self.source_edit.setPlaceholderText("Paste any Hebrew/Yiddish/English text here (Sefaria, Maamar, Ha'ara), then click Split into Cards…")
        c_layout.addWidget(self.source_edit)

        split_btn = QPushButton("Split into Reading Cards")
        split_btn.setProperty("primary", True)
        split_btn.clicked.connect(self._split_text)
        c_layout.addWidget(split_btn)

        card_hdr = QHBoxLayout()
        self.card_counter = QLabel("Card 0 of 0")
        self.card_counter.setStyleSheet("font-weight: 600; color: #1E3A5F;")
        card_hdr.addWidget(self.card_counter)
        card_hdr.addStretch(1)
        self.rec_status = QLabel("Ready")
        self.rec_status.setObjectName("PillInfo")
        card_hdr.addWidget(self.rec_status)
        c_layout.addLayout(card_hdr)

        self.card_view = QTextEdit()
        self.card_view.setLayoutDirection(Qt.RightToLeft)
        self.card_view.setFont(QFont("Frank Ruhl Libre", 20))
        self.card_view.setMinimumHeight(100)
        self.card_view.setPlaceholderText("Reading card will appear here. You can tweak the exact words before saving.")
        c_layout.addWidget(self.card_view, 1)

        ctrl_row = QHBoxLayout()
        self.rec_btn = QPushButton("Record")
        self.rec_btn.setProperty("success", True)
        self.rec_btn.clicked.connect(self._toggle_record)
        ctrl_row.addWidget(self.rec_btn)

        self.rerecord_btn = QPushButton("Re-record")
        self.rerecord_btn.setEnabled(False)
        self.rerecord_btn.clicked.connect(self._rerecord)
        ctrl_row.addWidget(self.rerecord_btn)

        self.play_btn = QPushButton("Play Back")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._play_back)
        ctrl_row.addWidget(self.play_btn)

        ctrl_row.addStretch(1)

        self.skip_btn = QPushButton("Skip")
        self.skip_btn.clicked.connect(self._next_card)
        ctrl_row.addWidget(self.skip_btn)

        self.save_next_btn = QPushButton("Save & Next")
        self.save_next_btn.setProperty("primary", True)
        self.save_next_btn.setEnabled(False)
        self.save_next_btn.clicked.connect(self._save_and_next)
        ctrl_row.addWidget(self.save_next_btn)

        c_layout.addLayout(ctrl_row)
        tabs.addTab(cards_tab, "Read Cards")

        # --- Tab 2: Import Full Recording (Phone / Audio File) ---
        imp_tab = QWidget()
        i_layout = QVBoxLayout(imp_tab)
        i_layout.setContentsMargins(8, 8, 8, 8)
        i_layout.setSpacing(6)

        imp_note = QLabel(
            "Record on your phone anywhere (.m4a, .mp3, .wav, .ogg, .flac, .webm, .mp4), "
            "then auto-split on natural pauses into ~3–15s training clips."
        )
        imp_note.setWordWrap(True)
        imp_note.setStyleSheet("color: #555; font-size: 11px;")
        i_layout.addWidget(imp_note)

        file_row = QHBoxLayout()
        choose_btn = QPushButton("Choose Audio File…")
        choose_btn.clicked.connect(self._choose_import_audio)
        file_row.addWidget(choose_btn)
        self.import_file_label = QLabel("No file selected")
        self.import_file_label.setStyleSheet("color: #444;")
        file_row.addWidget(self.import_file_label, 1)
        i_layout.addLayout(file_row)

        self.import_text_edit = QTextEdit()
        self.import_text_edit.setLayoutDirection(Qt.RightToLeft)
        self.import_text_edit.setMaximumHeight(82)
        self.import_text_edit.setPlaceholderText(
            "Optional: paste the exact text you read (lines/sentences will align to clips). "
            "Or leave blank and use Auto-Draft Transcripts (AI) below."
        )
        i_layout.addWidget(self.import_text_edit)

        action_row = QHBoxLayout()
        self.slice_btn = QPushButton("Split Recording on Pauses")
        self.slice_btn.setProperty("primary", True)
        self.slice_btn.clicked.connect(self._slice_full_recording)
        action_row.addWidget(self.slice_btn)

        self.auto_draft_btn = QPushButton("Auto-Draft Transcripts (AI)")
        self.auto_draft_btn.setEnabled(False)
        self.auto_draft_btn.setToolTip("Use your configured Groq/Gemini key to draft text for each sliced clip")
        self.auto_draft_btn.clicked.connect(self._auto_draft_transcripts)
        action_row.addWidget(self.auto_draft_btn)

        action_row.addStretch(1)
        self.import_status_label = QLabel("")
        self.import_status_label.setStyleSheet("color: #1E3A5F; font-size: 11px;")
        action_row.addWidget(self.import_status_label)
        i_layout.addLayout(action_row)

        self.clips_table = QTableWidget(0, 4)
        self.clips_table.setHorizontalHeaderLabels(["#", "Duration", "Transcript (editable)", "Play"])
        self.clips_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.clips_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.clips_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.clips_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        i_layout.addWidget(self.clips_table, 1)

        save_all_row = QHBoxLayout()
        save_all_row.addStretch(1)
        self.save_all_clips_btn = QPushButton("Add All to Training Dataset")
        self.save_all_clips_btn.setProperty("success", True)
        self.save_all_clips_btn.setEnabled(False)
        self.save_all_clips_btn.clicked.connect(self._save_all_sliced_clips)
        save_all_row.addWidget(self.save_all_clips_btn)
        i_layout.addLayout(save_all_row)

        tabs.addTab(imp_tab, "Import Full Recording")

    # --- Tab 1: Read Cards ---

    def _load_saved_haaros_choices(self) -> None:
        self.haara_combo.clear()
        for rec in list_haara_records(limit=100):
            self.haara_combo.addItem(f"{rec.get('title', 'Untitled')}", rec)

    def _load_selected_haara(self) -> None:
        rec = self.haara_combo.currentData()
        if isinstance(rec, dict):
            self.source_edit.setPlainText(str(rec.get("body", "")))
            self._split_text()

    def _split_text(self) -> None:
        cards = split_into_reading_cards(self.source_edit.toPlainText())
        if not cards:
            QMessageBox.information(self, "No Text", "Paste or load some text first.")
            return
        self._cards = cards
        self._card_idx = 0
        self._show_card()

    def _show_card(self) -> None:
        self._current_wav = None
        self.play_btn.setEnabled(False)
        self.rerecord_btn.setEnabled(False)
        self.save_next_btn.setEnabled(False)
        if not self._cards or self._card_idx >= len(self._cards):
            self.card_counter.setText("All cards done!")
            self.card_view.clear()
            self.rec_status.setText("Done")
            return
        self.card_counter.setText(f"Card {self._card_idx + 1} of {len(self._cards)}")
        self.card_view.setPlainText(self._cards[self._card_idx])
        self.rec_status.setText("Ready")

    def _tick(self) -> None:
        self._elapsed += 1
        self.rec_status.setText(f"Recording {self._elapsed}s…")

    def _toggle_record(self) -> None:
        if not self._cards:
            self._split_text()
            if not self._cards:
                return
        if not self._recorder.is_recording:
            try:
                self._recorder.start()
                self._elapsed = 0
                self._timer.start()
                self.rec_btn.setText("Stop")
                self.rec_btn.setProperty("danger", True)
                self.rec_btn.setProperty("success", False)
                self.rec_btn.style().unpolish(self.rec_btn)
                self.rec_btn.style().polish(self.rec_btn)
                self.rec_status.setText("Recording 0s…")
            except Exception as exc:
                QMessageBox.warning(self, "Microphone Error", str(exc))
        else:
            self._timer.stop()
            self.rec_btn.setText("Record")
            self.rec_btn.setProperty("danger", False)
            self.rec_btn.setProperty("success", True)
            self.rec_btn.style().unpolish(self.rec_btn)
            self.rec_btn.style().polish(self.rec_btn)
            try:
                self._current_wav = self._recorder.stop_to_wav()
                self.play_btn.setEnabled(True)
                self.rerecord_btn.setEnabled(True)
                self.save_next_btn.setEnabled(True)
                self.rec_status.setText(f"Captured ({self._elapsed}s)")
            except Exception as exc:
                QMessageBox.warning(self, "Recording Error", str(exc))

    def _rerecord(self) -> None:
        self._current_wav = None
        self.play_btn.setEnabled(False)
        self.save_next_btn.setEnabled(False)
        self._toggle_record()

    def _play_wav(self, wav_path: Path) -> None:
        if not wav_path or not wav_path.exists():
            return
        try:
            import sounddevice as sd
            import soundfile as sf

            data, sr = sf.read(str(wav_path))
            sd.play(data, sr)
        except Exception as exc:
            QMessageBox.information(self, "Playback", f"Audio saved at:\n{wav_path}\n({exc})")

    def _play_back(self) -> None:
        if self._current_wav:
            self._play_wav(self._current_wav)

    def _save_and_next(self) -> None:
        if not self._current_wav or not self._current_wav.exists():
            return
        exact_text = self.card_view.toPlainText().strip()
        if not exact_text:
            return
        try:
            save_training_clip(
                self._current_wav,
                exact_text,
                exact_text,
                language_hint="Ashkenazi Hebrew/Aramaic/Yiddish",
                engine_used="train_studio",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Save Error", str(exc))
            return
        self._refresh_stats()
        self._next_card()

    def _next_card(self) -> None:
        if self._card_idx < len(self._cards):
            self._card_idx += 1
        self._show_card()

    # --- Tab 2: Import Full Recording ---

    def _choose_import_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Full Recording (Phone / Audio File)",
            "",
            SUPPORTED_AUDIO_FILTER,
        )
        if not path:
            return
        self._import_audio_path = Path(path)
        self.import_file_label.setText(self._import_audio_path.name)
        self.import_status_label.setText("Ready to split")

    def _slice_full_recording(self) -> None:
        if not self._import_audio_path or not self._import_audio_path.exists():
            QMessageBox.information(self, "No Audio Selected", "Choose a recording file first.")
            return
        self.import_status_label.setText("Loading & splitting on pauses…")
        try:
            import soundfile as sf

            samples, sr = load_audio_16k_mono(self._import_audio_path)
            spans = split_audio_on_pauses(samples, sample_rate=sr)
            if not spans:
                QMessageBox.warning(self, "No Speech Found", "Could not detect speech segments in that audio file.")
                self.import_status_label.setText("No clips found")
                return

            if self._sliced_temp_dir and self._sliced_temp_dir.exists():
                shutil.rmtree(str(self._sliced_temp_dir), ignore_errors=True)
            self._sliced_temp_dir = Path(tempfile.mkdtemp(prefix="kovetz_import_"))

            aligned_texts = align_text_to_clips(self.import_text_edit.toPlainText(), len(spans))
            self._sliced_clips = []

            for i, (t0, t1) in enumerate(spans):
                s_idx = max(0, int(round(t0 * sr)))
                e_idx = min(samples.size, int(round(t1 * sr)))
                clip_wav = self._sliced_temp_dir / f"clip_{i + 1:03d}.wav"
                sf.write(str(clip_wav), samples[s_idx:e_idx], sr)
                self._sliced_clips.append({
                    "path": clip_wav,
                    "start": t0,
                    "end": t1,
                    "dur": round(t1 - t0, 1),
                    "text": aligned_texts[i] if i < len(aligned_texts) else "",
                })

            self._populate_clips_table()
            self.auto_draft_btn.setEnabled(True)
            self.save_all_clips_btn.setEnabled(True)
            self.import_status_label.setText(f"Sliced into {len(self._sliced_clips)} clips")
        except Exception as exc:
            self.import_status_label.setText("Split failed")
            QMessageBox.critical(self, "Import Audio Error", str(exc))

    def _populate_clips_table(self) -> None:
        self.clips_table.setRowCount(len(self._sliced_clips))
        for i, clip in enumerate(self._sliced_clips):
            num_item = QTableWidgetItem(str(i + 1))
            num_item.setFlags(num_item.flags() & ~Qt.ItemIsEditable)
            dur_item = QTableWidgetItem(f"{clip['dur']:.1f}s")
            dur_item.setFlags(dur_item.flags() & ~Qt.ItemIsEditable)
            txt_item = QTableWidgetItem(clip["text"])
            txt_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.clips_table.setItem(i, 0, num_item)
            self.clips_table.setItem(i, 1, dur_item)
            self.clips_table.setItem(i, 2, txt_item)

            play_btn = QPushButton("▶")
            play_btn.setFixedWidth(34)
            play_btn.clicked.connect(lambda _c=False, p=clip["path"]: self._play_wav(p))
            self.clips_table.setCellWidget(i, 3, play_btn)

    def _auto_draft_transcripts(self) -> None:
        if not self._sliced_clips:
            return
        self.auto_draft_btn.setEnabled(False)
        self.import_status_label.setText("Auto-drafting via AI…")
        paths = [c["path"] for c in self._sliced_clips]
        self._draft_worker = _AutoDraftClipsWorker(paths, parent=self)
        self._draft_worker.clip_done.connect(self._on_clip_drafted)
        self._draft_worker.finished_all.connect(self._on_all_drafted)
        self._draft_worker.start()

    def _on_clip_drafted(self, idx: int, text: str) -> None:
        if 0 <= idx < self.clips_table.rowCount() and text:
            item = self.clips_table.item(idx, 2)
            if item:
                item.setText(text)
            self._sliced_clips[idx]["text"] = text

    def _on_all_drafted(self, ok_count: int, fail_count: int) -> None:
        self.auto_draft_btn.setEnabled(True)
        self.import_status_label.setText(f"Drafted {ok_count} clip(s)" + (f", {fail_count} failed" if fail_count else ""))

    def _save_all_sliced_clips(self) -> None:
        if not self._sliced_clips:
            return
        saved = 0
        for i, clip in enumerate(self._sliced_clips):
            item = self.clips_table.item(i, 2)
            txt = (item.text() if item else clip["text"]).strip()
            if not txt or not clip["path"].exists():
                continue
            try:
                save_training_clip(
                    clip["path"],
                    txt,
                    txt,
                    language_hint="Ashkenazi Hebrew/Aramaic/Yiddish",
                    engine_used="phone_import",
                )
                saved += 1
            except Exception:
                continue
        self._refresh_stats()
        self.import_status_label.setText(f"Added {saved} clip(s) ✓")
        QMessageBox.information(
            self,
            "Added to Training Dataset",
            f"Saved {saved} clip(s) with transcripts into data/training_dataset/.",
        )

    # --- Shared stats & export ---

    def _refresh_stats(self) -> None:
        st = get_training_stats()
        clips = int(st["clips"])
        mins = st["minutes"]
        pct = min(100, int(round((mins / TARGET_MINUTES) * 100)))
        self.stats_label.setText(f"Recorded: {clips} clips (~{mins:.1f} / {int(TARGET_MINUTES)} min)")
        self.progress.setValue(pct)

    def _import_zip(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Training Set (ZIP)",
            str(EXPORTS_DIR),
            "ZIP Archive (*.zip);;All Files (*)",
        )
        if not path:
            return
        try:
            res = import_training_dataset_zip(Path(path))
            self._refresh_stats()
            missing_invalid = res["missing"] + res["invalid"]
            QMessageBox.information(
                self,
                "Training Set Imported",
                f"Imported {res['imported']} clip(s), "
                f"skipped {res['skipped']} duplicate(s), "
                f"{missing_invalid} missing/invalid entr{'y' if missing_invalid == 1 else 'ies'}.\n\n"
                f"All imported clips are saved in data/training_dataset/audio/ "
                f"and tracked in data/learning.db.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", str(exc))

    def _export_zip(self) -> None:
        default_path = str(EXPORTS_DIR / "ashkenazi_voice_training_dataset.zip")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Training Dataset ZIP",
            default_path,
            "ZIP Archive (*.zip)",
        )
        if not path:
            return
        try:
            out = export_training_zip(Path(path))
            QMessageBox.information(
                self,
                "Exported",
                f"Training dataset ready for Google Colab T4:\n{out}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
