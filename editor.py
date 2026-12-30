"""RTL-native Rich Text Editor with Saved Ha'aros Drawer & Inline Voice Typing.

Features:
- Warm parchment Hebrew/Aramaic/Yiddish/English editing canvas
- Dedicated Ha'aros workflow: New Ha'ara, Save Ha'ara (unsaved ● dot), Save As,
  gentle autosave (every 60s for saved files), and collapsible Saved Ha'aros drawer
- Inline Voice Typing right in the main editor toolbar:
  * Prominent Record / Stop Voice button + live status pill (Listening… / Transcribing…)
  * Inserts transcribed text directly at the cursor inside the main ha'ara editor
  * Briefly tracks the inserted span so clicking "Learn Voice Fix" diffs your edit,
    saves new rules to data/learning.db, and archives audio+text for Colab T4 training
- Save / Load: .html, .txt, .md, and optional .docx
"""

from __future__ import annotations

import html as html_lib
import re
import sqlite3
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QTextCharFormat,
    QTextCursor,
    QTextListFormat,
    QTextOption,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFontComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from cloud_sync import (
    ai_auto_tag_suggestions,
    auto_tag_from_sources,
    delete_remote_record,
    push_record,
    sync_with_online_db,
)
from db import (
    EXPORTS_DIR,
    HAAROS_DIR,
    delete_haara_record,
    delete_saved_haara,
    ensure_directories,
    extract_corrections_from_diff,
    get_haara_record,
    list_haara_records,
    list_saved_haaros,
    load_config,
    mark_haara_record_synced,
    save_config,
    save_training_clip,
    upsert_correction,
    upsert_haara_record,
    upsert_saved_haara,
)
from word_export import (
    copy_for_word_clipboard,
    export_to_docx,
    extract_inline_haaros,
    format_inline_haara_marker,
)
from voice_engine import (
    SUPPORTED_AUDIO_FILTER,
    AudioRecorder,
    PUNCTUATION_CHEATSHEET,
    PauseDetector,
    TranscribeWorker,
    persist_pending_audio,
)



class _CloudSyncWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, url: str, parent=None):
        super().__init__(parent)
        self.url = url

    def run(self) -> None:
        try:
            res = sync_with_online_db(self.url)
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class _CloudPushWorker(QThread):
    finished_ok = Signal(str, str)
    failed = Signal(str)

    def __init__(self, url: str, record: dict, parent=None):
        super().__init__(parent)
        self.url = url
        self.record = dict(record)

    def run(self) -> None:
        try:
            push_record(self.url, self.record)
            self.finished_ok.emit(str(self.record.get("id", "")), str(self.record.get("updated_at", "")))
        except Exception as exc:
            self.failed.emit(str(exc))


class _AutoTagWorker(QThread):
    finished_ok = Signal(list)

    def __init__(self, title: str, body: str, haaros_list: list, parent=None):
        super().__init__(parent)
        self.title = title
        self.body = body
        self.haaros_list = haaros_list

    def run(self) -> None:
        tags = ai_auto_tag_suggestions(self.title, self.body, self.haaros_list)
        self.finished_ok.emit(tags)


class EditorWidget(QWidget):
    """Main RTL rich text editor with Saved Ha'aros drawer and inline voice typing."""

    document_changed = Signal()
    file_path_changed = Signal(str)
    voice_stats_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_file: Optional[Path] = None
        self.current_record_id: Optional[str] = None
        self._sync_worker: Optional[_CloudSyncWorker] = None
        self._push_worker: Optional[_CloudPushWorker] = None
        self._autotag_worker: Optional[_AutoTagWorker] = None
        self._footnote_counter = 0
        self._dirty = False
        self._loading = False

        # Inline voice typing state
        self._recorder = AudioRecorder()
        self._whisper_cache: dict = {"model": None, "name": None}
        self._voice_worker: Optional[TranscribeWorker] = None
        self._voice_elapsed = 0
        self._last_voice_raw = ""
        self._last_voice_audio: Optional[Path] = None
        self._last_voice_engine = "groq"
        self._pending_audio_path: Optional[Path] = None
        self._voice_start_pos: Optional[int] = None
        self._voice_end_pos: Optional[int] = None
        self._live_chunk_mode = False
        self._pause_mode = False
        self._pause_detector = PauseDetector(pause_seconds=float(load_config().get('voice_pause_seconds', 1.5)))
        self._auto_retry_delays = (15, 30, 60, 60)
        self._auto_retry_attempt = 0
        self._auto_retry_countdown = 0
        self._auto_retry_timer = QTimer(self)
        self._auto_retry_timer.setInterval(1000)
        self._auto_retry_timer.timeout.connect(self._tick_auto_retry)
        self._live_queue: deque = deque()
        self._live_worker_busy = False
        self._live_insert_pos: Optional[int] = None
        self._live_seq = 0
        self._live_rules_total = 0

        self._voice_timer = QTimer(self)
        self._voice_timer.setInterval(1000)
        self._voice_timer.timeout.connect(self._tick_voice_timer)

        self._live_chunk_timer = QTimer(self)
        self._live_chunk_timer.timeout.connect(self._drain_and_queue_live_chunk)

        # Gentle autosave every 60 seconds for already-saved Ha'aros
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(60000)
        self._autosave_timer.timeout.connect(self._autosave_if_dirty)
        self._autosave_timer.start()

        self._build_ui()
        self.apply_editor_preferences()
        self.refresh_saved_haaros()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # --- Top Ha'ara Workflow + Inline Voice Bar (2 compact rows for 1280x720) ---
        top_bar = QFrame()
        top_bar.setObjectName("Card")
        tb_outer = QVBoxLayout(top_bar)
        tb_outer.setContentsMargins(6, 4, 6, 4)
        tb_outer.setSpacing(4)
        tb_layout = QHBoxLayout()
        tb_layout.setSpacing(5)
        tb_outer.addLayout(tb_layout)

        self.drawer_btn = QPushButton("☰ DB")
        self.drawer_btn.setCheckable(True)
        self.drawer_btn.toggled.connect(self._toggle_drawer)
        tb_layout.addWidget(self.drawer_btn)

        new_btn = QPushButton("＋ New")
        new_btn.clicked.connect(self.new_document)
        tb_layout.addWidget(new_btn)

        self.save_btn = QPushButton("💾 Save to DB")
        self.save_btn.setProperty("primary", True)
        self.save_btn.setToolTip("Save your current edits and rich-text formatting to the local database")
        self.save_btn.setShortcut("Ctrl+Alt+S")
        self.save_btn.clicked.connect(self.save_to_database)
        tb_layout.addWidget(self.save_btn)

        self.copy_word_btn = QPushButton("📋 Copy for Word")
        self.copy_word_btn.setToolTip("Copy RTL formatted text with superscript numbers and bottom הערות ומראי מקומות straight to Word (Ctrl+V)")
        self.copy_word_btn.clicked.connect(self.copy_for_word)
        tb_layout.addWidget(self.copy_word_btn)

        self.export_docx_btn = QPushButton("📄 Export .docx")
        self.export_docx_btn.setToolTip("Export a real RTL Hebrew .docx with bottom-of-page Word footnotes")
        self.export_docx_btn.clicked.connect(self.export_word_docx_dialog)
        tb_layout.addWidget(self.export_docx_btn)

        self.dirty_label = QLabel("")
        self.dirty_label.setStyleSheet("color: #B07D3C; font-weight: bold; font-size: 13px;")
        tb_layout.addWidget(self.dirty_label)

        tb_layout.addStretch(1)

        tb_voice_row = QHBoxLayout()
        tb_voice_row.setSpacing(5)
        tb_outer.addLayout(tb_voice_row)

        # Inline Voice Typing right in the main editor!
        self.voice_engine_combo = QComboBox()
        self.voice_engine_combo.addItem("Groq", "groq")
        self.voice_engine_combo.addItem("Gemini", "gemini")
        self.voice_engine_combo.addItem("My Fine-Tuned Model", "custom_whisper")
        self.voice_engine_combo.addItem("Offline Whisper", "whisper")
        self.voice_engine_combo.setToolTip(
            "Switch active voice engine right here (saves as your default for Record & Audio).\n"
            "Use 'My Fine-Tuned Model' to test your unzipped Colab CTranslate2 Whisper folder offline."
        )
        cur_eng = str(load_config().get("voice_engine", "groq")).strip().lower()
        eng_idx = self.voice_engine_combo.findData(cur_eng)
        if eng_idx >= 0:
            self.voice_engine_combo.setCurrentIndex(eng_idx)
        self.voice_engine_combo.currentIndexChanged.connect(self._on_voice_engine_changed)
        tb_voice_row.addWidget(self.voice_engine_combo)

        self.voice_interval_combo = QComboBox()
        self.voice_interval_combo.addItem("Pause (Google Docs style)", -1)
        self.voice_interval_combo.addItem("After Stop", 0)
        self.voice_interval_combo.addItem("Live ~2s", 2)
        self.voice_interval_combo.addItem("Live ~4s", 4)
        self.voice_interval_combo.addItem("Live ~6s", 6)
        self.voice_interval_combo.setToolTip(
            "After Stop: Best accuracy (default).\n"
            "Live ~2s: Fastest, but may cut words mid-syllable and hit Gemini free-tier RPM limits quickly (best with offline faster-whisper or short tests).\n"
            "Live ~4s: Balanced near-instant feel.\n"
            "Live ~6s: Recommended for Gemini free tier."
        )
        cur_iv = int(load_config().get("voice_chunk_seconds", 0))
        iv_idx = self.voice_interval_combo.findData(cur_iv)
        if iv_idx >= 0:
            self.voice_interval_combo.setCurrentIndex(iv_idx)
        self.voice_interval_combo.currentIndexChanged.connect(self._on_voice_interval_changed)
        tb_voice_row.addWidget(self.voice_interval_combo)

        self.voice_btn = QPushButton("🎙 Record")
        self.voice_btn.setProperty("success", True)
        self.voice_btn.setToolTip("Dictate Hebrew/Aramaic/Yiddish/English directly into your Ha'ara at the cursor")
        self.voice_btn.clicked.connect(self._toggle_inline_voice)
        tb_voice_row.addWidget(self.voice_btn)

        self.punct_help_btn = QPushButton("?")
        self.punct_help_btn.setFixedWidth(26)
        self.punct_help_btn.setToolTip("Show spoken punctuation commands (English, Hebrew & Ashkenazi)")
        self.punct_help_btn.clicked.connect(
            lambda: QMessageBox.information(self, "Voice Punctuation Commands", PUNCTUATION_CHEATSHEET)
        )
        tb_voice_row.addWidget(self.punct_help_btn)

        self.upload_audio_btn = QPushButton("📁 Audio")
        self.upload_audio_btn.setToolTip(
            "Transcribe an existing audio file (.wav, .mp3, .m4a, .ogg, .flac, .webm, .mp4) directly at the cursor"
        )
        self.upload_audio_btn.clicked.connect(self._upload_audio_file)
        tb_voice_row.addWidget(self.upload_audio_btn)

        self.train_voice_btn = QPushButton("Train My Voice")
        self.train_voice_btn.setToolTip("Open Read-to-Train Studio to record exact Ashkenazi training clips")
        self.train_voice_btn.clicked.connect(self._open_train_studio)
        tb_voice_row.addWidget(self.train_voice_btn)

        self.retry_audio_btn = QPushButton("↻ Retry Last Audio")
        self.retry_audio_btn.setProperty("danger", True)
        self.retry_audio_btn.setVisible(False)
        self.retry_audio_btn.setToolTip("Retry transcribing the saved/last audio clip without re-recording")
        self.retry_audio_btn.clicked.connect(self._retry_last_audio)
        tb_voice_row.addWidget(self.retry_audio_btn)

        self.dismiss_retry_btn = QPushButton("×")
        self.dismiss_retry_btn.setFixedWidth(26)
        self.dismiss_retry_btn.setVisible(False)
        self.dismiss_retry_btn.setToolTip("Dismiss saved retry prompt")
        self.dismiss_retry_btn.clicked.connect(self._dismiss_pending_audio)
        tb_voice_row.addWidget(self.dismiss_retry_btn)

        self.learn_fix_btn = QPushButton("✓ Save correction + clip")
        self.learn_fix_btn.setVisible(False)
        self.learn_fix_btn.setToolTip("Save your corrected spelling and approved audio/text sample locally")
        self.learn_fix_btn.clicked.connect(self._learn_inline_voice_edit)
        tb_voice_row.addWidget(self.learn_fix_btn)

        tb_voice_row.addStretch(1)
        self.voice_pill = QLabel("Voice Ready")
        self.voice_pill.setObjectName("PillInfo")
        tb_voice_row.addWidget(self.voice_pill)

        outer.addWidget(top_bar)

        # --- Structured Record Metadata Bar (Name, Title, Tags + Auto-Tag) ---
        meta_bar = QFrame()
        meta_bar.setObjectName("Card")
        mb_layout = QHBoxLayout(meta_bar)
        mb_layout.setContentsMargins(8, 4, 8, 4)
        mb_layout.setSpacing(6)

        mb_layout.addWidget(QLabel("<b>Name:</b>"))
        self.author_edit = QLineEdit()
        self.author_edit.setPlaceholderText("Writer / Author name")
        self.author_edit.setMaximumWidth(125)
        self.author_edit.textChanged.connect(self._on_meta_changed)
        mb_layout.addWidget(self.author_edit)

        mb_layout.addWidget(QLabel("<b>Title:</b>"))
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Ha'ara title / siman / daf...")
        self.title_edit.textChanged.connect(self._on_meta_changed)
        mb_layout.addWidget(self.title_edit, 2)

        mb_layout.addWidget(QLabel("<b>Tags:</b>"))
        self.tags_edit = QLineEdit()
        self.tags_edit.setPlaceholderText("Sources & subject tags (comma-separated)")
        self.tags_edit.textChanged.connect(self._on_meta_changed)
        mb_layout.addWidget(self.tags_edit, 2)

        self.auto_tag_btn = QPushButton("✨ Auto-Tag")
        self.auto_tag_btn.setToolTip("Auto-generate tags from detected Torah sources and subject")
        self.auto_tag_btn.clicked.connect(self._auto_tag_current)
        mb_layout.addWidget(self.auto_tag_btn)

        outer.addWidget(meta_bar)

        # --- Formatting Toolbar ---
        self.toolbar = QToolBar("Formatting")
        self.toolbar.setMovable(False)
        outer.addWidget(self.toolbar)

        self.font_combo = QFontComboBox()
        self.font_combo.setMaximumWidth(130)
        self.font_combo.currentFontChanged.connect(self._on_font_family)
        self.toolbar.addWidget(self.font_combo)

        self.size_spin = QSpinBox()
        self.size_spin.setRange(9, 48)
        self.size_spin.setValue(15)
        self.size_spin.valueChanged.connect(self._on_font_size)
        self.toolbar.addWidget(self.size_spin)

        self.heading_combo = QComboBox()
        self.heading_combo.addItem("Normal", 0)
        self.heading_combo.addItem("Heading 1", 1)
        self.heading_combo.addItem("Heading 2", 2)
        self.heading_combo.addItem("Heading 3", 3)
        self.heading_combo.currentIndexChanged.connect(self._on_heading_changed)
        self.toolbar.addWidget(self.heading_combo)

        self.toolbar.addSeparator()

        self.bold_action = QAction("B", self)
        self.bold_action.setCheckable(True)
        self.bold_action.setShortcut("Ctrl+B")
        bfont = QFont()
        bfont.setBold(True)
        self.bold_action.setFont(bfont)
        self.bold_action.triggered.connect(self._toggle_bold)
        self.toolbar.addAction(self.bold_action)

        self.italic_action = QAction("I", self)
        self.italic_action.setCheckable(True)
        self.italic_action.setShortcut("Ctrl+I")
        ifont = QFont()
        ifont.setItalic(True)
        self.italic_action.setFont(ifont)
        self.italic_action.triggered.connect(self._toggle_italic)
        self.toolbar.addAction(self.italic_action)

        self.underline_action = QAction("U", self)
        self.underline_action.setCheckable(True)
        self.underline_action.setShortcut("Ctrl+U")
        ufont = QFont()
        ufont.setUnderline(True)
        self.underline_action.setFont(ufont)
        self.underline_action.triggered.connect(self._toggle_underline)
        self.toolbar.addAction(self.underline_action)

        self.toolbar.addSeparator()

        self.bullets_action = QAction("• Bullets", self)
        self.bullets_action.setToolTip("Start a bulleted list")
        self.bullets_action.triggered.connect(
            lambda: self._create_list(QTextListFormat.ListDisc)
        )
        self.toolbar.addAction(self.bullets_action)

        self.numbered_action = QAction("1. List", self)
        self.numbered_action.setToolTip("Start a numbered list")
        self.numbered_action.triggered.connect(
            lambda: self._create_list(QTextListFormat.ListDecimal)
        )
        self.toolbar.addAction(self.numbered_action)

        self.toolbar.addSeparator()

        self.align_right_action = QAction("Right", self)
        self.align_right_action.triggered.connect(lambda: self.text_edit.setAlignment(Qt.AlignRight | Qt.AlignAbsolute))
        self.toolbar.addAction(self.align_right_action)

        self.align_center_action = QAction("Center", self)
        self.align_center_action.triggered.connect(lambda: self.text_edit.setAlignment(Qt.AlignHCenter))
        self.toolbar.addAction(self.align_center_action)

        self.align_left_action = QAction("Left", self)
        self.align_left_action.triggered.connect(lambda: self.text_edit.setAlignment(Qt.AlignLeft | Qt.AlignAbsolute))
        self.toolbar.addAction(self.align_left_action)

        self.dir_action = QAction("RTL/LTR", self)
        self.dir_action.triggered.connect(self.toggle_direction)
        self.toolbar.addAction(self.dir_action)

        self.toolbar.addSeparator()

        self.haara_action = QAction("＋ הערה (Footnote)", self)
        self.haara_action.triggered.connect(self._prompt_insert_footnote)
        self.toolbar.addAction(self.haara_action)

        # --- Splitter: Editor Canvas + Collapsible Saved Ha'aros Drawer ---
        self.splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(self.splitter, 1)

        self.text_edit = QTextEdit()
        self.text_edit.setObjectName("MainEditorCanvas")
        self.text_edit.setAcceptRichText(True)
        self.text_edit.setLayoutDirection(Qt.RightToLeft)

        option = QTextOption()
        option.setTextDirection(Qt.RightToLeft)
        option.setAlignment(Qt.AlignRight)
        self.text_edit.document().setDefaultTextOption(option)

        self.text_edit.textChanged.connect(self._on_text_changed)
        self.text_edit.cursorPositionChanged.connect(self._sync_toolbar_state)
        self.splitter.addWidget(self.text_edit)
        self.editor_stats = QLabel("0 words · 0 characters")
        self.editor_stats.setStyleSheet("color: #5F6770; font-size: 11px; padding: 2px 6px;")
        outer.addWidget(self.editor_stats)

        # Collapsible Saved Ha'aros Drawer
        self.drawer = QFrame()
        self.drawer.setObjectName("Card")
        self.drawer.setMinimumWidth(220)
        self.drawer.setMaximumWidth(320)
        d_layout = QVBoxLayout(self.drawer)
        d_layout.setContentsMargins(8, 8, 8, 8)
        d_layout.addWidget(QLabel("<b>Ha'aros Database</b>"))
        self.db_search_edit = QLineEdit()
        self.db_search_edit.setPlaceholderText("Search name, title, body, tags…")
        self.db_search_edit.setClearButtonEnabled(True)
        self.db_search_edit.textChanged.connect(self.refresh_saved_haaros)
        d_layout.addWidget(self.db_search_edit)

        self.sync_db_btn = QPushButton("☁ Sync Online DB")
        self.sync_db_btn.setToolTip("Two-way sync with your Google Sheets Web App URL (Settings → OCR & Editor)")
        self.sync_db_btn.clicked.connect(self._sync_online_db)
        d_layout.addWidget(self.sync_db_btn)

        self.sync_status_label = QLabel("")
        self.sync_status_label.setStyleSheet("color: #6B5E4E; font-size: 11px;")
        self.sync_status_label.setWordWrap(True)
        d_layout.addWidget(self.sync_status_label)

        self.haaros_list = QListWidget()
        self.haaros_list.itemDoubleClicked.connect(self._open_selected_haara)
        d_layout.addWidget(self.haaros_list, 1)

        d_btns = QHBoxLayout()
        open_h_btn = QPushButton("Open")
        open_h_btn.setProperty("primary", True)
        open_h_btn.clicked.connect(lambda: self._open_selected_haara(self.haaros_list.currentItem()))
        del_h_btn = QPushButton("Remove")
        del_h_btn.clicked.connect(self._remove_selected_haara)
        d_btns.addWidget(open_h_btn)
        d_btns.addWidget(del_h_btn)
        d_layout.addLayout(d_btns)

        self.drawer.setVisible(False)
        self.splitter.addWidget(self.drawer)
        self.splitter.setSizes([850, 0])

        self.new_document()

    def apply_editor_preferences(self) -> None:
        cfg = load_config()
        family = cfg.get("editor_font", "Frank Ruhl Libre")
        size = int(cfg.get("editor_font_size", 15))
        font = QFont(family, size)
        self.text_edit.setFont(font)
        self.text_edit.document().setDefaultFont(font)
        self.font_combo.setCurrentFont(font)
        self.size_spin.setValue(size)
        cur_eng = str(cfg.get("voice_engine", "groq")).strip().lower()
        eng_idx = self.voice_engine_combo.findData(cur_eng)
        if eng_idx >= 0:
            self.voice_engine_combo.blockSignals(True)
            self.voice_engine_combo.setCurrentIndex(eng_idx)
            self.voice_engine_combo.blockSignals(False)
        iv = int(cfg.get("voice_chunk_seconds", 0))
        idx = self.voice_interval_combo.findData(iv)
        if idx >= 0:
            self.voice_interval_combo.setCurrentIndex(idx)

    def _toggle_drawer(self, checked: bool) -> None:
        self.drawer.setVisible(checked)
        if checked:
            self.refresh_saved_haaros()
            self.splitter.setSizes([640, 240])

    def _on_text_changed(self) -> None:
        if not self._loading:
            self._set_dirty(True)
        self._refresh_editor_stats()
        self.document_changed.emit()

    def _refresh_editor_stats(self) -> None:
        text = self.text_edit.toPlainText()
        words = len(re.findall(r"\S+", text))
        self.editor_stats.setText(f"{words:,} words · {len(text):,} characters")

    def _on_meta_changed(self) -> None:
        if not self._loading:
            self._set_dirty(True)

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = dirty
        self.dirty_label.setText("● Unsaved changes" if dirty else "")
        self.save_btn.setText("💾 Save Edits *" if dirty else "💾 Save Edits")

    def _autosave_if_dirty(self) -> None:
        if self._dirty and self.current_record_id is not None:
            self.save_to_database(silent=True, push_online=False)

    # --- Inline Voice Typing directly inside the Main Ha'ara ---

    def _on_voice_engine_changed(self) -> None:
        eng = str(self.voice_engine_combo.currentData() or "gemini")
        cfg = load_config()
        cfg["voice_engine"] = eng
        save_config(cfg)
        self._last_voice_engine = eng
        if eng == "custom_whisper":
            self._set_voice_pill("PillInfo", "Custom Model Ready")
        elif eng == "whisper":
            self._set_voice_pill("PillInfo", "Offline Whisper Ready")
        else:
            self._set_voice_pill("PillInfo", "Voice Ready")

    def _on_voice_interval_changed(self) -> None:
        sec = int(self.voice_interval_combo.currentData())
        cfg = load_config()
        cfg["voice_chunk_seconds"] = sec
        save_config(cfg)
        if sec == -1:
            self.voice_pill.setText("Pause mode ready")
        elif sec == 2:
            self.voice_pill.setText("2s live (RPM note)")
        elif sec > 0:
            self.voice_pill.setText(f"Live ~{sec}s")
        else:
            self.voice_pill.setText("Voice Ready")

    def _set_voice_pill(self, obj_name: str, text: str) -> None:
        self.voice_pill.setObjectName(obj_name)
        self.voice_pill.setText(text)
        self.voice_pill.style().unpolish(self.voice_pill)
        self.voice_pill.style().polish(self.voice_pill)

    def _tick_voice_timer(self) -> None:
        self._voice_elapsed += 1
        mins, secs = divmod(self._voice_elapsed, 60)
        if self._live_chunk_mode:
            qlen = len(self._live_queue)
            suffix = f" · Q:{qlen}" if qlen else ""
            self.voice_pill.setText(f"Live {mins:02d}:{secs:02d}{suffix}")
        else:
            self.voice_pill.setText(f"Listening {mins:02d}:{secs:02d}")

    def _toggle_inline_voice(self) -> None:
        if not self._recorder.is_recording:
            try:
                self._recorder.start()
                self._voice_elapsed = 0
                self._cancel_auto_retry()
                interval_sec = int(self.voice_interval_combo.currentData())
                self._pause_mode = interval_sec == -1
                self._live_chunk_mode = interval_sec != 0
                if self._pause_mode:
                    pause_s = float(load_config().get("voice_pause_seconds", 1.5))
                    self._pause_detector = PauseDetector(pause_seconds=pause_s)
                self._live_queue.clear()
                self._live_seq = 0
                self._live_rules_total = 0
                self._last_voice_raw = ""
                self._voice_start_pos = self.text_edit.textCursor().position()
                self._voice_end_pos = self._voice_start_pos
                self._live_insert_pos = self._voice_start_pos
                self.learn_fix_btn.setVisible(False)
                self.voice_interval_combo.setEnabled(False)

                self.voice_btn.setText("■ Stop Voice")
                self.voice_btn.setProperty("danger", True)
                self.voice_btn.setProperty("success", False)
                self.voice_btn.style().unpolish(self.voice_btn)
                self.voice_btn.style().polish(self.voice_btn)
                self._set_voice_pill(
                    "PillListening",
                    "Listening (Pause mode)" if self._pause_mode else (f"Live 00:00 (~{interval_sec}s)" if self._live_chunk_mode else "Listening 00:00"),
                )
                self._voice_timer.start()
                if self._pause_mode:
                    self._live_chunk_timer.setInterval(200)
                    self._live_chunk_timer.start()
                elif self._live_chunk_mode:
                    self._live_chunk_timer.setInterval(interval_sec * 1000)
                    self._live_chunk_timer.start()
            except Exception as exc:
                self.voice_interval_combo.setEnabled(True)
                QMessageBox.warning(self, "Microphone Unavailable", str(exc))
        else:
            self._voice_timer.stop()
            self._live_chunk_timer.stop()
            self.voice_btn.setText("🎙 Record")
            self.voice_btn.setProperty("danger", False)
            self.voice_btn.setProperty("success", True)
            self.voice_btn.style().unpolish(self.voice_btn)
            self.voice_btn.style().polish(self.voice_btn)
            self.voice_interval_combo.setEnabled(True)

            if self._live_chunk_mode:
                try:
                    # Capture trailing speech chunk before closing full clip
                    if self._pause_mode:
                        self._drain_pause_utterance(force_flush=True)
                    else:
                        self._drain_and_queue_live_chunk(min_seconds=0.35)
                    full_wav = self._recorder.stop_to_wav(save_full=True)
                    self._last_voice_audio = full_wav
                except (OSError, sqlite3.Error) as exc:
                    self.voice_btn.setEnabled(True)
                    self.upload_audio_btn.setEnabled(True)
                    self._set_voice_pill("PillError", "Recording could not be saved")
                    QMessageBox.warning(
                        self,
                        "Could Not Save Recording",
                        f"The recording could not be finalized or saved locally:\n{exc}",
                    )
                    return
                if not self._live_worker_busy and not self._live_queue:
                    self._set_voice_pill("PillSuccess", "Live done")
                    if self._last_voice_raw:
                        self.learn_fix_btn.setVisible(True)
                else:
                    self._set_voice_pill("PillInfo", "Finishing queue…")
                return

            try:
                wav_path = persist_pending_audio(self._recorder.stop_to_wav())
                self._start_audio_transcription(wav_path)
            except Exception as exc:
                self.voice_btn.setEnabled(True)
                self.upload_audio_btn.setEnabled(True)
                self._set_voice_pill("PillInfo", "Voice Error")
                QMessageBox.warning(self, "Recording Error", str(exc))

    def _upload_audio_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio File to Transcribe",
            "",
            SUPPORTED_AUDIO_FILTER,
        )
        if not path:
            return
        self._last_voice_raw = ""
        self.learn_fix_btn.setVisible(False)
        self._start_audio_transcription(Path(path))

    def _start_audio_transcription(self, audio_path: Path, is_auto_retry: bool = False) -> None:
        if not audio_path.exists():
            QMessageBox.warning(self, "Audio File Missing", f"Audio file not found:\n{audio_path}")
            return
        cfg = load_config()
        engine = cfg.get("voice_engine", "groq")
        self._cancel_auto_retry()
        if not is_auto_retry:
            self._auto_retry_attempt = 0
        self._pending_audio_path = audio_path
        self._last_voice_audio = audio_path
        self._last_voice_engine = engine
        self.voice_btn.setEnabled(False)
        self.upload_audio_btn.setEnabled(False)
        self.retry_audio_btn.setVisible(False)
        self.dismiss_retry_btn.setVisible(False)
        self._set_voice_pill("PillInfo", "Transcribing…")
        self._voice_worker = TranscribeWorker(
            audio_path=audio_path,
            engine=engine,
            language_hint=cfg.get("voice_language", "Hebrew/Aramaic (Ashkenazi)"),
            whisper_model_size=cfg.get("whisper_model", "base"),
            cached_whisper_holder=self._whisper_cache,
            parent=self,
        )
        self._voice_worker.finished_ok.connect(self._on_inline_transcribed)
        self._voice_worker.failed.connect(self._on_inline_voice_failed)
        self._voice_worker.start()

    def _cancel_auto_retry(self) -> None:
        self._auto_retry_timer.stop()
        self._auto_retry_countdown = 0

    def _schedule_auto_retry(self) -> None:
        if self._auto_retry_attempt >= len(self._auto_retry_delays):
            self._set_voice_pill("PillListening", "Audio saved — Retry")
            return
        delay = self._auto_retry_delays[self._auto_retry_attempt]
        self._auto_retry_attempt += 1
        self._auto_retry_countdown = delay
        self._set_voice_pill("PillListening", f"Auto-retry in {delay}s…")
        self._auto_retry_timer.start()

    def _tick_auto_retry(self) -> None:
        if not self._pending_audio_path or not self._pending_audio_path.exists():
            self._cancel_auto_retry()
            return
        self._auto_retry_countdown -= 1
        if self._auto_retry_countdown <= 0:
            self._auto_retry_timer.stop()
            self._start_audio_transcription(self._pending_audio_path, is_auto_retry=True)
        else:
            self.voice_pill.setText(f"Auto-retry in {self._auto_retry_countdown}s…")

    def _retry_last_audio(self) -> None:
        if self._pending_audio_path and self._pending_audio_path.exists():
            self._start_audio_transcription(self._pending_audio_path)
        else:
            self._dismiss_pending_audio()
            QMessageBox.information(self, "No Pending Audio", "The saved audio file is no longer available.")

    def _dismiss_pending_audio(self) -> None:
        self._cancel_auto_retry()
        self._auto_retry_attempt = 0
        self._pending_audio_path = None
        self.retry_audio_btn.setVisible(False)
        self.dismiss_retry_btn.setVisible(False)
        self._set_voice_pill("PillInfo", "Voice Ready")

    def _drain_pause_utterance(self, force_flush: bool = False) -> None:
        try:
            wav_path, state = self._recorder.poll_pause_to_wav(self._pause_detector, force_flush=force_flush)
        except Exception:
            return
        if state == "speaking" and not self._live_worker_busy:
            self.voice_pill.setText("Speaking…")
        elif state == "idle" and not self._live_worker_busy and self._recorder.is_recording:
            self.voice_pill.setText("Listening (Pause mode)")
        if wav_path is not None:
            self._live_seq += 1
            self._live_queue.append((self._live_seq, wav_path))
            self._dispatch_next_live_chunk()

    def _drain_and_queue_live_chunk(self, min_seconds: float = 0.4) -> None:
        if not self._recorder.is_recording:
            return
        if self._pause_mode:
            self._drain_pause_utterance(force_flush=False)
            return
        try:
            wav_path, skipped_silent = self._recorder.drain_chunk_to_wav(min_seconds=min_seconds)
        except Exception:
            return
        if skipped_silent or wav_path is None:
            return
        self._live_seq += 1
        self._live_queue.append((self._live_seq, wav_path))
        self._dispatch_next_live_chunk()

    def _dispatch_next_live_chunk(self) -> None:
        if self._live_worker_busy or not self._live_queue:
            return
        seq, wav_path = self._live_queue.popleft()
        self._live_worker_busy = True
        cfg = load_config()
        engine = cfg.get("voice_engine", "groq")
        self._last_voice_engine = engine
        worker = TranscribeWorker(
            audio_path=wav_path,
            engine=engine,
            language_hint=cfg.get("voice_language", "Hebrew/Aramaic (Ashkenazi)"),
            whisper_model_size=cfg.get("whisper_model", "base"),
            cached_whisper_holder=self._whisper_cache,
            parent=self,
        )
        worker.finished_ok.connect(lambda raw, corr, cnt, _s=seq: self._on_live_chunk_done(raw, corr, cnt))
        worker.failed.connect(lambda err, _s=seq: self._on_live_chunk_failed(err))
        self._voice_worker = worker
        worker.start()

    def _on_live_chunk_done(self, raw_text: str, corrected_text: str, rules_applied: int) -> None:
        self._live_worker_busy = False
        self._live_rules_total += rules_applied
        clean = corrected_text.strip()
        if clean:
            self._last_voice_raw = (self._last_voice_raw + " " + raw_text.strip()).strip()
            insert_pos = self._live_insert_pos
            doc_len = len(self.text_edit.toPlainText())
            if insert_pos is None or insert_pos > doc_len:
                insert_pos = doc_len
            cursor = self.text_edit.textCursor()
            cursor.setPosition(insert_pos)
            hl_fmt = QTextCharFormat()
            hl_fmt.setBackground(QColor("#FFF3CD"))
            cursor.insertText(clean + " ", hl_fmt)
            new_pos = cursor.position()
            normal_fmt = QTextCharFormat()
            normal_fmt.setBackground(Qt.transparent)
            cursor.setCharFormat(normal_fmt)
            self.text_edit.setTextCursor(cursor)
            self._live_insert_pos = new_pos
            self._voice_end_pos = new_pos
            self.learn_fix_btn.setVisible(True)
            QTimer.singleShot(2000, self._clear_temp_highlight)

        if self._live_queue:
            self._dispatch_next_live_chunk()
        elif not self._recorder.is_recording:
            self._set_voice_pill("PillSuccess", f"Live done ({self._live_rules_total} fix)")

    def _on_live_chunk_failed(self, err: str) -> None:
        self._live_worker_busy = False
        self._set_voice_pill("PillInfo", "Chunk skipped (busy)")
        if self._live_queue:
            self._dispatch_next_live_chunk()

    def _on_inline_transcribed(self, raw_text: str, corrected_text: str, rules_applied: int) -> None:
        self.voice_btn.setEnabled(True)
        self.upload_audio_btn.setEnabled(True)
        self.retry_audio_btn.setVisible(False)
        self.dismiss_retry_btn.setVisible(False)
        self._cancel_auto_retry()
        self._auto_retry_attempt = 0
        self._pending_audio_path = None
        if self._voice_worker:
            self._last_voice_engine = getattr(self._voice_worker, "engine_used", self._last_voice_engine)
        fb_note = getattr(self._voice_worker, "fallback_note", "") if self._voice_worker else ""
        self._last_voice_raw = raw_text

        cursor = self.text_edit.textCursor()
        start_pos = cursor.position()
        hl_fmt = QTextCharFormat()
        hl_fmt.setBackground(QColor("#FFF3CD"))
        cursor.insertText(corrected_text + " ", hl_fmt)
        end_pos = cursor.position()
        normal_fmt = QTextCharFormat()
        normal_fmt.setBackground(Qt.transparent)
        cursor.setCharFormat(normal_fmt)
        self.text_edit.setTextCursor(cursor)
        self.text_edit.setFocus()

        self._voice_start_pos = start_pos
        self._voice_end_pos = end_pos
        self.learn_fix_btn.setVisible(True)

        self._set_voice_pill("PillSuccess", f"Inserted{fb_note} ({rules_applied} fix)")
        QTimer.singleShot(3000, self._clear_temp_highlight)

    def _clear_temp_highlight(self) -> None:
        if self._voice_start_pos is None or self._voice_end_pos is None:
            return
        doc_len = len(self.text_edit.toPlainText())
        if self._voice_end_pos > doc_len:
            return
        c = self.text_edit.textCursor()
        c.setPosition(self._voice_start_pos)
        c.setPosition(self._voice_end_pos, QTextCursor.KeepAnchor)
        fmt = QTextCharFormat()
        fmt.setBackground(Qt.transparent)
        c.mergeCharFormat(fmt)

    def _on_inline_voice_failed(self, err: str) -> None:
        self.voice_btn.setEnabled(True)
        self.upload_audio_btn.setEnabled(True)
        if self._pending_audio_path and self._pending_audio_path.exists():
            self.retry_audio_btn.setVisible(True)
            self.dismiss_retry_btn.setVisible(True)
            self._schedule_auto_retry()
            if self._auto_retry_attempt > 1:
                return  # Avoid repeated popups during background auto-retries
        else:
            self._set_voice_pill("PillInfo", "Voice Ready")
        QMessageBox.warning(self, "Voice Typing Error", err)

    def _learn_inline_voice_edit(self) -> None:
        if not self._last_voice_raw or self._voice_start_pos is None:
            return
        full = self.text_edit.toPlainText()
        # Extract approximate updated slice
        end_pos = min(len(full), (self._voice_end_pos or len(full)) + 40)
        edited_slice = full[self._voice_start_pos:end_pos].strip()
        pairs = extract_corrections_from_diff(self._last_voice_raw, edited_slice)
        for wrong, right in pairs:
            upsert_correction(wrong, right, category="inline_voice", source="voice")
        if self._last_voice_audio and self._last_voice_audio.exists():
            try:
                save_training_clip(
                    self._last_voice_audio,
                    self._last_voice_raw,
                    edited_slice or self._last_voice_raw,
                    language_hint=load_config().get("voice_language", "Hebrew/Aramaic (Ashkenazi)"),
                    engine_used=self._last_voice_engine,
                )
            except (OSError, sqlite3.Error) as exc:
                QMessageBox.warning(
                    self,
                    "Learning Sample Not Saved",
                    f"Your correction was recorded, but the local audio/text sample could not be saved:\n{exc}",
                )
        self.learn_fix_btn.setVisible(False)
        self.voice_pill.setText(f"Learned {len(pairs)} fix(es)")
        self.voice_stats_changed.emit()

    # --- Formatting helpers ---

    def _merge_char_format(self, fmt: QTextCharFormat) -> None:
        cursor = self.text_edit.textCursor()
        if not cursor.hasSelection():
            cursor.select(QTextCursor.WordUnderCursor)
        cursor.mergeCharFormat(fmt)
        self.text_edit.mergeCurrentCharFormat(fmt)

    def _create_list(self, style: QTextListFormat.Style) -> None:
        cursor = self.text_edit.textCursor()
        list_format = QTextListFormat()
        list_format.setStyle(style)
        list_format.setIndent(max(1, cursor.blockFormat().indent() + 1))
        cursor.createList(list_format)
        self.text_edit.setTextCursor(cursor)
        self.text_edit.setFocus()

    def _on_font_family(self, font: QFont) -> None:
        fmt = QTextCharFormat()
        fmt.setFontFamily(font.family())
        self._merge_char_format(fmt)

    def _on_font_size(self, size: int) -> None:
        fmt = QTextCharFormat()
        fmt.setFontPointSize(float(size))
        self._merge_char_format(fmt)

    def _toggle_bold(self, checked: bool) -> None:
        fmt = QTextCharFormat()
        fmt.setFontWeight(QFont.Bold if checked else QFont.Normal)
        self._merge_char_format(fmt)

    def _toggle_italic(self, checked: bool) -> None:
        fmt = QTextCharFormat()
        fmt.setFontItalic(checked)
        self._merge_char_format(fmt)

    def _toggle_underline(self, checked: bool) -> None:
        fmt = QTextCharFormat()
        fmt.setFontUnderline(checked)
        self._merge_char_format(fmt)

    def _on_heading_changed(self, _index: int) -> None:
        level = self.heading_combo.currentData()
        cursor = self.text_edit.textCursor()
        block_fmt = cursor.blockFormat()
        block_fmt.setHeadingLevel(int(level))
        cursor.setBlockFormat(block_fmt)

        char_fmt = QTextCharFormat()
        base_size = float(self.size_spin.value())
        if level == 1:
            char_fmt.setFontPointSize(base_size + 8)
            char_fmt.setFontWeight(QFont.Bold)
        elif level == 2:
            char_fmt.setFontPointSize(base_size + 4)
            char_fmt.setFontWeight(QFont.Bold)
        elif level == 3:
            char_fmt.setFontPointSize(base_size + 2)
            char_fmt.setFontWeight(QFont.Bold)
        else:
            char_fmt.setFontPointSize(base_size)
            char_fmt.setFontWeight(QFont.Normal)
        cursor.select(QTextCursor.BlockUnderCursor)
        cursor.mergeCharFormat(char_fmt)

    def toggle_direction(self) -> None:
        cursor = self.text_edit.textCursor()
        bfmt = cursor.blockFormat()
        current_dir = bfmt.layoutDirection()
        if current_dir == Qt.RightToLeft or (self.text_edit.layoutDirection() == Qt.RightToLeft and current_dir == Qt.LayoutDirectionAuto):
            bfmt.setLayoutDirection(Qt.LeftToRight)
            bfmt.setAlignment(Qt.AlignLeft | Qt.AlignAbsolute)
        else:
            bfmt.setLayoutDirection(Qt.RightToLeft)
            bfmt.setAlignment(Qt.AlignRight | Qt.AlignAbsolute)
        cursor.mergeBlockFormat(bfmt)

    def _sync_toolbar_state(self) -> None:
        fmt = self.text_edit.currentCharFormat()
        self.bold_action.setChecked(fmt.fontWeight() >= QFont.Bold)
        self.italic_action.setChecked(fmt.fontItalic())
        self.underline_action.setChecked(fmt.fontUnderline())

    # --- Public helpers ---

    def get_plain_text(self) -> str:
        return self.text_edit.toPlainText()

    def get_selected_text(self) -> str:
        return self.text_edit.textCursor().selectedText().replace("\u2029", "\n")

    def get_html(self) -> str:
        return self.text_edit.toHtml()

    def insert_text_at_cursor(self, text: str, bold: bool = False) -> None:
        cursor = self.text_edit.textCursor()
        fmt = QTextCharFormat()
        fmt.setFontWeight(QFont.Bold if bold else QFont.Normal)
        cursor.insertText(text, fmt)
        self.text_edit.setTextCursor(cursor)
        self.text_edit.setFocus()

    def _prompt_insert_footnote(self) -> None:
        text, ok = QInputDialog.getMultiLineText(
            self, "הוסף הערה (Insert Ha'ara)", "Enter footnote / ha'ara text:"
        )
        if ok and text.strip():
            self.insert_footnote("", text.strip())

    def insert_footnote(self, source_label: str, footnote_text: str) -> None:
        """Insert a clean inline Ha'ara / Mareh Makom marker at the cursor.

        Markers look like [[הערה: מקור | תוכן]] so they are easy to read,
        edit inline, and automatically convert into real superscript + bottom
        footnotes when copying for Word or exporting to .docx.
        """
        self._footnote_counter += 1
        marker = format_inline_haara_marker(source_label, footnote_text)

        cursor = self.text_edit.textCursor()
        marker_fmt = QTextCharFormat()
        marker_fmt.setBackground(QColor("#F7EEDC"))
        marker_fmt.setForeground(QColor("#6E471B"))
        cursor.insertText(f" {marker} ", marker_fmt)
        normal_fmt = QTextCharFormat()
        normal_fmt.setBackground(Qt.transparent)
        normal_fmt.setForeground(QColor("#231F1A"))
        cursor.setCharFormat(normal_fmt)
        self.text_edit.setTextCursor(cursor)
        self.text_edit.setFocus()

    def replace_exact_text(self, original: str, replacement: str) -> bool:
        if not original:
            return False
        doc = self.text_edit.document()
        cursor = doc.find(original)
        if cursor.isNull():
            cursor = doc.find(original.strip())
        if cursor.isNull():
            return False
        cursor.beginEditBlock()
        cursor.insertText(replacement)
        cursor.endEditBlock()
        self.text_edit.setTextCursor(cursor)
        self.text_edit.ensureCursorVisible()
        return True

    # --- Saved Ha'aros Database Drawer, Auto-Tag, Sync & Word Export ---

    def _auto_tag_current(self) -> None:
        title = self.title_edit.text().strip()
        body = self.text_edit.toPlainText()
        _tok, haaros = extract_inline_haaros(body)
        # Immediate source-based tags so UI feels instant
        quick_tags = auto_tag_from_sources(title, body, haaros)
        if quick_tags:
            existing = [t.strip() for t in re.split(r"[,;]+", self.tags_edit.text()) if t.strip()]
            seen = {t.lower() for t in existing}
            for qt in quick_tags:
                if qt.lower() not in seen:
                    existing.append(qt)
                    seen.add(qt.lower())
            self.tags_edit.setText(", ".join(existing))
        self.auto_tag_btn.setEnabled(False)
        self.auto_tag_btn.setText("Tagging…")
        self._autotag_worker = _AutoTagWorker(title, body, haaros, parent=self)
        self._autotag_worker.finished_ok.connect(self._on_auto_tag_done)
        self._autotag_worker.start()

    def _on_auto_tag_done(self, suggested_tags: list) -> None:
        self.auto_tag_btn.setEnabled(True)
        self.auto_tag_btn.setText("✨ Auto-Tag")
        if not suggested_tags:
            return
        existing = [t.strip() for t in re.split(r"[,;]+", self.tags_edit.text()) if t.strip()]
        seen = {t.lower() for t in existing}
        for tg in suggested_tags:
            clean = str(tg).strip()
            if clean and clean.lower() not in seen:
                existing.append(clean)
                seen.add(clean.lower())
        self.tags_edit.setText(", ".join(existing))

    def copy_for_word(self) -> None:
        title = self.title_edit.text().strip()
        author = self.author_edit.text().strip()
        body = self.text_edit.toPlainText()
        cfg = load_config()
        font_family = cfg.get("editor_font", "David")
        try:
            _html, _txt = copy_for_word_clipboard(title, author, body, font_family=font_family)
            _tok, haaros = extract_inline_haaros(body)
            self.voice_pill.setText(f"Copied for Word ({len(haaros)} fn)")
        except Exception as exc:
            QMessageBox.warning(self, "Copy for Word Failed", str(exc))

    def export_word_docx_dialog(self) -> None:
        ensure_directories()
        title = self.title_edit.text().strip() or "kovetz_haara"
        safe = re.sub(r'[^\w\u0590-\u05FF\- ]+', "_", title).strip() or "kovetz_haara"
        default_dest = str(EXPORTS_DIR / f"{safe}.docx")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Microsoft Word (.docx)",
            default_dest,
            "Word Document (*.docx)",
        )
        if not path:
            return
        if not path.lower().endswith(".docx"):
            path += ".docx"
        cfg = load_config()
        font_family = cfg.get("editor_font", "David")
        try:
            export_to_docx(
                title=self.title_edit.text().strip(),
                author_name=self.author_edit.text().strip(),
                body_text=self.text_edit.toPlainText(),
                out_path=path,
                font_family=font_family,
            )
            self.voice_pill.setText("Exported .docx")
            QMessageBox.information(self, "Exported to Word", f"Saved RTL Word document with footnotes:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Word Export Failed", str(exc))

    def refresh_saved_haaros(self) -> None:
        if not hasattr(self, "haaros_list"):
            return
        query = self.db_search_edit.text().strip() if hasattr(self, "db_search_edit") else ""
        self.haaros_list.clear()
        records = list_haara_records(query=query, limit=200)
        for rec in records:
            ts = str(rec.get("updated_at", "")).replace("T", " ")[:16]
            sync_icon = "☁" if rec.get("synced_at") else "●"
            title = rec.get("title") or "Untitled"
            name = rec.get("name") or ""
            tags = rec.get("tags") or ""
            line2_parts = [p for p in (name, ts) if p]
            label = f"{sync_icon} {title}\n" + " · ".join(line2_parts)
            if tags:
                label += f"\n[{tags}]"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, rec)
            item.setToolTip(f"Title: {title}\nName: {name}\nTags: {tags}\nUpdated: {ts}")
            self.haaros_list.addItem(item)

    def _open_train_studio(self) -> None:
        from train_studio import TrainVoiceStudioDialog
        dlg = TrainVoiceStudioDialog(self)
        dlg.exec()

    def _open_selected_haara(self, item: Optional[QListWidgetItem]) -> None:
        if not item:
            return
        rec = item.data(Qt.UserRole)
        if not isinstance(rec, dict) or not rec.get("id"):
            return
        fresh = get_haara_record(str(rec["id"])) or rec
        self._loading = True
        self.current_record_id = str(fresh["id"])
        self.current_file = None
        self.author_edit.setText(str(fresh.get("name", "")))
        self.title_edit.setText(str(fresh.get("title", "")))
        self.tags_edit.setText(str(fresh.get("tags", "")))
        body_html = str(fresh.get("body_html") or "")
        if body_html:
            self.text_edit.setHtml(body_html)
        else:
            self.text_edit.setPlainText(str(fresh.get("body", "")))
        self._loading = False
        self._set_dirty(False)
        self.file_path_changed.emit(f"db:{self.current_record_id}")

    def _remove_selected_haara(self) -> None:
        item = self.haaros_list.currentItem()
        if not item:
            return
        rec = item.data(Qt.UserRole)
        if not isinstance(rec, dict) or not rec.get("id"):
            return
        rid = str(rec["id"])
        ans = QMessageBox.question(
            self,
            "Delete Ha'ara",
            f"Delete '{rec.get('title', 'Untitled')}' from your local database?",
        )
        if ans != QMessageBox.Yes:
            return
        delete_haara_record(rid)
        if self.current_record_id == rid:
            self.current_record_id = None
        url = str(load_config().get("cloud_db_url", "")).strip()
        if url:
            try:
                delete_remote_record(url, rid, timeout=10)
            except Exception:
                pass
        self.refresh_saved_haaros()

    def _sync_online_db(self) -> None:
        url = str(load_config().get("cloud_db_url", "")).strip()
        if not url:
            QMessageBox.information(
                self,
                "Online DB Not Configured",
                "Paste your Google Sheets Apps Script Web App URL in Settings → OCR & Editor.\n"
                "See google_sheets_sync.gs and README.md for the 3-step setup.",
            )
            return
        self.sync_db_btn.setEnabled(False)
        self.sync_status_label.setText("Syncing with Google Sheet…")
        self._sync_worker = _CloudSyncWorker(url, parent=self)
        self._sync_worker.finished_ok.connect(self._on_sync_done)
        self._sync_worker.failed.connect(self._on_sync_failed)
        self._sync_worker.start()

    def _on_sync_done(self, res: dict) -> None:
        self.sync_db_btn.setEnabled(True)
        msg = (
            f"Synced ✓ (pulled {res.get('pulled', 0)}, "
            f"updated {res.get('updated_local', 0)}, "
            f"pushed {res.get('pushed', 0)})"
        )
        self.sync_status_label.setText(msg)
        self.refresh_saved_haaros()

    def _on_sync_failed(self, err: str) -> None:
        self.sync_db_btn.setEnabled(True)
        self.sync_status_label.setText(f"Sync failed: {err[:100]}")

    def save_to_database(self, silent: bool = False, push_online: bool = True) -> Optional[dict]:
        title = self.title_edit.text().strip()
        if not title:
            if silent:
                return None
            first_line = self.text_edit.toPlainText().strip().splitlines()
            guess = (first_line[0][:48] if first_line else f"Haara_{datetime.now().strftime('%Y-%m-%d_%H%M')}")
            title, ok = QInputDialog.getText(self, "Save to Database", "Ha'ara Title:", text=guess)
            if not ok or not title.strip():
                return None
            title = title.strip()
            self.title_edit.setText(title)

        author = self.author_edit.text().strip()
        body = self.text_edit.toPlainText()
        _tok, haaros = extract_inline_haaros(body)
        tags = self.tags_edit.text().strip()
        if not tags:
            auto_tags = auto_tag_from_sources(title, body, haaros)
            if auto_tags:
                tags = ", ".join(auto_tags)
                self._loading = True
                self.tags_edit.setText(tags)
                self._loading = False

        rec = upsert_haara_record(
            name=author,
            title=title,
            body=body,
            body_html=self.text_edit.toHtml(),
            haaros_list=haaros,
            tags=tags,
            record_id=self.current_record_id,
        )
        self.current_record_id = rec["id"]
        self._set_dirty(False)
        self.refresh_saved_haaros()
        if not silent:
            self.voice_pill.setText("Saved to DB")

        if push_online:
            url = str(load_config().get("cloud_db_url", "")).strip()
            if url:
                self._push_worker = _CloudPushWorker(url, rec, parent=self)
                self._push_worker.finished_ok.connect(self._on_cloud_push_done)
                self._push_worker.failed.connect(
                    lambda err: self.sync_status_label.setText(f"Saved offline (sync pending: {err[:60]})")
                    if hasattr(self, "sync_status_label")
                    else None
                )
                self._push_worker.start()
        return rec

    def _on_cloud_push_done(self, record_id: str, ts: str) -> None:
        mark_haara_record_synced(record_id, ts or None)
        if hasattr(self, "sync_status_label"):
            self.sync_status_label.setText("Auto-synced to Google Sheet ✓")
        self.refresh_saved_haaros()

    def new_document(self) -> None:
        self._loading = True
        self.current_file = None
        self.current_record_id = None
        self._footnote_counter = 0
        default_author = str(load_config().get("default_author_name", "")).strip()
        self.author_edit.setText(default_author)
        self.title_edit.clear()
        self.tags_edit.clear()
        self.text_edit.setHtml(
            '<html dir="rtl" lang="he"><body dir="rtl" style="text-align: right;">'
            '<h2>בס"ד — קובץ הערות</h2>'
            "<p>כתוב או הכנס בקולך כאן את דברי התורה, ההערות ומראי המקומות...</p>"
            "</body></html>"
        )
        self._loading = False
        self._set_dirty(False)
        self.file_path_changed.emit("")

    def open_file_dialog(self) -> None:
        ensure_directories()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Ha'ara File",
            str(HAAROS_DIR),
            "All Supported (*.docx *.txt *.md *.html *.htm);;"
            "Word Documents (*.docx);;"
            "Text Files (*.txt);;"
            "Markdown Files (*.md);;"
            "HTML Files (*.html *.htm)",
        )
        if path:
            self.load_file(Path(path))

    def load_file(self, path: Path) -> None:
        ext = path.suffix.lower()
        try:
            self._loading = True
            self.current_record_id = None
            if not self.title_edit.text().strip():
                self.title_edit.setText(path.stem)
            if ext in (".html", ".htm"):
                self.text_edit.setHtml(path.read_text(encoding="utf-8"))
            elif ext == ".docx":
                try:
                    import docx
                except ImportError:
                    QMessageBox.warning(self, "Optional Package Missing", "Run: pip install python-docx")
                    return
                document = docx.Document(str(path))
                paragraphs = [
                    f'<p dir="rtl">{html_lib.escape(p.text)}</p>'
                    for p in document.paragraphs if p.text.strip()
                ]
                self.text_edit.setHtml('<html dir="rtl" lang="he"><body dir="rtl">' + "\n".join(paragraphs) + "</body></html>")
            else:
                self.text_edit.setPlainText(path.read_text(encoding="utf-8"))
            self.current_file = path
            self._loading = False
            self._set_dirty(True)
            self.file_path_changed.emit(str(path))
        except Exception as exc:
            self._loading = False
            QMessageBox.critical(self, "Open Failed", f"Could not open file:\n{exc}")

    def save_document(self) -> None:
        self.save_to_database()

    def save_as_dialog(self) -> None:
        self.export_word_docx_dialog()

    def save_to_path(self, path: Path, silent: bool = False) -> None:
        ext = path.suffix.lower()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if ext == ".docx":
                cfg = load_config()
                export_to_docx(
                    title=self.title_edit.text().strip(),
                    author_name=self.author_edit.text().strip(),
                    body_text=self.text_edit.toPlainText(),
                    out_path=path,
                    font_family=cfg.get("editor_font", "David"),
                )
            elif ext == ".md":
                path.write_text(self._to_simple_markdown(), encoding="utf-8")
            elif ext in (".html", ".htm"):
                raw_html = self.text_edit.toHtml()
                if 'dir="rtl"' not in raw_html[:250].lower():
                    raw_html = raw_html.replace("<html", '<html dir="rtl" lang="he"', 1)
                path.write_text(raw_html, encoding="utf-8")
            else:
                path.write_text(self.text_edit.toPlainText(), encoding="utf-8")

            self.current_file = path
            self._set_dirty(False)
            self.file_path_changed.emit(str(path))
        except Exception as exc:
            if not silent:
                QMessageBox.critical(self, "Save Failed", f"Could not save file:\n{exc}")

    def _to_simple_markdown(self) -> str:
        doc = self.text_edit.document()
        lines = []
        block = doc.begin()
        while block.isValid():
            text = block.text().strip()
            level = block.blockFormat().headingLevel()
            lines.append(f"{'#' * min(level, 6)} {text}" if (level > 0 and text) else text)
            block = block.next()
        return "\n\n".join(lines).strip() + "\n"
