"""Settings dialog for Ma'areches Kovetz Ha'aros.

Allows configuring Groq/Gemini API keys and voice recognition defaults for 8 GB RAM /
Intel Iris Xe with 128 MB dedicated VRAM, 3.8 GB shared memory), toggling optional
offline Ollama fallback, selecting CPU-only faster-whisper settings, configuring
Tesseract OCR path, and customizing the RTL editor and style profile.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFontComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from db import (
    CONFIG_PATH,
    delete_roshei_teivos,
    list_roshei_teivos,
    load_config,
    save_config,
    upsert_roshei_teivos,
    get_custom_whisper_model_path,
    validate_whisper_model_dir,
)
from voice_engine import test_custom_whisper_model


def detect_default_tesseract() -> str:
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ):
        if Path(candidate).exists():
            return candidate
    return ""


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings — Ma'areches Kovetz Ha'aros")
        self.resize(650, 560)
        self.setMinimumSize(480, 420)
        self.cfg: Dict = load_config()
        self._build_ui()
        self._load_values()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        self.settings_tabs = QTabWidget()

        hw_banner = QLabel(
            "<b>Hardware Profile:</b> 64-bit Windows · 8 GB RAM · Intel Iris Xe "
            "(128 MB dedicated VRAM, 3.8 GB shared memory)<br>"
            "<b>Recommended Default:</b> Online free-tier <b>Gemini API</b> "
            "(zero local GPU/VRAM overhead) for voice, chat, and review."
        )
        hw_banner.setWordWrap(True)
        hw_banner.setStyleSheet(
            "background: #eef6ff; border: 1px solid #b6d4fe; border-radius: 6px; padding: 8px; color: #1e3a5f;"
        )
        layout.addWidget(hw_banner)

        tabs = self.settings_tabs
        layout.addWidget(tabs)

        # --- Tab 1: AI & API Keys ---
        ai_tab = QWidget()
        ai_form = QFormLayout(ai_tab)

        self.backend_combo = QComboBox()
        self.backend_combo.addItem("Google Gemini API — Online Free Tier (0 VRAM)", "gemini")
        self.backend_combo.addItem("Groq API — Llama 3.3 70B Free Tier (Fast, 0 VRAM)", "groq")
        self.backend_combo.addItem("Ollama — Offline Local CPU Fallback (Uses RAM)", "ollama")
        ai_form.addRow("Active AI Backend:", self.backend_combo)

        key_row = QHBoxLayout()
        self.gemini_key_edit = QLineEdit()
        self.gemini_key_edit.setEchoMode(QLineEdit.Password)
        self.gemini_key_edit.setPlaceholderText("Paste your free Gemini API key from Google AI Studio...")
        self.show_key_btn = QPushButton("Show")
        self.show_key_btn.setCheckable(True)
        self.show_key_btn.toggled.connect(
            lambda checked: (
                self.gemini_key_edit.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password),
                self.show_key_btn.setText("Hide" if checked else "Show"),
            )
        )
        key_row.addWidget(self.gemini_key_edit, 1)
        key_row.addWidget(self.show_key_btn)
        ai_form.addRow("Gemini API Key:", key_row)

        key_note = QLabel(
            'Get a free key at <a href="https://aistudio.google.com/">aistudio.google.com</a>. '
            f"Stored locally only in: <code>{CONFIG_PATH}</code>"
        )
        key_note.setOpenExternalLinks(True)
        key_note.setWordWrap(True)
        ai_form.addRow("", key_note)

        self.gemini_model_combo = QComboBox()
        self.gemini_model_combo.setEditable(True)
        self.gemini_model_combo.addItems([
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.0-flash",
        ])
        ai_form.addRow("Gemini Model:", self.gemini_model_combo)

        groq_key_row = QHBoxLayout()
        self.groq_key_edit = QLineEdit()
        self.groq_key_edit.setEchoMode(QLineEdit.Password)
        self.groq_key_edit.setPlaceholderText("Paste your free Groq API key from console.groq.com/keys...")
        self.show_groq_btn = QPushButton("Show")
        self.show_groq_btn.setCheckable(True)
        self.show_groq_btn.toggled.connect(
            lambda checked: (
                self.groq_key_edit.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password),
                self.show_groq_btn.setText("Hide" if checked else "Show"),
            )
        )
        groq_key_row.addWidget(self.groq_key_edit, 1)
        groq_key_row.addWidget(self.show_groq_btn)
        ai_form.addRow("Groq API Key:", groq_key_row)

        groq_note = QLabel(
            'Get a free key at <a href="https://console.groq.com/keys">console.groq.com/keys</a>. '
            "When both API keys are configured, Gemini automatically backs up Groq for chat, "
            "review, and voice if the selected service fails. Gemini is also used for AI Vision OCR."
        )
        groq_note.setOpenExternalLinks(True)
        groq_note.setWordWrap(True)
        ai_form.addRow("", groq_note)

        self.groq_chat_combo = QComboBox()
        self.groq_chat_combo.setEditable(True)
        self.groq_chat_combo.addItems([
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ])
        ai_form.addRow("Groq Chat Model:", self.groq_chat_combo)

        self.groq_voice_combo = QComboBox()
        self.groq_voice_combo.setEditable(True)
        self.groq_voice_combo.addItems([
            "whisper-large-v3",
            "whisper-large-v3-turbo",
        ])
        ai_form.addRow("Groq Voice Model:", self.groq_voice_combo)

        self.ollama_url_edit = QLineEdit()
        self.ollama_url_edit.setPlaceholderText("http://localhost:11434")
        ai_form.addRow("Ollama URL:", self.ollama_url_edit)

        self.ollama_model_combo = QComboBox()
        self.ollama_model_combo.setEditable(True)
        self.ollama_model_combo.addItems([
            "qwen2.5:1.5b",
            "qwen2.5:3b",
            "llama3.2:3b",
        ])
        ai_form.addRow("Ollama Model (8 GB RAM):", self.ollama_model_combo)

        ollama_note = QLabel(
            "Note: With 8 GB RAM and 128 MB dedicated VRAM, keep local Ollama models at "
            "1.5B–3B parameters (CPU + shared memory). Gemini online requires zero local RAM/VRAM."
        )
        ollama_note.setWordWrap(True)
        ollama_note.setStyleSheet("color: #555; font-size: 11px;")
        ai_form.addRow("", ollama_note)

        tabs.addTab(ai_tab, "AI & API Keys")

        # --- Tab 2: Voice & Whisper ---
        voice_tab = QWidget()
        voice_form = QFormLayout(voice_tab)

        self.voice_engine_combo = QComboBox()
        self.voice_engine_combo.addItem(
            "Groq (Whisper Large v3 — prioritize transcription accuracy)",
            "groq",
        )
        self.voice_engine_combo.addItem(
            "Gemini Online Audio (0 GPU/VRAM — Backup / Ashkenazi Mixed)",
            "gemini",
        )
        self.voice_engine_combo.addItem(
            "My Fine-Tuned Model (Offline)",
            "custom_whisper",
        )
        self.voice_engine_combo.addItem(
            "faster-whisper Offline (CPU-only, int8, No CUDA)",
            "whisper",
        )
        voice_form.addRow("Default Voice Mode:", self.voice_engine_combo)

        self.whisper_model_combo = QComboBox()
        self.whisper_model_combo.addItem("base (~145 MB download, faster on CPU)", "base")
        self.whisper_model_combo.addItem("small (~460 MB download, better accuracy, slower on CPU)", "small")
        voice_form.addRow("Offline Whisper Model:", self.whisper_model_combo)

        self.voice_interval_combo = QComboBox()
        self.voice_interval_combo.addItem("Pause (Google Docs style — flushes after silence)", -1)
        self.voice_interval_combo.addItem("After Stop (Best Accuracy — Default)", 0)
        self.voice_interval_combo.addItem("Live ~2s chunks (Fastest — may cut words / hit RPM)", 2)
        self.voice_interval_combo.addItem("Live ~4s chunks (Balanced near-instant)", 4)
        self.voice_interval_combo.addItem("Live ~6s chunks (Recommended for Gemini free tier)", 6)
        voice_form.addRow("Dictation Mode:", self.voice_interval_combo)

        self.pause_sec_spin = QDoubleSpinBox()
        self.pause_sec_spin.setRange(0.8, 3.0)
        self.pause_sec_spin.setSingleStep(0.1)
        self.pause_sec_spin.setSuffix(" s silence")
        self.pause_sec_spin.setToolTip("Used in Pause (Google Docs style) mode: waits this long after speech stops before transcribing.")
        voice_form.addRow("Pause Silence Threshold:", self.pause_sec_spin)

        self.auto_replace_voice_cb = QCheckBox(
            "Automatically apply your exact saved spelling corrections after transcription"
        )
        voice_form.addRow("", self.auto_replace_voice_cb)

        self.voice_punct_cb = QCheckBox(
            "Enable spoken punctuation commands (period, comma, brackets, new line, etc.)"
        )
        voice_form.addRow("", self.voice_punct_cb)

        self.two_pass_cb = QCheckBox(
            "AI voice proofreader (can rewrite words; off by default)"
        )
        voice_form.addRow("", self.two_pass_cb)

        cm_row = QHBoxLayout()
        self.custom_whisper_edit = QLineEdit()
        self.custom_whisper_edit.setPlaceholderText("Optional: unzipped CTranslate2 int8 folder (e.g. data/whisper_finetuned)")
        self.custom_whisper_edit.textChanged.connect(self._update_custom_whisper_status)
        cm_btn = QPushButton("Browse…")
        cm_btn.clicked.connect(self._browse_custom_whisper)
        cm_clear_btn = QPushButton("Clear")
        cm_clear_btn.setToolTip("Clear custom folder path")
        cm_clear_btn.clicked.connect(lambda: self.custom_whisper_edit.setText(""))
        cm_default_btn = QPushButton("Set as Default")
        cm_default_btn.setToolTip("Switch Default Voice Mode above to My Fine-Tuned Model (Offline)")
        cm_default_btn.clicked.connect(self._set_custom_whisper_as_default)
        cm_test_btn = QPushButton("Test Custom Model")
        cm_test_btn.setToolTip("Verify the folder and dry-load the model with faster-whisper (CPU int8)")
        cm_test_btn.clicked.connect(self._test_custom_whisper_model)
        cm_row.addWidget(self.custom_whisper_edit, 1)
        cm_row.addWidget(cm_btn)
        cm_row.addWidget(cm_clear_btn)
        voice_form.addRow("Custom Fine-Tuned Model Folder:", cm_row)

        cm_actions = QHBoxLayout()
        cm_actions.addWidget(cm_default_btn)
        cm_actions.addWidget(cm_test_btn)
        cm_actions.addStretch(1)
        voice_form.addRow("", cm_actions)

        self.custom_whisper_status = QLabel("Using default built-in Whisper model size.")
        self.custom_whisper_status.setWordWrap(True)
        self.custom_whisper_status.setStyleSheet("color: #555; font-size: 11px;")
        voice_form.addRow("", self.custom_whisper_status)

        whisper_note = QLabel(
            "Offline faster-whisper runs strictly with <code>device=\"cpu\"</code> and "
            "<code>compute_type=\"int8\"</code> — no NVIDIA GPU or CUDA packages are required.<br>"
            "<b>Fine-tuning quick guide:</b> Export <code>ashkenazi_voice_training_dataset.zip</code> "
            "from <b>Train My Voice</b> → upload to the <b>root of My Drive</b> → run "
            "<code>colab_whisper_finetune (correct version).ipynb</code> on a free Colab <b>T4 GPU</b> → "
            "unzip the exported folder into <code>data/whisper_finetuned/</code> and select it above. "
            "Keep your <code>data/</code> folder when upgrading app versions."
        )
        whisper_note.setWordWrap(True)
        whisper_note.setStyleSheet("color: #444; font-size: 11px;")
        voice_form.addRow("", whisper_note)

        tabs.addTab(voice_tab, "Voice & Whisper")

        # --- Tab 3: OCR & Editor ---
        editor_tab = QWidget()
        ed_form = QFormLayout(editor_tab)

        tess_row = QHBoxLayout()
        self.tesseract_edit = QLineEdit()
        self.tesseract_edit.setPlaceholderText(r"Optional: C:\Program Files\Tesseract-OCR\tesseract.exe")
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_tesseract)
        detect_btn = QPushButton("Auto-Detect")
        detect_btn.clicked.connect(self._auto_detect_tesseract)
        tess_row.addWidget(self.tesseract_edit, 1)
        tess_row.addWidget(browse_btn)
        tess_row.addWidget(detect_btn)
        ed_form.addRow("Tesseract Path (OCR):", tess_row)

        self.font_combo = QFontComboBox()
        ed_form.addRow("Default Editor Font:", self.font_combo)

        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(9, 36)
        ed_form.addRow("Default Font Size:", self.font_size_spin)

        self.strip_niqqud_cb = QCheckBox("Quote text without nekudos or punctuation")
        self.strip_niqqud_cb.setToolTip(
            "Strips Hebrew vowel points, cantillation marks, and sentence punctuation while keeping acronyms like רמב\"ם and וכו' intact."
        )
        ed_form.addRow("", self.strip_niqqud_cb)

        self.mef_prio_edit = QLineEdit()
        self.mef_prio_edit.setPlaceholderText("Rashi, Tosafot, Maharsha, Ramban, Ibn Ezra...")
        self.mef_prio_edit.setToolTip("Comma-separated commentator order shown first in the Meforshim panel.")
        ed_form.addRow("Meforshim Priority:", self.mef_prio_edit)

        self.style_edit = QTextEdit()
        self.style_edit.setMinimumHeight(110)
        self.style_edit.setPlaceholderText(
            "Describe your writing style for AI chat drafts (e.g., Kovetz Ha'aros, Yeshivish Hebrew, Chabad Chassidus tone)..."
        )
        ed_form.addRow("Style Profile Notes:", self.style_edit)

        self.default_author_edit = QLineEdit()
        self.default_author_edit.setPlaceholderText("Default writer name for new Ha'aros (optional)")
        ed_form.addRow("Default Author Name:", self.default_author_edit)

        self.cloud_db_url_edit = QLineEdit()
        self.cloud_db_url_edit.setPlaceholderText("https://script.google.com/macros/s/.../exec (optional)")
        ed_form.addRow("Online DB URL (Sheets):", self.cloud_db_url_edit)

        cloud_note = QLabel(
            "Paste the Web App URL from <code>google_sheets_sync.gs</code> to auto-sync your "
            "Ha'aros database (Name, Title, Body, Tags) to a free Google Sheet. "
            "Local SQLite always works offline even if left blank."
        )
        cloud_note.setWordWrap(True)
        cloud_note.setStyleSheet("color: #555; font-size: 11px;")
        ed_form.addRow("", cloud_note)

        tabs.addTab(editor_tab, "OCR & Editor")

        # --- Tab 4: Roshei Teivos Dictionary ---
        rt_tab = QWidget()
        rt_layout = QVBoxLayout(rt_tab)
        rt_note = QLabel(
            "Manage your Chabad & Torah abbreviations (used by reference detection, EPUB search, and 2-pass voice cleanup)."
        )
        rt_note.setWordWrap(True)
        rt_note.setStyleSheet("color: #555; font-size: 11px;")
        rt_layout.addWidget(rt_note)

        self.rt_table = QTableWidget(0, 4)
        self.rt_table.setHorizontalHeaderLabels(["Abbreviation", "Hebrew Expansion", "English / Sefaria", "Category"])
        self.rt_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.rt_table.setSelectionBehavior(QTableWidget.SelectRows)
        rt_layout.addWidget(self.rt_table, 1)

        add_rt_row = QHBoxLayout()
        self.rt_abbr_edit = QLineEdit()
        self.rt_abbr_edit.setPlaceholderText('e.g. לקו"ש')
        self.rt_he_edit = QLineEdit()
        self.rt_he_edit.setPlaceholderText("Hebrew expansion")
        self.rt_en_edit = QLineEdit()
        self.rt_en_edit.setPlaceholderText("English / Sefaria name")
        rt_add_btn = QPushButton("Add / Update")
        rt_add_btn.setProperty("primary", True)
        rt_add_btn.clicked.connect(self._add_roshei_teivos)
        rt_del_btn = QPushButton("Delete Selected")
        rt_del_btn.clicked.connect(self._delete_selected_roshei_teivos)
        add_rt_row.addWidget(self.rt_abbr_edit)
        add_rt_row.addWidget(self.rt_he_edit)
        add_rt_row.addWidget(self.rt_en_edit)
        add_rt_row.addWidget(rt_add_btn)
        add_rt_row.addWidget(rt_del_btn)
        rt_layout.addLayout(add_rt_row)

        tabs.addTab(rt_tab, "Roshei Teivos")
        self._roshei_teivos_tab_index = tabs.indexOf(rt_tab)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def open_roshei_teivos_tab(self) -> None:
        self.settings_tabs.setCurrentIndex(self._roshei_teivos_tab_index)

    def _load_values(self) -> None:
        idx = self.backend_combo.findData(self.cfg.get("ai_backend", "gemini"))
        if idx >= 0:
            self.backend_combo.setCurrentIndex(idx)
        self.gemini_key_edit.setText(self.cfg.get("gemini_api_key", ""))
        self.gemini_model_combo.setCurrentText(self.cfg.get("gemini_model", "gemini-3.5-flash-lite"))
        self.groq_key_edit.setText(self.cfg.get("groq_api_key", ""))
        self.groq_chat_combo.setCurrentText(self.cfg.get("groq_chat_model", "llama-3.3-70b-versatile"))
        self.groq_voice_combo.setCurrentText(self.cfg.get("groq_voice_model", "whisper-large-v3"))
        self.ollama_url_edit.setText(self.cfg.get("ollama_url", "http://localhost:11434"))
        self.ollama_model_combo.setCurrentText(self.cfg.get("ollama_model", "qwen2.5:1.5b"))

        vidx = self.voice_engine_combo.findData(self.cfg.get("voice_engine", "groq"))
        if vidx >= 0:
            self.voice_engine_combo.setCurrentIndex(vidx)
        widx = self.whisper_model_combo.findData(self.cfg.get("whisper_model", "base"))
        iidx = self.voice_interval_combo.findData(int(self.cfg.get("voice_chunk_seconds", 0)))
        self.pause_sec_spin.setValue(float(self.cfg.get("voice_pause_seconds", 1.5)))
        if iidx >= 0:
            self.voice_interval_combo.setCurrentIndex(iidx)
        self.auto_replace_voice_cb.setChecked(bool(self.cfg.get("auto_replace_voice_text", True)))
        self.voice_punct_cb.setChecked(bool(self.cfg.get("voice_punctuation_commands", True)))
        self.two_pass_cb.setChecked(bool(self.cfg.get("voice_two_pass_cleanup", False)))
        self.custom_whisper_edit.setText(get_custom_whisper_model_path(self.cfg))
        self._update_custom_whisper_status()
        if widx >= 0:
            self.whisper_model_combo.setCurrentIndex(widx)

        self.tesseract_edit.setText(self.cfg.get("tesseract_path", "") or detect_default_tesseract())
        font = self.font_combo.currentFont()
        font.setFamily(self.cfg.get("editor_font", "David"))
        self.font_combo.setCurrentFont(font)
        self.font_size_spin.setValue(int(self.cfg.get("editor_font_size", 14)))
        self.strip_niqqud_cb.setChecked(bool(self.cfg.get("strip_quote_niqqud_and_punct", True)))
        self.mef_prio_edit.setText(str(self.cfg.get("meforshim_priority", "") or ""))
        self._refresh_rt_table()
        self.style_edit.setPlainText(self.cfg.get("style_instructions", ""))
        self.default_author_edit.setText(self.cfg.get("default_author_name", ""))
        self.cloud_db_url_edit.setText(self.cfg.get("cloud_db_url", ""))

    def _browse_tesseract(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Locate tesseract.exe",
            "",
            "Executables (*.exe);;All Files (*)",
        )
        if path:
            self.tesseract_edit.setText(path)

    def _auto_detect_tesseract(self) -> None:
        found = detect_default_tesseract()
        if found:
            self.tesseract_edit.setText(found)
            QMessageBox.information(self, "Tesseract Found", f"Detected:\n{found}")
        else:
            QMessageBox.warning(
                self,
                "Tesseract Not Found",
                "Tesseract OCR was not detected on this PC.\n"
                "It is only needed for scanned PDFs; digital PDFs convert without it.",
            )

    def _save_and_accept(self) -> None:
        self.cfg["ai_backend"] = self.backend_combo.currentData()
        self.cfg["text_provider"] = self.backend_combo.currentData()
        self.cfg["groq_api_key"] = self.groq_key_edit.text().strip()
        self.cfg["groq_chat_model"] = self.groq_chat_combo.currentText().strip() or "llama-3.3-70b-versatile"
        self.cfg["groq_voice_model"] = self.groq_voice_combo.currentText().strip() or "whisper-large-v3"
        self.cfg["gemini_api_key"] = self.gemini_key_edit.text().strip()
        self.cfg["gemini_model"] = self.gemini_model_combo.currentText().strip() or "gemini-3.5-flash-lite"
        self.cfg["ollama_url"] = self.ollama_url_edit.text().strip() or "http://localhost:11434"
        self.cfg["ollama_model"] = self.ollama_model_combo.currentText().strip() or "qwen2.5:1.5b"
        self.cfg["voice_engine"] = self.voice_engine_combo.currentData()
        self.cfg["whisper_model"] = self.whisper_model_combo.currentData()
        self.cfg["voice_chunk_seconds"] = int(self.voice_interval_combo.currentData())
        self.cfg["voice_pause_seconds"] = round(float(self.pause_sec_spin.value()), 2)
        self.cfg["auto_replace_voice_text"] = self.auto_replace_voice_cb.isChecked()
        self.cfg["voice_punctuation_commands"] = self.voice_punct_cb.isChecked()
        self.cfg["voice_two_pass_cleanup"] = self.two_pass_cb.isChecked()
        custom_model_val = self.custom_whisper_edit.text().strip()
        self.cfg["custom_whisper_model_path"] = custom_model_val
        self.cfg["whisper_custom_model_path"] = custom_model_val
        self.cfg["tesseract_path"] = self.tesseract_edit.text().strip()
        self.cfg["editor_font"] = self.font_combo.currentFont().family()
        self.cfg["editor_font_size"] = self.font_size_spin.value()
        self.cfg["strip_quote_niqqud_and_punct"] = self.strip_niqqud_cb.isChecked()
        self.cfg["meforshim_priority"] = self.mef_prio_edit.text().strip()
        self.cfg["style_instructions"] = self.style_edit.toPlainText().strip()
        self.cfg["default_author_name"] = self.default_author_edit.text().strip()
        self.cfg["cloud_db_url"] = self.cloud_db_url_edit.text().strip()
        save_config(self.cfg)
        self.accept()

    def _browse_custom_whisper(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Fine-Tuned CTranslate2 Whisper Folder")
        if folder:
            self.custom_whisper_edit.setText(folder)
            self._update_custom_whisper_status()

    def _set_custom_whisper_as_default(self) -> None:
        raw = self.custom_whisper_edit.text().strip()
        ok, msg = validate_whisper_model_dir(raw)
        if not raw or not ok:
            QMessageBox.warning(
                self,
                "Custom Model Folder Required",
                (msg or "Please pick a valid fine-tuned CTranslate2 Whisper model folder first."),
            )
            return
        idx = self.voice_engine_combo.findData("custom_whisper")
        if idx >= 0:
            self.voice_engine_combo.setCurrentIndex(idx)
        self.custom_whisper_status.setText(
            "Valid folder ✓ — Default Voice Mode set to My Fine-Tuned Model (Offline). Click Save to apply."
        )
        self.custom_whisper_status.setStyleSheet("color: #1B7A43; font-size: 11px;")

    def _test_custom_whisper_model(self) -> None:
        raw = self.custom_whisper_edit.text().strip()
        ok, msg = test_custom_whisper_model(raw)
        if ok:
            self.custom_whisper_status.setText(msg)
            self.custom_whisper_status.setStyleSheet("color: #1B7A43; font-size: 11px;")
            QMessageBox.information(self, "Custom Model OK", msg)
        else:
            self.custom_whisper_status.setText(msg.replace("\n", " "))
            self.custom_whisper_status.setStyleSheet("color: #B45309; font-size: 11px;")
            QMessageBox.warning(self, "Custom Model Check", msg)

    def _update_custom_whisper_status(self, _text: str = "") -> None:
        if not hasattr(self, "custom_whisper_status"):
            return
        raw = self.custom_whisper_edit.text().strip()
        ok, msg = validate_whisper_model_dir(raw)
        if not raw:
            color = "#555"
        elif ok:
            color = "#1B7A43"
        else:
            color = "#B45309"
        self.custom_whisper_status.setText(msg)
        self.custom_whisper_status.setStyleSheet(f"color: {color}; font-size: 11px;")

    def _refresh_rt_table(self) -> None:
        rows = list_roshei_teivos()
        self.rt_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            it0 = QTableWidgetItem(str(r.get("abbr", "")))
            it0.setData(Qt.UserRole, int(r.get("id", 0)))
            self.rt_table.setItem(i, 0, it0)
            self.rt_table.setItem(i, 1, QTableWidgetItem(str(r.get("expansion_he", ""))))
            self.rt_table.setItem(i, 2, QTableWidgetItem(str(r.get("expansion_en", ""))))
            self.rt_table.setItem(i, 3, QTableWidgetItem(str(r.get("category", "general"))))

    def _add_roshei_teivos(self) -> None:
        abbr = self.rt_abbr_edit.text().strip()
        if not abbr:
            return
        upsert_roshei_teivos(abbr, self.rt_he_edit.text().strip(), self.rt_en_edit.text().strip(), category="custom")
        self.rt_abbr_edit.clear()
        self.rt_he_edit.clear()
        self.rt_en_edit.clear()
        self._refresh_rt_table()

    def _delete_selected_roshei_teivos(self) -> None:
        row = self.rt_table.currentRow()
        if row < 0:
            return
        item = self.rt_table.item(row, 0)
        if item and item.data(Qt.UserRole):
            delete_roshei_teivos(int(item.data(Qt.UserRole)))
            self._refresh_rt_table()
