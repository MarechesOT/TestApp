"""Main entry point for Ma'areches Kovetz Ha'aros (Torah Editorial Desk).

Optimized for 64-bit Windows PCs with 8 GB RAM and Intel Iris Xe integrated graphics
(128 MB dedicated VRAM, 3.8 GB shared memory).
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QTabWidget,
)

from chat_panel import ChatPanel
from db import (
    BASE_DIR,
    init_all_dbs,
    list_books,
    list_corrections,
    load_config,
    save_document_snapshot,
)
from editor import EditorWidget
from legacy_import import import_legacy_app_data
from history_panel import HistoryDialog
from pdf_epub_bank import PdfBankPanel
from reviewer import ReviewerPanel
from settings_dialog import SettingsDialog
from sources_sidebar import SourcesSidebar
from theme import APP_STYLESHEET
from voice_engine import VoicePanel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        init_all_dbs()

        self.setWindowTitle("Ma'areches Kovetz Ha'aros — מערכת קובץ הערות")
        self.resize(1180, 680)
        self.setMinimumSize(820, 520)

        self.editor = EditorWidget(self)
        self.sources_panel = SourcesSidebar(self.editor, self)
        self.voice_panel = VoicePanel(self)
        self.chat_panel = ChatPanel(self.editor, self)
        self.reviewer_panel = ReviewerPanel(self.editor, self)
        self.pdf_bank_panel = PdfBankPanel(self)

        # Layout: Central RTL editor (right) + sleek tabbed workspace (left)
        splitter = QSplitter(Qt.Horizontal, self)
        splitter.setContentsMargins(6, 4, 6, 4)
        self.setCentralWidget(splitter)

        self.side_tabs = QTabWidget()
        self.side_tabs.setMinimumWidth(300)
        self.side_tabs.addTab(self.sources_panel, "📚 Sources")
        self.side_tabs.addTab(self.pdf_bank_panel, "📄 PDF Bank")
        self.side_tabs.addTab(self.voice_panel, "🧠 Learned Words")
        self.side_tabs.addTab(self.chat_panel, "💬 AI Chat")
        self.side_tabs.addTab(self.reviewer_panel, "✓ Review")

        splitter.addWidget(self.side_tabs)
        splitter.addWidget(self.editor)
        splitter.setSizes([380, 800])

        # Cross-panel signals
        self.sources_panel.paste_requested.connect(self.editor.insert_text_at_cursor)
        self.sources_panel.insert_footnote_requested.connect(self.editor.insert_footnote)
        self.voice_panel.insert_text_requested.connect(self.editor.insert_text_at_cursor)
        self.voice_panel.stats_changed.connect(self.update_status_bar)
        self.editor.voice_stats_changed.connect(self._on_learned_words_updated)
        self.chat_panel.insert_text_requested.connect(self.editor.insert_text_at_cursor)
        if hasattr(self.chat_panel, "open_settings_requested"):
            self.chat_panel.open_settings_requested.connect(self._open_settings)
        self.pdf_bank_panel.bank_updated.connect(self._on_learned_words_updated)
        self.reviewer_panel.snapshot_saved.connect(
            lambda: self.statusBar().showMessage("Safety snapshot saved before review edit.", 4000)
        )
        self.editor.file_path_changed.connect(self._on_file_path_changed)
        self.editor.file_path_changed.connect(self.sources_panel.reset_dismissed_refs)

        self._build_menus()
        self._build_status_bar()
        self.update_status_bar()

    def _on_learned_words_updated(self) -> None:
        self.voice_panel.refresh_dictionary()
        self.update_status_bar()

    def _build_menus(self) -> None:
        menu_bar = self.menuBar()

        # File
        file_menu = menu_bar.addMenu("&File")
        new_act = QAction("New Ha'ara", self)
        new_act.setShortcut("Ctrl+N")
        new_act.triggered.connect(self.editor.new_document)
        file_menu.addAction(new_act)

        open_act = QAction("Open Ha'ara…", self)
        open_act.setShortcut("Ctrl+O")
        open_act.triggered.connect(self.editor.open_file_dialog)
        file_menu.addAction(open_act)

        save_act = QAction("Save Ha'ara", self)
        save_act.setShortcut("Ctrl+S")
        save_act.triggered.connect(self.editor.save_document)
        file_menu.addAction(save_act)

        save_as_act = QAction("Save As…", self)
        save_as_act.setShortcut("Ctrl+Shift+S")
        save_as_act.triggered.connect(self.editor.save_as_dialog)
        file_menu.addAction(save_as_act)

        file_menu.addSeparator()
        import_old_act = QAction("Import Old App Data…", self)
        import_old_act.triggered.connect(self._import_legacy_data)
        file_menu.addAction(import_old_act)

        snap_act = QAction("Save Snapshot / Note…", self)
        snap_act.setShortcut("Ctrl+Shift+H")
        snap_act.triggered.connect(self._quick_save_snapshot)
        file_menu.addAction(snap_act)

        hist_act = QAction("Version History…", self)
        hist_act.setShortcut("Ctrl+H")
        hist_act.triggered.connect(self._open_history_dialog)
        file_menu.addAction(hist_act)

        file_menu.addSeparator()
        exit_act = QAction("Exit", self)
        exit_act.triggered.connect(self.close)
        file_menu.addAction(exit_act)

        # Edit
        edit_menu = menu_bar.addMenu("&Edit")
        undo_act = QAction("Undo", self)
        undo_act.setShortcut("Ctrl+Z")
        undo_act.triggered.connect(self.editor.text_edit.undo)
        edit_menu.addAction(undo_act)

        redo_act = QAction("Redo", self)
        redo_act.setShortcut("Ctrl+Y")
        redo_act.triggered.connect(self.editor.text_edit.redo)
        edit_menu.addAction(redo_act)

        # Tools
        tools_menu = menu_bar.addMenu("&Tools")
        for idx, label in enumerate([
            "AI Smart Torah Sources",
            "PDF-to-EPUB Bank (AI Vision OCR)",
            "Learned Words (Voice & OCR)",
            "Style-Matching AI Chat",
            "Suggest-Only Reviewer",
        ]):
            act = QAction(label, self)
            act.triggered.connect(lambda _c=False, i=idx: self.side_tabs.setCurrentIndex(i))
            tools_menu.addAction(act)

        tools_menu.addSeparator()
        vocabulary_act = QAction("Manage Custom Spellings & Learned Words", self)
        vocabulary_act.triggered.connect(lambda: self.side_tabs.setCurrentIndex(2))
        tools_menu.addAction(vocabulary_act)

        roshei_act = QAction("Manage Roshei Teivos…", self)
        roshei_act.triggered.connect(self._open_roshei_teivos)
        tools_menu.addAction(roshei_act)

        tools_menu.addSeparator()
        tools_hist = QAction("Version History & Notes…", self)
        tools_hist.triggered.connect(self._open_history_dialog)
        tools_menu.addAction(tools_hist)

        # Settings
        settings_menu = menu_bar.addMenu("&Settings")
        open_settings = QAction("Preferences & API Keys…", self)
        open_settings.triggered.connect(self._open_settings)
        settings_menu.addAction(open_settings)

        # Help
        help_menu = menu_bar.addMenu("&Help")
        about_act = QAction("About", self)
        about_act.triggered.connect(self._show_about)
        help_menu.addAction(about_act)

    def _build_status_bar(self) -> None:
        self.status_badge = QLabel("")
        self.statusBar().addPermanentWidget(self.status_badge)

    def update_status_bar(self) -> None:
        cfg = load_config()
        backend = str(cfg.get("text_provider") or cfg.get("ai_backend") or "gemini").lower()
        if backend == "groq":
            key_state = "key set" if cfg.get("groq_api_key", "").strip() else "no key yet"
            backup = " + Gemini backup" if cfg.get("gemini_api_key", "").strip() else ""
            ai_text = f"Groq ({key_state}{backup})"
        elif backend == "gemini":
            key_state = "key set" if cfg.get("gemini_api_key", "").strip() else "no key yet"
            backup = " + Groq backup" if cfg.get("groq_api_key", "").strip() else ""
            ai_text = f"Gemini ({key_state}{backup})"
        else:
            ai_text = f"Ollama ({cfg.get('ollama_model', 'qwen2.5:1.5b')})"
        rules_count = len(list_corrections())
        books_count = len(list_books())
        self.status_badge.setText(
            f"  AI: {ai_text}   |   Learned Fixes: {rules_count}   |   Indexed Books: {books_count}  "
        )

    def _on_file_path_changed(self, path_str: str) -> None:
        if path_str:
            self.setWindowTitle(f"{Path(path_str).name} — Ma'areches Kovetz Ha'aros")
        else:
            self.setWindowTitle("Ma'areches Kovetz Ha'aros — מערכת קובץ הערות")

    def _quick_save_snapshot(self) -> None:
        note, ok = QInputDialog.getText(
            self,
            "Save Snapshot / Note",
            "Short note for this version (optional):",
        )
        if not ok:
            return
        cur_file = self.editor.current_file
        doc_key = str(cur_file.resolve()) if cur_file else "unsaved-buffer"
        doc_title = cur_file.name if cur_file else "Untitled Ha'ara"
        save_document_snapshot(
            doc_key=doc_key,
            doc_title=doc_title,
            content_html=self.editor.get_html(),
            content_text=self.editor.get_plain_text(),
            note=note.strip() or "Manual snapshot",
        )
        self.statusBar().showMessage("Snapshot saved to Version History.", 4000)

    def _import_legacy_data(self) -> None:
        if any(worker.isRunning() for worker in self.findChildren(QThread)):
            QMessageBox.warning(
                self,
                "Wait for Background Work",
                "Stop or wait for current voice, AI, or source-indexing tasks before importing old app data.",
            )
            return
        if self.editor._dirty:
            QMessageBox.warning(
                self,
                "Save Current Edits First",
                "Save the current document before importing. The import replaces same-name local "
                "databases and settings; the current data and library will be backed up.",
            )
            return
        guessed_old_root = BASE_DIR.parent / "maareches_kovetz_haaros"
        start_dir = str(guessed_old_root if guessed_old_root.is_dir() else BASE_DIR.parent)
        source_root = QFileDialog.getExistingDirectory(
            self,
            "Select the Old App Folder",
            start_dir,
        )
        if not source_root:
            return
        answer = QMessageBox.question(
            self,
            "Import Old App Data",
            "Import the selected app's local databases, settings, recordings, documents, and library? "
            "Files with matching names will be replaced. The current data and library will be moved "
            "to a dated backup folder first. Everything stays on this PC.",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            result = import_legacy_app_data(source_root)
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", str(exc))
            return
        QMessageBox.information(
            self,
            "Import Complete",
            f"Imported {result['database_count']} database(s) and {result['file_count']} file(s).\n\n"
            f"Previous app data backup:\n{result['backup_path']}\n\n"
            "Close and reopen the app to load the imported settings and databases.",
        )

    def _open_history_dialog(self) -> None:
        dlg = HistoryDialog(self.editor, self)
        dlg.exec()

    def _open_settings(self) -> None:
        try:
            dlg = SettingsDialog(self)
            if dlg.exec():
                self.editor.apply_editor_preferences()
                self.update_status_bar()
                self.statusBar().showMessage("Settings saved.", 3000)
        except Exception as exc:
            sys.stderr.write(traceback.format_exc() + "\n")
            QMessageBox.warning(
                self,
                "Settings Error",
                f"Could not open Settings:\n\n{type(exc).__name__}: {exc}",
            )

    def _open_roshei_teivos(self) -> None:
        dlg = SettingsDialog(self)
        dlg.open_roshei_teivos_tab()
        if dlg.exec():
            self.editor.apply_editor_preferences()
            self.update_status_bar()

    def _show_about(self) -> None:
        QMessageBox.information(
            self,
            "About Ma'areches Kovetz Ha'aros",
            "<h3>Ma'areches Kovetz Ha'aros</h3>"
            "<p>Modern editorial desk tuned for <b>64-bit Windows</b>, <b>8 GB RAM</b>, and "
            "<b>Intel Iris Xe (128 MB dedicated VRAM, 3.8 GB shared memory)</b>.</p>"
            "<ul>"
            "<li>Default AI &amp; Voice: Google Gemini free tier (0 local GPU/VRAM)</li>"
            "<li>High-accuracy Gemini AI Vision OCR with page cache/resume &amp; problematic-word learning</li>"
            "<li>AI Smart Torah Source Search (full quotes + Show More / Next Text)</li>"
            "<li>Saved Ha'aros drawer, inline voice typing &amp; Version History with notes</li>"
            "</ul>",
        )


def _install_exception_hook() -> None:
    def excepthook(exc_type, exc_value, exc_tb):
        details = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        sys.stderr.write(details + "\n")
        if QApplication.instance():
            QMessageBox.critical(None, "Unexpected Error", f"{exc_value}\n\n(See console log for details.)")

    sys.excepthook = excepthook


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Ma'areches Kovetz Ha'aros")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLESHEET)
    _install_exception_hook()

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
