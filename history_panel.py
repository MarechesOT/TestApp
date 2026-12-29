"""Version History / Snapshots dialog with short notes and one-click safe restore.

Allows the user to:
- Save manual snapshots with short labels/notes at any time
- Automatically capture safety snapshots before applying accepted AI review edits
- Browse past versions with timestamps, document labels, and notes
- Edit or add a short note on any snapshot
- Preview old text and view a diff against the current editor text
- Restore any previous version with one click (automatically saving the current
  editor state as a new snapshot before restoring so nothing is ever lost)
"""

from __future__ import annotations

import difflib
from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from db import (
    delete_document_snapshot,
    get_document_snapshot,
    list_document_snapshots,
    save_document_snapshot,
    update_snapshot_note,
)


class HistoryDialog(QDialog):
    """Lightweight version history browser & restorer backed by SQLite."""

    def __init__(self, editor_widget, parent=None):
        super().__init__(parent)
        self.editor = editor_widget
        self.setWindowTitle("Version History & Notes — Ma'areches Kovetz Ha'aros")
        self.resize(860, 560)
        self._snapshots: List[Dict] = []
        self._selected_id: Optional[int] = None
        self._build_ui()
        self.refresh_list()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top_row = QHBoxLayout()
        self.only_current_cb = QCheckBox("Only current document")
        self.only_current_cb.setChecked(False)
        self.only_current_cb.toggled.connect(self.refresh_list)

        self.new_note_input = QLineEdit()
        self.new_note_input.setPlaceholderText("Short note for new snapshot (e.g., 'Before shortening Ha'ara 4')…")
        save_now_btn = QPushButton("Save Snapshot Now")
        save_now_btn.setStyleSheet("background: #1f6feb; color: white; font-weight: bold; padding: 5px 10px;")
        save_now_btn.clicked.connect(self._save_manual_snapshot)

        top_row.addWidget(self.only_current_cb)
        top_row.addWidget(self.new_note_input, 1)
        top_row.addWidget(save_now_btn)
        layout.addLayout(top_row)

        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter, 1)

        # Left side: snapshots list
        left = QWidget()
        l_layout = QVBoxLayout(left)
        l_layout.setContentsMargins(0, 0, 0, 0)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Timestamp", "Document", "Note"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        l_layout.addWidget(self.table, 1)

        del_btn = QPushButton("Delete Selected Snapshot")
        del_btn.clicked.connect(self._delete_selected)
        l_layout.addWidget(del_btn)

        splitter.addWidget(left)

        # Right side: note editor + preview/diff + restore
        right = QWidget()
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(0, 0, 0, 0)

        note_row = QHBoxLayout()
        note_row.addWidget(QLabel("Snapshot Note:"))
        self.edit_note_input = QLineEdit()
        self.edit_note_input.setPlaceholderText("Select a snapshot to edit its note…")
        update_note_btn = QPushButton("Update Note")
        update_note_btn.clicked.connect(self._update_selected_note)
        note_row.addWidget(self.edit_note_input, 1)
        note_row.addWidget(update_note_btn)
        r_layout.addLayout(note_row)

        tabs = QTabWidget()
        self.preview_edit = QTextEdit()
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setLayoutDirection(Qt.RightToLeft)
        tabs.addTab(self.preview_edit, "Old Text Preview")

        self.diff_edit = QTextEdit()
        self.diff_edit.setReadOnly(True)
        self.diff_edit.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        tabs.addTab(self.diff_edit, "Diff vs Current")
        r_layout.addWidget(tabs, 1)

        restore_row = QHBoxLayout()
        self.restore_btn = QPushButton("Restore This Version (Saves Current First)")
        self.restore_btn.setStyleSheet("background: #2da44e; color: white; font-weight: bold; padding: 7px;")
        self.restore_btn.setEnabled(False)
        self.restore_btn.clicked.connect(self._restore_selected)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        restore_row.addWidget(self.restore_btn, 1)
        restore_row.addWidget(close_btn)
        r_layout.addLayout(restore_row)

        splitter.addWidget(right)
        splitter.setSizes([380, 480])

    def _current_doc_key(self) -> str:
        if getattr(self.editor, "current_file", None):
            return str(self.editor.current_file.resolve())
        return "unsaved-buffer"

    def _current_doc_title(self) -> str:
        if getattr(self.editor, "current_file", None):
            return self.editor.current_file.name
        return "Untitled Kovetz"

    def refresh_list(self) -> None:
        doc_key = self._current_doc_key() if self.only_current_cb.isChecked() else None
        self._snapshots = list_document_snapshots(doc_key=doc_key, limit=200)
        self.table.setRowCount(len(self._snapshots))
        for r_idx, snap in enumerate(self._snapshots):
            ts = snap["created_at"].replace("T", " ")[:19]
            ts_item = QTableWidgetItem(ts)
            ts_item.setData(Qt.UserRole, int(snap["id"]))
            ts_item.setFlags(ts_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(r_idx, 0, ts_item)

            title_item = QTableWidgetItem(snap["doc_title"])
            title_item.setFlags(title_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(r_idx, 1, title_item)

            note_item = QTableWidgetItem(snap["note"] or "")
            note_item.setFlags(note_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(r_idx, 2, note_item)

        self._selected_id = None
        self.restore_btn.setEnabled(False)
        self.preview_edit.clear()
        self.diff_edit.clear()
        self.edit_note_input.clear()

    def _on_selection_changed(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            self._selected_id = None
            self.restore_btn.setEnabled(False)
            return
        item = self.table.item(row, 0)
        if not item:
            return
        snap_id = int(item.data(Qt.UserRole))
        snap = get_document_snapshot(snap_id)
        if not snap:
            return

        self._selected_id = snap_id
        self.restore_btn.setEnabled(True)
        self.edit_note_input.setText(snap["note"] or "")
        self.preview_edit.setPlainText(snap["content_text"])

        old_lines = snap["content_text"].splitlines()
        cur_lines = self.editor.get_plain_text().splitlines()
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                cur_lines,
                fromfile=f"snapshot ({snap['created_at'][:19]})",
                tofile="current editor",
                lineterm="",
                n=2,
            )
        )
        if not diff_lines:
            self.diff_edit.setPlainText("No text difference — identical to current editor.")
        else:
            self.diff_edit.setPlainText("\n".join(diff_lines))

    def _save_manual_snapshot(self) -> None:
        note = self.new_note_input.text().strip() or "Manual snapshot"
        save_document_snapshot(
            doc_key=self._current_doc_key(),
            doc_title=self._current_doc_title(),
            content_html=self.editor.get_html(),
            content_text=self.editor.get_plain_text(),
            note=note,
        )
        self.new_note_input.clear()
        self.refresh_list()

    def _update_selected_note(self) -> None:
        if self._selected_id is None:
            return
        new_note = self.edit_note_input.text().strip()
        update_snapshot_note(self._selected_id, new_note)
        self.refresh_list()

    def _restore_selected(self) -> None:
        if self._selected_id is None:
            return
        snap = get_document_snapshot(self._selected_id)
        if not snap:
            return

        # Safety net: always snapshot the current editor text before restoring.
        save_document_snapshot(
            doc_key=self._current_doc_key(),
            doc_title=self._current_doc_title(),
            content_html=self.editor.get_html(),
            content_text=self.editor.get_plain_text(),
            note=f"Auto-backup before restoring snapshot from {snap['created_at'][:19]}",
        )
        if snap.get("content_html"):
            self.editor.text_edit.setHtml(snap["content_html"])
        else:
            self.editor.text_edit.setPlainText(snap["content_text"])

        QMessageBox.information(
            self,
            "Version Restored",
            f"Restored snapshot from {snap['created_at'].replace('T', ' ')[:19]}.\n"
            "Your previous current text was safely saved as a new snapshot.",
        )
        self.refresh_list()

    def _delete_selected(self) -> None:
        if self._selected_id is None:
            return
        delete_document_snapshot(self._selected_id)
        self.refresh_list()
