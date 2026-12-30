"""Suggest-Only Document Reviewer with Approve / Reject / Accept All & Auto-Snapshots.

NEVER modifies the document automatically. Requests structured JSON suggestions
from the AI backend (Gemini free tier default, or offline Ollama fallback), displays
each suggestion as a review card, and automatically saves a version history snapshot
right before applying any accepted edit so older wording is never lost.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ai_client import AIClientError, generate_text
from db import list_corrections, list_glossary, list_roshei_teivos, save_document_snapshot


def _extract_json_array(raw: str) -> List[Dict[str, str]]:
    """Robustly parse a JSON array of suggestion dicts even if wrapped in code fences."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("AI response did not contain a valid JSON list of suggestions.")
        parsed = json.loads(match.group(0))

    if isinstance(parsed, dict) and "suggestions" in parsed:
        parsed = parsed["suggestions"]
    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON array of suggestion objects.")

    items: List[Dict[str, str]] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        orig = str(entry.get("original", "")).strip()
        sugg = str(entry.get("suggested", "")).strip()
        reason = str(entry.get("reason", "")).strip()
        cat = str(entry.get("category", "style")).strip()
        if orig and sugg and orig != sugg:
            items.append(
                {"original": orig, "suggested": sugg, "reason": reason, "category": cat}
            )
    return items


class ReviewWorker(QThread):
    finished_ok = Signal(list)
    failed = Signal(str)

    def __init__(self, target_text: str, parent=None):
        super().__init__(parent)
        self.target_text = target_text

    def run(self) -> None:
        known_terms = {
            str(row.get("right_form") or "").strip()
            for row in list_corrections(limit=100)
        }
        known_terms.update(
            str(row.get("term") or "").strip()
            for row in list_glossary(limit=100)
        )
        known_terms.update(
            str(row.get("abbr") or "").strip()
            for row in list_roshei_teivos()
        )
        known_terms = {term for term in known_terms if term}
        system = (
            "You are a careful Torah editor reviewing a Kovetz Ha'aros document "
            "(Hebrew, Aramaic, Yiddish, and/or English). "
            "Check spelling as well as grammar, sources, and style. Identify only clear spelling "
            "errors; be especially conservative with Hebrew, Aramaic, Yiddish, uncommon Torah terms, "
            "Roshei Teivos, and legitimate variant spellings. Do not invent a correction when unsure. "
            "The user's known spellings and abbreviations are valid and must not be flagged. "
            "Return ONLY a JSON array of concrete, conservative edit suggestions. "
            "Each object MUST have these exact keys:\n"
            '  "original": exact verbatim substring from the document,\n'
            '  "suggested": improved wording,\n'
            '  "reason": concise reason for the suggestion,\n'
            '  "category": one of "spelling", "typo", "grammar", "style", "clarity", "source", "haara".\n'
            "If the text looks great, return []."
        )
        if known_terms:
            system += "\nKnown user terms (do not mark as misspellings): " + ", ".join(sorted(known_terms)[:200])
        prompt = (
            "Review the following text, including spelling, and return a JSON array of suggestions ONLY. "
            "Every 'original' value must be copied exactly from the text:\n\n"
            f"{self.target_text[:6000]}"
        )
        try:
            raw = generate_text(prompt=prompt, system_instruction=system, json_mode=True)
            suggestions = [
                suggestion
                for suggestion in _extract_json_array(raw)
                if suggestion["original"] in self.target_text
            ]
            self.finished_ok.emit(suggestions)
        except AIClientError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"Could not parse review suggestions: {exc}")


class ReviewerPanel(QWidget):
    """Suggest-only editorial review panel with auto-snapshot before accepting edits."""

    snapshot_saved = Signal()

    def __init__(self, editor_widget, parent=None):
        super().__init__(parent)
        self.editor = editor_widget
        self._worker: Optional[ReviewWorker] = None
        self._pending: List[Dict] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        info = QLabel(
            "<b>Suggest-Only Mode:</b> AI never edits your document automatically. "
            "A safety snapshot is saved in Version History before any accepted edit."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #444; font-size: 11px;")
        layout.addWidget(info)

        top_row = QHBoxLayout()
        self.review_btn = QPushButton("Review Document / Selection")
        self.review_btn.setStyleSheet("background: #1f6feb; color: white; font-weight: bold; padding: 6px;")
        self.review_btn.clicked.connect(self._start_review)

        self.accept_all_btn = QPushButton("Accept All")
        self.accept_all_btn.setEnabled(False)
        self.accept_all_btn.clicked.connect(self._accept_all)

        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self._clear)

        top_row.addWidget(self.review_btn, 1)
        top_row.addWidget(self.accept_all_btn)
        top_row.addWidget(clear_btn)
        layout.addLayout(top_row)

        self.status_label = QLabel("Click 'Review Document / Selection' to generate suggestions.")
        self.status_label.setStyleSheet("color: #333; font-size: 11px;")
        layout.addWidget(self.status_label)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.cards_container = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(self.cards_container)
        layout.addWidget(self.scroll, 1)

    def _auto_snapshot(self, note: str) -> None:
        cur_file = getattr(self.editor, "current_file", None)
        doc_key = str(cur_file.resolve()) if cur_file else "unsaved-buffer"
        doc_title = cur_file.name if cur_file else "Untitled Kovetz"
        save_document_snapshot(
            doc_key=doc_key,
            doc_title=doc_title,
            content_html=self.editor.get_html(),
            content_text=self.editor.get_plain_text(),
            note=note,
        )
        self.snapshot_saved.emit()

    def _start_review(self) -> None:
        text = self.editor.get_selected_text().strip() or self.editor.get_plain_text().strip()
        if not text:
            QMessageBox.information(self, "Empty Document", "Write or open text before running a review.")
            return
        self._clear()
        self.review_btn.setEnabled(False)
        self.status_label.setText("Analyzing text for suggestions…")

        self._worker = ReviewWorker(text, parent=self)
        self._worker.finished_ok.connect(self._on_suggestions_ready)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_suggestions_ready(self, suggestions: List[Dict[str, str]]) -> None:
        self.review_btn.setEnabled(True)
        self._pending = []
        if not suggestions:
            self.status_label.setText("No edits suggested — text looks clean!")
            return
        self.status_label.setText(f"{len(suggestions)} suggestion(s) ready. Review each below:")
        for idx, s in enumerate(suggestions, start=1):
            card, accept_btn, reject_btn, state_lbl = self._make_card(idx, s)
            entry = {
                "data": s,
                "card": card,
                "accept_btn": accept_btn,
                "reject_btn": reject_btn,
                "state_lbl": state_lbl,
                "status": "pending",
            }
            accept_btn.clicked.connect(lambda _c=False, e=entry: self._accept_one(e))
            reject_btn.clicked.connect(lambda _c=False, e=entry: self._reject_one(e))
            self._pending.append(entry)
            self.cards_layout.addWidget(card)
        self.accept_all_btn.setEnabled(True)

    def _on_failed(self, err: str) -> None:
        self.review_btn.setEnabled(True)
        self.status_label.setText("Review failed.")
        QMessageBox.warning(self, "Review Error", err)

    def _make_card(self, idx: int, s: Dict[str, str]):
        card = QFrame()
        card.setFrameShape(QFrame.StyledPanel)
        card.setStyleSheet(
            "QFrame { background: #fff; border: 1px solid #d0d7de; border-radius: 6px; padding: 6px; }"
        )
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(6, 6, 6, 6)

        cat = QLabel(f'<b>#{idx} [{s["category"].upper()}]</b> — {s["reason"]}')
        cat.setWordWrap(True)
        c_layout.addWidget(cat)

        orig_lbl = QLabel(f'<span style="color:#cf222e;">− {s["original"]}</span>')
        orig_lbl.setWordWrap(True)
        orig_lbl.setLayoutDirection(Qt.RightToLeft)
        c_layout.addWidget(orig_lbl)

        sugg_lbl = QLabel(f'<span style="color:#1a7f37;">+ {s["suggested"]}</span>')
        sugg_lbl.setWordWrap(True)
        sugg_lbl.setLayoutDirection(Qt.RightToLeft)
        c_layout.addWidget(sugg_lbl)

        btn_row = QHBoxLayout()
        accept_btn = QPushButton("Accept")
        accept_btn.setStyleSheet("background: #2da44e; color: white; font-weight: bold;")
        reject_btn = QPushButton("Reject")
        state_lbl = QLabel("")
        state_lbl.setStyleSheet("font-weight: bold; font-size: 11px;")
        btn_row.addWidget(accept_btn)
        btn_row.addWidget(reject_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(state_lbl)
        c_layout.addLayout(btn_row)
        return card, accept_btn, reject_btn, state_lbl

    def _accept_one(self, entry: Dict) -> None:
        if entry["status"] != "pending":
            return
        s = entry["data"]
        self._auto_snapshot(f"Auto-backup before accepting [{s['category']}]: {s['original'][:40]}")
        replaced = self.editor.replace_exact_text(s["original"], s["suggested"])
        entry["accept_btn"].setEnabled(False)
        entry["reject_btn"].setEnabled(False)
        if replaced:
            entry["status"] = "accepted"
            entry["state_lbl"].setText("✓ Accepted")
            entry["state_lbl"].setStyleSheet("color: #1a7f37; font-weight: bold;")
        else:
            entry["status"] = "not_found"
            entry["state_lbl"].setText("⚠ Text not found")
            entry["state_lbl"].setStyleSheet("color: #9a6700; font-weight: bold;")
        self._update_accept_all_state()

    def _reject_one(self, entry: Dict) -> None:
        if entry["status"] != "pending":
            return
        entry["status"] = "rejected"
        entry["accept_btn"].setEnabled(False)
        entry["reject_btn"].setEnabled(False)
        entry["state_lbl"].setText("✕ Rejected")
        entry["state_lbl"].setStyleSheet("color: #57606a; font-weight: bold;")
        self._update_accept_all_state()

    def _accept_all(self) -> None:
        pending = [e for e in self._pending if e["status"] == "pending"]
        if not pending:
            return
        # Save one clean safety snapshot before batch apply.
        self._auto_snapshot(f"Auto-backup before Accept All ({len(pending)} review edits)")
        applied = 0
        for e in pending:
            s = e["data"]
            ok = self.editor.replace_exact_text(s["original"], s["suggested"])
            e["accept_btn"].setEnabled(False)
            e["reject_btn"].setEnabled(False)
            if ok:
                e["status"] = "accepted"
                e["state_lbl"].setText("✓ Accepted")
                e["state_lbl"].setStyleSheet("color: #1a7f37; font-weight: bold;")
                applied += 1
            else:
                e["status"] = "not_found"
                e["state_lbl"].setText("⚠ Text not found")
                e["state_lbl"].setStyleSheet("color: #9a6700; font-weight: bold;")
        self.accept_all_btn.setEnabled(False)
        self.status_label.setText(f"Applied {applied}/{len(pending)} suggestion(s). Safety snapshot saved.")

    def _update_accept_all_state(self) -> None:
        any_pending = any(e["status"] == "pending" for e in self._pending)
        self.accept_all_btn.setEnabled(any_pending)

    def _clear(self) -> None:
        self._pending.clear()
        self.accept_all_btn.setEnabled(False)
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self.status_label.setText("Click 'Review Document / Selection' to generate suggestions.")
