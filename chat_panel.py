"""Modern Style-Matching AI Chat Panel for Ma'areches Kovetz Ha'aros (v19).

- Fixes the v18 auto-retry infinite recursion bug and surfaces all provider errors
  (missing API key, 401 invalid key, 429 rate limit, 503 overload, network error)
  as friendly assistant error bubbles with Retry / Open Settings guidance.
- Modern warm-parchment message-bubble UI (#F6F2EA, #FFFDF9, #1E3A5F) with smart
  RTL/Hebrew + LTR auto-alignment, per-message Copy & Insert to Editor buttons,
  animated Thinking… bubble, Enter-to-send / Shift+Enter-for-newline input box,
  live provider badge pill, and quick starter prompt chips.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ai_client import AIClientError, generate_text
from db import load_config

_HEBREW_RE = re.compile(r"[\u0590-\u05FF]")


def _is_rtl_text(text: str) -> bool:
    """Return True when text contains a meaningful share of Hebrew characters."""
    if not text:
        return False
    he = len(_HEBREW_RE.findall(text))
    lat = len(re.findall(r"[A-Za-z]", text))
    return he >= max(1, lat // 2)


def classify_chat_error(err_text: str) -> Dict[str, str]:
    """Turn raw provider error strings into friendly title, body, and hint."""
    low = (err_text or "").lower()
    if "no " in low and "api key" in low or "missing" in low and "key" in low:
        return {
            "title": "API Key Needed",
            "hint": "Open Settings → AI & API Keys to add your free Groq or Google Gemini key.",
            "show_settings": "1",
        }
    if "401" in low or "invalid api key" in low or "unauthorized" in low or "api_key_invalid" in low:
        return {
            "title": "Invalid API Key (401)",
            "hint": "Double-check your API key in Settings → AI & API Keys.",
            "show_settings": "1",
        }
    if "429" in low or "rate limit" in low or "quota" in low or "resource exhausted" in low:
        return {
            "title": "Rate Limit Reached (429)",
            "hint": "Wait a few seconds and click Retry — or configure a second free provider in Settings.",
            "show_settings": "0",
        }
    if "503" in low or "overloaded" in low or "unavailable" in low or "timeout" in low:
        return {
            "title": "Provider Temporarily Busy (503)",
            "hint": "Transient overload — the chat will retry automatically or you can click Retry now.",
            "show_settings": "0",
        }
    if "connection" in low or "network" in low or "urlopen" in low or "name or service" in low:
        return {
            "title": "Network Error",
            "hint": "Check your internet connection (or enable offline Ollama in Settings) and click Retry.",
            "show_settings": "0",
        }
    return {
        "title": "Couldn't Reach AI",
        "hint": "Your prompt is kept intact. Click Retry or check Settings → AI & API Keys.",
        "show_settings": "1",
    }


def get_active_provider_badge(cfg: Optional[Dict] = None) -> str:
    """Short pill label showing the active text provider & model."""
    config = cfg if cfg is not None else load_config()
    prov = str(config.get("text_provider") or config.get("ai_backend") or "gemini").strip().lower()
    if prov == "groq":
        model = str(config.get("groq_chat_model") or "llama-3.3-70b-versatile").strip()
        short = model.split("/")[-1][:22]
        return f"Groq · {short}"
    if prov == "ollama":
        model = str(config.get("ollama_model") or "qwen2.5:1.5b").strip()
        return f"Ollama · {model[:20]}"
    model = str(config.get("gemini_model") or "gemini-3.5-flash-lite").strip()
    return f"Gemini · {model[:22]}"


class ChatWorker(QThread):
    replied = Signal(str)
    failed = Signal(str)

    def __init__(self, system_instruction: str, messages: List[Dict[str, str]], parent=None):
        super().__init__(parent)
        self.system_instruction = system_instruction
        self.messages = messages

    def run(self) -> None:
        try:
            reply = generate_text(
                prompt="",
                system_instruction=self.system_instruction,
                messages=self.messages,
            )
            if not str(reply or "").strip():
                raise AIClientError("The AI provider returned an empty response.")
            self.replied.emit(str(reply))
        except AIClientError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"Chat error: {exc}")


class _ChatInputBox(QTextEdit):
    """Multi-line rounded input box: Enter sends, Shift+Enter inserts newline."""

    send_requested = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
            event.accept()
            self.send_requested.emit()
            return
        super().keyPressEvent(event)


class ChatPanel(QWidget):
    """Modern warm-parchment AI chat widget with per-message Copy & Insert to Editor."""

    insert_text_requested = Signal(str)
    open_settings_requested = Signal()

    STARTER_PROMPTS = (
        ("Tighten this paragraph", "Tighten this paragraph so it is concise and clear in a Kovetz Ha'aros style."),
        ("Suggest sources", "Suggest relevant Torah sources / marei mekomos for this topic without inventing quotes."),
        ("Check flow & clarity", "Review the flow and logical clarity of my active ha'ara and suggest specific edits."),
        ("Translate / polish", "Polish and improve the phrasing of the selected text while keeping its exact meaning."),
    )

    def __init__(self, editor_widget, parent=None):
        super().__init__(parent)
        self.editor = editor_widget
        self._history: List[Dict[str, str]] = []
        self._last_reply: str = ""
        self._last_failed_prompt: str = ""
        self._auto_retry_delays = (15, 30)
        self._auto_retry_attempt = 0
        self._auto_retry_countdown = 0
        self._thinking_dots = 0
        self._thinking_widget: Optional[QWidget] = None
        self._thinking_label: Optional[QLabel] = None
        self._worker: Optional[ChatWorker] = None

        self._auto_retry_timer = QTimer(self)
        self._auto_retry_timer.setInterval(1000)
        self._auto_retry_timer.timeout.connect(self._tick_auto_retry)

        self._thinking_timer = QTimer(self)
        self._thinking_timer.setInterval(420)
        self._thinking_timer.timeout.connect(self._tick_thinking)

        self._build_ui()
        self._show_empty_state()

    def _build_ui(self) -> None:
        self.setStyleSheet("""
            ChatPanel, QWidget#ChatRoot {
                background: #F6F2EA;
            }
            QScrollArea#ChatScroll {
                background: #F6F2EA;
                border: 1px solid #E2D9CB;
                border-radius: 10px;
            }
            QWidget#ChatList {
                background: #F6F2EA;
            }
            QLabel#ProviderPill {
                background: #E6EEF8;
                color: #1E3A5F;
                border: 1px solid #C8D8EC;
                border-radius: 10px;
                padding: 2px 9px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#StarterChip {
                background: #FFFDF9;
                color: #1E3A5F;
                border: 1px solid #D5CCBC;
                border-radius: 12px;
                padding: 4px 10px;
                font-size: 11px;
            }
            QPushButton#StarterChip:hover {
                background: #E6EEF8;
                border-color: #1E3A5F;
            }
            QPushButton#BubbleAction {
                background: transparent;
                color: #1E3A5F;
                border: 1px solid #D5CCBC;
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 10px;
            }
            QPushButton#BubbleAction:hover {
                background: #E6EEF8;
                border-color: #1E3A5F;
            }
            QTextEdit#ChatInput {
                background: #FFFDF9;
                color: #1F242B;
                border: 1px solid #D5CCBC;
                border-radius: 12px;
                padding: 7px 10px;
                font-family: "Segoe UI", "Frank Ruhl Libre", "David", sans-serif;
                font-size: 13px;
            }
            QTextEdit#ChatInput:focus {
                border: 1.5px solid #1E3A5F;
            }
            QPushButton#SendBtn {
                background: #1E3A5F;
                color: #FFFFFF;
                border: none;
                border-radius: 10px;
                padding: 7px 16px;
                font-weight: 600;
                font-size: 12px;
            }
            QPushButton#SendBtn:hover {
                background: #274B7A;
            }
            QPushButton#SendBtn:pressed {
                background: #152B47;
            }
            QPushButton#SendBtn:disabled {
                background: #B8C2CE;
                color: #F4F6F9;
            }
            QPushButton#GhostBtn {
                background: transparent;
                color: #5E6570;
                border: 1px solid transparent;
                border-radius: 8px;
                padding: 3px 8px;
                font-size: 11px;
            }
            QPushButton#GhostBtn:hover {
                background: #EAE3D6;
                color: #1E3A5F;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Header row: provider pill + Clear Chat
        hdr = QHBoxLayout()
        title = QLabel("<b>AI Editorial Assistant</b>")
        title.setStyleSheet("color: #1E3A5F; font-size: 13px;")
        hdr.addWidget(title)

        self.provider_pill = QLabel(get_active_provider_badge())
        self.provider_pill.setObjectName("ProviderPill")
        hdr.addWidget(self.provider_pill)
        hdr.addStretch(1)

        clear_btn = QPushButton("Clear Chat")
        clear_btn.setObjectName("GhostBtn")
        clear_btn.clicked.connect(self._clear_chat)
        hdr.addWidget(clear_btn)
        layout.addLayout(hdr)

        self.include_style_cb = QCheckBox("Match my active document style")
        self.include_style_cb.setChecked(True)
        self.include_style_cb.setStyleSheet("color: #4A515B; font-size: 11px;")
        layout.addWidget(self.include_style_cb)

        # Scrollable bubble area
        self.scroll = QScrollArea()
        self.scroll.setObjectName("ChatScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.msg_container = QWidget()
        self.msg_container.setObjectName("ChatList")
        self.msg_layout = QVBoxLayout(self.msg_container)
        self.msg_layout.setContentsMargins(10, 10, 10, 10)
        self.msg_layout.setSpacing(10)
        self.msg_layout.addStretch(1)
        self.scroll.setWidget(self.msg_container)
        layout.addWidget(self.scroll, 1)

        # Quick starter chips row
        chips_top = QHBoxLayout()
        chips_top.setSpacing(6)
        for label, prompt in self.STARTER_PROMPTS[:2]:
            btn = QPushButton(label)
            btn.setObjectName("StarterChip")
            btn.clicked.connect(lambda _c=False, p=prompt: self._set_quick_prompt(p))
            chips_top.addWidget(btn)
        layout.addLayout(chips_top)

        chips_bot = QHBoxLayout()
        chips_bot.setSpacing(6)
        for label, prompt in self.STARTER_PROMPTS[2:]:
            btn = QPushButton(label)
            btn.setObjectName("StarterChip")
            btn.clicked.connect(lambda _c=False, p=prompt: self._set_quick_prompt(p))
            chips_bot.addWidget(btn)
        layout.addLayout(chips_bot)

        # Modern rounded composer box
        composer = QHBoxLayout()
        composer.setSpacing(6)
        self.input_box = _ChatInputBox()
        self.input_box.setObjectName("ChatInput")
        self.input_box.setFixedHeight(68)
        self.input_box.setPlaceholderText("Ask about your ha'ara, refine wording, or check a source… (Enter to send, Shift+Enter for new line)")
        self.input_box.send_requested.connect(self._send_message)
        composer.addWidget(self.input_box, 1)

        send_col = QVBoxLayout()
        send_col.setSpacing(4)
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("SendBtn")
        self.send_btn.setCursor(Qt.PointingHandCursor)
        self.send_btn.clicked.connect(self._send_message)
        send_col.addWidget(self.send_btn)

        self.retry_btn = QPushButton("↻ Retry")
        self.retry_btn.setObjectName("BubbleAction")
        self.retry_btn.setVisible(False)
        self.retry_btn.clicked.connect(self._retry_last_prompt)
        send_col.addWidget(self.retry_btn)
        send_col.addStretch(1)
        composer.addLayout(send_col)
        layout.addLayout(composer)

        self.status_label = QLabel("Ready — Enter to send, Shift+Enter for new line.")
        self.status_label.setStyleSheet("color: #6A7078; font-size: 11px;")
        layout.addWidget(self.status_label)

    def _clear_messages_widgets(self) -> None:
        self._thinking_widget = None
        self._thinking_label = None
        while self.msg_layout.count() > 1:
            item = self.msg_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _show_empty_state(self) -> None:
        self._clear_messages_widgets()
        self._empty_card = QFrame()
        self._empty_card.setStyleSheet(
            "background: #FFFDF9; border: 1px dashed #D5CCBC; border-radius: 12px; padding: 14px;"
        )
        el = QVBoxLayout(self._empty_card)
        el.setSpacing(4)
        h = QLabel("<b>Start a conversation</b>")
        h.setAlignment(Qt.AlignCenter)
        h.setStyleSheet("color: #1E3A5F; font-size: 13px;")
        b = QLabel("Ask a question, paste a paragraph to tighten, or pick a starter chip below.")
        b.setAlignment(Qt.AlignCenter)
        b.setWordWrap(True)
        b.setStyleSheet("color: #6B7280; font-size: 11px;")
        el.addWidget(h)
        el.addWidget(b)
        self.msg_layout.insertWidget(0, self._empty_card)

    def _hide_empty_state(self) -> None:
        if getattr(self, "_empty_card", None) is not None:
            self._empty_card.deleteLater()
            self._empty_card = None

    def _scroll_to_bottom(self) -> None:
        QTimer.singleShot(
            20,
            lambda: self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum()),
        )

    def _add_bubble(self, role: str, text: str) -> None:
        self._hide_empty_state()
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(11, 8, 11, 8)
        cl.setSpacing(5)

        is_rtl = _is_rtl_text(text)
        body = QLabel(text)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        body.setAlignment(Qt.AlignRight if is_rtl else Qt.AlignLeft)
        body.setStyleSheet(
            "font-family: 'Segoe UI', 'Frank Ruhl Libre', 'David', sans-serif; "
            "font-size: 13px; color: #1F242B; background: transparent; border: none;"
        )

        if role == "user":
            card.setStyleSheet(
                "QFrame { background: #E6EEF8; border: 1px solid #C3D4EB; border-radius: 12px; }"
            )
            hdr = QLabel("You")
            hdr.setStyleSheet("font-size: 10px; font-weight: 700; color: #1E3A5F; border: none; background: transparent;")
            cl.addWidget(hdr)
            cl.addWidget(body)
            rl.addStretch(1)
            rl.addWidget(card, 4)
        else:
            card.setStyleSheet(
                "QFrame { background: #FFFDF9; border: 1px solid #E2D9CB; border-radius: 12px; }"
            )
            hdr = QLabel("Editorial Assistant")
            hdr.setStyleSheet("font-size: 10px; font-weight: 700; color: #5C5549; border: none; background: transparent;")
            cl.addWidget(hdr)
            cl.addWidget(body)

            acts = QHBoxLayout()
            acts.setSpacing(6)
            copy_btn = QPushButton("Copy")
            copy_btn.setObjectName("BubbleAction")

            def _do_copy(_c=False, t=text, b=copy_btn):
                QApplication.clipboard().setText(t)
                b.setText("Copied!")
                QTimer.singleShot(1400, lambda: b.setText("Copy"))

            copy_btn.clicked.connect(_do_copy)

            ins_btn = QPushButton("Insert to Editor")
            ins_btn.setObjectName("BubbleAction")

            def _do_insert(_c=False, t=text, b=ins_btn):
                self.insert_text_requested.emit(t + "\n")
                b.setText("Inserted ✓")
                QTimer.singleShot(1400, lambda: b.setText("Insert to Editor"))

            ins_btn.clicked.connect(_do_insert)
            acts.addWidget(copy_btn)
            acts.addWidget(ins_btn)
            acts.addStretch(1)
            cl.addLayout(acts)

            rl.addWidget(card, 4)
            rl.addStretch(1)

        self.msg_layout.insertWidget(self.msg_layout.count() - 1, row)
        self._scroll_to_bottom()

    def _add_error_bubble(self, raw_err: str) -> None:
        self._hide_empty_state()
        info = classify_chat_error(raw_err)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setStyleSheet(
            "QFrame { background: #FDF0EE; border: 1px solid #E8B4AC; border-radius: 12px; }"
        )
        cl = QVBoxLayout(card)
        cl.setContentsMargins(11, 8, 11, 8)
        cl.setSpacing(4)

        title = QLabel(f"<b>{info['title']}</b>")
        title.setStyleSheet("color: #8A261E; font-size: 12px; border: none; background: transparent;")
        cl.addWidget(title)

        hint = QLabel(info["hint"])
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #5C2420; font-size: 11px; border: none; background: transparent;")
        cl.addWidget(hint)

        detail = QLabel(raw_err[:280])
        detail.setWordWrap(True)
        detail.setStyleSheet("color: #7D4440; font-size: 10px; border: none; background: transparent;")
        cl.addWidget(detail)

        acts = QHBoxLayout()
        acts.setSpacing(6)
        r_btn = QPushButton("↻ Retry")
        r_btn.setObjectName("BubbleAction")
        r_btn.clicked.connect(self._retry_last_prompt)
        acts.addWidget(r_btn)
        if info["show_settings"] == "1":
            s_btn = QPushButton("Open Settings")
            s_btn.setObjectName("BubbleAction")
            s_btn.clicked.connect(self.open_settings_requested.emit)
            acts.addWidget(s_btn)
        acts.addStretch(1)
        cl.addLayout(acts)

        rl.addWidget(card, 4)
        rl.addStretch(1)
        self.msg_layout.insertWidget(self.msg_layout.count() - 1, row)
        self._scroll_to_bottom()

    def _show_thinking(self) -> None:
        self._hide_thinking()
        self._hide_empty_state()
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        card = QFrame()
        card.setStyleSheet(
            "QFrame { background: #FFFDF9; border: 1px solid #E2D9CB; border-radius: 12px; }"
        )
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 8, 12, 8)
        self._thinking_dots = 0
        self._thinking_label = QLabel("Thinking…")
        self._thinking_label.setStyleSheet("color: #1E3A5F; font-size: 12px; font-style: italic; border: none; background: transparent;")
        cl.addWidget(self._thinking_label)
        rl.addWidget(card)
        rl.addStretch(1)
        self._thinking_widget = row
        self.msg_layout.insertWidget(self.msg_layout.count() - 1, row)
        self._thinking_timer.start()
        self._scroll_to_bottom()

    def _tick_thinking(self) -> None:
        if self._thinking_label is None:
            self._thinking_timer.stop()
            return
        self._thinking_dots = (self._thinking_dots + 1) % 4
        dots = "." * self._thinking_dots
        self._thinking_label.setText(f"Thinking{dots}")

    def _hide_thinking(self) -> None:
        self._thinking_timer.stop()
        if self._thinking_widget is not None:
            self._thinking_widget.deleteLater()
            self._thinking_widget = None
            self._thinking_label = None

    def _set_quick_prompt(self, prompt: str) -> None:
        self.input_box.setPlainText(prompt)
        self.input_box.setFocus()

    def _build_system_instruction(self) -> str:
        cfg = load_config()
        style_notes = str(cfg.get("style_instructions", "") or "").strip()
        parts = [
            "You are a Torah editorial assistant for a 'Ma'areches Kovetz Ha'aros' desk "
            "(Yeshiva / Chabad Chassidus). Match the author's tone, vocabulary, and language "
            "(Hebrew, Aramaic, Yiddish, or English).",
        ]
        if style_notes:
            parts.append(f"Author style guidelines:\n{style_notes}")
        if self.include_style_cb.isChecked():
            sample = self.editor.get_plain_text().strip()
            if sample:
                parts.append(
                    "Active document excerpt (study and match this exact writing style):\n"
                    f"---\n{sample[:2500]}\n---"
                )
        return "\n\n".join(parts)

    def _cancel_auto_retry(self) -> None:
        self._auto_retry_timer.stop()
        self._auto_retry_countdown = 0

    def _schedule_auto_retry(self) -> None:
        if not self._last_failed_prompt or self._auto_retry_attempt >= len(self._auto_retry_delays):
            return
        delay = self._auto_retry_delays[self._auto_retry_attempt]
        self._auto_retry_attempt += 1
        self._auto_retry_countdown = delay
        self.status_label.setText(f"Retrying automatically in {delay}s… (or click Retry now)")
        self._auto_retry_timer.start()

    def _tick_auto_retry(self) -> None:
        if not self._last_failed_prompt:
            self._cancel_auto_retry()
            return
        self._auto_retry_countdown -= 1
        if self._auto_retry_countdown <= 0:
            self._auto_retry_timer.stop()
            self._send_message(override_prompt=self._last_failed_prompt, is_auto_retry=True)
        else:
            self.status_label.setText(f"Retrying automatically in {self._auto_retry_countdown}s… (or click Retry now)")

    def _send_message(self, override_prompt: Optional[str] = None, is_auto_retry: bool = False) -> None:
        if not self.send_btn.isEnabled():
            return
        prompt = (override_prompt if override_prompt is not None else self.input_box.toPlainText()).strip()
        if not prompt:
            return
        self._cancel_auto_retry()
        if not is_auto_retry:
            self._auto_retry_attempt = 0
        self.input_box.clear()
        self.retry_btn.setVisible(False)
        self._last_failed_prompt = ""
        if override_prompt is None:
            self._add_bubble("user", prompt)
        self._history.append({"role": "user", "content": prompt})

        self.provider_pill.setText(get_active_provider_badge())
        self.send_btn.setEnabled(False)
        self._show_thinking()
        self.status_label.setText(f"Sending via {self.provider_pill.text()} (with auto-fallback)…")

        self._worker = ChatWorker(
            system_instruction=self._build_system_instruction(),
            messages=list(self._history),
            parent=self,
        )
        self._worker.replied.connect(self._on_replied)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _retry_last_prompt(self) -> None:
        if self._last_failed_prompt and self.send_btn.isEnabled():
            self._send_message(override_prompt=self._last_failed_prompt)

    def _on_replied(self, reply: str) -> None:
        self._hide_thinking()
        self.send_btn.setEnabled(True)
        self.retry_btn.setVisible(False)
        self._cancel_auto_retry()
        self._auto_retry_attempt = 0
        self._last_failed_prompt = ""
        self._last_reply = reply
        self._history.append({"role": "assistant", "content": reply})
        self._add_bubble("assistant", reply)
        self.status_label.setText("Reply received — Copy or Insert to Editor anytime.")

    def _on_failed(self, err: str) -> None:
        self._hide_thinking()
        self.send_btn.setEnabled(True)
        if self._history and self._history[-1].get("role") == "user":
            failed_msg = self._history.pop()
            self._last_failed_prompt = str(failed_msg.get("content", ""))
            if not self.input_box.toPlainText().strip():
                self.input_box.setPlainText(self._last_failed_prompt)
            self.retry_btn.setVisible(True)
        self._add_error_bubble(err)
        info = classify_chat_error(err)
        if info["show_settings"] == "0":
            self._schedule_auto_retry()
        else:
            self.status_label.setText("Action needed — check Settings → AI & API Keys.")

    def _clear_chat(self) -> None:
        self._history.clear()
        self._last_reply = ""
        self._cancel_auto_retry()
        self._auto_retry_attempt = 0
        self._last_failed_prompt = ""
        self.retry_btn.setVisible(False)
        self._show_empty_state()
        self.status_label.setText("Chat cleared.")
