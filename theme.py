"""Modern warm editorial QSS theme for Ma'areches Kovetz Ha'aros.

Palette:
- Warm ivory workspace background:  #F6F2EA
- Cream paper editor surface:       #FFFDF9
- Deep slate/navy primary accent:   #1E3A5F
- Warm antique gold secondary:      #B07D3C
- Subtle parchment borders:         #DFD6C5
- Strong Hebrew-friendly font stack: Frank Ruhl Libre, David, Arial Hebrew, Segoe UI
"""

from __future__ import annotations

PALETTE = {
    "bg": "#F6F2EA",
    "surface": "#FFFDF9",
    "card": "#FFFFFF",
    "navy": "#1E3A5F",
    "navy_hover": "#274B7A",
    "navy_pressed": "#162C47",
    "gold": "#B07D3C",
    "border": "#DFD6C5",
    "border_strong": "#C8BCA6",
    "text": "#1F2429",
    "muted": "#5F6770",
    "success": "#1E6F43",
    "success_bg": "#E7F5EC",
    "danger": "#A62626",
    "danger_bg": "#FDECEC",
    "warn": "#7A4F01",
    "warn_bg": "#FFF3CD",
    "info_bg": "#EBF2FA",
}

HEBREW_FONT_STACK = '"Frank Ruhl Libre", "David", "Arial Hebrew", "Segoe UI", sans-serif'

APP_STYLESHEET = f"""
QMainWindow, QDialog {{
    background-color: {PALETTE['bg']};
    color: {PALETTE['text']};
    font-family: "Segoe UI", "David", Arial, sans-serif;
    font-size: 13px;
}}

QMenuBar {{
    background-color: {PALETTE['surface']};
    border-bottom: 1px solid {PALETTE['border']};
    padding: 2px 6px;
}}

QMenuBar::item {{
    padding: 5px 10px;
    border-radius: 6px;
    color: {PALETTE['text']};
}}

QMenuBar::item:selected {{
    background-color: {PALETTE['info_bg']};
    color: {PALETTE['navy']};
}}

QMenu {{
    background-color: {PALETTE['card']};
    border: 1px solid {PALETTE['border_strong']};
    border-radius: 8px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 18px;
    border-radius: 5px;
}}

QMenu::item:selected {{
    background-color: {PALETTE['navy']};
    color: #FFFFFF;
}}

QToolBar {{
    background-color: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    padding: 4px 6px;
    spacing: 4px;
}}

QToolButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 8px;
    color: {PALETTE['text']};
    font-weight: 500;
}}

QToolButton:hover {{
    background-color: {PALETTE['info_bg']};
    border-color: {PALETTE['border']};
    color: {PALETTE['navy']};
}}

QToolButton:checked {{
    background-color: {PALETTE['navy']};
    color: #FFFFFF;
}}

QPushButton {{
    background-color: {PALETTE['card']};
    color: {PALETTE['text']};
    border: 1px solid {PALETTE['border_strong']};
    border-radius: 7px;
    padding: 4px 10px;
    min-height: 24px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {PALETTE['info_bg']};
    border-color: {PALETTE['navy']};
    color: {PALETTE['navy']};
}}

QPushButton:pressed {{
    background-color: #DCE7F3;
}}

QPushButton:disabled {{
    background-color: #EFECE6;
    color: #9A958C;
    border-color: {PALETTE['border']};
}}

QPushButton[primary="true"] {{
    background-color: {PALETTE['navy']};
    color: #FFFFFF;
    border: 1px solid {PALETTE['navy']};
    font-weight: 600;
}}

QPushButton[primary="true"]:hover {{
    background-color: {PALETTE['navy_hover']};
    border-color: {PALETTE['navy_hover']};
    color: #FFFFFF;
}}

QPushButton[primary="true"]:pressed {{
    background-color: {PALETTE['navy_pressed']};
}}

QPushButton[success="true"] {{
    background-color: {PALETTE['success']};
    color: #FFFFFF;
    border: 1px solid {PALETTE['success']};
    font-weight: 600;
}}

QPushButton[success="true"]:hover {{
    background-color: #258751;
}}

QPushButton[danger="true"] {{
    background-color: {PALETTE['danger']};
    color: #FFFFFF;
    border: 1px solid {PALETTE['danger']};
    font-weight: 600;
}}

QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QFontComboBox {{
    background-color: {PALETTE['card']};
    border: 1px solid {PALETTE['border_strong']};
    border-radius: 7px;
    padding: 5px 8px;
    color: {PALETTE['text']};
    selection-background-color: #CFE0F5;
    selection-color: {PALETTE['text']};
}}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border: 1.5px solid {PALETTE['navy']};
}}

QTextEdit#MainEditorCanvas {{
    background-color: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 10px;
    padding: 16px 20px;
    font-family: {HEBREW_FONT_STACK};
    color: #1A1D21;
}}

QTabWidget::pane {{
    border: 1px solid {PALETTE['border']};
    border-radius: 9px;
    background-color: {PALETTE['surface']};
    top: -1px;
}}

QTabBar::tab {{
    background-color: transparent;
    color: {PALETTE['muted']};
    border: none;
    border-bottom: 2.5px solid transparent;
    padding: 6px 9px;
    margin-right: 2px;
    font-weight: 600;
}}

QTabBar::tab:hover {{
    color: {PALETTE['navy']};
    background-color: rgba(30, 58, 95, 0.05);
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}

QTabBar::tab:selected {{
    color: {PALETTE['navy']};
    border-bottom: 2.5px solid {PALETTE['navy']};
    background-color: {PALETTE['surface']};
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}

QTableWidget {{
    background-color: {PALETTE['card']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    gridline-color: #EDE6D8;
    selection-background-color: {PALETTE['info_bg']};
    selection-color: {PALETTE['navy']};
}}

QHeaderView::section {{
    background-color: #F0EAE0;
    color: {PALETTE['text']};
    font-weight: 600;
    border: none;
    border-bottom: 1px solid {PALETTE['border_strong']};
    padding: 6px 8px;
}}

QProgressBar {{
    border: 1px solid {PALETTE['border']};
    border-radius: 7px;
    background-color: #EDE6D8;
    text-align: center;
    height: 18px;
    color: {PALETTE['text']};
    font-weight: 600;
    font-size: 11px;
}}

QProgressBar::chunk {{
    background-color: {PALETTE['navy']};
    border-radius: 6px;
}}

QScrollArea {{
    border: none;
    background-color: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background: #C9BFA9;
    border-radius: 4px;
    min-height: 24px;
}}

QScrollBar::handle:vertical:hover {{
    background: {PALETTE['gold']};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QSplitter::handle {{
    background-color: {PALETTE['border']};
    width: 3px;
    border-radius: 1px;
}}

QStatusBar {{
    background-color: {PALETTE['surface']};
    border-top: 1px solid {PALETTE['border']};
    color: {PALETTE['muted']};
    font-size: 12px;
    padding: 2px 8px;
}}

QLabel#PillInfo {{
    background-color: {PALETTE['info_bg']};
    color: {PALETTE['navy']};
    border: 1px solid #C6D8EC;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}

QLabel#PillListening {{
    background-color: {PALETTE['danger_bg']};
    color: {PALETTE['danger']};
    border: 1px solid #F2B8B8;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}

QLabel#PillSuccess {{
    background-color: {PALETTE['success_bg']};
    color: {PALETTE['success']};
    border: 1px solid #B8E0C7;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}

QFrame#Card {{
    background-color: {PALETTE['card']};
    border: 1px solid {PALETTE['border']};
    border-radius: 9px;
    padding: 4px;
}}

QFrame#Card:hover {{
    border-color: {PALETTE['border_strong']};
}}
"""
