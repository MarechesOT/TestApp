"""High-accuracy PDF-to-EPUB 3 Bank with Gemini AI Vision OCR, Learning Loop,
Problematic Word Review Dialog, Multi-Folder Sync, and SQLite FTS5.

Modes:
1. AI Vision OCR (Gemini free tier — DEFAULT, best Hebrew/Aramaic/Yiddish accuracy):
   - Renders each PDF page to high-DPI PNG (default 250 DPI, configurable 200-300 DPI)
   - Sends to Gemini Vision with Hebrew/Chassidus proofreading prompt
   - Preserves bold (<strong>) and separates ha'aros (<aside epub:type="footnote">)
   - Caches every completed page in SQLite (data/source_bank.db -> ocr_page_cache)
     so Cancel + Resume never loses progress or wastes API calls
   - Flags genuinely uncertain words for the ProblematicWordsDialog
   - Injects user-learned OCR corrections into future page prompts automatically
2. Fast Digital Text / Optional Tesseract 'heb' (Lightweight fallback):
   - Direct PyMuPDF text extraction with bold flags + footnote size/position heuristics
   - Optional Tesseract Hebrew OCR hook for scanned PDFs when Tesseract is installed
"""

from __future__ import annotations

import html as html_lib
import io
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
TEXT_SOURCE_CHUNK_CHARS = 2400

from ai_client import AIClientError, ocr_page_with_gemini_vision
from db import (
    EPUBS_DIR,
    add_watched_folder,
    apply_deterministic_corrections,
    build_ocr_prompt_hints,
    clear_failed_ocr_page,
    list_failed_ocr_pages,
    record_failed_ocr_page,
    compute_fast_file_hash,
    delete_book,
    get_book_by_source_pdf,
    get_cached_ocr_page,
    list_books,
    list_watched_folders,
    load_config,
    mark_watched_folder_scanned,
    register_book_with_chunks,
    remove_watched_folder,
    replace_word_in_book_chunks,
    register_book_with_chunks,
    save_cached_ocr_page,
    search_source_bank,
    set_watched_folder_recursive,
    upsert_correction,
)

FOOTNOTE_START_RE = re.compile(
    r"^\s*(?:\([א-ת0-9]{1,3}\)|[א-ת]{1,2}\)|\[[א-ת0-9]{1,3}\]|[0-9]{1,3}[.)]|\*+)"
)
BOLD_NAME_HINTS = ("bold", "heavy", "demi", "semi", "black", "bd", "b-", "-b")
MIXED_SCRIPT_RE = re.compile(r"(?=[\u0590-\u05FF]*[A-Za-z])(?=[A-Za-z]*[\u0590-\u05FF])[\u0590-\u05FFA-Za-z]{3,}")
BROKEN_REPEAT_RE = re.compile(r"([א-ת])\1{3,}|[^\w\u0590-\u05FF\s\"'.,;:!?()\[\]\-]{2,}")

EPUB_RTL_CSS = """
body {
    direction: rtl;
    text-align: right;
    font-family: "Frank Ruhl Libre", "David", "Arial Hebrew", "Ezra SIL", "SBL Hebrew", serif;
    line-height: 1.7;
    margin: 1.1em 1.3em;
    color: #1F2429;
    background-color: #FFFDF9;
}
h1, h2, h3 {
    font-weight: bold;
    color: #1E3A5F;
    margin-top: 1.2em;
    margin-bottom: 0.4em;
}
p { margin: 0.45em 0; }
strong, b { font-weight: bold; }
.footnotes {
    margin-top: 1.4em;
    padding-top: 0.6em;
    border-top: 1px solid #C8BCA6;
    font-size: 0.86em;
    line-height: 1.55;
    color: #3A3F45;
}
aside.footnote { margin: 0.25em 0; }
sup.fn-ref a { text-decoration: none; color: #1E3A5F; font-weight: bold; }
"""


def _is_bold_span(span: dict) -> bool:
    flags = int(span.get("flags", 0))
    if flags & 16:
        return True
    font_name = str(span.get("font", "")).lower()
    return any(hint in font_name for hint in BOLD_NAME_HINTS)


def _check_tesseract(custom_path: str = "") -> Tuple[bool, str]:
    exe = custom_path.strip() if custom_path else ""
    if not exe:
        exe = shutil.which("tesseract") or ""
    if not exe:
        for cand in (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ):
            if Path(cand).exists():
                exe = cand
                break
    if not exe or not Path(exe).exists():
        return (
            False,
            "Tesseract OCR is not installed. Use AI Vision OCR (Gemini) instead, "
            "or install Tesseract with 'heb' data and set its path in Settings.",
        )
    return True, exe


def _ocr_page_with_tesseract(page, tesseract_exe: str) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Scanned PDF Tesseract fallback requires 'pytesseract' and 'Pillow'.\n"
            "Run: pip install pytesseract pillow"
        ) from exc
    pytesseract.pytesseract.tesseract_cmd = tesseract_exe
    pix = page.get_pixmap(dpi=220)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    try:
        return pytesseract.image_to_string(img, lang="heb+eng")
    except Exception:
        return pytesseract.image_to_string(img, lang="heb")


def _extract_median_font_size(doc) -> float:
    sizes: List[float] = []
    for p_idx in range(min(len(doc), 25)):
        data = doc[p_idx].get_text("dict")
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    size = float(span.get("size", 0))
                    if text and size > 4:
                        sizes.append(round(size, 1))
    return float(statistics.median(sizes)) if sizes else 11.0


def _detect_suspicious_words(text: str, page_num: int, max_items: int = 8) -> List[Dict]:
    """Heuristic detector for suspicious OCR artifacts (mixed scripts, broken chars)."""
    flagged: List[Dict] = []
    seen = set()
    for line in text.splitlines():
        clean_line = line.strip()
        if not clean_line:
            continue
        for regex in (MIXED_SCRIPT_RE, BROKEN_REPEAT_RE):
            for match in regex.finditer(clean_line):
                word = match.group(0).strip()
                if word and word not in seen:
                    seen.add(word)
                    flagged.append({
                        "word": word,
                        "context": clean_line[:160],
                        "suggestions": [],
                        "page_num": page_num,
                    })
                    if len(flagged) >= max_items:
                        return flagged
    return flagged


def convert_pdf_to_epub_and_index(
    pdf_path: Path,
    ocr_mode: str = "gemini_vision",
    dpi: int = 250,
    use_cache: bool = True,
    progress_callback=None,
    cancel_check=None,
) -> Tuple[Path, int, str, List[Dict], int]:
    """Convert PDF to RTL Hebrew EPUB 3 and index chunks in FTS5.

    Returns: (epub_path, page_count, mode_label, uncertain_words_list, book_id)
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError("Missing 'pymupdf'. Run: pip install pymupdf") from exc
    try:
        from ebooklib import epub
    except ImportError as exc:
        raise RuntimeError("Missing 'ebooklib'. Run: pip install ebooklib") from exc

    cfg = load_config()
    pdf_path = pdf_path.resolve()
    stat = pdf_path.stat()
    file_mtime = float(stat.st_mtime)
    file_hash = compute_fast_file_hash(pdf_path)

    doc = fitz.open(str(pdf_path))
    page_count = len(doc)
    title = (doc.metadata.get("title") or "").strip() or pdf_path.stem
    author = (doc.metadata.get("author") or "").strip() or "Unknown Author"

    median_size = _extract_median_font_size(doc)
    footnote_size_threshold = median_size * 0.86
    learned_hints = build_ocr_prompt_hints(max_rules=50, max_terms=40)

    tesseract_exe = ""
    if ocr_mode == "digital_tesseract":
        sample_len = sum(len(doc[i].get_text("text").strip()) for i in range(min(page_count, 5)))
        if sample_len < 60:
            ok, info = _check_tesseract(cfg.get("tesseract_path", ""))
            if not ok:
                doc.close()
                raise RuntimeError(f"Scanned PDF detected ({pdf_path.name}). {info}")
            tesseract_exe = info

    book = epub.EpubBook()
    book.set_identifier(f"kovetz-{file_hash[:16]}")
    book.set_title(title)
    book.set_language("he")
    book.set_direction("rtl")
    book.add_author(author)

    css_item = epub.EpubItem(
        uid="style_rtl",
        file_name="style/rtl.css",
        media_type="text/css",
        content=EPUB_RTL_CSS.encode("utf-8"),
    )
    book.add_item(css_item)

    chapters = []
    toc_entries = []
    chunks_for_fts: List[Tuple[int, str, str, int]] = []
    all_uncertain: List[Dict] = []

    for page_idx in range(page_count):
        if cancel_check and cancel_check():
            doc.close()
            raise InterruptedError(
                f"Cancelled at page {page_idx}/{page_count}. Completed pages are cached — "
                "click Convert/Sync again to resume right where you left off."
            )

        page_num = page_idx + 1
        page = doc[page_idx]
        body_html = ""
        footnotes_html = ""
        plain_body = ""
        plain_footnotes = ""
        page_uncertain: List[Dict] = []

        if ocr_mode == "gemini_vision":
            cached = get_cached_ocr_page(file_hash, page_num, "gemini_vision") if use_cache else None
            if cached:
                if progress_callback:
                    progress_callback(page_num, page_count, f"{pdf_path.name} (p.{page_num} cached)")
                body_html = cached["body_html"]
                footnotes_html = cached["footnotes_html"]
                plain_body = cached["plain_body"]
                plain_footnotes = cached["plain_footnotes"]
                page_uncertain = cached.get("uncertain_words", [])
                clear_failed_ocr_page(file_hash, page_num, "gemini_vision")
            else:
                if progress_callback:
                    progress_callback(page_num, page_count, f"{pdf_path.name} — AI Vision p.{page_num}/{page_count}")
                pix = page.get_pixmap(dpi=dpi)
                png_bytes = pix.tobytes("png")
                try:
                    res = ocr_page_with_gemini_vision(
                        png_bytes=png_bytes,
                        page_num=page_num,
                        learned_hints=learned_hints,
                        cfg=cfg,
                    )
                    body_html = res["body_html"]
                    footnotes_html = res["footnotes_html"]
                    plain_body = res["plain_body"]
                    plain_footnotes = res["plain_footnotes"]
                    page_uncertain = res["uncertain_words"]
                    save_cached_ocr_page(
                        file_hash, page_num, "gemini_vision",
                        body_html, footnotes_html, plain_body, plain_footnotes, page_uncertain,
                    )
                    clear_failed_ocr_page(file_hash, page_num, "gemini_vision")
                except Exception as ocr_exc:
                    record_failed_ocr_page(file_hash, str(pdf_path), page_num, "gemini_vision", str(ocr_exc))
                    if progress_callback:
                        progress_callback(page_num, page_count, f"{pdf_path.name} — p.{page_num} failed (saved for retry)")
                    body_html = f'<p class="ocr-error">[Page {page_num} OCR failed — click Retry Failed Pages to reprocess]</p>'
                    plain_body = ""
                    footnotes_html = ""
                    plain_footnotes = ""
                    page_uncertain = []
        elif tesseract_exe:
            if progress_callback:
                progress_callback(page_num, page_count, f"{pdf_path.name} — Tesseract OCR p.{page_num}")
            ocr_text = _ocr_page_with_tesseract(page, tesseract_exe)
            lines = [ln.strip() for ln in ocr_text.splitlines() if ln.strip()]
            body_html = "\n".join(f"<p>{html_lib.escape(ln)}</p>" for ln in lines)
            plain_body = "\n".join(lines)
            page_uncertain = _detect_suspicious_words(plain_body, page_num)
        else:
            if progress_callback:
                progress_callback(page_num, page_count, f"{pdf_path.name} — Digital text p.{page_num}")
            page_height = float(page.rect.height or 800.0)
            body_parts, fn_parts, body_plain_lines, fn_plain_lines = [], [], [], []
            fn_counter = 0
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                bbox = block.get("bbox", [0, 0, 0, 0])
                y_top = float(bbox[1]) if len(bbox) > 1 else 0.0
                b_html_frags, b_plain_parts, b_sizes = [], [], []
                for line in block.get("lines", []):
                    lh, lp = "", ""
                    for span in line.get("spans", []):
                        raw = span.get("text", "")
                        if not raw:
                            continue
                        if raw.strip():
                            b_sizes.append(float(span.get("size", median_size)))
                        esc = html_lib.escape(raw)
                        lh += f"<strong>{esc}</strong>" if (_is_bold_span(span) and raw.strip()) else esc
                        lp += raw
                    if lp.strip():
                        b_html_frags.append(lh.strip())
                        b_plain_parts.append(lp.strip())
                plain_block = " ".join(b_plain_parts).strip()
                if not plain_block:
                    continue
                avg_size = (sum(b_sizes) / len(b_sizes)) if b_sizes else median_size
                is_fn = (
                    (avg_size <= footnote_size_threshold and (y_top >= page_height * 0.68 or bool(FOOTNOTE_START_RE.match(plain_block))))
                    or avg_size <= median_size * 0.78
                )
                joined = " ".join(b_html_frags)
                if is_fn:
                    fn_counter += 1
                    fn_parts.append(f'<aside class="footnote" id="p{page_num}-fn{fn_counter}" epub:type="footnote"><p>{joined}</p></aside>')
                    fn_plain_lines.append(plain_block)
                else:
                    body_parts.append(f"<p>{joined}</p>")
                    body_plain_lines.append(plain_block)
            body_html = "\n".join(body_parts)
            footnotes_html = "\n".join(fn_parts)
            plain_body = "\n".join(body_plain_lines)
            plain_footnotes = "\n".join(fn_plain_lines)
            page_uncertain = _detect_suspicious_words(plain_body + "\n" + plain_footnotes, page_num)

        # Apply learned deterministic corrections automatically!
        if plain_body:
            plain_body, _ = apply_deterministic_corrections(plain_body)
        if plain_footnotes:
            plain_footnotes, _ = apply_deterministic_corrections(plain_footnotes)
        if body_html:
            body_html, _ = apply_deterministic_corrections(body_html)
        if footnotes_html:
            footnotes_html, _ = apply_deterministic_corrections(footnotes_html)

        all_uncertain.extend(page_uncertain)

        if not body_html and not footnotes_html:
            continue

        sec_title = f"עמוד {page_num}"
        chapter_html = (
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops" dir="rtl" lang="he">'
            f"<head><title>{html_lib.escape(sec_title)}</title>"
            '<link rel="stylesheet" type="text/css" href="style/rtl.css"/></head>'
            f'<body dir="rtl"><h2>{html_lib.escape(sec_title)}</h2>\n{body_html}'
        )
        if footnotes_html:
            chapter_html += (
                '\n<section class="footnotes" epub:type="footnotes">\n'
                f"<h3>הערות</h3>\n{footnotes_html}\n</section>"
            )
        chapter_html += "\n</body></html>"

        chap = epub.EpubHtml(
            title=sec_title,
            file_name=f"page_{page_num:04d}.xhtml",
            lang="he",
            direction="rtl",
        )
        chap.content = chapter_html.encode("utf-8")
        chap.add_item(css_item)
        book.add_item(chap)
        chapters.append(chap)
        toc_entries.append(epub.Link(chap.file_name, sec_title, f"p{page_num}"))

        if plain_body.strip():
            chunks_for_fts.append((page_num, sec_title, plain_body.strip(), 0))
        if plain_footnotes.strip():
            chunks_for_fts.append((page_num, f"{sec_title} (הערות)", plain_footnotes.strip(), 1))

    doc.close()

    book.toc = tuple(toc_entries)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav"] + chapters

    safe_name = re.sub(r'[^\w\u0590-\u05FF\- ]+', "_", pdf_path.stem).strip() or "sefer"
    epub_path = EPUBS_DIR / f"{safe_name}.epub"
    if epub_path.exists():
        existing = get_book_by_source_pdf(str(pdf_path))
        if not existing or Path(existing["epub_path"]).resolve() != epub_path.resolve():
            epub_path = EPUBS_DIR / f"{safe_name}_{file_hash[:6]}.epub"

    epub.write_epub(str(epub_path), book)

    book_id = register_book_with_chunks(
        title=title,
        author=author,
        source_pdf_path=str(pdf_path),
        epub_path=str(epub_path),
        page_count=page_count,
        chunks=chunks_for_fts,
        file_mtime=file_mtime,
        file_hash=file_hash,
    )
    mode_label = (
        "AI Vision OCR" if ocr_mode == "gemini_vision"
        else ("Tesseract OCR" if tesseract_exe else "Digital Text")
    )
    return epub_path, page_count, mode_label, all_uncertain, book_id


# ---------------------------------------------------------------------------
# Interactive Problematic Words Review Dialog
# ---------------------------------------------------------------------------

class ProblematicWordsDialog(QDialog):
    """Lets the user review uncertain OCR words, apply fixes, and teach future OCR runs."""

    def __init__(self, book_id: int, book_title: str, flagged_words: List[Dict], parent=None):
        super().__init__(parent)
        self.book_id = book_id
        self.book_title = book_title
        self.flagged_words = flagged_words
        self.learned_count = 0
        self.setWindowTitle(f"Review Problematic OCR Words — {book_title}")
        self.resize(680, 520)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        header = QLabel(
            f"<b>Found {len(self.flagged_words)} uncertain word(s)</b> in <i>{html_lib.escape(self.book_title)}</i>.<br>"
            "Fix any mistakes below — every correction is saved to <b>Learned Words (Voice &amp; OCR)</b> "
            "so future PDF scans recognize the script better automatically."
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        c_layout = QVBoxLayout(container)
        c_layout.setAlignment(Qt.AlignTop)

        for item in self.flagged_words:
            c_layout.addWidget(self._make_word_card(item))

        scroll.setWidget(container)
        layout.addWidget(scroll, 1)

        close_row = QHBoxLayout()
        self.summary_label = QLabel("No fixes saved yet.")
        close_btn = QPushButton("Done")
        close_btn.setProperty("primary", True)
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(self.summary_label, 1)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

    def _make_word_card(self, item: Dict) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(8, 8, 8, 8)

        word = item["word"]
        pnum = item.get("page_num", "?")
        ctx = item.get("context", "")
        suggestions = item.get("suggestions", [])

        top = QLabel(f'<b>Page {pnum}</b> — Uncertain: <span style="color:#A62626; font-weight:bold;">{html_lib.escape(word)}</span>')
        top.setLayoutDirection(Qt.RightToLeft)
        cl.addWidget(top)

        if ctx:
            ctx_lbl = QLabel(ctx)
            ctx_lbl.setWordWrap(True)
            ctx_lbl.setLayoutDirection(Qt.RightToLeft)
            ctx_lbl.setStyleSheet("color: #555; font-size: 12px;")
            cl.addWidget(ctx_lbl)

        edit_row = QHBoxLayout()
        fix_input = QLineEdit(suggestions[0] if suggestions else word)
        fix_input.setLayoutDirection(Qt.RightToLeft)
        edit_row.addWidget(fix_input, 1)

        apply_all_cb = QCheckBox("Apply to all occurrences")
        apply_all_cb.setChecked(True)
        edit_row.addWidget(apply_all_cb)

        save_btn = QPushButton("Save Fix & Learn")
        save_btn.setProperty("success", True)
        keep_btn = QPushButton("Looks Right")
        state_lbl = QLabel("")

        def on_save():
            corrected = fix_input.text().strip()
            if not corrected:
                return
            upsert_correction(word, corrected, category="ocr_script", source="ocr")
            if apply_all_cb.isChecked() and corrected != word:
                replace_word_in_book_chunks(self.book_id, word, corrected)
            self.learned_count += 1
            self.summary_label.setText(f"Saved {self.learned_count} OCR correction(s) to Learned Words.")
            save_btn.setEnabled(False)
            keep_btn.setEnabled(False)
            state_lbl.setText("✓ Learned")
            state_lbl.setStyleSheet("color: #1E6F43; font-weight: bold;")

        def on_keep():
            save_btn.setEnabled(False)
            keep_btn.setEnabled(False)
            state_lbl.setText("Kept")
            state_lbl.setStyleSheet("color: #5F6770;")

        save_btn.clicked.connect(on_save)
        keep_btn.clicked.connect(on_keep)
        edit_row.addWidget(save_btn)
        edit_row.addWidget(keep_btn)
        edit_row.addWidget(state_lbl)
        cl.addLayout(edit_row)

        if suggestions:
            sug_row = QHBoxLayout()
            sug_row.addWidget(QLabel("AI suggestions:"))
            for s in suggestions[:3]:
                sbtn = QPushButton(s)
                sbtn.setStyleSheet("font-size: 11px; padding: 2px 8px;")
                sbtn.clicked.connect(lambda _c=False, val=s, inp=fix_input: inp.setText(val))
                sug_row.addWidget(sbtn)
            sug_row.addStretch(1)
            cl.addLayout(sug_row)

        return card


def _collect_pdfs_in_folder(folder_path: Path, recursive: bool) -> List[Path]:
    if not folder_path.exists() or not folder_path.is_dir():
        return []
    pattern_iter = folder_path.rglob("*.pdf") if recursive else folder_path.glob("*.pdf")
    return sorted(p.resolve() for p in pattern_iter if p.is_file())


def _read_text_source(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1255")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _chunk_text_source(text: str, max_chars: int = TEXT_SOURCE_CHUNK_CHARS) -> List[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    chunks: List[str] = []
    current: List[str] = []
    current_size = 0

    def flush() -> None:
        nonlocal current, current_size
        if current:
            chunks.append("\n\n".join(current))
            current = []
            current_size = 0

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            flush()
            chunks.extend(
                paragraph[offset:offset + max_chars]
                for offset in range(0, len(paragraph), max_chars)
            )
        elif current and current_size + len(paragraph) + 2 > max_chars:
            flush()
            current.append(paragraph)
            current_size = len(paragraph)
        else:
            current.append(paragraph)
            current_size += len(paragraph) + (2 if len(current) > 1 else 0)
    flush()
    return chunks


def import_text_source(path: Path) -> int:
    resolved = path.expanduser().resolve()
    if not resolved.is_file() or resolved.suffix.lower() != ".txt":
        raise ValueError(f"Not a TXT file: {resolved}")
    text = _read_text_source(resolved)
    if not text:
        raise ValueError(f"Text source is empty: {resolved.name}")
    pieces = _chunk_text_source(text)
    stat = resolved.stat()
    return register_book_with_chunks(
        title=f"TXT: {resolved.stem}",
        author="",
        source_pdf_path=str(resolved),
        epub_path=str(resolved),
        page_count=len(pieces),
        chunks=[
            (idx, f"Text source · part {idx}", content, 0)
            for idx, content in enumerate(pieces, start=1)
        ],
        file_mtime=stat.st_mtime,
        file_hash=compute_fast_file_hash(resolved),
    )


class ConvertFilesWorker(QThread):
    progress = Signal(int, int, str)
    log_line = Signal(str)
    book_flagged = Signal(int, str, list)  # book_id, title, uncertain_words
    finished_summary = Signal(int, int, int)

    def __init__(self, pdf_paths: List[Path], ocr_mode: str, dpi: int = 250, parent=None):
        super().__init__(parent)
        self.pdf_paths = pdf_paths
        self.ocr_mode = ocr_mode
        self.dpi = dpi
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        converted, skipped, errors = 0, 0, 0
        total = len(self.pdf_paths)
        for idx, pdf_path in enumerate(self.pdf_paths, start=1):
            if self._cancel_requested:
                self.log_line.emit("Cancelled by user.")
                break
            try:
                epub_path, pages, mode_label, uncertain, book_id = convert_pdf_to_epub_and_index(
                    pdf_path,
                    ocr_mode=self.ocr_mode,
                    dpi=self.dpi,
                    progress_callback=lambda p, tp, msg: self.progress.emit(p, tp, msg),
                    cancel_check=lambda: self._cancel_requested,
                )
                converted += 1
                self.log_line.emit(f"✓ {pdf_path.name} ({pages}p, {mode_label}) -> {epub_path.name}")
                if uncertain:
                    self.book_flagged.emit(book_id, pdf_path.stem, uncertain)
            except InterruptedError as exc:
                self.log_line.emit(f"⏸ {exc}")
                break
            except Exception as exc:
                errors += 1
                self.log_line.emit(f"✗ {pdf_path.name}: {exc}")
        self.finished_summary.emit(converted, skipped, errors)


class ImportTextSourcesWorker(QThread):
    progress = Signal(int, int, str)
    log_line = Signal(str)
    finished_summary = Signal(int, int, int)

    def __init__(self, paths: List[Path], parent=None):
        super().__init__(parent)
        self.paths = paths
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        imported = 0
        errors = 0
        total = len(self.paths)
        for idx, path in enumerate(self.paths, start=1):
            if self._cancel_requested:
                self.log_line.emit("TXT source indexing cancelled by user.")
                break
            self.progress.emit(idx, max(total, 1), f"Indexing {path.name}…")
            try:
                import_text_source(path)
                imported += 1
                self.log_line.emit(f"✓ Indexed TXT source: {path.name}")
            except Exception as exc:
                errors += 1
                self.log_line.emit(f"✗ {path.name}: {exc}")
        self.finished_summary.emit(imported, 0, errors)


class FolderSyncWorker(QThread):
    progress = Signal(int, int, str)
    log_line = Signal(str)
    book_flagged = Signal(int, str, list)
    finished_summary = Signal(int, int, int)

    def __init__(self, ocr_mode: str, dpi: int = 250, parent=None):
        super().__init__(parent)
        self.ocr_mode = ocr_mode
        self.dpi = dpi
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        folders = list_watched_folders()
        if not folders:
            self.log_line.emit("No source PDF folders configured yet.")
            self.finished_summary.emit(0, 0, 0)
            return

        discovered: List[Path] = []
        seen = set()
        for f in folders:
            fpath = Path(f["folder_path"])
            recursive = bool(f["recursive"])
            if not fpath.exists():
                self.log_line.emit(f"⚠ Folder missing (skipped): {fpath}")
                continue
            pdfs = _collect_pdfs_in_folder(fpath, recursive=recursive)
            self.log_line.emit(f"Scanning {fpath} ({'recursive' if recursive else 'top-level'}) — {len(pdfs)} PDF(s).")
            for p in pdfs:
                if p not in seen:
                    seen.add(p)
                    discovered.append(p)
            mark_watched_folder_scanned(int(f["id"]))

        total = len(discovered)
        converted, skipped, errors = 0, 0, 0

        for idx, pdf_path in enumerate(discovered, start=1):
            if self._cancel_requested:
                self.log_line.emit("Sync cancelled by user (completed pages remain cached).")
                break
            self.progress.emit(idx, max(total, 1), f"Checking {pdf_path.name}…")
            try:
                existing = get_book_by_source_pdf(str(pdf_path))
                cur_mtime = float(pdf_path.stat().st_mtime)
                if existing:
                    same_mtime = abs(float(existing.get("file_mtime", 0.0)) - cur_mtime) < 1.0
                    epub_ok = Path(existing.get("epub_path", "")).exists()
                    if same_mtime and epub_ok:
                        skipped += 1
                        continue
                    if compute_fast_file_hash(pdf_path) == existing.get("file_hash", "") and epub_ok:
                        skipped += 1
                        continue

                epub_path, pages, mode_label, uncertain, book_id = convert_pdf_to_epub_and_index(
                    pdf_path,
                    ocr_mode=self.ocr_mode,
                    dpi=self.dpi,
                    progress_callback=lambda p, tp, msg: self.progress.emit(p, tp, msg),
                    cancel_check=lambda: self._cancel_requested,
                )
                converted += 1
                self.log_line.emit(f"✓ Synced {pdf_path.name} ({pages}p, {mode_label}) -> {epub_path.name}")
                if uncertain:
                    self.book_flagged.emit(book_id, pdf_path.stem, uncertain)
            except InterruptedError as exc:
                self.log_line.emit(f"⏸ {exc}")
                break
            except Exception as exc:
                errors += 1
                self.log_line.emit(f"✗ Error on {pdf_path.name}: {exc}")

        self.finished_summary.emit(converted, skipped, errors)


class PdfBankPanel(QWidget):
    """Dockable panel for PDF-to-EPUB conversion, AI Vision OCR review, multi-folder sync, and search."""

    bank_updated = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker: Optional[QThread] = None
        self._auto_retry_done = False
        self._build_ui()
        self.refresh_folders()
        self.refresh_books()
        self._refresh_failed_count()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        tabs = QTabWidget()
        layout.addWidget(tabs)

        # --- Tab 1: Convert & Multi-Folder Sync ---
        sync_tab = QWidget()
        s_layout = QVBoxLayout(sync_tab)

        ocr_row = QHBoxLayout()
        ocr_row.addWidget(QLabel("OCR Mode:"))
        self.ocr_mode_combo = QComboBox()
        self.ocr_mode_combo.addItem("AI Vision OCR (Gemini — Best Hebrew Accuracy)", "gemini_vision")
        self.ocr_mode_combo.addItem("Fast Digital Text / Tesseract (Legacy Fallback)", "digital_tesseract")
        ocr_row.addWidget(self.ocr_mode_combo, 1)

        ocr_row.addWidget(QLabel("DPI:"))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(180, 350)
        self.dpi_spin.setSingleStep(25)
        self.dpi_spin.setValue(int(load_config().get("pdf_ocr_dpi", 250)))
        ocr_row.addWidget(self.dpi_spin)
        s_layout.addLayout(ocr_row)

        f_btn_row = QHBoxLayout()
        add_folder_btn = QPushButton("＋ Add PDF Folder")
        add_folder_btn.clicked.connect(self._add_folder)
        remove_folder_btn = QPushButton("Remove Selected")
        remove_folder_btn.clicked.connect(self._remove_folder)
        f_btn_row.addWidget(add_folder_btn)
        f_btn_row.addWidget(remove_folder_btn)
        s_layout.addLayout(f_btn_row)

        self.folders_table = QTableWidget(0, 3)
        self.folders_table.setHorizontalHeaderLabels(["PDF Source Folder", "Subfolders", "Last Scanned"])
        self.folders_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.folders_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.folders_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        s_layout.addWidget(self.folders_table, 1)

        run_row = QHBoxLayout()
        self.sync_btn = QPushButton("⟳ Scan & Sync Folders")
        self.sync_btn.setProperty("primary", True)
        self.sync_btn.clicked.connect(self._start_folder_sync)

        self.import_one_btn = QPushButton("Convert PDF(s)…")
        self.import_one_btn.clicked.connect(self._convert_selected_pdfs)
        self.import_text_btn = QPushButton("Add TXT Source(s)…")
        self.import_text_btn.setToolTip(
            "Index plain-text sources from one or more files; original TXT files stay where they are."
        )
        self.import_text_btn.clicked.connect(self._add_text_sources)

        self.retry_failed_btn = QPushButton("↻ Retry Failed Pages")
        self.retry_failed_btn.setProperty("danger", True)
        self.retry_failed_btn.setEnabled(False)
        self.retry_failed_btn.setToolTip("Reprocess only pages that failed OCR earlier (cached pages are reused)")
        self.retry_failed_btn.clicked.connect(self._retry_failed_pages)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_active)

        run_row.addWidget(self.sync_btn, 1)
        run_row.addWidget(self.import_one_btn)
        run_row.addWidget(self.cancel_btn)
        s_layout.addLayout(run_row)
        self.cloud_ocr_btn = QPushButton("☁ Cloud OCR (Colab Guide)")
        self.cloud_ocr_btn.setToolTip(
            "Run heavy PDF-to-EPUB Vision OCR in Google Colab while your PC is closed using colab_pdf_ocr.ipynb"
        )
        self.cloud_ocr_btn.clicked.connect(self._show_colab_ocr_guide)

        util_row = QHBoxLayout()
        util_row.addWidget(self.retry_failed_btn, 1)
        util_row.addWidget(self.cloud_ocr_btn)
        s_layout.addLayout(util_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        s_layout.addWidget(self.progress_bar)

        self.status_label = QLabel(
            "AI Vision OCR caches every finished page so you can cancel and resume anytime. "
            "Problematic words are flagged for review and learned automatically."
        )
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #5F6770; font-size: 11px;")
        s_layout.addWidget(self.status_label)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(110)
        s_layout.addWidget(self.log_box)

        tabs.addTab(sync_tab, "OCR & Folders")

        # --- Tab 2: Indexed Books ---
        bank_tab = QWidget()
        b_layout = QVBoxLayout(bank_tab)

        search_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Instant local FTS5 search (Hebrew/English)…")
        self.search_input.returnPressed.connect(self._run_local_search)
        search_btn = QPushButton("Search")
        search_btn.setProperty("primary", True)
        search_btn.clicked.connect(self._run_local_search)
        search_row.addWidget(self.search_input, 1)
        search_row.addWidget(search_btn)
        b_layout.addLayout(search_row)

        self.search_results = QTextEdit()
        self.search_results.setReadOnly(True)
        self.search_results.setLayoutDirection(Qt.RightToLeft)
        self.search_results.setMaximumHeight(140)
        b_layout.addWidget(self.search_results)

        self.books_table = QTableWidget(0, 3)
        self.books_table.setHorizontalHeaderLabels(["Title", "Pages / Parts", "Chunks"])
        self.books_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.books_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.books_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        b_layout.addWidget(self.books_table, 1)

        book_btn_row = QHBoxLayout()
        open_epub_btn = QPushButton("Open EPUB Folder")
        open_epub_btn.clicked.connect(self._open_epubs_folder)
        del_book_btn = QPushButton("Remove Selected")
        del_book_btn.clicked.connect(self._delete_selected_book)
        book_btn_row.addWidget(self.import_text_btn)
        book_btn_row.addWidget(open_epub_btn)
        book_btn_row.addWidget(del_book_btn)
        b_layout.addLayout(book_btn_row)

        tabs.addTab(bank_tab, "Indexed Books")

    def refresh_folders(self) -> None:
        folders = list_watched_folders()
        self.folders_table.setRowCount(len(folders))
        for r_idx, f in enumerate(folders):
            path_item = QTableWidgetItem(f["folder_path"])
            path_item.setData(Qt.UserRole, int(f["id"]))
            path_item.setFlags(path_item.flags() & ~Qt.ItemIsEditable)
            self.folders_table.setItem(r_idx, 0, path_item)

            rec_cb = QCheckBox("Recursive")
            rec_cb.setChecked(bool(f["recursive"]))
            fid = int(f["id"])
            rec_cb.toggled.connect(lambda checked, _id=fid: set_watched_folder_recursive(_id, checked))
            self.folders_table.setCellWidget(r_idx, 1, rec_cb)

            scanned = f["last_scanned_at"] or "Never"
            scan_item = QTableWidgetItem(scanned.replace("T", " ")[:19])
            scan_item.setFlags(scan_item.flags() & ~Qt.ItemIsEditable)
            self.folders_table.setItem(r_idx, 2, scan_item)

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Source PDF Folder")
        if not folder:
            return
        added = add_watched_folder(folder, recursive=True)
        self.refresh_folders()
        self.log_box.append(f"{'Added' if added else 'Updated'} folder: {folder}")

    def _remove_folder(self) -> None:
        row = self.folders_table.currentRow()
        if row < 0:
            return
        item = self.folders_table.item(row, 0)
        if item:
            remove_watched_folder(int(item.data(Qt.UserRole)))
            self.refresh_folders()

    def _set_busy(self, busy: bool) -> None:
        self.sync_btn.setEnabled(not busy)
        self.import_one_btn.setEnabled(not busy)
        self.import_text_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        if busy:
            self.retry_failed_btn.setEnabled(False)
        else:
            self._refresh_failed_count()

    def _refresh_failed_count(self) -> None:
        failed = list_failed_ocr_pages()
        count = len(failed)
        if count > 0:
            self.retry_failed_btn.setText(f"↻ Retry Failed Pages ({count})")
            self.retry_failed_btn.setEnabled(True)
        else:
            self.retry_failed_btn.setText("↻ Retry Failed Pages")
            self.retry_failed_btn.setEnabled(False)

    def _show_colab_ocr_guide(self) -> None:
        QMessageBox.information(
            self,
            "Cloud PDF OCR (Google Colab)",
            "<h3>Run PDF-to-EPUB OCR in the Cloud</h3>"
            "<p>Because Windows pauses desktop apps while asleep or powered off, this project includes "
            "a ready-to-run notebook: <b>colab_pdf_ocr.ipynb</b>.</p>"
            "<ol>"
            "<li>Open <b>colab.research.google.com</b> and upload <code>colab_pdf_ocr.ipynb</code>.</li>"
            "<li>Upload your PDFs to a folder in Google Drive (default: <code>Kovetz_PDF_Input</code>).</li>"
            "<li>Add your free Gemini API key when prompted (it is never saved in the notebook).</li>"
            "<li>Run the cells — it mounts Drive, runs high-DPI Gemini Vision OCR with page-by-page "
            "JSON resume caching, and saves finished RTL Hebrew EPUB 3 files (bold + ha'aros) to "
            "<code>Kovetz_EPUB_Output</code> in your Google Drive.</li>"
            "</ol>"
            "<p>Copy or sync the finished EPUBs into <code>library/epubs/</code>.</p>",
        )

    def _retry_failed_pages(self, is_auto: bool = False) -> None:
        failed = list_failed_ocr_pages()
        if not failed:
            self._refresh_failed_count()
            return
        unique_paths = list(dict.fromkeys(f["pdf_path"] for f in failed if f.get("pdf_path")))
        existing_paths = [Path(p) for p in unique_paths if Path(p).exists()]
        if not existing_paths:
            QMessageBox.warning(
                self,
                "PDF File(s) Missing",
                "Could not find the original PDF file(s) for the failed pages.",
            )
            return
        if not is_auto:
            self._auto_retry_done = True
        self._set_busy(True)
        self.progress_bar.setValue(0)
        prefix = "Auto-retrying" if is_auto else "Retrying"
        self.log_box.append(f"{prefix} failed pages in {len(existing_paths)} PDF(s) (using cache for completed pages)…")
        self._worker = ConvertFilesWorker(
            existing_paths,
            ocr_mode="gemini_vision",
            dpi=self.dpi_spin.value(),
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.log_line.connect(self.log_box.append)
        self._worker.book_flagged.connect(self._on_book_flagged)
        self._worker.finished_summary.connect(self._on_finished)
        self._worker.start()

    def _add_text_sources(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Plain-Text Source Files",
            "",
            "Text Files (*.txt)",
        )
        if not paths:
            return
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self._worker = ImportTextSourcesWorker([Path(p) for p in paths], parent=self)
        self._worker.progress.connect(self._on_progress)
        self._worker.log_line.connect(self.log_box.append)
        self._worker.finished_summary.connect(self._on_text_import_finished)
        self._worker.start()

    def _on_text_import_finished(self, imported: int, _skipped: int, errors: int) -> None:
        self._set_busy(False)
        self.progress_bar.setValue(100)
        summary = f"TXT sources indexed: {imported} · Errors: {errors}"
        self.status_label.setText(summary)
        self.log_box.append(summary)
        self.refresh_books()
        self.bank_updated.emit()

    def _cancel_active(self) -> None:
        if self._worker and hasattr(self._worker, "request_cancel"):
            self._worker.request_cancel()
            self.status_label.setText("Stopping after current page…")

    def _start_folder_sync(self) -> None:
        if not list_watched_folders():
            QMessageBox.information(self, "No Folders", "Add at least one PDF folder first.")
            return
        self._auto_retry_done = False
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.log_box.clear()
        self._worker = FolderSyncWorker(
            ocr_mode=self.ocr_mode_combo.currentData(),
            dpi=self.dpi_spin.value(),
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.log_line.connect(self.log_box.append)
        self._worker.book_flagged.connect(self._on_book_flagged)
        self._worker.finished_summary.connect(self._on_finished)
        self._worker.start()

    def _convert_selected_pdfs(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select PDF File(s)", "", "PDF Files (*.pdf)"
        )
        if not paths:
            return
        self._auto_retry_done = False
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self._worker = ConvertFilesWorker(
            [Path(p) for p in paths],
            ocr_mode=self.ocr_mode_combo.currentData(),
            dpi=self.dpi_spin.value(),
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.log_line.connect(self.log_box.append)
        self._worker.book_flagged.connect(self._on_book_flagged)
        self._worker.finished_summary.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, current: int, total: int, message: str) -> None:
        self.progress_bar.setValue(int((current / max(total, 1)) * 100))
        self.status_label.setText(f"[{current}/{total}] {message}")

    def _on_book_flagged(self, book_id: int, book_title: str, uncertain: list) -> None:
        dlg = ProblematicWordsDialog(book_id, book_title, uncertain, parent=self)
        dlg.exec()
        if dlg.learned_count > 0:
            self.bank_updated.emit()

    def _on_finished(self, converted: int, skipped: int, errors: int) -> None:
        self._set_busy(False)
        self.progress_bar.setValue(100)
        summary = f"Done — Converted: {converted} · Skipped: {skipped} · Errors: {errors}"
        self.status_label.setText(summary)
        self.log_box.append(summary)
        self.refresh_folders()
        self.refresh_books()
        self._refresh_failed_count()
        self.bank_updated.emit()
        failed_now = list_failed_ocr_pages()
        if failed_now and not self._auto_retry_done:
            self._auto_retry_done = True
            self.status_label.setText(
                f"{summary} — Auto-retrying {len(failed_now)} failed page(s) in 4s…"
            )
            self.log_box.append(f"Auto-retrying {len(failed_now)} failed page(s) quietly in 4 seconds…")
            QTimer.singleShot(4000, lambda: self._retry_failed_pages(is_auto=True))

    def refresh_books(self) -> None:
        books = list_books()
        self.books_table.setRowCount(len(books))
        for r_idx, b in enumerate(books):
            t_item = QTableWidgetItem(b["title"])
            t_item.setData(Qt.UserRole, int(b["id"]))
            source_path = str(b.get("source_pdf_path") or "")
            if Path(source_path).suffix.lower() == ".txt":
                t_item.setToolTip(f"TXT source: {source_path}")
            else:
                t_item.setToolTip(f"EPUB: {b['epub_path']}\nPDF: {source_path}")
            self.books_table.setItem(r_idx, 0, t_item)
            self.books_table.setItem(r_idx, 1, QTableWidgetItem(str(b["page_count"])))
            self.books_table.setItem(r_idx, 2, QTableWidgetItem(str(b["chunk_count"])))

    def _delete_selected_book(self) -> None:
        row = self.books_table.currentRow()
        if row < 0:
            return
        item = self.books_table.item(row, 0)
        if item:
            delete_book(int(item.data(Qt.UserRole)))
            self.refresh_books()
            self.bank_updated.emit()

    def _open_epubs_folder(self) -> None:
        EPUBS_DIR.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(EPUBS_DIR))
        else:
            subprocess.Popen(["xdg-open", str(EPUBS_DIR)])

    def _run_local_search(self) -> None:
        query = self.search_input.text().strip()
        if not query:
            return
        hits = search_source_bank(query, limit=10)
        if not hits:
            self.search_results.setPlainText("No matches found in local source bank.")
            return
        html_blocks = []
        for h in hits:
            kind = " (הערה)" if h.get("is_footnote") else ""
            html_blocks.append(
                f'<p dir="rtl"><strong>{html_lib.escape(h["book_title"])}</strong> — '
                f'{html_lib.escape(h["section_title"])}{kind}<br/>'
                f'{html_lib.escape(h["content"][:500])}</p><hr/>'
            )
        self.search_results.setHtml("".join(html_blocks))
