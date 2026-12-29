"""Inline Ha'aros / Marei Mekomos parser, Microsoft Word (.docx) exporter,
and rich RTL clipboard helper for Ma'areches Kovetz Ha'aros.

Supports:
1. Clean inline markers right in the editor text:
   - [[הערה: מקור | תוכן ההערה]]
   - [[הערה: תוכן ההערה]]
   - [[מ"מ: רמב"ם הל' שבת א:א]]
2. Real RTL Hebrew .docx generation (OOXML with word/footnotes.xml!)
   Works natively with zero extra dependencies AND supports python-docx workflows.
3. Rich RTL HTML + plain text clipboard copy (`copy_for_word_clipboard`) so
   pasting directly into Microsoft Word (Ctrl+V) preserves RTL layout, bold
   title, superscript footnote numbers, and the numbered הערות ומראי מקומות
   section at the bottom with a separator rule.
"""

from __future__ import annotations

import html as html_lib
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape


# Matches [[הערה: ...]], [[מ"מ: ...]], [[מראה מקום: ...]], [[haara: ...]], [[note: ...]]
INLINE_HAARA_RE = re.compile(
    r"\[\[\s*(?:הערה|מ\"מ|מ״מ|מראה מקום|haara|note)\s*:\s*(.*?)\s*\]\]",
    re.IGNORECASE | re.DOTALL,
)

# Matches {{FN_1}} placeholder emitted by extract_inline_haaros
_FN_TOKEN_RE = re.compile(r"\{\{FN_(\d+)\}\}")

DEFAULT_HEBREW_FONT = "David"


def format_inline_haara_marker(source_label: str, footnote_text: str) -> str:
    """Format a clean, readable inline marker to insert directly in the body text."""
    src = (source_label or "").strip()
    txt = " ".join((footnote_text or "").splitlines()).strip()
    if src and txt:
        return f"[[הערה: {src} | {txt}]]"
    if src:
        return f"[[הערה: {src}]]"
    return f"[[הערה: {txt}]]"


def normalize_haaros_list(
    haaros_list: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Normalize an arbitrary list of ha'ara dicts into [{num, source, text}, ...]."""
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(haaros_list or [], start=1):
        if isinstance(item, str):
            text = item.strip()
            if text:
                out.append({"num": len(out) + 1, "source": "", "text": text})
            continue
        if not isinstance(item, dict):
            continue
        src = str(item.get("source", "") or "").strip()
        txt = str(item.get("text", "") or "").strip()
        if not src and not txt:
            continue
        out.append({"num": len(out) + 1, "source": src, "text": txt})
    return out


def extract_inline_haaros(
    body_text: str,
    extra_haaros: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract inline [[הערה: ...]] markers from body_text.

    Returns:
        (tokenized_body, haaros_list)
        where each inline marker is replaced by {{FN_<n>}} and haaros_list is
        a list of {"num": n, "source": str, "text": str}.
    """
    extracted: List[Dict[str, Any]] = []

    def _repl(match: re.Match) -> str:
        raw = (match.group(1) or "").strip()
        if "|" in raw:
            src_part, txt_part = raw.split("|", 1)
            src = src_part.strip()
            txt = txt_part.strip()
        else:
            src = ""
            txt = raw
        num = len(extracted) + 1
        extracted.append({"num": num, "source": src, "text": txt})
        return f"{{{{FN_{num}}}}}"

    tokenized = INLINE_HAARA_RE.sub(_repl, body_text or "")

    # Append any structured extra ha'aros not already extracted inline
    existing_keys = {(h["source"], h["text"]) for h in extracted}
    for extra in normalize_haaros_list(extra_haaros):
        key = (extra["source"], extra["text"])
        if key not in existing_keys:
            num = len(extracted) + 1
            extracted.append({"num": num, "source": extra["source"], "text": extra["text"]})
            existing_keys.add(key)

    return tokenized, extracted


def format_body_with_inline_numbers(tokenized_body: str) -> str:
    """Replace {{FN_n}} placeholders with plain bracketed superscript-style markers."""
    return _FN_TOKEN_RE.sub(lambda m: f"[{m.group(1)}]", tokenized_body or "")


def _format_haara_display(item: Dict[str, Any]) -> str:
    src = str(item.get("source", "") or "").strip()
    txt = str(item.get("text", "") or "").strip()
    if src and txt:
        return f"{src}: {txt}"
    return src or txt


# ---------------------------------------------------------------------------
# Rich RTL HTML & Plain Text for Clipboard ("Copy for Word")
# ---------------------------------------------------------------------------

def build_word_clipboard_html(
    title: str,
    author_name: str,
    body_text: str,
    haaros_list: Optional[List[Dict[str, Any]]] = None,
    font_family: str = DEFAULT_HEBREW_FONT,
) -> str:
    """Build clean RTL HTML optimized for pasting directly into Microsoft Word."""
    tokenized, haaros = extract_inline_haaros(body_text, extra_haaros=haaros_list)

    def _render_inline_html(line: str) -> str:
        parts: List[str] = []
        last = 0
        for m in _FN_TOKEN_RE.finditer(line):
            parts.append(html_lib.escape(line[last:m.start()]))
            num = m.group(1)
            parts.append(
                f'<sup style="font-size:9pt;font-weight:bold;vertical-align:super;">[{num}]</sup>'
            )
            last = m.end()
        parts.append(html_lib.escape(line[last:]))
        return "".join(parts)

    out_parts = [
        '<!DOCTYPE html><html dir="rtl" lang="he"><head><meta charset="utf-8"></head>',
        f'<body dir="rtl" style="direction:rtl;text-align:right;font-family:\'{html_lib.escape(font_family)}\',Arial,sans-serif;font-size:13pt;line-height:1.5;">',
    ]

    clean_title = (title or "").strip()
    clean_author = (author_name or "").strip()
    if clean_title:
        out_parts.append(
            f'<h1 dir="rtl" style="text-align:right;font-size:18pt;font-weight:bold;margin:0 0 6pt 0;">'
            f"{html_lib.escape(clean_title)}</h1>"
        )
    if clean_author:
        out_parts.append(
            f'<p dir="rtl" style="text-align:right;font-size:11pt;color:#444444;margin:0 0 12pt 0;">'
            f"<strong>מאת:</strong> {html_lib.escape(clean_author)}</p>"
        )

    for raw_line in tokenized.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        out_parts.append(
            f'<p dir="rtl" style="direction:rtl;text-align:right;margin:0 0 8pt 0;">'
            f"{_render_inline_html(line)}</p>"
        )

    if haaros:
        out_parts.append(
            '<hr style="border:none;border-top:1px solid #555555;width:45%;margin:16pt 0 8pt auto;" />'
        )
        out_parts.append(
            '<p dir="rtl" style="direction:rtl;text-align:right;font-size:12pt;font-weight:bold;margin:4pt 0 6pt 0;">'
            "הערות ומראי מקומות</p>"
        )
        for h in haaros:
            num = h["num"]
            src = str(h.get("source", "") or "").strip()
            txt = str(h.get("text", "") or "").strip()
            src_html = f"<strong>{html_lib.escape(src)}:</strong> " if src else ""
            txt_html = html_lib.escape(txt).replace("\n", "<br/>")
            out_parts.append(
                f'<p dir="rtl" style="direction:rtl;text-align:right;font-size:10.5pt;margin:2pt 0;">'
                f'<sup><strong>[{num}]</strong></sup> {src_html}{txt_html}</p>'
            )

    out_parts.append("</body></html>")
    return "".join(out_parts)


def build_word_clipboard_text(
    title: str,
    author_name: str,
    body_text: str,
    haaros_list: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build clean RTL plain text with numbered bottom footnotes section."""
    tokenized, haaros = extract_inline_haaros(body_text, extra_haaros=haaros_list)
    lines: List[str] = []
    if (title or "").strip():
        lines.append(title.strip())
    if (author_name or "").strip():
        lines.append(f"מאת: {author_name.strip()}")
    if lines:
        lines.append("")
    lines.append(format_body_with_inline_numbers(tokenized).strip())
    if haaros:
        lines.append("")
        lines.append("____________________________")
        lines.append("הערות ומראי מקומות:")
        for h in haaros:
            lines.append(f"[{h['num']}] {_format_haara_display(h)}")
    return "\n".join(lines).strip() + "\n"


def copy_for_word_clipboard(
    title: str,
    author_name: str,
    body_text: str,
    haaros_list: Optional[List[Dict[str, Any]]] = None,
    font_family: str = DEFAULT_HEBREW_FONT,
) -> Tuple[str, str]:
    """Copy RTL HTML + plain text to the system clipboard for Microsoft Word."""
    html_out = build_word_clipboard_html(title, author_name, body_text, haaros_list, font_family=font_family)
    text_out = build_word_clipboard_text(title, author_name, body_text, haaros_list)
    from PySide6.QtCore import QMimeData
    from PySide6.QtWidgets import QApplication

    mime = QMimeData()
    mime.setHtml(html_out)
    mime.setText(text_out)
    QApplication.clipboard().setMimeData(mime)
    return html_out, text_out


# ---------------------------------------------------------------------------
# Real RTL Hebrew Microsoft Word (.docx) Exporter with word/footnotes.xml
# ---------------------------------------------------------------------------

def _w_rpr(
    font_family: str = DEFAULT_HEBREW_FONT,
    size_half_pts: int = 24,
    bold: bool = False,
    italic: bool = False,
    color: str = "",
    superscript: bool = False,
    rtl: bool = True,
) -> str:
    ff = xml_escape(font_family)
    parts = [
        f'<w:rFonts w:ascii="{ff}" w:hAnsi="{ff}" w:cs="{ff}" w:eastAsia="{ff}"/>',
    ]
    if bold:
        parts.append("<w:b/><w:bCs/>")
    if italic:
        parts.append("<w:i/><w:iCs/>")
    if color:
        parts.append(f'<w:color w:val="{xml_escape(color)}"/>')
    parts.append(f'<w:sz w:val="{size_half_pts}"/><w:szCs w:val="{size_half_pts}"/>')
    if superscript:
        parts.append('<w:vertAlign w:val="superscript"/>')
    if rtl:
        parts.append("<w:rtl/>")
    return "<w:rPr>" + "".join(parts) + "</w:rPr>"


def _w_run(
    text: str,
    font_family: str = DEFAULT_HEBREW_FONT,
    size_half_pts: int = 24,
    bold: bool = False,
    italic: bool = False,
    color: str = "",
    superscript: bool = False,
    rtl: bool = True,
) -> str:
    escaped = xml_escape(text)
    rpr = _w_rpr(
        font_family=font_family,
        size_half_pts=size_half_pts,
        bold=bold,
        italic=italic,
        color=color,
        superscript=superscript,
        rtl=rtl,
    )
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escaped}</w:t></w:r>'


def _w_footnote_ref_run(fn_id: int, font_family: str = DEFAULT_HEBREW_FONT) -> str:
    rpr = _w_rpr(font_family=font_family, size_half_pts=20, bold=True, superscript=True, rtl=True)
    return f'<w:r>{rpr}<w:footnoteReference w:id="{fn_id}"/></w:r>'


def _w_paragraph(
    inner_runs_xml: str,
    jc: str = "right",
    space_after: int = 120,
    bidi: bool = True,
) -> str:
    bidi_xml = '<w:bidi w:val="1"/>' if bidi else ""
    return (
        "<w:p>"
        f'<w:pPr>{bidi_xml}<w:spacing w:after="{space_after}" w:line="300" w:lineRule="auto"/>'
        f'<w:jc w:val="{jc}"/></w:pPr>'
        f"{inner_runs_xml}"
        "</w:p>"
    )


def _build_content_types_xml(has_footnotes: bool) -> str:
    fn_override = (
        '<Override PartName="/word/footnotes.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/>'
        if has_footnotes
        else ""
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        f"{fn_override}"
        "</Types>"
    )


def _build_root_rels_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )


def _build_document_rels_xml(has_footnotes: bool) -> str:
    fn_rel = (
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" '
        'Target="footnotes.xml"/>'
        if has_footnotes
        else ""
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        f"{fn_rel}"
        "</Relationships>"
    )


def _build_styles_xml(font_family: str = DEFAULT_HEBREW_FONT) -> str:
    ff = xml_escape(font_family)
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:docDefaults>"
        "<w:rPrDefault><w:rPr>"
        f'<w:rFonts w:ascii="{ff}" w:hAnsi="{ff}" w:cs="{ff}" w:eastAsia="{ff}"/>'
        '<w:sz w:val="24"/><w:szCs w:val="24"/>'
        '<w:lang w:val="en-US" w:bidi="he-IL"/>'
        "</w:rPr></w:rPrDefault>"
        '<w:pPrDefault><w:pPr><w:bidi w:val="1"/><w:jc w:val="right"/></w:pPr></w:pPrDefault>'
        "</w:docDefaults>"
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/><w:qFormat/>'
        "</w:style>"
        '<w:style w:type="paragraph" w:styleId="FootnoteText">'
        '<w:name w:val="footnote text"/>'
        '<w:basedOn w:val="Normal"/>'
        '<w:pPr><w:bidi w:val="1"/><w:spacing w:after="40" w:line="240" w:lineRule="auto"/><w:jc w:val="right"/></w:pPr>'
        '<w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/><w:rtl/></w:rPr>'
        "</w:style>"
        '<w:style w:type="character" w:styleId="FootnoteReference">'
        '<w:name w:val="footnote reference"/>'
        '<w:rPr><w:vertAlign w:val="superscript"/></w:rPr>'
        "</w:style>"
        "</w:styles>"
    )


def _build_footnotes_xml(
    haaros: List[Dict[str, Any]],
    font_family: str = DEFAULT_HEBREW_FONT,
) -> str:
    fn_items = [
        '<w:footnote w:type="separator" w:id="-1">'
        '<w:p><w:pPr><w:bidi w:val="1"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
        "<w:r><w:separator/></w:r></w:p></w:footnote>",
        '<w:footnote w:type="continuationSeparator" w:id="0">'
        '<w:p><w:pPr><w:bidi w:val="1"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
        "<w:r><w:continuationSeparator/></w:r></w:p></w:footnote>",
    ]
    for h in haaros:
        fn_id = int(h["num"])
        src = str(h.get("source", "") or "").strip()
        txt = str(h.get("text", "") or "").strip()
        runs = [
            f'<w:r><w:rPr><w:rStyle w:val="FootnoteReference"/>'
            f'<w:rFonts w:ascii="{xml_escape(font_family)}" w:hAnsi="{xml_escape(font_family)}" w:cs="{xml_escape(font_family)}"/>'
            '<w:sz w:val="18"/><w:szCs w:val="18"/><w:vertAlign w:val="superscript"/><w:rtl/>'
            '</w:rPr><w:footnoteRef/></w:r>',
            _w_run(" ", font_family=font_family, size_half_pts=20),
        ]
        if src:
            runs.append(_w_run(f"{src}: ", font_family=font_family, size_half_pts=20, bold=True))
        if txt:
            for li, sub in enumerate(txt.splitlines()):
                if li > 0:
                    runs.append("<w:r><w:br/></w:r>")
                runs.append(_w_run(sub, font_family=font_family, size_half_pts=20))
        p_xml = (
            '<w:p><w:pPr><w:pStyle w:val="FootnoteText"/><w:bidi w:val="1"/>'
            '<w:jc w:val="right"/></w:pPr>'
            + "".join(runs)
            + "</w:p>"
        )
        fn_items.append(f'<w:footnote w:id="{fn_id}">{p_xml}</w:footnote>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        + "".join(fn_items)
        + "</w:footnotes>"
    )


def _build_document_xml(
    title: str,
    author_name: str,
    tokenized_body: str,
    font_family: str = DEFAULT_HEBREW_FONT,
) -> str:
    paragraphs: List[str] = []

    if (title or "").strip():
        paragraphs.append(
            _w_paragraph(
                _w_run(title.strip(), font_family=font_family, size_half_pts=36, bold=True),
                jc="right",
                space_after=100,
                bidi=True,
            )
        )
    if (author_name or "").strip():
        paragraphs.append(
            _w_paragraph(
                _w_run("מאת: ", font_family=font_family, size_half_pts=22, bold=True, color="444444")
                + _w_run(author_name.strip(), font_family=font_family, size_half_pts=22, color="444444"),
                jc="right",
                space_after=200,
                bidi=True,
            )
        )

    for raw_line in (tokenized_body or "").splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            paragraphs.append(_w_paragraph("", jc="right", space_after=80, bidi=True))
            continue
        runs: List[str] = []
        last = 0
        for m in _FN_TOKEN_RE.finditer(line):
            seg = line[last:m.start()]
            if seg:
                runs.append(_w_run(seg, font_family=font_family, size_half_pts=26))
            runs.append(_w_footnote_ref_run(int(m.group(1)), font_family=font_family))
            last = m.end()
        tail = line[last:]
        if tail:
            runs.append(_w_run(tail, font_family=font_family, size_half_pts=26))
        paragraphs.append(_w_paragraph("".join(runs), jc="right", space_after=120, bidi=True))

    sect_pr = (
        "<w:sectPr>"
        '<w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720"/>'
        "<w:bidi/>"
        "</w:sectPr>"
    )

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<w:body>"
        + "".join(paragraphs)
        + sect_pr
        + "</w:body></w:document>"
    )


def export_to_docx(
    title: str,
    author_name: str,
    body_text: str,
    haaros_list: Optional[List[Dict[str, Any]]] = None,
    out_path: str | Path = "",
    font_family: str = DEFAULT_HEBREW_FONT,
) -> Path:
    """Export an RTL Hebrew Microsoft Word (.docx) with real bottom-of-page footnotes XML.

    Creates a valid OOXML ZIP archive containing word/document.xml, word/styles.xml,
    and word/footnotes.xml (when any inline or extra Ha'aros/Marei Mekomos exist).
    """
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tokenized_body, haaros = extract_inline_haaros(body_text, extra_haaros=haaros_list)
    has_footnotes = len(haaros) > 0

    with zipfile.ZipFile(str(dest), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _build_content_types_xml(has_footnotes))
        zf.writestr("_rels/.rels", _build_root_rels_xml())
        zf.writestr("word/_rels/document.xml.rels", _build_document_rels_xml(has_footnotes))
        zf.writestr("word/styles.xml", _build_styles_xml(font_family=font_family))
        zf.writestr(
            "word/document.xml",
            _build_document_xml(title, author_name, tokenized_body, font_family=font_family),
        )
        if has_footnotes:
            zf.writestr("word/footnotes.xml", _build_footnotes_xml(haaros, font_family=font_family))

    return dest
