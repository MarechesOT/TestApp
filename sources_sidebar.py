"""AI Smart Torah Sources Sidebar with Sefaria-style Meforshim (Commentaries) Panel.

Features:
- Accepts exact Hebrew/English references (including direct Meforshim like
  "Rashi on Berakhot 2a" or "Tosafot on Shabbat 21b") OR natural-language questions
- Uses Gemini/Groq AI to resolve vague descriptions into ranked Sefaria refs + local terms
- Fast in-memory + SQLite caching (data/source_bank.db -> sefaria_cache)
- Concurrent fetching (ThreadPoolExecutor) for snappy responsiveness
- Displays the FULL quote + "Show More / Next" button
- Sefaria-style "Meforshim ▾" button on every Sefaria card fetches linked commentaries
  via GET https://www.sefaria.org/api/links/<ref>, grouped by commentator with count
  badges (Rashi, Tosafot, Maharsha, Ramban, etc. prioritized first), full Hebrew text,
  and one-click Paste Quote / Insert as Ha'ara buttons.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QFormLayout,
    QHeaderView,
    QMessageBox,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ai_client import resolve_torah_question_to_refs
from db import (
    clear_sefaria_cache_for_key,
    delete_source_alias,
    get_cached_sefaria,
    get_next_chunk_for_book,
    list_cached_sefaria_titles,
    list_source_aliases,
    list_source_bank_titles,
    load_config,
    normalize_source_alias_key,
    resolve_source_alias,
    save_cached_sefaria,
    save_config,
    search_source_bank,
    upsert_source_alias,
)

_MEM_SEFARIA_CACHE: Dict[str, Dict] = {}
_MEM_LINKS_CACHE: Dict[str, Dict[str, List[Dict]]] = {}
_MEM_NEGATIVE_SEFARIA_CACHE: set = set()

_HEBREW_TO_LATIN_KEYS = {
    "א": "t", "ב": "c", "ג": "d", "ד": "s", "ה": "v", "ו": "u",
    "ז": "z", "ח": "j", "ט": "y", "י": "h", "כ": "f", "ך": "l",
    "ל": "k", "מ": "n", "ם": "o", "נ": "b", "ן": "i", "ס": "x",
    "ע": "g", "פ": "p", "ף": ";", "צ": "m", "ץ": ".", "ק": "e",
    "ר": "r", "ש": "a", "ת": ",",
}
_LATIN_TO_HEBREW_KEYS = {value: key for key, value in _HEBREW_TO_LATIN_KEYS.items()}


def convert_hebrew_keyboard_candidate(query: str) -> str:
    """Return the QWERTY-key sequence behind text typed with the Hebrew layout active."""
    return "".join(_HEBREW_TO_LATIN_KEYS.get(char, char) for char in query)


def convert_latin_keyboard_candidate(query: str) -> str:
    """Return the Hebrew-key sequence behind text typed with the English layout active."""
    return "".join(_LATIN_TO_HEBREW_KEYS.get(char.lower(), char) for char in query)


def _resolve_alias_with_tail(query: str) -> Tuple[Optional[Dict[str, Any]], str]:
    hit = resolve_source_alias(query)
    if hit:
        return hit, ""
    words = query.split()
    for split_at in range(len(words) - 1, 0, -1):
        hit = resolve_source_alias(" ".join(words[:split_at]))
        if hit:
            return hit, " ".join(words[split_at:])
    return None, ""


def invalidate_source_lookup_cache(keys: Optional[List[str]] = None) -> None:
    """Clear in-memory positive/negative lookup caches and affected SQLite cache rows."""
    if not keys:
        _MEM_SEFARIA_CACHE.clear()
        _MEM_LINKS_CACHE.clear()
        _MEM_NEGATIVE_SEFARIA_CACHE.clear()
        return

    norm_targets = {str(k or "").strip().lower() for k in keys if str(k or "").strip()}
    for t in list(norm_targets):
        nt = normalize_source_alias_key(t)
        if nt:
            norm_targets.add(nt)

    for k in list(_MEM_NEGATIVE_SEFARIA_CACHE):
        if k in norm_targets or any(t and t in k for t in norm_targets):
            _MEM_NEGATIVE_SEFARIA_CACHE.discard(k)
    for k in list(_MEM_SEFARIA_CACHE.keys()):
        if k in norm_targets or any(t and t in k for t in norm_targets):
            _MEM_SEFARIA_CACHE.pop(k, None)
    for k in list(_MEM_LINKS_CACHE.keys()):
        if any(t and t in k for t in norm_targets):
            _MEM_LINKS_CACHE.pop(k, None)
    for t in norm_targets:
        if t:
            try:
                clear_sefaria_cache_for_key(t)
            except Exception:
                pass


def resolve_source_query_candidates(
    query: str,
    known_titles: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Resolve a user source query via:
      1. User-editable source_aliases (handles nikud/punct/Hebrew prefixes like בתניא, תניא,)
      2. Fallback substring/partial-title matching against local bank, cached Sefaria,
         and provided known_titles.
    Returns dict with keys: alias_hit, local_queries, sefaria_queries, matched_titles.
    """
    raw = (query or "").strip()
    local_queries: List[str] = []
    sefaria_queries: List[str] = []
    matched_titles: List[str] = []
    alias_hit = None

    if not raw:
        return {
            "alias_hit": None,
            "local_queries": [],
            "sefaria_queries": [],
            "matched_titles": [],
        }

    # 1. Exact/prefix alias match on the original query first.
    alias_hit, tail = _resolve_alias_with_tail(raw)

    # Only use a keyboard-layout conversion when it resolves to an explicit alias
    # or a full known title. Never send a converted guess to Sefaria as a reference.
    title_pool: List[str] = []
    if not alias_hit:
        title_pool = list(known_titles) if known_titles is not None else []
        if known_titles is None:
            title_pool.extend(list_source_bank_titles())
            title_pool.extend(title for _ref, title in list_cached_sefaria_titles())
            title_pool.extend(
                str(row.get("full_title") or "").strip()
                for row in list_source_aliases()
                if str(row.get("full_title") or "").strip()
            )

    if not alias_hit:
        converted_queries = []
        if re.search(r"[\u0590-\u05FF]", raw):
            converted_queries.append(convert_hebrew_keyboard_candidate(raw))
        elif re.search(r"[A-Za-z]", raw):
            converted_queries.append(convert_latin_keyboard_candidate(raw))
        for converted in converted_queries:
            hit, converted_tail = _resolve_alias_with_tail(converted)
            if hit:
                alias_hit = hit
                tail = converted_tail
                break
            converted_norm = normalize_source_alias_key(converted)
            for title in title_pool:
                title_clean = str(title or "").strip()
                title_norm = normalize_source_alias_key(title_clean)
                if title_norm and (
                    converted_norm == title_norm
                    or converted_norm.startswith(title_norm + " ")
                ):
                    alias_hit = {
                        "alias": raw,
                        "full_title": title_clean,
                        "sefaria_ref": "",
                    }
                    if converted_norm != title_norm:
                        converted_words = converted.split()
                        for split_at in range(1, len(converted_words) + 1):
                            if normalize_source_alias_key(
                                " ".join(converted_words[:split_at])
                            ) == title_norm:
                                tail = " ".join(converted_words[split_at:])
                                break
                    break
            if alias_hit:
                break

    if alias_hit:
        full_title = str(alias_hit.get("full_title") or "").strip()
        sef_ref = str(alias_hit.get("sefaria_ref") or "").strip()
        if full_title:
            local_queries.append(f"{full_title} {tail}".strip() if tail else full_title)
            matched_titles.append(full_title)
        if sef_ref:
            sefaria_queries.append(f"{sef_ref} {tail}".strip() if tail else sef_ref)
        elif full_title:
            sefaria_queries.append(f"{full_title} {tail}".strip() if tail else full_title)

    # 2. Fallback substring/partial-title matching against known/local/cached titles
    q_norm = normalize_source_alias_key(raw)
    q_base = q_norm
    if len(q_base) >= 3 and q_base[0] in ("ב", "ה", "ו", "ל", "מ", "ש", "כ"):
        q_base = q_base[1:]

    candidate_titles = title_pool

    seen_norm = {normalize_source_alias_key(x) for x in matched_titles}
    if len(q_base) >= 3:
        for title in candidate_titles:
            t_clean = (title or "").strip()
            if not t_clean:
                continue
            t_norm = normalize_source_alias_key(t_clean)
            if t_norm in seen_norm:
                continue
            title_words = t_norm.split()
            if (
                q_norm == t_norm
                or t_norm.startswith(q_norm + " ")
                or any(word.startswith(q_base) for word in title_words)
            ):
                seen_norm.add(t_norm)
                matched_titles.append(t_clean)
                local_queries.append(t_clean)
                if len(matched_titles) >= 5:
                    break

    # Always keep the original query as fallback too
    local_queries.append(raw)
    sefaria_queries.append(raw)

    return {
        "alias_hit": alias_hit,
        "local_queries": list(dict.fromkeys(local_queries)),
        "sefaria_queries": list(dict.fromkeys(sefaria_queries)),
        "matched_titles": matched_titles,
    }

KNOWN_MEFORSHIM = (
    "Rashi",
    "Tosafot",
    "Maharsha",
    "Ramban",
    "Rashba",
    "Ritva",
    "Ran",
    "Rosh",
    "Rif",
    "Meiri",
    "Magen Avraham",
    "Turei Zahav",
    "Taz",
    "Siftei Kohen",
    "Shach",
    "Mishnah Berurah",
    "Be'er Hetev",
    "Ba'er Heitev",
    "Beit Yosef",
    "Bayit Chadash",
    "Pithei Teshuvah",
    "Rema",
    "Biur Halacha",
    "Sha'arei Teshuvah",
    "Pri Megadim",
    "Eliyahu Rabbah",
    "Aruch HaShulchan",
    "Ibn Ezra",
    "Sforno",
    "Radak",
    "Kesef Mishneh",
    "Maggid Mishneh",
    "Raavad",
    "Or HaChaim",
    "Kli Yakar",
    "Baal HaTurim",
    "Chizkuni",
)

MEFORSHIM_PRIORITY = {name.lower(): idx for idx, name in enumerate(KNOWN_MEFORSHIM)}

ENGLISH_REF_PATTERNS = [
    r"\b(?:Rashi|Tosafot|Tosfos|Maharsha|Ramban|Ibn Ezra|Sforno|Radak|Kesef Mishneh|Maggid Mishneh|Raavad|Shach|Taz|Ran|Ritva|Rashba|Meiri)\s+on\s+[A-Za-z' ]+\s+\d+(?:[ab]|[:.]\d+)?\b",
    r"\b(?:Berachos|Berakhot|Shabbos|Shabbat|Eruvin|Pesachim|Yoma|Sukkah|Beitzah|"
    r"Rosh Hashanah|Taanis|Taanit|Megillah|Moed Katan|Chagigah|Yevamos|Kesubos|"
    r"Nedarim|Nazir|Sotah|Gittin|Kiddushin|Bava Kamma|Bava Metzia|Bava Basra|"
    r"Sanhedrin|Makkos|Shevuos|Avodah Zarah|Horayos|Zevachim|Menachos|Chullin|"
    r"Bechoros|Arachin|Temurah|Kerisos|Meilah|Niddah)\s+\d+[ab]?\b",
    r"\b(?:Genesis|Bereishis|Exodus|Shemos|Leviticus|Vayikra|Numbers|Bamidbar|"
    r"Deuteronomy|Devarim|Psalms|Tehillim|Proverbs|Mishlei)\s+\d+[:.]\d+\b",
    r"\b(?:Tanya|Likutei Amarim)\s+(?:Chapter\s+|Ch\.?\s*)?\d+\b",
    r"\bRambam[, ]+[A-Za-z' ]+\s+\d+[:.]\d+\b",
    r"\bShulchan Aruch[, ]+(?:Orach Chayim|Yoreh Deah|Even HaEzer|Choshen Mishpat)\s+\d+[:.]\d+\b",
    r"\bLikutei Sichos\s+(?:Vol\.?\s*)?\d+\b",
]

HEBREW_REF_PATTERNS = [
    r"(?:רש\"י|תוספות|מהרש\"א|רמב\"ן|אבן עזרא|ספורנו|רד\"ק|כסף משנה|מגיד משנה|ראב\"ד|ש\"ך|ט\"ז)\s+על\s+[\u0590-\u05FF\"' ]{3,20}\s+[א-ת\"'0-9]{1,4}(?:[, ]+[אב]\"?[.]?)?",
    r"(?:ברכות|שבת|עירובין|פסחים|יומא|סוכה|ביצה|ראש השנה|תענית|מגילה|מועד קטן|"
    r"חגיגה|יבמות|כתובות|נדרים|נזיר|סוטה|גיטין|קידושין|בבא קמא|בבא מציעא|בבא בתרא|"
    r"סנהדרין|מכות|שבועות|עבודה זרה|הוריות|זבחים|מנחות|חולין|בכורות|ערכין|תמורה|כריתות|"
    r"נדה)\s+[א-ת\"']{1,4}(?:[, ]+[אב]\"?[.]?)?",
    r"(?:תניא|ליקוטי אמרים|שער היחוד והאמונה|אגרת התשובה|אגרת הקודש)\s+(?:פ(?:רק)?[\"']?\s*)?[א-ת\"']{1,4}",
    r"(?:לקוטי שיחות|לקו\"ש|תורה אור|לקוטי תורה|דרך מצותיך|אגרות קודש|היום יום)\s+[\u0590-\u05FF\"'0-9]{1,8}",
    r"(?:רמב\"ם|משנה תורה)\s+[\u0590-\u05FF\"' ]{3,25}",
    r"(?:שולחן ערוך|שו\"ע|או\"ח|יו\"ד|אה\"ע|חו\"מ)\s+(?:סי(?:מן)?[\"']?\s*)?[א-ת\"'0-9]{1,5}",
    r"(?:בראשית|שמות|ויקרא|במדבר|דברים|תהלים|משלי)\s+[א-ת\"'0-9]{1,4}[:., ]+[א-ת\"'0-9]{1,4}",
]

COMPILED_REFS = [re.compile(p, flags=re.IGNORECASE) for p in ENGLISH_REF_PATTERNS + HEBREW_REF_PATTERNS]

SEFARIA_NORMALIZE = {
    "Tosfos": "Tosafot",
    "Berachos": "Berakhot",
    "Shabbos": "Shabbat",
    "Taanis": "Taanit",
    "Yevamos": "Yevamot",
    "Kesubos": "Ketubot",
    "Bava Basra": "Bava Batra",
    "Makkos": "Makkot",
    "Shevuos": "Shevuot",
    "Horayos": "Horayot",
    "Menachos": "Menachot",
    "Bechoros": "Bekhorot",
    "Kerisos": "Keritot",
    "Bereishis": "Genesis",
    "Shemos": "Exodus",
    "Vayikra": "Leviticus",
    "Bamidbar": "Numbers",
    "Devarim": "Deuteronomy",
    "Tehillim": "Psalms",
    "Mishlei": "Proverbs",
}


BARE_SEFER_NAMES = {
    "genesis", "bereishis", "exodus", "shemos", "leviticus", "vayikra",
    "numbers", "bamidbar", "deuteronomy", "devarim", "psalms", "tehillim",
    "proverbs", "mishlei", "berachos", "berakhot", "shabbos", "shabbat",
    "eruvin", "pesachim", "yoma", "sukkah", "beitzah", "rosh hashanah",
    "taanis", "taanit", "megillah", "moed katan", "chagigah", "yevamos",
    "kesubos", "nedarim", "nazir", "sotah", "gittin", "kiddushin",
    "bava kamma", "bava metzia", "bava basra", "sanhedrin", "makkos",
    "shevuos", "avodah zarah", "horayos", "zevachim", "menachos", "chullin",
    "bechoros", "arachin", "temurah", "kerisos", "meilah", "niddah",
    "tanya", "rambam", "shulchan aruch", "likutei sichos", "torah ohr",
    "likutei torah", "igros kodesh", "hayom yom", "derech mitzvosecha",
    "בראשית", "שמות", "ויקרא", "במדבר", "דברים", "תהלים", "תהילים", "משלי",
    "ברכות", "שבת", "עירובין", "פסחים", "יומא", "סוכה", "ביצה", "ראש השנה",
    "תענית", "מגילה", "מועד קטן", "חגיגה", "יבמות", "כתובות", "נדרים", "נזיר",
    "סוטה", "גיטין", "קידושין", "בבא קמא", "בבא מציעא", "בבא בתרא",
    "סנהדרין", "מכות", "שבועות", "עבודה זרה", "הוריות", "זבחים", "מנחות",
    "חולין", "בכורות", "ערכין", "תמורה", "כריתות", "מעילה", "נדה",
    "תניא", 'רמב"ם', "משנה תורה", "שולחן ערוך", 'שו"ע', "לקוטי שיחות",
    "תורה אור", "לקוטי תורה", "אגרות קודש", "היום יום", "דרך מצותיך",
}

MAX_SNIPPET_CHARS = 500
MAX_SNIPPET_LINES = 3


def is_bare_sefer_ref(ref: str) -> bool:
    """Return True if ref is only a whole-book/sefer name with no perek, daf, or pasuk number."""
    cleaned = " ".join(ref.strip().split()).strip(".,;:()\"'")
    if not cleaned:
        return True
    # Any digit usually indicates chapter/verse/daf/vol
    if re.search(r"\d", cleaned):
        return False
    low = cleaned.lower()
    if low in BARE_SEFER_NAMES:
        return True
    # Single Hebrew word without a numeric/daf suffix is almost always a bare sefer name
    tokens = cleaned.split()
    if len(tokens) == 1 and re.match(r'^[\u0590-\u05FF"\']+$', tokens[0]):
        return True
    return False


def truncate_sefaria_snippet(text: str, max_chars: int = MAX_SNIPPET_CHARS, max_lines: int = MAX_SNIPPET_LINES):
    """Return (compact_snippet, was_truncated) capped to ~2-3 lines / ~500 chars."""
    clean = text.strip()
    if not clean:
        return "", False
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    truncated = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    snippet = "\n".join(lines)
    if len(snippet) > max_chars:
        cut = snippet.rfind(" ", 0, max_chars)
        snippet = snippet[: cut if cut > max_chars // 2 else max_chars].rstrip()
        truncated = True
    if truncated:
        snippet = snippet.rstrip(".,;: ") + " ..."
    return snippet, truncated



HEBREW_GEMATRIA_VALUES = {
    "א": 1, "ב": 2, "ג": 3, "ד": 4, "ה": 5, "ו": 6, "ז": 7, "ח": 8, "ט": 9,
    "י": 10, "כ": 20, "ך": 20, "ל": 30, "מ": 40, "ם": 40, "נ": 50, "ן": 50,
    "ס": 60, "ע": 70, "פ": 80, "ף": 80, "צ": 90, "ץ": 90,
    "ק": 100, "ר": 200, "ש": 300, "ת": 400,
}

HEBREW_BOOK_TO_SEFARIA = {
    # Bavli
    "ברכות": "Berakhot", "שבת": "Shabbat", "עירובין": "Eruvin", "פסחים": "Pesachim",
    "יומא": "Yoma", "סוכה": "Sukkah", "ביצה": "Beitzah", "ראש השנה": "Rosh Hashanah",
    "תענית": "Taanit", "מגילה": "Megillah", "מועד קטן": "Moed Katan", "חגיגה": "Chagigah",
    "יבמות": "Yevamot", "כתובות": "Ketubot", "נדרים": "Nedarim", "נזיר": "Nazir",
    "סוטה": "Sotah", "גיטין": "Gittin", "קידושין": "Kiddushin",
    "בבא קמא": "Bava Kamma", "בבא מציעא": "Bava Metzia", "בבא בתרא": "Bava Batra",
    "סנהדרין": "Sanhedrin", "מכות": "Makkot", "שבועות": "Shevuot",
    "עבודה זרה": "Avodah Zarah", "הוריות": "Horayot", "זבחים": "Zevachim",
    "מנחות": "Menachot", "חולין": "Chullin", "בכורות": "Bekhorot", "ערכין": "Arakhin",
    "תמורה": "Temurah", "כריתות": "Keritot", "מעילה": "Meilah", "נדה": "Niddah",
    # Tanach
    "בראשית": "Genesis", "שמות": "Exodus", "ויקרא": "Leviticus",
    "במדבר": "Numbers", "דברים": "Deuteronomy", "תהלים": "Psalms", "תהילים": "Psalms",
    "משלי": "Proverbs",
}

# Ordered longest-first so multi-word prefixes (e.g. תוספות רי"ד) win over shorter ones.
HEBREW_COMMENTATOR_PREFIXES = [
    ("תוספות רי\"ד", "Tosafot Rid", "on"),
    ("תוספות רי׳ד", "Tosafot Rid", "on"),
    ("תוספות ריד", "Tosafot Rid", "on"),
    ("תוס׳ רי\"ד", "Tosafot Rid", "on"),
    ("רי\"ד", "Tosafot Rid", "on"),
    ("ריד", "Tosafot Rid", "on"),
    ("הרשב\"א", "Rashba", "on"),
    ("הרשבא", "Rashba", "on"),
    ("רשב\"א", "Rashba", "on"),
    ("רשבא", "Rashba", "on"),
    ("הריטב\"א", "Ritva", "on"),
    ("הריטבא", "Ritva", "on"),
    ("ריטב\"א", "Ritva", "on"),
    ("ריטבא", "Ritva", "on"),
    ("הרא\"ש", "Rosh", "on"),
    ("הראש", "Rosh", "on"),
    ("רא\"ש", "Rosh", "on"),
    ("ראש", "Rosh", "on"),
    ("הרמב\"ן", "Ramban", "on"),
    ("הרמבן", "Ramban", "on"),
    ("רמב\"ן", "Ramban", "on"),
    ("רמבן", "Ramban", "on"),
    ("הרמב\"ם", "Mishneh Torah", ","),
    ("הרמבם", "Mishneh Torah", ","),
    ("רמב\"ם", "Mishneh Torah", ","),
    ("רמבם", "Mishneh Torah", ","),
    ("מהרש\"א", "Maharsha", "on"),
    ("מהרשא", "Maharsha", "on"),
    ("המאירי", "Meiri", "on"),
    ("מאירי", "Meiri", "on"),
    ("תוספות", "Tosafot", "on"),
    ("תוספת", "Tosafot", "on"),
    ("תוס׳", "Tosafot", "on"),
    ("תוס'", "Tosafot", "on"),
    ("הרי\"ף", "Rif", ""),
    ("הריף", "Rif", ""),
    ("רי\"ף", "Rif", ""),
    ("ריף", "Rif", ""),
    ("הר\"ן", "Ran", "on"),
    ("הרן", "Ran", "on"),
    ("ר\"ן", "Ran", "on"),
    ("רן", "Ran", "on"),
    ("רש\"י", "Rashi", "on"),
    ("רשי", "Rashi", "on"),
]

_AUTHOR_ALT = "|".join(re.escape(k) for k, _, _ in HEBREW_COMMENTATOR_PREFIXES)
_BOOK_ALT = "|".join(re.escape(k) for k in sorted(HEBREW_BOOK_TO_SEFARIA.keys(), key=len, reverse=True))

COMPOUND_HEBREW_REF_RE = re.compile(
    rf"(?<![\u0590-\u05FF])(?P<author>{_AUTHOR_ALT})\s*(?:\((?P<paren>[^()\n]{{3,80}})\)|על\s+(?P<on_body>[\u0590-\u05FF\"'׳״0-9:, ]{{3,60}})|(?P<inline_body>(?:{_BOOK_ALT})\s+(?:פרק|פ['׳]?|דף|סימן|סי['׳]?|סעיף|סע['׳]?|הלכה|הל['׳]?|פסוק|אות|[א-ת\"'׳״0-9])[^.,;\n]{{0,45}}))"
)


def hebrew_gematria_to_int(raw: str) -> Optional[int]:
    """Convert Hebrew gematria (e.g., 'ד', 'י\"א', 'כ״ד', 'ק\"ל') or ASCII digits to int."""
    if not raw:
        return None
    cleaned = raw.strip().replace('"', "").replace("'", "").replace("״", "").replace("׳", "")
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)
    total = 0
    for ch in cleaned:
        val = HEBREW_GEMATRIA_VALUES.get(ch)
        if val is None:
            return None
        total += val
    return total if total > 0 else None


def _match_commentator_prefix(author_raw: str):
    norm = author_raw.strip().replace("״", '"').replace("׳", "'")
    for key, sef_name, joiner in HEBREW_COMMENTATOR_PREFIXES:
        if norm == key:
            return sef_name, joiner
    return None, None


def parse_hebrew_compound_ref(raw_ref: str) -> Optional[str]:
    """Parse compound Rishonim/Poskim/Meforshim citations with parenthetical or inline locations.

    Example: 'הראש (פסחים פרק ד סעיף ג)' -> 'Rosh on Pesachim 4:3'
             'הרא"ש (ברכות פרק א סימן ב)' -> 'Rosh on Berakhot 1:2'
             'תוספות (שבת דף כא ע"ב)' -> 'Tosafot on Shabbat 21b'
    """
    m = COMPOUND_HEBREW_REF_RE.search(raw_ref.strip())
    if not m:
        return None
    author_raw = m.group("author")
    body = (m.group("paren") or m.group("on_body") or m.group("inline_body") or "").strip()
    sef_author, joiner = _match_commentator_prefix(author_raw)
    if not sef_author or not body:
        return None

    # Find canonical English book/masechet name inside body
    en_book = ""
    for heb_book in sorted(HEBREW_BOOK_TO_SEFARIA.keys(), key=len, reverse=True):
        if heb_book in body:
            en_book = HEBREW_BOOK_TO_SEFARIA[heb_book]
            break
    if not en_book:
        # Preserve original Hebrew section text if it's e.g. Rambam hilchot name
        if sef_author == "Mishneh Torah":
            en_book = re.sub(r"\b(?:פרק|סימן|סי['׳]?|סעיף|סע['׳]?|הלכה|הל['׳]?|אות)\b.*$", "", body).strip(" ,:-")
        if not en_book:
            return None

    # Extract daf + amud if present (e.g. דף כא ע"ב)
    daf_m = re.search(r"דף\s+([א-ת\"'׳״0-9]{1,5})(?:\s+(?:ע\s*[\"׳']?\s*([אב])|([אב])\b))?", body)
    if daf_m:
        daf_num = hebrew_gematria_to_int(daf_m.group(1))
        if daf_num is not None:
            amud_he = daf_m.group(2) or daf_m.group(3) or "א"
            amud = "b" if amud_he == "ב" else "a"
            loc = f"{daf_num}{amud}"
            if joiner == ",":
                return f"{sef_author}, {en_book} {loc}"
            return f"{sef_author} {joiner} {en_book} {loc}".replace("  ", " ").strip()

    # Extract perek / siman / seif / halacha / pasuk / ot
    perek_m = re.search(r'(?:פרק\s+|פ\s*["״׳\']\s*|פ[\'׳]?\s+)([א-ת0-9]{1,4})', body)
    sub_m = re.search(r'(?:(?:סימן|סעיף|הלכה|פסוק|אות)\s+|(?:סי|סע|הל|או|ס|ה)\s*["״׳\']\s*|(?:סי|סע|הל|או)[\'׳]?\s+)([א-ת0-9]{1,4})', body)

    parts: List[str] = []
    if perek_m:
        pv = hebrew_gematria_to_int(perek_m.group(1))
        if pv is not None:
            parts.append(str(pv))
    if sub_m:
        sv = hebrew_gematria_to_int(sub_m.group(1))
        if sv is not None:
            parts.append(str(sv))

    loc = ":".join(parts)
    if joiner == ",":
        return f"{sef_author}, {en_book} {loc}".strip()
    prefix = f"{sef_author} {joiner} {en_book}" if joiner else f"{sef_author} {en_book}"
    return f"{prefix} {loc}".strip()


def detect_torah_references(text: str, max_refs: int = 8) -> List[str]:
    found: List[str] = []
    seen = set()
    occupied_spans: List[tuple] = []

    def _overlaps(start: int, end: int) -> bool:
        for s, e in occupied_spans:
            if start < e and end > s:
                return True
        return False

    # Pass 1: Compound Rishonim/Poskim/Meforshim citations (e.g. 'הראש (פסחים פרק ד סעיף ג)')
    for match in COMPOUND_HEBREW_REF_RE.finditer(text):
        raw_span = " ".join(match.group(0).split()).strip(".,;:")
        if raw_span and parse_hebrew_compound_ref(raw_span):
            occupied_spans.append((match.start(), match.end()))
            if raw_span not in seen:
                seen.add(raw_span)
                found.append(raw_span)
                if len(found) >= max_refs:
                    return found

    # Pass 2: Standard English & Hebrew patterns, skipping any span inside a compound citation
    for regex in COMPILED_REFS:
        for match in regex.finditer(text):
            if _overlaps(match.start(), match.end()):
                continue
            ref = " ".join(match.group(0).split()).strip(".,;:()")
            if ref and ref not in seen and not is_bare_sefer_ref(ref):
                seen.add(ref)
                found.append(ref)
                if len(found) >= max_refs:
                    return found
    return found




def expand_roshei_teivos_in_query(query: str) -> str:
    """Expand saved Roshei Teivos (e.g., לקו"ש -> ליקוטי שיחות) for search & lookup."""
    q = (query or "").strip()
    if not q:
        return q
    try:
        from db import list_roshei_teivos
        rows = list_roshei_teivos()
    except Exception:
        return q
    out = q
    norm_q = q.replace("״", '"').replace("׳", "'")
    for r in sorted(rows, key=lambda x: len(x.get("abbr", "")), reverse=True):
        abbr = str(r.get("abbr", "") or "").strip()
        exp = str(r.get("expansion_he", "") or r.get("expansion_en", "") or "").strip()
        if abbr and exp and abbr in norm_q and r.get("category") in ("chabad", "halacha", "general"):
            out = out.replace(abbr, exp)
            out = out.replace(abbr.replace('"', "״").replace("'", "׳"), exp)
    return out


def step_torah_ref(ref: str, delta: int = 1) -> Optional[str]:
    """Step a Sefaria/Torah reference by a SINGLE unit:

    - Gemara Bavli (`Masechet Na` / `Nb`): steps by **amud**
      e.g. `Berakhot 2a` +1 -> `Berakhot 2b`, `Berakhot 2b` +1 -> `Berakhot 3a`,
           `Berakhot 3a` -1 -> `Berakhot 2b`.
    - Tanach / Mishnah / Halacha / Rambam / Shulchan Aruch / Commentary (`Book C:V`):
      steps by **V** (single pasuk / mishnah / halacha / seif)
      e.g. `Genesis 1:1` +1 -> `Genesis 1:2`,
           `Rosh on Pesachim 4:3` +1 -> `Rosh on Pesachim 4:4`.
    """
    clean = (ref or "").strip()
    if not clean or delta == 0:
        return None
    norm = _normalize_ref(clean) if "_normalize_ref" in globals() else clean

    # 1. Gemara Bavli amud: e.g., "Berakhot 2a" or "Rashi on Shabbat 21b"
    amud_m = re.match(r"^(.*?\s)(\d+)([ab])$", norm, flags=re.IGNORECASE)
    if amud_m:
        prefix = amud_m.group(1)
        daf = int(amud_m.group(2))
        amud = amud_m.group(3).lower()
        idx = daf * 2 + (1 if amud == "b" else 0) + int(delta)
        if idx < 4:  # Minimum Gemara daf is 2a
            idx = 4
        new_daf = idx // 2
        new_amud = "b" if (idx % 2 == 1) else "a"
        return f"{prefix}{new_daf}{new_amud}"

    # 2. Chapter:Verse / Perek:Seif / Halacha: e.g., "Genesis 1:1", "Rosh on Pesachim 4:3"
    cv_m = re.match(r"^(.*?\s)(\d+):(\d+)$", norm)
    if cv_m:
        prefix = cv_m.group(1)
        chap = int(cv_m.group(2))
        verse = int(cv_m.group(3)) + int(delta)
        if verse < 1:
            if chap > 1:
                chap -= 1
                verse = 1
            else:
                verse = 1
        return f"{prefix}{chap}:{verse}"

    # 3. Single integer ref (e.g. "Genesis 1" -> "Genesis 1:2" on +1)
    ch_m = re.match(r"^(.*?\s)(\d+)$", norm)
    if ch_m:
        prefix = ch_m.group(1)
        num = int(ch_m.group(2))
        if delta > 0:
            return f"{prefix}{num}:{1 + int(delta)}"
        return f"{prefix}{max(1, num + int(delta))}"

    return None


def step_ref_labels(ref: str) -> tuple:
    """Return context-aware (prev_label, next_label) for a Torah reference."""
    clean = (ref or "").strip()
    norm = _normalize_ref(clean) if "_normalize_ref" in globals() else clean
    if re.match(r"^.*?\s\d+[ab]$", norm, flags=re.IGNORECASE):
        return ("◀ Prev Amud", "Next Amud ▶")
    low = norm.lower()
    if any(k in low for k in ("on ", "shulchan", "mishneh torah", "rambam", "rosh", "rif", "tur", "aruch")):
        return ("◀ Prev Halacha/Seif", "Next Halacha/Seif ▶")
    if re.match(r"^.*?\s\d+:\d+$", norm):
        return ("◀ Prev Pasuk", "Next Pasuk ▶")
    return ("◀ Prev", "Next ▶")


def filter_dismissed_refs(refs: List[str], dismissed: set) -> List[str]:
    """Return refs excluding any already dismissed for the current document (case-insensitive)."""
    norm_dismissed = {str(d).strip().lower() for d in dismissed if str(d).strip()}
    return [r for r in refs if r.strip().lower() not in norm_dismissed]



# ---------------------------------------------------------------------------
# v19 Unified Structured Citation Parser & Gematria Engine
# ---------------------------------------------------------------------------

_GEMATRIA_MAP = {
    "א": 1, "ב": 2, "ג": 3, "ד": 4, "ה": 5, "ו": 6, "ז": 7, "ח": 8, "ט": 9,
    "י": 10, "כ": 20, "ך": 20, "ל": 30, "מ": 40, "ם": 40, "נ": 50, "ן": 50,
    "ס": 60, "ע": 70, "פ": 80, "ף": 80, "צ": 90, "ץ": 90,
    "ק": 100, "ר": 200, "ש": 300, "ת": 400,
}

_INT_TO_HE_HUNDREDS = [(400, "ת"), (300, "ש"), (200, "ר"), (100, "ק")]
_INT_TO_HE_TENS = [(90, "צ"), (80, "פ"), (70, "ע"), (60, "ס"), (50, "נ"), (40, "מ"), (30, "ל"), (20, "כ"), (10, "י")]
_INT_TO_HE_ONES = [(9, "ט"), (8, "ח"), (7, "ז"), (6, "ו"), (5, "ה"), (4, "ד"), (3, "ג"), (2, "ב"), (1, "א")]


def _normalize_citation_input(raw: str) -> str:
    """Strip nekudos, standardize gershayim/geresh, and normalize punctuation."""
    if not raw:
        return ""
    s = raw.replace("\u05BE", " ")
    s = re.sub(r"[\u0591-\u05BD\u05BF-\u05C7]", "", s)
    s = re.sub(r'[״“”„«»]', '"', s)
    s = re.sub(r"[׳‘’]", "'", s)
    s = s.replace("''", '"')
    s = re.sub(r"[ 	]+", " ", s).strip()
    return s


def hebrew_to_int(raw: str) -> Optional[int]:
    """Convert Hebrew gematria (incl. טו/טז, hundreds, quotes) or Arabic digits to int."""
    if raw is None:
        return None
    s = _normalize_citation_input(str(raw)).strip(" .,;:()[]\"'")
    if not s:
        return None
    if s.isdigit():
        val = int(s)
        return val if val > 0 else None
    clean = s.replace('"', "").replace("'", "").replace(" ", "")
    if not clean:
        return None
    if clean.isdigit():
        val = int(clean)
        return val if val > 0 else None
    total = 0
    for ch in clean:
        val = _GEMATRIA_MAP.get(ch)
        if val is None:
            return None
        total += val
    return total if total > 0 else None


def int_to_hebrew(n: int, add_quotes: bool = True) -> str:
    """Convert positive integer to Hebrew gematria (handles טו=15, טז=16, hundreds)."""
    if n <= 0:
        return ""
    parts: List[str] = []
    rem = int(n)
    while rem >= 400:
        parts.append("ת")
        rem -= 400
    for val, ch in _INT_TO_HE_HUNDREDS:
        if rem >= val:
            parts.append(ch)
            rem -= val
    if rem == 15:
        parts.append("טו")
        rem = 0
    elif rem == 16:
        parts.append("טז")
        rem = 0
    else:
        for val, ch in _INT_TO_HE_TENS:
            if rem >= val:
                parts.append(ch)
                rem -= val
        for val, ch in _INT_TO_HE_ONES:
            if rem >= val:
                parts.append(ch)
                rem -= val
    out = "".join(parts)
    if not add_quotes or not out:
        return out
    if len(out) == 1:
        return out + "'"
    return out[:-1] + '"' + out[-1]


# Complete Shulchan Aruch sections
SA_SECTION_MAP = {
    'או"ח': "Orach Chayim",
    "אוח": "Orach Chayim",
    "אורח חיים": "Orach Chayim",
    'יו"ד': "Yoreh De'ah",
    "יוד": "Yoreh De'ah",
    "יורה דעה": "Yoreh De'ah",
    'אה"ע': "Even HaEzer",
    "אהע": "Even HaEzer",
    'אבה"ע': "Even HaEzer",
    "אבן העזר": "Even HaEzer",
    'חו"מ': "Choshen Mishpat",
    "חומ": "Choshen Mishpat",
    "חושן משפט": "Choshen Mishpat",
}

# Shulchan Aruch Nosei Keilim (prefix, Sefaria book prefix, default section)
SA_NOSEI_KEILIM_MAP = [
    ('מג"א', "Magen Avraham on Shulchan Aruch", "Orach Chayim"),
    ("מגן אברהם", "Magen Avraham on Shulchan Aruch", "Orach Chayim"),
    ('ט"ז', "Turei Zahav on Shulchan Aruch", None),
    ('ש"ך', "Siftei Kohen on Shulchan Aruch", None),
    ('משנ"ב', "Mishnah Berurah", "Orach Chayim"),
    ('מ"ב', "Mishnah Berurah", "Orach Chayim"),
    ("משנה ברורה", "Mishnah Berurah", "Orach Chayim"),
    ('בה"ט', "Be'er Hetev on Shulchan Aruch", None),
    ("באר היטב", "Be'er Hetev on Shulchan Aruch", None),
    ('פת"ש', "Pithei Teshuvah on Shulchan Aruch", None),
    ("פתחי תשובה", "Pithei Teshuvah on Shulchan Aruch", None),
    ('ב"י', "Beit Yosef", None),
    ("בית יוסף", "Beit Yosef", None),
    ('ב"ח', "Bayit Chadash", None),
    ('שוע"ר', "Shulchan Aruch HaRav", "Orach Chayim"),
    ('אדה"ז', "Shulchan Aruch HaRav", "Orach Chayim"),
    ("שולחן ערוך הרב", "Shulchan Aruch HaRav", "Orach Chayim"),
    ('קצה"ח', "Ketzot HaChoshen on Shulchan Aruch", "Choshen Mishpat"),
    ("קצות החושן", "Ketzot HaChoshen on Shulchan Aruch", "Choshen Mishpat"),
    ('ביה"ל', "Biur Halacha", "Orach Chayim"),
    ("ביאור הלכה", "Biur Halacha", "Orach Chayim"),
    ('שע"ת', "Sha'arei Teshuvah on Shulchan Aruch", "Orach Chayim"),
    ("שערי תשובה", "Sha'arei Teshuvah on Shulchan Aruch", "Orach Chayim"),
    ('מט"א', "Mateh Efraim", "Orach Chayim"),
    ('פר"ח', "Pri Chadash on Shulchan Aruch", None),
    ('רמ"א', "Shulchan Aruch", None),
]

# Full Bavli (all 37) + common abbreviations
BAVLI_MAP = {
    "ברכות": "Berakhot", "בר'": "Berakhot", "בר": "Berakhot",
    "שבת": "Shabbat",
    "עירובין": "Eruvin", "עירוב'": "Eruvin",
    "פסחים": "Pesachim", "פס'": "Pesachim",
    "שקלים": "Shekalim",
    "יומא": "Yoma",
    "סוכה": "Sukkah", "סוכ'": "Sukkah",
    "ביצה": "Beitzah",
    "ראש השנה": "Rosh Hashanah", 'ר"ה': "Rosh Hashanah", "רה": "Rosh Hashanah",
    "תענית": "Taanit", "תענ'": "Taanit",
    "מגילה": "Megillah", "מגיל'": "Megillah",
    "מועד קטן": "Moed Katan", 'מו"ק': "Moed Katan", "מוק": "Moed Katan",
    "חגיגה": "Chagigah", "חגיג'": "Chagigah",
    "יבמות": "Yevamot", "יבמ'": "Yevamot",
    "כתובות": "Ketubot", "כתוב'": "Ketubot",
    "נדרים": "Nedarim", "נדר'": "Nedarim",
    "נזיר": "Nazir", "נזי'": "Nazir",
    "סוטה": "Sotah", "סוט'": "Sotah",
    "גיטין": "Gittin", "גיט'": "Gittin",
    "קידושין": "Kiddushin", "קיד'": "Kiddushin",
    "בבא קמא": "Bava Kamma", 'ב"ק': "Bava Kamma", "בק": "Bava Kamma",
    "בבא מציעא": "Bava Metzia", 'ב"מ': "Bava Metzia", "במ": "Bava Metzia",
    "בבא בתרא": "Bava Batra", 'ב"ב': "Bava Batra", "בב": "Bava Batra",
    "סנהדרין": "Sanhedrin", "סנה'": "Sanhedrin", "סנה": "Sanhedrin",
    "מכות": "Makkot", "מכ'": "Makkot",
    "שבועות": "Shevuot", "שבו'": "Shevuot",
    "עבודה זרה": "Avodah Zarah", 'ע"ז': "Avodah Zarah", "עז": "Avodah Zarah",
    "הוריות": "Horayot", "הור'": "Horayot",
    "זבחים": "Zevachim", "זבח'": "Zevachim",
    "מנחות": "Menachot", "מנח'": "Menachot",
    "חולין": "Chullin", "חול'": "Chullin",
    "בכורות": "Bekhorot", "בכור'": "Bekhorot",
    "ערכין": "Arakhin", "ערכ'": "Arakhin",
    "תמורה": "Temurah", "תמור'": "Temurah",
    "כריתות": "Keritot", "כרית'": "Keritot",
    "מעילה": "Meilah", "מעיל'": "Meilah",
    "תמיד": "Tamid",
    "נדה": "Niddah", "נידה": "Niddah",
}

TANACH_MAP = {
    "בראשית": "Genesis", "שמות": "Exodus", "ויקרא": "Leviticus",
    "במדבר": "Numbers", "דברים": "Deuteronomy",
    "יהושע": "Joshua", "שופטים": "Judges",
    "שמואל א": "I Samuel", "שמואל ב": "II Samuel",
    "מלכים א": "I Kings", "מלכים ב": "II Kings",
    "ישעיהו": "Isaiah", "ישעיה": "Isaiah",
    "ירמיהו": "Jeremiah", "ירמיה": "Jeremiah",
    "יחזקאל": "Ezekiel",
    "תהלים": "Psalms", "תהילים": "Psalms",
    "משלי": "Proverbs", "איוב": "Job",
    "שיר השירים": "Song of Songs", 'שה"ש': "Song of Songs",
    "רות": "Ruth", "איכה": "Lamentations", "קהלת": "Ecclesiastes",
    "אסתר": "Esther", "דניאל": "Daniel", "עזרא": "Ezra", "נחמיה": "Nehemiah",
}

RAMBAM_HILCHOS_MAP = {
    "תשובה": "Repentance",
    "מלכים": "Kings and Wars",
    "מלכים ומלחמות": "Kings and Wars",
    "דעות": "Human Dispositions",
    "תלמוד תורה": "Torah Study",
    'ת"ת': "Torah Study",
    "יסודי התורה": "Foundations of the Torah",
    "עבודת כוכבים": "Foreign Worship and Customs of the Nations",
    'ע"ז': "Foreign Worship and Customs of the Nations",
    'עכו"ם': "Foreign Worship and Customs of the Nations",
    "שבת": "Sabbath",
    "תפילין": "Tefillin, Mezuzah and the Torah Scroll",
    "מזוזה": "Tefillin, Mezuzah and the Torah Scroll",
    "ציצית": "Fringes",
    "ברכות": "Blessings",
    "קריאת שמע": "Reading the Shema",
    'ק"ש': "Reading the Shema",
    "תפילה": "Prayer and the Priestly Blessing",
    "תפלה": "Prayer and the Priestly Blessing",
    "שופר": "Shofar, Sukkah and Lulav",
    "סוכה": "Shofar, Sukkah and Lulav",
    "לולב": "Shofar, Sukkah and Lulav",
    "חנוכה": "Scroll of Esther and Hanukkah",
    "מגילה": "Scroll of Esther and Hanukkah",
    "חמץ ומצה": "Leavened and Unleavened Bread",
    "שביתת עשור": "Rest on the Tenth of Tishrei",
    "מאכלות אסורות": "Forbidden Foods",
    "שחיטה": "Ritual Slaughter",
    "אישות": "Marriage",
    "גירושין": "Divorce",
    "איסורי ביאה": "Forbidden Intercourse",
    "רוצח": "Murderer and the Preservation of Life",
    "רוצח ושמירת נפש": "Murderer and the Preservation of Life",
    "סנהדרין": "The Sanhedrin and the Penalties within their Jurisdiction",
    "עדות": "Testimony",
    "ממרים": "Rebels",
    "אבל": "Mourning",
    "בית הבחירה": "The Chosen Temple",
    'בה"ב': "The Chosen Temple",
    "כלי המקדש": "Vessels of the Sanctuary and Those Who Serve Therein",
    "מתנות עניים": "Gifts to the Poor",
    "צדקה": "Gifts to the Poor",
    "מכירה": "Sales",
    "גזילה": "Robbery and Lost Property",
    "נזקי ממון": "Damages to Property",
    "חובל ומזיק": "One Who Injures a Person or Property",
    "מלוה ולוה": "Creditor and Debtor",
    "נזירות": "Nazariteship",
    "נדרים": "Vows",
    "שבועות": "Oaths",
    "מקואות": "Immersion Pools",
}

CHASSIDUS_MAP = {
    "תניא": ("Tanya", "Tanya, Part I; Likutei Amarim"),
    'לקו"א': ("Tanya", "Tanya, Part I; Likutei Amarim"),
    "ליקוטי אמרים": ("Tanya", "Tanya, Part I; Likutei Amarim"),
    "לקוטי אמרים": ("Tanya", "Tanya, Part I; Likutei Amarim"),
    "שער היחוד והאמונה": ("Tanya, Part II; Shaar HaYichud VeHaEmunah", "Tanya, Part II; Shaar HaYichud VeHaEmunah"),
    'שעהיו"א': ("Tanya, Part II; Shaar HaYichud VeHaEmunah", "Tanya, Part II; Shaar HaYichud VeHaEmunah"),
    'אגה"ת': ("Tanya, Part III; Iggeret HaTeshuvah", "Tanya, Part III; Iggeret HaTeshuvah"),
    "אגרת התשובה": ("Tanya, Part III; Iggeret HaTeshuvah", "Tanya, Part III; Iggeret HaTeshuvah"),
    'אגה"ק': ("Tanya, Part IV; Iggeret HaKodesh", "Tanya, Part IV; Iggeret HaKodesh"),
    "אגרת הקודש": ("Tanya, Part IV; Iggeret HaKodesh", "Tanya, Part IV; Iggeret HaKodesh"),
    'קו"א': ("Tanya, Part V; Kuntres Acharon", "Tanya, Part V; Kuntres Acharon"),
    "קונטרס אחרון": ("Tanya, Part V; Kuntres Acharon", "Tanya, Part V; Kuntres Acharon"),
    'לקו"ש': ("Likutei Sichos", "Likutei Sichos"),
    "לקוטי שיחות": ("Likutei Sichos", "Likutei Sichos"),
    "ליקוטי שיחות": ("Likutei Sichos", "Likutei Sichos"),
    'תו"א': ("Torah Ohr", "Torah Ohr"),
    "תורה אור": ("Torah Ohr", "Torah Ohr"),
    'לקו"ת': ("Likutei Torah", "Likutei Torah"),
    "לקוטי תורה": ("Likutei Torah", "Likutei Torah"),
    'סה"מ': ("Sefer HaMaamarim", "Sefer HaMaamarim"),
    'סה"ש': ("Sefer HaSichos", "Sefer HaSichos"),
    "ספר השיחות": ("Sefer HaSichos", "Sefer HaSichos"),
    'אג"ק': ("Igros Kodesh", "Igros Kodesh"),
    "אגרות קודש": ("Igros Kodesh", "Igros Kodesh"),
    'תו"מ': ("Toras Menachem", "Toras Menachem"),
    "תורת מנחם": ("Toras Menachem", "Toras Menachem"),
    'ויק"ר': ("Vayikra Rabbah", "Vayikra Rabbah"),
    "ויקרא רבה": ("Vayikra Rabbah", "Vayikra Rabbah"),
    'ב"ר': ("Bereishit Rabbah", "Bereishit Rabbah"),
    "בראשית רבה": ("Bereishit Rabbah", "Bereishit Rabbah"),
    "ספר המאמרים": ("Sefer HaMaamarim", "Sefer HaMaamarim"),
}

_GEM_TOKEN = r"(?:[א-ת\x22\x27]{1,7}|\d{1,4})"


_PROTECTED_PREFIX_TOKENS = (
    'מג"א', 'ב"ח', 'ב"י', 'כס"מ', 'מ"מ', 'מ"ב', 'ב"ר', 'ב"ק', 'ב"מ', 'ב"ב',
    'מט"א', 'בה"ט', 'ביה"ל', 'לקו"ש', 'לקו"ת', 'לקו"א', 'משנ"ב', 'קצה"ח',
)

_TRAILING_XREF_RE = re.compile(r"\s+(?:ואילך|וש\x22נ|עיי\x22ש|עי\x22ש|בהגה)\.?$")


def _strip_leading_hebrew_prefix(s: str) -> str:
    """Safely strip attached Hebrew prefixes (ב/ה/ו/ל/מ/כ/וב/וע) without breaking acronyms."""
    t = (s or "").strip()
    if not t:
        return t
    parts = t.split(None, 1)
    head = parts[0]
    rest = f" {parts[1]}" if len(parts) == 2 else ""
    if any(head == tok or head.startswith(tok) for tok in _PROTECTED_PREFIX_TOKENS):
        return t
    for pref in ("וב", "וע", "וה", "ומ", "ול", "וכ", "ה", "ב", "ו", "ל", "מ", "כ"):
        if head.startswith(pref) and len(head) - len(pref) >= 2:
            stripped = head[len(pref):]
            if any(
                stripped.startswith(k)
                for k in (
                    'שו"ע', 'שוע', 'מג"א', 'ש"ך', 'ט"ז', 'מ"ב', 'משנ"ב', 'ביה"ל', 'בה"ט',
                    'שע"ת', 'רמ"א', 'אדה"ז', 'אדמוה"ז', 'לקו"ש', 'תניא', 'מט"א', 'קצה"ח',
                    'פר"ח', 'פת"ש', 'אג"ק', 'תו"מ', 'סה"ש', 'סה"מ', 'כף', 'סי', 'ס"', 'רמב"ם',
                    'או"ח', 'יו"ד', 'אה"ע', 'חו"מ',
                )
            ):
                return stripped + rest
    return t


def _strip_dh_and_trailing(s: str) -> str:
    """Strip trailing cross-ref markers (ואילך, וש"נ, עיי"ש, בהגה) and inline ד"ה / סד"ה text."""
    t = (s or "").strip()
    t = _TRAILING_XREF_RE.sub("", t).strip()
    t = re.sub(r'\s+(?:ס?ד"ה)\s+.*$', "", t).strip()
    t = re.sub(r'(?:^|\s)(?:ר"ס|סו"ס|ר"פ|ס"פ)\s*', " ", t).strip()
    return t


def _parse_shulchan_aruch_tail(tail: str) -> Dict[str, Any]:
    """
    Parse Siman, Seif, and Seif Katan from Shulchan Aruch / Nosei Keilim tails,
    supporting spaced ("סי' פ\"ז ס\"ג"), fused ("סתצ\"ו ס\"ז", "סנ\"ו-נז"),
    compact s.k. ("סק\"ב", "סקי\"ד", "סקט\"ו"), and disambiguated "סקי\"ז" (= Siman 117).
    """
    out: Dict[str, Any] = {}
    t = _strip_dh_and_trailing(_normalize_citation_input(tail))

    m_sim_first = re.search(r"(?:^|\s)(?:ובסי\x27|בסי\x27|סימן|סי\x27|סי\b)\s*(" + _GEM_TOKEN + r")", t)
    if m_sim_first:
        val = hebrew_to_int(m_sim_first.group(1))
        if val:
            out["siman"] = val
            t = (t[:m_sim_first.start()] + " " + t[m_sim_first.end():]).strip()

    m_compact_sk = re.search(r'(?:^|\s)ס"ק\s*(' + _GEM_TOKEN + r')(?=\s|$|[.,;\-])', t)
    if m_compact_sk:
        sk = hebrew_to_int(m_compact_sk.group(1))
        if sk:
            out["seif_katan"] = sk
            t = (t[:m_compact_sk.start()] + " " + t[m_compact_sk.end():]).strip()
    else:
        m_fused_sk = re.search(r"(?:^|\s)סק\x22?([א-ת\x22\x27]{1,5})(?=\s|$|[.,;\-])", t)
        if m_fused_sk and "siman" in out:
            sk = hebrew_to_int(m_fused_sk.group(1))
            if sk:
                out["seif_katan"] = sk
                t = (t[:m_fused_sk.start()] + " " + t[m_fused_sk.end():]).strip()

        # Compact "סק<gematria>" (e.g., סקי"ז = Siman 117, OR Seif Katan י"ז = 17)
    if "siman" not in out:
        m_bare_before_s = re.match(r"^(?!ס)(" + _GEM_TOKEN + r")\s+(ס[א-ת\x22\x27]{2,7})(?:-[א-ת\x22\x27]{1,5})?(?=\s|$|[.,;])", t)
        if m_bare_before_s:
            bv = hebrew_to_int(m_bare_before_s.group(1))
            if bv:
                out["siman"] = bv
                t = t[m_bare_before_s.start(2):].strip()

    m_glued = re.search(r"(?:^|\s)ס([א-ת\x22\x27]{2,7})(?:-[א-ת\x22\x27]{1,5})?(?=\s|$|[.,;])", t)
    if m_glued and "siman" not in out:
        glued_body = m_glued.group(1)
        # Do NOT misread סי' / סי / סע' / סימן / סעיף / ס"ג / ס"ק as glued siman!
        is_marker = (
            glued_body in ("י", "י'", 'י"', "ע", "ע'", "ימן", "עיף")
            or glued_body.startswith(("'", '"', "י'", 'י"', "ע'", "ימן", "עיף"))
        )
        if not is_marker:
            val_siman = hebrew_to_int(glued_body)
            if val_siman:
                out["siman"] = val_siman
                out["compact_s_token"] = "ס" + glued_body
                if glued_body.startswith("ק") and len(glued_body) >= 2:
                    alt_sk = hebrew_to_int(glued_body[1:])
                    if alt_sk and "seif_katan" not in out:
                        out["alt_seif_katan"] = alt_sk
                t = (t[:m_glued.start()] + " " + t[m_glued.end():]).strip()
    if "siman" in out and "seif" not in out:
        m_glued_sf = re.search(r"(?:^|\s)ס([א-ת\x22\x27]{2,7})(?:-([א-ת\x22\x27]{1,5}))?(?=\s|$|[.,;])", t)
        if m_glued_sf:
            gb = m_glued_sf.group(1)
            if not gb.startswith(("י'", 'י"', "ע'", "ימן", "עיף", "ק")):
                sv = hebrew_to_int(gb)
                if sv:
                    out["seif"] = sv
                    t = (t[:m_glued_sf.start()] + " " + t[m_glued_sf.end():]).strip()

    # Explicit Siman marker: סימן / סי' / סי / פ' (sometimes used for Shach/Taz/SA) / ס'
    if "siman" not in out:
        m_sim = re.search(r"(?:סימן|סי\x27|סי\b|ס\x27|פ\x22\s+|פ\x27\s+)\s*(" + _GEM_TOKEN + r")", t)
        if m_sim:
            val = hebrew_to_int(m_sim.group(1))
            if val:
                out["siman"] = val
                t = (t[:m_sim.start()] + " " + t[m_sim.end():]).strip()



    # Explicit Seif marker: סעיף / סע' / ס"<letter>
    if "seif" not in out:
        m_sf = re.search(r"(?:סעיף|סע\x27|ס\x22)\s*(" + _GEM_TOKEN + r")", t)
        if m_sf:
            val = hebrew_to_int(m_sf.group(1))
            if val:
                out["seif"] = val
                t = (t[:m_sf.start()] + " " + t[m_sf.end():]).strip()

    # Bare remaining integer/gematria as siman if still missing
    if "siman" not in out:
        m_bare = re.search(r"(?:^|\s)(" + _GEM_TOKEN + r")(?=\s|$|[.,;])", t)
        if m_bare:
            val = hebrew_to_int(m_bare.group(1))
            if val:
                out["siman"] = val

    return out


def _parse_daf_amud(tail: str) -> Tuple[Optional[int], Optional[str]]:
    """Parse daf + amud (a/b) from forms like 'ב, א', 'כ"א ע"ב', 'קט:', 'דף ה.', 'פ"ג ע"ב'."""
    t = _normalize_citation_input(tail)
    t = re.sub(r"\bדף\s*", "", t).strip()
    t = t.replace("(", " ").replace(")", " ")

    # Pattern 1: "<daf><dot or colon>" (e.g. קט:, ה., 21b)
    m_dc = re.search(r"(" + _GEM_TOKEN + r")\s*([.:])", t)
    if m_dc:
        daf = hebrew_to_int(m_dc.group(1))
        if daf:
            return daf, ("a" if m_dc.group(2) == "." else "b")

    # Pattern 2: "<daf> ע"א / ע"ב" or "<daf>, א / ב" or "<daf> א' / ב'"
    m_am = re.search(r"(" + _GEM_TOKEN + r")\s*(?:,|\s)\s*(?:[רס]?ע\x22?([אב])|([אב])\x27?)(?=\s|$|[.,;])", t)
    if m_am:
        daf = hebrew_to_int(m_am.group(1))
        am_he = m_am.group(2) or m_am.group(3)
        if daf and am_he in ("א", "ב"):
            return daf, ("a" if am_he == "א" else "b")

    # Pattern 3: Arabic daf with a/b ("21b", "2a")
    m_ar = re.search(r"\b(\d{1,3})\s*([abAB])\b", t)
    if m_ar:
        return int(m_ar.group(1)), m_ar.group(2).lower()

    # Pattern 4: bare daf only
    m_only = re.search(r"(" + _GEM_TOKEN + r")", t)
    if m_only:
        daf = hebrew_to_int(m_only.group(1))
        if daf:
            return daf, None
    return None, None


def parse_hebrew_citation(raw_text: str) -> Dict[str, Any]:
    """
    Unified structured citation parser covering:
      - Shulchan Aruch & Nosei Keilim (incl. compact סקי"ז -> Siman 117)
      - Gemara (all 37 Bavli masechtos + abbreviations + commentators)
      - Chumash & Nach
      - Rambam / Mishneh Torah (with Hilchos abbreviations)
      - Chassidus / Tanya / Likutei Sichos
      - User source_aliases
    """
    raw = (raw_text or "").strip()
    norm = _normalize_citation_input(raw)
    result: Dict[str, Any] = {
        "raw": raw,
        "kind": "unknown",
        "sefaria_ref": "",
        "candidates": [],
        "base_ref": "",
        "details": {},
    }
    if not norm:
        return result

    # Strip trailing/outer parens cleanly for parsing
    clean = norm.replace("(", " ").replace(")", " ").replace("[", " ").replace("]", " ")
    clean = re.sub(r"\s+", " ", clean).strip()
    clean = _strip_dh_and_trailing(clean)
    clean = _strip_leading_hebrew_prefix(clean)
    m_todh = re.match(r'^תוד"ה\s+(.+)$', clean)
    if m_todh:
        rest_t = m_todh.group(1)
        for m_he in sorted(BAVLI_MAP.keys(), key=len, reverse=True):
            mn = _normalize_citation_input(m_he)
            idx_m = rest_t.find(mn + " ")
            if idx_m != -1:
                clean = f"תוס' {rest_t[idx_m:]}"
                break

    # --- 1. Shulchan Aruch / Nosei Keilim ---
    sa_head = re.match(r'^(?:שו"ע|שוע|שולחן ערוך)\s*(.*)$', clean)
    if sa_head:
        tail = sa_head.group(1).strip()
        is_alter_rebbe = False
        for ar_tok in ('אדה"ז', 'אדמוה"ז', "אדמוהז", "אדהז", "רבינו"):
            if ar_tok in tail:
                is_alter_rebbe = True
                tail = tail.replace(ar_tok, " ", 1).strip()
                break
        section = "Orach Chayim"
        for sec_he, sec_en in SA_SECTION_MAP.items():
            if sec_he in tail:
                section = sec_en
                tail = tail.replace(sec_he, " ", 1).strip()
                break
        det = _parse_shulchan_aruch_tail(tail)
        result["kind"] = "shulchan_aruch"
        result["details"] = {"section": section, **det}
        if "siman" in det:
            book_sa = "Shulchan Aruch HaRav" if is_alter_rebbe else "Shulchan Aruch"
            base = f"{book_sa}, {section} {det['siman']}"
            result["base_ref"] = base
            if "seif" in det:
                primary = f"{base}:{det['seif']}"
                result["sefaria_ref"] = primary
                result["candidates"] = [primary, base]
            else:
                result["sefaria_ref"] = base
                result["candidates"] = [base]
            if "alt_seif_katan" in det:
                result["details"]["alt_seif_katan"] = det["alt_seif_katan"]
                result["candidates"].append(f"{base}:{det['alt_seif_katan']}")
        else:
            result["sefaria_ref"] = f"Shulchan Aruch, {section}"
            result["candidates"] = [result["sefaria_ref"]]
        return result

    for nk_he, nk_en, default_sec in SA_NOSEI_KEILIM_MAP:
        if clean.startswith(nk_he + " ") or clean == nk_he:
            tail = clean[len(nk_he):].strip()
            section = default_sec
            for sec_he, sec_en in SA_SECTION_MAP.items():
                if sec_he in tail:
                    section = sec_en
                    tail = tail.replace(sec_he, " ", 1).strip()
                    break
            section = section or "Orach Chayim"
            det = _parse_shulchan_aruch_tail(tail)
            result["kind"] = "nosei_keilim"
            result["details"] = {"commentator": nk_en, "section": section, **det}
            if "siman" in det:
                base = f"Shulchan Aruch, {section} {det['siman']}"
                result["base_ref"] = base
                sub = det.get("seif_katan") or det.get("seif")
                if nk_en == "Mishnah Berurah":
                    primary = f"Mishnah Berurah {det['siman']}:{sub}" if sub else f"Mishnah Berurah {det['siman']}"
                elif nk_en == "Shulchan Aruch HaRav":
                    primary = f"Shulchan Aruch HaRav, {section} {det['siman']}:{sub}" if sub else f"Shulchan Aruch HaRav, {section} {det['siman']}"
                elif nk_en in ("Beit Yosef", "Bayit Chadash"):
                    primary = f"{nk_en}, {section} {det['siman']}"
                elif nk_en == "Shulchan Aruch":
                    primary = f"Shulchan Aruch, {section} {det['siman']}:{sub}" if sub else base
                else:
                    primary = f"{nk_en}, {section} {det['siman']}:{sub}" if sub else f"{nk_en}, {section} {det['siman']}"
                result["sefaria_ref"] = primary
                result["candidates"] = [primary, base]
            else:
                result["sefaria_ref"] = nk_en
                result["candidates"] = [nk_en]
            return result

    # --- 2. Rambam / Mishneh Torah ---
    m_rambam = re.match(r'^(?:ה?רמב"ם|ה?רמבם|משנה תורה)\s*(.*)$', clean)
    if m_rambam:
        tail = m_rambam.group(1).strip()
        tail = re.sub(r"^(?:הלכות|הל'|הל\b)\s*", "", tail).strip()
        hilchos_en = None
        for h_he in sorted(RAMBAM_HILCHOS_MAP.keys(), key=len, reverse=True):
            if tail.startswith(h_he):
                hilchos_en = RAMBAM_HILCHOS_MAP[h_he]
                tail = tail[len(h_he):].strip()
                break
        m_p = re.search(r"(?:פרק|פ\x22|פ\x27|פ(?=י[\x22\x27]))\s*(" + _GEM_TOKEN + r")", tail)
        m_h = re.search(r"(?:הלכה|ה\x22|ה\x27)\s*(" + _GEM_TOKEN + r")", tail)
        perek = hebrew_to_int(m_p.group(1)) if m_p else None
        halacha = hebrew_to_int(m_h.group(1)) if m_h else None
        result["kind"] = "rambam"
        result["details"] = {"hilchos": hilchos_en, "perek": perek, "halacha": halacha}
        if hilchos_en and perek and halacha:
            ref = f"Mishneh Torah, {hilchos_en} {perek}:{halacha}"
            result["sefaria_ref"] = ref
            result["base_ref"] = ref
            result["candidates"] = [ref, f"Mishneh Torah, {hilchos_en} {perek}"]
            return result
        if hilchos_en and perek:
            ref = f"Mishneh Torah, {hilchos_en} {perek}"
            result["sefaria_ref"] = ref
            result["base_ref"] = ref
            result["candidates"] = [ref]
            return result

    # --- 3. Chassidus / Tanya / Likutei Sichos ---
    for ch_he in sorted(CHASSIDUS_MAP.keys(), key=len, reverse=True):
        if clean == ch_he or clean.startswith(ch_he + " "):
            short_ref, full_ref = CHASSIDUS_MAP[ch_he]
            tail = clean[len(ch_he):].strip()
            result["kind"] = "chassidus"
            if not tail:
                result["sefaria_ref"] = short_ref
                result["base_ref"] = short_ref
                result["candidates"] = [short_ref, full_ref] if full_ref != short_ref else [short_ref]
                return result
            if short_ref in ("Likutei Sichos", "Igros Kodesh", "Toras Menachem", "Sefer HaSichos"):
                m_vol = re.search(r"(?:חלק|ח\x22|ח\x27|ח(?=[א-ת\x22\x27]{2,}))\s*(" + _GEM_TOKEN + r")", tail)
                m_pg = re.search(r"(?:עמוד|עמ\x27|ע\x27|ע\b)\s*(" + _GEM_TOKEN + r")", tail)
                vol = hebrew_to_int(m_vol.group(1)) if m_vol else None
                pg = hebrew_to_int(m_pg.group(1)) if m_pg else None
                result["details"] = {"volume": vol, "page": pg}
                if vol and pg:
                    ref = f"{short_ref} {vol}:{pg}"
                    result["sefaria_ref"] = ref
                    result["base_ref"] = ref
                    result["candidates"] = [ref]
                elif vol:
                    ref = f"{short_ref} {vol}"
                    result["sefaria_ref"] = ref
                    result["base_ref"] = ref
                    result["candidates"] = [ref]
                else:
                    result["sefaria_ref"] = short_ref
                    result["candidates"] = [short_ref]
                return result
            for sub_he, (sub_short, _sub_full) in CHASSIDUS_MAP.items():
                if sub_he != ch_he and (tail.startswith(sub_he + " ") or tail == sub_he):
                    short_ref = sub_short
                    full_ref = sub_short
                    tail = tail[len(sub_he):].strip()
                    break
            m_mr = re.search(r"(?:פרק|רפ|פ)\s*(" + _GEM_TOKEN + r")\s*,\s*(" + _GEM_TOKEN + r")", tail)
            if m_mr and "Rabbah" in short_ref:
                ch_n = hebrew_to_int(m_mr.group(1))
                v_n = hebrew_to_int(m_mr.group(2))
                if ch_n and v_n:
                    ref = f"{short_ref} {ch_n}:{v_n}"
                    result["sefaria_ref"] = ref
                    result["base_ref"] = ref
                    result["candidates"] = [ref]
                    return result
            m_num = re.search(r"(?:פרק|רפ|ספ|פ\x22|פ\x27|פ(?=[א-ת])|סימן|סי\x27|סי\b)?\s*(" + _GEM_TOKEN + r")", tail)
            num = hebrew_to_int(m_num.group(1)) if m_num else None
            if num:
                result["details"] = {"chapter": num}
                if "Iggeret" in short_ref or "Kuntres" in short_ref or "Shaar" in short_ref:
                    ref = f"{short_ref} {num}"
                    result["sefaria_ref"] = ref
                    result["base_ref"] = ref
                    result["candidates"] = [ref]
                else:
                    primary = f"{full_ref} {num}"
                    alt = f"{short_ref} {num}"
                    result["sefaria_ref"] = primary
                    result["base_ref"] = primary
                    result["candidates"] = [primary, alt] if alt != primary else [primary]
                return result

    # --- 4. Commentary + Gemara/Tanach (e.g. רש"י ברכות ב, א / תוס' שבת כ"א ע"ב) ---
    comm_prefix = None
    comm_join = "on"
    body_after_comm = clean
    for c_he, c_en, join_word in HEBREW_COMMENTATOR_PREFIXES:
        cn = _normalize_citation_input(c_he)
        if clean.startswith(cn + " "):
            comm_prefix = c_en
            comm_join = join_word
            body_after_comm = clean[len(cn):].strip()
            body_after_comm = re.sub(r"^על\s+", "", body_after_comm).strip()
            break

    # --- 5. Bavli Gemara ---
    for m_he in sorted(BAVLI_MAP.keys(), key=len, reverse=True):
        mn = _normalize_citation_input(m_he)
        if body_after_comm == mn or body_after_comm.startswith(mn + " "):
            mas_en = BAVLI_MAP[m_he]
            tail = body_after_comm[len(mn):].strip()
            daf, amud = _parse_daf_amud(tail)
            if daf:
                am_str = amud or "a"
                base = f"{mas_en} {daf}{am_str}"
                result["base_ref"] = base
                result["details"] = {"masechet": mas_en, "daf": daf, "amud": am_str}
                if comm_prefix:
                    ref = f"{comm_prefix} {comm_join} {base}".strip() if comm_join else f"{comm_prefix} {base}"
                    result["kind"] = "commentary"
                    result["details"]["commentator"] = comm_prefix
                    result["sefaria_ref"] = ref
                    result["candidates"] = [ref, base]
                else:
                    result["kind"] = "gemara"
                    result["sefaria_ref"] = base
                    result["candidates"] = [base]
                return result

    # --- 6. Tanach / Chumash ---
    for t_he in sorted(TANACH_MAP.keys(), key=len, reverse=True):
        tn = _normalize_citation_input(t_he)
        if body_after_comm == tn or body_after_comm.startswith(tn + " "):
            book_en = TANACH_MAP[t_he]
            tail = body_after_comm[len(tn):].strip()
            m_cv = re.search(
                r"(?:פרק|פ\x22|פ\x27)?\s*(" + _GEM_TOKEN + r")\s*(?:[:,]|\s+(?:פסוק|פס\x27)?)\s*(" + _GEM_TOKEN + r")",
                tail,
            )
            if m_cv:
                chap = hebrew_to_int(m_cv.group(1))
                pasuk = hebrew_to_int(m_cv.group(2))
                if chap and pasuk:
                    base = f"{book_en} {chap}:{pasuk}"
                    result["base_ref"] = base
                    result["details"] = {"book": book_en, "chapter": chap, "pasuk": pasuk}
                    if comm_prefix:
                        ref = f"{comm_prefix} on {base}"
                        result["kind"] = "commentary"
                        result["sefaria_ref"] = ref
                        result["candidates"] = [ref, base]
                    else:
                        result["kind"] = "tanach"
                        result["sefaria_ref"] = base
                        result["candidates"] = [base]
                    return result

    return result


def extract_base_ref_for_meforshim(ref: str) -> Tuple[str, List[str]]:
    """
    Return (primary_base_ref, fallback_refs) for Meforshim lookup.
    Handles:
      - 'Rashi on Shabbat 21b:4' -> ('Shabbat 21b', [])
      - 'Tosafot on Berakhot 2a:1-3' -> ('Berakhot 2a', [])
      - 'Rashi on Berakhot 2a:1:2' -> ('Berakhot 2a', [])
      - 'Mishnah Berurah on Shulchan Aruch, Orach Chayim 117:1' -> ('Shulchan Aruch, Orach Chayim 117', [])
      - 'Shulchan Aruch, Orach Chayim 117:1' -> ('Shulchan Aruch, Orach Chayim 117:1', ['Shulchan Aruch, Orach Chayim 117'])
      - 'Rif Berakhot 2a:1' -> ('Berakhot 2a', [])
    """
    clean = (ref or "").strip()
    if not clean:
        return "", []

    # Strip "<Commentator> on " prefix cleanly
    m_on = re.match(r"^.+\s+on\s+(.+)$", clean, flags=re.IGNORECASE)
    if m_on:
        target = m_on.group(1).strip()
        # Strip trailing segment/range markers (:1, :1:2, :1-3, .1)
        target_stripped = re.sub(r"(?::\d+(?:-\d+)?)+$", "", target).strip()
        target_stripped = re.sub(r"\.\d+(?:-\d+)?$", "", target_stripped).strip()
        return target_stripped or target, ([target] if target_stripped and target_stripped != target else [])

    # Handle "Rif <Masechet> <Daf>" (no "on")
    m_rif = re.match(r"^Rif\s+(.+?)(?:(?::\d+(?:-\d+)?)+)?$", clean, flags=re.IGNORECASE)
    if m_rif:
        return m_rif.group(1).strip(), []

    # Handle direct Gemara daf segment ref ("Shabbat 21b:4" -> "Shabbat 21b")
    m_gem = re.match(r"^([A-Za-z' ]+\s+\d+[ab])(?::\d+(?:-\d+)?)+$", clean, flags=re.IGNORECASE)
    if m_gem:
        return m_gem.group(1).strip(), []

    # Handle Shulchan Aruch seif ref with siman-level fallback
    m_sa = re.match(
        r"^(Shulchan Aruch,\s*(?:Orach Chayim|Yoreh De'ah|Yoreh Deah|Even HaEzer|Choshen Mishpat)\s+\d+)(?::\d+(?:-\d+)?)+$",
        clean,
        flags=re.IGNORECASE,
    )
    if m_sa:
        return clean, [m_sa.group(1).strip()]

    return clean, []


def resolve_sefaria_ref_via_name_api(query: str) -> Optional[str]:
    """Fallback resolver using Sefaria's free /api/name/ endpoint."""
    q = (query or "").strip()
    if not q:
        return None
    encoded = urllib.parse.quote(q, safe="")
    url = f"https://www.sefaria.org/api/name/{encoded}?limit=1&ref_only=1"
    req = urllib.request.Request(url, headers={"User-Agent": "MaarechesKovetzHaaros/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and data.get("is_ref") and data.get("ref"):
            return str(data["ref"]).strip()
    except Exception:
        return None
    return None


def _extract_base_ref_from_commentary(ref: str) -> Optional[str]:
    """If ref is a commentary or segmented ref, return its base daf/siman/pasuk."""
    primary, _fallbacks = extract_base_ref_for_meforshim(ref)
    if primary and primary.lower() != (ref or "").strip().lower():
        return primary
    return None


def _normalize_ref(ref_query: str) -> str:
    parsed = parse_hebrew_citation(ref_query)
    if parsed.get("sefaria_ref"):
        return str(parsed["sefaria_ref"]).strip()

    alias_hit = resolve_source_alias(ref_query)
    if alias_hit and alias_hit.get("sefaria_ref"):
        return str(alias_hit["sefaria_ref"]).strip()
    parts = (ref_query or "").strip().split(None, 1)
    if len(parts) == 2:
        head_hit = resolve_source_alias(parts[0])
        if head_hit and head_hit.get("sefaria_ref"):
            ref_query = f"{head_hit['sefaria_ref']} {parts[1]}"
            return ref_query.strip()
        if head_hit and head_hit.get("full_title"):
            ref_query = f"{head_hit['full_title']} {parts[1]}"

    ref_query = expand_roshei_teivos_in_query(ref_query)
    compound = parse_hebrew_compound_ref(ref_query)
    if compound:
        return compound
    normalized = ref_query.strip()
    for yeshivish, sefaria_name in SEFARIA_NORMALIZE.items():
        normalized = re.sub(rf"\b{re.escape(yeshivish)}\b", sefaria_name, normalized, flags=re.IGNORECASE)
    return normalized


def _looks_like_natural_question(query: str) -> bool:
    q = query.strip()
    if "?" in q:
        return True
    lower = q.lower()
    return any(
        lower.startswith(prefix)
        for prefix in (
            "where ",
            "what ",
            "which ",
            "who ",
            "find ",
            "please find ",
            "show me ",
            "can you ",
            "could you ",
            "source ",
            "source for ",
            "איפה ",
            "היכן ",
            "איזה ",
            "מי ",
            "מקור ",
        )
    )



def strip_niqqud_and_punct(text: str) -> str:
    """Strip Hebrew nekudos/ta'amim and sentence punctuation while preserving Hebrew acronyms."""
    if not text:
        return ""
    # Replace Hebrew maqaf (־) with space so hyphenated words don't merge together
    out = text.replace("\u05BE", " ")
    # Strip Hebrew cantillation marks, vowel points, sof-pasuk (׃), paseq (׀), nun hafukha
    out = re.sub(r"[\u0591-\u05BD\u05BF-\u05C7]", "", out)
    # Remove sentence punctuation (keep " / ״ / ' / ׳ temporarily for acronym check)
    out = re.sub(r"[.,;:?!()\[\]{}—–\-…“”„‘’«»]", " ", out)
    # Strip straight/Hebrew quotes ONLY when NOT inside/attached to a Hebrew word/acronym
    out = re.sub(r'(?<![\u0590-\u05FF])["״]|["״](?![\u0590-\u05FF])', " ", out)
    out = re.sub(r"(?<![\u0590-\u05FF])['׳]", " ", out)
    # Normalize spaces per line while preserving paragraph breaks
    cleaned_lines = []
    for line in out.splitlines():
        compact = re.sub(r"[ \t]{2,}", " ", line).strip()
        cleaned_lines.append(compact)
    return "\n".join(cleaned_lines).strip()


def _format_quote_text(text: str) -> str:
    if load_config().get("strip_quote_niqqud_and_punct", True):
        return strip_niqqud_and_punct(text)
    return text


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()


def _flatten_sefaria(value) -> str:
    if isinstance(value, str):
        return _strip_html(value)
    if isinstance(value, list):
        parts = [_flatten_sefaria(v) for v in value]
        return "\n".join(p for p in parts if p)
    return ""


def fetch_sefaria_ref(ref_query: str) -> Optional[Dict]:
    """Fetch compact snippet + `next` ref from Sefaria API with memory + SQLite caching."""
    normalized = _normalize_ref(ref_query)
    broad_note = ""
    if is_bare_sefer_ref(normalized):
        broad_note = f"'{ref_query}' is a whole sefer — add a perek/daf/pasuk for exact lookup (showing opening snippet)."
        normalized = f"{normalized} 1:1-3" 
    cache_key = normalized.lower()
    if cache_key in _MEM_SEFARIA_CACHE:
        return _MEM_SEFARIA_CACHE[cache_key]
    if cache_key in _MEM_NEGATIVE_SEFARIA_CACHE:
        return None
    db_cached = get_cached_sefaria(cache_key)
    if db_cached:
        _MEM_SEFARIA_CACHE[cache_key] = db_cached
        return db_cached

    encoded = urllib.parse.quote(normalized.replace(" ", "_"), safe=":_.,;")
    url = f"https://www.sefaria.org/api/texts/{encoded}?context=0&pad=0"
    req = urllib.request.Request(url, headers={"User-Agent": "MaarechesKovetzHaaros/2.0"})

    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

    if data.get("error"):
        _MEM_NEGATIVE_SEFARIA_CACHE.add(cache_key)
        return None

    he_text = _flatten_sefaria(data.get("he", ""))
    en_text = _flatten_sefaria(data.get("text", ""))
    full_text = he_text or en_text
    if not full_text:
        _MEM_NEGATIVE_SEFARIA_CACHE.add(cache_key)
        return None

    ref_str = str(data.get("ref") or ref_query)
    snippet, was_truncated = truncate_sefaria_snippet(full_text)
    payload = {
        "source_type": "Sefaria",
        "title": str(data.get("heRef") or ref_str),
        "ref": ref_str,
        "full_text": snippet,
        "untruncated_text": full_text,
        "is_truncated": was_truncated,
        "broad_note": broad_note,
        "next_ref": str(data.get("next") or "").strip(),
        "base_ref": _extract_base_ref_from_commentary(ref_str) or "",
    }
    _MEM_SEFARIA_CACHE[cache_key] = payload
    save_cached_sefaria(cache_key, payload)
    return payload


def group_and_filter_meforshim(raw_links: List[Dict]) -> Dict[str, List[Dict]]:
    """Filter Sefaria /api/links items for Meforshim & group by commentator priority."""
    grouped: Dict[str, List[Dict]] = {}
    for link in raw_links:
        if not isinstance(link, dict):
            continue
        category = str(link.get("category") or "")
        raw_ct = link.get("collectiveTitle")
        if isinstance(raw_ct, dict):
            coll = str(raw_ct.get("en") or raw_ct.get("he") or "").strip()
        else:
            coll = str(raw_ct or "").strip()
        if not coll:
            idx_title = str(link.get("index_title") or "").strip()
            coll = idx_title.split(" on ")[0].strip() if " on " in idx_title else idx_title

        is_known = any(k.lower() in coll.lower() for k in KNOWN_MEFORSHIM)
        if category != "Commentary" and not is_known:
            continue

        he_text = _flatten_sefaria(link.get("he", ""))
        en_text = _flatten_sefaria(link.get("text", ""))
        body = he_text or en_text
        if not body:
            continue

        ref_str = str(link.get("ref") or "").strip()
        anchor_ref = str(link.get("anchorRef") or "").strip()
        grouped.setdefault(coll or "Commentary", []).append({
            "title": ref_str or coll,
            "ref": ref_str,
            "anchor_ref": anchor_ref,
            "text": body,
            "commentator": coll or "Commentary",
        })

    prio_map = dict(MEFORSHIM_PRIORITY)
    try:
        from db import load_config
        raw_prio = str(load_config().get("meforshim_priority", "") or "").strip()
        if raw_prio:
            custom_list = [x.strip().lower() for x in raw_prio.split(",") if x.strip()]
            prio_map = {name: i for i, name in enumerate(custom_list)}
    except Exception:
        pass

    def sort_key(item):
        name = item[0].lower()
        for known, rank in prio_map.items():
            if known in name:
                return (rank, name)
        return (100, name)

    return dict(sorted(grouped.items(), key=sort_key))


def fetch_sefaria_meforshim(ref_query: str) -> Dict[str, List[Dict]]:
    """Fetch linked Meforshim for a Sefaria ref with in-memory + SQLite caching."""
    normalized = _normalize_ref(ref_query)
    # If the user opened Meforshim from a commentary itself (e.g. Rashi on Berakhot 2a),
    # pivot to its base daf/pasuk so all neighboring Meforshim appear together.
    primary_target, fallback_targets = extract_base_ref_for_meforshim(normalized)
    targets = [t for t in [primary_target, *fallback_targets] if t]
    if not targets:
        return {}
    cache_key = f"links::{targets[0].lower()}"

    if cache_key in _MEM_LINKS_CACHE:
        return _MEM_LINKS_CACHE[cache_key]
    db_cached = get_cached_sefaria(cache_key)
    if isinstance(db_cached, dict) and "groups" in db_cached and db_cached["groups"]:
        _MEM_LINKS_CACHE[cache_key] = db_cached["groups"]
        return db_cached["groups"]

    def _query_links(ref_str: str) -> List[Dict]:
        enc = urllib.parse.quote(ref_str.replace(" ", "_"), safe=":_.,;'")
        url = f"https://www.sefaria.org/api/links/{enc}"
        req = urllib.request.Request(url, headers={"User-Agent": "MaarechesKovetzHaaros/2.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, list) else []

    raw_links: List[Dict] = []
    for cand in targets:
        try:
            got = _query_links(cand)
            if got:
                raw_links = got
                break
        except Exception:
            continue

    if not raw_links:
        resolved_name = resolve_sefaria_ref_via_name_api(ref_query)
        if resolved_name:
            name_base, name_fbs = extract_base_ref_for_meforshim(resolved_name)
            for cand in [name_base, *name_fbs]:
                if not cand:
                    continue
                try:
                    got = _query_links(cand)
                    if got:
                        raw_links = got
                        break
                except Exception:
                    continue

    if not raw_links:
        return {}

    groups = group_and_filter_meforshim(raw_links)
    if groups:
        _MEM_LINKS_CACHE[cache_key] = groups
        save_cached_sefaria(cache_key, {"groups": groups})
    return groups


class MeforshimWorker(QThread):
    loaded = Signal(str, dict)  # target_ref, grouped_dict

    def __init__(self, target_ref: str, parent=None):
        super().__init__(parent)
        self.target_ref = target_ref

    def run(self) -> None:
        groups = fetch_sefaria_meforshim(self.target_ref)
        self.loaded.emit(self.target_ref, groups)


class NextTextWorker(QThread):
    loaded = Signal(dict)
    failed = Signal()

    def __init__(self, card_data: Dict, parent=None):
        super().__init__(parent)
        self.card_data = card_data

    def run(self) -> None:
        if self.card_data.get("source_type", "") == "Sefaria":
            next_ref = self.card_data.get("next_ref", "")
            if not next_ref:
                self.failed.emit()
                return
            nxt = fetch_sefaria_ref(next_ref)
            self.loaded.emit(nxt) if nxt else self.failed.emit()
        else:
            nxt_chunk = get_next_chunk_for_book(
                int(self.card_data.get("book_id", 0)),
                int(self.card_data.get("page_num", 0)),
                int(self.card_data.get("is_footnote", 0)),
            )
            if nxt_chunk:
                self.loaded.emit({
                    "source_type": "Local Bank",
                    "title": f"{nxt_chunk['book_title']} — {nxt_chunk['section_title']}",
                    "full_text": nxt_chunk["content"],
                    "book_id": nxt_chunk["book_id"],
                    "page_num": nxt_chunk["page_num"],
                    "is_footnote": nxt_chunk["is_footnote"],
                })
            else:
                self.failed.emit()


class SourceLookupWorker(QThread):
    results_ready = Signal(list, str)

    def __init__(self, queries: List[str], use_ai_smart: bool = True, parent=None):
        super().__init__(parent)
        self.queries = queries
        self.use_ai_smart = use_ai_smart

    def run(self) -> None:
        sefaria_targets: List[str] = []
        local_targets: List[str] = []
        note = ""

        for q in self.queries:
            if self.use_ai_smart and _looks_like_natural_question(q):
                try:
                    resolved = resolve_torah_question_to_refs(q, max_refs=5)
                    if resolved["sefaria_refs"]:
                        sefaria_targets.extend(resolved["sefaria_refs"])
                        note = f"AI resolved to: {', '.join(resolved['sefaria_refs'][:4])}"
                    if resolved["local_keywords"]:
                        local_targets.extend(resolved["local_keywords"])
                    if resolved["sefaria_refs"] or resolved["local_keywords"]:
                        continue
                except Exception:
                    pass
            resolved_alias = resolve_source_query_candidates(q)
            sefaria_targets.extend(resolved_alias["sefaria_queries"])
            local_targets.extend(resolved_alias["local_queries"])
            if resolved_alias["alias_hit"]:
                hit = resolved_alias["alias_hit"]
                note = f"Alias: {hit['alias']} → {hit['full_title']}"
            elif resolved_alias["matched_titles"] and not note:
                note = f"Matched: {', '.join(resolved_alias['matched_titles'][:3])}"

        sefaria_targets = list(dict.fromkeys(sefaria_targets))[:6]
        local_targets = list(dict.fromkeys(local_targets))[:6]

        results: List[Dict] = []
        seen_keys = set()

        for q in local_targets:
            for hit in search_source_bank(q, limit=4):
                title = f"{hit['book_title']} — {hit['section_title']}"
                key = ("local", title, hit["page_num"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                results.append({
                    "source_type": "Local Bank" + (" (הערה)" if hit.get("is_footnote") else ""),
                    "title": title,
                    "ref": title,
                    "full_text": str(hit["content"]),
                    "book_id": int(hit["book_id"]),
                    "page_num": int(hit["page_num"]),
                    "is_footnote": int(hit.get("is_footnote", 0)),
                    "has_next": True,
                })

        if sefaria_targets:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for sef in pool.map(fetch_sefaria_ref, sefaria_targets):
                    if not sef:
                        continue
                    key = ("sefaria", sef["title"])
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    results.append({
                        **sef,
                        "has_next": bool(sef.get("next_ref")),
                    })

        self.results_ready.emit(results, note)


class _SingleRefFetchWorker(QThread):
    loaded = Signal(dict)
    failed = Signal(str)

    def __init__(self, ref_query: str, parent=None):
        super().__init__(parent)
        self.ref_query = ref_query

    def run(self) -> None:
        sef = fetch_sefaria_ref(self.ref_query)
        if sef:
            self.loaded.emit({**sef, "has_next": bool(sef.get("next_ref"))})
            return
        hits = search_source_bank(self.ref_query, limit=1)
        if hits:
            h = hits[0]
            self.loaded.emit({
                "source_type": "Local Bank",
                "title": f"{h['book_title']} — {h['section_title']}",
                "ref": f"{h['book_title']} — {h['section_title']}",
                "full_text": str(h["content"]),
                "book_id": int(h["book_id"]),
                "page_num": int(h["page_num"]),
                "is_footnote": int(h.get("is_footnote", 0)),
                "has_next": True,
            })
            return
        self.failed.emit(self.ref_query)


class SourceReaderDialog(QDialog):
    """Large, comfortable RTL Reader Popup with A+/A- zoom, Show More, and Meforshim."""

    paste_requested = Signal(str)
    insert_footnote_requested = Signal(str, str)

    def __init__(self, card_data: Dict, parent=None):
        super().__init__(parent)
        self.card_data = dict(card_data)
        self._font_size = 16
        self._next_worker: Optional[NextTextWorker] = None
        self._mef_worker: Optional[MeforshimWorker] = None
        self._mef_groups: Dict[str, List[Dict]] = {}

        self.setWindowTitle(f"Reader — {self.card_data.get('title', 'Source')}")
        self.resize(880, 650)
        self._build_ui()

        if self.card_data.get("source_type") == "Sefaria" and self.card_data.get("ref"):
            self._load_meforshim(self.card_data["ref"])

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header + A- / A+ zoom controls
        hdr_row = QHBoxLayout()
        badge_color = "#1E3A5F" if self.card_data.get("source_type") == "Sefaria" else "#1E6F43"
        title_lbl = QLabel(
            f'<span style="color:{badge_color}; font-weight:bold;">[{self.card_data.get("source_type", "Source")}]</span> '
            f'<span style="font-size:15px; font-weight:bold;">{self.card_data.get("title", "")}</span>'
        )
        title_lbl.setWordWrap(True)
        title_lbl.setLayoutDirection(Qt.RightToLeft)
        hdr_row.addWidget(title_lbl, 1)

        zoom_out_btn = QPushButton("A-")
        zoom_out_btn.setFixedWidth(38)
        zoom_out_btn.setToolTip("Decrease reading font size")
        zoom_out_btn.clicked.connect(lambda: self._adjust_font(-2))
        self.font_lbl = QLabel(f"{self._font_size}pt")
        self.font_lbl.setStyleSheet("color:#5F6770; font-size:11px; min-width:34px;")
        self.font_lbl.setAlignment(Qt.AlignCenter)
        zoom_in_btn = QPushButton("A+")
        zoom_in_btn.setFixedWidth(38)
        zoom_in_btn.setToolTip("Increase reading font size")
        zoom_in_btn.clicked.connect(lambda: self._adjust_font(2))

        hdr_row.addWidget(zoom_out_btn)
        hdr_row.addWidget(self.font_lbl)
        hdr_row.addWidget(zoom_in_btn)
        layout.addLayout(hdr_row)

        # Tabs: Main Quote + Meforshim
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        self.text_view = QTextEdit()
        self.text_view.setReadOnly(True)
        self.text_view.setLayoutDirection(Qt.RightToLeft)
        self.text_view.setPlainText(_format_quote_text(self.card_data.get("untruncated_text") or self.card_data.get("full_text", "")))
        self._apply_font()
        self.tabs.addTab(self.text_view, "Full Text")

        mef_tab = QWidget()
        m_layout = QVBoxLayout(mef_tab)
        self.mef_status = QLabel("Loading Meforshim…" if self.card_data.get("source_type") == "Sefaria" else "Meforshim are loaded for Sefaria sources.")
        self.mef_status.setWordWrap(True)
        self.mef_status.setStyleSheet("color: #1E3A5F; font-size: 12px;")
        m_layout.addWidget(self.mef_status)

        self.mef_badges_scroll = QScrollArea()
        self.mef_badges_scroll.setWidgetResizable(True)
        self.mef_badges_scroll.setMaximumHeight(90)
        self.mef_badges_container = QWidget()
        self.mef_badges_layout = QHBoxLayout(self.mef_badges_container)
        self.mef_badges_layout.setAlignment(Qt.AlignLeft)
        self.mef_badges_scroll.setWidget(self.mef_badges_container)
        m_layout.addWidget(self.mef_badges_scroll)

        self.mef_text_view = QTextEdit()
        self.mef_text_view.setReadOnly(True)
        self.mef_text_view.setLayoutDirection(Qt.RightToLeft)
        self._apply_font()
        m_layout.addWidget(self.mef_text_view, 1)

        self.tabs.addTab(mef_tab, "Meforshim")

        # Action bar
        act_row = QHBoxLayout()
        self.more_btn = QPushButton("Show More / Next")
        self.more_btn.setEnabled(bool(self.card_data.get("has_next")))
        self.more_btn.clicked.connect(self._load_next)

        paste_btn = QPushButton("Paste into Ha'ara")
        paste_btn.setProperty("primary", True)
        paste_btn.clicked.connect(
            lambda: self.paste_requested.emit(f"{self.card_data['title']}:\n{_format_quote_text(self.card_data.get('untruncated_text') or self.card_data['full_text'])}\n")
        )
        fn_btn = QPushButton("Insert as Ha'ara")
        fn_btn.clicked.connect(
            lambda: self.insert_footnote_requested.emit(self.card_data["title"], _format_quote_text(self.card_data.get("untruncated_text") or self.card_data["full_text"]))
        )
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)

        act_row.addWidget(self.more_btn)
        act_row.addStretch(1)
        act_row.addWidget(paste_btn)
        act_row.addWidget(fn_btn)
        act_row.addWidget(close_btn)
        layout.addLayout(act_row)

    def _adjust_font(self, delta: int) -> None:
        self._font_size = max(11, min(32, self._font_size + delta))
        self.font_lbl.setText(f"{self._font_size}pt")
        self._apply_font()

    def _apply_font(self) -> None:
        style = (
            f"background: #FFFDF9; border: 1px solid #EDE6D8; "
            f"font-size: {self._font_size}pt; line-height: 1.65; padding: 10px;"
        )
        if hasattr(self, "text_view"):
            self.text_view.setStyleSheet(style)
        if hasattr(self, "mef_text_view"):
            self.mef_text_view.setStyleSheet(style)

    def _load_next(self) -> None:
        self.more_btn.setEnabled(False)
        self.more_btn.setText("Loading…")
        self._next_worker = NextTextWorker(dict(self.card_data), parent=self)

        def on_loaded(nxt: Dict):
            self.card_data["full_text"] += f"\n\n— {nxt['title']} —\n{nxt['full_text']}"
            if nxt.get("next_ref"):
                self.card_data["next_ref"] = nxt["next_ref"]
                self.more_btn.setEnabled(True)
                self.more_btn.setText("Show More / Next")
            elif "page_num" in nxt:
                self.card_data["page_num"] = nxt["page_num"]
                self.more_btn.setEnabled(True)
                self.more_btn.setText("Show More / Next")
            else:
                self.more_btn.setText("End of section")
            self.text_view.setPlainText(self.card_data["full_text"])
            self.text_view.verticalScrollBar().setValue(self.text_view.verticalScrollBar().maximum())

        self._next_worker.loaded.connect(on_loaded)
        self._next_worker.failed.connect(lambda: self.more_btn.setText("No more text"))
        self._next_worker.start()

    def _load_meforshim(self, target_ref: str) -> None:
        self._mef_worker = MeforshimWorker(target_ref, parent=self)
        self._mef_worker.loaded.connect(self._on_meforshim_loaded)
        self._mef_worker.start()

    def _on_meforshim_loaded(self, target_ref: str, groups: Dict[str, List[Dict]]) -> None:
        self._mef_groups = groups
        while self.mef_badges_layout.count():
            w = self.mef_badges_layout.takeAt(0).widget()
            if w:
                w.deleteLater()
        if not groups:
            self.mef_status.setText(f"No linked Meforshim found for {target_ref}.")
            return
        total = sum(len(v) for v in groups.values())
        self.mef_status.setText(f"<b>{target_ref}</b> — {len(groups)} commentator(s), {total} piece(s)")
        for name, items in groups.items():
            btn = QPushButton(f"{name} ({len(items)})")
            btn.clicked.connect(lambda _c=False, n=name: self._show_mef_group(n))
            self.mef_badges_layout.addWidget(btn)
        self._show_mef_group(next(iter(groups.keys())))

    def _show_mef_group(self, name: str) -> None:
        items = self._mef_groups.get(name, [])
        text_blocks = [f"{e['title']}\n{_format_quote_text(e['text'])}" for e in items]
        self.mef_text_view.setPlainText("\n\n────────────────────\n\n".join(text_blocks))


class SourceAliasesDialog(QDialog):
    """Manage user-editable source shorthand aliases (e.g. תניא -> לקוטי אמרים תניא)."""

    def __init__(self, prefill_alias: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Sources / Aliases")
        self.resize(620, 440)
        self._editing_id: Optional[int] = None

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Map short names or abbreviations (e.g. <b>תניא</b>, <b>לקו&quot;א</b>, <b>סה&quot;מ</b>) "
            "to full searchable titles and optional Sefaria refs. Changes stay in <code>data/learning.db</code>."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("font-size: 12px; color: #3A4250;")
        layout.addWidget(intro)

        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Search/filter aliases, full titles, or Sefaria refs…")
        self.filter_edit.textChanged.connect(self._refresh_table)
        layout.addWidget(self.filter_edit)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Alias / Short Name", "Full Source Title", "Sefaria Ref", "Notes"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        layout.addWidget(self.table, 1)

        form = QFormLayout()
        self.alias_edit = QLineEdit()
        self.alias_edit.setLayoutDirection(Qt.RightToLeft)
        self.alias_edit.setPlaceholderText("e.g. תניא")
        self.full_edit = QLineEdit()
        self.full_edit.setLayoutDirection(Qt.RightToLeft)
        self.full_edit.setPlaceholderText("e.g. לקוטי אמרים תניא")
        self.sef_edit = QLineEdit()
        self.sef_edit.setPlaceholderText("Optional: e.g. Tanya")
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("Optional note")
        form.addRow("Alias / Short Name:", self.alias_edit)
        form.addRow("Full Source Title:", self.full_edit)
        form.addRow("Sefaria Ref:", self.sef_edit)
        form.addRow("Notes:", self.notes_edit)
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.add_save_btn = QPushButton("Add / Save Alias")
        self.add_save_btn.setProperty("primary", True)
        self.add_save_btn.clicked.connect(self._save_entry)
        self.new_btn = QPushButton("New")
        self.new_btn.clicked.connect(self._clear_form)
        self.del_btn = QPushButton("Delete Selected")
        self.del_btn.clicked.connect(self._delete_selected)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.add_save_btn)
        btn_row.addWidget(self.new_btn)
        btn_row.addWidget(self.del_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        self._rows: List[Dict] = []
        self._refresh_table()
        if prefill_alias:
            self.alias_edit.setText(prefill_alias.strip())
            self.full_edit.setFocus()

    def _refresh_table(self) -> None:
        self._rows = list_source_aliases(self.filter_edit.text().strip())
        self.table.setRowCount(len(self._rows))
        for i, r in enumerate(self._rows):
            self.table.setItem(i, 0, QTableWidgetItem(str(r.get("alias", ""))))
            self.table.setItem(i, 1, QTableWidgetItem(str(r.get("full_title", ""))))
            self.table.setItem(i, 2, QTableWidgetItem(str(r.get("sefaria_ref", ""))))
            self.table.setItem(i, 3, QTableWidgetItem(str(r.get("notes", ""))))

    def _on_row_selected(self) -> None:
        sel = self.table.currentRow()
        if 0 <= sel < len(self._rows):
            row = self._rows[sel]
            self._editing_id = int(row["id"])
            self.alias_edit.setText(str(row.get("alias", "")))
            self.full_edit.setText(str(row.get("full_title", "")))
            self.sef_edit.setText(str(row.get("sefaria_ref", "")))
            self.notes_edit.setText(str(row.get("notes", "")))

    def _clear_form(self) -> None:
        self._editing_id = None
        self.alias_edit.clear()
        self.full_edit.clear()
        self.sef_edit.clear()
        self.notes_edit.clear()
        self.table.clearSelection()

    def _save_entry(self) -> None:
        alias = self.alias_edit.text().strip()
        full_title = self.full_edit.text().strip()
        sef_ref = self.sef_edit.text().strip()
        notes = self.notes_edit.text().strip()
        if not alias or not full_title:
            QMessageBox.warning(self, "Missing Fields", "Please enter both an Alias and a Full Source Title.")
            return
        try:
            upsert_source_alias(alias, full_title, sef_ref, notes, alias_id=self._editing_id)
            invalidate_source_lookup_cache([alias, full_title, sef_ref])
            self._clear_form()
            self._refresh_table()
        except Exception as exc:
            QMessageBox.critical(self, "Could Not Save Alias", str(exc))

    def _delete_selected(self) -> None:
        sel = self.table.currentRow()
        if not (0 <= sel < len(self._rows)):
            return
        row = self._rows[sel]
        delete_source_alias(int(row["id"]))
        invalidate_source_lookup_cache([row.get("alias", ""), row.get("full_title", ""), row.get("sefaria_ref", "")])
        self._clear_form()
        self._refresh_table()


class SourcesSidebar(QWidget):
    """Dockable AI smart Torah source lookup sidebar with Sefaria-style Meforshim tab."""

    paste_requested = Signal(str)
    insert_footnote_requested = Signal(str, str)

    def __init__(self, editor_widget, parent=None):
        super().__init__(parent)
        self.editor = editor_widget
        self._worker: Optional[SourceLookupWorker] = None
        self._mef_worker: Optional[MeforshimWorker] = None
        self._next_workers: List[NextTextWorker] = []
        self._meforshim_groups: Dict[str, List[Dict]] = {}
        self._dismissed_refs: set = set()
        self._last_scanned_hash: str = ""
        self._detected_refs: List[str] = []
        self._single_workers: List[_SingleRefFetchWorker] = []

        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(2500)
        self._live_timer.timeout.connect(self._run_live_detection)

        self._build_ui()
        if hasattr(self.editor, "document_changed"):
            self.editor.document_changed.connect(self._schedule_live_detection)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        # --- Tab 1: Sources Search ---
        search_tab = QWidget()
        st_layout = QVBoxLayout(search_tab)

        search_row = QHBoxLayout()
        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText("e.g., Berachos 2a, Rashi on Berakhot 2a, or a question…")
        self.query_input.returnPressed.connect(self._manual_search)
        search_btn = QPushButton("Find")
        search_btn.setProperty("primary", True)
        search_btn.clicked.connect(self._manual_search)
        search_row.addWidget(self.query_input, 1)
        search_row.addWidget(search_btn)
        st_layout.addLayout(search_row)

        opts_row = QHBoxLayout()
        self.ai_smart_cb = QCheckBox("AI Smart Search")
        self.ai_smart_cb.setChecked(True)
        self.live_detect_cb = QCheckBox("Live Detect (~2.5s)")
        self.live_detect_cb.setChecked(bool(load_config().get("live_ref_detection", True)))
        self.live_detect_cb.setToolTip("Automatically scan your Ha'ara 2.5 seconds after typing pauses")
        self.live_detect_cb.toggled.connect(self._on_live_detect_toggled)
        self.strip_niqqud_cb = QCheckBox("No niqqud/punct")
        self.strip_niqqud_cb.setChecked(bool(load_config().get("strip_quote_niqqud_and_punct", True)))
        self.strip_niqqud_cb.setToolTip("Quote text without Hebrew nekudos, cantillation marks, or punctuation (preserves acronyms like רמב\"ם and וכו')")
        self.strip_niqqud_cb.toggled.connect(self._on_strip_niqqud_toggled)
        opts_row.addWidget(self.ai_smart_cb)
        opts_row.addWidget(self.live_detect_cb)
        st_layout.addLayout(opts_row)
        st_layout.addWidget(self.strip_niqqud_cb)

        self.detected_frame = QFrame()
        self.detected_frame.setObjectName("Card")
        df_layout = QVBoxLayout(self.detected_frame)
        df_layout.setContentsMargins(6, 5, 6, 5)
        df_layout.setSpacing(3)
        df_hdr = QHBoxLayout()
        df_hdr.addWidget(QLabel("<b>Detected in Ha'ara</b>"))
        df_hdr.addStretch(1)
        df_layout.addLayout(df_hdr)
        self.detected_list_layout = QVBoxLayout()
        self.detected_list_layout.setSpacing(2)
        df_layout.addLayout(self.detected_list_layout)
        self.detected_frame.setVisible(False)
        st_layout.addWidget(self.detected_frame)

        scan_row = QHBoxLayout()
        scan_doc_btn = QPushButton("Scan Document")
        scan_doc_btn.clicked.connect(self._scan_document)
        scan_sel_btn = QPushButton("Lookup Selection")
        scan_sel_btn.clicked.connect(self._lookup_selection)
        edit_aliases_btn = QPushButton("Edit Sources / Aliases")
        edit_aliases_btn.clicked.connect(lambda: self._open_aliases_dialog(""))
        scan_row.addWidget(scan_doc_btn)
        scan_row.addWidget(scan_sel_btn)
        scan_row.addWidget(edit_aliases_btn)
        st_layout.addLayout(scan_row)

        self.status_label = QLabel("Cached & concurrent Sefaria + local EPUB bank lookup.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #5F6770; font-size: 11px;")
        st_layout.addWidget(self.status_label)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.cards_container = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(self.cards_container)
        st_layout.addWidget(self.scroll, 1)

        self.tabs.addTab(search_tab, "Search")

        # --- Tab 2: Sefaria-style Meforshim / Commentaries ---
        mef_tab = QWidget()
        m_layout = QVBoxLayout(mef_tab)

        self.mef_header = QLabel("Click <b>Meforshim ▾</b> on any Sefaria source card to load Rashi, Tosafot, Maharsha, Ramban, etc.")
        self.mef_header.setWordWrap(True)
        self.mef_header.setStyleSheet("color: #1E3A5F; font-size: 12px;")
        m_layout.addWidget(self.mef_header)

        # Commentator count badges area
        self.mef_badges_scroll = QScrollArea()
        self.mef_badges_scroll.setWidgetResizable(True)
        self.mef_badges_scroll.setMaximumHeight(95)
        self.mef_badges_container = QWidget()
        self.mef_badges_layout = QVBoxLayout(self.mef_badges_container)
        self.mef_badges_layout.setAlignment(Qt.AlignTop)
        self.mef_badges_scroll.setWidget(self.mef_badges_container)
        m_layout.addWidget(self.mef_badges_scroll)

        # Selected commentator entries area
        self.mef_entries_scroll = QScrollArea()
        self.mef_entries_scroll.setWidgetResizable(True)
        self.mef_entries_container = QWidget()
        self.mef_entries_layout = QVBoxLayout(self.mef_entries_container)
        self.mef_entries_layout.setAlignment(Qt.AlignTop)
        self.mef_entries_scroll.setWidget(self.mef_entries_container)
        m_layout.addWidget(self.mef_entries_scroll, 1)

        self.tabs.addTab(mef_tab, "Meforshim")

    def _on_strip_niqqud_toggled(self, checked: bool) -> None:
        cfg = load_config()
        cfg["strip_quote_niqqud_and_punct"] = bool(checked)
        save_config(cfg)

    def _on_live_detect_toggled(self, checked: bool) -> None:
        cfg = load_config()
        cfg["live_ref_detection"] = bool(checked)
        save_config(cfg)
        if checked:
            self._last_scanned_hash = ""
            self._schedule_live_detection()
        else:
            self._live_timer.stop()

    def reset_dismissed_refs(self, _path: str = "") -> None:
        self._dismissed_refs.clear()
        self._last_scanned_hash = ""
        self._detected_refs = []
        self._render_detected_refs()
        if hasattr(self, "live_detect_cb") and self.live_detect_cb.isChecked():
            self._live_timer.start()

    def _schedule_live_detection(self) -> None:
        if hasattr(self, "live_detect_cb") and self.live_detect_cb.isChecked():
            self._live_timer.start()

    def _run_live_detection(self) -> None:
        if not self.live_detect_cb.isChecked():
            return
        text = self.editor.get_plain_text()
        digest = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()
        if digest == self._last_scanned_hash:
            return
        self._last_scanned_hash = digest
        raw_refs = detect_torah_references(text, max_refs=10)
        self._detected_refs = filter_dismissed_refs(raw_refs, self._dismissed_refs)
        self._render_detected_refs()

    def _dismiss_ref(self, ref_text: str) -> None:
        norm = ref_text.strip().lower()
        if norm:
            self._dismissed_refs.add(norm)
        self._detected_refs = filter_dismissed_refs(self._detected_refs, self._dismissed_refs)
        self._render_detected_refs()

    def _render_detected_refs(self) -> None:
        self._clear_layout(self.detected_list_layout)
        if not self._detected_refs:
            self.detected_frame.setVisible(False)
            return
        self.detected_frame.setVisible(True)
        for ref in self._detected_refs:
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(3)

            ref_btn = QPushButton(ref)
            ref_btn.setStyleSheet("text-align: left; font-size: 11px; padding: 2px 6px;")
            ref_btn.setToolTip(f"Look up {ref}")
            ref_btn.clicked.connect(lambda _c=False, r=ref: self._start_lookup([r]))

            exp_btn = QPushButton("⤢")
            exp_btn.setFixedWidth(26)
            exp_btn.setToolTip(f"Open {ref} in large RTL Reader popup")
            exp_btn.clicked.connect(lambda _c=False, r=ref: self._open_reader_for_ref(r))

            dis_btn = QPushButton("×")
            dis_btn.setFixedWidth(26)
            dis_btn.setToolTip(f"Dismiss {ref} for this document")
            dis_btn.clicked.connect(lambda _c=False, r=ref: self._dismiss_ref(r))

            rl.addWidget(ref_btn, 1)
            rl.addWidget(exp_btn)
            rl.addWidget(dis_btn)
            self.detected_list_layout.addWidget(row)

    def _open_reader_dialog(self, card_data: Dict) -> None:
        dlg = SourceReaderDialog(card_data, parent=self)
        dlg.paste_requested.connect(self.paste_requested.emit)
        dlg.insert_footnote_requested.connect(self.insert_footnote_requested.emit)
        dlg.exec()

    def _open_reader_for_ref(self, ref_query: str) -> None:
        self.status_label.setText(f"Opening reader for {ref_query}…")
        w = _SingleRefFetchWorker(ref_query, parent=self)
        w.loaded.connect(lambda data: (self.status_label.setText(""), self._open_reader_dialog(data)))
        w.failed.connect(lambda r: self.status_label.setText(f"Could not fetch '{r}' for reader popup."))
        self._single_workers.append(w)
        w.start()

    def _clear_layout(self, target_layout) -> None:
        while target_layout.count():
            item = target_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    def _manual_search(self) -> None:
        q = self.query_input.text().strip()
        if q:
            self._start_lookup([q])

    def _lookup_selection(self) -> None:
        sel = self.editor.get_selected_text().strip()
        if not sel:
            self.status_label.setText("Highlight a reference or question in the editor first.")
            return
        refs = detect_torah_references(sel) or [sel[:120]]
        self.query_input.setText(refs[0])
        self._start_lookup(refs)

    def _scan_document(self) -> None:
        refs = detect_torah_references(self.editor.get_plain_text(), max_refs=8)
        if not refs:
            self.status_label.setText("No Torah references auto-detected. Try typing a query above.")
            return
        self.status_label.setText(f"Found: {', '.join(refs[:5])}")
        self._start_lookup(refs)

    def _open_aliases_dialog(self, prefill: str = "") -> None:
        dlg = SourceAliasesDialog(prefill_alias=prefill, parent=self)
        dlg.exec()

    def _start_lookup(self, queries: List[str]) -> None:
        self._last_queries = list(queries)
        self.tabs.setCurrentIndex(0)
        self._clear_layout(self.cards_layout)
        self.status_label.setText("Searching Sefaria & Local Bank…")
        self._worker = SourceLookupWorker(
            queries, use_ai_smart=self.ai_smart_cb.isChecked(), parent=self
        )
        self._worker.results_ready.connect(self._render_results)
        self._worker.start()

    def _render_results(self, results: List[Dict], note: str) -> None:
        self._clear_layout(self.cards_layout)
        if not results:
            self.status_label.setText("No matching sources found. Try rephrasing, adding an alias, or adding books to PDF Bank.")
            last_q = (getattr(self, "_last_queries", None) or [""])[0]
            if last_q:
                hint_btn = QPushButton(f'Edit Alias for "{last_q[:30]}"')
                hint_btn.clicked.connect(lambda _c=False, q=last_q: self._open_aliases_dialog(q))
                self.cards_layout.addWidget(hint_btn)
            return
        prefix = f"{note} — " if note else ""
        self.status_label.setText(f"{prefix}Showing {len(results)} source(s) (full quotes):")
        for res in results:
            self.cards_layout.addWidget(self._make_card(res))

    def _open_meforshim(self, target_ref: str) -> None:
        self.tabs.setCurrentIndex(1)
        self._clear_layout(self.mef_badges_layout)
        self._clear_layout(self.mef_entries_layout)
        self.mef_header.setText(f"Loading Meforshim for <b>{target_ref}</b>…")
        self._mef_worker = MeforshimWorker(target_ref, parent=self)
        self._mef_worker.loaded.connect(self._on_meforshim_loaded)
        self._mef_worker.start()

    def _on_meforshim_loaded(self, target_ref: str, groups: Dict[str, List[Dict]]) -> None:
        self._meforshim_groups = groups
        self._clear_layout(self.mef_badges_layout)
        self._clear_layout(self.mef_entries_layout)
        if not groups:
            self.mef_header.setText(f"No linked Meforshim found on Sefaria for <b>{target_ref}</b>.")
            return

        total = sum(len(v) for v in groups.values())
        self.mef_header.setText(f"<b>{target_ref}</b> — {len(groups)} commentator(s), {total} piece(s):")

        # Arrange commentator buttons cleanly in rows of 2
        row_widget = None
        row_layout = None
        for idx, (name, items) in enumerate(groups.items()):
            if idx % 2 == 0:
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(0, 0, 0, 0)
                self.mef_badges_layout.addWidget(row_widget)
            btn = QPushButton(f"{name} ({len(items)})")
            btn.setStyleSheet("font-size: 11px; padding: 4px 8px;")
            btn.clicked.connect(lambda _c=False, n=name: self._show_commentator(n))
            row_layout.addWidget(btn)

        # Auto-open the top prioritized commentator (e.g., Rashi)
        first_name = next(iter(groups.keys()))
        self._show_commentator(first_name)

    def _show_commentator(self, commentator_name: str) -> None:
        self._clear_layout(self.mef_entries_layout)
        items = self._meforshim_groups.get(commentator_name, [])
        if not items:
            return
        for entry in items:
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 8, 8, 8)
            hdr = QLabel(f'<b>{entry["title"]}</b>')
            hdr.setWordWrap(True)
            cl.addWidget(hdr)

            box = QTextEdit()
            box.setReadOnly(True)
            box.setLayoutDirection(Qt.RightToLeft)
            box.setPlainText(_format_quote_text(entry["text"]))
            box.setMinimumHeight(85)
            box.setMaximumHeight(220)
            box.setStyleSheet("background: #FFFDF9; border: 1px solid #EDE6D8; font-size: 13px;")
            cl.addWidget(box)

            b_row = QHBoxLayout()
            p_btn = QPushButton("Paste Quote")
            p_btn.setProperty("primary", True)
            p_btn.clicked.connect(
                lambda _c=False, e=entry: self.paste_requested.emit(f"{e['title']}:\n{_format_quote_text(e['text'])}\n")
            )
            fn_btn = QPushButton("Insert as Ha'ara")
            fn_btn.clicked.connect(
                lambda _c=False, e=entry: self.insert_footnote_requested.emit(e["title"], _format_quote_text(e["text"]))
            )
            b_row.addWidget(p_btn)
            b_row.addWidget(fn_btn)
            cl.addLayout(b_row)
            self.mef_entries_layout.addWidget(card)

    def _make_card(self, res: Dict) -> QFrame:
        card_data = dict(res)
        card = QFrame()
        card.setObjectName("Card")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(8, 8, 8, 8)

        badge_color = "#1E3A5F" if card_data["source_type"] == "Sefaria" else "#1E6F43"
        hdr_row = QHBoxLayout()
        header = QLabel(
            f'<span style="color:{badge_color}; font-weight:bold;">[{card_data["source_type"]}]</span> '
            f'<b>{card_data["title"]}</b>'
        )
        header.setWordWrap(True)
        header.setLayoutDirection(Qt.RightToLeft)
        hdr_row.addWidget(header, 1)

        expand_btn = QPushButton("⤢")
        expand_btn.setFixedWidth(28)
        expand_btn.setToolTip("Open in large RTL Reader popup (with A+/A- zoom & Meforshim)")
        expand_btn.clicked.connect(lambda _c=False, cd=card_data: self._open_reader_dialog(cd))
        hdr_row.addWidget(expand_btn)

        dismiss_card_btn = QPushButton("×")
        dismiss_card_btn.setFixedWidth(28)
        dismiss_card_btn.setToolTip("Dismiss this source card")
        def _dismiss_card(_c=False, cd=card_data, w=card):
            ref_key = cd.get("ref") or cd.get("title") or ""
            if ref_key:
                self._dismiss_ref(ref_key)
            w.setParent(None)
            w.deleteLater()
        dismiss_card_btn.clicked.connect(_dismiss_card)
        hdr_row.addWidget(dismiss_card_btn)

        c_layout.addLayout(hdr_row)

        if card_data.get("broad_note"):
            bn_lbl = QLabel(card_data["broad_note"])
            bn_lbl.setWordWrap(True)
            bn_lbl.setStyleSheet("color: #8A5A10; background: #FFF8E7; border: 1px solid #F0D9A8; border-radius: 4px; padding: 3px 6px; font-size: 11px;")
            c_layout.addWidget(bn_lbl)

        quote_box = QTextEdit()
        quote_box.setReadOnly(True)
        quote_box.setLayoutDirection(Qt.RightToLeft)
        quote_box.setPlainText(_format_quote_text(card_data["full_text"]))
        quote_box.setMinimumHeight(110)
        quote_box.setMaximumHeight(240)
        quote_box.setStyleSheet("background: #FFFDF9; border: 1px solid #EDE6D8; font-size: 13px;")
        c_layout.addWidget(quote_box)

        btn_row = QHBoxLayout()
        paste_btn = QPushButton("Paste Quote")
        paste_btn.setProperty("primary", True)
        paste_btn.clicked.connect(
            lambda _c=False, cd=card_data: self.paste_requested.emit(f"{cd['title']}:\n{_format_quote_text(cd['full_text'])}\n")
        )
        fn_btn = QPushButton("Insert as Ha'ara")
        fn_btn.clicked.connect(
            lambda _c=False, cd=card_data: self.insert_footnote_requested.emit(cd["title"], _format_quote_text(cd["full_text"]))
        )
        btn_row.addWidget(paste_btn)
        btn_row.addWidget(fn_btn)
        c_layout.addLayout(btn_row)

        btn_row2 = QHBoxLayout()
        if card_data["source_type"] == "Sefaria":
            prev_lbl, next_lbl = step_ref_labels(card_data.get("ref", ""))
            prev_target = step_torah_ref(card_data.get("ref", ""), -1)
            next_target = step_torah_ref(card_data.get("ref", ""), +1)

            prev_btn = QPushButton(prev_lbl)
            prev_btn.setEnabled(bool(prev_target))
            prev_btn.setToolTip(f"Go to {prev_target}" if prev_target else "No previous unit")
            prev_btn.clicked.connect(
                lambda _c=False, r=prev_target: self._start_lookup([r]) if r else None
            )
            btn_row2.addWidget(prev_btn)

            next_btn = QPushButton(next_lbl)
            next_btn.setEnabled(bool(next_target or card_data.get("is_truncated")))
            next_btn.setToolTip(f"Go to {next_target}" if next_target else "Show more text")

            def _on_next():
                if card_data.get("is_truncated") and card_data.get("untruncated_text"):
                    card_data["full_text"] = card_data["untruncated_text"]
                    card_data["is_truncated"] = False
                    quote_box.setPlainText(_format_quote_text(card_data["full_text"]))
                    return
                if next_target:
                    self._start_lookup([next_target])

            next_btn.clicked.connect(_on_next)
            btn_row2.addWidget(next_btn)
            c_layout.addLayout(btn_row2)

            btn_row3 = QHBoxLayout()
            mef_btn = QPushButton("Meforshim ▾")
            mef_btn.clicked.connect(
                lambda _c=False, r=card_data["ref"]: self._open_meforshim(r)
            )
            btn_row3.addWidget(mef_btn)

            if card_data.get("base_ref"):
                base_btn = QPushButton(f"Base: {card_data['base_ref']}")
                base_btn.clicked.connect(
                    lambda _c=False, b=card_data["base_ref"]: self._start_lookup([b])
                )
                btn_row3.addWidget(base_btn)
            c_layout.addLayout(btn_row3)
        else:
            more_btn = QPushButton("Show More / Next")
            more_btn.setEnabled(bool(card_data.get("has_next") or card_data.get("is_truncated")))

            def load_next():
                if card_data.get("is_truncated") and card_data.get("untruncated_text"):
                    card_data["full_text"] = card_data["untruncated_text"]
                    card_data["is_truncated"] = False
                    quote_box.setPlainText(_format_quote_text(card_data["full_text"]))
                    if not card_data.get("next_ref"):
                        more_btn.setEnabled(False)
                        more_btn.setText("Full section shown")
                    return
                more_btn.setEnabled(False)
                more_btn.setText("Loading…")
                nw = NextTextWorker(dict(card_data), parent=self)

                def on_loaded(nxt: Dict):
                    card_data["full_text"] += f"\n\n— {nxt['title']} —\n{nxt['full_text']}"
                    if nxt.get("next_ref"):
                        card_data["next_ref"] = nxt["next_ref"]
                        more_btn.setEnabled(True)
                        more_btn.setText("Show More / Next")
                    elif "page_num" in nxt:
                        card_data["page_num"] = nxt["page_num"]
                        more_btn.setEnabled(True)
                        more_btn.setText("Show More / Next")
                    else:
                        more_btn.setText("End of section")
                    quote_box.setPlainText(_format_quote_text(card_data["full_text"]))
                    quote_box.verticalScrollBar().setValue(quote_box.verticalScrollBar().maximum())

                nw.loaded.connect(on_loaded)
                nw.failed.connect(lambda: more_btn.setText("No more text"))
                self._next_workers.append(nw)
                nw.start()

            more_btn.clicked.connect(load_next)
            btn_row2.addWidget(more_btn)
            c_layout.addLayout(btn_row2)
        return card
