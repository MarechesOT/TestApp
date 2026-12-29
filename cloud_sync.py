"""Free Online Database Sync (via Google Sheets Apps Script Web App) & Auto-Tagging
for Ma'areches Kovetz Ha'aros.

Local SQLite (`data/history.db` -> `haaros_records`) always stays the fast,
offline-first copy. When `cloud_db_url` is set in Settings, records can be
synced to any free Google Sheet using the included `google_sheets_sync.gs`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import requests

from db import (
    list_haara_records,
    mark_haara_record_synced,
    upsert_haara_record,
)


def _clean_url(web_app_url: str) -> str:
    url = (web_app_url or "").strip()
    if not url:
        raise ValueError("Online Database URL is not configured in Settings.")
    return url


def pull_records(web_app_url: str, timeout: int = 20) -> List[Dict[str, Any]]:
    """Pull all Ha'aros records from the Google Sheets Web App."""
    url = _clean_url(web_app_url)
    resp = requests.get(url, params={"action": "list"}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if data.get("ok") is False:
            raise RuntimeError(str(data.get("error") or "Remote DB returned an error"))
        return list(data.get("records") or [])
    return []


def push_record(web_app_url: str, record: Dict[str, Any], timeout: int = 20) -> Dict[str, Any]:
    """Upsert a single Ha'aros record into the Google Sheets Web App."""
    url = _clean_url(web_app_url)
    payload = {
        "action": "upsert",
        "record": {
            "id": str(record.get("id", "")),
            "name": str(record.get("name", "")),
            "title": str(record.get("title", "")),
            "body": str(record.get("body", "")),
            "haaros_json": (
                record["haaros_json"]
                if isinstance(record.get("haaros_json"), str)
                else json.dumps(record.get("haaros_json") or [], ensure_ascii=False)
            ),
            "tags": str(record.get("tags", "")),
            "updated_at": str(record.get("updated_at", "")),
        },
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and data.get("ok") is False:
        raise RuntimeError(str(data.get("error") or "Remote DB upsert failed"))
    return data if isinstance(data, dict) else {"ok": True}


def delete_remote_record(web_app_url: str, record_id: str, timeout: int = 20) -> Dict[str, Any]:
    """Delete a record by ID from the Google Sheets Web App."""
    url = _clean_url(web_app_url)
    resp = requests.post(url, json={"action": "delete", "id": str(record_id)}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and data.get("ok") is False:
        raise RuntimeError(str(data.get("error") or "Remote DB delete failed"))
    return data if isinstance(data, dict) else {"ok": True}


def sync_with_online_db(web_app_url: str, timeout: int = 20) -> Dict[str, Any]:
    """Two-way merge between local SQLite haaros_records and Google Sheets Web App.

    Uses `updated_at` ISO timestamp for simple last-write-wins reconciliation.
    """
    remote_rows = pull_records(web_app_url, timeout=timeout)
    remote_by_id = {str(r.get("id", "")): r for r in remote_rows if r.get("id")}
    local_rows = list_haara_records(limit=5000)
    local_by_id = {str(r["id"]): r for r in local_rows}

    pulled = 0
    pushed = 0
    updated_local = 0

    # 1. Pull new or newer remote records into SQLite
    for rid, rem in remote_by_id.items():
        loc = local_by_id.get(rid)
        rem_ts = str(rem.get("updated_at", "") or "")
        loc_ts = str(loc.get("updated_at", "") or "") if loc else ""
        if not loc or (rem_ts and rem_ts > loc_ts):
            raw_haaros = rem.get("haaros_json", "[]")
            if isinstance(raw_haaros, str):
                try:
                    haaros_list = json.loads(raw_haaros) if raw_haaros.strip() else []
                except Exception:
                    haaros_list = []
            elif isinstance(raw_haaros, list):
                haaros_list = raw_haaros
            else:
                haaros_list = []
            upsert_haara_record(
                name=str(rem.get("name", "") or ""),
                title=str(rem.get("title", "") or ""),
                body=str(rem.get("body", "") or ""),
                haaros_list=haaros_list,
                tags=str(rem.get("tags", "") or ""),
                record_id=rid,
                updated_at=rem_ts or None,
                synced_at=rem_ts or "",
            )
            if loc:
                updated_local += 1
            else:
                pulled += 1

    # 2. Push local-only or newer local records to remote
    for rid, loc in local_by_id.items():
        rem = remote_by_id.get(rid)
        loc_ts = str(loc.get("updated_at", "") or "")
        rem_ts = str(rem.get("updated_at", "") or "") if rem else ""
        if not rem or (loc_ts and loc_ts > rem_ts):
            push_record(web_app_url, loc, timeout=timeout)
            mark_haara_record_synced(rid, loc_ts or None)
            pushed += 1

    return {
        "pulled": pulled,
        "updated_local": updated_local,
        "pushed": pushed,
        "total_remote": len(remote_by_id),
    }


# ---------------------------------------------------------------------------
# Auto-Tagging (Torah sources + optional AI subject tags)
# ---------------------------------------------------------------------------

def auto_tag_from_sources(
    title: str,
    body: str,
    haaros_list: Optional[List[Dict[str, Any]]] = None,
    max_tags: int = 8,
) -> List[str]:
    """Generate clean comma-ready tags from detected Torah references and Ha'aros sources."""
    tags: List[str] = []
    seen = set()

    def _add(tag: str) -> None:
        clean = " ".join((tag or "").strip().split())
        if not clean or len(clean) < 2:
            return
        key = clean.lower()
        if key not in seen and len(tags) < max_tags:
            seen.add(key)
            tags.append(clean)

    # Pull source labels directly from inline/extra ha'aros first
    for h in haaros_list or []:
        if isinstance(h, dict) and h.get("source"):
            _add(str(h["source"]))

    combined = "\n".join(
        [
            title or "",
            body or "",
            "\n".join(str(h.get("text", "")) for h in (haaros_list or []) if isinstance(h, dict)),
        ]
    )

    try:
        from sources_sidebar import detect_torah_references

        for ref in detect_torah_references(combined, max_refs=max_tags):
            _add(ref)
    except Exception:
        pass

    return tags


def ai_auto_tag_suggestions(
    title: str,
    body: str,
    haaros_list: Optional[List[Dict[str, Any]]] = None,
    max_tags: int = 8,
) -> List[str]:
    """Combine source-based tags with optional AI subject tags (gracefully falls back)."""
    tags = auto_tag_from_sources(title, body, haaros_list, max_tags=max_tags)
    seen = {t.lower() for t in tags}

    sample = (title or "") + "\n" + (body or "")
    sample = sample.strip()[:2500]
    if not sample or len(tags) >= max_tags:
        return tags

    try:
        from ai_client import generate_text

        prompt = (
            "Return 2 to 4 very short comma-separated subject tags (Hebrew or English, 1-3 words each) "
            "for this Torah Ha'ara note. Output ONLY the comma-separated tags with no extra text.\n\n"
            f"Title: {title}\n"
            f"Text:\n{sample}"
        )
        raw, _meta = generate_text(
            prompt=prompt,
            system_instruction="You categorize Torah scholarly notes with concise tags.",
        )
        for part in re.split(r"[,;\n•]+", raw or ""):
            clean = part.strip(" .-*#\"'")
            if clean and 2 <= len(clean) <= 32 and clean.lower() not in seen:
                tags.append(clean)
                seen.add(clean.lower())
                if len(tags) >= max_tags:
                    break
    except Exception:
        # Offline / no API key: return pure source-based tags silently
        pass

    return tags
