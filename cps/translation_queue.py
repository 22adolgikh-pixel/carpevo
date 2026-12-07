"""T-016: Human translation verification queue for dictionary.json in /m.

Scripts NEVER set translation_status='verified' automatically; only explicit
human reviewer decisions ('approve' / 'edit') with a non-empty reviewer ID
record verification in the audit log and update the entry.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _load_dict(dict_path: str) -> tuple[Any, List[Dict[str, Any]]]:
    with open(dict_path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        return raw, raw["items"]
    return raw, raw if isinstance(raw, list) else []


def next_translation_item(
    dict_path: str = "cps/models/dictionary.json",
    log_path: str = "data/translation_reviews.jsonl",
    skip_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Return the next dictionary item needing human az/en/ru translation verification."""
    _, items = _load_dict(dict_path)
    reviewed_ids = set(skip_ids or [])
    if os.path.exists(log_path):
        try:
            with open(log_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("id"):
                            reviewed_ids.add(str(rec["id"]))
                    except Exception:
                        continue
        except Exception:
            pass

    pending = [
        it for it in items
        if it.get("translation_status") != "verified" and str(it.get("id")) not in reviewed_ids
    ]
    total_unverified = sum(1 for it in items if it.get("translation_status") != "verified")
    total_verified = len(items) - total_unverified

    if not pending:
        return {
            "done": True,
            "item": None,
            "stats": {
                "total": len(items),
                "verified": total_verified,
                "unverified": total_unverified,
                "remaining_in_queue": 0,
            },
        }

    # Prioritize drafts and showcase/top concepts first
    pending.sort(key=lambda x: (0 if x.get("translation_status") == "draft" else 1, str(x.get("id"))))
    it = pending[0]
    names_i18n = it.get("names_i18n") or {}
    return {
        "done": False,
        "item": {
            "id": it.get("id"),
            "type": it.get("type"),
            "az": names_i18n.get("az") or it.get("az") or "",
            "en": names_i18n.get("en") or it.get("en") or "",
            "ru": names_i18n.get("ru") or it.get("ru") or "",
            "schools": it.get("schools") or [],
            "translation_status": it.get("translation_status") or "draft",
        },
        "stats": {
            "total": len(items),
            "verified": total_verified,
            "unverified": total_unverified,
            "remaining_in_queue": len(pending),
        },
    }


def submit_translation_vote(
    item_id: str,
    decision: str,
    reviewer: str,
    az: Optional[str] = None,
    en: Optional[str] = None,
    ru: Optional[str] = None,
    dict_path: str = "cps/models/dictionary.json",
    log_path: str = "data/translation_reviews.jsonl",
) -> Dict[str, Any]:
    """Record a human reviewer's verification or edit in audit log and dictionary."""
    reviewer_clean = str(reviewer or "").strip()
    if not reviewer_clean or reviewer_clean.lower() in ("auto", "script", "bot", "system"):
        return {"ok": False, "error": "human_reviewer_required"}
    if decision not in ("approve", "edit", "skip"):
        return {"ok": False, "error": "invalid_decision"}

    raw, items = _load_dict(dict_path)
    target = next((it for it in items if str(it.get("id")) == str(item_id)), None)
    if not target:
        return {"ok": False, "error": "not_found"}

    ts = _utc_now()
    if decision in ("approve", "edit"):
        names_i18n = dict(target.get("names_i18n") or {})
        if az and az.strip():
            target["az"] = az.strip()
            names_i18n["az"] = az.strip()
        if en and en.strip():
            target["en"] = en.strip()
            names_i18n["en"] = en.strip()
        if ru and ru.strip():
            target["ru"] = ru.strip()
            names_i18n["ru"] = ru.strip()
        target["names_i18n"] = names_i18n
        target["translation_status"] = "verified"
        target["verified_by"] = reviewer_clean
        target["verified_at"] = ts
        with open(dict_path, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log_rec = {
        "id": str(item_id),
        "decision": decision,
        "reviewer": reviewer_clean,
        "at": ts,
        "az": az,
        "en": en,
        "ru": ru,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_rec, ensure_ascii=False) + "\n")

    return {"ok": True, "id": str(item_id), "status": target.get("translation_status"), "log": log_rec}
