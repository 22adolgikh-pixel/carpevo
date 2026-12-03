"""Studio runtime Gold Pool filter (`T-036`).

Keeps `cps/rugs.py` slim by isolating Gold Pool filtering logic:
excludes skipped/dead/non-whole/low-res/restricted cards from `/api/micro/next?pool=gold`.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Set

_RED_RE = re.compile(r"gans[-_ ]?ruedin|yetkin", re.IGNORECASE)
_GOLD_JSON = Path(__file__).resolve().parents[1] / "data" / "gold_pool.json"


@lru_cache(maxsize=1)
def _gold_ids_from_index() -> TupleSet:
    if not _GOLD_JSON.exists():
        return set(), set()
    try:
        data = json.loads(_GOLD_JSON.read_text(encoding="utf-8"))
        eligible: Set[str] = set()
        red: Set[str] = set()
        for it in data.get("items") or []:
            iid = str(it.get("id") or "")
            if not iid:
                continue
            if it.get("tier") == "red":
                red.add(iid)
            elif it.get("gold_eligible"):
                eligible.add(iid)
        return eligible, red
    except Exception:
        return set(), set()


TupleSet = tuple  # type alias for readability


def is_gold_row(row: Dict[str, Any], min_dim: int = 800) -> bool:
    """Return True if a `_mrow` entry belongs in the Studio Gold Pool."""
    if not row or row.get("dead") or row.get("use") == "skip":
        return False

    rid = str(row.get("id") or "")
    title = str(row.get("title") or "")
    if _RED_RE.search(rid) or _RED_RE.search(title):
        return False

    _, red_ids = _gold_ids_from_index()
    if rid in red_ids:
        return False

    frame = (row.get("frame") or "").strip().lower()
    if frame and frame != "whole":
        return False

    w = row.get("w") or 0
    h = row.get("h") or 0
    if w and h and min(int(w), int(h)) < min_dim:
        return False

    return True


def filter_gold_rows(rows: List[Dict[str, Any]], min_dim: int = 800) -> List[Dict[str, Any]]:
    """Filter `_mrows()` list down to clean, whole, high-res Gold Pool candidates."""
    return [r for r in rows if is_gold_row(r, min_dim=min_dim)]
