"""T-052 & T-019: Гейт выпрямления (`require_quad`) и фильтрация Экспертизы (`cps/pipeline_gates.py`).

Изолированный модуль (не раздувает `cps/rugs.py`):
  1. `require_quad`: очереди разметки и поиска элементов (`marks`, `xfind`, `ecl`, `name`, `sch`, `xsame`)
     отдают только ковры с подтверждённым выпрямлением (`qs == "confirmed"` и `quad`).
  2. `filter_expert_rows`: сквозной фильтр для `🎓 Экспертизы` — отсекает `skip`/`not_rug`
     и скрытые дубли двойников (`T-047`).
  3. `filter_want_for_guest`: гостевые токены экспертов видят только вкладки `🎓 Экспертизы`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set

ELEMENT_QUEUE_KINDS: Set[str] = {"marks", "xfind", "ecl", "name", "sch", "xsame"}
EXPERT_ONLY_KINDS: Set[str] = {"ecl", "name", "sch", "comp", "cdup", "i18n"}


def has_confirmed_quad(row: Optional[Dict[str, Any]]) -> bool:
    """Return True if the rug has a confirmed 4-corner rectification quad."""
    if not row:
        return False
    if row.get("use") == "skip" or row.get("dead"):
        return False
    if row.get("qs") != "confirmed":
        return False
    q = row.get("quad")
    return bool(isinstance(q, (list, tuple)) and len(q) == 4)


def filter_queue_require_quad(
    items: Sequence[Dict[str, Any]],
    rows_by_id: Dict[str, Dict[str, Any]],
    kind: str,
) -> List[Dict[str, Any]]:
    """Keep only items whose rug(s) have confirmed `quad` when `kind` is an element queue."""
    if kind not in ELEMENT_QUEUE_KINDS:
        return list(items)
    out: List[Dict[str, Any]] = []
    for it in items:
        rid = it.get("rid")
        if rid:
            if not has_confirmed_quad(rows_by_id.get(str(rid))):
                continue
        # For grouped cards (e.g. ecl/xfind/xsame with items[]), keep only rectified sub-items
        sub_items = it.get("items")
        if isinstance(sub_items, list) and sub_items:
            kept_sub = []
            for s in sub_items:
                s_rid = str(s.get("rid") or rid or "")
                if not s_rid or has_confirmed_quad(rows_by_id.get(s_rid)):
                    kept_sub.append(s)
            if not kept_sub:
                continue
            if len(kept_sub) != len(sub_items):
                it = {**it, "items": kept_sub}
        out.append(it)
    return out


def filter_expert_rows(
    rows: Sequence[Dict[str, Any]],
    hidden_duplicates: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """T-019: Keep only clean, non-duplicate, whole rugs for Expert mode."""
    hidden = hidden_duplicates or set()
    out: List[Dict[str, Any]] = []
    for r in rows:
        rid = str(r.get("id") or "")
        if not rid or rid in hidden:
            continue
        if r.get("dead") or r.get("use") == "skip":
            continue
        if (r.get("frame") or "").strip().lower() not in ("", "whole"):
            # Skip explicit non-whole frames (not_rug/detail/multi/cropped)
            continue
        out.append(r)
    return out


def filter_want_for_guest(want: Sequence[str], is_guest: bool) -> List[str]:
    """T-019: Restrict guest invite tokens strictly to Expert tabs."""
    if not is_guest:
        return list(want)
    filtered = [k for k in want if k in EXPERT_ONLY_KINDS]
    return filtered or ["ecl", "name", "sch"]
