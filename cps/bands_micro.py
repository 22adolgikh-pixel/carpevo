"""T-082 (from T-040): Border bands (`layout.bands`) micro-markup queue for /m.

Serves rectified carpets that already have a confirmed `layout.field` (and are not
`nofield`), but lack confirmed `layout.bands`, so operators/experts can quickly mark
border strip cuts & ring roles (`main`, `minor`, `stripe`, `end`).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_RING_KINDS = {"main", "minor", "stripe", "end"}


def next_bands_item(
    d_rugs: str,
    log_path: str,
) -> Dict[str, Any]:
    """Return the next carpet with `field` needing border band (`cuts`/`rings`) markup."""
    done_ids = set()
    if os.path.exists(log_path):
        try:
            with open(log_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        if rec.get("rid"):
                            done_ids.add(str(rec["rid"]))
        except Exception:
            pass

    candidates: List[Dict[str, Any]] = []
    if os.path.isdir(d_rugs):
        for fn in sorted(os.listdir(d_rugs)):
            if not fn.endswith(".json"):
                continue
            rid = fn[:-5]
            if rid in done_ids:
                continue
            try:
                r = json.loads(Path(d_rugs, fn).read_text(encoding="utf-8"))
            except Exception:
                continue
            if r.get("hidden") or r.get("skip"):
                continue
            layout = r.get("layout") or {}
            if layout.get("nofield") or not layout.get("field"):
                continue
            bands = layout.get("bands") or {}
            if bands.get("status") == "ok" and bands.get("cuts"):
                continue
            candidates.append({
                "id": rid,
                "title": r.get("title") or rid,
                "school": r.get("school") or "",
                "field": layout.get("field"),
                "suggested_cuts": bands.get("cuts") or [0.22, 0.78],
                "suggested_rings": bands.get("rings") or ["stripe", "main", "minor"],
            })

    if not candidates:
        return {"done": True, "item": None, "remaining": 0}
    return {"done": False, "item": candidates[0], "remaining": len(candidates)}


def submit_bands_vote(
    rid: str,
    *,
    cuts: List[float],
    rings: List[str],
    who: str = "operator",
    decision: str = "ok",
    d_rugs: str,
    log_path: str,
) -> Dict[str, Any]:
    """Validate and save a border bands decision to the rug card and audit log."""
    if decision not in ("ok", "skip", "nofield"):
        return {"ok": False, "error": "invalid_decision"}
    clean_cuts = sorted(round(float(c), 4) for c in cuts if 0.0 < float(c) < 1.0)
    clean_rings = [str(r).strip().lower() for r in rings if str(r).strip().lower() in ALLOWED_RING_KINDS]

    if decision == "ok" and (not clean_cuts or len(clean_rings) != len(clean_cuts) + 1):
        return {"ok": False, "error": "rings_must_equal_cuts_plus_one"}

    rug_path = Path(d_rugs) / f"{rid}.json"
    if not rug_path.exists():
        return {"ok": False, "error": "rug_not_found"}

    ts = int(time.time())
    if decision == "ok":
        r = json.loads(rug_path.read_text(encoding="utf-8"))
        layout = r.setdefault("layout", {})
        layout["bands"] = {
            "cuts": clean_cuts,
            "rings": clean_rings,
            "status": "ok",
            "by": str(who or "operator"),
            "t": ts,
        }
        r["updated"] = ts
        rug_path.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    rec = {"rid": rid, "decision": decision, "cuts": clean_cuts, "rings": clean_rings, "by": who, "t": ts}
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"ok": True, "record": rec}
