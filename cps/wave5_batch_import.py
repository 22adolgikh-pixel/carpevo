"""T-125: Server-side & CLI importer for Wave 5 Colab batch predictions (`wave5_batch_suggestions.json`)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict


def import_batch_suggestions(
    payload: Dict[str, Any],
    data_dir: str | Path,
    *,
    apply_to_rugs: bool = True,
) -> Dict[str, Any]:
    """Persist Wave 5 batch predictions and non-destructively attach hints to rug JSONs."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    raw_rugs = payload.get("rugs")
    if isinstance(raw_rugs, list):
        rugs_map: Dict[str, Dict[str, Any]] = {
            str(it["rid"]): it for it in raw_rugs if isinstance(it, dict) and it.get("rid")
        }
    elif isinstance(raw_rugs, dict):
        rugs_map = {str(k): v for k, v in raw_rugs.items() if isinstance(v, dict)}
    else:
        raise ValueError("payload must contain 'rugs' dict or list")

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    out_path = data_path / "wave5_batch_suggestions.json"

    merged_rugs = {}
    if payload.get("append") and out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(old, dict) and isinstance(old.get("rugs"), dict):
                merged_rugs.update(old["rugs"])
        except Exception:
            pass
    merged_rugs.update(rugs_map)

    saved_doc = {
        "v": int(payload.get("v") or 1),
        "t": int(payload.get("t") or time.time()),
        "models": payload.get("models") or {},
        "rugs": merged_rugs,
    }
    tmp_out = data_path / f"wave5_batch_suggestions.{os.getpid()}.tmp"
    tmp_out.write_text(json.dumps(saved_doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_out, out_path)

    rugs_updated = 0
    marks_updated = 0
    rugs_dir = data_path / "rugs"
    if apply_to_rugs and rugs_dir.exists():
        for rid, entry in rugs_map.items():
            rpath = rugs_dir / f"{os.path.basename(rid)}.json"
            if not rpath.exists():
                continue
            try:
                r = json.loads(rpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            changed = False
            ss = entry.get("school_suggest")
            if isinstance(ss, dict) and ss.get("school"):
                r["batch_school_suggest"] = ss
                if not r.get("school") and not r.get("school_sim_no") and not r.get("school_suggest"):
                    r["school_suggest"] = {
                        "school": ss["school"],
                        "why": ss.get("why") or "T-115 DINOv3 + структура",
                    }
                changed = True
            mk_map = entry.get("marks")
            if isinstance(mk_map, dict) and mk_map:
                r["batch_marks"] = mk_map
                for m in r.get("marks") or []:
                    mid = str(m.get("id") or "")
                    if mid in mk_map and isinstance(mk_map[mid], dict):
                        hint = mk_map[mid]
                        if hint.get("scheme_cands"):
                            m["scheme_cands"] = hint["scheme_cands"][:5]
                        if hint.get("motif_cands"):
                            m["motif_cands"] = hint["motif_cands"][:5]
                        marks_updated += 1
                        changed = True
            if changed:
                tmp_r = rugs_dir / f"{os.path.basename(rid)}.{os.getpid()}.tmp"
                tmp_r.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(tmp_r, rpath)
                rugs_updated += 1

    return {
        "ok": True,
        "total_rugs": len(merged_rugs),
        "rugs_updated": rugs_updated,
        "marks_updated": marks_updated,
        "path": str(out_path),
    }
