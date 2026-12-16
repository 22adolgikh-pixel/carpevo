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
    proposed_added = 0
    rugs_dir = data_path / "rugs"

    def _box_iou(a: Any, b: Any) -> float:
        if not (isinstance(a, list) and isinstance(b, list) and len(a) == 4 and len(b) == 4):
            return 0.0
        ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[0]) + float(a[2]), float(a[1]) + float(a[3])
        bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[0]) + float(b[2]), float(b[1]) + float(b[3])
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        denom = area_a + area_b - inter
        return inter / denom if denom > 0.0 else 0.0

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
            sd = entry.get("showcase_desc")
            if isinstance(sd, dict) and sd:
                safe_sd = dict(sd)
                safe_sd["status"] = "draft"
                safe_sd["verified"] = False
                safe_sd["needs_human_review"] = True
                r["showcase_desc"] = safe_sd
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
            prop_list = entry.get("proposed_marks")
            if isinstance(prop_list, list) and prop_list:
                marks = list(r.get("marks") or [])
                existing_ids = {str(m.get("id") or "") for m in marks if isinstance(m, dict) and m.get("id")}
                existing_boxes = [m.get("box") for m in marks if isinstance(m, dict) and m.get("box") and m.get("status") != "rejected"]
                now_ts = int(time.time())
                for cand in prop_list:
                    if not isinstance(cand, dict) or not cand.get("box"):
                        continue
                    cid = str(cand.get("id") or cand.get("candidate_id") or "")
                    if cid and cid in existing_ids:
                        continue
                    if any(_box_iou(cand["box"], eb) >= 0.40 for eb in existing_boxes):
                        continue
                    marks.append({
                        "id": cid or f"prop_{now_ts}_{len(marks)}",
                        "box": cand["box"],
                        "zone": cand.get("zone") or "field",
                        "motif": cand.get("motif") or "",
                        "motif_text": cand.get("motif_text") or cand.get("label") or "",
                        "scheme": cand.get("scheme") or "",
                        "group": cand.get("group") or cid,
                        "certainty": "maybe",
                        "status": "proposed",
                        "note": cand.get("note") or "Batch proposed mark",
                        "angle": 0,
                        "flip": 0,
                        "machine": 1,
                        "score": cand.get("score") or cand.get("confidence") or 0.7,
                        "by": cand.get("by") or "batch_import",
                        "at": now_ts,
                    })
                    if cid:
                        existing_ids.add(cid)
                    existing_boxes.append(cand["box"])
                    proposed_added += 1
                    changed = True
                r["marks"] = marks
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
        "proposed_added": proposed_added,
        "path": str(out_path),
    }
