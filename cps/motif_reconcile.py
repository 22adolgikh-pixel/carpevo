"""T-136: Cross-catalog motif & scheme reconciliation ('Сверка узоров').

Groups confirmed and proposed rug marks across the entire catalog by Kerimov scheme
(with kinship family info + 2.5D pile preview URL) or motif name, surfaces
disputed/conflicting links, and supports 1-click confirm / detach actions.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:
    from . import recolor_etalons as RE
except ImportError:
    import recolor_etalons as RE
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    from . import scheme_passport as SP
except ImportError:
    import scheme_passport as SP

FIELD_ZONES = {"field", "medallion", "spandrel"}
BORDER_ZONES = {"border", "minor", "guard", "end"}


def _zone_bucket(z: str) -> str:
    zl = str(z or "").strip().lower()
    if zl in FIELD_ZONES:
        return "field"
    if zl in BORDER_ZONES:
        return "border"
    return "other"


def _load_dict_names(dict_path: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if not dict_path.exists():
        return out
    try:
        raw = json.loads(dict_path.read_text(encoding="utf-8"))
        for it in (raw.get("items") or []):
            if isinstance(it, dict) and it.get("id"):
                out[str(it["id"])] = {
                    "az": str(it.get("az") or it.get("id")),
                    "ru": str(it.get("ru") or ""),
                }
    except Exception:
        pass
    return out


def _load_schemes_meta(work_dir: Path, bundle_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    if bundle_path and bundle_path.exists():
        try:
            raw = json.loads(bundle_path.read_text(encoding="utf-8"))
            items = raw.get("items") if isinstance(raw, dict) and "items" in raw else (
                raw.get("schemes", raw) if isinstance(raw, dict) else raw
            )
            iterable = items.values() if isinstance(items, dict) else (items if isinstance(items, list) else [])
            for s in iterable:
                if isinstance(s, dict) and s.get("id"):
                    sid = str(s["id"])
                    meta[sid] = {
                        "id": sid,
                        "name_az": str(s.get("name_az") or s.get("name") or ""),
                        "name_ru": str(s.get("translation") or ""),
                        "motif": str(s.get("motif") or ""),
                        "border": bool(s.get("border")),
                        "w": int((s.get("matrix") or s).get("w") or 0),
                        "h": int((s.get("matrix") or s).get("h") or 0),
                    }
        except Exception:
            pass
    if work_dir.exists():
        for fn in sorted(os.listdir(work_dir)):
            if not fn.endswith(".json"):
                continue
            sid = fn[:-5]
            try:
                d = json.loads((work_dir / fn).read_text(encoding="utf-8"))
            except Exception:
                continue
            m = d.get("meta") or {}
            mat = d.get("matrix") or {}
            rows = mat.get("rows") or []
            meta[sid] = {
                "id": sid,
                "name_az": str(m.get("name_az") or m.get("name") or meta.get(sid, {}).get("name_az") or ""),
                "name_ru": str(m.get("translation") or meta.get(sid, {}).get("name_ru") or ""),
                "motif": str(m.get("concept_id") or m.get("motif") or meta.get(sid, {}).get("motif") or ""),
                "border": bool(m["border"]) if "border" in m else bool("border" in str(m.get("section") or "").lower() or meta.get(sid, {}).get("border")),
                "w": int(mat.get("w") or (len(rows[0]) if rows else 0) or meta.get(sid, {}).get("w") or 0),
                "h": int(mat.get("h") or len(rows) or meta.get(sid, {}).get("h") or 0),
            }
    return meta


def build_reconcile_groups(
    *,
    rugs_dir: Path,
    work_dir: Path,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    kinship_data: Optional[Dict[str, Any]] = None,
    dict_path: Optional[Path] = None,
    bundle_path: Optional[Path] = None,
    variants_data: Optional[Dict[str, Dict[str, Any]]] = None,
    zone: str = "",
    q: str = "",
    limit: int = 200,
) -> Dict[str, Any]:
    """Build cross-catalog scheme/motif reconciliation groups."""
    dict_map = _load_dict_names(dict_path) if dict_path else {}
    sch_meta = _load_schemes_meta(work_dir, bundle_path)
    fam_built = SP.build_scheme_families(kinship_data or {}) if kinship_data else {"families": {}, "family_of": {}}
    families = fam_built.get("families") or {}
    family_of = fam_built.get("family_of") or {}
    tags_by_id = (kinship_data or {}).get("tags_by_id") or {}

    variants_by_parent: Dict[str, List[Dict[str, Any]]] = {}
    standalone_variants: List[Dict[str, Any]] = []
    for vid_k, vrec in (variants_data or {}).items():
        if not isinstance(vrec, dict):
            continue
        vid = str(vrec.get("id") or vid_k).strip()
        if not vid:
            continue
        pid = str(vrec.get("parent_id") or "").strip() or None
        vrows = vrec.get("rows") or []
        vpal = vrec.get("palette") or []
        v_item = {
            "id": vid,
            "parent_id": pid,
            "name": str(vrec.get("name") or vid),
            "w": int(vrec.get("w") or (len(vrows[0]) if vrows else 0)),
            "h": int(vrec.get("h") or len(vrows)),
            "palette": list(vpal),
            "rows": list(vrows),
            "mutation_tags": list(vrec.get("mutation_tags") or ([] if pid else ["custom"])),
            "diff_pct": vrec.get("diff_pct"),
            "pbr_img": f"/api/patterns/{vid}/pbr_preview.png?long_side=160",
            "matrix_url": f"/api/schemes/{vid}/matrix",
            "who": str(vrec.get("who") or ""),
            "ts": int(vrec.get("ts") or 0),
        }
        if pid:
            variants_by_parent.setdefault(pid, []).append(v_item)
        else:
            standalone_variants.append(v_item)
    for lst in variants_by_parent.values():
        lst.sort(key=lambda x: -int(x.get("ts") or 0))
    standalone_variants.sort(key=lambda x: -int(x.get("ts") or 0))

    groups_map: Dict[str, Dict[str, Any]] = {}

    def _ensure_group(gkey: str, *, scheme_id: str = "", motif_key: str = "") -> Dict[str, Any]:
        if gkey in groups_map:
            return groups_map[gkey]
        sm = sch_meta.get(scheme_id, {}) if scheme_id else {}
        fid = family_of.get(scheme_id) if scheme_id else None
        fam_info = families.get(fid) if fid else None
        mid = motif_key or sm.get("motif") or ""
        dinfo = dict_map.get(mid, {})
        name_az = sm.get("name_az") or dinfo.get("az") or mid or scheme_id
        name_ru = sm.get("name_ru") or dinfo.get("ru") or ""
        tags = list(tags_by_id.get(scheme_id) or []) if scheme_id else []
        groups_map[gkey] = {
            "key": gkey,
            "kind": "scheme" if scheme_id else "motif",
            "scheme_id": scheme_id or None,
            "family_id": fid,
            "family_members": list((fam_info or {}).get("members") or ([scheme_id] if scheme_id else [])),
            "name": name_az,
            "name_ru": name_ru,
            "motif": mid,
            "w": sm.get("w") or 0,
            "h": sm.get("h") or 0,
            "tags": tags,
            "is_border_scheme": bool(sm.get("border") or ("border" in tags)),
            "scheme_img": f"/out/{scheme_id}_x12.png" if scheme_id else None,
            "pbr_img": f"/api/patterns/{scheme_id}/pbr_preview.png?long_side=320" if scheme_id else None,
            "variants": list(variants_by_parent.get(scheme_id, [])) if scheme_id else [],
            "crops": [],
        }
        return groups_map[gkey]

    if rugs_dir.exists():
        for fn in sorted(os.listdir(rugs_dir)):
            if not fn.endswith(".json"):
                continue
            rid = fn[:-5]
            r = load_rug_fn(rid) if load_rug_fn else None
            if r is None:
                try:
                    r = json.loads((rugs_dir / fn).read_text(encoding="utf-8"))
                except Exception:
                    continue
            if not r or r.get("split_into") or r.get("hidden") or r.get("dup_of"):
                continue
            rug_title = str(r.get("title") or rid)
            rug_school = str(r.get("school") or "")
            rw = int(r.get("w") or 0)
            rh = int(r.get("h") or 0)
            is_hires = min(rw, rh) >= 1000 if (rw and rh) else False
            L = r.get("layout") or {}
            has_rect = bool(L.get("quad") and len(L.get("quad")) == 4 and L.get("quad_status") in ("confirmed", "accepted"))
            F = L.get("field") or {}
            B = L.get("bands") or {}
            has_layout = has_rect and bool(F.get("curves") or F.get("none") or F.get("no_border") or F.get("status") == "confirmed") and bool(
                B.get("status") == "confirmed" or (B.get("cuts") and len(B.get("cuts")) > 0) or F.get("none") or F.get("no_border")
            )
            for m in r.get("marks") or []:
                if not isinstance(m, dict):
                    continue
                if m.get("status") == "rejected":
                    continue
                box = m.get("box")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                sid = str(m.get("scheme") or "").strip()
                cands = m.get("scheme_cands") if isinstance(m.get("scheme_cands"), list) else []
                cand_sid = ""
                if not sid and cands and isinstance(cands[0], dict):
                    cand_sid = str(cands[0].get("id") or cands[0].get("scheme") or "").strip()
                motif_id = str(m.get("motif") or "").strip()
                motif_text = str(m.get("motif_text") or "").strip()

                if sid:
                    gkey = f"scheme:{sid}"
                    grp = _ensure_group(gkey, scheme_id=sid)
                    scheme_proposed = False
                    eff_sid = sid
                elif cand_sid:
                    gkey = f"scheme:{cand_sid}"
                    grp = _ensure_group(gkey, scheme_id=cand_sid)
                    scheme_proposed = True
                    eff_sid = cand_sid
                elif motif_id or motif_text:
                    mk = motif_id or motif_text
                    gkey = f"motif:{mk}"
                    grp = _ensure_group(gkey, motif_key=mk)
                    scheme_proposed = False
                    eff_sid = ""
                else:
                    continue

                dinfo = dict_map.get(motif_id, {})
                mlabel = dinfo.get("az") or motif_text or motif_id or ""
                bstr = ",".join(f"{float(v):.4f}" for v in box)
                score_val = m.get("score")
                if score_val is None and scheme_proposed and cands and isinstance(cands[0], dict):
                    score_val = cands[0].get("score")
                grp["crops"].append({
                    "rid": rid,
                    "rug_title": rug_title,
                    "school": rug_school,
                    "mark_id": str(m.get("id") or ""),
                    "box": [float(v) for v in box],
                    "zone": str(m.get("zone") or "other"),
                    "status": str(m.get("status") or "proposed"),
                    "certainty": str(m.get("certainty") or "sure"),
                    "score": round(float(score_val), 4) if isinstance(score_val, (int, float)) else None,
                    "by": str(m.get("by") or ""),
                    "machine": m.get("machine"),
                    "motif": motif_id,
                    "motif_text": motif_text,
                    "motif_label": mlabel,
                    "scheme": sid,
                    "scheme_variant": str(m.get("scheme_variant") or ""),
                    "variant": str(m.get("variant") or ""),
                    "candidate_scheme": eff_sid if scheme_proposed else "",
                    "scheme_proposed": scheme_proposed,
                    "recolor": bool(m.get("recolor")),
                    "has_rect": has_rect,
                    "has_layout": has_layout,
                    "w": rw,
                    "h": rh,
                    "is_hires": is_hires,
                    "is_rect_hires": bool(has_rect and is_hires),
                    "angle": int(m.get("angle") or 0),
                    "flip": int(m.get("flip") or 0),
                    "crop_url": f"/api/rugs/{rid}/crop?b={bstr}&s=160&pad=0.15",
                    "open_url": f"/?rug={rid}&mark={m.get('id') or ''}",
                    "scheme_cands": cands[:3],
                })

    q_norm = q.strip().lower()
    all_groups: List[Dict[str, Any]] = []
    for grp in groups_map.values():
        crops = grp["crops"]
        if not crops:
            continue
        crops.sort(key=lambda c: (
            0 if (c["status"] != "confirmed" or c["scheme_proposed"]) else 1,
            -(c["score"] if c["score"] is not None else 1.0),
            c["rid"],
        ))
        n_conf = sum(1 for c in crops if c["status"] == "confirmed" and not c["scheme_proposed"])
        n_prop = len(crops) - n_conf
        distinct_motifs: Set[str] = {
            (c["motif"] or c["motif_text"]).lower()
            for c in crops
            if (c["motif"] or c["motif_text"])
        }
        zone_buckets: Set[str] = {_zone_bucket(c["zone"]) for c in crops} - {"other"}

        dispute_reasons: List[str] = []
        if n_prop > 0:
            dispute_reasons.append("unconfirmed")
        if len(distinct_motifs) > 1:
            dispute_reasons.append("multi_motif")
        if "field" in zone_buckets and "border" in zone_buckets:
            dispute_reasons.append("mixed_zone")
        if any(
            (c["score"] is not None and 0 < c["score"] < 0.55) or c["certainty"] == "maybe"
            for c in crops
        ):
            dispute_reasons.append("low_score")
        if grp["scheme_id"] and any(
            c["scheme"] and c["scheme_cands"] and isinstance(c["scheme_cands"][0], dict)
            and str(c["scheme_cands"][0].get("id") or "") not in ("", grp["scheme_id"])
            for c in crops
        ):
            dispute_reasons.append("scheme_conflict")

        n_field = sum(1 for c in crops if _zone_bucket(c["zone"]) == "field")
        n_border = sum(1 for c in crops if _zone_bucket(c["zone"]) == "border")
        if grp["is_border_scheme"] or n_border > n_field:
            zone_kind = "border"
        elif n_field > 0:
            zone_kind = "field"
        else:
            zone_kind = "other"

        grp["zone_kind"] = zone_kind
        grp["total_crops"] = len(crops)
        grp["confirmed_count"] = n_conf
        grp["proposed_count"] = n_prop
        grp["rug_count"] = len({c["rid"] for c in crops})
        grp["has_dispute"] = bool(dispute_reasons)
        grp["dispute_reasons"] = dispute_reasons

        if q_norm:
            hay = " ".join([
                str(grp.get("key") or ""),
                str(grp.get("scheme_id") or ""),
                str(grp.get("family_id") or ""),
                str(grp.get("name") or ""),
                str(grp.get("name_ru") or ""),
                " ".join(c["rid"] + " " + c["rug_title"] + " " + c["motif_label"] for c in crops),
            ]).lower()
            if q_norm not in hay:
                continue
        all_groups.append(grp)

    counts = {
        "all": len(all_groups),
        "field": sum(1 for g in all_groups if g["zone_kind"] == "field"),
        "border": sum(1 for g in all_groups if g["zone_kind"] == "border"),
        "dispute": sum(1 for g in all_groups if g["has_dispute"]),
    }

    z_filt = str(zone or "").strip().lower()
    if z_filt == "field":
        filtered = [g for g in all_groups if g["zone_kind"] == "field"]
    elif z_filt == "border":
        filtered = [g for g in all_groups if g["zone_kind"] == "border"]
    elif z_filt == "dispute":
        filtered = [g for g in all_groups if g["has_dispute"]]
    else:
        filtered = all_groups

    filtered.sort(key=lambda g: (
        0 if g["has_dispute"] else 1,
        -g["total_crops"],
        -g["confirmed_count"],
        g["key"],
    ))
    lim = max(1, min(1000, int(limit or 200)))
    return {
        "ok": True,
        "total_groups": len(filtered),
        "counts": counts,
        "groups": filtered[:lim],
        "standalone_variants": standalone_variants,
    }


def apply_reconcile_action(
    *,
    rugs_dir: Path,
    rid: str,
    mark_id: str,
    action: str,
    scheme: str = "",
    scheme_variant: str = "",
    variants_data: Optional[Dict[str, Dict[str, Any]]] = None,
    who: str = "studio",
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    save_rug_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Apply 1-click confirm or detach-scheme action to a rug mark."""
    act = str(action or "").strip().lower()
    if act not in ("confirm", "detach"):
        return 400, {"ok": False, "error": "invalid_action"}
    rid = str(rid or "").strip()
    mark_id = str(mark_id or "").strip()
    if not rid or not mark_id:
        return 400, {"ok": False, "error": "rid_and_mark_id_required"}

    r = load_rug_fn(rid) if load_rug_fn else None
    rpath = rugs_dir / f"{os.path.basename(rid)}.json"
    if r is None and rpath.exists():
        try:
            r = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception:
            r = None
    if not r:
        return 404, {"ok": False, "error": "rug_not_found"}

    marks = r.get("marks") or []
    target = next((m for m in marks if isinstance(m, dict) and str(m.get("id") or "") == mark_id), None)
    if not target:
        return 404, {"ok": False, "error": "mark_not_found"}

    now = int(time.time())
    if act == "confirm":
        if not target.get("scheme"):
            eff = str(scheme or "").strip()
            if not eff:
                cands = target.get("scheme_cands")
                if isinstance(cands, list) and cands and isinstance(cands[0], dict):
                    eff = str(cands[0].get("id") or cands[0].get("scheme") or "").strip()
            if eff:
                target["scheme"] = eff
        sv = str(scheme_variant or "").strip()
        if sv:
            target["scheme_variant"] = sv
            vrec = (variants_data or {}).get(sv)
            if isinstance(vrec, dict):
                vtags = [str(t).strip() for t in (vrec.get("mutation_tags") or []) if str(t).strip()]
                if vtags:
                    target["variant"] = ",".join(vtags)
                vrows = vrec.get("rows")
                vpal = vrec.get("palette")
                if isinstance(vrows, list) and vrows and isinstance(vpal, list) and vpal:
                    # T-156: перенос раскраски варианта — палитра проекта, не эталон
                    target["recolor"] = RE.style_coloring(target.get("recolor"), vpal, vrows)
        target["status"] = "confirmed"
        target["certainty"] = "sure"
        target["confirmed_by"] = who
        target["confirmed_at"] = now
    else:
        target["scheme"] = ""
        target.pop("scheme_variant", None)
        if target.get("status") == "confirmed" and not target.get("motif") and not target.get("motif_text"):
            target["status"] = "proposed"

    r["updated"] = now
    if save_rug_fn is not None:
        save_rug_fn(r)
    else:
        tmp = rugs_dir / f"{os.path.basename(rid)}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, rpath)

    return 200, {
        "ok": True,
        "rid": rid,
        "mark_id": mark_id,
        "action": act,
        "mark": target,
    }


def _rug_has_layout(r: Dict[str, Any]) -> bool:
    L = r.get("layout") or {}
    has_rect = bool(L.get("quad") and len(L.get("quad")) == 4 and L.get("quad_status") in ("confirmed", "accepted"))
    if not has_rect:
        return False
    F = L.get("field") or {}
    B = L.get("bands") or {}
    has_field = bool(F.get("curves") or F.get("none") or F.get("no_border") or F.get("status") == "confirmed")
    has_bands = bool(B.get("status") == "confirmed" or (B.get("cuts") and len(B.get("cuts")) > 0) or F.get("none") or F.get("no_border"))
    return has_field and has_bands


def purge_proposed_marks(
    *,
    rugs_dir: Path,
    mode: str = "all_proposed",
    dry_run: bool = True,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    save_rug_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Remove unconfirmed `proposed` marks across catalog rugs while preserving `confirmed` marks."""
    if mode not in ("all_proposed", "unrect_or_other"):
        return 400, {"ok": False, "error": "invalid_purge_mode"}
    removed = 0
    kept_confirmed = 0
    rugs_touched = 0
    now = int(time.time())

    if rugs_dir.exists():
        for fn in sorted(os.listdir(rugs_dir)):
            if not fn.endswith(".json"):
                continue
            rid = fn[:-5]
            r = load_rug_fn(rid) if load_rug_fn else None
            rpath = rugs_dir / fn
            if r is None:
                try:
                    r = json.loads(rpath.read_text(encoding="utf-8"))
                except Exception:
                    continue
            if not r:
                continue
            marks = r.get("marks") or []
            if not marks:
                continue
            has_lay = _rug_has_layout(r)
            new_marks = []
            rug_rm = 0
            for m in marks:
                if not isinstance(m, dict):
                    continue
                st = m.get("status")
                if st == "confirmed":
                    kept_confirmed += 1
                    new_marks.append(m)
                    continue
                is_prop = (st == "proposed")
                drop = False
                if is_prop:
                    if mode == "all_proposed":
                        drop = True
                    elif mode == "unrect_or_other":
                        drop = (not has_lay) or ((m.get("zone") or "other") == "other")
                if drop:
                    removed += 1
                    rug_rm += 1
                else:
                    new_marks.append(m)
            if rug_rm > 0:
                rugs_touched += 1
                if not dry_run:
                    r["marks"] = new_marks
                    r["updated"] = now
                    if save_rug_fn is not None:
                        save_rug_fn(r)
                    else:
                        tmp = rugs_dir / f"{os.path.basename(rid)}.{os.getpid()}.tmp"
                        tmp.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
                        os.replace(tmp, rpath)

    return 200, {
        "ok": True,
        "dry_run": bool(dry_run),
        "mode": mode,
        "removed_proposed": removed,
        "kept_confirmed": kept_confirmed,
        "rugs_touched": rugs_touched,
    }
