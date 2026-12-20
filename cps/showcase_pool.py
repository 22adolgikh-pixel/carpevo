"""T-139: Showcase Pool ('Витринные эталоны', data/showcase_pool.json) & 7-point readiness checklist."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    from . import knot_scale as KS
except ImportError:
    import knot_scale as KS

SCHOOL_ORDER: Tuple[str, ...] = (
    "guba",
    "karabakh",
    "shirvan",
    "gazakh",
    "baku",
    "ganja",
    "tabriz",
)

SCHOOL_LABELS_RU: Dict[str, str] = {
    "guba": "Губа",
    "karabakh": "Карабах",
    "shirvan": "Ширван",
    "gazakh": "Газах",
    "baku": "Баку",
    "ganja": "Гянджа",
    "tabriz": "Тебриз",
    "nakhchivan": "Нахчыван",
    "guba-shirvan": "Губа-Ширван",
    "ganja-gazakh": "Гянджа-Газах",
}

_RED_RE = re.compile(r"gans[-_ ]?ruedin|yetkin", re.IGNORECASE)
_OPEN_LIC_RE = re.compile(r"\b(cc0|cc[- ]by|public\s*domain|pdm|wikimedia|commons)\b", re.IGNORECASE)
_CLOSED_LIC_RE = re.compile(r"(только\s+анализ|не\s+публиковать|closed|all\s+rights\s+reserved)", re.IGNORECASE)
_RECT_OK = {"confirmed", "accepted"}
_T050_PREFIX = {
    "guba": "QUB", "shirvan": "SIR", "guba-shirvan": "QSR", "baku": "BAK",
    "ganja": "GAN", "gazakh": "QAZ", "ganja-gazakh": "GQZ",
    "karabakh": "QAR", "tabriz": "TEB", "nakhchivan": "NAX",
}


def t050_rug_code(rid: str, school: str = "") -> str:
    """Compute the studio short code `#XXX-YYYY` (FNV-1a 32-bit on `rid`)."""
    h = 2166136261
    for ch in str(rid or ""):
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    pref = _T050_PREFIX.get(str(school or "").strip().lower(), "XAL")
    return f"#{pref}-{h:08X}"[:8]


def _resolve_rug_id(raw: str, rugs_dir: Path) -> str:
    """Resolve either a direct `rid` or a short `#XXX-YYYY` / `XXX-YYYY` code."""
    s = str(raw or "").strip()
    if not s:
        return ""
    if (rugs_dir / f"{s}.json").exists():
        return s
    norm = s.lstrip("#").upper()
    if re.fullmatch(r"(?:[A-Z]{3}-)?[0-9A-F]{4}", norm):
        for p in sorted(rugs_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                rid = str(d.get("id") or p.stem)
                code = t050_rug_code(rid, str(d.get("school") or "")).lstrip("#").upper()
                if code == norm or (len(norm) == 4 and code.endswith("-" + norm)):
                    return rid
            except Exception:
                continue
    return s


def resolve_pool_path(data_dir: Path, repo_root: Optional[Path] = None) -> Path:
    """Resolve the active path for `showcase_pool.json`, isolating unit-test temp dirs."""
    env_p = os.environ.get("CPS_SHOWCASE_POOL", "").strip()
    if env_p:
        return Path(env_p)
    local_p = data_dir / "showcase_pool.json"
    if local_p.exists():
        return local_p
    if repo_root is not None:
        try:
            if data_dir.resolve() == (repo_root / "cps" / "data").resolve():
                return repo_root / "data" / "showcase_pool.json"
        except OSError:
            pass
    # Inside Docker (`cps/Dockerfile` builds from `cps/` -> `/app`), `data_dir` is `/app/data`
    # and repo root `data/showcase_pool.json` is outside the image. Seed from `cps/models/`.
    seed_p = Path(__file__).resolve().parent / "models" / "showcase_pool_seed.json"
    if seed_p.exists() and str(data_dir) == "/app/data":
        try:
            local_p.parent.mkdir(parents=True, exist_ok=True)
            local_p.write_text(seed_p.read_text(encoding="utf-8"), encoding="utf-8")
            return local_p
        except OSError:
            return seed_p
    return local_p


def load_pool(pool_path: Path) -> Dict[str, Any]:
    """Load `showcase_pool.json` and normalize entries to `{items: [...], ...}`."""
    if not pool_path.exists():
        return {"schema": "carpets.wiki/showcase_pool/v1", "items": []}
    try:
        raw = json.loads(pool_path.read_text(encoding="utf-8"))
    except Exception:
        return {"schema": "carpets.wiki/showcase_pool/v1", "items": []}

    raw_items: Any = []
    meta: Dict[str, Any] = {}
    if isinstance(raw, dict):
        meta = {k: v for k, v in raw.items() if k not in ("items", "ids")}
        if isinstance(raw.get("items"), list):
            raw_items = raw["items"]
        elif isinstance(raw.get("ids"), list):
            raw_items = [{"rid": str(x)} for x in raw["ids"] if x]
    elif isinstance(raw, list):
        raw_items = raw

    items: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for it in raw_items:
        if isinstance(it, str):
            rid = os.path.basename(it.strip())
            entry: Dict[str, Any] = {"rid": rid, "id": rid}
        elif isinstance(it, dict):
            rid = os.path.basename(str(it.get("rid") or it.get("id") or "").strip())
            if not rid:
                continue
            entry = dict(it)
            entry["rid"] = rid
            entry["id"] = rid
        else:
            continue
        if not rid or rid in seen:
            continue
        seen.add(rid)
        entry["pilot"] = bool(entry.get("pilot"))
        items.append(entry)

    return {
        "schema": meta.pop("schema", "carpets.wiki/showcase_pool/v1"),
        **meta,
        "items": items,
    }


def save_pool(pool_path: Path, data: Dict[str, Any]) -> None:
    """Atomically persist `showcase_pool.json`."""
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(data)
    out.setdefault("schema", "carpets.wiki/showcase_pool/v1")
    out["updated_at"] = int(time.time())
    tmp = pool_path.parent / f".{pool_path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, pool_path)


def load_recolor_etalon_rids(data_dir: Path, repo_root: Optional[Path] = None) -> Set[str]:
    """Collect rug IDs that have at least one saved recolor etalon in JSONL logs."""
    rids: Set[str] = set()
    paths = [data_dir / "recolor_etalons.jsonl"]
    if repo_root is not None:
        try:
            if data_dir.resolve() == (repo_root / "cps" / "data").resolve():
                paths.append(repo_root / "data" / "recolor_etalons.jsonl")
        except OSError:
            pass
    for p in paths:
        if not p.exists():
            continue
        try:
            with p.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    rid = str(rec.get("rid") or "").strip()
                    if rid:
                        rids.add(rid)
        except OSError:
            continue
    return rids


def _has_layout_zones(r: Dict[str, Any]) -> bool:
    lay = r.get("layout") or {}
    fld = lay.get("field") or {}
    bnds = lay.get("bands") or {}
    bounds = lay.get("bounds") or []
    rings = lay.get("rings") or []
    legacy_confirmed = (
        str(lay.get("status") or "") in ("confirmed", "edited")
        and (len(bounds) > 0 or len(rings) > 1)
    )
    if legacy_confirmed:
        return True
    has_field = bool(
        fld.get("curves")
        or fld.get("nodes")
        or fld.get("none")
        or fld.get("no_border")
        or fld.get("status") == "confirmed"
    )
    if not has_field:
        return False
    return bool(
        bnds.get("status") == "confirmed"
        or (bnds.get("cuts") and len(bnds.get("cuts")) > 0)
        or (bnds.get("layers") and len(bnds.get("layers")) > 0)
        or len(bounds) > 0
        or len(rings) > 1
        or fld.get("none")
        or fld.get("no_border")
    )


def _layout_zone_detail(r: Dict[str, Any], step2_done: bool) -> str:
    if step2_done:
        return "поле и каймы подтверждены"
    lay = r.get("layout") or {}
    fld = lay.get("field") or {}
    if fld.get("curves") or fld.get("nodes") or fld.get("status") == "confirmed":
        return "граница поля есть — разметьте слои каймы (Шаг ②)"
    return "разметить поле и каймы (Шаг ②)"


def _public_publish_mode(r: Dict[str, Any], entry_open_lic: Optional[bool] = None) -> Tuple[bool, str]:
    """Return `(open_photo_ok, publish_mode)` for `carpets.wiki` T-013 compliance."""
    if entry_open_lic is True:
        return True, "open_photo"
    lic = str(r.get("license") or "").strip()
    url = str(r.get("url") or "").strip()
    src = str((r.get("cat") or {}).get("src") or "").strip()
    rid = str(r.get("id") or "").strip()
    blob = f"{lic} {url} {src} {rid}"
    if _CLOSED_LIC_RE.search(lic):
        return False, "reconstruction_2_5d"
    if _OPEN_LIC_RE.search(blob) or rid.startswith(("aic_", "met_", "va_", "vam_", "lacma_", "cleveland_", "wikimedia_")):
        return True, "open_photo"
    if entry_open_lic is False:
        return False, "reconstruction_2_5d"
    return False, "reconstruction_2_5d"


def find_open_twin_ids(
    r: Dict[str, Any],
    *,
    rugs_dir: Optional[Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
) -> List[str]:
    """T-149: return confirmed `same_ok` twin IDs that have an open license."""
    so = r.get("same_ok") or {}
    if isinstance(so, dict):
        candidates = [str(k) for k, v in so.items() if (isinstance(v, dict) and v.get("ok")) or v is True]
    elif isinstance(so, list):
        candidates = [str(x) for x in so if x]
    else:
        candidates = []
    open_twins: List[str] = []
    for tid in candidates:
        t_open_re = _OPEN_LIC_RE.search(tid) or tid.startswith(("aic_", "met_", "va_", "vam_", "lacma_", "cleveland_", "wikimedia_"))
        twin = load_rug_fn(tid) if load_rug_fn is not None else None
        if twin is None and rugs_dir is not None:
            tp = rugs_dir / f"{os.path.basename(tid)}.json"
            if tp.exists():
                try:
                    twin = json.loads(tp.read_text(encoding="utf-8"))
                except Exception:
                    twin = None
        if twin is not None:
            ok, _ = _public_publish_mode(twin)
            if ok:
                open_twins.append(tid)
        elif t_open_re:
            open_twins.append(tid)
    return sorted(set(open_twins))


def _description_text(r: Dict[str, Any]) -> Tuple[str, str]:
    """Return `(text, status_tag)` for rug textual description."""
    sd = r.get("showcase_desc")
    if isinstance(sd, dict):
        st = str(sd.get("status") or "draft")
        for lang in ("ru", "az", "en", "text"):
            val = str(sd.get(lang) or "").strip()
            if val:
                return val, st
    elif isinstance(sd, str) and sd.strip():
        return sd.strip(), "draft"
    notes = str(r.get("notes") or "").strip()
    if notes:
        return notes, "notes"
    cat_txt = str((r.get("cat") or {}).get("text") or "").strip()
    if cat_txt:
        return cat_txt, "catalog"
    return "", ""


def evaluate_rug_checklist(
    r: Optional[Dict[str, Any]],
    *,
    rid: str = "",
    etalon_rids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Compute the 7-point Showcase Readiness checklist for a rug card."""
    eff_rid = rid or str((r or {}).get("id") or "")
    if not r:
        checklist = [
            {"key": "rect_hires", "num": 1, "label": "Выпрямлен Hi-Res", "done": False, "detail": "ковёр не найден", "step": "rectify"},
            {"key": "layout_zones", "num": 2, "label": "Поле и каймы", "done": False, "detail": "нет данных", "step": "structure"},
            {"key": "knot_scale", "num": 3, "label": "Масштаб px/knot", "done": False, "detail": "нет данных", "step": "patterns"},
            {"key": "motifs_schemes", "num": 4, "label": "Узоры + имена + схемы Керимова", "done": False, "detail": "нет данных", "step": "patterns"},
            {"key": "recolor_pbr", "num": 5, "label": "Раскраска + 2.5D-ворс", "done": False, "detail": "нет данных", "step": "recolor"},
            {"key": "description", "num": 6, "label": "Текстовое описание", "done": False, "detail": "нет данных", "step": "passport"},
            {"key": "showcase_ready", "num": 7, "label": "Готов к витрине", "done": False, "detail": "ковёр не найден", "step": "passport"},
        ]
        return {
            "rid": eff_rid,
            "exists": False,
            "title": eff_rid,
            "school": "",
            "school_ru": "—",
            "w": 0,
            "h": 0,
            "has_rect": False,
            "is_hires": False,
            "checklist": checklist,
            "done_steps": 0,
            "total_steps": 7,
            "readiness_pct": 0,
            "ready": False,
            "next_todo": checklist[0],
            "missing_labels": [c["label"] for c in checklist],
            "thumb_url": f"/rugthumb/{eff_rid}.jpg",
            "open_url": f"/?rug={eff_rid}",
        }

    w = int(r.get("w") or 0)
    h = int(r.get("h") or 0)
    min_side = min(w, h) if (w and h) else 0
    lay = r.get("layout") or {}
    has_rect = bool(
        isinstance(lay.get("quad"), list)
        and len(lay.get("quad")) == 4
        and lay.get("quad_status") in _RECT_OK
    )
    is_hires = min_side >= 1000
    frame_ok = str(r.get("frame") or "") not in ("multi", "notrug", "part")
    restricted = bool(
        r.get("hidden")
        or r.get("dup_of")
        or r.get("split_into")
        or r.get("use") == "skip"
        or _RED_RE.search(f"{eff_rid} {(r.get('cat') or {}).get('src', '')} {r.get('title', '')}")
    )

    step1_done = bool(has_rect and is_hires and frame_ok and not restricted)
    step1_det = (
        f"{w}×{h} px · выпрямлен"
        if step1_done
        else (
            "не выпрямлен (нет 4 углов)" if not has_rect
            else (f"низкое разрешение ({w}×{h} < 1000 px)" if not is_hires else "ограничен / не целый")
        )
    )

    step2_done = bool(has_rect and _has_layout_zones(r))
    step2_det = _layout_zone_detail(r, step2_done)

    try:
        ks = KS.scale_status(r)
        ks_lvl = int(ks.get("lvl", 2))
        ks_why = str(ks.get("why") or "")
    except Exception:
        ks_lvl, ks_why = 2, "нет данных"
    step3_done = ks_lvl in (0, 1)
    step3_det = ks_why if step3_done else "нужен элемент со схемой или размер в паспорте"

    marks = [m for m in (r.get("marks") or []) if isinstance(m, dict) and m.get("status") != "rejected"]
    conf_marks = [m for m in marks if m.get("status") == "confirmed"]
    prop_marks = [m for m in marks if m.get("status") != "confirmed"]
    complete_marks = [
        m for m in conf_marks
        if str(m.get("scheme") or "").strip() and (str(m.get("motif") or "").strip() or str(m.get("motif_text") or "").strip())
    ]
    step4_done = bool(
        len(complete_marks) >= 1
        and len(prop_marks) == 0
        and (len(complete_marks) == len(marks) or len(complete_marks) >= 3)
    )
    step4_det = (
        f"{len(complete_marks)} узор. со схемой и именем"
        + (f" ({len(prop_marks)} не подтверждено)" if prop_marks else "")
    )

    recolored_marks = [
        m for m in conf_marks
        if str(m.get("scheme") or "").strip()
        and isinstance(m.get("recolor"), dict)
        and m["recolor"].get("rows")
        and m["recolor"].get("palette")
    ]
    in_etalons = bool(etalon_rids and eff_rid in etalon_rids)
    step5_done = bool(recolored_marks or in_etalons)
    step5_det = (
        f"раскрашено: {len(recolored_marks)} (2.5D-ворс готов)"
        if recolored_marks
        else ("есть эталон раскраски (2.5D-ворс готов)" if in_etalons else "нужна эталонная раскраска схемы")
    )

    desc_txt, desc_tag = _description_text(r)
    step6_done = len(desc_txt) >= 20
    step6_det = (
        f"{len(desc_txt)} симв. ({desc_tag or 'ok'})"
        if step6_done
        else "нет описания композиции (≥20 симв.)"
    )

    step7_done = bool(
        step1_done and step2_done and step3_done and step4_done and step5_done and step6_done and not restricted
    )
    step7_det = (
        "готов к публикации на carpets.wiki"
        if step7_done
        else ("источник закрыт / скрыт" if restricted else "остались незакрытые пункты")
    )

    checklist = [
        {"key": "rect_hires", "num": 1, "label": "Выпрямлен Hi-Res", "done": step1_done, "detail": step1_det, "step": "rectify"},
        {"key": "layout_zones", "num": 2, "label": "Поле и каймы", "done": step2_done, "detail": step2_det, "step": "structure"},
        {"key": "knot_scale", "num": 3, "label": "Масштаб px/knot", "done": step3_done, "detail": step3_det, "step": "patterns"},
        {"key": "motifs_schemes", "num": 4, "label": "Узоры + имена + схемы Керимова", "done": step4_done, "detail": step4_det, "step": "patterns"},
        {"key": "recolor_pbr", "num": 5, "label": "Раскраска + 2.5D-ворс", "done": step5_done, "detail": step5_det, "step": "recolor"},
        {"key": "description", "num": 6, "label": "Текстовое описание", "done": step6_done, "detail": step6_det, "step": "passport"},
        {"key": "showcase_ready", "num": 7, "label": "Готов к витрине", "done": step7_done, "detail": step7_det, "step": "passport"},
    ]
    done_steps = sum(1 for c in checklist if c["done"])
    next_todo = next((c for c in checklist if not c["done"]), None)
    school = str(r.get("school") or "")
    first_scheme_mark = next((m for m in conf_marks if m.get("scheme")), None) or next((m for m in marks if m.get("scheme")), None)

    open_photo_ok, publish_mode = _public_publish_mode(r)
    return {
        "rid": eff_rid,
        "exists": True,
        "title": str(r.get("title") or eff_rid),
        "school": school,
        "school_ru": SCHOOL_LABELS_RU.get(school, school or "—"),
        "composition": str(r.get("composition") or ""),
        "src": str((r.get("cat") or {}).get("src") or ""),
        "open_license": open_photo_ok,
        "publish_mode": publish_mode,
        "w": w,
        "h": h,
        "has_rect": has_rect,
        "is_hires": is_hires,
        "ks_lvl": ks_lvl,
        "confirmed_marks": len(conf_marks),
        "complete_marks": len(complete_marks),
        "proposed_marks": len(prop_marks),
        "recolored_marks": len(recolored_marks),
        "first_scheme_mark_id": str((first_scheme_mark or {}).get("id") or ""),
        "checklist": checklist,
        "done_steps": done_steps,
        "total_steps": 7,
        "readiness_pct": int(round(done_steps * 100 / 7)),
        "ready": step7_done,
        "next_todo": next_todo,
        "missing_labels": [c["label"] for c in checklist if not c["done"]],
        "thumb_url": f"/rugthumb/{eff_rid}.jpg",
        "open_url": f"/?rug={eff_rid}",
    }


def get_showcase_pool_view(
    *,
    data_dir: Path,
    rugs_dir: Path,
    repo_root: Optional[Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    school_filter: str = "",
) -> Dict[str, Any]:
    """Return showcase pool items with 7-point readiness checklists & school summary."""
    pool_path = resolve_pool_path(data_dir, repo_root)
    pool = load_pool(pool_path)
    etalon_rids = load_recolor_etalon_rids(data_dir, repo_root)

    def _load(rid: str) -> Optional[Dict[str, Any]]:
        if load_rug_fn is not None:
            r = load_rug_fn(rid)
            if r is not None:
                return r
        p = rugs_dir / f"{os.path.basename(rid)}.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    evaluated: List[Dict[str, Any]] = []
    school_counts: Dict[str, Dict[str, int]] = {
        sc: {"total": 0, "ready": 0} for sc in SCHOOL_ORDER
    }

    for entry in pool.get("items") or []:
        rid = str(entry.get("rid") or entry.get("id") or "").strip()
        if not rid:
            continue
        r = _load(rid)
        ev = evaluate_rug_checklist(r, rid=rid, etalon_rids=etalon_rids)
        if not ev["school"] and entry.get("school"):
            ev["school"] = str(entry["school"])
            ev["school_ru"] = SCHOOL_LABELS_RU.get(ev["school"], ev["school"])
        ev["pilot"] = bool(entry.get("pilot"))
        ev["note"] = str(entry.get("note") or "")
        ev["added_at"] = entry.get("added_at")
        ev["added_by"] = str(entry.get("added_by") or "")
        if r is not None and not ev.get("open_license"):
            twins = find_open_twin_ids(r, rugs_dir=rugs_dir, load_rug_fn=load_rug_fn)
            if twins:
                ev["open_twin_ids"] = twins
                ev["publish_mode"] = "open_twin"
        evaluated.append(ev)

        sc = ev["school"]
        if sc:
            bucket = school_counts.setdefault(sc, {"total": 0, "ready": 0})
            bucket["total"] += 1
            if ev["ready"]:
                bucket["ready"] += 1

    sf = str(school_filter or "").strip().lower()
    filtered = [x for x in evaluated if (not sf or x["school"].lower() == sf)]
    filtered.sort(key=lambda x: (0 if x.get("pilot") else 1, -x["done_steps"], x["rid"]))

    total = len(evaluated)
    ready_count = sum(1 for x in evaluated if x["ready"])
    avg_pct = int(round(sum(x["readiness_pct"] for x in evaluated) / total)) if total else 0

    return {
        "ok": True,
        "pool_path": str(pool_path),
        "total": total,
        "ready_count": ready_count,
        "pilot_count": sum(1 for x in evaluated if x.get("pilot")),
        "avg_readiness_pct": avg_pct,
        "school_counts": school_counts,
        "school_order": list(SCHOOL_ORDER),
        "school_labels": SCHOOL_LABELS_RU,
        "pool_ids": [x["rid"] for x in evaluated],
        "items": filtered,
    }


def mutate_showcase_pool(
    *,
    data_dir: Path,
    rugs_dir: Path,
    body: Dict[str, Any],
    who: str = "studio",
    repo_root: Optional[Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Add, remove, toggle, set_pilot, or replace entries in `showcase_pool.json`."""
    action = str(body.get("action") or "add").strip().lower()
    if action not in ("add", "remove", "toggle", "set_pilot", "replace"):
        return 400, {"ok": False, "error": "invalid_showcase_action"}

    pool_path = resolve_pool_path(data_dir, repo_root)
    pool = load_pool(pool_path)
    items: List[Dict[str, Any]] = list(pool.get("items") or [])
    by_rid: Dict[str, Dict[str, Any]] = {it["rid"]: it for it in items}
    now = int(time.time())

    def _collect_rids() -> List[str]:
        out: List[str] = []
        if body.get("rid"):
            s = _resolve_rug_id(os.path.basename(str(body["rid"]).strip()), rugs_dir)
            if s:
                out.append(s)
        for x in (body.get("rids") or []):
            s = _resolve_rug_id(os.path.basename(str(x).strip()), rugs_dir)
            if s and s not in out:
                out.append(s)
        return [x for x in out if x]

    def _rug_exists(rid: str) -> Optional[Dict[str, Any]]:
        if load_rug_fn is not None:
            r = load_rug_fn(rid)
            if r is not None:
                return r
        p = rugs_dir / f"{rid}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    if action == "replace":
        raw_list = body.get("items")
        if not isinstance(raw_list, list):
            return 400, {"ok": False, "error": "items_list_required"}
        new_items: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for it in raw_list:
            if isinstance(it, str):
                rid = os.path.basename(it.strip())
                ent = {"rid": rid, "id": rid, "pilot": False}
            elif isinstance(it, dict):
                rid = os.path.basename(str(it.get("rid") or it.get("id") or "").strip())
                ent = {**it, "rid": rid, "id": rid, "pilot": bool(it.get("pilot"))}
            else:
                continue
            if rid and rid not in seen:
                seen.add(rid)
                ent.setdefault("added_at", now)
                ent.setdefault("added_by", who)
                new_items.append(ent)
        pool["items"] = new_items
    else:
        rids = _collect_rids()
        if not rids:
            return 400, {"ok": False, "error": "rid_required"}

        if action == "add":
            for rid in rids:
                r = _rug_exists(rid)
                if r is None and not body.get("allow_missing"):
                    return 404, {"ok": False, "error": f"rug_not_found:{rid}"}
                if rid in by_rid:
                    if "pilot" in body:
                        by_rid[rid]["pilot"] = bool(body["pilot"])
                    if "note" in body:
                        by_rid[rid]["note"] = str(body.get("note") or "")
                else:
                    ent = {
                        "rid": rid,
                        "id": rid,
                        "school": str((r or {}).get("school") or body.get("school") or ""),
                        "pilot": bool(body.get("pilot")),
                        "note": str(body.get("note") or ""),
                        "added_at": now,
                        "added_by": who,
                    }
                    items.append(ent)
                    by_rid[rid] = ent
        elif action == "remove":
            rm_set = set(rids)
            items = [it for it in items if it["rid"] not in rm_set]
        elif action == "toggle":
            for rid in rids:
                if rid in by_rid:
                    items = [it for it in items if it["rid"] != rid]
                    by_rid.pop(rid, None)
                else:
                    r = _rug_exists(rid)
                    if r is None and not body.get("allow_missing"):
                        return 404, {"ok": False, "error": f"rug_not_found:{rid}"}
                    ent = {
                        "rid": rid,
                        "id": rid,
                        "school": str((r or {}).get("school") or ""),
                        "pilot": bool(body.get("pilot")),
                        "note": str(body.get("note") or ""),
                        "added_at": now,
                        "added_by": who,
                    }
                    items.append(ent)
                    by_rid[rid] = ent
        elif action == "set_pilot":
            pilot_val = bool(body.get("pilot", True))
            for rid in rids:
                if rid not in by_rid:
                    return 404, {"ok": False, "error": f"not_in_pool:{rid}"}
                by_rid[rid]["pilot"] = pilot_val
        pool["items"] = items

    save_pool(pool_path, pool)
    view = get_showcase_pool_view(
        data_dir=data_dir,
        rugs_dir=rugs_dir,
        repo_root=repo_root,
        load_rug_fn=load_rug_fn,
    )
    view["action"] = action
    return 200, view
