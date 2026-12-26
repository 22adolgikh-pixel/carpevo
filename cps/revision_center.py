"""T-138: Unified Revision Center backend ('Центр ревизии': Twins, Schools T-115, Recolors SchemeFit + 2.5D)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    from . import latif_next_actions as LNA
    from . import motif_reconcile as MR
    from . import recolor_etalons as RE
    from . import recolor_reviews as RR
    from . import school_struct as SS
except ImportError:
    import latif_next_actions as LNA
    import motif_reconcile as MR
    import recolor_etalons as RE
    import recolor_reviews as RR
    import school_struct as SS

_RECT_OK = {"confirmed", "accepted"}
_BAD_FRAMES = {"multi", "notrug", "part"}

SCHOOL_LABELS_RU: Dict[str, str] = {
    "guba": "Губа",
    "shirvan": "Ширван",
    "baku": "Баку (Абшерон)",
    "ganja": "Гянджа",
    "gazakh": "Газах",
    "karabakh": "Карабах",
    "tabriz": "Тебриз",
    "nakhchivan": "Нахчыван",
    "guba-shirvan": "Губа-Ширван",
    "ganja-gazakh": "Гянджа-Газах",
}

_SAME_PROP_FIELDS = (
    "museum", "inv", "place", "date", "school",
    "composition", "technique", "size", "notes", "url", "license",
)

_FIT_CACHE: Dict[str, Dict[str, Any]] = {}
_T115_CLF_CACHE: Dict[str, Any] = {"mtime": None, "clf": None}


def _rug_flags(r: Dict[str, Any], min_px: int = 1000) -> Dict[str, Any]:
    w = int(r.get("w") or 0)
    h = int(r.get("h") or 0)
    lay = r.get("layout") or {}
    has_rect = bool(
        isinstance(lay.get("quad"), list)
        and len(lay.get("quad")) == 4
        and lay.get("quad_status") in _RECT_OK
    )
    is_hires = min(w, h) >= min_px if (w and h) else False
    return {
        "w": w,
        "h": h,
        "has_rect": has_rect,
        "is_hires": is_hires,
        "is_rect_hires": bool(has_rect and is_hires),
    }


def _iter_active_rugs(
    rugs_dir: Path,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not rugs_dir.exists():
        return out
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
        if not isinstance(r, dict):
            continue
        if r.get("hidden") or r.get("dup_of") or r.get("split_into"):
            continue
        if str(r.get("frame") or "") in _BAD_FRAMES:
            continue
        r.setdefault("id", rid)
        out[str(r["id"])] = r
    return out


def _load_one_rug(
    rugs_dir: Path,
    rid: str,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
) -> Optional[Dict[str, Any]]:
    safe_rid = os.path.basename(str(rid or "").strip())
    if not safe_rid:
        return None
    if load_rug_fn is not None:
        r = load_rug_fn(safe_rid)
        if r is not None:
            return r
    p = rugs_dir / f"{safe_rid}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_one_rug(
    rugs_dir: Path,
    r: Dict[str, Any],
    save_rug_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> None:
    rid = os.path.basename(str(r.get("id") or "").strip())
    if save_rug_fn is not None:
        save_rug_fn(r)
        return
    rugs_dir.mkdir(parents=True, exist_ok=True)
    rpath = rugs_dir / f"{rid}.json"
    tmp = rugs_dir / f".{rid}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, rpath)


def _pair_key(a: str, b: str) -> str:
    return f"{a}~{b}" if a <= b else f"{b}~{a}"


def _compute_sim_pct(ev: Dict[str, Any]) -> float:
    for key in ("p", "s", "sim", "cov", "geo"):
        val = ev.get(key)
        if isinstance(val, (int, float)) and val > 0:
            v = float(val)
            return round(min(100.0, v * 100.0 if v <= 1.0 else v), 1)
    sc = ev.get("score")
    if isinstance(sc, (int, float)) and sc > 0:
        v = float(sc)
        if v <= 1.0:
            return round(v * 100.0, 1)
        return round(min(99.0, 45.0 + v * 0.55), 1)
    n = int(ev.get("n") or 0)
    if n > 0:
        return round(min(99.0, 40.0 + min(n, 100) * 0.59), 1)
    return 0.0


# ---------------------------------------------------------------------------
# Tab 2: Twins ('Двойники')
# ---------------------------------------------------------------------------

def build_twin_pairs(
    *,
    data_dir: Path,
    rugs_dir: Path,
    models_dir: Optional[Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    rect_hires: bool = True,
    status: str = "pending",
    q: str = "",
    limit: int = 120,
    offset: int = 0,
) -> Dict[str, Any]:
    """Build grid of candidate twin carpet pairs A <-> B with similarity %."""
    rugs = _iter_active_rugs(rugs_dir, load_rug_fn)
    flags = {rid: _rug_flags(r) for rid, r in rugs.items()}

    twin_pairs_raw: Dict[str, Any] = {}
    tp_path = data_dir / "twin_pairs.json"
    if tp_path.exists():
        try:
            d = json.loads(tp_path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                twin_pairs_raw = d
        except Exception:
            pass

    ts_probs: Dict[str, float] = {}
    if models_dir is not None:
        ts_path = models_dir / "twin_score_v1.json"
        if ts_path.exists():
            try:
                d = json.loads(ts_path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("p"), dict):
                    ts_probs = {str(k): float(v) for k, v in d["p"].items() if isinstance(v, (int, float))}
            except Exception:
                pass

    merged: Dict[str, Dict[str, Any]] = {}

    def _upsert(a: str, b: str, ev: Dict[str, Any]) -> None:
        if a == b or a not in rugs or b not in rugs:
            return
        k = _pair_key(a, b)
        x, y = k.split("~", 1)
        cur = merged.get(k) or {"a": x, "b": y, "why": [], "n": 0}
        if ev.get("n") and int(ev["n"]) > int(cur.get("n") or 0):
            cur["n"] = int(ev["n"])
        for fld in ("p", "s", "sim", "cov", "geo", "score"):
            if ev.get(fld) is not None and (cur.get(fld) is None or float(ev[fld]) > float(cur[fld])):
                cur[fld] = float(ev[fld])
        for w in (ev.get("why") or []):
            if w and w not in cur["why"]:
                cur["why"].append(str(w))
        if ev.get("ctl"):
            cur["ctl"] = True
        merged[k] = cur

    for k, v in twin_pairs_raw.items():
        if "~" not in k or not isinstance(v, dict):
            continue
        a, b = k.split("~", 1)
        _upsert(a, b, v)

    for rid, r in rugs.items():
        for sm in (r.get("same") or []):
            if isinstance(sm, dict) and sm.get("id"):
                _upsert(rid, str(sm["id"]), {"score": sm.get("score") or 0, "why": ["catalog"]})
        for oid in (r.get("same_ok") or {}).keys():
            _upsert(rid, str(oid), {"why": ["checked"]})

    q_norm = str(q or "").strip().lower()
    st_flt = str(status or "pending").strip().lower()

    all_pairs: List[Dict[str, Any]] = []
    for k, ev in merged.items():
        a, b = ev["a"], ev["b"]
        ra, rb = rugs[a], rugs[b]
        fa, fb = flags[a], flags[b]
        if k in ts_probs and "p" not in ev:
            ev["p"] = ts_probs[k]

        ok_a = (ra.get("same_ok") or {}).get(b)
        ok_b = (rb.get("same_ok") or {}).get(a)
        ok_rec = ok_a or ok_b
        if isinstance(ok_rec, dict):
            if ok_rec.get("ok"):
                pair_status = "same"
            elif ok_rec.get("similar"):
                pair_status = "similar"
            else:
                pair_status = "diff"
        else:
            pair_status = "pending"

        is_rh = bool(fa["is_rect_hires"] and fb["is_rect_hires"])
        sim_pct = _compute_sim_pct(ev)

        if q_norm:
            hay = " ".join([
                a, b,
                str(ra.get("title") or ""), str(rb.get("title") or ""),
                str(ra.get("school") or ""), str(rb.get("school") or ""),
                str((ra.get("cat") or {}).get("src") or ""),
                str((rb.get("cat") or {}).get("src") or ""),
            ]).lower()
            if q_norm not in hay:
                continue

        all_pairs.append({
            "key": k,
            "a": a,
            "b": b,
            "title_a": str(ra.get("title") or a),
            "title_b": str(rb.get("title") or b),
            "school_a": str(ra.get("school") or ""),
            "school_b": str(rb.get("school") or ""),
            "src_a": str((ra.get("cat") or {}).get("src") or ""),
            "src_b": str((rb.get("cat") or {}).get("src") or ""),
            "w_a": fa["w"],
            "h_a": fa["h"],
            "w_b": fb["w"],
            "h_b": fb["h"],
            "has_rect_a": fa["has_rect"],
            "has_rect_b": fb["has_rect"],
            "is_rect_hires": is_rh,
            "thumb_a": f"/rugthumb/{a}.jpg",
            "thumb_b": f"/rugthumb/{b}.jpg",
            "sim_pct": sim_pct,
            "n_points": int(ev.get("n") or 0),
            "why": list(ev.get("why") or []),
            "status": pair_status,
            "by": str((ok_rec or {}).get("by") or "") if isinstance(ok_rec, dict) else "",
        })

    base_pool = [p for p in all_pairs if (not rect_hires or p["is_rect_hires"])]
    counts = {
        "all": len(base_pool),
        "pending": sum(1 for p in base_pool if p["status"] == "pending"),
        "resolved": sum(1 for p in base_pool if p["status"] != "pending"),
        "all_unfiltered": len(all_pairs),
        "rect_hires": sum(1 for p in all_pairs if p["is_rect_hires"]),
    }

    if st_flt == "pending":
        filtered = [p for p in base_pool if p["status"] == "pending"]
    elif st_flt == "resolved":
        filtered = [p for p in base_pool if p["status"] != "pending"]
    else:
        filtered = base_pool

    filtered.sort(key=lambda p: (
        0 if p["status"] == "pending" else 1,
        -p["sim_pct"],
        -p["n_points"],
        p["key"],
    ))
    lim = max(1, min(500, int(limit or 120)))
    off = max(0, int(offset or 0))
    return {
        "ok": True,
        "rect_hires": bool(rect_hires),
        "counts": counts,
        "total": len(filtered),
        "offset": off,
        "limit": lim,
        "pairs": filtered[off : off + lim],
    }


def apply_twins_bulk(
    *,
    rugs_dir: Path,
    action: str,
    pairs: List[Dict[str, Any]],
    who: str = "studio",
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    save_rug_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
    same_set_fn: Optional[Callable[[str, str, Optional[bool], bool, str], Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Bulk confirm ('same'), reject ('diff'), or mark similar ('similar') twin pairs."""
    act = str(action or "").strip().lower()
    if act not in ("same", "diff", "similar"):
        return 400, {"ok": False, "error": "invalid_twins_action"}
    if not isinstance(pairs, list) or not pairs:
        return 400, {"ok": False, "error": "pairs_required"}

    now = int(time.time())
    updated = 0
    errors = 0
    ok_val = act == "same"
    sim_val = act == "similar"
    by_lbl = f"revision:{who}"

    for it in pairs:
        if not isinstance(it, dict):
            errors += 1
            continue
        a = os.path.basename(str(it.get("a") or it.get("rid_a") or "").strip())
        b = os.path.basename(str(it.get("b") or it.get("rid_b") or "").strip())
        if not a or not b or a == b:
            errors += 1
            continue

        if same_set_fn is not None:
            ra = _load_one_rug(rugs_dir, a, load_rug_fn)
            rb = _load_one_rug(rugs_dir, b, load_rug_fn)
            if not ra or not rb:
                errors += 1
                continue
            same_set_fn(a, b, ok_val, sim_val, by_lbl)
            updated += 1
            continue

        ra = _load_one_rug(rugs_dir, a, load_rug_fn)
        rb = _load_one_rug(rugs_dir, b, load_rug_fn)
        if not ra or not rb:
            errors += 1
            continue

        for cur_id, oth_id, r_cur, r_oth in ((a, b, ra, rb), (b, a, rb, ra)):
            r_cur.setdefault("same_ok", {})
            if oth_id not in {x.get("id") for x in (r_cur.get("same") or []) if isinstance(x, dict)}:
                r_cur.setdefault("same", []).append({"id": oth_id, "score": 0})
            entry: Dict[str, Any] = {"ok": bool(ok_val), "by": by_lbl, "at": now}
            if sim_val:
                entry["similar"] = True
            r_cur["same_ok"][oth_id] = entry
            if ok_val:
                for fld in _SAME_PROP_FIELDS:
                    if not r_cur.get(fld) and r_oth.get(fld):
                        r_cur[fld] = r_oth[fld]
                        r_cur.setdefault("from_twin", {})[fld] = oth_id
            r_cur["updated"] = now
            _save_one_rug(rugs_dir, r_cur, save_rug_fn)
        updated += 1

    return 200, {"ok": True, "action": act, "updated": updated, "errors": errors}


# ---------------------------------------------------------------------------
# Tab 3: Schools T-115 ('Школы')
# ---------------------------------------------------------------------------

def _load_t115_clf(models_dir: Optional[Path]) -> Any:
    if models_dir is None:
        return None
    mp = models_dir / "school_struct_v1.json"
    if not mp.exists():
        return None
    try:
        mt = mp.stat().st_mtime
        if _T115_CLF_CACHE["mtime"] != mt or _T115_CLF_CACHE["clf"] is None:
            _T115_CLF_CACHE["clf"] = SS.SchoolStructClassifier.from_dict(
                json.loads(mp.read_text(encoding="utf-8"))
            )
            _T115_CLF_CACHE["mtime"] = mt
        return _T115_CLF_CACHE["clf"]
    except Exception:
        return None


def _predict_t115(
    r: Dict[str, Any],
    batch_rugs: Dict[str, Any],
    clf: Any = None,
) -> Optional[Dict[str, Any]]:
    rid = str(r.get("id") or "")
    sug = (batch_rugs.get(rid) or {}).get("school_suggest") or r.get("batch_school_suggest") or r.get("school_suggest")
    if isinstance(sug, dict) and (sug.get("school") or sug.get("probs") or sug.get("top3")):
        return sug
    if clf is None:
        return None
    try:
        import numpy as np
        x = SS.extract_structural_features(r, image_bgr=None, motif_vocab=clf.motif_vocab, emb=r.get("dinov3_emb"))
        need = len(clf.scaler_mean_) if clf.scaler_mean_ is not None else len(x)
        if len(x) < need:
            x = np.pad(x, (0, need - len(x)))
        elif len(x) > need:
            x = x[:need]
        return clf.predict(x)
    except Exception:
        return None


def _is_baku_shirvan_case(r: Dict[str, Any], sug: Dict[str, Any]) -> bool:
    if LNA.is_baku_shirvan_ambiguous(sug):
        return True
    cur = str(r.get("school") or "").strip().lower()
    pred = str(sug.get("school") or "").strip().lower()
    if cur in ("baku", "shirvan") and pred in ("baku", "shirvan") and cur != pred:
        return True
    probs = dict(sug.get("probs") or {})
    for it in (sug.get("top3") or []):
        if isinstance(it, dict) and it.get("school") and it.get("p") is not None:
            probs.setdefault(str(it["school"]), float(it["p"]))
    pb = float(probs.get("baku") or 0.0)
    ps = float(probs.get("shirvan") or 0.0)
    if pb > 0 and ps > 0 and abs(pb - ps) <= 0.25 and max(pb, ps) >= 0.25:
        return True
    return pred in ("baku", "shirvan") and cur in ("", "guba-shirvan", "baku", "shirvan")


def build_school_items(
    *,
    data_dir: Path,
    rugs_dir: Path,
    models_dir: Optional[Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    rect_hires: bool = True,
    flt: str = "pending",
    q: str = "",
    limit: int = 120,
    offset: int = 0,
) -> Dict[str, Any]:
    """Build grid of carpets with T-115 school suggestions & Baku-vs-Shirvan filter."""
    rugs = _iter_active_rugs(rugs_dir, load_rug_fn)
    batch_rugs: Dict[str, Any] = {}
    bp = data_dir / "wave5_batch_suggestions.json"
    if bp.exists():
        try:
            raw = json.loads(bp.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("rugs"), dict):
                batch_rugs = raw["rugs"]
        except Exception:
            pass
    clf = _load_t115_clf(models_dir)
    q_norm = str(q or "").strip().lower()
    flt_norm = str(flt or "pending").strip().lower()

    all_items: List[Dict[str, Any]] = []
    for rid, r in rugs.items():
        if r.get("sch_keep") or r.get("sch_unk"):
            continue
        sug = _predict_t115(r, batch_rugs, clf=clf)
        if not sug:
            continue
        top3 = list(sug.get("top3") or [])
        probs = dict(sug.get("probs") or {})
        for it in top3:
            if isinstance(it, dict) and it.get("school") and it.get("p") is not None:
                probs.setdefault(str(it["school"]), float(it["p"]))
        pred = str(sug.get("school") or (top3[0].get("school") if top3 and isinstance(top3[0], dict) else "") or "").strip()
        if not pred:
            continue
        conf = sug.get("confidence")
        if conf is None:
            conf = probs.get(pred) or (top3[0].get("p") if top3 and isinstance(top3[0], dict) else 0.0) or 0.0
        cur_sch = str(r.get("school") or "").strip()
        sch_by = str(r.get("school_by") or "")
        is_confirmed = bool(
            cur_sch
            and cur_sch not in ("guba-shirvan", "ganja-gazakh")
            and (sch_by.startswith("revision:") or sch_by.startswith("/m") or sch_by in ("human", "studio", "expert"))
        )
        is_bs = _is_baku_shirvan_case(r, sug)
        fl = _rug_flags(r)

        if q_norm:
            hay = " ".join([
                rid,
                str(r.get("title") or ""),
                cur_sch,
                SCHOOL_LABELS_RU.get(cur_sch, ""),
                pred,
                SCHOOL_LABELS_RU.get(pred, ""),
                str((r.get("cat") or {}).get("src") or ""),
            ]).lower()
            if q_norm not in hay:
                continue

        all_items.append({
            "rid": rid,
            "title": str(r.get("title") or rid),
            "cur_school": cur_sch,
            "cur_school_ru": SCHOOL_LABELS_RU.get(cur_sch, cur_sch or "—"),
            "school_by": sch_by,
            "suggested_school": pred,
            "suggested_school_ru": SCHOOL_LABELS_RU.get(pred, pred),
            "confidence": round(float(conf), 4),
            "top3": [
                {
                    "school": str(t.get("school") or ""),
                    "school_ru": SCHOOL_LABELS_RU.get(str(t.get("school") or ""), str(t.get("school") or "")),
                    "p": round(float(t.get("p") or 0.0), 4),
                }
                for t in top3[:3] if isinstance(t, dict) and t.get("school")
            ],
            "p_baku": round(float(probs.get("baku") or 0.0), 4),
            "p_shirvan": round(float(probs.get("shirvan") or 0.0), 4),
            "is_baku_shirvan": is_bs,
            "is_confirmed": is_confirmed,
            "conflict": bool(cur_sch and cur_sch != pred),
            "w": fl["w"],
            "h": fl["h"],
            "has_rect": fl["has_rect"],
            "is_hires": fl["is_hires"],
            "is_rect_hires": fl["is_rect_hires"],
            "thumb_url": f"/rugthumb/{rid}.jpg",
            "open_url": f"/?rug={rid}",
        })

    base_pool = [x for x in all_items if (not rect_hires or x["is_rect_hires"])]
    counts = {
        "all": len(base_pool),
        "pending": sum(1 for x in base_pool if not x["is_confirmed"]),
        "baku_shirvan": sum(1 for x in base_pool if x["is_baku_shirvan"]),
        "confirmed": sum(1 for x in base_pool if x["is_confirmed"]),
        "all_unfiltered": len(all_items),
        "rect_hires": sum(1 for x in all_items if x["is_rect_hires"]),
    }

    if flt_norm == "baku_shirvan":
        filtered = [x for x in base_pool if x["is_baku_shirvan"]]
    elif flt_norm == "confirmed":
        filtered = [x for x in base_pool if x["is_confirmed"]]
    elif flt_norm == "all":
        filtered = base_pool
    else:
        filtered = [x for x in base_pool if not x["is_confirmed"]]

    filtered.sort(key=lambda x: (
        0 if not x["is_confirmed"] else 1,
        0 if x["is_baku_shirvan"] else 1,
        -x["confidence"],
        x["rid"],
    ))
    lim = max(1, min(500, int(limit or 120)))
    off = max(0, int(offset or 0))
    return {
        "ok": True,
        "rect_hires": bool(rect_hires),
        "counts": counts,
        "total": len(filtered),
        "offset": off,
        "limit": lim,
        "items": filtered[off : off + lim],
    }


def apply_schools_bulk(
    *,
    data_dir: Path,
    rugs_dir: Path,
    items: List[Dict[str, Any]],
    who: str = "studio",
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    save_rug_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Confirm T-115 (or chosen) school labels across a batch of carpets."""
    if not isinstance(items, list) or not items:
        return 400, {"ok": False, "error": "items_required"}

    batch_rugs: Dict[str, Any] = {}
    bp = data_dir / "wave5_batch_suggestions.json"
    if bp.exists():
        try:
            raw = json.loads(bp.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("rugs"), dict):
                batch_rugs = raw["rugs"]
        except Exception:
            pass

    now = int(time.time())
    updated = 0
    errors = 0
    by_lbl = f"revision:{who}"

    for it in items:
        if not isinstance(it, dict):
            errors += 1
            continue
        rid = os.path.basename(str(it.get("rid") or "").strip())
        r = _load_one_rug(rugs_dir, rid, load_rug_fn)
        if not r:
            errors += 1
            continue
        sch = str(it.get("school") or "").strip()
        if not sch:
            sug = (batch_rugs.get(rid) or {}).get("school_suggest") or r.get("batch_school_suggest") or r.get("school_suggest") or {}
            sch = str(sug.get("school") or "").strip()
        if not sch:
            errors += 1
            continue

        prev_sch = r.get("school")
        if prev_sch and prev_sch != sch:
            h = r.setdefault("hist", {}).setdefault("school", [])
            h.append({"v": prev_sch, "by": r.get("school_by") or "", "at": now, "repl_by": by_lbl})
            del h[:-20]
        r["school"] = sch
        r["school_by"] = by_lbl
        if isinstance(r.get("from_twin"), dict):
            r["from_twin"].pop("school", None)
        r.setdefault("micro", {}).setdefault("sch", {}).setdefault("s", {})[who] = {"a": sch, "w": 2, "t": now}
        r["updated"] = now
        _save_one_rug(rugs_dir, r, save_rug_fn)
        updated += 1

    return 200, {"ok": True, "updated": updated, "errors": errors}


# ---------------------------------------------------------------------------
# Tab 4: Recolors SchemeFit + 2.5D ('Раскраски')
# ---------------------------------------------------------------------------

def _load_scheme_matrices(work_dir: Path, bundle_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    mats: Dict[str, Dict[str, Any]] = {}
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
                    mat = s.get("matrix") if isinstance(s.get("matrix"), dict) else s
                    rows = list(mat.get("rows") or [])
                    pal = list(s.get("palette") or mat.get("palette") or ["#f5f0e6", "#1a1a1a"])
                    if rows:
                        mats[sid] = {
                            "name": str(s.get("name_az") or s.get("name") or sid),
                            "palette": pal,
                            "rows": rows,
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
            mat = d.get("matrix") or {}
            rows = list(mat.get("rows") or [])
            pal = list(d.get("palette") or mat.get("palette") or mats.get(sid, {}).get("palette") or ["#f5f0e6", "#1a1a1a"])
            meta = d.get("meta") or {}
            if rows:
                mats[sid] = {
                    "name": str(meta.get("name_az") or meta.get("name") or mats.get(sid, {}).get("name") or sid),
                    "palette": pal,
                    "rows": rows,
                }
    return mats


def etalon_paths(data_dir: Path, repo_root: Optional[Path] = None) -> List[Path]:
    paths = [data_dir / "recolor_etalons.jsonl"]
    if repo_root is not None:
        try:
            if data_dir.resolve() == (repo_root / "cps" / "data").resolve():
                paths.append(repo_root / "data" / "recolor_etalons.jsonl")
        except OSError:
            pass
    return paths


def _resolve_img(rid: str, data_dir: Optional[Path], img_path_fn: Optional[Callable[[str], Optional[str]]]) -> Optional[str]:
    p = img_path_fn(rid) if img_path_fn is not None else None
    if not p and data_dir is not None:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = data_dir / "rug_img" / f"{rid}{ext}"
            if cand.exists():
                p = str(cand)
                break
    return p if p and os.path.exists(p) else None


def _algo_ver() -> str:
    try:
        from . import scheme_fit as SF
    except ImportError:
        import scheme_fit as SF
    return RR.algo_version(SF.load_calibration(), SF.load_dyes())


def _fit_preview_for_mark(
    *,
    rid: str,
    mark: Dict[str, Any],
    ver: str,
    sch_mat: Optional[Dict[str, Any]],
    img_path: Optional[str],
    run_fit: bool = True,
    img_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Предсказание SchemeFit. mark.recolor здесь не читается: оценивается ответ машины."""
    if not sch_mat or not sch_mat.get("rows"):
        return {"palette": ["#f5f0e6", "#1a1a1a"], "rows": ["01", "10"], "r2": 0.0, "source": "fallback"}
    ck = ver
    if ck in _FIT_CACHE:
        return _FIT_CACHE[ck]

    preview: Optional[Dict[str, Any]] = None
    if run_fit:
        img_p = img_path
        if img_p:
            try:
                import numpy as np
                from PIL import Image
                try:
                    from . import scheme_fit as SF
                except ImportError:
                    import scheme_fit as SF
                if img_cache is not None and rid in img_cache:
                    rgb, cpal = img_cache[rid]
                else:
                    rgb = np.asarray(Image.open(img_p).convert("RGB"))
                    cpal = SF.extract_carpet_palette(rgb, k_max=7)
                    if img_cache is not None:
                        img_cache[rid] = (rgb, cpal)
                H, W = rgb.shape[:2]
                bx, by_, bw, bh = [float(v) for v in (mark.get("box") or [0, 0, 1, 1])]
                x0, y0 = max(0, int(round(bx * W))), max(0, int(round(by_ * H)))
                x1, y1 = min(W, max(x0 + 4, int(round((bx + bw) * W)))), min(H, max(y0 + 4, int(round((by_ + bh) * H))))
                crop = rgb[y0:y1, x0:x1]
                res = SF.fit_scheme_to_crop(crop, sch_mat, carpet_palette=cpal, split_regions=True)
                fs = res.get("fitted_scheme") or {}
                if fs.get("rows") and fs.get("palette"):
                    preview = {
                        "palette": [str(c) for c in fs["palette"]],
                        "rows": [str(rw) for rw in fs["rows"]],
                        "r2": round(float(res.get("fit_score") or 0.0), 4),
                        "source": "schemefit",
                    }
            except Exception:
                preview = None

    if preview is None:
        return {
            "palette": [str(c) for c in (sch_mat.get("palette") or ["#f5f0e6", "#1a1a1a"])],
            "rows": [str(rw) for rw in (sch_mat.get("rows") or [])],
            "r2": 0.0,
            "source": "scheme_base",
        }
    if len(_FIT_CACHE) > 512:
        _FIT_CACHE.clear()
    _FIT_CACHE[ck] = preview
    return preview


def build_recolor_items(
    *,
    data_dir: Path,
    rugs_dir: Path,
    work_dir: Path,
    repo_root: Optional[Path] = None,
    bundle_path: Optional[Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    img_path_fn: Optional[Callable[[str], Optional[str]]] = None,
    rect_hires: bool = True,
    status: str = "pending",
    q: str = "",
    limit: int = 80,
    offset: int = 0,
    fit_limit: int = 24,
    who: str = "studio",
) -> Dict[str, Any]:
    """Build grid of crop <-> SchemeFit recolor pairs (+ 2.5D pile preview support)."""
    rugs = _iter_active_rugs(rugs_dir, load_rug_fn)
    mats = _load_scheme_matrices(work_dir, bundle_path)
    et = RE.load_state(etalon_paths(data_dir, repo_root))
    et_kind = et.pair_kind()
    active_recs = {(str(r.get("rid") or ""), str(r.get("mark_id") or "")): r for r in et.records}
    log = RR.Log(data_dir)
    algo = _algo_ver()
    q_norm = str(q or "").strip().lower()
    st_flt = str(status or "pending").strip().lower()

    all_items: List[Dict[str, Any]] = []
    for rid, r in rugs.items():
        fl = _rug_flags(r)
        rc_votes = ((r.get("micro") or {}).get("recolor") or {})
        for m in (r.get("marks") or []):
            if not isinstance(m, dict) or m.get("status") != "confirmed":
                continue
            sid = str(m.get("scheme") or "").strip()
            box = m.get("box")
            if not sid or not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            mid = str(m.get("id") or "")
            pair = (rid, mid)
            legacy_rc = None if pair in et.decided else RE.mark_coloring(m)
            kind = et_kind.get(pair) or ("" if pair in et.decided else et_kind.get((rid, sid)) or "")
            if not kind and legacy_rc:
                kind = "legacy"
            m_votes = rc_votes.get(mid) if isinstance(rc_votes.get(mid), dict) else {}
            voted_bad = any(isinstance(v, dict) and v.get("a") == "bad" for v in m_votes.values())

            sch_mat = mats.get(sid)
            ident = None
            review = None
            if pair in log.pairs:  # версию (хэш фото) считаем только там, где есть ответы
                ident = RR.versions(rid=rid, mark=m, scheme_id=sid, scheme=sch_mat,
                                    img_path=_resolve_img(rid, data_dir, img_path_fn), algo_ver=algo)
                review = log.active.get(ident["ver"])
            if kind:
                item_status = "etalon"
            elif review:
                item_status = RR.STATUS[review["action"]]
            elif voted_bad:
                item_status = "bad"
            else:
                item_status = "pending"

            sch_name = (sch_mat or {}).get("name") or sid
            if q_norm:
                hay = " ".join([
                    rid,
                    str(r.get("title") or ""),
                    str(r.get("school") or ""),
                    sid,
                    sch_name,
                    str(m.get("motif") or ""),
                    str(m.get("motif_text") or ""),
                ]).lower()
                if q_norm not in hay:
                    continue

            bstr = ",".join(f"{float(v):.4f}" for v in box)
            all_items.append({
                "rid": rid,
                "rug_title": str(r.get("title") or rid),
                "school": str(r.get("school") or ""),
                "mark_id": mid,
                "scheme": sid,
                "scheme_name": sch_name,
                "zone": str(m.get("zone") or ""),
                "box": [float(v) for v in box],
                "angle": int(m.get("angle") or 0),
                "flip": int(m.get("flip") or 0),
                "status": item_status,
                "etalon_kind": kind,
                "review": ({k: review.get(k) for k in ("id", "action", "reason", "who", "ts")} if review else None),
                "_ident": ident,
                "_saved": active_recs.get(pair) or active_recs.get((rid, "")) or legacy_rc,
                "w": fl["w"],
                "h": fl["h"],
                "has_rect": fl["has_rect"],
                "is_hires": fl["is_hires"],
                "is_rect_hires": fl["is_rect_hires"],
                "crop_url": f"/api/rugs/{rid}/crop?b={bstr}&s=180&pad=0.12",
                "scheme_img": f"/out/{sid}_x12.png",
                "pbr_img": f"/api/patterns/{sid}/pbr_preview.png?long_side=240",
                "_mark": m,
            })

    base_pool = [x for x in all_items if (not rect_hires or x["is_rect_hires"])]
    queue = ("pending", "skipped")  # пропущенные возвращаются в конце очереди
    counts = {k: sum(1 for x in base_pool if x["status"] == k)
              for k in ("accepted", "fix", "shape", "skipped", "etalon", "bad")}
    counts.update({
        "all": len(base_pool),
        "pending": sum(1 for x in base_pool if x["status"] in queue),
        "verified": sum(1 for x in base_pool if x["etalon_kind"] == "reference"),
        "legacy": sum(1 for x in base_pool if x["etalon_kind"] == "legacy"),
        "all_unfiltered": len(all_items),
        "rect_hires": sum(1 for x in all_items if x["is_rect_hires"]),
    })
    rated = counts["accepted"] + counts["fix"]  # пропуски в долю совпадений не входят
    counts["match_share"] = round(counts["accepted"] / rated, 4) if rated else None

    if st_flt == "pending":
        filtered = [x for x in base_pool if x["status"] in queue]
    elif st_flt in ("accepted", "fix", "shape", "skipped", "etalon", "bad"):
        filtered = [x for x in base_pool if x["status"] == st_flt]
    else:
        filtered = base_pool

    filtered.sort(key=lambda x: (
        {"pending": 0, "skipped": 1}.get(x["status"], 2),
        x["rid"],
        x["mark_id"],
    ))
    lim = max(1, min(300, int(limit or 80)))
    off = max(0, int(offset or 0))
    sliced = filtered[off : off + lim]

    for x in all_items:
        if x not in sliced:
            x.pop("_mark", None)

    out_items: List[Dict[str, Any]] = []
    img_cache: Dict[str, Any] = {}
    fit_deadline = time.monotonic() + 8.0
    fitted = 0
    for x in sliced:
        mk = x.pop("_mark")
        ident = x.pop("_ident")
        saved = x.pop("_saved")
        sch_mat = mats.get(x["scheme"])
        img_p = _resolve_img(x["rid"], data_dir, img_path_fn)
        ident = ident or RR.versions(rid=x["rid"], mark=mk, scheme_id=x["scheme"], scheme=sch_mat,
                                     img_path=img_p, algo_ver=algo)
        x.update(ident)
        if x["status"] == "etalon" and saved and saved.get("rows"):
            preview = {"palette": [str(c) for c in saved["palette"]], "rows": [str(r) for r in saved["rows"]],
                       "r2": 1.0, "source": "saved"}
        else:
            cached = ident["ver"] in _FIT_CACHE
            allow_fit = cached or (fitted < fit_limit and time.monotonic() < fit_deadline)
            preview = _fit_preview_for_mark(rid=x["rid"], mark=mk, ver=ident["ver"], sch_mat=sch_mat,
                                            img_path=img_p, run_fit=allow_fit, img_cache=img_cache)
            fitted += 0 if cached else 1
        x["preview"] = preview
        x["rateable"] = x["status"] != "etalon" and preview.get("source") == "schemefit"
        out_items.append(x)

    return {
        "ok": True,
        "rect_hires": bool(rect_hires),
        "counts": counts,
        "total": len(filtered),
        "offset": off,
        "limit": lim,
        "items": out_items,
        "undo": log.last_batch(who),
    }


def review_recolors(
    *,
    data_dir: Path,
    rugs_dir: Path,
    work_dir: Path,
    action: str,
    items: List[Dict[str, Any]],
    batch: str,
    reason: str = "",
    who: str = "studio",
    bundle_path: Optional[Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    img_path_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Быстрая оценка выбранной партии. Пишет только в recolor_reviews.jsonl."""
    act = str(action or "").strip().lower()
    reason = str(reason or "").strip().lower()
    batch = str(batch or "").strip()
    if act not in RR.ACTIONS:
        return 400, {"ok": False, "error": "invalid_review_action"}
    if reason not in RR.REASONS or (reason and act != "quick.fix"):
        return 400, {"ok": False, "error": "invalid_reason"}
    if not batch or len(batch) > 64:
        return 400, {"ok": False, "error": "batch_required"}
    if not isinstance(items, list) or not items or len(items) > 300:
        return 400, {"ok": False, "error": "items_required"}

    mats = _load_scheme_matrices(work_dir, bundle_path)
    algo = _algo_ver()
    img_cache: Dict[str, Any] = {}

    def resolve(it: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
        rid = os.path.basename(str(it.get("rid") or "").strip())
        mid = str(it.get("mark_id") or "").strip()
        r = _load_one_rug(rugs_dir, rid, load_rug_fn) if rid else None
        m = next((mk for mk in ((r or {}).get("marks") or []) if isinstance(mk, dict) and str(mk.get("id") or "") == mid), None)
        if not mid or not m or m.get("status") != "confirmed":
            return "not_found", None
        sid = str(m.get("scheme") or "").strip()
        if not sid or str(it.get("scheme") or sid) != sid:
            return "stale_version", None
        img_p = _resolve_img(rid, data_dir, img_path_fn)
        ident = RR.versions(rid=rid, mark=m, scheme_id=sid, scheme=mats.get(sid), img_path=img_p, algo_ver=algo)
        prev = _fit_preview_for_mark(rid=rid, mark=m, ver=ident["ver"], sch_mat=mats.get(sid),
                                     img_path=img_p, img_cache=img_cache)
        if prev.get("source") != "schemefit" and act != "skip":
            return "not_rateable", None
        return "", {"rid": rid, "mark_id": mid, "scheme_id": sid,
                    "variant": {"palette": prev["palette"], "rows": prev["rows"]}, **ident}

    return 200, RR.apply_batch(data_dir, batch=batch, action=act, reason=reason, items=items, who=who, resolve=resolve)


def apply_recolors_bulk(
    *,
    data_dir: Path,
    rugs_dir: Path,
    work_dir: Path,
    action: str,
    items: List[Dict[str, Any]],
    who: str = "studio",
    bundle_path: Optional[Path] = None,
    load_rug_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    save_rug_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
    img_path_fn: Optional[Callable[[str], Optional[str]]] = None,
    verified: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    """'bad' — пакетное «мимо»; 'etalon' — ровно один явно проверенный эталон."""
    act = str(action or "").strip().lower()
    if act not in ("etalon", "bad"):
        return 400, {"ok": False, "error": "invalid_recolor_action"}
    if not isinstance(items, list) or not items:
        return 400, {"ok": False, "error": "items_required"}
    if act == "etalon" and len(items) != 1:
        return 400, {"ok": False, "error": "etalon_one_at_a_time"}
    if act == "etalon" and verified is not True:
        return 400, {"ok": False, "error": "not_verified"}

    mats = _load_scheme_matrices(work_dir, bundle_path)
    now = int(time.time())
    updated = 0
    errors = 0
    etalon_log = data_dir / "recolor_etalons.jsonl"

    for it in items:
        if not isinstance(it, dict):
            errors += 1
            continue
        rid = os.path.basename(str(it.get("rid") or "").strip())
        mid = str(it.get("mark_id") or "").strip()
        r = _load_one_rug(rugs_dir, rid, load_rug_fn)
        if not r:
            errors += 1
            continue
        m = next((mk for mk in (r.get("marks") or []) if isinstance(mk, dict) and str(mk.get("id") or "") == mid), None)
        if not m:
            errors += 1
            continue
        sid = str(it.get("scheme") or m.get("scheme") or "").strip()

        if act == "etalon":
            pal = [str(c) for c in (it.get("palette") or [])]
            rows_m = [str(rw) for rw in (it.get("rows") or [])]
            img_p = _resolve_img(rid, data_dir, img_path_fn)
            err = "not_found" if not mid or m.get("status") == "rejected" else RE.check_reference(
                palette=pal, rows=rows_m, box=m.get("box"), image_path=img_p, has_scheme=sid in mats)
            if err:
                return 400, {"ok": False, "error": err, "updated": 0, "errors": 1}
            RE.append_jsonl(etalon_log, RE.reference_record(
                rid=rid, mark_id=mid, scheme_id=sid, box=m.get("box"), angle=m.get("angle"), flip=m.get("flip"),
                palette=pal, rows=rows_m, who=who, now=time.time(), source="revision_recolor"))
            m["recolor"] = RE.reference_coloring(m.get("recolor"), pal, rows_m, f"revision:{who}", now)

        r.setdefault("micro", {}).setdefault("recolor", {}).setdefault(mid or sid, {})[who] = {
            "a": act,
            "w": 2,
            "t": now,
        }
        r["updated"] = now
        _save_one_rug(rugs_dir, r, save_rug_fn)
        updated += 1

    return 200, {"ok": True, "action": act, "updated": updated, "errors": errors}
