"""auto_decisions.py — Интеграция локальных ML-моделей и калиброванных порогов автоприёма.

Вынесено из cps/rugs.py (см. AGENTS.md):
  1. prepend_field_cand(): добавляет предсказание field_net_v1 первым кандидатом (cand0)
     перед эвристическими кандидатами rug_mesh.field_cands(), сохраняя fallback.
  2. corner_auto_ok(): проверяет согласие TTA углов (corner_refine.tta) по порогу
     100% точности (smax <= 0.0020, см. eval_out/corner_tta_auto_accept_report.md).
  3. export_human_decisions(): собирает дельту новых ручных решений (поле, углы, разметка)
     для дообучения field_net_v2 и калибровки порогов автоприёма (Active Learning).
"""
import json
import os


CORNER_TTA_AUTO_SMAX = 0.0020  # 0.20% меньшей стороны (100% точность по corner_tta_auto_accept_report.md)
_KERIMOV_SUG_CACHE = None


def _load_kerimov_suggestions():
    """Загружает предвычисленные подсказки адаптера Керимова (eval_out/kerimov_unnamed_suggestions.json)."""
    global _KERIMOV_SUG_CACHE
    if _KERIMOV_SUG_CACHE is not None:
        return _KERIMOV_SUG_CACHE
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    cands = (
        os.path.join(here, "models", "kerimov_unnamed_suggestions.json"),
        os.path.join(root, "eval_out", "kerimov_unnamed_suggestions.json"),
    )
    by_rid = {}
    for p in cands:
        if os.path.isfile(p):
            try:
                data = json.load(open(p, encoding="utf-8"))
                for item in data.get("suggestions") or []:
                    rid = item.get("rid")
                    if rid:
                        by_rid.setdefault(rid, []).append(item)
                break
            except Exception:
                pass
    _KERIMOV_SUG_CACHE = by_rid
    return _KERIMOV_SUG_CACHE


def _box_iou(a, b):
    if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == 4 and len(b) == 4):
        return 0.0
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)
    return inter / union


def merge_kerimov_elem_opts(rid, existing_opts, box=None, min_score=0.68, max_total=6):
    """Добавляет подсказки схем Керимова (от kerimov_adapter_v2) в варианты имён элемента для /m."""
    opts = list(existing_opts or [])
    items = _load_kerimov_suggestions().get(rid) or []
    if not items:
        return opts

    matched = None
    if box is not None:
        best_iou = 0.0
        for it in items:
            iou = _box_iou(box, it.get("box"))
            if iou > best_iou:
                best_iou = iou
                matched = it
        if best_iou < 0.35:
            matched = None
    if matched is None:
        matched = max(items, key=lambda it: float(it.get("top1_score") or 0.0))

    seen_sc = {o.get("sc") for o in opts if o.get("sc")}
    extra = []
    for cand in matched.get("top3") or []:
        sc_id = cand.get("scheme_id") or ""
        score = float(cand.get("score") or 0.0)
        if not sc_id or sc_id in seen_sc or score < min_score:
            continue
        seen_sc.add(sc_id)
        name = cand.get("name") or cand.get("ru") or sc_id
        if cand.get("ru") and cand.get("name") and cand["ru"] != cand["name"]:
            name = f"{cand['name']} ({cand['ru']})"
        extra.append({
            "id": "sc:" + sc_id,
            "name": name,
            "src": "kerimov_adapter",
            "sim": round(score, 3),
            "sc": sc_id,
        })
    if not extra:
        return opts
    # Ставим уверенную подсказку адаптера первой, если обычные варианты слабее
    merged = extra + opts if (not opts or float(extra[0]["sim"]) >= 0.75) else (opts + extra)
    return merged[:max_total]


def field_cand0(img_bgr, nst=48):
    """Возвращает cand0 от field_net_v1 в формате rug_mesh.field_cands() или None."""
    try:
        import field_net
        if not field_net.available():
            return None
        res = field_net.predict(img_bgr, tta=True, n_pts=nst)
    except Exception:
        return None
    if not res or not res.get("has_border") or not res.get("curves"):
        return None
    h, w = img_bgr.shape[:2]
    sh = max(1, min(w, h))
    curves = res["curves"]
    depths = [sum(curves[sd]) / max(1, len(curves[sd])) for sd in ("top", "bot", "left", "right")]
    med_depth = int(round(sum(depths) / len(depths)))
    return {
        "depth": med_depth,
        "depth_pct": round(med_depth / float(sh) * 100.0, 1),
        "p": round(float(res.get("prob") or 0.0), 2),
        "curves": curves,
        "src": res.get("src") or "field_net_v1",
        "smax_pct": res.get("smax_pct"),
        "has_border": True,
    }


def prepend_field_cand(img_bgr, heuristic_cands, nst=48, max_total=4):
    """Ставит cand0 от field_net_v1 первым в списке кандидатов поля, сохраняя эвристики как запасные."""
    base = list(heuristic_cands or [])
    c0 = field_cand0(img_bgr, nst=nst)
    if c0 is None:
        return base
    return [c0] + base[:max(0, max_total - 1)]


def corner_auto_ok(tta_res, max_smax=CORNER_TTA_AUTO_SMAX):
    """True, если углы по TTA сошлись в пределах калиброванного порога 100% точности."""
    if not tta_res or "smax" not in tta_res or tta_res["smax"] is None:
        return False
    try:
        return float(tta_res["smax"]) <= float(max_smax)
    except (TypeError, ValueError):
        return False


def export_human_decisions(d_rugs, since_ts=0):
    """Собирает сводку новых ручных решений экспертов для Active Learning (field_net_v2, углы, метки)."""
    out = {"field_hand": [], "quad_human": [], "marks_verified": 0, "scanned": 0}
    if not d_rugs or not os.path.isdir(d_rugs):
        return out
    for fn in sorted(os.listdir(d_rugs)):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(d_rugs, fn)
        try:
            if since_ts and os.path.getmtime(p) < since_ts:
                continue
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
        except Exception:
            continue
        out["scanned"] += 1
        rid = r.get("id") or fn[:-5]
        fld = (r.get("layout") or {}).get("field") or {}
        if fld.get("src") == "hand" and fld.get("curves"):
            out["field_hand"].append({"id": rid, "t": fld.get("t") or 0, "nofield": bool(fld.get("nofield"))})
        if r.get("quad") and r.get("quad_src") in ("hand", "human", "ok"):
            out["quad_human"].append({"id": rid, "t": r.get("updated") or 0})
        for m in r.get("marks") or []:
            if m.get("status") in ("confirmed", "rejected"):
                out["marks_verified"] += 1
    return out


def install(app, d_rugs):
    """Подключает read-only эндпоинты /api/open/decisions_delta и /api/open/kerimov_suggest."""
    @app.get("/api/open/decisions_delta")
    def api_decisions_delta(since: int = 0):
        res = export_human_decisions(d_rugs, since_ts=max(0, int(since)))
        return {
            "scanned": res["scanned"],
            "field_hand_count": len(res["field_hand"]),
            "quad_human_count": len(res["quad_human"]),
            "marks_verified": res["marks_verified"],
            "field_hand": res["field_hand"],
            "quad_human": res["quad_human"],
        }

    @app.get("/api/open/kerimov_suggest")
    def api_kerimov_suggest(rid: str = "", min_score: float = 0.65):
        by_rid = _load_kerimov_suggestions()
        if rid:
            items = [it for it in (by_rid.get(rid) or []) if float(it.get("top1_score") or 0.0) >= min_score]
            return {"rid": rid, "count": len(items), "items": items}
        total = sum(len(v) for v in by_rid.values())
        high = sum(1 for v in by_rid.values() for it in v if float(it.get("top1_score") or 0.0) >= 0.72)
        return {"rugs": len(by_rid), "total_suggestions": total, "high_conf": high}

