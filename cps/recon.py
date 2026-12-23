"""T-157: единая модель реконструкции ковра (вкладка «④ Реконструкция»).

Проект лежит в data/recon/<rid>.json отдельно от карточки ковра: старые карточки не меняются,
а сохранение карточки не может стереть проект. Контракт описан в cps/RECON.md.

Все координаты — пиксели выпрямленного изображения (rect), к которому привязан проект
(`rect.key`). Если выпрямление или разметка изменились, проект не сдвигается молча:
он открывается как был, с пометкой `stale`, а перестройка — отдельное действие.

Масштаб: rect px → условные клетки (по каждой оси свой коэффициент, начало — левый верхний
угол поля) → узлы (только при явном подтверждении соответствия клетка ↔ узел).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

VERSION = 3
# всё состояние проекта, которое меняют действия и возвращает отмена. Новый ключ — только сюда
STATE_KEYS = ("rect", "frame", "scale", "guides", "candidates", "retired", "repeats")
SIDES = ("top", "right", "bottom", "left")
CUT_TOL = 0.002                       # разделитель «тот же», если доля глубины каймы не изменилась
HISTORY_MAX = 20
RINGS = ("main", "minor", "guard", "field")
T165_CONTRACT = "t165_scale_v1"
T165_MAX_CHARS = 200_000
T158_CONTRACT = "t158_guides_v1"
GUIDE_ACTIONS = ("guide_add", "guide_accept", "guide_move", "guide_lock", "guide_delete")
REPEAT_ACTIONS = ("repeat_create", "repeat_update", "repeat_delete")
MIRRORS = ("none", "alternate", "all")
MIN_STRIP_PX, MIN_UNIT_PX = 3, 4      # уже этого полосу и раппорт не берём
SAME_LINE_PX = 4                      # кандидат ближе этого к ручной (или удалённой) линии — это она же


class ReconError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


# ---------- геометрия ----------
def rect_info(meta: Dict[str, Any]) -> Dict[str, Any]:
    """meta = содержимое rug_rect/<id>.q.json → {key, w, h}."""
    sig = [[round(float(v), 5) for v in p] for p in meta.get("quad") or []]
    raw = json.dumps([sig, meta.get("fix_t") or 0, int(meta["w"]), int(meta["h"])])
    return {"key": hashlib.sha256(raw.encode()).hexdigest()[:16], "w": int(meta["w"]), "h": int(meta["h"])}


def field_margins(layout: Dict[str, Any]) -> Optional[List[float]]:
    """Отступы поля [левый, верхний, правый, нижний] в долях rect — та же формула, что в редакторе."""
    F = (layout or {}).get("field") or {}
    if F.get("none") or F.get("no_border"):
        return [0.0, 0.0, 0.0, 0.0]
    C, fw, fh = F.get("curves"), F.get("w"), F.get("h")
    if not C or not fw or not fh:
        return None

    def avg(k: str) -> float:
        v = C.get(k) or []
        return sum(v) / len(v) if v else 0.0

    return [avg("left") / fw, avg("top") / fh, avg("right") / fw, avg("bot") / fh]


def band_sides(outer: List[float], inner: List[float]) -> Dict[str, List[float]]:
    """Полоса на каждой стороне: полуинтервал [lo, hi) поперёк стороны в rect px (y — top/bottom, x — left/right)."""
    (ox, oy, ow, oh), (ix, iy, iw, ih) = outer, inner
    r = lambda a, b: [round(a, 2), round(b, 2)]
    return {"top": r(oy, iy), "right": r(ix + iw, ox + ow), "bottom": r(iy + ih, oy + oh), "left": r(ox, ix)}


def build_frame(layout: Dict[str, Any], w: int, h: int) -> Dict[str, Any]:
    """Поле и полосы кайм [x, y, ширина, высота] в rect px из layout.field и layout.bands."""
    m = field_margins(layout)
    if m is None:
        raise ReconError("no_field", "сначала поставьте границу поля", 409)
    left, top, right, bot = m

    def box(c: float) -> List[float]:
        return [round(c * left * w, 2), round(c * top * h, 2),
                round((1 - c * (left + right)) * w, 2), round((1 - c * (top + bot)) * h, 2)]

    bands: List[Dict[str, Any]] = []
    B = (layout or {}).get("bands") or {}
    if any(m) and isinstance(B.get("cuts"), list):
        edges = [0.0] + [float(c) for c in B["cuts"]] + [1.0]
        rings = B.get("rings") or []
        for i in range(len(edges) - 1):
            bands.append({"id": f"b{i}", "ring": rings[i] if i < len(rings) and rings[i] in RINGS else "minor",
                          "outer": box(edges[i]), "inner": box(edges[i + 1])})
            bands[-1]["sides"] = band_sides(bands[-1]["outer"], bands[-1]["inner"])
    return {"field": box(1.0), "bands": bands}


# ---------- постоянные ID полос ----------
def _cuts(frame: Dict[str, Any], w: int, h: int) -> List[float]:
    """Доли глубины каймы у внутренних разделителей, восстановленные из прямоугольников."""
    fw, fh = frame["field"][2], frame["field"][3]
    out = []
    for b in frame["bands"][1:]:
        bw, bh = b["outer"][2], b["outer"][3]
        out.append((w - bw) / (w - fw) if w - fw > h - fh else (h - bh) / (h - fh))
    return out


def assign_ids(new: Dict[str, Any], old: Optional[Dict[str, Any]], size: List[int], old_size: List[int],
               next_id: int) -> "tuple[int, Dict[str, List[str]]]":
    """Дать полосам `new` ID. Возвращает (следующий номер, {снятый ID: ID полос на его месте}).

    Опоры — разделители, оставшиеся на месте. Между соседними опорами: полос столько же — ID сохраняются
    (границу подвинули); число изменилось (разделили, слили) — всем новые ID, старые не переносятся.
    """
    nb = new["bands"]
    ob = old["bands"] if old else []
    anchors = [(0, 0)]
    if ob and nb:
        oc, nc = _cuts(old, *old_size), _cuts(new, *size)
        j = 0
        for i, c in enumerate(oc):
            while j < len(nc) and nc[j] < c - CUT_TOL:
                j += 1
            if j < len(nc) and abs(nc[j] - c) <= CUT_TOL:
                anchors.append((i + 1, j + 1))
                j += 1
    anchors.append((len(ob), len(nb)))
    retired: Dict[str, List[str]] = {}
    for (o0, n0), (o1, n1) in zip(anchors, anchors[1:]):
        if o1 - o0 == n1 - n0:
            for k in range(n1 - n0):
                nb[n0 + k]["id"] = ob[o0 + k]["id"]
        else:
            for k in range(n0, n1):
                nb[k]["id"] = f"b{next_id}"
                next_id += 1
            for k in range(o0, o1):
                retired[ob[k]["id"]] = [b["id"] for b in nb[n0:n1]]
    return next_id, retired


# ---------- версии схемы ----------
def is_newer(project: Dict[str, Any]) -> bool:
    return not isinstance(project.get("v"), int) or project["v"] > VERSION


def upgrade(project: Dict[str, Any]) -> Dict[str, Any]:
    """v1 → v2 в памяти. На диск попадает только вместе с первым действием пользователя."""
    if project.get("v") not in (1, 2):
        return project
    p = json.loads(json.dumps(project))
    if p["v"] == 2:
        for state in [p, *p["history"]]:
            state["repeats"] = []
        p.update(v=VERSION, next_repeat=0)
        return p
    top = -1
    for state in [p, *p["history"]]:
        for b in state["frame"]["bands"]:
            b["sides"] = band_sides(b["outer"], b["inner"])
            top = max(top, int(b["id"][1:]))
        state.update(guides=[], candidates=None, retired={}, repeats=[])
    p.update(v=VERSION, next_band=top + 1, next_repeat=0)
    return p


# ---------- направляющие (T-158) ----------
def _across(side: str, w: int, h: int) -> int:
    """Размер rect поперёк стороны."""
    return h if side in ("top", "bottom") else w


def _margins(frame: Dict[str, Any], w: int, h: int) -> Dict[str, float]:
    x, y, fw, fh = frame["field"]
    return {"left": x, "top": y, "right": w - x - fw, "bottom": h - y - fh}


def _in_border(side: str, c: float, margins: Dict[str, float], w: int, h: int, slack: float = 0) -> bool:
    size, m = _across(side, w, h), margins[side] + slack
    return 0 <= c < min(m, size) if side in ("top", "left") else max(size - m, 0) <= c < size


def band_at(frame: Dict[str, Any], side: str, c: float) -> Optional[str]:
    for b in frame["bands"]:
        lo, hi = b["sides"][side]
        if lo <= c < hi:
            return b["id"]
    return None


def _span(frame: Dict[str, Any], side: str) -> List[float]:
    """Вдоль стороны — без углов: протяжённость поля."""
    x, y, fw, fh = frame["field"]
    return [x, round(x + fw, 2)] if side in ("top", "bottom") else [y, round(y + fh, 2)]


def _same_line(c: float, side: str, guides: List[Dict[str, Any]], rect_key: str) -> bool:
    for g in guides:
        if g["side"] != side or g["rect_key"] != rect_key:
            continue
        for seg in (g, g.get("origin")):
            if seg and abs((seg["lo"] + seg["hi"]) / 2 - c) <= SAME_LINE_PX:
                return True
    return False


def candidates_from_t158(contract: Dict[str, Any], project: Dict[str, Any], *, rid: str,
                         rect: Dict[str, Any]) -> Dict[str, Any]:
    """Результат детектора T-158 → кандидаты проекта. Только для этого ковра, выпрямления и размера."""
    if not isinstance(contract, dict) or contract.get("version") != T158_CONTRACT:
        raise ReconError("bad_contract", "неизвестная версия поиска линий")
    if contract.get("rug_id") != rid:
        raise ReconError("contract_rug", "поиск сделан для другого ковра", 409)
    if contract.get("rect_version") != rect["key"]:
        raise ReconError("contract_rect", "поиск сделан по другой версии выпрямления", 409)
    if contract.get("image_size_px") != [rect["w"], rect["h"]]:
        raise ReconError("size_mismatch", "поиск сделан по изображению другого размера", 409)
    w, h, frame = rect["w"], rect["h"], project["frame"]
    margins, items = _margins(frame, w, h), []
    try:
        for key, info in contract["sides"].items():
            side = "bottom" if key == "bot" else key
            if side not in SIDES:
                raise ValueError(side)
            across = side in ("top", "bottom")
            win = info.get("window_box_px")
            for g in info.get("guides") or []:
                box = g["rect_box_px"]
                lo, hi = (box[1], box[3]) if across else (box[0], box[2])
                c = (lo + hi) / 2
                # +2 px: внутренняя граница каймы лежит ровно на краю поля
                if not _in_border(side, c, margins, w, h, 2) or _same_line(c, side, project["guides"], rect["key"]):
                    continue
                items.append({"id": f"c{project['rev'] + 1}_{len(items)}", "side": side, "kind": g["kind"],
                              "lo": int(lo), "hi": int(hi),
                              "a0": int(win[0 if across else 1]), "a1": int(win[2 if across else 3]),
                              "confidence": float(g["confidence"]), "continuity": float(g["continuity"]),
                              "period_px": g.get("period_px"), "band_id": band_at(frame, side, c)})
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        raise ReconError("bad_contract", "результат поиска повреждён")
    return {"rect_key": rect["key"], "contract": T158_CONTRACT, "items": items}


def guide_action(new: Dict[str, Any], body: Dict[str, Any], action: str) -> None:
    """Ручные правки направляющих. Удалённая найденная линия остаётся пометкой removed, чтобы
    повторный поиск её не вернул."""
    w, h, key = new["rect"]["w"], new["rect"]["h"], new["rect"]["key"]
    frame, guides = new["frame"], new["guides"]
    found = (new["candidates"] or {}).get("items") or []

    def position(side: str, width: int) -> "tuple[int, int]":
        try:
            pos = float(body.get("pos"))
        except (TypeError, ValueError):
            pos = float("nan")
        if not math.isfinite(pos):
            raise ReconError("bad_guide", "не задано положение линии")
        lo = int(round(pos - width / 2))
        if not _in_border(side, lo + width / 2, _margins(frame, w, h), w, h, 2) or lo < 0 or lo + width > _across(side, w, h):
            raise ReconError("bad_guide", "линия должна лежать в кайме своей стороны")
        return lo, lo + width

    def create(source: Dict[str, Any], **kw) -> Dict[str, Any]:
        n = new.get("next_guide", 0)
        new["next_guide"] = n + 1
        g = {"id": f"g{n}", "side": source["side"], "kind": source["kind"], "lo": source["lo"], "hi": source["hi"],
             "a0": source["a0"], "a1": source["a1"], "locked": False, "removed": False, "rect_key": key,
             "origin": None, **kw}
        g["band_id"] = band_at(frame, g["side"], (g["lo"] + g["hi"]) / 2)
        guides.append(g)
        return g

    if action == "guide_add":
        side = body.get("side")
        if side not in SIDES:
            raise ReconError("bad_guide", "неизвестная сторона")
        lo, hi = position(side, 2)
        a0, a1 = _span(frame, side)
        create({"side": side, "kind": "manual", "lo": lo, "hi": hi, "a0": a0, "a1": a1})
        return

    gid = body.get("id")
    cand = next((c for c in found if c["id"] == gid), None)
    g = next((x for x in guides if x["id"] == gid and not x["removed"]), None)
    if cand is None and g is None:
        raise ReconError("no_guide", "линии уже нет — обновите вкладку", 409)
    if g is not None and g["rect_key"] != key and action != "guide_delete":
        raise ReconError("old_guide", "линия поставлена по прежнему выпрямлению — её можно только удалить", 409)
    if g is not None and g["locked"] and action in ("guide_move", "guide_delete"):
        raise ReconError("locked", "линия зафиксирована — сначала снимите фиксацию", 409)
    if cand is not None:                              # первая правка кандидата делает его ручной записью
        new["candidates"]["items"] = [c for c in found if c is not cand]
        g = create(cand, origin={"lo": cand["lo"], "hi": cand["hi"]})

    if action == "guide_accept":
        g["locked"] = True
    elif action == "guide_lock":
        g["locked"] = bool(body.get("locked"))
    elif action == "guide_move":
        g["lo"], g["hi"] = position(g["side"], g["hi"] - g["lo"])
        g["band_id"] = band_at(frame, g["side"], (g["lo"] + g["hi"]) / 2)
    elif action == "guide_delete":
        if g["origin"] and g["rect_key"] == key:
            g["removed"] = True
        else:
            guides.remove(g)


# ---------- раппорты (T-159, этап 1: одна прямая сторона без углов) ----------
def strip_between(new: Dict[str, Any], a_id: Any, b_id: Any) -> Dict[str, Any]:
    """Пространство между двумя ручными линиями одной стороны: [d0, d1) поперёк, [a0, a1) вдоль без углов."""
    key = new["rect"]["key"]
    by_id = {g["id"]: g for g in new["guides"] if not g["removed"] and g["rect_key"] == key}
    a, b = by_id.get(a_id), by_id.get(b_id)
    if not a or not b or a is b:
        raise ReconError("bad_strip", "нужны две разные ручные линии этого выпрямления", 409)
    if a["side"] != b["side"]:
        raise ReconError("bad_strip", "линии должны быть на одной стороне")
    a, b = sorted((a, b), key=lambda g: g["lo"])
    if b["lo"] - a["hi"] < MIN_STRIP_PX:
        raise ReconError("bad_strip", "между линиями нет места для полосы")
    a0, a1 = _span(new["frame"], a["side"])
    return {"side": a["side"], "guides": [a["id"], b["id"]], "d0": a["hi"], "d1": b["lo"], "a0": a0, "a1": a1,
            "rect_key": key}


def _px(v: Any, name: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        f = float("nan")
    if not math.isfinite(f):
        raise ReconError("bad_repeat", f"{name}: не число")
    return round(f, 2)


def repeat_action(new: Dict[str, Any], body: Dict[str, Any], action: str) -> None:
    """Раппорт хранится в локальных координатах стороны: s вдоль полосы по часовой стрелке, rect px."""
    repeats = new["repeats"]
    if action == "repeat_create":
        strip = strip_between(new, body.get("a"), body.get("b"))
        n = new.get("next_repeat", 0)
        new["next_repeat"] = n + 1
        repeats.append(dict(strip, id=f"r{n}", start=None, end=None, step=None, phase=0, mirror="none"))
        return
    r = next((x for x in repeats if x["id"] == body.get("id")), None)
    if r is None:
        raise ReconError("no_repeat", "раппорта уже нет — обновите вкладку", 409)
    if action == "repeat_delete":
        repeats.remove(r)
        return
    if r["rect_key"] != new["rect"]["key"]:
        raise ReconError("old_repeat", "раппорт сделан по прежнему выпрямлению — его можно только удалить", 409)
    if body.get("rebuild"):                       # линии подвинули: взять новую полосу по тем же двум линиям
        r.update(strip_between(new, *r["guides"]))
        length = r["a1"] - r["a0"]
        if r["end"] is not None and r["end"] > length:
            r.update(start=None, end=None, step=None, phase=0)
    length = round(r["a1"] - r["a0"], 2)
    if "start" in body or "end" in body:
        start, end = _px(body.get("start", r["start"]), "начало"), _px(body.get("end", r["end"]), "конец")
        if not (0 <= start < end <= length and end - start >= MIN_UNIT_PX):
            raise ReconError("bad_repeat", f"начало и конец — внутри стороны (0…{length:g}), не короче {MIN_UNIT_PX} px")
        follows = r["step"] is None or abs(r["step"] - (r["end"] - r["start"])) < 0.01
        r.update(start=start, end=end)
        if follows:                               # шаг не меняли руками — он равен длине раппорта
            r["step"] = round(end - start, 2)
    if any(k in body for k in ("step", "phase", "mirror")) and r["start"] is None:
        raise ReconError("bad_repeat", "сначала отметьте начало и конец раппорта")
    if "step" in body:
        step = _px(body["step"], "шаг")
        if not MIN_UNIT_PX <= step <= length:
            raise ReconError("bad_repeat", f"шаг — от {MIN_UNIT_PX} до {length:g} px")
        r["step"] = step
    if "phase" in body:
        r["phase"] = _px(body["phase"], "фаза")
    if r["step"]:
        r["phase"] = round(math.fmod(r["phase"], r["step"]), 2)
    if "mirror" in body:
        if body["mirror"] not in MIRRORS:
            raise ReconError("bad_repeat", "неизвестный вид зеркальности")
        r["mirror"] = body["mirror"]


# ---------- масштаб ----------
def empty_scale() -> Dict[str, Any]:
    axis = {"period_px": None, "cells_per_period": None, "px_per_cell": None, "status": "undefined"}
    return {"ver": 0, "source": None, "x": dict(axis), "y": dict(axis),
            "knots": {"x_per_cell": None, "y_per_cell": None, "confirmed": False}}


def _num(v: Any, name: str) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ReconError("bad_scale", f"{name}: не число")
    if not math.isfinite(f) or f <= 0 or f > 100000:
        raise ReconError("bad_scale", f"{name}: нужно положительное число")
    return round(f, 4)


def make_axis(a: Dict[str, Any], name: str) -> Dict[str, Any]:
    if not isinstance(a, dict):
        raise ReconError("bad_scale", f"{name}: нужен объект")
    period = _num(a.get("period_px"), name + ".period_px")
    cells = _num(a.get("cells_per_period"), name + ".cells_per_period")
    ppc = _num(a.get("px_per_cell"), name + ".px_per_cell")
    if period and cells:
        ppc = round(period / cells, 4)
    if a.get("confirmed") and not ppc:
        raise ReconError("bad_scale", f"{name}: нечего подтверждать — нет px на клетку")
    status = "confirmed" if a.get("confirmed") else ("conditional" if period or ppc else "undefined")
    return {"period_px": period, "cells_per_period": cells, "px_per_cell": ppc, "status": status}


def make_scale(data: Dict[str, Any], prev: Dict[str, Any]) -> Dict[str, Any]:
    """Ручной ввод. Расчёт T-165, если он был импортирован, остаётся рядом как происхождение."""
    out = empty_scale()
    out["source"] = "manual"
    if "t165" in prev:
        out["t165"] = prev["t165"]
    for k in ("x", "y"):
        out[k] = make_axis(data.get(k) or {}, k)
    kn = data.get("knots") or {}
    if not isinstance(kn, dict):
        raise ReconError("bad_scale", "knots: нужен объект")
    kx, ky = _num(kn.get("x_per_cell"), "knots.x"), _num(kn.get("y_per_cell"), "knots.y")
    if kn.get("confirmed"):
        if not (kx and ky and out["x"]["status"] == "confirmed" and out["y"]["status"] == "confirmed"):
            raise ReconError("bad_scale", "узлы подтверждаются только при обеих подтверждённых осях и числах узлов на клетку")
    out["knots"] = {"x_per_cell": kx, "y_per_cell": ky, "confirmed": bool(kn.get("confirmed"))}
    return out


def scale_from_t165(contract: Dict[str, Any], prev: Dict[str, Any], *, rid: str,
                    rect: Dict[str, Any]) -> Dict[str, Any]:
    """Расчёт T-165 → масштаб проекта.

    Расчёт принимается только для этого ковра и этого выпрямления (`rect_version` = `rect.key`).
    Подтверждённые человеком оси и узлы не меняются; остальные оси становятся условными.
    Весь расчёт (варианты по сторонам, конфликты, ручная фиксация, схема) сохраняется в `t165` как есть.
    """
    if contract.get("version") != T165_CONTRACT:
        raise ReconError("bad_contract", "неизвестная версия расчёта масштаба")
    if contract.get("rug_id") != rid:
        raise ReconError("contract_rug", "расчёт сделан для другого ковра", 409)
    if contract.get("rect_version") != rect["key"]:
        raise ReconError("contract_rect", "расчёт сделан по другой версии выпрямления", 409)
    if contract.get("image_size_px") != [rect["w"], rect["h"]]:
        raise ReconError("size_mismatch", "расчёт сделан по изображению другого размера", 409)
    axes = contract.get("axes")
    if not isinstance(axes, dict) or not all(isinstance(axes.get(k) or {}, dict) for k in ("x", "y")) \
            or not isinstance(contract.get("field_check") or {}, dict):
        raise ReconError("bad_contract", "в расчёте нет осей или они повреждены")
    try:
        raw = json.dumps(contract, ensure_ascii=False, allow_nan=False)
    except ValueError:
        raise ReconError("bad_contract", "в расчёте есть нечисловые значения")
    if len(raw) > T165_MAX_CHARS:
        raise ReconError("bad_contract", "расчёт слишком большой")
    out = empty_scale()
    out["source"] = T165_CONTRACT
    out["t165"] = json.loads(raw)
    out["knots"] = dict(prev["knots"])
    for k in ("x", "y"):
        if prev[k]["status"] == "confirmed":
            out[k] = dict(prev[k])
            continue
        a = axes.get(k) or {}
        out[k] = make_axis({f: a.get(f) for f in ("period_px", "cells_per_period", "px_per_cell")}, k)
    return out


def px_to_cell(project: Dict[str, Any], x: float, y: float) -> Optional[List[float]]:
    sx, sy = project["scale"]["x"]["px_per_cell"], project["scale"]["y"]["px_per_cell"]
    if not sx or not sy:
        return None
    ox, oy = project["frame"]["field"][:2]
    return [(x - ox) / sx, (y - oy) / sy]


def cell_to_px(project: Dict[str, Any], cx: float, cy: float) -> Optional[List[float]]:
    sx, sy = project["scale"]["x"]["px_per_cell"], project["scale"]["y"]["px_per_cell"]
    if not sx or not sy:
        return None
    ox, oy = project["frame"]["field"][:2]
    return [ox + cx * sx, oy + cy * sy]


# ---------- проект ----------
def _geometry(frame: Optional[Dict[str, Any]]):
    return frame and (frame["field"], [(b["ring"], b["outer"], b["inner"]) for b in frame["bands"]])


def stale_flags(project: Dict[str, Any], rect: Dict[str, Any], layout: Dict[str, Any]) -> Dict[str, bool]:
    rect_changed = project["rect"]["key"] != rect["key"]
    try:
        frame = build_frame(layout, project["rect"]["w"], project["rect"]["h"])
    except ReconError:
        frame = None
    return {"rect": rect_changed, "layout": not rect_changed and _geometry(frame) != _geometry(project["frame"])}


def apply_action(project: Optional[Dict[str, Any]], body: Dict[str, Any], *, rid: str,
                 rect: Dict[str, Any], layout: Dict[str, Any], user: str) -> Dict[str, Any]:
    """Чистая функция: вернуть новую версию проекта. base_rev защищает от записи поверх чужой правки."""
    if not isinstance(body, dict):
        raise ReconError("bad_action", "нужен объект запроса")
    action = body.get("action")
    if project is not None:
        if is_newer(project):
            raise ReconError("newer_version", "проект записан более новой версией Studio — только просмотр", 409)
        project = upgrade(project)
    rev = project["rev"] if project else 0
    base = body.get("base_rev")
    if base != rev:
        raise ReconError("conflict", "проект уже изменён — обновите вкладку", 409)
    if project is None and action != "create":
        raise ReconError("no_project", "проект ещё не создан", 409)

    if action == "create":
        if project is not None:
            raise ReconError("exists", "проект уже есть", 409)
        frame = build_frame(layout, rect["w"], rect["h"])
        next_id, _ = assign_ids(frame, None, [rect["w"], rect["h"]], [rect["w"], rect["h"]], 0)
        new = {"v": VERSION, "rid": rid, "rev": 0, "rect": dict(rect), "frame": frame, "scale": empty_scale(),
               "guides": [], "candidates": None, "retired": {}, "repeats": [], "next_band": next_id,
               "next_repeat": 0, "history": []}
    else:
        new = json.loads(json.dumps(project))
        history = new["history"]
        if action == "repeat_view":            # прозрачность — настройка просмотра: хранится, но не в отмене
            if not any(x["id"] == body.get("id") for x in new["repeats"]):
                raise ReconError("no_repeat", "раппорта уже нет — обновите вкладку", 409)
            new.setdefault("view", {})[body["id"]] = min(1.0, max(0.0, _px(body.get("opacity"), "прозрачность")))
        elif action == "undo":
            if not history:
                raise ReconError("nothing_to_undo", "отменять нечего", 409)
            prev = history.pop()
            new.update({k: prev[k] for k in STATE_KEYS})     # next_band не откатывается: ID не переиспользуются
        else:
            history.append({k: json.loads(json.dumps(project[k])) for k in STATE_KEYS})
            del history[:-HISTORY_MAX]
            if action == "refresh":
                if rect["key"] != new["rect"]["key"]:      # пиксели другие — старые px неприменимы
                    new["scale"] = dict(empty_scale(), ver=new["scale"]["ver"] + 1)
                    new["candidates"] = None               # ручные guides остаются, помеченные прежним rect_key
                frame = build_frame(layout, rect["w"], rect["h"])
                new["next_band"], gone = assign_ids(frame, project["frame"], [rect["w"], rect["h"]],
                                                    [project["rect"]["w"], project["rect"]["h"]],
                                                    project["next_band"])
                new["rect"], new["frame"] = dict(rect), frame
                new["retired"] = dict(new["retired"], **gone)
            elif action in ("search", "scale", "import_t165", *GUIDE_ACTIONS, "repeat_create") and rect["key"] != new["rect"]["key"]:
                raise ReconError("rect_changed", "выпрямление изменилось — сначала обновите проект", 409)
            elif action == "search":
                new["candidates"] = candidates_from_t158(body.get("contract"), new, rid=rid, rect=rect)
            elif action in GUIDE_ACTIONS:
                guide_action(new, body, action)
            elif action in REPEAT_ACTIONS:
                if action == "repeat_update" and rect["key"] != new["rect"]["key"]:
                    raise ReconError("rect_changed", "выпрямление изменилось — сначала обновите проект", 409)
                repeat_action(new, body, action)
            elif action in ("scale", "import_t165"):
                data = body.get("scale") if action == "scale" else body.get("contract")
                if not isinstance(data, dict):
                    raise ReconError("bad_scale", "нет данных масштаба")
                scale = (make_scale(data, project["scale"]) if action == "scale"
                         else scale_from_t165(data, project["scale"], rid=rid, rect=rect))
                scale["ver"] = project["scale"]["ver"] + 1
                new["scale"] = scale
            else:
                raise ReconError("bad_action", "неизвестное действие")

    new["rev"] = rev + 1
    new["updated"], new["by"] = int(time.time()), user
    return new


# ---------- хранение и API ----------
def path_for(data_dir: str, rid: str) -> str:
    return os.path.join(data_dir, "recon", os.path.basename(str(rid)) + ".json")


def load_project(data_dir: str, rid: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path_for(data_dir, rid), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        # битый файл не подменяем пустым проектом, иначе следующее сохранение его затрёт
        raise ReconError("broken_file", "файл проекта повреждён", 500)


def save_project(data_dir: str, project: Dict[str, Any]) -> None:
    p = path_for(data_dir, project["rid"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(project, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def install(app, data_dir: str, load_rug: Callable[[str], Optional[dict]],
            rect_meta: Callable[[str], Optional[dict]], user_of: Callable[[Any], str],
            rect_image: Optional[Callable[[str], Any]] = None) -> None:
    lock = threading.Lock()

    def context(rid: str):
        rug = load_rug(rid)
        if not rug:
            raise ReconError("no_rug", "нет такого ковра", 404)
        meta = rect_meta(rid)
        if not meta:
            raise ReconError("no_rect", "сначала подтвердите 4 угла ковра", 409)
        return rect_info(meta), rug.get("layout") or {}

    def view(project, rect, layout):
        out = {"ok": True, "rect": rect, "project": None, "draft": None, "stale": None, "can_undo": False,
               "readonly": False}
        if project is not None and is_newer(project):
            out["readonly"] = True
            out["project"] = {k: v for k, v in project.items() if k != "history"}
            return out
        project = project and upgrade(project)
        if project is None:
            try:
                out["draft"] = build_frame(layout, rect["w"], rect["h"])
            except ReconError:
                pass
        else:
            out["project"] = {k: v for k, v in project.items() if k != "history"}
            out["stale"] = stale_flags(project, rect, layout)
            out["can_undo"] = bool(project["history"])
        return out

    def fail(e: ReconError):
        return JSONResponse({"ok": False, "error": str(e), "code": e.code}, e.status)

    @app.get("/api/rugs/{rid}/recon")
    def api_recon_get(rid: str):
        try:
            rect, layout = context(rid)
            return view(load_project(data_dir, rid), rect, layout)
        except ReconError as e:
            return fail(e)

    @app.post("/api/rugs/{rid}/recon")
    async def api_recon_post(rid: str, request: Request):
        body = await request.json()

        def detect(rect, project):
            """Поиск линий считает сервер по своему rect; присланный клиентом результат не используется."""
            if project is None or project.get("rect", {}).get("key") != rect["key"]:
                raise ReconError("rect_changed", "сначала создайте или обновите проект", 409)
            img = rect_image(rid) if rect_image else None
            if img is None or list(img.shape[1::-1]) != [rect["w"], rect["h"]]:
                raise ReconError("no_image", "нет выпрямленного изображения нужного размера", 409)
            try: from . import border_guides
            except ImportError: import border_guides
            w, h, (x, y, fw, fh) = rect["w"], rect["h"], project["frame"]["field"]
            # детектор берёт один отступ на пару сторон: даём больший, лишнее отсекает candidates_from_t158
            bounds = {"ix": max(x, w - x - fw) / w, "iy": max(y, h - y - fh) / h}
            return border_guides.detect_rug_guides(img, rug_id=os.path.basename(rid), rect_version=rect["key"],
                                                   field_bounds=bounds)

        def work():
            rect, layout = context(rid)
            if isinstance(body, dict) and body.get("action") == "search":
                body["contract"] = detect(rect, load_project(data_dir, rid))
                if context(rid)[0] != rect:          # выпрямление перестроили во время поиска
                    raise ReconError("contract_rect", "выпрямление изменилось во время поиска", 409)
            with lock:
                new = apply_action(load_project(data_dir, rid), body, rid=os.path.basename(rid),
                                   rect=rect, layout=layout, user=user_of(request))
                save_project(data_dir, new)
            return view(new, rect, layout)

        try:
            return await run_in_threadpool(work)
        except ReconError as e:
            return fail(e)
