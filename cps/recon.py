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

VERSION = 2
# всё состояние проекта, которое меняют действия и возвращает отмена. Новый ключ — только сюда
STATE_KEYS = ("rect", "frame", "scale", "guides", "candidates", "retired")
SIDES = ("top", "right", "bottom", "left")
CUT_TOL = 0.002                       # разделитель «тот же», если доля глубины каймы не изменилась
HISTORY_MAX = 20
RINGS = ("main", "minor", "guard", "field")
T165_CONTRACT = "t165_scale_v1"
T165_MAX_CHARS = 200_000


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
    if project.get("v") != 1:
        return project
    p = json.loads(json.dumps(project))
    top = -1
    for state in [p, *p["history"]]:
        for b in state["frame"]["bands"]:
            b["sides"] = band_sides(b["outer"], b["inner"])
            top = max(top, int(b["id"][1:]))
        state.update(guides=[], candidates=None, retired={})
    p.update(v=VERSION, next_band=top + 1)
    return p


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
               "guides": [], "candidates": None, "retired": {}, "next_band": next_id, "history": []}
    else:
        new = json.loads(json.dumps(project))
        history = new["history"]
        if action == "undo":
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
            elif action in ("scale", "import_t165"):
                if rect["key"] != new["rect"]["key"]:
                    raise ReconError("rect_changed", "выпрямление изменилось — сначала обновите проект", 409)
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
            rect_meta: Callable[[str], Optional[dict]], user_of: Callable[[Any], str]) -> None:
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

        def work():
            rect, layout = context(rid)
            with lock:
                new = apply_action(load_project(data_dir, rid), body, rid=os.path.basename(rid),
                                   rect=rect, layout=layout, user=user_of(request))
                save_project(data_dir, new)
            return view(new, rect, layout)

        try:
            return await run_in_threadpool(work)
        except ReconError as e:
            return fail(e)
