"""T-041: раздельный поиск по зоне выделения («кайма» vs «поле»).

Определяет:
  1) зону схемы (`border` vs `field`) по словарю, названию/заметке и пропорциям;
  2) зону выделенной рамки `box=[x,y,w,h]` на ковре по `layout.field.curves`
     (с проекцией через `layout.quad`, если координаты на исходном фото);
  3) мягкий множитель переранжирования `zone_factor(sel_zone, sch_zone)` для `shape_hint`.
"""
import re
import numpy as np
import cv2

_BORDER_RE = re.compile(
    r"(?:haşiyə|hasiye|mədaxil|medaxil|zəncirə|zencire|qıraq|qirax|künc|kunc|"
    r"кайм|бордюр|медахил|зенджир|дорожк|пояс|border|guard)",
    re.IGNORECASE,
)


def scheme_zone(fid, meta=None, wh=(0, 0), role=None):
    """Определить зону схемы: 'border' или 'field'."""
    if role == "border":
        return "border"
    m = meta or {}
    txt = " ".join(str(m.get(k) or "") for k in ("name", "name_az", "note", "motif")).strip()
    if txt and _BORDER_RE.search(txt):
        return "border"
    w, h = int(wh[0] or 0), int(wh[1] or 0)
    if w > 0 and h > 0:
        asp = max(w, h) / max(1, min(w, h))
        if asp >= 2.8:
            return "border"
    return "field"


def _sample_curve(arr, t):
    if not arr:
        return 0.0
    t = max(0.0, min(1.0, float(t)))
    pos = t * (len(arr) - 1)
    i0 = int(pos)
    i1 = min(len(arr) - 1, i0 + 1)
    frac = pos - i0
    return float(arr[i0]) * (1.0 - frac) + float(arr[i1]) * frac


def _to_rect_coords(r, cx, cy):
    """Перевести нормализованную точку (cx, cy) с исходного фото в [0..1] выпрямленного ковра."""
    q = (r.get("layout") or {}).get("quad")
    if not q or len(q) != 4:
        return cx, cy
    try:
        src = np.array(q, dtype=np.float32)
        dst = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        pt = np.array([[[float(cx), float(cy)]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, M)[0][0]
        return float(out[0]), float(out[1])
    except Exception:
        return cx, cy


def detect_box_zone(r, box):
    """Определить зону выделения [x, y, w, h] на ковре: 'border', 'field' или None."""
    if not r or not box or len(box) < 4:
        return None
    bx, by, bw, bh = [float(v) for v in box[:4]]
    cx, cy = bx + bw * 0.5, by + bh * 0.5

    fld = (r.get("layout") or {}).get("field") or {}
    curves = fld.get("curves")
    fw, fh = float(fld.get("w") or 0), float(fld.get("h") or 0)
    if isinstance(curves, dict) and fw > 0 and fh > 0:
        rx, ry = _to_rect_coords(r, cx, cy)
        if 0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0:
            top = _sample_curve(curves.get("top"), rx) / fh
            bot = 1.0 - _sample_curve(curves.get("bot"), rx) / fh
            left = _sample_curve(curves.get("left"), ry) / fw
            right = 1.0 - _sample_curve(curves.get("right"), ry) / fw
            if left <= rx <= right and top <= ry <= bot:
                return "field"
            return "border"

    # Запасной эвристический сигнал: сильно вытянутая рамка у края
    if bw > 0 and bh > 0:
        asp = max(bw, bh) / min(bw, bh)
        near_edge = (cx < 0.14 or cx > 0.86 or cy < 0.14 or cy > 0.86)
        if asp >= 2.8 and near_edge:
            return "border"
    return None


def zone_factor(sel_zone, sch_zone):
    """Мягкий множитель переранжирования: совпадение зоны даёт буст, несовпадение — штраф."""
    if not sel_zone or not sch_zone:
        return 1.0
    sz = "border" if sel_zone in ("border", "minor", "guard", "end", "outer", "medakhil") else "field"
    if sz == "border":
        return 1.35 if sch_zone == "border" else 0.60
    if sz == "field":
        return 1.0 if sch_zone == "field" else 0.45
    return 1.0
